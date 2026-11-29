// K-major affine low-bit (kq2 / kq3 / kq4) MatMul through the real op
// (ops/Matmul.hpp execute_lowbit) against a CPU reference of w = s * (q - z),
// fp16 and bf16 activations, plain and SwiGLU, ragged M / N. With `t`, times
// the Qwen3-4B prefill shapes over M (replays of the recorded command buffer;
// the Metal 4 route encodes on the host and cannot replay, so time that one
// with benchmark/metal4_kq_probe.cpp).
//
//   cmake --build build-coop --target vkop vload shader_archive -j4
//   /opt/homebrew/opt/llvm/bin/clang++ -O2 -std=gnu++17 \
//     -DVK_ENABLE_BETA_EXTENSIONS \
//     -DVKOP_DEV_SHADER_ARCHIVE=\"$PWD/build-coop/vkop_shaders.bin\" \
//     -I. -Imodel -Imodel/SYSTEM -Imodel/generated -I/opt/homebrew/include \
//     benchmark/lowbit_coop_probe.cpp build-coop/libvkop.a \
//     build-coop/model/libvload.a -L/opt/homebrew/lib -lvulkan \
//     -framework Metal -framework Foundation -o build-coop/lowbit_coop_probe
//   VKOP_METAL4_KQ_MIN_ROWS=100000 build-coop/lowbit_coop_probe     # numerics
//   VKOP_METAL4_KQ_MIN_ROWS=100000 build-coop/lowbit_coop_probe t   # + timing
// Routes: VKOP_LOWBIT_COOP=0 -> the RM=4 GEMV; the route tag is printed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/Tensor.hpp"
#include "include/dev_shaders.hpp"
#include "include/logger.hpp"
#include "ops/OperatorFactory.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

using namespace vkop;

static void pack_kq(int bits, const std::vector<uint8_t> &codes, int K, int N,
                    std::vector<uint32_t> &out) {
    const int nb = K / 32;
    out.assign(size_t(N) * nb * bits, 0u);
    for (int n = 0; n < N; ++n)
        for (int kb = 0; kb < nb; ++kb) {
            uint32_t *b = &out[(size_t(n) * nb + kb) * bits];
            for (int kk = 0; kk < 32; ++kk) {
                const uint32_t q = codes[size_t(kb * 32 + kk) * N + n];
                if (bits == 4) {
                    const int j = kk / 8, r = kk % 8;
                    b[j] |= (q & 15u) << (8 * (r % 4) + 4 * (r / 4));
                } else {
                    const int j = kk / 16, r = kk % 16;
                    b[j] |= (q & 3u) << (8 * (r % 4) + 2 * (r / 4));
                    if (bits == 3) b[2] |= ((q >> 2) & 1u) << (8 * (kk % 4) + kk / 4);
                }
            }
        }
}

struct Ctx {
    std::shared_ptr<VulkanDevice> dev;
    std::shared_ptr<VulkanCommandPool> pool;
    std::shared_ptr<VulkanQueue> queue;
};

static float act_f(bool bf, uint16_t v) {
    return bf ? core::bf16_to_float(v) : core::ITensor::fp16_to_fp32(v);
}
static uint16_t act_h(bool bf, float f) {
    return bf ? core::float_to_bf16(f) : core::ITensor::fp32_to_fp16(f);
}

// Returns false on a mismatch. timing_reps > 0: also time it.
static bool run(Ctx &c, int bits, int M, int K, int N, int group, bool bf,
                bool swiglu, int timing_reps, int check_rows) {
    std::mt19937 rng(1234 + bits * 7 + M + K + N + group + bf * 3 + swiglu);
    std::uniform_real_distribution<float> ud(-1.F, 1.F);
    std::uniform_real_distribution<float> sd(0.01F, 0.05F);
    const int levels = 1 << bits;
    std::uniform_real_distribution<float> zd(0.F, float(levels));
    const int ng = K / group;
    auto A = std::make_shared<core::Tensor<uint16_t>>(std::vector<int>{1, M, K});
    const int nout = swiglu ? N / 2 : N;
    auto O = std::make_shared<core::Tensor<uint16_t>>(std::vector<int>{1, M, nout});
    std::vector<uint16_t> a(size_t(M) * K);
    for (auto &v : a) v = act_h(bf, ud(rng));
    // A bf16 outlier row (past fp16 range) exercises the scaled second pass.
    if (bf && M > 5 && timing_reps == 0) {
        for (int kk = 0; kk < K; kk += 7) a[size_t(5) * K + kk] = act_h(true, 3.0e5F * ud(rng));
    }
    std::vector<uint8_t> codes(size_t(K) * N);
    for (auto &q : codes) q = uint8_t(rng() % levels);
    std::vector<uint16_t> sz(size_t(N) * ng * 2);
    for (size_t i = 0; i < sz.size(); ++i)
        sz[i] = core::ITensor::fp32_to_fp16(i % 2 == 0 ? (rng() & 1 ? sd(rng) : -sd(rng)) : zd(rng));
    A->fillToCPU(a);
    if (bf) {
        A->set_elem_kind(core::ElemKind::kBFloat16);
        O->set_elem_kind(core::ElemKind::kBFloat16);
    }
    std::vector<uint32_t> words;
    pack_kq(bits, codes, K, N, words);
    std::vector<int8_t> bytes(words.size() * 4);
    memcpy(bytes.data(), words.data(), bytes.size());
    auto W = std::make_shared<core::Tensor<int8_t>>(std::vector<int>{K, N});
    W->set_elem_kind(bits == 2 ? core::ElemKind::kKq2
                     : bits == 3 ? core::ElemKind::kKq3
                                 : core::ElemKind::kKq4);
    W->set_payload_bytes(int(bytes.size()));
    W->fillToCPU(bytes);
    auto S = std::make_shared<core::Tensor<uint16_t>>(std::vector<int>{N, ng, 2});
    S->fillToCPU(sz);
    A->as_storage_buffer(c.dev);
    W->as_storage_buffer(c.dev);
    S->as_storage_buffer(c.dev);
    A->copyToGPU(c.pool);
    W->copyToGPU(c.pool);
    S->copyToGPU(c.pool);

    auto op = ops::create_from_type(ops::OpType::MATMUL, bf ? 2 : 1, 0, true);
    op->set_name("kq");
    op->set_runtime_device(c.dev, c.pool);
    if (swiglu) op->setAttribute({{"swiglu", "1"}});
    op->enable_replay(true);
    std::vector<std::shared_ptr<core::ITensor>> in = {A, W, S}, out = {O};
    op->onExecute(in, out, 0);
    op->onExecute(in, out, 0);
    auto cmd = op->get_record();
    std::string route = op->route_tag();
    if (!cmd) {
        printf("  no recorded cmd (route %s)\n", route.c_str());
        return false;
    }
    cmd->submit(c.queue);
    c.dev->wait_all_done();
    O->reserveOnCPU();
    O->copyToCPU(c.pool);

    // Reference over check_rows rows (all when <= 0), spread over M.
    std::vector<int> rows;
    if (check_rows <= 0 || check_rows >= M) {
        for (int i = 0; i < M; ++i) rows.push_back(i);
    } else {
        for (int i = 0; i < check_rows; ++i) rows.push_back(int((long(i) * (M - 1)) / std::max(1, check_rows - 1)));
    }
    std::vector<float> sf(sz.size());
    for (size_t i = 0; i < sz.size(); ++i) sf[i] = core::ITensor::fp16_to_fp32(sz[i]);
    double max_err = 0, rms = 0;
    long cnt = 0;
    bool ok = true;
    std::vector<double> y(N), ymag(N);
    for (int r : rows) {
        for (int n = 0; n < N; ++n) {
            // The weight as the fp16 MMA routes see it: s * (q - z) rounded to
            // fp16 (the exact value differs by <= 2^-11 relative, which the
            // bf16 outlier row's cancellation turns into a large absolute
            // error that says nothing about the kernel).
            double acc = 0, mag = 0;
            for (int kk = 0; kk < K; ++kk) {
                const size_t gi = (size_t(n) * ng + kk / group) * 2;
                const double w = core::ITensor::fp16_to_fp32(core::ITensor::fp32_to_fp16(
                    float(double(sf[gi]) * (double(codes[size_t(kk) * N + n]) - double(sf[gi + 1])))));
                const double av = act_f(bf, a[size_t(r) * K + kk]);
                acc += av * w;
                mag += std::fabs(av * w);
            }
            y[n] = acc;
            ymag[n] = mag;
        }
        for (int j = 0; j < nout; ++j) {
            double ev;
            if (swiglu) {
                const int base = (j / 4) * 8 + j % 4;
                const float g = act_f(bf, act_h(bf, float(y[base])));
                const float u = act_f(bf, act_h(bf, float(y[base + 4])));
                ev = g / (1.0 + std::exp(-double(g))) * u;
            } else {
                ev = y[j];
            }
            const double ov = act_f(bf, O->data()[size_t(r) * nout + j]);
            const double err = std::fabs(ov - ev);
            const double cond = swiglu ? 0.0 : ymag[j] * 1e-5;
            const double tol = 0.02 + cond + std::fabs(ev) * (bf ? 0.02 : 0.01);
            max_err = std::max(max_err, err / (std::fabs(ev) + 1.0));
            rms += ev * ev;
            ++cnt;
            if (!(err <= tol) && ok) {
                printf("  FAIL row %d col %d: got %f want %f\n", r, j, ov, ev);
                ok = false;
            }
        }
    }
    printf("%-5s kq%d %s%s M=%-5d K=%-5d N=%-6d g%-3d route=%-22s maxrel=%.2e %s",
           ok ? "ok" : "FAIL", bits, bf ? "bf16" : "fp16", swiglu ? " swiglu" : "",
           M, K, N, group, route.c_str(), max_err, timing_reps > 0 ? "" : "\n");
    if (timing_reps > 0) {
        for (int r = 0; r < 3; ++r) cmd->submit(c.queue);
        c.dev->wait_all_done();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < timing_reps; ++r) cmd->submit(c.queue);
        c.dev->wait_all_done();
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / timing_reps;
        printf(" %8.3f ms %6.2f TFLOP/s\n", ms, 2.0 * M * K * N / ms / 1e9);
    }
    fflush(stdout);
    return ok;
}

static int main2(int argc, char **argv);
int main(int argc, char **argv) {
    try {
        return main2(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "exception: %s\n", e.what());
        return 2;
    }
}
static int main2(int argc, char **argv) {
    Logger::getInstance().setLevel(LOG_ERROR);
    vkop::dev::seed_shader_archive_from_build_tree();
    const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    Ctx c;
    c.dev = std::make_shared<VulkanDevice>(phydevs[0]);
    c.pool = std::make_shared<VulkanCommandPool>(c.dev);
    c.queue = c.dev->getComputeQueue(0);
    const bool timing = argc > 1 && argv[1][0] == 't';
    int fails = 0;
    if (!timing) {
        // M in {24, 64, 100, 300}; N not a multiple of 64; group 32 / 128.
        const int Ms[] = {24, 64, 100, 300};
        for (int bits : {2, 3, 4})
            for (int bf = 0; bf < 2; ++bf)
                for (int M : Ms) {
                    fails += !run(c, bits, M, 512, 200, 32, bf, false, 0, 0);
                    fails += !run(c, bits, M, 1024, 328, 128, bf, false, 0, 0);
                    fails += !run(c, bits, M, 384, 136, 128, bf, true, 0, 0);
                }
        printf("%d failures\n", fails);
        return fails != 0;
    }
    struct Sh { int K, N; bool sw; };
    const Sh shapes[] = {{2560, 6144, false}, {2560, 19456, true},
                         {4096, 2560, false}, {9728, 2560, false}};
    const int bits = argc > 2 ? atoi(argv[2]) : 3;
    const bool bf = argc > 3 && atoi(argv[3]) != 0;
    // PROBE_MS=8,16,32 overrides the row counts.
    std::vector<int> ms = {64, 256, 1024};
    if (const char *e = std::getenv("PROBE_MS")) {
        ms.clear();
        for (const char *p = e; *p;) {
            ms.push_back(atoi(p));
            while (*p && *p != ',') ++p;
            if (*p) ++p;
        }
    }
    for (int M : ms)
        for (const Sh &s : shapes)
            fails += !run(c, bits, M, s.K, s.N, 128, bf, s.sw, M >= 1024 ? 10 : 30, 3);
    return fails != 0;
}
