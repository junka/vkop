// Checks core/MetalBridge's tensor-op GEMM on K-major affine low-bit weights
// (kq2 / kq3 / kq4, shaders/buffer/matmul_lowbit.comp has the layout) against
// the CPU, bf16 and fp16 activations, plain / SwiGLU / column bias, M not a
// multiple of the tile (1..300 rows); with an argument, times the Qwen3-4B
// prefill shapes over M against the old unsplit 64-row tile.
//
//   cmake --build build-agentA --target vkop -j8
//   /opt/homebrew/opt/llvm/bin/clang++ -O2 -march=armv8.2-a+fp16 -std=gnu++17 -DVK_ENABLE_BETA_EXTENSIONS -I. -Imodel \
//     -Imodel/SYSTEM -Imodel/generated -I/opt/homebrew/include \
//     benchmark/metal4_kq_probe.cpp build-agentA/libvkop.a \
//     build-agentA/model/libvload.a -framework Metal -framework Foundation \
//     -o build-agentA/metal4_kq_probe
//   build-agentA/metal4_kq_probe          # numerics
//   build-agentA/metal4_kq_probe t3       # + timing, kq3 (t2 / t4: that width)
//   build-agentA/metal4_kq_probe t3 s     # + every (tile rows, K splits)
// The numerics run every case under the shape heuristic and forced (tile
// rows, split-K) plans, with negative scales mixed in.
#include "core/MetalBridge.hpp"
#include "include/logger.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vkop;

static uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}
static float from_bf16(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t to_half(float f) { return __builtin_bit_cast(uint16_t, (_Float16)f); }
static float from_half(uint16_t h) { return float(__builtin_bit_cast(_Float16, h)); }

// codes [K, N] -> the K-major payload (tests/MatMulLowbitTest.cpp pack_kq)
static void pack_kq(int bits, const std::vector<uint8_t> &codes, int K, int N, uint32_t *out) {
    const int nb = K / 32;
    memset(out, 0, size_t(N) * nb * bits * 4);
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

int main(int argc, char **argv) {
    Logger::getInstance().setLevel(LOG_ERROR);
    const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    auto dev = std::make_shared<VulkanDevice>(phydevs[0]);
    if (!metal4::supported(dev.get())) {
        printf("metal4 bridge not supported\n");
        return 1;
    }
    const bool timing = argc > 1;
    VkDevice vd = dev->getLogicalDevice();
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    std::mt19937 rng(7);
    int fails = 0;

    struct Buf {
        std::shared_ptr<VulkanBuffer> A, B, S, Bi, C;
    };
    auto alloc = [&](int M, int N, int K, int bits, int group, int No) {
        Buf b;
        b.A = std::make_shared<VulkanBuffer>(dev, size_t(M) * K * 2, use, host);
        b.B = std::make_shared<VulkanBuffer>(dev, size_t(N) * (K / 32) * bits * 4, use, host);
        b.S = std::make_shared<VulkanBuffer>(dev, size_t(N) * (K / group) * 4, use, host);
        b.Bi = std::make_shared<VulkanBuffer>(dev, size_t(N) * 4, use, host);
        b.C = std::make_shared<VulkanBuffer>(dev, size_t(M) * No * 2, use, host);
        return b;
    };
    auto run = [&](const metal4::GemmW4 &g, int reps) {
        VkSemaphore sem = VK_NULL_HANDLE;
        uint64_t val = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) metal4::gemm_w4(dev.get(), g, VK_NULL_HANDLE, 0, &sem, &val);
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &sem;
        wi.pValues = &val;
        vkop::vkWaitSemaphores(vd, &wi, UINT64_MAX);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count() / reps;
    };

    // ---- numerics ----
    struct Case { int M, N, K, group; bool swiglu, bias; };
    const Case cases[] = {
        {300, 256, 512, 128, false, false}, {37, 128, 256, 32, false, false},
        {64, 192, 384, 64, false, false},   {129, 256, 512, 128, true, false},
        {77, 128, 512, 128, false, true},
        // small M (split-K / short tiles), Qwen3-like K
        {1, 192, 2560, 128, false, false},  {3, 256, 1024, 128, true, false},
        {8, 128, 2560, 128, false, true},   {17, 256, 2048, 64, true, true},
        {24, 192, 4096, 128, false, false}, {33, 128, 1536, 32, false, false},
        {48, 256, 1024, 128, true, false},  {63, 128, 2560, 128, false, true},
    };
    // (tile rows, K splits): 0 = the shape heuristic
    struct Force { int tm, split; };
    const Force forces[] = {{0, 0}, {64, 1}, {64, 5}, {32, 4}, {16, 3}, {16, 1}};
    for (int half = 0; half < 2; ++half)
        for (int bits : {2, 3, 4})
            for (const auto &cs : cases)
              for (const auto &fc : forces) {
                if (cs.M > 64 && fc.tm != 0) continue;
                const int M = cs.M, N = cs.N, K = cs.K, G = cs.group;
                const int No = cs.swiglu ? N / 2 : N;
                Buf bf = alloc(M, N, K, bits, G, No);
                std::vector<float> af(size_t(M) * K);
                uint16_t *ap = static_cast<uint16_t *>(bf.A->getMappedMemory());
                for (size_t i = 0; i < af.size(); ++i) {
                    const float v = float(int(rng() % 17) - 8) * 0.125f;
                    ap[i] = half ? to_half(v) : to_bf16(v);
                    af[i] = half ? from_half(ap[i]) : from_bf16(ap[i]);
                }
                std::vector<uint8_t> codes(size_t(K) * N);
                for (auto &c : codes) c = uint8_t(rng() & ((1u << bits) - 1));
                pack_kq(bits, codes, K, N, static_cast<uint32_t *>(bf.B->getMappedMemory()));
                const int ng = K / G;
                std::vector<float> sc(size_t(N) * ng), mn(size_t(N) * ng);
                uint16_t *sp = static_cast<uint16_t *>(bf.S->getMappedMemory());
                for (size_t i = 0; i < sc.size(); ++i) {
                    // GPTQ / AutoRound scales can be negative
                    const float mag = 0.01f + 0.04f * float(rng() % 1000) / 1000.0f;
                    sp[2 * i] = to_half(rng() % 4 == 0 ? -mag : mag);
                    sp[2 * i + 1] = to_half(float((1u << bits) - 1) * float(rng() % 1000) / 1000.0f);  // zero
                    sc[i] = from_half(sp[2 * i]);
                    mn[i] = from_half(sp[2 * i + 1]);
                }
                std::vector<float> bv(N, 0.0f);
                if (cs.bias) {
                    float *bb = static_cast<float *>(bf.Bi->getMappedMemory());
                    for (int j = 0; j < N; ++j) bb[j] = bv[j] = float(int(rng() % 11) - 5) * 0.25f;
                }
                memset(bf.C->getMappedMemory(), 0xFF, size_t(M) * No * 2);
                metal4::GemmW4 g;
                g.a = bf.A; g.b = bf.B; g.c = bf.C; g.s = bf.S;
                g.bias = cs.bias ? bf.Bi : nullptr;
                g.M = M; g.N = N; g.K = K; g.group = G;
                g.kq = bits; g.swiglu = cs.swiglu; g.half = half;
                g.force_tm = fc.tm; g.force_split = fc.split;
                if (!metal4::gemm_kq_eligible(M, N, K, G)) {
                    printf("not eligible\n");
                    return 1;
                }
                run(g, 1);
                auto rnd = [&](double v) {
                    return double(half ? from_half(to_half(float(v))) : from_bf16(to_bf16(float(v))));
                };
                auto col = [&](int i, int j) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) {
                        const size_t si = size_t(j) * ng + k / G;
                        // the kernel stages each weight rounded to AT
                        const float w = sc[si] * (float(codes[size_t(k) * N + j]) - mn[si]);
                        s += double(af[size_t(i) * K + k]) * rnd(w);
                    }
                    if (cs.bias) s = rnd(s) + bv[j];
                    return rnd(s);
                };
                const uint16_t *cp = static_cast<const uint16_t *>(bf.C->getMappedMemory());
                int bad = 0, checked = 0;
                double worst = 0;
                for (int t = 0; t < 400; ++t) {
                    const int i = t < 64 ? M - 1 - (t % M) : int(rng() % M);
                    const int jo = int(rng() % No);
                    double ref;
                    if (cs.swiglu) {
                        const int base = (jo / 4) * 8 + (jo % 4);
                        const double gt = col(i, base), up = col(i, base + 4);
                        ref = gt / (1.0 + std::exp(-gt)) * up;
                    } else {
                        ref = col(i, jo);
                    }
                    const uint16_t o = cp[size_t(i) * No + jo];
                    const double got = half ? from_half(o) : from_bf16(o);
                    const double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
                    worst = std::max(worst, std::isnan(err) ? 1e9 : err);
                    // output rounding (and SwiGLU's two rounded products)
                    bad += !(err <= (half ? 1.0 / 256 : 1.0 / 32) * (cs.swiglu ? 2 : 1));
                    ++checked;
                }
                fails += bad != 0;
                if (bad || fc.tm == 0)
                    printf("%-5s kq%d M=%d N=%d K=%d g%d%s%s tm%d s%d: %s (%d/%d bad, worst %.2g)\n",
                           half ? "fp16" : "bf16", bits, M, N, K, G, cs.swiglu ? " swiglu" : "",
                           cs.bias ? " bias" : "", fc.tm, fc.split, bad ? "FAIL" : "ok", bad,
                           checked, worst);
            }
    printf("%s\n", fails ? "SOME FAILED" : "all ok");
    if (!timing) return fails != 0;

    // ---- timing: Qwen3-4B (hidden 2560) projections, g128 ----
    // "t": per shape and M, the default plan, the old 64-row unsplit tile and
    // the best forced (tile rows, splits); "t3"/"t4"/"t2": that bit width only.
    struct Shape { const char *name; int N, K; bool swiglu; };
    const Shape shapes[] = {{"qkv", 6144, 2560, false}, {"o", 2560, 4096, false},
                            {"gate_up", 19456, 2560, true}, {"down", 2560, 9728, false}};
    std::vector<int> bit_list = {3};
    if (argv[1][1]) bit_list = {argv[1][1] - '0'};
    const bool sweep = argc > 2;  // print every (tm, split)
    for (int bits : bit_list) {
        for (int M : {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512}) {
            double tot_def = 0, tot_old = 0, tot_best = 0, tot_fl = 0;
            for (const auto &sh : shapes) {
                const int No = sh.swiglu ? sh.N / 2 : sh.N;
                Buf bf = alloc(M, sh.N, sh.K, bits, 128, No);
                memset(bf.A->getMappedMemory(), 0, size_t(M) * sh.K * 2);
                memset(bf.S->getMappedMemory(), 0, size_t(sh.N) * (sh.K / 128) * 4);
                metal4::GemmW4 g;
                g.a = bf.A; g.b = bf.B; g.c = bf.C; g.s = bf.S;
                g.M = M; g.N = sh.N; g.K = sh.K; g.group = 128;
                g.kq = bits; g.swiglu = sh.swiglu; g.half = false;
                auto time = [&](int tm, int split) {
                    g.force_tm = tm; g.force_split = split;
                    run(g, 3);
                    double ms = 1e30;
                    for (int t = 0; t < 4; ++t) ms = std::min(ms, run(g, 10));
                    return ms;
                };
                const double def = time(0, 0), old = time(64, 1);
                double best = 1e30;
                int btm = 0, bs = 0;
                for (int tm : {64, 32, 16}) {
                    if (tm > 16 && M <= 8 && tm != 64) continue;
                    for (int split : {1, 2, 3, 4, 5, 6, 8, 10, 12, 16}) {
                        if (M > 128 && split > 2) continue;
                        const double ms = time(tm, split);
                        if (sweep) printf("    %s M=%d tm%d s%d %.4f\n", sh.name, M, tm, split, ms);
                        if (ms < best) { best = ms; btm = tm; bs = split; }
                    }
                }
                const double fl = 2.0 * M * sh.N * sh.K;
                tot_def += def; tot_old += old; tot_best += best; tot_fl += fl;
                printf("  kq%d %-8s M=%-4d default %7.4f ms (%5.2f TF) old %7.4f best %7.4f tm%d s%d\n",
                       bits, sh.name, M, def, fl / def / 1e9, old, best, btm, bs);
            }
            printf("kq%d M=%-4d layer default %7.4f ms (%5.2f TF) old %7.4f best %7.4f\n", bits, M,
                   tot_def, tot_fl / tot_def / 1e9, tot_old, tot_best);
        }
    }
    return 0;
}
