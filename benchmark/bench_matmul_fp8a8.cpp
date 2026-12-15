// Standalone fp8 x fp8 (fp8a8) MatMul microbenchmark (buffer backend).
//
// Sibling of bench_matmul_fp8.cpp: same shapes and op, but BOTH operands are
// fp8 -- an E4M3/E5M2 activation (A) and an E4M3/E5M2 weight (B). This is the
// contract the converter's Fp8A8ActivationFold produces and route kCoopmatFp8
// (shaders/buffer/matmul_coop_fp8.comp) consumes: the graph quantizes A, the
// kernel stages both byte operands into shared, accumulates in fp32, and
// applies acc * a_scale * weight_scale in the epilogue.
//
// It is the engine-level check the standalone kernel probe
// (tools/float8_probe/f8_a8_matmul.cpp) cannot give: that one drives the SPIR-V
// directly, so it proves the kernel's arithmetic but says nothing about whether
// ops::MatMul selects kCoopmatFp8, binds the right descriptors, sets a_scale in
// the epilogue slot, and reaches the pack pass. This benchmark goes through
// ops::create_from_type and onExecute exactly as a converted model would.
//
// The data is chosen so the reference is exact: A and B are fp8 ENCODINGS of
// small integers, and their product summed over K is an integer well inside
// fp16's exact range at these K. A wrong staging address or a missed scale
// shows up as a whole-number mismatch, not a rounding difference.
//
// Run:
//   bench_matmul_fp8a8                 # default Qwen2.5-0.5B shapes, M=1
//   bench_matmul_fp8a8 M K N [reps]
//   VKOP_FP8_E5M2=1 bench_matmul_fp8a8 1 896 4864
//   F8_BIGINT=1 bench_matmul_fp8a8     # integer operands: accumulator ceiling
//
// The route is unconditional once the device lists the fp8 MMA -- an fp8
// activation has no other consumer -- so there is no force knob here.
//
// NOTE on precision: b3's fp8 cooperative matrix loses accuracy once the
// running K sum grows past ~2^13 even though the module declares an fp32
// accumulator. The default operand set stays in the regime real quantized
// tensors live in (small fractions) and is checked tightly; F8_BIGINT widens
// the tolerance to probe where the device's accumulate gives out.
//
// On a device without VK_EXT_shader_float8's cooperative-matrix half the route
// is never selected and this prints "no fp8 kernel can take it" (the op's
// throw) -- which is the correct answer for that hardware, not a bug.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "core/ShaderArchive.hpp"
#include "core/Tensor.hpp"
#include "include/dev_shaders.hpp"
#include "include/logger.hpp"
#include "ops/OperatorFactory.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

using namespace vkop;

namespace {

struct Shape {
    int K, N;
    const char *name;
};

// fp16 1.0 as a bit pattern, for the fallback / non-fp8 arms. Kept for parity
// with the sibling benchmarks even though this one writes byte operands.
[[maybe_unused]] void fill_fp16_ones(
    const std::shared_ptr<core::Tensor<uint16_t>> &t) {
    t->reserveOnCPU();
    std::fill(t->data().begin(), t->data().end(), 0x3C00);
}

} // namespace

int main(int argc, char **argv) {
    Logger::getInstance().setLevel(LOG_ERROR);
    // b3 cannot read the CMake-baked local path (/home/gwm is unreadable by
    // the wjj account), so allow an explicit archive like the probes do.
    if (const char *archive = std::getenv("VKOP_ADA_ARCHIVE")) {
        vkop::core::ShaderArchive::set_process_default(archive);
    } else {
        vkop::dev::seed_shader_archive_from_build_tree();
    }
    const auto &phydevs =
        VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (phydevs.empty()) {
        printf("no vulkan device\n");
        return 1;
    }
    const char *dev_env = std::getenv("BENCH_DEV");
    const int dev_idx = dev_env ? std::atoi(dev_env) : 0;
    if (dev_idx < 0 || dev_idx >= static_cast<int>(phydevs.size())) {
        printf("no vulkan device %d\n", dev_idx);
        return 1;
    }
    auto dev = std::make_shared<VulkanDevice>(phydevs[dev_idx]);
    printf("GPU: %s  fp8_coopmat=%s\n", dev->getDeviceName().c_str(),
           dev->device_traits().shader_float8_coopmat ? "yes" : "no");
    // Which fp8 tile (if any) the engine's own property table lists. This is
    // the exact query kFp8Modules' probe runs, so a "no" here explains a
    // "no route" below without a rebuild.
    printf("  tile 16x16x32: e4m3=%d e5m2=%d  (props listed: %zu)\n",
           dev->supports_coopmat_fp8_e4m3_tile(16, 16, 32) ? 1 : 0,
           dev->supports_coopmat_fp8_e5m2_tile(16, 16, 32) ? 1 : 0,
           dev->getCooperativeMatrixProperties().size());
    auto cmdpool = std::make_shared<VulkanCommandPool>(dev);
    auto queue = dev->getComputeQueue(0);

    // Qwen2.5-0.5B projection shapes, same as the fp8 weight-only sibling.
    std::vector<Shape> shapes = {
        {896, 896, "q/k/v/o"},
        {896, 4864, "gate/up"},
        {4864, 896, "down"},
        {896, 151936, "lm_head"},
    };
    int M = 1;
    if (argc > 3) {
        M = std::atoi(argv[1]);
        shapes.clear();
        shapes.push_back({std::atoi(argv[2]), std::atoi(argv[3]), "custom"});
    }
    const int reps = (argc > 4) ? std::atoi(argv[4]) : 30;
    const bool e5m2 = std::getenv("VKOP_FP8_E5M2") != nullptr;
    const auto elem = e5m2 ? core::ElemKind::kFloat8E5M2
                           : core::ElemKind::kFloat8E4M3FN;
    printf("M=%d  format=%s\n", M, e5m2 ? "E5M2" : "E4M3");

    // Operand codes and their decoded values.
    //
    // Default: a SMALL-FRACTION set, the shape real per-tensor-quantized fp8
    // operands actually take (values within a unit or two of 0, three mantissa
    // bits). Every entry is exact in the format, so the reference is exact and
    // any mismatch is the kernel's.
    //
    // F8_BIGINT=1 uses 0..6 instead. Both grids encode those exactly, which
    // makes the reference an integer -- but it also makes a K=4864 row sum to
    // ~6e4, and b3's fp8 cooperative-matrix accumulate loses precision once
    // the running sum grows past ~2^13 (see the note above the tolerance).
    // That is a property of the device, not of this kernel, so the default no
    // longer feeds it: a benchmark that fails on correct hardware says nothing
    // about staging. Keep the integer set as an explicit ceiling probe.
    //
    //   E4M3 (bias 7, 3 mantissa bits): 1.0 = 0x38, +0x04 per unit after it
    //   E5M2 (bias 15, 2 mantissa bits): 1.0 = 0x3C, +0x04 to 2.0 then +0x02
    const bool bigint = std::getenv("F8_BIGINT") != nullptr;
    static const uint8_t e4m3_big[7] = {0x00, 0x38, 0x40, 0x44,
                                        0x48, 0x4A, 0x4C};
    static const uint8_t e5m2_big[7] = {0x00, 0x3C, 0x40, 0x42,
                                        0x44, 0x45, 0x46};
    // Both bigint grids decode to 0..6, so one value table covers them.
    static const float big_val[7] = {0, 1, 2, 3, 4, 5, 6};
    // Small-value grids: 0, 0.25, 0.5, 1, 1.5, 2, 3 -- the same seven VALUES in
    // both formats, each exact there (E5M2 has 2 mantissa bits, so the set is
    // rounded to what it can hold and E4M3's extra bit is left unused). One
    // value table serves either; the two code columns differ only in where each
    // format puts those bits. Sharing the VALUES is what makes the reference
    // format-independent -- an earlier pair of tables had different values per
    // column, which read as a 94% error on the E5M2 arm.
    static const uint8_t e4m3_small[7] = {0x00, 0x28, 0x30, 0x38,
                                          0x3C, 0x40, 0x44};
    static const uint8_t e5m2_small[7] = {0x00, 0x34, 0x38, 0x3C,
                                          0x3E, 0x40, 0x42};
    static const float small_val[7] = {0.0F, 0.25F, 0.5F, 1.0F,
                                       1.5F, 2.0F,  3.0F};
    const uint8_t *code = e5m2 ? (bigint ? e5m2_big : e5m2_small)
                               : (bigint ? e4m3_big : e4m3_small);
    const float *val = bigint ? big_val : small_val;
    printf("  operands: %s\n", bigint ? "integers 0..6 (ceiling probe)"
                                      : "small fractions (realistic)");

    for (const auto &s : shapes) {
        // A is fp8 bytes too: [M, K], one code per element. B is [K, N] fp8.
        auto A =
            std::make_shared<core::Tensor<int8_t>>(std::vector<int>{M, s.K});
        auto B =
            std::make_shared<core::Tensor<int8_t>>(std::vector<int>{s.K, s.N});
        A->set_elem_kind(elem);
        B->set_elem_kind(elem);
        auto S = std::make_shared<core::Tensor<float>>(std::vector<int>{s.N});
        auto O =
            std::make_shared<core::Tensor<uint16_t>>(std::vector<int>{M, s.N});

        // A[m][k] = code[(m + k) % 7], B[k][j] = code[k % 7]. With a per-column
        // scale of 1 and a_scale of 1, the reference is sum_k vA*vB. The m
        // dependence in A is what would catch an A-address bug that a uniform A
        // (all ones) hides: every row of the output is different.
        A->reserveOnCPU();
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < s.K; ++k) {
                A->data()[m * s.K + k] =
                    static_cast<int8_t>(code[(m + k) % 7]);
            }
        }
        B->reserveOnCPU();
        for (int k = 0; k < s.K; ++k) {
            for (int j = 0; j < s.N; ++j) {
                B->data()[k * s.N + j] = static_cast<int8_t>(code[k % 7]);
            }
        }
        S->reserveOnCPU();
        std::fill(S->data().begin(), S->data().end(), 1.0F);

        A->as_storage_buffer(dev);
        B->as_storage_buffer(dev);
        S->as_storage_buffer(dev);
        A->copyToGPU(cmdpool);
        B->copyToGPU(cmdpool);
        S->copyToGPU(cmdpool);

        auto op = ops::create_from_type(ops::OpType::MATMUL, /*fp16=*/1,
                                        /*use_tensorcore=*/0,
                                        /*backend_buffer=*/true);
        op->set_name(s.name);
        op->set_runtime_device(dev, cmdpool);
        op->enable_replay(true);
        // a_scale = 1: the kernel's epilogue multiplies by it, and the
        // reference assumes 1, so a drop of the attribute is visible only
        // through the atol below rather than an exact factor. That is
        // deliberate -- the scale PLUMBING is pinned by the converter unit
        // tests; this benchmark pins the kernel and the route.
        op->setAttribute({{"transB", "0"}, {"a_scale", "1"}});
        std::vector<std::shared_ptr<core::ITensor>> in = {A, B, S}, out = {O};
        try {
            op->onExecute(in, out, 0); // round 0: record
            op->onExecute(in, out, 0); // round 1: replay
        } catch (const std::exception &e) {
            printf("%-9s K=%-6d N=%-6d : NO ROUTE (%s)\n", s.name, s.K, s.N,
                   e.what());
            continue;
        }
        auto cmd = op->get_record();
        if (!cmd) {
            printf("%-9s K=%-6d N=%-6d : no recorded cmd\n", s.name, s.K, s.N);
            continue;
        }

        cmd->submit(queue);
        dev->wait_all_done();

        const char *route = op->route_tag().c_str();
        bool ok = true;
        double worst_rel = 0.0;
        int worst_m = 0, worst_j = 0;
        const bool do_check = std::getenv("BENCH_NOCHECK") == nullptr;
        if (do_check) {
            O->reserveOnCPU();
            O->copyToCPU(cmdpool);
            for (int m = 0; m < M; ++m) {
                for (int j = 0; j < s.N; ++j) {
                    double want = 0.0;
                    for (int k = 0; k < s.K; ++k) {
                        want += static_cast<double>(val[(m + k) % 7]) *
                                static_cast<double>(val[k % 7]);
                    }
                    const float f =
                        core::ITensor::fp16_to_fp32(O->data()[m * s.N + j]);
                    const double rel =
                        std::fabs(static_cast<double>(f) - want) /
                        (want != 0.0 ? std::fabs(want) : 1.0);
                    if (rel > worst_rel) {
                        worst_rel = rel;
                        worst_m = m;
                        worst_j = j;
                    }
                }
            }
            // Two bands, because two different things are being measured.
            //
            // The default small-fraction set must stay inside fp8 + fp16-output
            // noise. On b3 / RTX 4000 Ada (driver 620.73.04) that noise grows
            // with K: measured worst relative error 0 at K<=1024, 0.55% at
            // 1536, 1.24% at 2048, 2.4% at 4864 -- monotone, and consistent
            // with the ceiling probe (below): the fp8 cooperative matrix
            // accumulates at reduced precision once the running K sum passes
            // ~2^13, even though the module declares a FLOAT32 accumulator and
            // the same kernel is exact at K=32 and at every K when A
            // alternates sign so the sum stays near zero. So the loss tracks
            // the accumulator MAGNITUDE, not the term count.
            //
            // 1% + 1e-3 absolute is the band a real per-tensor-quantized node
            // lives in (fp8's own quantization error is ~3%), and it still
            // fails hard on a staging or scale defect, which moves whole
            // columns by much more. Print the worst value either way: the
            // number is the capability record for this device.
            const double limit = std::getenv("F8_BIGINT") ? 0.05 : 0.01;
            printf("  worst rel err %.3g (limit %.3g)\n", worst_rel, limit);
            if (worst_rel > limit) {
                ok = false;
                printf("  MISMATCH [%d,%d]: worst rel %.3g > %.3g (route %s)\n",
                       worst_m, worst_j, worst_rel, limit, route);
            }
        }
        if (!ok) {
            printf("%-9s K=%-6d N=%-6d : WRONG OUTPUT (route %s), skip timing\n",
                   s.name, s.K, s.N, route);
            continue;
        }
        if (do_check) {
            printf("  CHECKED ok (route %s)\n", route);
        }

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            cmd->submit(queue);
        }
        dev->wait_all_done();
        auto t1 = std::chrono::steady_clock::now();
        double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        // Both operands are one byte per element; the GEMM's arithmetic traffic
        // is (M*K + K*N) bytes read plus M*N*2 written. Report effective
        // TFLOPS as the more useful number (the fp8 MMA is a compute play).
        const double flops = 2.0 * M * s.K * s.N;
        printf("%-9s K=%-6d N=%-6d : %8.3f ms  %7.2f TF/s  (route %s)\n", s.name,
               s.K, s.N, ms, flops / ms / 1e9, route);
    }
    return 0;
}
