/* Copyright (c) 2026 junka. All Rights Reserved. */
// End-to-end probe for the PRODUCTION tcgen05 route (core/CudaBridge.cpp's
// gemm_tcgen05), as opposed to gemm_tcgen05_2sm_tma_bench.cpp, which builds its
// OWN tensor maps and launch config and so never exercises the bridge.
//
// This links libvkop and calls vkop::cuda::gemm_tcgen05 exactly as ops/Matmul
// does: real VkBuffers (dmabuf-exported by the device), the bridge's own
// tensor-map encode, its own cuLaunchKernelEx config, its own l2swiz choice.
// Then it checks the result against a CPU reference. So it answers the one
// question the local x86 build cannot: does the whole route produce the right
// numbers on Blackwell?
//
// Run on the board with:
//   VKOP_CUDA_TCGEN05=1 VKOP_CUDA_DIAG=1 ./tcgen05_route_probe [M N K]
// Needs no shader archive: the route never touches SPIR-V (it is libcuda only),
// which is what makes this probe runnable where bench_matmul is not.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "core/CudaBridge.hpp"
#include "core/Tensor.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

namespace {

using vkop::core::Tensor;
using vkop::cuda::GemmDType;
using vkop::cuda::GemmF16;

uint16_t f2h(float f) { return vkop::core::ITensor::fp32_to_fp16(f); }
float h2f(uint16_t h) { return vkop::core::ITensor::fp16_to_fp32(h); }

// Deterministic small-magnitude values: a K-long fp16 dot product of uniform
// [-1,1] stays far from the 65504 ceiling, so a plain fp16 reference is
// accurate enough to catch a wrong tile/index map (which is what this checks --
// not bit-exactness, which the bench already covers at 1e-3 relative).
float val(int i, int salt) {
    unsigned x = (unsigned)(i * 2654435761u + salt * 40503u);
    x ^= x >> 13;
    return ((float)(x % 2001) / 1000.0f) - 1.0f;
}

} // namespace

int main(int argc, char **argv) {
    // Unbuffered: a segfault mid-run must still show how far it got (the first
    // board run died with an empty 0-byte log, which said nothing at all).
    setvbuf(stdout, nullptr, _IONBF, 0);
    int M = argc > 1 ? std::atoi(argv[1]) : 512;
    int N = argc > 2 ? std::atoi(argv[2]) : 512;
    int K = argc > 3 ? std::atoi(argv[3]) : 512;
    printf("start M=%d N=%d K=%d\n", M, N, K);

    printf("creating Vulkan instance...\n");
    auto devices = vkop::VulkanInstance::getVulkanInstance().getPhysicalDevices();
    printf("got %zu physical device(s)\n", devices.size());
    if (devices.empty()) {
        printf("no Vulkan device\n");
        return 2;
    }
    printf("creating VulkanDevice...\n");
    auto dev = std::make_shared<vkop::VulkanDevice>(devices[0]);
    printf("creating VulkanCommandPool...\n");
    auto pool = std::make_shared<vkop::VulkanCommandPool>(dev);
    printf("device: %s\n", dev->getDeviceName().c_str());

    const bool avail = vkop::cuda::tcgen05_available(dev.get());
    const bool elig = vkop::cuda::gemm_tcgen05_eligible(M, N, K);
    printf("tcgen05_available=%d eligible(%d,%d,%d)=%d\n", (int)avail, M, N, K,
           (int)elig);
    if (!avail || !elig) {
        printf("ROUTE NOT TAKEN -- nothing to verify on this device/build\n");
        return 3;
    }

    // A: [M][K] K-fast.  B: [N][K] K-fast (transB=1, the kernel's contract).
    // D: [M][N] N-fast.
    std::vector<uint16_t> hA((size_t)M * K), hB((size_t)N * K);
    for (size_t i = 0; i < hA.size(); ++i) hA[i] = f2h(val((int)i, 1));
    for (size_t i = 0; i < hB.size(); ++i) hB[i] = f2h(val((int)i, 2));

    auto a = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, K});
    auto b = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N, K});
    auto c = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, N});
    a->fillToCPU(hA);
    b->fillToCPU(hB);
    // C must also carry host bytes: copyToGPU() uploads data_->data(), and an
    // unfilled tensor's vector is empty -> nullptr for a buffer with a nonzero
    // element count (that is a segfault, not a zero-fill). The kernel overwrites
    // every element anyway; this is only to have something to upload.
    c->fillToCPU(std::vector<uint16_t>((size_t)M * N, 0));
    // DMABUF EXPORT ONLY HAPPENS IF THE DEVICE WAS CREATED WITH IT ON. That is
    // VKOP_CUDA_TCGEN05 (or VKOP_CUDA_EXPORTABLE) -- checked here so a run that
    // forgot the env var says so instead of silently failing the import.
    if (!dev->allocate_exportable()) {
        printf("device is not allocating exportable buffers -- set "
               "VKOP_CUDA_TCGEN05=1 in the environment\n");
        return 4;
    }
    auto buf_a = a->as_storage_buffer(dev);
    auto buf_b = b->as_storage_buffer(dev);
    auto buf_c = c->as_storage_buffer(dev);
    printf("allocated A/B/C buffers, uploading...\n");
    printf("  uploading A...\n");
    a->copyToGPU(pool);
    printf("  uploading B...\n");
    b->copyToGPU(pool);
    printf("  uploading C...\n");
    c->copyToGPU(pool); // zero/undefined; the kernel overwrites every element
    printf("uploaded\n");

    GemmF16 g;
    g.M = M;
    g.N = N;
    g.K = K;
    g.ks = 1;
    g.dtype = GemmDType::kF16;
    g.trans_b = true; // B is [N][K]
    g.a_buf = buf_a.get();
    g.b_buf = buf_b.get();
    g.c_buf = buf_c.get();

    // Repeat: a single call carries the first-touch cost (dmabuf import, module
    // already loaded by availability's fallback_for, cold L2). The route's real
    // throughput is the steady state, and the diag line prints each call's ms,
    // so the sit-rep is min-of-N -- same method as the bench.
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    printf("calling gemm_tcgen05 x%d...\n", reps);
    bool ran = false;
    for (int r = 0; r < reps; ++r) {
        ran = vkop::cuda::gemm_tcgen05(dev.get(), g);
        if (!ran) {
            printf("  rep %d declined\n", r);
            break;
        }
    }
    printf("gemm_tcgen05 returned %d\n", (int)ran);
    if (!ran) {
        printf("ROUTE DECLINED at run time (see the [cuda] diag lines)\n");
        return 5;
    }

    c->copyToCPU(pool);
    const auto &got = c->data();
    if (got.size() < (size_t)M * N) {
        printf("readback failed (%zu elements)\n", got.size());
        return 6;
    }

    // CPU reference on a subsample (a full O(M*N*K) double loop is minutes at
    // 4096^3 and no more informative -- a tile/index mix-up shows up in every
    // sample). Step the same way the bench does.
    //
    // Two error statistics, because relative error ALONE is misleading here: a
    // random +/-1 dot product at large K frequently lands near zero, and a
    // near-zero denominator turns a tiny absolute error into a large ratio (at
    // 8192^3 raw maxrel reads ~8 while every absolute error is ~1e-2). So the
    // verdict uses an absolute-plus-relative bound, and maxrel is reported
    // alongside the max ABSOLUTE error and the expected accumulation scale
    // (~sqrt(K)/4 for uniform [-1,1]), which is what a corrupt tile would blow.
    long bad = 0, tot = 0;
    double maxrel = 0, maxabs = 0, worst_abs_at = 0;
    for (int i = 0; i < M; i += 16) {
        for (int j = 0; j < N; j += 16) {
            double acc = 0;
            for (int k = 0; k < K; ++k)
                acc += (double)h2f(hA[(size_t)i * K + k]) *
                       (double)h2f(hB[(size_t)j * K + k]);
            const double gv = (double)h2f((got)[(size_t)i * N + j]);
            const double err = std::fabs(gv - acc);
            const double rel = err / (std::fabs(acc) + 1e-9);
            if (rel > maxrel) maxrel = rel;
            if (err > maxabs) {
                maxabs = err;
                worst_abs_at = std::fabs(acc);
            }
            // Absolute + relative bound: a wrong tile (shifted indexing, a
            // swapped operand, a bad tensor map) produces errors of the order
            // of the accumulation itself, never 5% + 1.
            if (err > 0.05 * std::fabs(acc) + 1.0) ++bad;
            ++tot;
        }
    }
    // fp16 inputs with fp32-accumulated MMA: the reference's own error is
    // ~sqrt(K)*2^-11 of the operand scale, so a maxabs well under sqrt(K)/4
    // means the result is the arithmetic, not a memory mishap.
    const double scale = std::sqrt((double)K) / 4.0;
    printf("CORRECT: samples=%ld bad=%ld maxrel=%.4g maxabs=%.4g "
           "(accum scale ~%.1f, worst sample |acc|~%.3g)\n",
           tot, bad, maxrel, maxabs, scale, worst_abs_at);
    printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
