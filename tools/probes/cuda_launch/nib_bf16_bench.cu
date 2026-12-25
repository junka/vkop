// Direct-launch timing harness for the shipped int4 x bf16 nibble GEMM
// (vkop_gemm_int4_bf16_swz). Same kernel source as the bridge embeds; lets
// ncu / cudaEvent profile one dispatch at the H3 shapes without the Vulkan
// graph around it.
//
//   nib_bf16_bench <M> <N> <K> [iters] [l2swiz]
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/gemm_f16_swz.cu"

static unsigned long long st = 0x9e3779b97f4a7c15ull;
static unsigned rnd() {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    return static_cast<unsigned>(st >> 16);
}
static float small() { return (static_cast<int>(rnd() % 2001) - 1000) * 5e-4f; }

int main(int argc, char **argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 1024;
    const int N = argc > 2 ? std::atoi(argv[2]) : 7168;
    const int K = argc > 3 ? std::atoi(argv[3]) : 5376;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 20;
    const int l2swiz = argc > 5 ? std::atoi(argv[5]) : 16;
    const int GRP = 64;
    const int ngrp = K / GRP;
    std::vector<__nv_bfloat16> hA(static_cast<size_t>(M) * K);
    for (auto &v : hA) v = __float2bfloat16(small());
    std::vector<unsigned char> hB(static_cast<size_t>(K) * (N / 2));
    for (auto &v : hB) {
        const unsigned lo = rnd() & 15, hi = rnd() & 15;
        v = static_cast<unsigned char>(lo | (hi << 4));
    }
    std::vector<float> hS(static_cast<size_t>(ngrp) * N);
    for (auto &v : hS) v = 0.5f + (rnd() % 8) / 8.0f;
    __nv_bfloat16 *dA = nullptr, *dC = nullptr;
    unsigned char *dB = nullptr;
    float *dS = nullptr;
    cudaMalloc(&dA, static_cast<size_t>(M) * K * 2);
    cudaMalloc(&dB, static_cast<size_t>(K) * (N / 2));
    cudaMalloc(&dS, hS.size() * 4);
    cudaMalloc(&dC, static_cast<size_t>(M) * N * 2);
    cudaMemcpy(dA, hA.data(), static_cast<size_t>(M) * K * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), static_cast<size_t>(K) * (N / 2),
               cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size() * 4, cudaMemcpyHostToDevice);
    const dim3 g(N / 128, (M + 127) / 128, 1);
    for (int i = 0; i < 3; ++i)
        vkop_gemm_int4_bf16_swz<<<g, WARPS * 32, 46080>>>(
            dA, dB, nullptr, dC, reinterpret_cast<const unsigned char *>(dS),
            nullptr, M, N, K, K / BK, 1, l2swiz, GRP);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        printf("err %s\n", cudaGetErrorString(e));
        return 1;
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i)
        vkop_gemm_int4_bf16_swz<<<g, WARPS * 32, 46080>>>(
            dA, dB, nullptr, dC, reinterpret_cast<const unsigned char *>(dS),
            nullptr, M, N, K, K / BK, 1, l2swiz, GRP);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    ms /= iters;
    const double flop = 2.0 * M * N * K;
    printf("M=%d N=%d K=%d l2=%d grid=(%d,%d) avg=%.3f ms  %.1f TF/s\n", M, N,
           K, l2swiz, g.x, g.y, ms, flop / ms * 1e-9);
    return 0;
}
