// Pure-kernel A/B: shipped byte arm (vkop_gemm_s8_swz: fp16 A x int8 B, dequant
// to fp16, mma.m16n8k16) against the new int8xint8 arm (vkop_gemm_s8x8_swz,
// mma.m16n8k32). Same tile, grid, block, smem bytes where they match, same
// warm-up and timing loop, so the delta is the kernel.
#include <cstdio>
#include <cuda_fp16.h>

#include "kernels/gemm_f16_swz.cu"

struct Shape { int M, N, K; };

static const float kAScale = 0.0172f;

template <class F>
static float timeit(F fn, const Shape &s, int reps) {
    for (int i = 0; i < 3; i++) fn();
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(e0);
        fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best;
}

int main() {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    printf("%s  (byte arm smem %d, s8x8 smem %d)\n", p.name, 49152,
           S8_SMEM_BYTES);

    // The shapes that matter: Qwen3-2B-ish projections, lm_head, and squares.
    Shape shapes[] = {{256, 2048, 2048}, {256, 3072, 2048}, {256, 4096, 2048},
                      {256, 5120, 2048}, {256, 6144, 2048}, {256, 8192, 2048},
                      {512, 3072, 2048}, {512, 4096, 2048}, {512, 6144, 2048},
                      {512, 8192, 2048}, {1024, 4096, 1024}, {1024, 4096, 8192},
                      {128, 4096, 4096}, {2048, 4096, 4096}, {4096, 2048, 2048}};
    printf("%-22s %11s %11s %9s %9s %9s\n", "shape", "s8_w ms", "s8x8 ms",
           "s8_w TOPS", "s8x8 TOPS", "x");
    for (const Shape &s : shapes) {
        const size_t neA = (size_t)s.M * s.K, neB = (size_t)s.N * s.K;
        __half *dAf; signed char *dA8, *dB8; unsigned char *dBb;
        float *dS; __half *dC;
        cudaMalloc((void **)&dAf, neA * 2);
        cudaMalloc((void **)&dA8, neA);
        cudaMalloc((void **)&dB8, neB);       // [N][K]
        cudaMalloc((void **)&dBb, neB);       // [K][N]
        cudaMalloc((void **)&dS, s.N * sizeof(float));
        cudaMalloc((void **)&dC, (size_t)s.M * s.N * 2);
        cudaMemset(dAf, 0x3c, neA * 2);
        cudaMemset(dA8, 3, neA);
        cudaMemset(dB8, 5, neB);
        cudaMemset(dBb, 5, neB);
        cudaMemset(dS, 0, s.N * sizeof(float));
        const int reps = s.M * s.N * s.K > 400000000 ? 10 : 30;

        // The engine's rule: split K until (N/128)*(M/128)*ks >= 96 blocks.
        const long blk1 = (long)(s.N / 128) * (long)(s.M / 128);
        int ks = 1;
        if (blk1 < 96) {
            for (int c = 8; c >= 2; c--)
                if (blk1 * c >= 96 && (s.K / BK) >= c) { ks = c; break; }
        }
        // Fused split-K counters (zeroed once) + quantized fp32 plane.
        const size_t tiles = (size_t)(s.N / 128) * (size_t)(s.M / 128);
        const size_t ws_bytes =
            tiles * sizeof(unsigned) + (size_t)s.M * s.N * sizeof(float);
        float *dWs = nullptr;
        if (ks > 1) {
            cudaMalloc((void **)&dWs, ws_bytes);
            cudaMemset(dWs, 0, tiles * sizeof(unsigned));
            cudaDeviceSynchronize();
        }
        auto shipped = [&](int kk) {
            vkop_gemm_s8_swz<<<dim3(s.N / 128, s.M / 128, kk), WARPS * 32,
                               49152>>>(dAf, dBb, dWs, dC, dS, s.M, s.N, s.K,
                                        s.K / BK / kk, kk, 16);
        };
        const float t_shipped = timeit([&] { shipped(ks); }, s, reps);
        const float t_shipped1 = timeit([&] { shipped(1); }, s, reps);
        const float t_s8x8 = timeit([&] {
            vkop_gemm_s8x8_swz<<<dim3(s.N / kS8BN, s.M / kS8BM, 1), WARPS * 32,
                                 S8_SMEM_BYTES>>>(dA8, dB8, nullptr, dC, dS,
                                                  kAScale, s.M, s.N, s.K,
                                                  s.K / kS8BK, 1, 16);
        }, s, reps);
        const double fl = 2.0 * s.M * s.N * s.K;
        printf("%5d x %6d x %5d  s8 ks=%d %7.3f | s8 ks=1 %7.3f | s8x8 %7.3f |"
               " vs s8eng %6.3f | vs s8ks1 %6.3f\n", s.M, s.N, s.K, ks,
               t_shipped, t_shipped1, t_s8x8, t_s8x8 / t_shipped,
               t_s8x8 / t_shipped1);
        if (dWs) cudaFree(dWs);
        cudaFree(dAf); cudaFree(dA8); cudaFree(dB8); cudaFree(dBb);
        cudaFree(dS); cudaFree(dC);
    }
    return 0;
}
