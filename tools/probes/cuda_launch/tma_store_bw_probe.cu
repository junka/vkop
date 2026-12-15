// Is the v25 epilogue's TMA-store shape the reason 8192^3 exposes ~1.6 ms?
//
// The kernel stores a 128x256 accumulator half as FOUR boxes of {N:64, M:128},
// i.e. 128 rows of 128 contiguous bytes at a 16 KiB row stride. This probe
// writes the same [M][N] fp16 matrix with the same row count but different box
// widths, to separate "128 B rows are slow" from "the copy engine contends with
// the mainloop's loads".
//
// Every config writes exactly the same bytes to the same addresses; only the box
// width changes.
//
//   tma_store_bw_probe <M> <N> <boxwidth> [reps]
//
// Pure runtime API build (one .cu, SASS embedded):
//   nvcc -arch=sm_101a -std=c++17 -o probe tma_store_bw_probe.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>

// Each CTA walks `nband` 128-row bands (persistent style) so the probe can be
// run with FEW CTAs while still writing the whole matrix -- that is the config
// the GEMM kernel actually runs in (2 CTAs per cluster, 5-7 clusters on a 14-SM
// part), and it is the one that exposes per-issue latency instead of bandwidth.
__global__ void __launch_bounds__(128) tma_store_kernel(const __grid_constant__ CUtensorMap td,
                                                       int Ntotal, int bw, int nband) {
    extern __shared__ __align__(128) unsigned char smem[];
    __half *s = (__half *)smem;
    for (int i = threadIdx.x; i < 128 * 256; i += blockDim.x)
        s[i] = __float2half((float)(i & 1023));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x != 0) return;

    // This CTA owns bands blockIdx.x, blockIdx.x+gridDim.x, ... (all of N).
    for (int b = blockIdx.x; b < nband; b += gridDim.x) {
        const int y = 128 * b;
        for (int c = 0; c < Ntotal; c += bw)
            asm volatile(
                "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n" ::
                    "l"(&td), "r"(c), "r"(y), "r"((unsigned)__cvta_generic_to_shared(s))
                : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int M = argc > 1 ? atoi(argv[1]) : 8192;
    int N = argc > 2 ? atoi(argv[2]) : 8192;
    int bw = argc > 3 ? atoi(argv[3]) : 64;
    int reps = argc > 4 ? atoi(argv[4]) : 10;
    int nctas = argc > 5 ? atoi(argv[5]) : (M / 128);
    if (N % bw) { printf("N %% bw must be 0\n"); return 1; }

    size_t cN = (size_t)M * N;
    void *dC = nullptr;
    if (cudaMalloc(&dC, cN * 2)) { printf("malloc failed\n"); return 1; }
    cudaMemset(dC, 0, cN * 2);

    // D tensor map: [M][N] N-fast, box {N:bw, M:128}, SWIZZLE_NONE, L2 promote 128B.
    CUtensorMap td;
    {
        cuuint64_t gd[2] = {(cuuint64_t)N, (cuuint64_t)M};
        cuuint64_t sd[1] = {(cuuint64_t)N * 2};
        cuuint32_t bd[2] = {(cuuint32_t)bw, (cuuint32_t)128};
        cuuint32_t st[2] = {1, 1};
        CUresult r = cuTensorMapEncodeTiled(&td, (CUtensorMapDataType)6, 2, dC, gd, sd, bd, st,
                                            (CUtensorMapInterleave)0, (CUtensorMapSwizzle)0,
                                            (CUtensorMapL2promotion)2, (CUtensorMapFloatOOBfill)0);
        if (r) { printf("encode D failed %d\n", (int)r); return 3; }
    }

    const int smem = 128 * 256 * 2;
    cudaError_t ae = cudaFuncSetAttribute((const void *)tma_store_kernel,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (ae) { printf("funcSetAttribute %s\n", cudaGetErrorString(ae)); return 3; }

    const int nband = M / 128;
    tma_store_kernel<<<nctas, 128, smem>>>(td, N, bw, nband);
    printf("launch ctas=%d bands=%d box={N:%d,M:128} rowbytes=%d\n", nctas, nband, bw, bw * 2);
    cudaError_t le = cudaDeviceSynchronize();
    if (le) { printf("launch err %s\n", cudaGetErrorString(le)); return 2; }

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e9f;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0);
        tma_store_kernel<<<nctas, 128, smem>>>(td, N, bw, nband);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    double gb = (double)cN * 2 / 1e9;
    printf("  %dx%d ctas=%-3d box N=%-4d rowbytes=%-4d : %8.4f ms  %6.1f GB/s\n",
           M, N, nctas, bw, bw * 2, best, gb / (best / 1e3));
    cudaFree(dC);
    return 0;
}
