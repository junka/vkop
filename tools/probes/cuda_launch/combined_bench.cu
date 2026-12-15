// Clock-controlled comparison: cuBLAS (tcgen05 path) vs a plain mma.sync (HMMA)
// kernel, interleaved round-robin in ONE process so both see the same SM clock on
// this thermally-throttled shared part. Reports the per-kernel minimum AND the
// ratio, because only the ratio is stable run to run (the SM clock swings under
// load). README's "cuBLAS 132.6 vs mma.sync 22.8 = 5.8x" comes from here.
//
// Self-contained: the mma.sync peak kernel is in this TU (same body as
// mma_peak.cu), so there is no external cubin to keep in sync and no mangled
// symbol to guess. Everything goes through the runtime API -- an earlier version
// built a driver context with cuCtxCreate while cuBLAS used the runtime's, and
// the two poked different contexts.
//
//   ./combined_bench [M] [N] [K] [reps]
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CB(x) do{cublasStatus_t s_=(x);if(s_){printf("CUBLAS %d line %d\n",(int)s_,__LINE__);return 1;}}while(0)

// ---- mma.sync peak: 8 independent accumulators so the MMAs are not a
//      dependency chain. This is the real m16n8k16 machine ceiling. ----
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__global__ void peak_indep(float *out, int iters) {
    float d[8][4]; unsigned a[4] = {threadIdx.x, 1, 2, 3}, b[2] = {4, 5};
    #pragma unroll
    for (int i = 0; i < 8; i++) { d[i][0] = d[i][1] = d[i][2] = d[i][3] = 0.f; }
    for (int it = 0; it < iters; ++it)
        #pragma unroll
        for (int i = 0; i < 8; i++) mma(d[i], a, b);
    float s = 0; for (int i = 0; i < 8; i++) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    if (threadIdx.x == 999) out[0] = s;   // never true: keeps s live, no real store
}

int main(int c, char **v) {
    int M = c > 1 ? atoi(v[1]) : 4096, N = c > 2 ? atoi(v[2]) : 4096,
        K = c > 3 ? atoi(v[3]) : 4096;
    int reps = c > 4 ? atoi(v[4]) : 12;

    // --- cuBLAS ---
    cublasHandle_t h; CB(cublasCreate(&h));
    float one = 1.f, zero = 0.f;
    __half *A, *B, *C;
    if (cudaMalloc(&A, (size_t)M * K * 2)) { printf("malloc A\n"); return 1; }
    if (cudaMalloc(&B, (size_t)K * N * 2)) { printf("malloc B\n"); return 1; }
    if (cudaMalloc(&C, (size_t)M * N * 2)) { printf("malloc C\n"); return 1; }
    cudaMemset(A, 0, (size_t)M * K * 2); cudaMemset(B, 0, (size_t)K * N * 2);
    auto cublas_run = [&] {
        cublasStatus_t s_ = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B,
                                         CUDA_R_16F, N, A, CUDA_R_16F, K, &zero, C,
                                         CUDA_R_16F, N, CUDA_R_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (s_) printf("CUBLAS %d\n", (int)s_);
    };

    // --- mma.sync peak (runtime API: the kernel is registered in this TU) ---
    float *pout; cudaMalloc(&pout, 4);
    int iters = 60000, blocks = 28, thr = 256;
    auto peak_run = [&] { peak_indep<<<blocks, thr>>>(pout, iters); };

    for (int w = 0; w < 3; w++) { cublas_run(); peak_run(); }   // warm both
    cudaDeviceSynchronize();

    // Interleave per rep so both see the same clock window.
    double bestCb = 1e9, bestPk = 1e9;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int r = 0; r < reps; r++) {
        float ms;
        cudaEventRecord(e0); cublas_run(); cudaEventRecord(e1);
        cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); if (ms < bestCb) bestCb = ms;

        cudaEventRecord(e0); peak_run(); cudaEventRecord(e1);
        cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); if (ms < bestPk) bestPk = ms;
    }
    double cbTf = 2.0 * M * N * K / bestCb / 1e9;
    double warps = (double)blocks * thr / 32.0;
    double pkTf = warps * iters * 8.0 * 4096.0 / bestPk / 1e9;
    printf("interleaved, same clock window (%d reps, min):\n", reps);
    printf("  cuBLAS f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M, N, K, bestCb, cbTf);
    printf("  mma.sync peak (%d blk): %8.3f ms  %6.1f TF/s\n", blocks, bestPk, pkTf);
    printf("  ratio cuBLAS/mma.sync = %.2fx\n", cbTf / pkTf);
    return 0;
}
