// The mma.sync (legacy HMMA) ceiling on this board, measured two ways from one
// binary and one kernel. Both modes run the SAME 8-independent-accumulator
// kernel; they differ only in what they are compared against:
//
//   ./mma_peak                 standalone absolute TF/s (blocks/thr/iters default)
//   ./mma_peak <blk> <thr> <iters>        ... with explicit launch geometry
//   ./mma_peak cublas [M N K reps]        interleaved against cuBLAS 4096^3
//
// Why both. This part's SM clock swings, so the absolute HMMA peak moves between
// 22 and 44 TF/s run to run -- a standalone number is not comparable to a cuBLAS
// number taken at another moment. `cublas` mode interleaves the two in ONE
// process so both see the same clock window and reports their ratio, which is
// the stable quantity (~3.1x on Thor; 1.55x on Ada, where cuBLAS is HMMA too).
// The standalone mode is the cheap check that needs no cuBLAS at runtime.
//
// The kernel body is kept byte-identical to what launch_cubin loads from
// mma_peak.cubin (entry _Z10peak_indepPfi, 8 chains), so keep the two in sync.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ---- the kernel: 8 INDEPENDENT accumulators so the MMAs are not a dependency
//      chain. This is the real machine ceiling for mma.m16n8k16. ----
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

#if !defined(__CUDA_ARCH__)
// ======================= host driver =======================
// Only the `cublas` mode needs cuBLAS; it is included here (host pass) so a
// `-cubin` build of this file -- which emits device code only -- never sees it.
#include <cublas_v2.h>

static double peak_tf(int blocks, int thr, int iters) {
    float *out; cudaMalloc(&out, 4);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    peak_indep<<<blocks, thr>>>(out, iters); cudaDeviceSynchronize();
    cudaEventRecord(t0); peak_indep<<<blocks, thr>>>(out, iters); cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    double warps = (double)blocks * thr / 32.0, mmas = warps * iters * 8.0;
    return mmas * 4096.0 / ms / 1e9;   // each m16n8k16 = 4096 FLOP
}

#define CB(x) do{cublasStatus_t s_=(x);if(s_){printf("CUBLAS %d line %d\n",(int)s_,__LINE__);return 1;}}while(0)

int main(int argc, char **argv) {
    // Default = standalone peak (backwards compatible: `mma_peak 28 256 60000`).
    const bool interleaved = argc > 1 && !strcmp(argv[1], "cublas");
    if (!interleaved) {
        int blocks = argc > 1 ? atoi(argv[1]) : 192;
        int thr    = argc > 2 ? atoi(argv[2]) : 256;
        int iters  = argc > 3 ? atoi(argv[3]) : 100000;
        printf("blocks=%d thr=%d: %.1f TFLOP/s (independent accumulators)\n",
               blocks, thr, peak_tf(blocks, thr, iters));
        return 0;
    }

    int M = argc > 2 ? atoi(argv[2]) : 4096, N = argc > 3 ? atoi(argv[3]) : 4096,
        K = argc > 4 ? atoi(argv[4]) : 4096;
    int reps = argc > 5 ? atoi(argv[5]) : 12;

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

    // --- mma.sync peak, same geometry the standalone mode defaults to ---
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
#endif
