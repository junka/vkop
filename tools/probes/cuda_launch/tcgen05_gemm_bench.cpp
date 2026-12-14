// Host driver for the tcgen05 GEMM cubin: load it through libcuda (bypassing the
// PTX JIT that refuses tcgen05), check it against a CPU reference, then time it
// INTERLEAVED with cuBLAS in one process so both see the same SM clock (this
// part throttles; only the ratio is stable). Aarch64 + cross-compiled for Thor.
//
//   tcgen05_gemm_bench <cubin> <M> <N> <K> [reps]
//
// Reports, at 128x128-tiled shapes: correctness (max abs err vs CPU), the
// tcgen05 kernel's ms/TF-s, cuBLAS's ms/TF-s in the same window, and the ratio.
#include <cuda.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)
#define CUBLAS(x) do{cublasStatus_t s_=(x);if(s_){printf("CUBLAS %s=%d line %d\n",#x,(int)s_,__LINE__);return 2;}}while(0)

int main(int argc, char **argv) {
    const char *cub = argc > 1 ? argv[1] : "gemm_tcgen05.cubin";
    int M = argc > 2 ? atoi(argv[2]) : 4096;
    int N = argc > 3 ? atoi(argv[3]) : 4096;
    int K = argc > 4 ? atoi(argv[4]) : 4096;
    int reps = argc > 5 ? atoi(argv[5]) : 20;
    // optional: entry name (argv[6]) and dynamic smem bytes (argv[7]) so the
    // same driver runs the single-stage (32 KiB) and pipelined (64 KiB) kernels.
    const char *entry = argc > 6 ? argv[6] : "vkop_tcgen05_gemm_f16";
    int smem = argc > 7 ? atoi(argv[7]) : 32768;
    if (M % 128 || N % 128) { printf("M,N must be %%128\n"); return 1; }

    DRV(cuInit(0));
    CUdevice dev; DRV(cuDeviceGet(&dev, 0));
    CUcontext ctx; DRV(cuCtxCreate(&ctx, 0, dev));

    // 16-bit inputs in [0,1), small K so fp32 accumulation keeps every value
    // exactly representable? No -- just a small deterministic pattern and check
    // against an fp32 CPU reference with a tolerance.
    size_t aN = (size_t)M * K, bN = (size_t)K * N, cN = (size_t)M * N;
    std::vector<__half> hA(aN), hB(bN), hC(cN);
    srand(1234);
    auto rnd = [] { return __float2half((float)(rand() % 1000) / 1000.0f - 0.5f); };
    for (size_t i = 0; i < aN; ++i) hA[i] = rnd();
    for (size_t i = 0; i < bN; ++i) hB[i] = rnd();

    CUdeviceptr dA, dB, dC;
    DRV(cuMemAlloc(&dA, aN * 2));
    DRV(cuMemAlloc(&dB, bN * 2));
    DRV(cuMemAlloc(&dC, cN * 2));
    DRV(cuMemcpyHtoD(dA, hA.data(), aN * 2));
    DRV(cuMemcpyHtoD(dB, hB.data(), bN * 2));
    DRV(cuMemsetD8(dC, 0, cN * 2));

    CUmodule mod; DRV(cuModuleLoad(&mod, cub));
    CUfunction fn; DRV(cuModuleGetFunction(&fn, mod, entry));
    // opt into exactly the dynamic smem this launch needs (setting it to the
    // device max 232448 fails on Thor with INVALID_VALUE; the launch requests a
    // specific size anyway).
    DRV(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
    int aM = M, aN2 = N, aK = K;
    // optional L2-raster group sizes (argv[8], argv[9]); 0 = plain row-major.
    int aGM = argc > 8 ? atoi(argv[8]) : 0;
    int aGN = argc > 9 ? atoi(argv[9]) : 0;
    // output-tile edge (argv[10]): 128 (default) or 256. argv[11] optionally
    // overrides the M-tile height when it differs from the N-tile width (e.g.
    // a 128x256 kernel: tile=256, mtile=128).
    int tile = argc > 10 ? atoi(argv[10]) : 128;
    int mtile = argc > 11 ? atoi(argv[11]) : tile;
    if (aGM && aGN && ((M / mtile) % aGM || (N / tile) % aGN)) {
        printf("grid %dx%d not divisible by group %dx%d\n",
               N / tile, M / mtile, aGM, aGN);
        return 1;
    }
    void *params[] = {&dA, &dB, &dC, &aM, &aN2, &aK, &aGM, &aGN};
    dim3 grid(N / tile, M / mtile, 1);

    // one launch (warmup), sync
    CUresult lr = cuLaunchKernel(fn, grid.x, grid.y, 1, 128, 1, 1, smem, 0, params, 0);
    printf("launch=%d grid=(%d,%d)\n", (int)lr, grid.x, grid.y);
    DRV(cuCtxSynchronize());

    // ---- correctness: read C, compare to CPU fp32 reference on a sample ----
    std::vector<__half> hCout(cN);
    DRV(cuMemcpyDtoH(hCout.data(), dC, cN * 2));
    // sample rows/cols to keep the CPU check cheap on big shapes
    int checkRows = M < 256 ? M : 256, checkCols = N < 256 ? N : 256;
    double maxerr = 0; long bad = 0, tot = 0;
    long badCol[256] = {0}, badRow[256] = {0};
    for (int i = 0; i < checkRows; i += 16) {
        for (int j = 0; j < checkCols; j += 16) {
            double acc = 0;
            for (int kk = 0; kk < K; ++kk)
                acc += __half2float(hA[(size_t)i * K + kk]) *
                       __half2float(hB[(size_t)kk * N + j]);
            double got = __half2float(hCout[(size_t)i * N + j]);
            double e = std::fabs(got - acc);
            // tolerance: fp32 sum of ~K terms, then rounded to fp16
            if (e > 0.02 * std::fabs(acc) + 1.0) {
                bad++; if (e > maxerr) maxerr = e;
                badCol[j]++; badRow[i]++;
            }
            tot++;
        }
    }
    printf("CORRECT: samples=%ld bad=%ld maxerr=%.4f\n", tot, bad, maxerr);
    // diagnostic dump: a few points at the top-left tile
    printf("DIAG (i,j: got vs acc):\n");
    int shown = 0;
    for (int i = 0; i < checkRows && shown < 8; i += 16)
        for (int j = 0; j < checkCols && shown < 8; j += 16, ++shown) {
            double acc = 0;
            for (int kk = 0; kk < K; ++kk)
                acc += __half2float(hA[(size_t)i * K + kk]) *
                       __half2float(hB[(size_t)kk * N + j]);
            printf("  (%3d,%3d): got=%8.3f acc=%8.3f%s\n", i, j,
                   __half2float(hCout[(size_t)i * N + j]), acc,
                   std::fabs(__half2float(hCout[(size_t)i * N + j]) - acc) >
                           0.02 * std::fabs(acc) + 1.0 ? "  BAD" : "");
        }
    // dump the first few actually-bad points (not just a grid)
    printf("BAD points (first 12):\n");
    int bshown = 0;
    for (int i = 0; i < checkRows && bshown < 12; i += 16)
        for (int j = 0; j < checkCols && bshown < 12; j += 16) {
            double acc = 0;
            for (int kk = 0; kk < K; ++kk)
                acc += __half2float(hA[(size_t)i * K + kk]) *
                       __half2float(hB[(size_t)kk * N + j]);
            double got = __half2float(hCout[(size_t)i * N + j]);
            if (std::fabs(got - acc) > 0.02 * std::fabs(acc) + 1.0) {
                printf("  (%3d,%3d): got=%8.3f acc=%8.3f err=%.3f%s\n", i, j,
                       got, acc, std::fabs(got - acc),
                       std::fabs(got) < 1e-6 ? "  ZERO" : "");
                bshown++;
            }
        }
    // which sampled rows/cols are clean?
    printf("bad-by-row (first 8 sampled): ");
    for (int i = 0; i < checkRows && i < 128; i += 16) printf("r%d=%ld ", i, badRow[i]);
    printf("\nbad-by-col (first 8 sampled): ");
    for (int j = 0; j < checkCols && j < 128; j += 16) printf("c%d=%ld ", j, badCol[j]);
    printf("\n");
    // half-split: are errors in the first N/2 columns (tile_n==0) or second?
    if (N >= 256) {
        long first = 0, second = 0;
        for (int i = 0; i < checkRows; i += 16)
            for (int j = 0; j < N; j += 16) {
                double acc = 0;
                for (int kk = 0; kk < K; ++kk)
                    acc += __half2float(hA[(size_t)i * K + kk]) *
                           __half2float(hB[(size_t)kk * N + j]);
                double got = __half2float(hCout[(size_t)i * N + j]);
                if (std::fabs(got - acc) > 0.02 * std::fabs(acc) + 1.0) {
                    if (j < N / 2) first++; else second++;
                }
            }
        printf("bad split: cols[0,%d)=%ld  cols[%d,%d)=%ld\n", N / 2, first, N / 2, N, second);
    }

    // PERMUTATION probe on one 128x128 tile (M==N==128): for each bad output
    // C[i][j], find (a,b) with acc[a][b] == got. Reveals TMEM<->C mapping bug.
    if (M == 128 && N == 128) {
        printf("PERM (i,j) -> (row,col) of matching acc, first 16:\n");
        int pshown = 0;
        for (int i = 0; i < 128 && pshown < 16; ++i)
            for (int j = 0; j < 128 && pshown < 16; ++j) {
                double got = __half2float(hCout[(size_t)i * N + j]);
                double acc = 0;
                for (int kk = 0; kk < K; ++kk)
                    acc += __half2float(hA[(size_t)i * K + kk]) *
                           __half2float(hB[(size_t)kk * N + j]);
                if (std::fabs(got - acc) <= 0.02 * std::fabs(acc) + 1.0) continue;
                // search for match
                int found = 0;
                for (int a = 0; a < 128 && !found; ++a)
                    for (int b = 0; b < 128 && !found; ++b) {
                        double av = 0;
                        for (int kk = 0; kk < K; ++kk)
                            av += __half2float(hA[(size_t)a * K + kk]) *
                                  __half2float(hB[(size_t)kk * N + b]);
                        if (std::fabs(got - av) <= 0.02 * std::fabs(av) + 1.0) {
                            printf("  C(%3d,%3d)=%7.3f == acc(%3d,%3d)=%7.3f\n",
                                   i, j, got, a, b, av);
                            found = 1;
                        }
                    }
                if (!found) printf("  C(%3d,%3d)=%7.3f acc(%3d,%3d)=%7.3f  NO-MATCH\n",
                                   i, j, got, i, j, acc);
                pshown++;
            }
    }

    // ---- timing: tcgen05 vs cuBLAS, interleaved, min-of-N ----
    cublasLtHandle_t lt; CUBLAS(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t op; CUBLAS(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    cublasLtMatrixLayout_t Ad, Bd, Cd;
    CUBLAS(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16F, M, K, K)); // A[M,K] ld=K
    CUBLAS(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16F, K, N, N)); // B[K,N] ld=N
    CUBLAS(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16F, M, N, N));
    float alpha = 1.f, beta = 0.f;

    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0);
    float bestTc = 1e9f, bestCb = 1e9f;
    bool cublasOk = true;
    for (int r = 0; r < reps; ++r) {
        // tcgen05  (record time around a single launch)
        cuEventRecord(e0, 0);
        cuLaunchKernel(fn, grid.x, grid.y, 1, 128, 1, 1, smem, 0, params, 0);
        cuEventRecord(e1, 0); cuEventSynchronize(e1);
        float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < bestTc) bestTc = ms;
        // cuBLAS (tolerate unsupported shapes: still report the tcgen05 time)
        if (cublasOk) {
            cuEventRecord(e0, 0);
            cublasStatus_t cs = cublasLtMatmul(lt, op, &alpha, (const void *)dB, Bd, (const void *)dA, Ad,
                                  &beta, (void *)dC, Cd, (void *)dC, Cd, nullptr, nullptr, 0, 0);
            cuEventRecord(e1, 0); cuEventSynchronize(e1);
            if (cs != CUBLAS_STATUS_SUCCESS) { printf("  (cuBLAS unsupported here: status %d)\n", (int)cs); cublasOk = false; }
            else { cuEventElapsedTime(&ms, e0, e1); if (ms < bestCb) bestCb = ms; }
        }
    }
    double flops = 2.0 * M * N * K;
    double tcTf = flops / bestTc / 1e9, cbTf = flops / bestCb / 1e9;
    printf("interleaved, same clock window (min of %d):\n", reps);
    printf("  tcgen05 f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M, N, K, bestTc, tcTf);
    if (cublasOk) {
        printf("  cuBLAS  f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M, N, K, bestCb, cbTf);
        printf("  tcgen05 / cuBLAS = %.2fx   (%.0f%% of cuBLAS)\n", tcTf / cbTf,
               100.0 * tcTf / cbTf);
    } else {
        printf("  (cuBLAS timing unavailable for this shape)\n");
    }
    (void)aN2;
    return 0;
}
