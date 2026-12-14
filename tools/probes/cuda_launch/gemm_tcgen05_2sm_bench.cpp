// Host driver for the pipelined 2-CTA-cluster tcgen05 GEMM
// (kernels/gemm_tcgen05_2sm.cu). Each cluster of 2 CTAs computes one 256x256
// output tile; grid is (2, N/256, M/256) with cluster dim (2,1,1). Loads the
// cubin through libcuda (the PTX JIT refuses tcgen05), checks C against a CPU
// fp32 reference, then times the kernel INTERLEAVED with cuBLAS so both see the
// same SM clock (only the ratio is stable; absolute TF/s throttles).
//
//   gemm_tcgen05_2sm_bench <cubin> <M> <N> <K> [reps]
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
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char *cub = argc > 1 ? argv[1] : "gemm_tcgen05_2sm.cubin";
    int M = argc > 2 ? atoi(argv[2]) : 4096;
    int N = argc > 3 ? atoi(argv[3]) : 4096;
    int K = argc > 4 ? atoi(argv[4]) : 4096;
    int reps = argc > 5 ? atoi(argv[5]) : 20;
    int flags = argc > 6 ? atoi(argv[6]) : 0; // bit0: skip post-stage cluster barrier
    // optional: entry (argv[7]), output tile N (argv[8], default 256), smem (argv[9])
    const char *entry = argc > 7 ? argv[7] : "vkop_tcgen05_gemm_f16_2sm";
    const int kM = 256, kN = argc > 8 ? atoi(argv[8]) : 256;
    if (M % kM || N % kN) { printf("M%%%d and N%%%d required\n", kM, kN); return 1; }

    // smem: default is the 256x256 pair (A0,A1,B0,B1 = 64 KiB) + 1024 slack;
    // the 256x512 kernel needs A0,A1 + 2 atoms x (B0,B1) = 96 KiB + 1024.
    const int smem = argc > 9 ? atoi(argv[9]) : (kN == 512 ? 6 * 16384 + 1024 : 4 * 16384 + 1024);

    DRV(cuInit(0));
    CUdevice dev; DRV(cuDeviceGet(&dev, 0));
    CUcontext ctx; DRV(cuCtxCreate(&ctx, 0, dev));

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
    DRV(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));

    int aM = M, aN2 = N, aK = K;
    void *params[] = {&dA, &dB, &dC, &aM, &aN2, &aK, &flags};

    // grid (2, N/256, M/256); cluster dim (2,1,1) pairs consecutive x-CTAs.
    CUlaunchAttribute attr[1];
    attr[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attr[0].value.clusterDim.x = 2; attr[0].value.clusterDim.y = 1; attr[0].value.clusterDim.z = 1;
    CUlaunchConfig cfg;
    cfg.gridDimX = 2; cfg.gridDimY = N / kN; cfg.gridDimZ = M / kM;
    cfg.blockDimX = 128; cfg.blockDimY = 1; cfg.blockDimZ = 1;
    cfg.sharedMemBytes = smem; cfg.hStream = 0;
    cfg.attrs = attr; cfg.numAttrs = 1;

    auto launch = [&]() { return cuLaunchKernelEx(&cfg, fn, params, nullptr); };
    CUresult lr = launch();
    printf("launch=%d grid=(%d,%d,%d) cluster=(2,1,1) smem=%d flags=%d\n",
           (int)lr, cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ, smem, flags);
    if (lr) return 2;
    DRV(cuCtxSynchronize());

    std::vector<__half> hCout(cN);
    DRV(cuMemcpyDtoH(hCout.data(), dC, cN * 2));
    int checkRows = M < 256 ? M : 256, checkCols = N < 256 ? N : 256;
    double maxerr = 0; long bad = 0, tot = 0;
    for (int i = 0; i < checkRows; i += 16)
        for (int j = 0; j < checkCols; j += 16) {
            double acc = 0;
            for (int kk = 0; kk < K; ++kk)
                acc += __half2float(hA[(size_t)i * K + kk]) * __half2float(hB[(size_t)kk * N + j]);
            double got = __half2float(hCout[(size_t)i * N + j]);
            double e = std::fabs(got - acc);
            if (e > 0.02 * std::fabs(acc) + 1.0) { bad++; if (e > maxerr) maxerr = e; }
            tot++;
        }
    printf("CORRECT: samples=%ld bad=%ld maxerr=%.4f\n", tot, bad, maxerr);

    cublasLtHandle_t lt; CUBLAS(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t op; CUBLAS(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    cublasLtMatrixLayout_t Ad, Bd, Cd;
    CUBLAS(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16F, M, K, K));
    CUBLAS(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16F, K, N, N));
    CUBLAS(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16F, M, N, N));
    float alpha = 1.f, beta = 0.f;

    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0);
    float bestTc = 1e9f, bestCb = 1e9f;
    bool cublasOk = true;
    for (int r = 0; r < reps; ++r) {
        cuEventRecord(e0, 0);
        launch();
        cuEventRecord(e1, 0); cuEventSynchronize(e1);
        float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < bestTc) bestTc = ms;
        if (cublasOk) {
            cuEventRecord(e0, 0);
            cublasStatus_t cs = cublasLtMatmul(lt, op, &alpha, (const void *)dB, Bd, (const void *)dA, Ad,
                                  &beta, (void *)dC, Cd, (void *)dC, Cd, nullptr, nullptr, 0, 0);
            cuEventRecord(e1, 0); cuEventSynchronize(e1);
            if (cs != CUBLAS_STATUS_SUCCESS) { printf("  (cuBLAS unsupported: %d)\n", (int)cs); cublasOk = false; }
            else { cuEventElapsedTime(&ms, e0, e1); if (ms < bestCb) bestCb = ms; }
        }
    }
    double flops = 2.0 * M * N * K;
    double tcTf = flops / bestTc / 1e9, cbTf = flops / bestCb / 1e9;
    printf("interleaved, min of %d:\n", reps);
    printf("  tcgen05 2SM f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M, N, K, bestTc, tcTf);
    if (cublasOk) {
        printf("  cuBLAS      f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M, N, K, bestCb, cbTf);
        printf("  2SM / cuBLAS = %.2fx  (%.0f%%)\n", tcTf / cbTf, 100.0 * tcTf / cbTf);
    }
    // If this is an instrumented kernel, read back its phase timers.
    CUdeviceptr dg; size_t gsz;
    if (cuModuleGetGlobal(&dg, &gsz, mod, "vkop_v4_timing") == CUDA_SUCCESS && gsz >= 4 * 8) {
        unsigned long long tt[4] = {0, 0, 0, 0};
        cuMemcpyDtoH(tt, dg, 4 * 8);
        double smhz = 1.5e9;  // Thor SM ~1.5 GHz (clock64 ticks); ratio-only is fine
        unsigned long long nc = tt[3] ? tt[3] : 1;
        printf("  [v4 timing, 1 cluster] chunks=%llu  per-chunk: "
               "arrival+sync=%.3f us  mma=%.3f us  refill=%.3f us\n",
               tt[3], tt[0] / (double)nc / smhz * 1e6,
               tt[1] / (double)nc / smhz * 1e6, tt[2] / (double)nc / smhz * 1e6);
    }
    return 0;
}
