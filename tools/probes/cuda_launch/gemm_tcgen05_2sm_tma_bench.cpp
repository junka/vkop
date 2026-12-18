// Host driver for a TMA + tcgen05 2SM cluster kernel. Builds the tensor maps
// (A, B, and for the newer kernels a TMA-store descriptor td), launches through
// libcuda with the CUtensorMaps as __grid_constant__ params, checks against a
// CPU fp32 reference, then times interleaved with cuBLAS.
//
// It dispatches on the ENTRY NAME (argv[7]): the shipped 2SM kernel
// (kernels/gemm_tcgen05_2sm.cu, vkop_tcgen05_gemm_f16_2sm) gets 256 threads, the
// persistent grid and a 9-parameter list; the older v5/v8 shapes get 7 or 8
// params. The defaults point at the shipped kernel, the only one still in the tree.
//
//   gemm_tcgen05_2sm_tma_bench <cubin> <M> <N> <K> [reps] [l2swiz] [entry] [smem]
#include <cuda.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)
#define CUBLAS(x) do{cublasStatus_t s_=(x);if(s_){printf("CUBLAS %s=%d line %d\n",#x,(int)s_,__LINE__);return 2;}}while(0)

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char *cub = argc > 1 ? argv[1] : "v25s5.cubin";
    int M = argc > 2 ? atoi(argv[2]) : 4096;
    int N = argc > 3 ? atoi(argv[3]) : 4096;
    int K = argc > 4 ? atoi(argv[4]) : 4096;
    int reps = argc > 5 ? atoi(argv[5]) : 20;
    int l2swiz = argc > 6 ? atoi(argv[6]) : 0;
    const char *entry = argc > 7 ? argv[7] : "vkop_tcgen05_gemm_f16_2sm";
    const int kM = 256, kN = 256, kBK = 64, kMhalf = 128, kNhalf = 128;
    // The persistent 2SM kernels: the shipped `_2sm` entry and the retired `v25`
    // name (same cubin shape). Older v5/v8/v23 entries are non-persistent.
    const bool isV25 = strstr(entry, "v25") != nullptr ||
                       (strstr(entry, "_2sm") != nullptr &&
                        strstr(entry, "v23") == nullptr);
    // Default dynamic smem: old kernels (v5..) want a 3-stage ring + slack; v25
    // needs ring + a 64 KiB epilogue buffer. The v25 cubin is built with
    // NSTAGES=4 by default, i.e. 4*32768 + 65536 + 2048 = 198656 B. Under-sizing
    // this is an OUT-OF-BOUNDS smem write inside the epilogue (a wedged board),
    // so the default must match the cubin's kStages exactly -- pass S=5's
    // 231424 explicitly when running the 5-stage build.
    const int smem = argc > 8 ? atoi(argv[8]) : (isV25 ? (4 * 32768 + 65536 + 2048)
                                                       : (3 * 32768 + 1024));
    // The persistent kernels (v10/v24/v25) require gridDim.x = 2*nclusters; the
    // non-persistent grid layout gives them nclusters=0 -> not just wrong, it
    // hangs. Default nclusters to "one cluster per SM pair" (14 SMs -> 7) for
    // them. Must be resolved before smem/grid below.
    int nclusters = argc > 9 ? atoi(argv[9]) : (isV25 ? 7 : 0);
    if (M % kM || N % kN) { printf("M%%%d and N%%%d required\n", kM, kN); return 1; }

    DRV(cuInit(0));
    CUdevice dev; DRV(cuDeviceGet(&dev, 0));
    CUcontext ctx; DRV(cuCtxCreate(&ctx, 0, dev));

    size_t aN = (size_t)M * K, bN = (size_t)K * N, cN = (size_t)M * N;
    // B is stored [N][K] K-fast (TN): hBNK[j*K+kk] == logical B(kk,j).
    std::vector<__half> hA(aN), hBNK(bN), hC(cN);
    srand(1234);
    auto rnd = [] { return __float2half((float)(rand() % 1000) / 1000.0f - 0.5f); };
    for (size_t i = 0; i < aN; ++i) hA[i] = rnd();
    for (size_t i = 0; i < bN; ++i) hBNK[i] = rnd();

    CUdeviceptr dA, dB, dC;
    DRV(cuMemAlloc(&dA, aN * 2));
    DRV(cuMemAlloc(&dB, bN * 2));
    DRV(cuMemAlloc(&dC, cN * 2));
    DRV(cuMemcpyHtoD(dA, hA.data(), aN * 2));
    DRV(cuMemcpyHtoD(dB, hBNK.data(), bN * 2));
    DRV(cuMemsetD8(dC, 0, cN * 2));

    // ---- tensor maps (must match the kernel's SW128 smem atoms) ----
    // A [M][K] K-fast, SWIZZLE_128B, box {fast=K:64, slow=M:128}.
    // B [K][N] N-fast viewed as (N,K) stride (1,N), SWIZZLE_128B, box {fast=N:128, slow=K:64}.
    // SWIZZLE_128B == CU_TENSOR_MAP_SWIZZLE_128B (3). L2 promote 128B (2). OOB 0.
    CUtensorMap ta, tb;
    {
        cuuint64_t ga[2] = {(cuuint64_t)K, (cuuint64_t)M};
        cuuint64_t sa[1] = {(cuuint64_t)K * 2};
        cuuint32_t ba[2] = {(cuuint32_t)kBK, (cuuint32_t)kMhalf};  // A box {fast=K:64, slow=M:128}
        cuuint32_t st[2] = {1, 1};
        CUresult r = cuTensorMapEncodeTiled(&ta, (CUtensorMapDataType)6, 2, (void *)dA, ga, sa, ba, st,
                                            (CUtensorMapInterleave)0, (CUtensorMapSwizzle)3, (CUtensorMapL2promotion)2, (CUtensorMapFloatOOBfill)0);
        if (r) { printf("encode A failed %d\n", (int)r); return 3; }
        // B physical [K][N] (N fast): the (N,K) view has globalDim {N,K}, stride {2, N*2}.
        // 128B swizzle needs a <=128B (64-half) inner box, so box is {fast=N:64, slow=K:64};
        // the kernel issues two of these at N offsets 0 and 64 to cover the 128-N half.
        // B [N][K] K-fast: global dims {K, N}, stride {K*2}, box {K:64, N:128} (same as A).
        cuuint64_t gb[2] = {(cuuint64_t)K, (cuuint64_t)N};
        cuuint64_t sb[1] = {(cuuint64_t)K * 2};
        cuuint32_t bb[2] = {(cuuint32_t)kBK, (cuuint32_t)kNhalf};  // B box {K:64, N:128}
        r = cuTensorMapEncodeTiled(&tb, (CUtensorMapDataType)6, 2, (void *)dB, gb, sb, bb, st,
                                   (CUtensorMapInterleave)0, (CUtensorMapSwizzle)3, (CUtensorMapL2promotion)2, (CUtensorMapFloatOOBfill)0);
        if (r) { printf("encode B failed %d\n", (int)r); return 3; }
    }

    CUmodule mod; DRV(cuModuleLoad(&mod, cub));
    CUfunction fn; DRV(cuModuleGetFunction(&fn, mod, entry));
    DRV(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));

    // v23+ kernels take an extra `td` C tensor map (TMA epilogue store): a box
    // {fast=N:64, slow=M:128}, SWIZZLE_NONE linear map -- the kernel's epilogue
    // chunk is a contiguous row-major 128x64 block, so elt offset == box offset.
    // Non-v23 entries keep the 7-param signature.
    const bool useTd = strstr(entry, "v23") != nullptr || isV25;
    CUtensorMap td;
    if (useTd) {
        cuuint64_t gd[2] = {(cuuint64_t)N, (cuuint64_t)M};
        cuuint64_t sd[1] = {(cuuint64_t)N * 2};
        cuuint32_t bd[2] = {(cuuint32_t)64, (cuuint32_t)kMhalf};  // per-chunk box {N:64, M:128}
        cuuint32_t st[2] = {1, 1};
        // VKOP_TD_L2 selects the store map's L2 promotion. The output is never
        // re-read, so promoting it (the default, 2 == 128B) can only evict the
        // A/B tiles the mainloop depends on. 0 disables it.
        const char *tdl2 = getenv("VKOP_TD_L2");
        const int l2d = tdl2 ? atoi(tdl2) : 2;
        CUresult r = cuTensorMapEncodeTiled(&td, (CUtensorMapDataType)6, 2, (void *)dC, gd, sd, bd, st,
                                            (CUtensorMapInterleave)0, (CUtensorMapSwizzle)0, (CUtensorMapL2promotion)l2d, (CUtensorMapFloatOOBfill)0);
        if (r) { printf("encode D failed %d\n", (int)r); return 3; }
        printf("D tensor map L2promotion=%d\n", l2d);
    }

    int aM = M, aN2 = N, aK = K;
    // v25 additionally self-checks its dynamic smem (kSmemFor) and exits cleanly
    // instead of overflowing the epilogue buffer -- pass the size in.
    int aSmem = smem;
    void *params7[] = {&ta, &tb, &dC, &aM, &aN2, &aK, &l2swiz};
    void *params8[] = {&ta, &tb, &td, &dC, &aM, &aN2, &aK, &l2swiz};
    void *params9[] = {&ta, &tb, &td, &dC, &aM, &aN2, &aK, &l2swiz, &aSmem};
    void **params = isV25 ? params9 : (useTd ? params8 : params7);

    CUlaunchAttribute attr[1];
    attr[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attr[0].value.clusterDim.x = 2; attr[0].value.clusterDim.y = 1; attr[0].value.clusterDim.z = 1;
    CUlaunchConfig cfg;
    // Persistent kernels (v10/v24/v25) read gridDim.x/2 as the cluster count and
    // stride over tiles in x only -> launch gridDim.x = 2*nclusters, y=z=1. The
    // non-persistent kernels (v5/v8) index tiles by blockIdx.y/z -> grid over
    // (2, N/kN, M/kM). Argv 9 selects nclusters (0 => non-persistent layout);
    // v25's default is set up top (7) since it must be persistent.
    // v25 is the warp-specialized kernel: it REQUIRES 8 warps (producer=1,
    // MMA=0, epilogue warps 4-7 -> 128-thread TMEM warpgroup).
    int nthreads = argc > 10 ? atoi(argv[10]) : (isV25 ? 256 : 128);
    if (isV25) nthreads = 256;           // hard requirement, not a suggestion
    // Guards against a launch that would deadlock the board (a missing warp
    // fails a bounded wait that is 2.2 h long -> D-state -> machine restart):
    // the producer is warp 1 and the epilogue warp uses warp 0/page, so fewer
    // than 2 full warps cannot run the kernel.
    if (nthreads < 64 || nthreads % 32 != 0) {
        printf("ERROR: nthreads=%d must be a multiple of 32 and >= 64\n", nthreads);
        return 1;
    }
    const bool persistent = nclusters > 0;
    if (persistent) {
        cfg.gridDimX = 2 * nclusters; cfg.gridDimY = 1; cfg.gridDimZ = 1;
    } else {
        cfg.gridDimX = 2; cfg.gridDimY = N / kN; cfg.gridDimZ = M / kM;
    }
    cfg.blockDimX = nthreads; cfg.blockDimY = 1; cfg.blockDimZ = 1;
    cfg.sharedMemBytes = smem; cfg.hStream = 0;
    cfg.attrs = attr; cfg.numAttrs = 1;

    auto launch = [&]() { return cuLaunchKernelEx(&cfg, fn, params, nullptr); };
    CUresult lr = launch();
    printf("launch=%d grid=(%d,%d,%d) cluster=(2,1,1) smem=%d swz=%d ncl=%d\n",
           (int)lr, cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ, smem, l2swiz, nclusters);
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
                acc += __half2float(hA[(size_t)i * K + kk]) * __half2float(hBNK[(size_t)j * K + kk]);
            double got = __half2float(hCout[(size_t)i * N + j]);
            double e = std::fabs(got - acc);
            if (e > 0.02 * std::fabs(acc) + 1.0) { bad++; if (e > maxerr) maxerr = e; }
            tot++;
        }
    printf("CORRECT: samples=%ld bad=%ld maxerr=%.4f\n", tot, bad, maxerr);

    cublasLtHandle_t lt; CUBLAS(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t op; CUBLAS(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
    CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)));
    cublasLtMatrixLayout_t Ad, Bd, Cd;
    CUBLAS(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16F, M, K, K));
    // dB is [N][K] row-major; with TRANSB, cuBLAS reads B as KxN with ldb=K.
    CUBLAS(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16F, K, N, K));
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
    printf("  tcgen05 2SM TMA f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M, N, K, bestTc, tcTf);
    if (cublasOk) {
        printf("  cuBLAS            f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M, N, K, bestCb, cbTf);
        printf("  TMA / cuBLAS = %.2fx  (%.0f%%)\n", tcTf / cbTf, 100.0 * tcTf / cbTf);
    }
    // Instrumented variant: read back the per-chunk phase timers.
    CUdeviceptr dg; size_t gsz;
    const char *tname = "vkop_v6t_timing";
    if (cuModuleGetGlobal(&dg, &gsz, mod, tname) != CUDA_SUCCESS) {
        tname = "vkop_v9t_timing";
        if (cuModuleGetGlobal(&dg, &gsz, mod, tname) != CUDA_SUCCESS) { dg = 0; gsz = 0; }
    }
    if (dg && gsz >= 5 * 8) {
        unsigned long long tt[5] = {0};
        cuMemcpyDtoH(tt, dg, 5 * 8);
        double smhz = 1.5e9;
        unsigned long long nc = tt[4] ? tt[4] : 1;
        printf("  [%s timing, 1 cluster] chunks=%llu per-chunk: "
               "fullwait=%.3f mma=%.3f emptywait=%.3f us\n",
               tname, tt[4], tt[0]/(double)nc/smhz*1e6, tt[2]/(double)nc/smhz*1e6,
               tt[3]/(double)nc/smhz*1e6);
    }
    return 0;
}
