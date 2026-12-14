// Host driver for microbench.cu: attributes the tcgen05 GEMM's throughput.
//   bwcopy  -- real achievable HBM read+write bandwidth (float4 streaming copy).
//   mmaonly -- isolated tcgen05 UMMA instruction ceiling (A/B resident in smem,
//              no per-iter load, no TMEM readback), across 1..grid CTAs.
// Loads the cubin via libcuda (bypasses the tcgen05-refusing PTX JIT).
//   microbench <cubin> bw <MB> [reps]
//   microbench <cubin> mma [ctas] [iters] [reps]
#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)

static CUfunction getfn(CUmodule m, const char *n) {
    CUfunction f; CUresult r = cuModuleGetFunction(&f, m, n);
    if (r) { printf("no fn %s (%d)\n", n, (int)r); exit(1); }
    return f;
}

int main(int argc, char **argv) {
    const char *cub = argc > 1 ? argv[1] : "microbench.cubin";
    const char *mode = argc > 2 ? argv[2] : "mma";
    DRV(cuInit(0));
    CUdevice dev; DRV(cuDeviceGet(&dev, 0));
    CUcontext ctx; DRV(cuCtxCreate(&ctx, 0, dev));
    CUmodule mod; DRV(cuModuleLoad(&mod, cub));
    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0);

    if (!strcmp(mode, "bw")) {
        long MB = argc > 3 ? atol(argv[3]) : 512;
        int reps = argc > 4 ? atoi(argv[4]) : 30;
        size_t bytes = (size_t)MB << 20, n4 = bytes / 16;
        void *a, *b; DRV(cuMemAlloc((CUdeviceptr *)&a, bytes));
        DRV(cuMemAlloc((CUdeviceptr *)&b, bytes));
        DRV(cuMemsetD8((CUdeviceptr)a, 1, bytes));
        CUfunction f = getfn(mod, "vkop_bw_copy");
        int blocks = 14 * 8, threads = 256;
        void *p[] = {&a, &b, &n4};
        cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, 0, p, 0);
        DRV(cuCtxSynchronize());
        float best = 1e9f;
        for (int r = 0; r < reps; ++r) {
            cuEventRecord(e0, 0);
            cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, 0, p, 0);
            cuEventRecord(e1, 0); cuEventSynchronize(e1);
            float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
        }
        double gbps = 2.0 * bytes / (best * 1e-3) / 1e9; // read + write
        printf("BW copy %ld MB: %.3f ms  %.1f GB/s (r+w)\n", MB, best, gbps);
        return 0;
    }

    if (!strcmp(mode, "bwread")) {
        long MB = argc > 3 ? atol(argv[3]) : 512;
        int reps = argc > 4 ? atoi(argv[4]) : 30;
        size_t bytes = (size_t)MB << 20, n4 = bytes / 16;
        void *a, *o; DRV(cuMemAlloc((CUdeviceptr *)&a, bytes));
        DRV(cuMemAlloc((CUdeviceptr *)&o, 16));
        DRV(cuMemsetD8((CUdeviceptr)a, 2, bytes));
        CUfunction f = getfn(mod, "vkop_bw_read");
        int blocks = 14 * 8, threads = 256;
        void *p[] = {&a, &n4, &o};
        cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, 0, p, 0);
        DRV(cuCtxSynchronize());
        float best = 1e9f;
        for (int r = 0; r < reps; ++r) {
            cuEventRecord(e0, 0);
            cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, 0, p, 0);
            cuEventRecord(e1, 0); cuEventSynchronize(e1);
            float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
        }
        double gbps = bytes / (best * 1e-3) / 1e9; // read only
        printf("BW read %ld MB: %.3f ms  %.1f GB/s (read-only)\n", MB, best, gbps);
        return 0;
    }

    // mma mode
    int ctas = argc > 3 ? atoi(argv[3]) : 14;
    int iters = argc > 4 ? atoi(argv[4]) : 2000;
    int reps = argc > 5 ? atoi(argv[5]) : 20;
    size_t aN = (size_t)128 * 64, bN = (size_t)64 * 128, cN = 128 * 128;
    std::vector<__half> hA(aN, __float2half(0.01f)), hB(bN, __float2half(0.01f));
    CUdeviceptr dA, dB, dC;
    DRV(cuMemAlloc(&dA, aN * 2)); DRV(cuMemAlloc(&dB, bN * 2)); DRV(cuMemAlloc(&dC, cN * 2));
    DRV(cuMemcpyHtoD(dA, hA.data(), aN * 2));
    DRV(cuMemcpyHtoD(dB, hB.data(), bN * 2));
    DRV(cuMemsetD8(dC, 0, cN * 2));
    CUfunction f = getfn(mod, "vkop_mma_only");
    DRV(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    int nk = 4; // BK=64 -> 4 K=16 atom MMAs
    void *p[] = {&dA, &dB, &dC, &iters};
    // warmup
    cuLaunchKernel(f, ctas, 1, 1, 128, 1, 1, 32768, 0, p, 0);
    DRV(cuCtxSynchronize());
    std::vector<__half> chk(1);
    DRV(cuMemcpyDtoH(chk.data(), dC, 2));
    if (__half2float(chk[0]) < 0) { printf("mma_only TIMED OUT (barrier)\n"); return 2; }
    float best = 1e9f;
    for (int r = 0; r < reps; ++r) {
        cuEventRecord(e0, 0);
        cuLaunchKernel(f, ctas, 1, 1, 128, 1, 1, 32768, 0, p, 0);
        cuEventRecord(e1, 0); cuEventSynchronize(e1);
        float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    // each MMA is 128x128x16 -> 2*128*128*16 FLOP, nk per iter, iters, ctas
    double flops = 2.0 * 128 * 128 * 16.0 * nk * (double)iters * (double)ctas;
    double tf = flops / (best * 1e-3) / 1e12;
    printf("MMA-only ctas=%d iters=%d: %.3f ms  %.1f TF/s  (%.1f TF/s per CTA)\n",
           ctas, iters, best, tf, tf / ctas);
    return 0;
}
