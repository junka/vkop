// Load a GEMM kernel from PTX through the DRIVER API and run it.
//
// This is the path VK_NV_cuda_kernel_launch actually takes on b3: the bridge
// hands PTX to vkCreateCudaModuleNV and the driver JITs it. Comparing kernels
// through this path (rather than nvcc cubins) is the only comparison that says
// anything about what the engine will run.
//
// Usage:
//   jit_ws <ptx> <entry> <M> <N> <K> <iters> [shape] [prod_warps]
//     shape = ws    (default) gemm_ws signature: A, B, C, M, N, K
//     shape = prod            production gemm_f16_swz signature:
//                             A, B, W, C, M, N, K, KTP, KS, L2
//
// prod_warps: producer warps the `prod` PTX was built with (-DWS_PRODUCERS=N
// in kernels/gemm_f16_swz.cu). 0, the default, is the shipped uniform kernel;
// N>0 launches the same entry with 4+N warps, which is the whole point of the
// switch. The dynamic smem request does not change (the WS barriers are static
// shared, because the in-command-buffer route caps dynamic smem at 49152).
//
// The production kernel's W is its packed weight workspace; for an fp16
// comparison the bridge passes the same B for both, so this does too.
//
// Build: nvcc -O2 -std=c++17 -arch=sm_89 jit_ws.cu -lcuda -o jit_ws
#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static char *read_file(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) {
        perror(p);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    const long s = ftell(f);
    fseek(f, 0, SEEK_SET);
    auto *b = static_cast<char *>(malloc(s + 1));
    if (fread(b, 1, s, f) != static_cast<size_t>(s)) exit(2);
    fclose(f);
    b[s] = 0;
    *n = s;
    return b;
}
#define CK(x)                                                                  \
    do {                                                                       \
        CUresult r_ = (x);                                                     \
        if (r_) {                                                              \
            const char *s_ = "?";                                              \
            cuGetErrorString(r_, &s_);                                         \
            printf("CU error %d (%s) at line %d\n", (int)r_, s_, __LINE__);    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static double tf(int M, int N, int K, double ms) {
    return 2.0 * M * N * K / (ms * 1e-3) / 1e12;
}

int main(int argc, char **argv) {
    const char *ptx = argc > 1 ? argv[1] : "gemm_ws_best.ptx";
    const char *ent = argc > 2 ? argv[2] : "gemm_ws";
    const int M = argc > 3 ? atoi(argv[3]) : 4096;
    const int N = argc > 4 ? atoi(argv[4]) : 4096;
    const int K = argc > 5 ? atoi(argv[5]) : 4096;
    const int iters = argc > 6 ? atoi(argv[6]) : 20;
    const char *shape = argc > 7 ? argv[7] : "ws";
    const bool prod = strcmp(shape, "prod") == 0;
    // Producer warps the PTX was built with. Ignored for the `ws` shape, whose
    // thread count is fixed by its own PWARPS.
    const int pwarps = argc > 8 ? atoi(argv[8]) : 0;
    // Geometry mirrors core/CudaBridge.cpp's constants.
    const int BM = 128;
    const int BN = prod ? 128 : 256;
    const int THREADS = prod ? (4 + pwarps) * 32 : 12 * 32;
    // prod: the shipped STAGES=2 LDG_STAGE ring = 32768 B (was 49152 at s3).
    const int SMEM = prod ? 32768 : 81456;

    size_t len = 0;
    char *src = read_file(ptx, &len);

    CK(cuInit(0));
    CUdevice dev;
    CK(cuDeviceGet(&dev, 0));
    char name[128];
    CK(cuDeviceGetName(name, sizeof(name), dev));
    CUcontext ctx;
    // cuDevicePrimaryCtxRetain, not cuCtxCreate: CUDA 13 respelled the latter's
    // macro to the _v4 form (an extra flags argument), so the two-line version
    // here would not compile against both toolkits. The primary context is
    // what a single-process bench wants anyway.
    CK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CK(cuCtxSetCurrent(ctx));

    CUmodule mod;
    CUresult r = cuModuleLoadDataEx(&mod, src, 0, nullptr, nullptr);
    if (r) {
        const char *s = "?";
        cuGetErrorString(r, &s);
        printf("JIT REJECTED the PTX: %d (%s)\n", (int)r, s);
        return 1;
    }
    CUfunction fn;
    CK(cuModuleGetFunction(&fn, mod, ent));
    printf("JIT ok: %s [%s] on %s\n", ptx, ent, name);

    std::vector<__half> hA(static_cast<size_t>(M) * K),
        hB(static_cast<size_t>(K) * N);
    std::mt19937 rng(1);
    auto rnd = [&] { return static_cast<float>((int)(rng() % 2001) - 1000) / 4000.f; };
    for (auto &v : hA) v = __float2half(rnd());
    for (auto &v : hB) v = __float2half(rnd());

    CUdeviceptr dA, dB, dC;
    CK(cuMemAlloc(&dA, hA.size() * 2));
    CK(cuMemAlloc(&dB, hB.size() * 2));
    CK(cuMemAlloc(&dC, static_cast<size_t>(M) * N * 2));
    CK(cuMemcpyHtoD(dA, hA.data(), hA.size() * 2));
    CK(cuMemcpyHtoD(dB, hB.data(), hB.size() * 2));
    CK(cuMemsetD8(dC, 0, static_cast<size_t>(M) * N * 2));

    // The driver API does NOT widen the dynamic-shared-memory ceiling on its
    // own: without this, cuLaunchKernel returns invalid argument (1) above the
    // 48 KiB default.
    CK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                          SMEM));

    const int gx = N / BN, gy = (M + BM - 1) / BM;
    // KTP is the number of K tiles THIS block walks (not the tile's K width):
    // the main loop is `for (n = 0; n < KTP; n++)` starting at blockIdx.z*KTP,
    // so with split-K the launch passes K/BK/KS. Passing the tile width here
    // computes only 1/KS of the reduction -- a wrong answer that also runs
    // proportionally faster, which is how this probe first reported 319 TF/s
    // against a 105 TF/s instruction ceiling.
    int32_t pM = M, pN = N, pK = K, pKTP = K / 32, pKS = 1, pL2 = 0;
    // fp16 signature is 10 args: A, B, W(workspace), C, M, N, K, KTP, KS, L2.
    // The ws kernel takes 6: A, B, C, M, N, K.
    void *args_prod[] = {&dA, &dB, &dB, &dC, &pM, &pN, &pK, &pKTP, &pKS, &pL2};
    void *args_ws[] = {&dA, &dB, &dC, &pM, &pN, &pK};
    void **args = prod ? args_prod : args_ws;
    auto launch = [&] {
        return cuLaunchKernel(fn, gx, gy, 1, THREADS, 1, 1, SMEM, nullptr, args,
                              nullptr);
    };
    CK(launch());
    CK(cuCtxSynchronize());
    printf("first launch ok (grid %dx%d, %d threads, %d B smem)\n", gx, gy,
           THREADS, SMEM);

    std::vector<__half> hC(static_cast<size_t>(M) * N);
    CK(cuMemcpyDtoH(hC.data(), dC, hC.size() * 2));
    int bad = 0;
    double worst = 0, denom = 0;
    for (int i = 0; i < M; i += 37) {
        for (int j = 0; j < N; j += 41) {
            double ref = 0;
            for (int k = 0; k < K; k++)
                ref += __half2float(hA[static_cast<size_t>(i) * K + k]) *
                       __half2float(hB[static_cast<size_t>(k) * N + j]);
            const double got = __half2float(hC[static_cast<size_t>(i) * N + j]);
            worst = fmax(worst, fabs(got - ref));
            denom = fmax(denom, fabs(ref));
        }
    }
    if (denom > 0 && worst / denom > 2e-2) bad = 1;
    printf("correctness: worst rel %.3e -> %s\n", denom > 0 ? worst / denom : 0,
           bad ? "BAD" : "ok");

    // Best of 5 releases, not the mean: this box is shared, and a foreign job
    // appearing mid-run slows every launch after it. The spread is printed so a
    // poisoned run is visible instead of looking like a slow kernel.
    std::vector<double> runs;
    for (int rep = 0; rep < 5; ++rep) {
        for (int i = 0; i < 3; i++) CK(launch());
        CK(cuCtxSynchronize());
        CUevent e0, e1;
        CK(cuEventCreate(&e0, 0));
        CK(cuEventCreate(&e1, 0));
        CK(cuEventRecord(e0, nullptr));
        for (int i = 0; i < iters; i++) CK(launch());
        CK(cuEventRecord(e1, nullptr));
        CK(cuEventSynchronize(e1));
        float ms = 0;
        CK(cuEventElapsedTime(&ms, e0, e1));
        runs.push_back(ms / iters);
        CK(cuEventDestroy(e0));
        CK(cuEventDestroy(e1));
    }
    const double best = *std::min_element(runs.begin(), runs.end());
    const double hi = *std::max_element(runs.begin(), runs.end());
    printf("%dx%dx%d: %.3f ms (best of 5)  %.1f TF/s  spread %.1f%%  [%s, JIT]\n",
           M, N, K, best, tf(M, N, K, best), (hi - best) / best * 100,
           prod ? (pwarps ? "production gemm_f16_swz + WS producers"
                          : "production gemm_f16_swz")
                : "warp-specialized");
    return bad;
}
