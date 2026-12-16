// What does mbarrier.test_wait.parity(bar, p) mean, exactly?
//
// The warp-specialized GEMM's handoff depends on this, and getting it wrong is
// silent: the kernel runs, produces a plausible matrix, and is wrong (which is
// exactly what happened -- rel 1.1e+00 on the first WS build). The two candidate
// readings give opposite pipelines:
//   (A) "phase p has completed"        -> a consumer asking parity 0 blocks
//                                        until the producers arrive
//   (B) "the barrier's phase bit == p"  -> the same wait returns IMMEDIATELY,
//                                        so consumers read a stage nobody
//                                        filled
//
// Run this before trusting any hand-rolled mbarrier pipeline.
//
// The experiment: one block, one mbarrier with arrival count 1, two warps.
//   * warp 1 SAMPLES test(parity 0) once, with no loop, before warp 0 has
//     arrived. 1 here means reading (B) -- the wait does not wait.
//   * warp 0 sleeps, arrives once (completes phase 0), sleeps, arrives again
//     (completes phase 1).
//   * warp 1 then spins on parity 0 (must become true), samples parity 1 the
//     instant that succeeds (must still be false), and finally spins on
//     parity 1 (must become true after the second arrival).
//
// Build: nvcc -O2 -std=c++17 -arch=sm_89 -cubin mbar_sem.cu -o mbar_sem.cubin
//        nvcc -O2 -std=c++17 -arch=sm_89 mbar_sem.cu -lcuda -o mbar_sem
// Run:   ./mbar_sem            (needs mbar_sem.cubin in the cwd)
#include <cuda.h>

#include <cstdio>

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

__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(unsigned long long *bar,
                                          unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(
                     smem_u32(bar)),
                 "r"(count));
}
__device__ __forceinline__ void mbar_arrive(unsigned long long *bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(
        smem_u32(bar)));
}
__device__ __forceinline__ int mbar_test(unsigned long long *bar,
                                         unsigned phase) {
    unsigned done = 0;
    asm volatile(
        "{.reg .pred p;\n"
        " mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;}\n"
        : "=r"(done)
        : "r"(smem_u32(bar)), "r"(phase));
    return (int)done;
}

// out[]: 0 = one-shot sample of parity 0 before any arrival
//        1 = cycle count until parity 0 became true (-1 = never)
//        2 = sample of parity 0 right after that                (expect 1)
//        3 = sample of parity 1 right after that                (expect 0)
//        4 = cycle count until parity 1 became true (-1 = never)
//        5 = sample of parity 1 right after that                (expect 1)
extern "C" __global__ void mbar_sem_kernel(long long *out) {
    __shared__ unsigned long long bar;
    const int tid = threadIdx.x;
    if (tid == 0) mbar_init(&bar, 1);
    __syncthreads();

    if (tid >= 32) {
        // ---- warp 1
        // One shot, no loop: warp 0 is still asleep, so nothing has arrived.
        out[0] = mbar_test(&bar, 0);

        unsigned long long t0 = clock64();
        long long n = -1;
        while (clock64() - t0 < (unsigned long long)2e9) {
            if (mbar_test(&bar, 0)) {
                n = (long long)(clock64() - t0);
                break;
            }
        }
        out[1] = n;
        out[2] = mbar_test(&bar, 0);
        out[3] = mbar_test(&bar, 1);

        t0 = clock64();
        n = -1;
        while (clock64() - t0 < (unsigned long long)2e9) {
            if (mbar_test(&bar, 1)) {
                n = (long long)(clock64() - t0);
                break;
            }
        }
        out[4] = n;
        out[5] = mbar_test(&bar, 1);
        return;
    }

    // ---- warp 0
    if (tid == 0) {
        // Long enough that warp 1's one-shot sample and its first spin are both
        // well underway, short enough to keep the run at a few ms.
        __nanosleep(1000000);
        mbar_arrive(&bar);   // completes phase 0
        __nanosleep(1000000);
        mbar_arrive(&bar);   // completes phase 1
    }
    __syncthreads();
}

int main() {
    CK(cuInit(0));
    CUdevice dev;
    CK(cuDeviceGet(&dev, 0));
    char name[128];
    CK(cuDeviceGetName(name, sizeof(name), dev));
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CK(cuCtxSetCurrent(ctx));

    CUmodule mod = nullptr;
    CUresult r = cuModuleLoad(&mod, "mbar_sem.cubin");
    if (r) {
        const char *s = "?";
        cuGetErrorString(r, &s);
        printf("load mbar_sem.cubin failed: %d (%s)\n", (int)r, s);
        return 2;
    }
    CUfunction fn;
    CK(cuModuleGetFunction(&fn, mod, "mbar_sem_kernel"));
    CUdeviceptr dout;
    CK(cuMemAlloc(&dout, 8 * sizeof(long long)));
    CK(cuMemsetD8(dout, 0, 8 * sizeof(long long)));
    void *args[] = {&dout};
    CK(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr));
    CK(cuCtxSynchronize());
    long long h[8] = {0};
    CK(cuMemcpyDtoH(h, dout, sizeof(h)));

    printf("device %s\n\n", name);
    printf("parity 0, one-shot before any arrival        : %lld  %s\n", h[0],
           h[0] ? "<- reading (B): the wait does NOT wait" : "  (blocks)");
    printf("cycles until parity 0 became true            : %lld\n", h[1]);
    printf("  parity 0 right after (want 1)              : %lld\n", h[2]);
    printf("  parity 1 right after (want 0)              : %lld\n", h[3]);
    printf("cycles until parity 1 became true            : %lld\n", h[4]);
    printf("  parity 1 right after (want 1)              : %lld\n", h[5]);
    printf("\nVERDICT: %s\n",
           h[0] ? "parity = the phase the barrier is IN (do NOT use as a gate)"
                : (h[2] == 1 && h[3] == 0 && h[5] == 1
                       ? "parity = the phase that has COMPLETED (usable as a "
                         "consumer gate, which is what the WS kernel wants)"
                       : "UNEXPECTED -- neither reading fits; do not build on "
                         "this instruction"));
    return 0;
}
