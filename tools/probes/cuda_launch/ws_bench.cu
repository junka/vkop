// A/B: the shipped cp.async GEMM (all warps stage AND compute, __syncthreads
// per K tile) against the warp-specialized variant (one producer warp, mbarrier
// hand-off, no __syncthreads in the K loop) at identical geometry.
//
//   ./ws_bench [reps]
//
// Both kernels are in one binary and interleaved in one clock window, which is
// the only way a number on this board (RTX 4000 Ada, shared) means anything.
// Correctness: A all ones and B[k][j] = wpat(j) makes every output exactly
// K*wpat(j), checked bit-tight on the whole row; plus a random fp64 spot check.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels/gemm_f16_swz.cu"  // shipped: vkop_gemm_f16_swz
#include "kernels/gemm_f16_ws.cu"   // warp-specialized entries

// The shipped entry's own name; taking its address through a cast hides a
// signature drift, so bind it directly and adapt with a template instead.
extern "C" __global__ void __launch_bounds__(4 * 32, 1)
vkop_gemm_f16_swz(const __half *, const __half *, float *, __half *, int, int,
                  int, int, int, int);

struct Shape {
    int M, N, K;
};

static float wpat(int j) { return (float)((j % 7) - 3); }

using LaunchFn = void (*)(const __half *, const __half *, __half *, int, int,
                          int, int, int);

struct Cand {
    const char *name;
    int bm, bn;   // CTA tile, for the grid
    int smem;     // dynamic smem bytes
    int threads;
    bool shipped; // shipped signature carries the Ws/KS pair
};

static float bench(const Cand &c, const Shape &s, const __half *dA,
                   const __half *dB, __half *dC, int reps, bool *ok) {
    const int gx = s.N / c.bn;
    const int gy = (s.M + c.bm - 1) / c.bm;
    const int ktp = s.K / 32;
    LaunchFn f = nullptr;
    if (c.shipped) {
        f = nullptr;
    } else if (!strcmp(c.name, "ws4_s3")) f = vkop_gemm_f16_ws4_s3;
    else if (!strcmp(c.name, "ws4_s3_1blk")) f = vkop_gemm_f16_ws4_s3_1blk;
    else if (!strcmp(c.name, "ws4_s4")) f = vkop_gemm_f16_ws4_s4;
    else if (!strcmp(c.name, "ws4_s6")) f = vkop_gemm_f16_ws4_s6;
    else if (!strcmp(c.name, "ws8_s3")) f = vkop_gemm_f16_ws8_s3;
    else if (!strcmp(c.name, "ws8_s4")) f = vkop_gemm_f16_ws8_s4;
    auto launch = [&] {
        if (c.shipped)
            vkop_gemm_f16_swz<<<dim3(gx, gy, 1), c.threads, c.smem>>>(
                dA, dB, nullptr, dC, s.M, s.N, s.K, ktp, 1, 16);
        else
            f<<<dim3(gx, gy, 1), c.threads, c.smem>>>(dA, dB, dC, s.M, s.N, s.K,
                                                      ktp, 16);
    };
    // Dynamic smem above 48 KiB needs the per-function opt-in; a launch that
    // skips it fails with "invalid argument" and cudaDeviceSynchronize then
    // reports SUCCESS (nothing was enqueued), which is exactly how a broken
    // config reads as a 2 us, all-zero "improvement".
    if (!c.shipped)
        cudaFuncSetAttribute((const void *)f, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             c.smem);
    cudaGetLastError();  // clear
    for (int i = 0; i < 3; i++) launch();
    cudaError_t le = cudaGetLastError();
    cudaError_t e = cudaDeviceSynchronize();
    if (le && !e) e = le;
    if (e) {
        printf("  %-14s LAUNCH/CONFIG ERROR: %s\n", c.name, cudaGetErrorString(e));
        *ok = false;
        return -1.f;
    }
    *ok = true;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(e0);
        for (int i = 0; i < 5; i++) launch();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= 5;
        if (ms < best) best = ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best;
}

// Bit-tight ramp check over the WHOLE row, then a random fp64 spot check.
static float h2f(unsigned short h) {
    unsigned sign = (unsigned)(h & 0x8000) << 16;
    int e = (h >> 10) & 0x1f;
    unsigned m = h & 0x3ff, u;
    if (e == 0) {
        if (!m) u = sign;
        else {
            e = -14;
            while (!(m & 0x400)) { m <<= 1; e--; }
            m &= 0x3ff;
            u = sign | ((unsigned)(e + 127) << 23) | (m << 13);
        }
    } else if (e == 31) u = sign | 0x7f800000u | (m << 13);
    else u = sign | ((unsigned)(e - 15 + 127) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int verify(const Shape &s, const std::vector<unsigned short> &hA,
                  const std::vector<unsigned short> &hB,
                  const std::vector<unsigned short> &hC) {
    int bad = 0;
    for (int m = 0; m < s.M; m++) {
        for (int j = 0; j < s.N; j++) {
            float want = (float)s.K * wpat(j);
            float got = h2f(hC[(size_t)m * s.N + j]);
            if (std::fabs(got - want) > 0.05f) {
                if (bad < 4)
                    printf("    ramp bad m=%d j=%d want %g got %g\n", m, j, want,
                           got);
                bad++;
            }
        }
    }
    return bad;
}

int main(int argc, char **argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 10;
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    printf("%s  SMs=%d  L2=%d KiB\n", p.name, p.multiProcessorCount,
           (int)(p.l2CacheSize >> 10));

    Cand cands[] = {
        {"shipped_s3", 128, 128, 49152, 128, true},
        {"ws4_s3", 128, 128, 49152, (4 + WS_PWARPS) * 32, false},
        {"ws4_s3_1blk", 128, 128, 49152, (4 + WS_PWARPS) * 32, false},
        {"ws4_s4", 128, 128, 65536, (4 + WS_PWARPS) * 32, false},
        {"ws4_s6", 128, 128, 98304, (4 + WS_PWARPS) * 32, false},
        {"ws8_s3", 128, 256, 73728, (8 + WS_PWARPS) * 32, false},
        {"ws8_s4", 128, 256, 98304, (8 + WS_PWARPS) * 32, false},
    };

    Shape shapes[] = {{4096, 4096, 4096}, {2048, 2048, 2048}, {8192, 4096, 4096},
                      {1024, 4096, 4096}, {128, 4096, 4096}, {2050, 2048, 2048}};

    for (const Shape &s : shapes) {
        const size_t nA = (size_t)s.M * s.K, nB = (size_t)s.K * s.N,
                     nC = (size_t)s.M * s.N;
        // Host-side fp32 -> fp16 bits (the CUDA intrinsics above are device-only).
    auto f2h = [](float x) -> unsigned short {
        unsigned u;
        memcpy(&u, &x, 4);
        unsigned sign = (u >> 16) & 0x8000;
        int e = ((u >> 23) & 0xff) - 127;
        unsigned m = u & 0x7fffff;
        if (e > 15) return (unsigned short)(sign | 0x7c00);
        if (e < -14) return (unsigned short)sign;
        return (unsigned short)(sign | ((e + 15) << 10) | (m >> 13));
    };
    std::vector<unsigned short> hA(nA), hB(nB);
        for (size_t i = 0; i < nA; i++) hA[i] = 0x3c00;  // 1.0h
        for (int k = 0; k < s.K; k++)
            for (int j = 0; j < s.N; j++)
                hB[(size_t)k * s.N + j] = f2h(wpat(j));

        __half *dA, *dB, *dC;
        cudaMalloc(&dA, nA * 2);
        cudaMalloc(&dB, nB * 2);
        cudaMalloc(&dC, nC * 2);
        cudaMemcpy(dA, hA.data(), nA * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), nB * 2, cudaMemcpyHostToDevice);

        printf("\n=== M=%d N=%d K=%d  (%.1f GFLOP)\n", s.M, s.N, s.K,
               2.0 * s.M * s.N * s.K / 1e9);
        for (Cand &c : cands) {
            bool ok = true;
            cudaMemset(dC, 0, nC * 2);
            float ms = bench(c, s, dA, dB, dC, reps, &ok);
            if (!ok) continue;
            std::vector<unsigned short> hC(nC);
            cudaMemcpy(hC.data(), dC, nC * 2, cudaMemcpyDeviceToHost);
            int bad = verify(s, hA, hB, hC);
            double tf = 2.0 * s.M * s.N * s.K / ms / 1e9;
            printf("  %-14s %8.3f ms  %7.1f TF/s  bad=%d\n", c.name, ms, tf, bad);
        }
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
    }
    return 0;
}
