// The mechanism control for ws_bench: the shipped kernel at STAGES=4 (64 KiB
// dynamic smem) can only fit ONE CTA/SM on Ada, which is the occupancy the
// tcgen05 arc was hard-capped at. Comparing it against the warp-specialized
// variant at the same 1-CTA/SM occupancy isolates the producer warp from the
// occupancy change.
//
//   ./ws_s1_bench [reps]
//
// Build note: STAGES is a compile-time #define inside gemm_f16_swz.cu, so this
// file is compiled with -DSTAGES=4 (the 2-CTA/SM shipped config stays in
// ws_bench as the control for the *other* occupancy).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kernels/gemm_f16_swz.cu"
#include "kernels/gemm_f16_ws.cu"

struct Shape {
    int M, N, K;
};

static float wpat(int j) { return (float)((j % 7) - 3); }

static unsigned short f2h(float x) {
    unsigned u;
    memcpy(&u, &x, 4);
    unsigned sign = (u >> 16) & 0x8000;
    int e = ((u >> 23) & 0xff) - 127;
    unsigned m = u & 0x7fffff;
    if (e > 15) return (unsigned short)(sign | 0x7c00);
    if (e < -14) return (unsigned short)sign;
    return (unsigned short)(sign | ((e + 15) << 10) | (m >> 13));
}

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

struct Cand {
    const char *name;
    int bm, bn, smem, threads;
    bool shipped;
};

using LaunchFn = void (*)(const __half *, const __half *, __half *, int, int,
                          int, int, int);

static void run(const Cand &c, const Shape &s, const __half *dA,
                const __half *dB, __half *dC, int ktp) {
    LaunchFn f = nullptr;
    if (!strcmp(c.name, "ws4_s4")) f = vkop_gemm_f16_ws4_s4;
    else if (!strcmp(c.name, "ws4_s6")) f = vkop_gemm_f16_ws4_s6;
    else if (!strcmp(c.name, "ws8_s4")) f = vkop_gemm_f16_ws8_s4;
    // Both arms need the >48 KiB opt-in at S=4; the shipped one is a plain
    // __global__ symbol, so it is addressed directly.
    if (c.shipped) {
        cudaFuncSetAttribute((const void *)vkop_gemm_f16_swz,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, c.smem);
    } else {
        cudaFuncSetAttribute((const void *)f,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, c.smem);
    }
    dim3 g(s.N / c.bn, (s.M + c.bm - 1) / c.bm, 1);
    if (c.shipped)
        vkop_gemm_f16_swz<<<g, c.threads, c.smem>>>(dA, dB, nullptr, dC, s.M,
                                                    s.N, s.K, ktp, 1, 16);
    else
        f<<<g, c.threads, c.smem>>>(dA, dB, dC, s.M, s.N, s.K, ktp, 16);
}

int main(int argc, char **argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 6;
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    // Stage count of the shipped build is a compile-time #define.
    printf("%s  SMs=%d  L2=%d KiB  SHIPPED_STAGES=%d (%d B dynamic smem)\n",
           p.name, p.multiProcessorCount, (int)(p.l2CacheSize >> 10),
           (int)STAGES, (int)SMEM_BYTES);

    Cand cands[] = {
        {"shipped_s4_1cta", 128, 128, 65536, 128, true},
        {"ws4_s4", 128, 128, 65536, 5 * 32, false},
        {"ws4_s6", 128, 128, 98304, 5 * 32, false},
        {"ws8_s4", 128, 256, 98304, 9 * 32, false},
    };
    Shape shapes[] = {{4096, 4096, 4096}, {2048, 2048, 2048}, {8192, 4096, 4096},
                      {2050, 2048, 2048}};

    for (const Shape &s : shapes) {
        const size_t nA = (size_t)s.M * s.K, nB = (size_t)s.K * s.N,
                     nC = (size_t)s.M * s.N;
        std::vector<unsigned short> hA(nA), hB(nB);
        for (size_t i = 0; i < nA; i++) hA[i] = 0x3c00;
        for (int k = 0; k < s.K; k++)
            for (int j = 0; j < s.N; j++) hB[(size_t)k * s.N + j] = f2h(wpat(j));

        __half *dA, *dB, *dC;
        cudaMalloc(&dA, nA * 2);
        cudaMalloc(&dB, nB * 2);
        cudaMalloc(&dC, nC * 2);
        cudaMemcpy(dA, hA.data(), nA * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), nB * 2, cudaMemcpyHostToDevice);
        const int ktp = s.K / 32;

        printf("\n=== M=%d N=%d K=%d\n", s.M, s.N, s.K);
        for (const Cand &c : cands) {
            cudaMemset(dC, 0, nC * 2);
            run(c, s, dA, dB, dC, ktp);
            cudaError_t e = cudaGetLastError();
            if (!e) e = cudaDeviceSynchronize();
            if (e) {
                printf("  %-16s ERROR: %s\n", c.name, cudaGetErrorString(e));
                continue;
            }
            for (int i = 0; i < 2; i++) run(c, s, dA, dB, dC, ktp);
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            float best = 1e30f;
            for (int r = 0; r < reps; r++) {
                cudaEventRecord(e0);
                for (int i = 0; i < 5; i++) run(c, s, dA, dB, dC, ktp);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                ms /= 5;
                if (ms < best) best = ms;
            }
            std::vector<unsigned short> hC(nC);
            cudaMemcpy(hC.data(), dC, nC * 2, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (int m = 0; m < s.M && bad < 4; m++)
                for (int j = 0; j < s.N; j++) {
                    float want = (float)s.K * wpat(j);
                    if (std::fabs(h2f(hC[(size_t)m * s.N + j]) - want) > 0.05f)
                        bad++;
                }
            printf("  %-16s %8.3f ms  %7.1f TF/s  bad=%d\n", c.name, best,
                   2.0 * s.M * s.N * s.K / best / 1e9, bad);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
    }
    return 0;
}
