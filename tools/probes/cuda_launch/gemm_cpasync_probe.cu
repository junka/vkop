// cp.async pipelined fp16 GEMM for Ada (sm_89), as PTX-embeddable CUDA C.
//
// The point: vkop's Vulkan coopmat GEMM is capped by coopMatLoad's synchronous
// gather (the PPU work reached the same verdict: hand-written 77T vs vkop 46T).
// cp.async gives an asynchronous global->shared pipeline Vulkan's coopmat path
// cannot express. This kernel is the reference for that pipeline; it is also
// what a later stage loads into vkop via VK_NV_cuda_kernel_launch.
//
// C[M,N] = A[M,K] * B[K,N], all __half in, fp32 accumulate, __half out.
//
// ONE SOURCE, ALL THE CONFIGS. This file used to be three near-identical copies
// (`gemm_cp_native.cu`, `gemm_cpasync_tuned.cu`, `gemm_decomp.cu`) whose entire
// difference was two #defines. Everything worth varying is a compile-time knob
// here instead:
//
//   -DBN=128|-DWTN=32        the 128-wide / 32-wide warp tile (the old
//                            gemm_cp_native; 45.9 TF/s at 2048^3 on b3 vs 52.2
//                            for the 256/64 default)
//   -DSA_PAD/-DSB_PAD=n      shared-tile bank padding (8 = the shipped value)
//   -DMINBLK=n               __launch_bounds__ min blocks/SM (occupancy probe)
//   -DNOLOAD                 emit the kernel with the cp.async staging removed
//   -DNOLDSM                 replace the ldmatrix result with constants
//   -DSKIPC                 run but do not fail on a wrong answer (timing-only
//                            arms, where the point is the schedule not the sum)
//
// Defaults: tile 128x256x32, 256 threads (8 warps as 2x4), warp tile 64x64,
// mma.sync.m16n8k16 + ldmatrix, 3-stage cp.async.cg ring.
//
// Build (b3):
//   nvcc -O3 -arch=sm_89 -std=c++17 -o gemm_cpasync_probe gemm_cpasync_probe.cu
//   nvcc -O3 -arch=sm_89 -DBN=128 -DWTN=32 -o gemm_cp128 gemm_cpasync_probe.cu
// Run: ./gemm_cpasync_probe [M] [N] [K] [iters]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 32
#endif
#ifndef STAGES
#define STAGES 3
#endif
#define WARPS (WM * WN)
#ifndef WM
#define WM 2
#endif
#ifndef WN
#define WN 4
#endif
#ifndef WTM
#define WTM 64
#endif
#ifndef WTN
#define WTN 64
#endif
// fragment counts per warp (16 rows / 8 cols per mma fragment)
#define MT (WTM / 16)
#define NT (WTN / 8)
#define CHUNKS_A (BM * BK / 8)   // 16B chunks in an A tile
#define CHUNKS_B (BK * BN / 8)
#define CHUNKS_TOTAL (CHUNKS_A + CHUNKS_B)
#define CHUNK_ITERS ((CHUNKS_TOTAL + WARPS * 32 - 1) / (WARPS * 32))

// Row stride (in halves) of each shared tile, padded against bank conflicts.
#ifndef SA_PAD
#define SA_PAD 8
#endif
#define SA_STRIDE (BK + SA_PAD)   // 40
#ifndef SB_PAD
#define SB_PAD 8
#endif
#define SB_STRIDE (BN + SB_PAD)   // 136
#define SA_STAGE (BM * SA_STRIDE)
#define SB_STAGE (BK * SB_STRIDE)
#define SMEM_BYTES ((SA_STAGE + SB_STAGE) * STAGES * 2)

// ---------------------------------------------------------------- cp.async --
__device__ __forceinline__ void cpa16(void *s, const void *g) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cpa_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template <int N>
__device__ __forceinline__ void cpa_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ---------------------------------------------------------------- ldmatrix --
__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned a) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(a));
}

// -------------------------------------------------------------------- mma ---
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#ifndef MINBLK
#define MINBLK 1
#endif
__global__ void __launch_bounds__(WARPS * 32, MINBLK)
gemm_cp(const __half *__restrict__ A, const __half *__restrict__ B,
        __half *__restrict__ C, int M, int N, int K) {
    extern __shared__ __half smem[];
    __half *sA = smem;                        // [STAGES][BM][SA_STRIDE]
    __half *sB = smem + SA_STAGE * STAGES;    // [STAGES][BK][SB_STRIDE]

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;      // 0..1
    const int wn = warp / WM;      // 0..3
    const int gid = lane >> 2;     // groupID 0..7
    const int tig = lane & 3;      // thread in group 0..3

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int KT = K / BK;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    // Stage kt into buffer buf: fill A (BM x BK) and B (BK x BN), 16B chunks.
    // A: chunk ci -> row = ci / (BK/8), col8 = (ci % (BK/8)) * 8
    // B: chunk cj -> k   = cj / (BN/8), col8 = (cj % (BN/8)) * 8
    constexpr int NA_CH = BM * BK / 8;
    constexpr int NB_CH = BK * BN / 8;
    auto issue = [&](int kt, int buf) {
#ifdef NOLOAD
        (void)kt; (void)buf; return;
#endif
        __half *dA = sA + buf * SA_STAGE;
        __half *dB = sB + buf * SB_STAGE;
        const __half *gA = A + (size_t)(bm)*K + kt * BK;
        const __half *gB = B + (size_t)(kt * BK) * N + bn;
#pragma unroll
        for (int i = 0; i < CHUNK_ITERS; i++) {
            int ci = tid + i * (WARPS * 32);
            if (ci < NA_CH) {
                int row = ci / (BK / 8), c8 = (ci % (BK / 8)) * 8;
                cpa16(dA + row * SA_STRIDE + c8, gA + (size_t)row * K + c8);
            } else if (ci - NA_CH < NB_CH) {
                int cj = ci - NA_CH;
                int k = cj / (BN / 8), c8 = (cj % (BN / 8)) * 8;
                cpa16(dB + k * SB_STRIDE + c8, gB + (size_t)k * N + c8);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < KT) issue(s, s);
        cpa_commit();
    }

    // Precompute the lane-dependent smem addresses ONCE. The SASS histogram of
    // the naive version showed 318 IMADs vs 64 HMMAs in the main loop: address
    // arithmetic was outrunning the tensor cores. With the bases in registers,
    // the per-k16 addresses are base + a compile-time constant.
    unsigned baseA[MT], baseB[NT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        baseA[mt] = smem_u32(sA + (wm * WTM + mt * 16 + (lane & 15)) * SA_STRIDE +
                             ((lane >> 4) << 3));
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        baseB[nt] = smem_u32(sB + (lane & 15) * SB_STRIDE + wn * WTN + nt * 8);

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
        // Register double-buffer over k16: issue the LDSMs for k16+1 into the
        // other fragment set, then run k16's MMs while those LDSMs are in
        // flight. Without this, every k16 is a serial LDSM -> HMMA -> LDSM
        // chain and the tensor cores stall on shared-memory latency (the
        // measured wall: 58 TF/s vs cuBLAS 96, unchanged by tile/stage/warp
        // tuning).
        unsigned a[2][MT][4], b[2][NT][2];
#ifdef NOLDSM
        (void)oA; (void)oB;
#pragma unroll
        for (int mt = 0; mt < MT; mt++){a[0][mt][0]=1;a[0][mt][1]=2;a[0][mt][2]=3;a[0][mt][3]=4;a[1][mt][0]=1;a[1][mt][1]=2;a[1][mt][2]=3;a[1][mt][3]=4;}
#pragma unroll
        for (int nt = 0; nt < NT; nt++){b[0][nt][0]=5;b[0][nt][1]=6;b[1][nt][0]=5;b[1][nt][1]=6;}
#else
#pragma unroll
        for (int mt = 0; mt < MT; mt++) ldsm_x4(a[0][mt], baseA[mt] + oA);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) ldsm_x2_trans(b[0][nt], baseB[nt] + oB);
#endif
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
#ifndef NOLDSM
            if (k16 + 1 < BK / 16) {
                const unsigned kA = (k16 + 1) * 16 * 2;
                const unsigned kB = (k16 + 1) * 16 * SB_STRIDE * 2;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
                    ldsm_x4(a[nxt][mt], baseA[mt] + oA + kA);
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    ldsm_x2_trans(b[nxt][nt], baseB[nt] + oB + kB);
            }
#endif
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    mma16816(acc[mt][nt], a[cur][mt], b[cur][nt]);
        }
    };

    int buf = 0;
    for (int kt = 0; kt < KT; kt++) {
        cpa_wait<STAGES - 2>();
        __syncthreads();
        compute(buf);
        // Issue the next tile AFTER compute, and rely on the NEXT iteration's
        // top barrier to guarantee every warp has finished reading the buffer
        // this overwrites: issue(kt) targets (kt+STAGES-1)%STAGES == (kt-1)%S,
        // which compute(kt-1) read, and that completed before barrier(kt).
        // One barrier per K step instead of two (the recipe gemm_rbstream.cu
        // also uses).
        int nxt = kt + STAGES - 1;
        if (nxt < KT) issue(nxt, nxt % STAGES);
        // Commit unconditionally: wait_group counts committed groups, so
        // skipping it near the tail made the wait a no-op and the last tiles
        // were read before their cp.async landed (a race that only showed at
        // large K, where L2 no longer hid it).
        cpa_commit();
        buf = (buf + 1) % STAGES;
    }

    // Epilogue: m16n8 f32 fragment -> __half C.
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            C[(size_t)row0 * N + col0] = __float2half(acc[mt][nt][0]);
            C[(size_t)row0 * N + col0 + 1] = __float2half(acc[mt][nt][1]);
            C[(size_t)(row0 + 8) * N + col0] = __float2half(acc[mt][nt][2]);
            C[(size_t)(row0 + 8) * N + col0 + 1] = __float2half(acc[mt][nt][3]);
        }
    }
}

#define CK(x)                                                              \
    do {                                                                   \
        cudaError_t e_ = (x);                                              \
        if (e_) {                                                          \
            printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main(int argc, char **argv) {
    int M = argc > 1 ? atoi(argv[1]) : 4096;
    int N = argc > 2 ? atoi(argv[2]) : 4096;
    int K = argc > 3 ? atoi(argv[3]) : 4096;
    int iters = argc > 4 ? atoi(argv[4]) : 50;
    if (M % BM || N % BN || K % BK) {
        printf("need M%%%d==0 N%%%d==0 K%%%d==0\n", BM, BN, BK);
        return 1;
    }

    std::vector<__half> hA((size_t)M * K), hB((size_t)K * N), hC((size_t)M * N);
    std::mt19937 rng(1);
    auto rnd = [&] { return (float)((int)(rng() % 2001) - 1000) / 4000.f; };
    for (auto &v : hA) v = __float2half(rnd());
    for (auto &v : hB) v = __float2half(rnd());

    __half *dA, *dB, *dC;
    CK(cudaMalloc(&dA, hA.size() * 2));
    CK(cudaMalloc(&dB, hB.size() * 2));
    CK(cudaMalloc(&dC, hC.size() * 2));
    CK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

    CK(cudaFuncSetAttribute(gemm_cp, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            SMEM_BYTES));
    dim3 grid(N / BN, M / BM);
    printf("smem %d bytes/block, grid (%d,%d), %d threads\n", SMEM_BYTES, grid.x,
           grid.y, WARPS * 32);

    CK(cudaMemset(dC, 0, hC.size() * 2));
    gemm_cp<<<grid, WARPS * 32, SMEM_BYTES>>>(dA, dB, dC, M, N, K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));

    // correctness: sample a diagonal band + a few rows against a CPU dot.
    int bad = 0, checked = 0;
    double worst = 0, denom = 0;
    std::mt19937 r2(7);
    for (int t = 0; t < 2000; t++) {
        int i = r2() % M, j = r2() % N;
        float ref = 0;
        for (int k = 0; k < K; k++)
            ref += __half2float(hA[(size_t)i * K + k]) * __half2float(hB[(size_t)k * N + j]);
        float got = __half2float(hC[(size_t)i * N + j]);
        double err = std::fabs(got - ref) / std::max(1.0, (double)std::fabs(ref));
        worst = std::max(worst, err);
        denom += std::fabs(ref);
        if (err > 1e-2) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel err %.2e)\n",
           bad ? "FAIL" : "ok", bad, checked, worst);
    if (bad && !getenv("SKIPC")) return 2;

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    for (int w = 0; w < 3; w++)
        gemm_cp<<<grid, WARPS * 32, SMEM_BYTES>>>(dA, dB, dC, M, N, K);
    CK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++)
        gemm_cp<<<grid, WARPS * 32, SMEM_BYTES>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(t1);
    CK(cudaEventSynchronize(t1));
    float ms;
    cudaEventElapsedTime(&ms, t0, t1);
    ms /= iters;
    printf("gemm_cp M=%d N=%d K=%d: %.3f ms  %.1f TF/s  (%.0f%% of cuBLAS 96.4)\n",
           M, N, K, ms, 2.0 * M * N * K / ms / 1e9,
           2.0 * M * N * K / ms / 1e9 / 96.4 * 100.0);
    return 0;
}
