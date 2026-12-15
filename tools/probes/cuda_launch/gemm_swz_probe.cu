// Probe 2: cp.async GEMM with an XOR 128-byte shared-memory swizzle and a
// small warp-tile (the cuBLAS recipe), contrasting with the big-tile +
// padded-stride approach of gemm_cpasync_probe.cu at its default config.
//
// Why: on Ada the tuned big-tile kernel (128x256x32 wt64x64) needs 211
// registers -> exactly 1 CTA/SM (16.7% occupancy) and its mma-only ceiling is
// 89 TF/s, while a tiny 2-warp tile (74 reg) hits 102.7. The wall is occupancy
// vs tile size. cuBLAS breaks that wall by (a) small warp tiles for low
// registers and (b) a swizzled smem layout that is conflict-free WITHOUT the
// +8-padded stride, so more of the 100 KB smem budget goes to real stages/CTAs.
//
// Swizzle (16-byte chunks, XOR within each 128-byte group of a row):
//   chunk' = (group<<3) | ((chunk & 7) ^ (row & 7))
// Valid for any row whose length is a multiple of 128 bytes (BK=64 halfs for A,
// BN a multiple of 64 halfs for B). ldmatrix reads are then conflict-free and
// the row stride is exactly the row length (no padding eaten).
//
//   SWZ=0 disables the swizzle (plain row-major) for the A/B contrast.
//   tile via -DBM/-DBN/-DBK/-DWM/-DWN/-DWTM/-DWTN/-DSTAGES.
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
#define BN 128
#endif
#ifndef BK
#define BK 64
#endif
#ifndef STAGES
#define STAGES 3
#endif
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
#define WTN 32
#endif
#ifndef MINBLK
#define MINBLK 1
#endif

#define WARPS (WM * WN)
#define MT (WTM / 16)
#define NT (WTN / 8)
#define SA_STAGE (BM * BK)      // no padding: the swizzle removes conflicts
#define SB_STAGE (BK * BN)
#define SMEM_BYTES ((SA_STAGE + SB_STAGE) * STAGES * 2)
#define NA_CH (BM * BK / 8)
#define NB_CH (BK * BN / 8)
#define CHUNKS_TOTAL (NA_CH + NB_CH)
#define CHUNK_ITERS ((CHUNKS_TOTAL + WARPS * 32 - 1) / (WARPS * 32))

__device__ __forceinline__ void cpa16(void *s, const void *g) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cpa_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 16-byte-chunk XOR swizzle within each 128-byte group of a row.
__device__ __forceinline__ int swz_chunk(int chunk, int row) {
#ifdef SWZG4
    // 64-byte (4-chunk) groups: valid when rows are a multiple of 64 B,
    // i.e. BK/BN a multiple of 32 halfs. -> 128x128x32 fits 2 CTA/SM.
    return (chunk & ~3) | ((chunk ^ row) & 3);
#elif defined(SWZ)
    return (chunk & ~7) | ((chunk ^ row) & 7);
#else
    (void)row; return chunk;
#endif
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
gemm_swz(const __half *__restrict__ A, const __half *__restrict__ B,
         __half *__restrict__ C, int M, int N, int K) {
    extern __shared__ __half smem[];
    __half *sA = smem;                       // [STAGES][BM][BK], swizzled
    __half *sB = smem + SA_STAGE * STAGES;   // [STAGES][BK][BN], swizzled

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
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

    auto issue = [&](int kt, int buf) {
        __half *dA = sA + buf * SA_STAGE;
        __half *dB = sB + buf * SB_STAGE;
        const __half *gA = A + (size_t)bm * K + kt * BK;
        const __half *gB = B + (size_t)(kt * BK) * N + bn;
#pragma unroll
        for (int i = 0; i < CHUNK_ITERS; i++) {
            int ci = tid + i * (WARPS * 32);
            if (ci < NA_CH) {
                int row = ci / (BK / 8), c8 = (ci % (BK / 8)) * 8;
                int sc = swz_chunk(ci % (BK / 8), row);
                cpa16(dA + row * BK + sc * 8, gA + (size_t)row * K + c8);
            } else if (ci - NA_CH < NB_CH) {
                int cj = ci - NA_CH;
                int row = cj / (BN / 8), c8 = (cj % (BN / 8)) * 8;
                int sc = swz_chunk(cj % (BN / 8), row);
                cpa16(dB + row * BN + sc * 8, gB + (size_t)row * N + c8);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < KT) issue(s, s);
        cpa_commit();
    }

    // ldmatrix source addresses. row&7 is what the swizzle XORs with; for both A
    // (row = mt*16 + lane&15) and B (row = lane&15 + k16*16) the low 3 bits are
    // (lane&15)&7, independent of mt/nt/k16 -- so precompute it once.
    #ifdef SWZG4
    const int a7 = (lane & 15) & 3;
#else
    const int a7 = (lane & 15) & 7;
#endif
    unsigned rowA[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        rowA[mt] = (unsigned)(wm * WTM + mt * 16 + (lane & 15)) * BK;
    const unsigned colAbase = (unsigned)(lane >> 4);   // +2*k16 chunks

    unsigned colB[NT];
    #ifdef SWZG4
    const int b7 = (lane & 15) & 3;
#else
    const int b7 = (lane & 15) & 7;
#endif
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        int chunk = wn * (WTN / 8) + nt;
        colB[nt] = (unsigned)swz_chunk(chunk, b7) * 8;   // rowwise add later
    }
    const unsigned rowB0 = (unsigned)(lane & 15) * BN;   // +k16*16 rows

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
        unsigned a[2][MT][4], b[2][NT][2];
        // prologue k16=0
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            unsigned sc = swz_chunk((int)colAbase + 0, a7) * 8;
            ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            // rowB = (lane&15)+0 ; swizzle already folded into colB
            ldsm_x2_trans(b[0][nt], smem_u32(sB) + oB + rowB0 * 2 + colB[nt] * 2);
        }
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    unsigned sc = swz_chunk((int)colAbase + 2 * k1, a7) * 8;
                    ldsm_x4(a[nxt][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
                }
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    unsigned rowB = rowB0 + (unsigned)k1 * 16 * BN;
                    ldsm_x2_trans(b[nxt][nt], smem_u32(sB) + oB + rowB * 2 + colB[nt] * 2);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma16816(acc[mt][nt], a[cur][mt], b[cur][nt]);
        }
    };

    int buf = 0;
    for (int kt = 0; kt < KT; kt++) {
        cpa_wait<STAGES - 2>();
        __syncthreads();
        compute(buf);
        int nxt = kt + STAGES - 1;
        if (nxt < KT) issue(nxt, nxt % STAGES);
        cpa_commit();
        buf = (buf + 1) % STAGES;
    }

#pragma unroll
    for (int mt = 0; mt < MT; mt++)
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

    CK(cudaFuncSetAttribute(gemm_swz, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            SMEM_BYTES));
    dim3 grid(N / BN, M / BM);
    int nblk = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, gemm_swz, WARPS * 32, SMEM_BYTES);
    printf("smem %d B, grid (%d,%d), %d warps, %d CTA/SM\n", SMEM_BYTES, grid.x,
           grid.y, WARPS, nblk);

    CK(cudaMemset(dC, 0, hC.size() * 2));
    gemm_swz<<<grid, WARPS * 32, SMEM_BYTES>>>(dA, dB, dC, M, N, K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));

    int bad = 0, checked = 0;
    double worst = 0;
    std::mt19937 r2(7);
    for (int t = 0; t < 500; t++) {
        int i = r2() % M, j = r2() % N;
        float ref = 0;
        for (int k = 0; k < K; k++)
            ref += __half2float(hA[(size_t)i * K + k]) * __half2float(hB[(size_t)k * N + j]);
        float got = __half2float(hC[(size_t)i * N + j]);
        double err = std::fabs(got - ref) / std::max(1.0, (double)std::fabs(ref));
        worst = std::max(worst, err);
        if (err > 1e-2) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel err %.2e)\n",
           bad ? "FAIL" : "ok", bad, checked, worst);
    if (bad) return 2;

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    for (int w = 0; w < 3; w++)
        gemm_swz<<<grid, WARPS * 32, SMEM_BYTES>>>(dA, dB, dC, M, N, K);
    CK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++)
        gemm_swz<<<grid, WARPS * 32, SMEM_BYTES>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(t1);
    CK(cudaEventSynchronize(t1));
    float ms;
    cudaEventElapsedTime(&ms, t0, t1);
    ms /= iters;
    printf("gemm_swz M=%d N=%d K=%d: %.3f ms  %.1f TF/s  (%.0f%% of cuBLAS 96.4)\n",
           M, N, K, ms, 2.0 * M * N * K / ms / 1e9,
           2.0 * M * N * K / ms / 1e9 / 96.4 * 100.0);
    return 0;
}
