// Probe 3: per-warp 64x64 tile + split-K, on top of the XOR-swizzled smem of
// gemm_swz_probe.cu.
//
// Two additions over probe 2:
//   * per-warp 64x64 (128 accumulator regs/warp, 4-warp CTA) — measured 66.8 vs
//     63.1 for 64x32 at 4096^3.
//   * split-K: grid is (N/BN, M/BM, KS). Each block reduces a K slice into an
//     fp32 partial; a second kernel sums the KS partials into fp16 C. This is
//     the lever for shapes whose (N/BN)*(M/BM) grid underfills the SMs (tall-N
//     skinny-M, i.e. lm_head), where the K loop is long but there is too little
//     M/N parallelism. At a full grid (4096^3) it should not help.
//
//   ./gemm_swz_sk M N K iters [KS]
//
// Swizzle: chunk' = (chunk & ~3) | ((chunk ^ row) & 3)  (64-byte groups).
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
#define BK 32
#endif
#ifndef STAGES
#define STAGES 3
#endif
#ifndef WM
#define WM 2
#endif
#ifndef WN
#define WN 2
#endif
#ifndef WTM
#define WTM 64
#endif
#ifndef WTN
#define WTN 64
#endif
#ifndef MINBLK
#define MINBLK 1
#endif

#define WARPS (WM * WN)
#define MT (WTM / 16)
#define NT (WTN / 8)
#define SA_STAGE (BM * BK)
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
__device__ __forceinline__ int swz_chunk(int chunk, int row) {
    return (chunk & ~3) | ((chunk ^ row) & 3);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
gemm_swz_sk(const __half *__restrict__ A, const __half *__restrict__ B,
            float *__restrict__ Ws, __half *__restrict__ C, int M, int N, int K,
            int KTP, int KS) {
    extern __shared__ __half smem[];
    __half *sA = smem;
    __half *sB = smem + SA_STAGE * STAGES;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kt0 = blockIdx.z * KTP;   // this block's first K tile

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    auto issue = [&](int n, int buf) {   // n = local K-tile within this split
        const int kt = kt0 + n;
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
        if (s < KTP) issue(s, s);
        cpa_commit();
    }

    const int a3 = (lane & 15) & 3;
    unsigned rowA[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        rowA[mt] = (unsigned)(wm * WTM + mt * 16 + (lane & 15)) * BK;
    const unsigned colAbase = (unsigned)(lane >> 4);
    const int b3 = (lane & 15) & 3;
    unsigned colB[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        int chunk = wn * (WTN / 8) + nt;
        colB[nt] = (unsigned)swz_chunk(chunk, b3) * 8;
    }
    const unsigned rowB0 = (unsigned)(lane & 15) * BN;

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            unsigned sc = swz_chunk((int)colAbase + 0, a3) * 8;
            ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
            ldsm_x2_trans(b[0][nt], smem_u32(sB) + oB + rowB0 * 2 + colB[nt] * 2);
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    unsigned sc = swz_chunk((int)colAbase + 2 * k1, a3) * 8;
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
    for (int n = 0; n < KTP; n++) {
        cpa_wait<STAGES - 2>();
        __syncthreads();
        compute(buf);
        int nxt = n + STAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % STAGES);
        cpa_commit();
        buf = (buf + 1) % STAGES;
    }

    // KS==1: write fp16 C directly (no partial + reduce round trip). KS>1:
    // fp32 partial for this split index, summed by reduce_k.
    float *W = Ws + (size_t)blockIdx.z * M * N;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            if (KS == 1) {
                C[(size_t)row0 * N + col0] = __float2half(acc[mt][nt][0]);
                C[(size_t)row0 * N + col0 + 1] = __float2half(acc[mt][nt][1]);
                C[(size_t)(row0 + 8) * N + col0] = __float2half(acc[mt][nt][2]);
                C[(size_t)(row0 + 8) * N + col0 + 1] = __float2half(acc[mt][nt][3]);
            } else {
                W[(size_t)row0 * N + col0] = acc[mt][nt][0];
                W[(size_t)row0 * N + col0 + 1] = acc[mt][nt][1];
                W[(size_t)(row0 + 8) * N + col0] = acc[mt][nt][2];
                W[(size_t)(row0 + 8) * N + col0 + 1] = acc[mt][nt][3];
            }
        }
}

__global__ void reduce_k(const float *__restrict__ Ws, __half *__restrict__ C,
                         size_t MN, int KS) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = 0.f;
    for (int k = 0; k < KS; k++) s += Ws[(size_t)k * MN + i];
    C[i] = __float2half(s);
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
    int KS = argc > 5 ? atoi(argv[5]) : 4;
    if (M % BM || N % BN || K % BK || (K / BK) % KS) {
        printf("need M%%%d==0 N%%%d==0 K%%%d==0 and (K/%d)%%%d==0\n", BM, BN, BK, BK, KS);
        return 1;
    }
    const int KTP = (K / BK) / KS;

    std::vector<__half> hA((size_t)M * K), hB((size_t)K * N), hC((size_t)M * N);
    std::mt19937 rng(1);
    auto rnd = [&] { return (float)((int)(rng() % 2001) - 1000) / 4000.f; };
    for (auto &v : hA) v = __float2half(rnd());
    for (auto &v : hB) v = __float2half(rnd());

    __half *dA, *dB, *dC;
    float *dW;
    CK(cudaMalloc(&dA, hA.size() * 2));
    CK(cudaMalloc(&dB, hB.size() * 2));
    CK(cudaMalloc(&dC, hC.size() * 2));
    CK(cudaMalloc(&dW, (size_t)KS * M * N * 4));
    CK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

    CK(cudaFuncSetAttribute(gemm_swz_sk, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            SMEM_BYTES));
    dim3 grid(N / BN, M / BM, KS);
    int nblk = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, gemm_swz_sk, WARPS * 32, SMEM_BYTES);
    printf("smem %d B, grid (%d,%d,%d) = %d blocks, %d warps, %d CTA/SM, KTP=%d\n",
           SMEM_BYTES, grid.x, grid.y, grid.z, grid.x * grid.y * grid.z, WARPS, nblk, KTP);

    auto run = [&]() {
        gemm_swz_sk<<<grid, WARPS * 32, SMEM_BYTES>>>(dA, dB, dW, dC, M, N, K, KTP, KS);
        if (KS > 1) {
            size_t MN = (size_t)M * N;
            reduce_k<<<(unsigned)((MN + 255) / 256), 256>>>(dW, dC, MN, KS);
        }
    };
    CK(cudaMemset(dC, 0, hC.size() * 2));
    run();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));

    int bad = 0, checked = 0;
    double worst = 0;
    std::mt19937 r2(7);
    int samples = M * N > 1000000 ? 400 : 60;
    for (int t = 0; t < samples; t++) {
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
    for (int w = 0; w < 3; w++) run();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++) run();
    cudaEventRecord(t1);
    CK(cudaEventSynchronize(t1));
    float ms;
    cudaEventElapsedTime(&ms, t0, t1);
    ms /= iters;
    printf("gemm_swz_sk M=%d N=%d K=%d KS=%d: %.3f ms  %.1f TF/s  (%.0f%% of cuBLAS 96.4)\n",
           M, N, K, KS, ms, 2.0 * M * N * K / ms / 1e9,
           2.0 * M * N * K / ms / 1e9 / 96.4 * 100.0);
    return 0;
}
