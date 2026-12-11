// TMA-staged fp16/bf16 GEMM (sm_90+ only). Arch-guarded: on sm_89 (b3, Ada) the
// entire file compiles to nothing, so b3 keeps its cp.async kernel untouched.
//
// Descriptor layout: SWIZZLE_NONE -> TMA writes the tile row-major, so the
// shared addressing is plain (row*BK + col). That removes any dependence on
// TMA's swizzle permutation and is the layout this file was validated against
// (bit-exact against K*wpat(j) on 128x128x128 .. 128x1024x256).
//
// One stage: the TMA copy and the MMA do not overlap yet (that is the next
// step, and needs the measured TMA swizzle: A 64B rows seg^=((row>>1)&3),
// B 128B rows seg^=(row&7), both recorded from Thor). Single stage at
// 128x128x32 is 16 KiB of shared, well inside the sm_90 budget.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

#define BM 128
#define BN 128
#define BK 32
#define WM 2
#define WN 2
#define WTM 64
#define WTN 64
#define WARPS (WM * WN)
#define MT (WTM / 16)
#define NT (WTN / 8)
#define SA_STAGE (BM * BK)
#define SB_STAGE (BK * BN)
// mbarrier lives at the end of dynamic shared: static shared would be placed
// before the dynamic block and break TMA's required 128-B base alignment.
#define SMEM_BYTES ((SA_STAGE + SB_STAGE) * 2 + 8)

__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void tma2d(void *dst, const void *tm, int x, int y,
                                      unsigned bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
        ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
            smem_u32(dst)),
        "l"(tm), "r"(x), "r"(y), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void mb_init(unsigned b, unsigned cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(cnt));
}
__device__ __forceinline__ void mb_expect(unsigned b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b),
                 "r"(bytes));
}
__device__ __forceinline__ void mb_wait(unsigned b, unsigned phase) {
    unsigned p;
    do {
        asm volatile(
            "{.reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;"
            " selp.b32 %0, 1, 0, P;}\n"
            : "=r"(p)
            : "r"(b), "r"(phase));
    } while (!p);
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const unsigned (&a)[4],
                                        const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <typename E, typename OUT>
__device__ __forceinline__ void gemm_tma_body(
    const CUtensorMap &ta, const CUtensorMap &tb, OUT *__restrict__ C, int M, int N,
    int K, int KTP) {
    extern __shared__ __align__(128) __half smem_raw[];
    E *sA = reinterpret_cast<E *>(smem_raw);          // [BM][BK] row-major
    E *sB = sA + SA_STAGE;                            // [BK][BN] row-major
    unsigned long long *mbar =
        reinterpret_cast<unsigned long long *>(sB + SB_STAGE);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const unsigned bar = smem_u32(mbar);

    if (tid == 0) {
        mb_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    // Identity-layout (SWIZZLE_NONE) fragment addresses, mirroring the cp.async
    // kernel's math without the XOR.
    unsigned rowA[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        rowA[mt] = (unsigned)(wm * WTM + mt * 16 + (lane & 15)) * BK;
    const unsigned colAbase = (unsigned)(lane >> 4);
    unsigned colB[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        colB[nt] = (unsigned)(wn * (WTN / 8) + nt) * 8;  // identity: chunk*8
    const unsigned rowB0 = (unsigned)(lane & 15) * BN;

    for (int kt = 0; kt < KTP; kt++) {
        if (tid == 0) {
            mb_expect(bar, (SA_STAGE + SB_STAGE) * 2);
            tma2d(sA, &ta, kt * BK, bm, bar);   // A tile: cols {k}, rows {m}
            tma2d(sB, &tb, bn, kt * BK, bar);   // B tile: cols {n}, rows {k}
        }
        mb_wait(bar, (unsigned)(kt & 1));
        __syncthreads();

        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            unsigned sc = colAbase * 16;
            ldsm_x4(a[0][mt], smem_u32(sA) + rowA[mt] * 2 + sc);
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
            ldsm_x2_trans(b[0][nt], smem_u32(sB) + rowB0 * 2 + colB[nt] * 2);
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    unsigned sc = (colAbase + 2 * k1) * 16;
                    ldsm_x4(a[nxt][mt], smem_u32(sA) + rowA[mt] * 2 + sc);
                }
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    unsigned rowB = rowB0 + (unsigned)k1 * 16 * BN;
                    ldsm_x2_trans(b[nxt][nt], smem_u32(sB) + rowB * 2 + colB[nt] * 2);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                    else
                        mma_bf16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                }
        }
        __syncthreads();  // all reads done before the next TMA overwrites
    }

#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            auto sto = [&](int r, int c, float v) {
                if constexpr (std::is_same<OUT, __half>::value)
                    C[(size_t)r * N + c] = __float2half(v);
                else
                    C[(size_t)r * N + c] = __float2bfloat16(v);
            };
            sto(row0, col0, acc[mt][nt][0]);
            sto(row0, col0 + 1, acc[mt][nt][1]);
            sto(row0 + 8, col0, acc[mt][nt][2]);
            sto(row0 + 8, col0 + 1, acc[mt][nt][3]);
        }
}

extern "C" __global__ void __launch_bounds__(WARPS * 32)
vkop_gemm_tma_f16(const __grid_constant__ CUtensorMap ta,
                  const __grid_constant__ CUtensorMap tb, __half *__restrict__ C,
                  int M, int N, int K, int KTP) {
    gemm_tma_body<__half, __half>(ta, tb, C, M, N, K, KTP);
}
extern "C" __global__ void __launch_bounds__(WARPS * 32)
vkop_gemm_tma_bf16(const __grid_constant__ CUtensorMap ta,
                   const __grid_constant__ CUtensorMap tb,
                   __nv_bfloat16 *__restrict__ C, int M, int N, int K, int KTP) {
    gemm_tma_body<__nv_bfloat16, __nv_bfloat16>(ta, tb, C, M, N, K, KTP);
}

#endif  // __CUDA_ARCH__ >= 900
