// Multi-precision cp.async GEMM for the VK_NV_cuda_kernel_launch bridge.
//
// Per-warp 64x64 tile on the XOR-swizzled shared memory of gemm_swz_probe.cu,
// with split-K (grid.z = KS, fp32 partials + a reduce pass).
//
// PRECISIONS. Two families, one body:
//   * 16-bit (fp16, bf16): mma.m16n8k16, BK = 32 halfs (64-byte rows), B is
//     [BK][BN] read with ldmatrix x2.trans. fp16 and bf16 differ ONLY in the
//     mma mnemonic and the output conversion -- the fragments, the swizzle and
//     every address are identical, so they share one templated body.
//   * 8-bit (e4m3/e5m2/s8): mma.m16n8k32, a DIFFERENT fragment layout. A is
//     still ldmatrix x4 on [M][K], but B must be ldmatrix x2 NON-transposed on
//     an [N][K] shared tile (verified 0/128 bad against a scalar reference).
//     That layout forces a strided global read (the weight is [K][N] row-major,
//     so a 16-byte sB chunk gathers 16 rows), which cp.async cannot coalesce --
//     so the 8-bit family is NOT instantiated here. It needs a transposed load
//     or a pre-transposed weight before it is worth shipping; see the README.
//
// Swizzle: chunk' = (chunk & ~3) | ((chunk ^ row) & 3)  (64-byte groups).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <type_traits>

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
__device__ __forceinline__ int swz_chunk(int chunk, int row) {
    return (chunk & ~3) | ((chunk ^ row) & 3);
}

// One 128x128 CTA tile, per-warp 64x64, XOR-swizzled smem, cp.async pipeline.
// E and OUT are the operand / output element types (__half or __nv_bfloat16);
// they have the same 2-byte layout, so the geometry below is shared.
template <typename E, typename OUT>
__device__ __forceinline__ void gemm16_body(
    const E *__restrict__ A, const E *__restrict__ B, float *__restrict__ Ws,
    OUT *__restrict__ C, int M, int N, int K, int KTP, int KS) {
    extern __shared__ __half smem_raw[];
    E *sA = reinterpret_cast<E *>(smem_raw);
    E *sB = sA + SA_STAGE * STAGES;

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

    // Hoisted cp.async walk. With WARPS*32 threads the A chunks (BM*BK/8) and B
    // chunks (BK*BN/8) each divide evenly, and a thread's chunk column -- hence
    // its swizzle XOR -- is fixed while its rows advance by a constant stride.
    // Precomputing base/strides turns the issue loop into fixed-base pointer
    // increments, dropping the per-iteration div/mod/mul the naive form did
    // inside the hottest part of the kernel (~66 -> ~74 TF/s at 4096^3).
    static_assert((BM * BK / 8) % (WARPS * 32) == 0 && (BM * BK / 8) >= WARPS * 32,
                  "hoisted A walk needs BM*BK/8 to split evenly over the warps");
    static_assert((BK * BN / 8) % (WARPS * 32) == 0 && (BK * BN / 8) >= WARPS * 32,
                  "hoisted B walk needs BK*BN/8 to split evenly over the warps");
    const int a_row0 = tid / (BK / 8);
    const int a_chunk = tid % (BK / 8);
    const int a_c8 = a_chunk * 8;
    const int a_sc = swz_chunk(a_chunk, a_row0) * 8;
    const int a_sbase = a_row0 * BK + a_sc;
    const int a_sstride = ((WARPS * 32) / (BK / 8)) * BK;
    const size_t a_gstride = (size_t)((WARPS * 32) / (BK / 8)) * K;
    const int b_row0 = tid / (BN / 8);
    const int b_chunk = tid % (BN / 8);
    const int b_c8 = b_chunk * 8;
    const int b_sc = swz_chunk(b_chunk, b_row0) * 8;
    const int b_sbase = b_row0 * BN + b_sc;
    const int b_sstride = ((WARPS * 32) / (BN / 8)) * BN;
    const size_t b_gstride = (size_t)((WARPS * 32) / (BN / 8)) * N;
    const int A_ITERS = (BM * BK / 8) / (WARPS * 32);
    const int B_ITERS = (BK * BN / 8) / (WARPS * 32);

    auto issue = [&](int n, int buf) {   // n = local K-tile within this split
        const int kt = kt0 + n;
        E *dA = sA + buf * SA_STAGE;
        E *dB = sB + buf * SB_STAGE;
        const E *gA =
            A + (size_t)bm * K + (size_t)kt * BK + (size_t)a_row0 * K + a_c8;
        const E *gB =
            B + (size_t)(kt * BK) * N + bn + (size_t)b_row0 * N + b_c8;
#pragma unroll
        for (int i = 0; i < A_ITERS; i++)
            cpa16(dA + a_sbase + i * a_sstride, gA + i * a_gstride);
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            cpa16(dB + b_sbase + i * b_sstride, gB + i * b_gstride);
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
                for (int nt = 0; nt < NT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                    else
                        mma_bf16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                }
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

    // KS==1: write OUT C directly (no partial + reduce round trip). KS>1: fp32
    // partial for this split index, summed by the reduce pass.
    float *W = Ws + (size_t)blockIdx.z * M * N;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            if (KS == 1) {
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
            } else {
                W[(size_t)row0 * N + col0] = acc[mt][nt][0];
                W[(size_t)row0 * N + col0 + 1] = acc[mt][nt][1];
                W[(size_t)(row0 + 8) * N + col0] = acc[mt][nt][2];
                W[(size_t)(row0 + 8) * N + col0 + 1] = acc[mt][nt][3];
            }
        }
}

// fp16 entry points (unchanged names -- the shipped route binds these).
extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_f16_swz(const __half *__restrict__ A, const __half *__restrict__ B,
                  float *__restrict__ Ws, __half *__restrict__ C, int M, int N,
                  int K, int KTP, int KS) {
    gemm16_body<__half, __half>(A, B, Ws, C, M, N, K, KTP, KS);
}

// bf16 entry points: same body, mma.bf16 + bf16 output.
extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                   const __nv_bfloat16 *__restrict__ B, float *__restrict__ Ws,
                   __nv_bfloat16 *__restrict__ C, int M, int N, int K, int KTP,
                   int KS) {
    gemm16_body<__nv_bfloat16, __nv_bfloat16>(A, B, Ws, C, M, N, K, KTP, KS);
}

extern "C" __global__ void vkop_gemm_f16_red(const float *__restrict__ Ws,
                                             __half *__restrict__ C, size_t MN,
                                             int KS) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = 0.f;
    for (int k = 0; k < KS; k++) s += Ws[(size_t)k * MN + i];
    C[i] = __float2half(s);
}

extern "C" __global__ void vkop_gemm_bf16_red(const float *__restrict__ Ws,
                                              __nv_bfloat16 *__restrict__ C,
                                              size_t MN, int KS) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = 0.f;
    for (int k = 0; k < KS; k++) s += Ws[(size_t)k * MN + i];
    C[i] = __float2bfloat16(s);
}
