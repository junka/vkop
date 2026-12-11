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
#include <cuda_fp8.h>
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
// The byte-weight body needs three shared tiles per stage (A fp16, B raw
// bytes, B dequantized fp16), so a stage is 20 KiB and its stage count is its
// own knob: 3 stages = 60 KiB (b3's 99 KiB opt-in, but only 1 CTA/SM), 2 = 40
// KiB (fits a 48 KiB-class device and 2 CTA/SM). Default 2.
#ifndef BSTAGES
#define BSTAGES 2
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

// ===========================================================================
// Byte-weight (int8 / fp8 e4m3 / fp8 e5m2) GEMM.
//
// This is the shape the op actually feeds: [A_fp16, B_byte, scale(N)] -- a
// quantized weight with a per-output-column dequant scale, NOT a dense 8-bit
// activation. So the MMA after dequant is plain fp16 (m16n8k16), and this
// kernel is gemm16_body with two changes:
//   * B is staged as raw bytes (cp.async, half the traffic of an fp16 B) and
//     dequantized into the SAME swizzled fp16 tile the fp16 kernel builds, so
//     the compute/epilogue are identical;
//   * the per-column scale is folded into the epilogue (once per output
//     element, out of the K loop -- the whole point of separating it).
//
// The 8-bit mma (m16n8k32) is NOT used and is the wrong tool here: it needs
// both operands 8-bit, and the activation is fp16. See the README.
//
// smem per stage = A(8K) + B_raw(4K) + B_fp16(8K) = 20 KiB; 3 stages = 60 KiB
// (fits b3's 99 KiB opt-in; for a 48 KiB-class device use STAGES=2 = 40 KiB).
enum { kFmtS8 = 0, kFmtE4M3 = 1, kFmtE5M2 = 2 };

__device__ __forceinline__ __half deq_byte(int fmt, unsigned char b) {
    if (fmt == kFmtS8) return __int2half_rn((int)(signed char)b);
    if (fmt == kFmtE4M3) {
        __nv_fp8_e4m3 e;
        e.__x = b;
        return __half((float)e);
    }
    __nv_fp8_e5m2 e;
    e.__x = b;
    return __half((float)e);
}

// 8 consecutive weight bytes -> 16 bytes (8 halves), packed into a uint4.
__device__ __forceinline__ uint4 deq8(int fmt, const unsigned char *p) {
    unsigned w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned short h = __half_as_ushort(deq_byte(fmt, p[i]));
        w[i >> 1] |= (unsigned)h << (16 * (i & 1));
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Same 128x128 CTA tile / 64x64 warp tile as gemm16_body, but B is a byte
// weight [K][N] with a per-column scale.
template <int FMT>
__device__ __forceinline__ void gemm_byte_body(
    const __half *__restrict__ A, const unsigned char *__restrict__ Bb,
    float *__restrict__ Ws, __half *__restrict__ C,
    const float *__restrict__ Sc, int M, int N, int K, int KTP, int KS) {
    extern __shared__ __half smem_raw[];
    char *base = reinterpret_cast<char *>(smem_raw);
    __half *sA = reinterpret_cast<__half *>(base);
    unsigned char *sBraw = reinterpret_cast<unsigned char *>(
        base + (size_t)BSTAGES * SA_STAGE * 2);
    __half *sB = reinterpret_cast<__half *>(
        base + (size_t)BSTAGES * (SA_STAGE * 2 + SB_STAGE));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kt0 = blockIdx.z * KTP;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    // ---- A staging (identical to gemm16_body: cp.async fp16, swizzled) ----
    static_assert((BM * BK / 8) % (WARPS * 32) == 0 && (BM * BK / 8) >= WARPS * 32,
                  "hoisted A walk needs BM*BK/8 to split evenly over the warps");
    const int a_row0 = tid / (BK / 8);
    const int a_chunk = tid % (BK / 8);
    const int a_c8 = a_chunk * 8;
    const int a_sc = swz_chunk(a_chunk, a_row0) * 8;
    const int a_sbase = a_row0 * BK + a_sc;
    const int a_sstride = ((WARPS * 32) / (BK / 8)) * BK;
    const size_t a_gstride = (size_t)((WARPS * 32) / (BK / 8)) * K;
    const int A_ITERS = (BM * BK / 8) / (WARPS * 32);

    // ---- B staging: cp.async raw bytes, [BK][BN], 16-byte (16-column) chunks.
    // BK*BN/16 chunks split over WARPS*32 threads.
    static_assert((BK * BN / 16) % (WARPS * 32) == 0,
                  "byte B walk needs BK*BN/16 to split evenly over the warps");
    const int B_ITERS = (BK * BN / 16) / (WARPS * 32);
    const int b_row0 = tid / (BN / 16);          // raw row this thread starts on
    const int b_col16 = tid % (BN / 16);         // 16-byte (16-col) chunk
    const int b_sstride = ((WARPS * 32) / (BN / 16)) * BN;

    auto issue = [&](int n, int buf) {
        const int kt = kt0 + n;
        __half *dA = sA + buf * SA_STAGE;
        unsigned char *dB = sBraw + (size_t)buf * SB_STAGE;
        const __half *gA =
            A + (size_t)bm * K + (size_t)kt * BK + (size_t)a_row0 * K + a_c8;
        const unsigned char *gB =
            Bb + (size_t)(kt * BK) * N + bn + (size_t)b_row0 * N + b_col16 * 16;
#pragma unroll
        for (int i = 0; i < A_ITERS; i++)
            cpa16(dA + a_sbase + i * a_sstride, gA + i * a_gstride);
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            cpa16(dB + b_row0 * BN + b_col16 * 16 + i * b_sstride,
                  gB + (size_t)i * ((size_t)((WARPS * 32) / (BN / 16)) * N));
    };

    // Dequant one stage's raw byte tile into the swizzled fp16 tile. Each
    // thread converts BK*(BN/8)/(WARPS*32) 8-half chunks; chunk c of row r
    // lands at swizzled column c' = swz_chunk(c, r) so the layout is
    // byte-for-byte what gemm16_body's B tile is.
    const int D_ITERS = (BK * (BN / 8)) / (WARPS * 32);
    auto dequant = [&](int buf) {
        const unsigned char *raw = sBraw + (size_t)buf * SB_STAGE;
        __half *dst = sB + buf * SB_STAGE;
#pragma unroll
        for (int i = 0; i < D_ITERS; i++) {
            const int ci = tid + i * (WARPS * 32);
            const int r = ci / (BN / 8);
            const int c = ci % (BN / 8);
            const unsigned char *src = raw + r * BN + c * 8;
            const int c2 = swz_chunk(c, r);
            *reinterpret_cast<uint4 *>(dst + r * BN + c2 * 8) = deq8(FMT, src);
        }
    };

#pragma unroll
    for (int s = 0; s < BSTAGES - 1; s++) {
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
                for (int nt = 0; nt < NT; nt++) mma_f16(acc[mt][nt], a[cur][mt], b[cur][nt]);
        }
    };

    int buf = 0;
    for (int n = 0; n < KTP; n++) {
        cpa_wait<BSTAGES - 2>();
        __syncthreads();
        dequant(buf);           // raw bytes -> swizzled fp16 tile
        __syncthreads();        // tile visible to every warp before compute
        compute(buf);
        int nxt = n + BSTAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % BSTAGES);
        cpa_commit();
        buf = (buf + 1) % BSTAGES;
    }

    float *W = Ws + (size_t)blockIdx.z * M * N;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            // Per-column dequant scale, once per output element (out of the K
            // loop). Both split-K partials and the direct write carry it; the
            // reduce then just sums already-scaled partials (linear in scale).
            const float s0 = Sc[col0], s1 = Sc[col0 + 1];
            if (KS == 1) {
                C[(size_t)row0 * N + col0] = __float2half(acc[mt][nt][0] * s0);
                C[(size_t)row0 * N + col0 + 1] = __float2half(acc[mt][nt][1] * s1);
                C[(size_t)(row0 + 8) * N + col0] = __float2half(acc[mt][nt][2] * s0);
                C[(size_t)(row0 + 8) * N + col0 + 1] = __float2half(acc[mt][nt][3] * s1);
            } else {
                W[(size_t)row0 * N + col0] = acc[mt][nt][0] * s0;
                W[(size_t)row0 * N + col0 + 1] = acc[mt][nt][1] * s1;
                W[(size_t)(row0 + 8) * N + col0] = acc[mt][nt][2] * s0;
                W[(size_t)(row0 + 8) * N + col0 + 1] = acc[mt][nt][3] * s1;
            }
        }
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_s8_swz(const __half *__restrict__ A,
                 const unsigned char *__restrict__ Bb, float *__restrict__ Ws,
                 __half *__restrict__ C, const float *__restrict__ Sc, int M,
                 int N, int K, int KTP, int KS) {
    gemm_byte_body<kFmtS8>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_e4m3_swz(const __half *__restrict__ A,
                   const unsigned char *__restrict__ Bb,
                   float *__restrict__ Ws, __half *__restrict__ C,
                   const float *__restrict__ Sc, int M, int N, int K, int KTP,
                   int KS) {
    gemm_byte_body<kFmtE4M3>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_e5m2_swz(const __half *__restrict__ A,
                   const unsigned char *__restrict__ Bb,
                   float *__restrict__ Ws, __half *__restrict__ C,
                   const float *__restrict__ Sc, int M, int N, int K, int KTP,
                   int KS) {
    gemm_byte_body<kFmtE5M2>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS);
}