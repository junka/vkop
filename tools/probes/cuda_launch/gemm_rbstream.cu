// Probe 4: "small warp tile + register-budgeted epilogue + stream-K" -- the
// last lever the README says is needed to close the gap to cuBLAS on Ada
// (66-75 TF/s now, 96.4 is the cuBLAS target, 105-107 is pure mma).
//
// Three ideas, each independently switchable so the A/B can attribute:
//
//   1. SMALLER WARP TILE, BIGGER CTA. The shipped winner is 4 warps x 64x64
//      (128 accumulator regs/warp, 213 regs total) at 2 CTA/SM = 8 warps/SM.
//      Its mma-only ceiling is 91 TF/s because 8 resident warps cannot hide
//      mma+load+ldsm latency. Here the CTA tile stays 128x128 (reuse unchanged)
//      but is split over 8 warps x 64x32 (64 accumulator regs/warp), so 2
//      CTA/SM = 16 resident warps -- double the warp-level parallelism that
//      the mma-only measurements said is the actual limiter.
//
//   2. REGISTER BUDGET (PIPE=0). The shipped body double-buffers the ldmatrix
//      fragments (a[2][MT][4], b[2][NT][2]) to software-pipeline the smem reads
//      inside one warp. With 16 warps/SM that intra-warp pipeline is redundant
//      and it costs 24 registers that would drop the kernel to 1 CTA/SM.
//      PIPE=0 single-buffers the fragments and relies on inter-warp
//      parallelism, keeping the whole kernel under the 128-register budget
//      that 8 warps x 2 CTA/SM requires (8*32*128*2 == 65536).
//
//   3. STREAM-K. Split-K only fills an *underfilled* grid; at a full grid the
//      last wave is a tail. Stream-K instead shares the total K-step work
//      evenly across exactly the resident CTAs (grid.x == SM*CTA/SM), letting
//      a CTA's range straddle output tiles. Tiles touched by one CTA write fp16
//      C directly; a straddled tile gets one float slot per contributor and the
//      last contributor reduces the slots and writes fp16 C (no full-output
//      float workspace, no atomics on the data path).
//
// Configs and schedulers are template parameters, so the old shape and the new
// ones are instantiated into ONE binary and benchmarked interleaved -- the only
// fair way on b3, whose SM clock swings 1500 MHz <-> 3105 MHz under load.
//
//   ./gemm_rbstream M N K iters [ab|new|stream|all]
//
// Swizzle: chunk' = (chunk & ~3) | ((chunk ^ row) & 3)   (64-byte groups).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

// ---------------------------------------------------------------------------
// device primitives (identical to the shipped gemm_f16_swz.cu)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// compile-time shape
// ---------------------------------------------------------------------------
template <int BM_, int BN_, int BK_, int STAGES_, int WM_, int WN_, int WTM_,
          int WTN_, int PIPE_, int MINBLK_, int EPI_ = 0>
struct Cfg {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_;
    static constexpr int WM = WM_, WN = WN_, WTM = WTM_, WTN = WTN_;
    static constexpr int PIPE = PIPE_, MINBLK = MINBLK_, EPI = EPI_;
    static constexpr int WARPS = WM * WN;
    static constexpr int THREADS = WARPS * 32;
    static constexpr int MT = WTM / 16;
    static constexpr int NT = WTN / 8;
    static constexpr int SA_STAGE = BM * BK;
    static constexpr int SB_STAGE = BK * BN;
    static constexpr int SMEM = (SA_STAGE + SB_STAGE) * STAGES * 2;
    static constexpr int A_ITERS = (BM * BK / 8) / THREADS;
    static constexpr int B_ITERS = (BK * BN / 8) / THREADS;
    // Epilogue scratch: the CTA's C tile, row stride padded by 8 halfs (16 B)
    // so the mma-layout write is conflict-free (without it all 8 rows a warp
    // writes land on one bank).
    static constexpr int EPAD = 8;
    static constexpr int EPI_HALFS = BM * (BN + EPAD);
    static_assert(WM * WTM == BM, "warp grid must cover BM");
    static_assert(WN * WTN == BN, "warp grid must cover BN");
    static_assert((BM * BK / 8) % THREADS == 0, "A walk must split evenly");
    static_assert((BK * BN / 8) % THREADS == 0, "B walk must split evenly");
    static_assert(BK % 16 == 0, "BK must be a multiple of 16 halfs");
    // The epilogue reuses the pipeline smem after the K loop, so its scratch
    // must not exceed it (true whenever BK <= BN).
    static_assert(!EPI || EPI_HALFS <= (SA_STAGE + SB_STAGE) * STAGES,
                  "epilogue scratch must fit the pipeline smem");
};

// Run the cp.async pipeline for K tiles [kt0, ktend) into `acc`. Shared memory
// is the kernel's dynamic array. Caller resets acc before each range.
template <class Cf>
__device__ __forceinline__ void run_range(const __half *__restrict__ A,
                                          const __half *__restrict__ B,
                                          __half *smem, int bm, int bn, int kt0,
                                          int ktend, int N, int K,
                                          float (&acc)[Cf::MT][Cf::NT][4]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % Cf::WM;
    const int wn = warp / Cf::WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    __half *sA = smem;
    __half *sB = smem + Cf::SA_STAGE * Cf::STAGES;

    // hoisted cp.async walk (fixed base, constant strides) -- same as shipped
    const int a_row0 = tid / (Cf::BK / 8);
    const int a_chunk = tid % (Cf::BK / 8);
    const int a_c8 = a_chunk * 8;
    const int a_sc = swz_chunk(a_chunk, a_row0) * 8;
    const int a_sbase = a_row0 * Cf::BK + a_sc;
    const int a_sstride = (Cf::THREADS / (Cf::BK / 8)) * Cf::BK;
    const size_t a_gstride = (size_t)(Cf::THREADS / (Cf::BK / 8)) * K;
    const int b_row0 = tid / (Cf::BN / 8);
    const int b_chunk = tid % (Cf::BN / 8);
    const int b_c8 = b_chunk * 8;
    const int b_sc = swz_chunk(b_chunk, b_row0) * 8;
    const int b_sbase = b_row0 * Cf::BN + b_sc;
    const int b_sstride = (Cf::THREADS / (Cf::BN / 8)) * Cf::BN;
    const size_t b_gstride = (size_t)(Cf::THREADS / (Cf::BN / 8)) * N;

    auto issue = [&](int n, int buf) {
        const int kt = kt0 + n;
        __half *dA = sA + buf * Cf::SA_STAGE;
        __half *dB = sB + buf * Cf::SB_STAGE;
        const __half *gA =
            A + (size_t)bm * K + (size_t)kt * Cf::BK + (size_t)a_row0 * K + a_c8;
        const __half *gB =
            B + (size_t)(kt * Cf::BK) * N + bn + (size_t)b_row0 * N + b_c8;
#pragma unroll
        for (int i = 0; i < Cf::A_ITERS; i++)
            cpa16(dA + a_sbase + i * a_sstride, gA + i * a_gstride);
#pragma unroll
        for (int i = 0; i < Cf::B_ITERS; i++)
            cpa16(dB + b_sbase + i * b_sstride, gB + i * b_gstride);
    };

    const int KTP = ktend - kt0;
#pragma unroll
    for (int s = 0; s < Cf::STAGES - 1; s++) {
        if (s < KTP) issue(s, s);
        cpa_commit();
    }

    const int a3 = (lane & 15) & 3;
    unsigned rowA[Cf::MT];
#pragma unroll
    for (int mt = 0; mt < Cf::MT; mt++)
        rowA[mt] = (unsigned)(wm * Cf::WTM + mt * 16 + (lane & 15)) * Cf::BK;
    const unsigned colAbase = (unsigned)(lane >> 4);
    const int b3 = (lane & 15) & 3;
    unsigned colB[Cf::NT];
#pragma unroll
    for (int nt = 0; nt < Cf::NT; nt++) {
        int chunk = wn * (Cf::WTN / 8) + nt;
        colB[nt] = (unsigned)swz_chunk(chunk, b3) * 8;
    }
    const unsigned rowB0 = (unsigned)(lane & 15) * Cf::BN;

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * Cf::SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * Cf::SB_STAGE * 2);
        // PIPE=1: double-buffered fragments (intra-warp smem pipeline).
        // PIPE=0: single buffer -- the register the budget can afford when the
        // CTA runs 8 warps at 2 CTA/SM; latency is hidden across warps.
        unsigned a[Cf::PIPE ? 2 : 1][Cf::MT][4];
        unsigned b[Cf::PIPE ? 2 : 1][Cf::NT][2];
#pragma unroll
        for (int mt = 0; mt < Cf::MT; mt++) {
            unsigned sc = swz_chunk((int)colAbase + 0, a3) * 8;
            ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
        }
#pragma unroll
        for (int nt = 0; nt < Cf::NT; nt++)
            ldsm_x2_trans(b[0][nt], smem_u32(sB) + oB + rowB0 * 2 + colB[nt] * 2);
#pragma unroll
        for (int k16 = 0; k16 < Cf::BK / 16; k16++) {
            const int cur = Cf::PIPE ? (k16 & 1) : 0;
            const int nxt = Cf::PIPE ? (cur ^ 1) : 0;
            if (Cf::PIPE && k16 + 1 < Cf::BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < Cf::MT; mt++) {
                    unsigned sc = swz_chunk((int)colAbase + 2 * k1, a3) * 8;
                    ldsm_x4(a[nxt][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
                }
#pragma unroll
                for (int nt = 0; nt < Cf::NT; nt++) {
                    unsigned rowB = rowB0 + (unsigned)k1 * 16 * Cf::BN;
                    ldsm_x2_trans(b[nxt][nt], smem_u32(sB) + oB + rowB * 2 + colB[nt] * 2);
                }
            }
#pragma unroll
            for (int mt = 0; mt < Cf::MT; mt++)
#pragma unroll
                for (int nt = 0; nt < Cf::NT; nt++)
                    mma16816(acc[mt][nt], a[cur][mt], b[cur][nt]);
            if (!Cf::PIPE && k16 + 1 < Cf::BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < Cf::MT; mt++) {
                    unsigned sc = swz_chunk((int)colAbase + 2 * k1, a3) * 8;
                    ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
                }
#pragma unroll
                for (int nt = 0; nt < Cf::NT; nt++) {
                    unsigned rowB = rowB0 + (unsigned)k1 * 16 * Cf::BN;
                    ldsm_x2_trans(b[0][nt], smem_u32(sB) + oB + rowB * 2 + colB[nt] * 2);
                }
            }
        }
        (void)gid; (void)tig;
    };

    int buf = 0;
    for (int n = 0; n < KTP; n++) {
        cpa_wait<Cf::STAGES - 2>();
        __syncthreads();
        compute(buf);
        int nxti = n + Cf::STAGES - 1;
        if (nxti < KTP) issue(nxti, nxti % Cf::STAGES);
        cpa_commit();
        buf = (buf + 1) % Cf::STAGES;
    }
    // drain so the next range starts with free buffers
    cpa_wait<0>();
    __syncthreads();
}

// direct fp16 write of a per-thread acc tile (the KS==1 / stream-unique case)
template <class Cf>
__device__ __forceinline__ void store_direct(__half *__restrict__ C, int N,
                                             int bm, int bn, int wm, int wn,
                                             const float (&acc)[Cf::MT][Cf::NT][4]) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < Cf::MT; mt++)
#pragma unroll
        for (int nt = 0; nt < Cf::NT; nt++) {
            const int row0 = bm + wm * Cf::WTM + mt * 16 + gid;
            const int col0 = bn + wn * Cf::WTN + nt * 8 + tig * 2;
            C[(size_t)row0 * N + col0] = __float2half(acc[mt][nt][0]);
            C[(size_t)row0 * N + col0 + 1] = __float2half(acc[mt][nt][1]);
            C[(size_t)(row0 + 8) * N + col0] = __float2half(acc[mt][nt][2]);
            C[(size_t)(row0 + 8) * N + col0 + 1] = __float2half(acc[mt][nt][3]);
        }
}

// Epilogue landing through smem: the per-thread acc tile is first written into
// the (reused) pipeline smem in a row-padded layout, then streamed out as
// coalesced 16-byte chunks. The direct store above writes 2 halfs (4 B) per
// lane at stride 8 -> the 32 lanes of a row scatter across 8 sectors; this
// stages them so one warp's row is read back contiguous.
template <class Cf>
__device__ __forceinline__ void store_epi(__half *__restrict__ C, int N, int bm,
                                          int bn, int wm, int wn, __half *smem,
                                          const float (&acc)[Cf::MT][Cf::NT][4]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int ST = Cf::BN + Cf::EPAD;
    // 1) scatter the mma fragment into smem (padded rows -> no bank conflict)
#pragma unroll
    for (int mt = 0; mt < Cf::MT; mt++)
#pragma unroll
        for (int nt = 0; nt < Cf::NT; nt++) {
            const int lr = wm * Cf::WTM + mt * 16 + gid;
            const int lc = wn * Cf::WTN + nt * 8 + tig * 2;
            smem[(size_t)lr * ST + lc] = __float2half(acc[mt][nt][0]);
            smem[(size_t)lr * ST + lc + 1] = __float2half(acc[mt][nt][1]);
            smem[(size_t)(lr + 8) * ST + lc] = __float2half(acc[mt][nt][2]);
            smem[(size_t)(lr + 8) * ST + lc + 1] = __float2half(acc[mt][nt][3]);
        }
    __syncthreads();
    // 2) stream it back out: 8 halfs (16 B) per op, lanes cover BN/8 chunks of
    //    successive rows -> each warp writes a contiguous 16-B run per lane.
    const int chunks = Cf::BN / 8;          // 16-B chunks per row
    const int total = Cf::BM * chunks;
    for (int ci = tid; ci < total; ci += Cf::THREADS) {
        const int r = ci / chunks;
        const int c8 = (ci % chunks) * 8;
        *reinterpret_cast<uint4 *>(C + (size_t)(bm + r) * N + (bn + c8)) =
            *reinterpret_cast<const uint4 *>(smem + (size_t)r * ST + c8);
    }
}

// ---------------------------------------------------------------------------
// scheduler A: classic split-K grid (N/BN, M/BM, KS), fp32 partials + reduce
// ---------------------------------------------------------------------------
template <class Cf>
__global__ void __launch_bounds__(Cf::THREADS, Cf::MINBLK)
gemm_classic(const __half *__restrict__ A, const __half *__restrict__ B,
             float *__restrict__ Ws, __half *__restrict__ C, int M, int N,
             int K, int KTP, int KS, int l2swiz) {
    extern __shared__ __half smem[];
    int bm = blockIdx.y * Cf::BM;
    int bn = blockIdx.x * Cf::BN;
    if (l2swiz > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y;
        if (gN_ > (uint)l2swiz) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = (uint)l2swiz * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * (uint)l2swiz;
            const uint bandW_ = min((uint)l2swiz, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            bm = tm_ * Cf::BM;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * Cf::BN;
        }
    }
    float acc[Cf::MT][Cf::NT][4];
#pragma unroll
    for (int i = 0; i < Cf::MT; i++)
#pragma unroll
        for (int j = 0; j < Cf::NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    const int kt0 = blockIdx.z * KTP;
    run_range<Cf>(A, B, smem, bm, bn, kt0, kt0 + KTP, N, K, acc);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wm = warp % Cf::WM, wn = warp / Cf::WM;
    const int gid = lane >> 2, tig = lane & 3;
    if (KS == 1) {
        if constexpr (Cf::EPI)
            store_epi<Cf>(C, N, bm, bn, wm, wn, smem, acc);
        else
            store_direct<Cf>(C, N, bm, bn, wm, wn, acc);
    } else {
        float *W = Ws + (size_t)blockIdx.z * M * N;
#pragma unroll
        for (int mt = 0; mt < Cf::MT; mt++)
#pragma unroll
            for (int nt = 0; nt < Cf::NT; nt++) {
                const int row0 = bm + wm * Cf::WTM + mt * 16 + gid;
                const int col0 = bn + wn * Cf::WTN + nt * 8 + tig * 2;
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

// ---------------------------------------------------------------------------
// scheduler B: stream-K. grid.x == P resident CTAs; ranges are equal slices of
// the numTiles*ksteps work list. A tile covered by one CTA writes C directly;
// a straddled tile gets one float slot per contributor (slot index from an
// atomic), and the last contributor reduces the slots and writes C.
// ---------------------------------------------------------------------------
template <class Cf>
__global__ void __launch_bounds__(Cf::THREADS, Cf::MINBLK)
gemm_stream(const __half *__restrict__ A, const __half *__restrict__ B,
            float *__restrict__ Ws, __half *__restrict__ C, int M, int N, int K,
            const int *__restrict__ tcount, int *__restrict__ slotcnt,
            int *__restrict__ done, int maxsplit, int numMT, int numTiles,
            int ksteps) {
    extern __shared__ __half smem[];
    const long long U = (long long)numTiles * ksteps;
    const long long u0 = (long long)blockIdx.x * U / gridDim.x;
    const long long u1 = (long long)(blockIdx.x + 1) * U / gridDim.x;
    if (u0 >= u1) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % Cf::WM, wn = warp / Cf::WM;
    const int gid = lane >> 2, tig = lane & 3;
    __shared__ int s_idx, s_last;

    long long u = u0;
    while (u < u1) {
        const int t = (int)(u / ksteps);
        const int ks = (int)(u - (long long)t * ksteps);
        const long long rem = u1 - (long long)t * ksteps;
        const int ke = (int)(rem < (long long)ksteps ? rem : (long long)ksteps);
        const int mt = t % numMT, nt = t / numMT;
        const int bm = mt * Cf::BM, bn = nt * Cf::BN;

        float acc[Cf::MT][Cf::NT][4];
#pragma unroll
        for (int i = 0; i < Cf::MT; i++)
#pragma unroll
            for (int j = 0; j < Cf::NT; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

        run_range<Cf>(A, B, smem, bm, bn, ks, ke, N, K, acc);

        const int cnt = tcount[t];
        if (cnt == 1) {
            store_direct<Cf>(C, N, bm, bn, wm, wn, acc);
        } else {
            if (tid == 0) s_idx = atomicAdd(&slotcnt[t], 1);
            __syncthreads();
            float *slot = Ws + (size_t)((size_t)t * maxsplit + s_idx) * Cf::BM * Cf::BN;
#pragma unroll
            for (int mti = 0; mti < Cf::MT; mti++)
#pragma unroll
                for (int nti = 0; nti < Cf::NT; nti++) {
                    const int lr = wm * Cf::WTM + mti * 16 + gid;
                    const int lc = wn * Cf::WTN + nti * 8 + tig * 2;
                    slot[(size_t)lr * Cf::BN + lc] = acc[mti][nti][0];
                    slot[(size_t)lr * Cf::BN + lc + 1] = acc[mti][nti][1];
                    slot[(size_t)(lr + 8) * Cf::BN + lc] = acc[mti][nti][2];
                    slot[(size_t)(lr + 8) * Cf::BN + lc + 1] = acc[mti][nti][3];
                }
            __threadfence();
            __syncthreads();
            if (tid == 0) s_last = (atomicAdd(&done[t], 1) == cnt - 1);
            __syncthreads();
            if (s_last) {
                const int total = Cf::BM * Cf::BN;
                for (int e = tid; e < total; e += Cf::THREADS) {
                    float s = 0.f;
                    for (int k = 0; k < cnt; k++)
                        s += Ws[(size_t)((size_t)t * maxsplit + k) * Cf::BM * Cf::BN + e];
                    C[(size_t)(bm + e / Cf::BN) * N + (bn + e % Cf::BN)] = __float2half(s);
                }
            }
            __syncthreads();  // tile done before the next range reuses smem
        }
        u = (long long)t * ksteps + ke;
    }
}

// ---------------------------------------------------------------------------
// host harness
// ---------------------------------------------------------------------------
#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_) {                                                              \
            printf("CUDA error %s at %d (%s)\n", cudaGetErrorString(e_), __LINE__, #x); \
            return 1;                                                          \
        }                                                                      \
    } while (0)

typedef Cfg<128, 128, 32, 3, 2, 2, 64, 64, 1, 2> CFG_OLD;   // shipped: 4w 64x64
typedef Cfg<128, 128, 32, 3, 2, 4, 64, 32, 0, 2> CFG_N8;    // 8w 64x32 PIPE0
typedef Cfg<128, 128, 32, 3, 2, 4, 64, 32, 1, 2> CFG_N8P;   // 8w 64x32 PIPE1
typedef Cfg<128, 128, 32, 3, 2, 4, 64, 32, 0, 1> CFG_N8_1;  // 8w 64x32 1 CTA
// Epilogue-through-smem variants (cuBLAS's coalesced C landing).
typedef Cfg<128, 128, 32, 3, 2, 2, 64, 64, 1, 2, 1> CFG_OLD_EPI;
typedef Cfg<128, 128, 32, 3, 2, 4, 64, 32, 0, 2, 1> CFG_N8_EPI;
// Bigger CTA tile, same 64x64 warp tile, 8 warps -> 1 CTA/SM: 8 warps resident
// like the shipped kernel, but each SM stages BM+BN per K tile instead of
// 128+128, i.e. 25% less smem/global traffic per output. Reuse, not occupancy.
typedef Cfg<256, 128, 32, 3, 4, 2, 64, 64, 1, 1> CFG_BIG_M;   // 256x128, 8w
typedef Cfg<128, 256, 32, 3, 2, 4, 64, 64, 1, 1> CFG_BIG_N;   // 128x256, 8w

struct Shape { int M, N, K; };

// One benchmark config, dispatched by an integer tag rather than a captured
// std::function. The earlier std::function version tripped a host stack-smash
// (canary tripped on lambda return) even though the GPU work was clean -- this
// enum dispatch runs the identical launches through a plain switch, which is
// what the single-config repro proved stable.
struct Ctx {
    const __half *dA, *dB;
    __half *dC;
    float *dWsC, *dWsS;
    int *dCnt, *dSlot, *dDone;
    int M, N, K, ksteps, KS, numMT, numTiles, maxsplit, P;
};

enum Config {
    kOldKs1, kOldKs4, kN8Ks1, kN8PKs1, kN8_1Ks1,    // classic split-K grid
    kN8Ks2, kN8Ks4, kN8Ks8,                          // 8w split-K sweep
    kOldEpi, kN8Epi,                                 // smem epilogue variants
    kBigM, kBigN,                                    // bigger CTA tile (reuse)
    kN8Stream, kN8PStream,                           // stream-K
    kNumConfigs
};

static const char *kConfigName[kNumConfigs] = {
    "old-4w64x64-ks1", "old-4w64x64-ks4", "new8-64x32-sb-ks1",
    "new8-64x32-pipe-ks1", "new8-64x32-sb-1cta",
    "new8-64x32-sb-ks2", "new8-64x32-sb-ks4", "new8-64x32-sb-ks8",
    "old-4w64x64-epi", "new8-64x32-sb-epi",
    "big-256x128-8w", "big-128x256-8w",
    "new8-64x32-sb-streamK", "new8-64x32-pipe-streamK"};

template <class Cf>
static void launch_classic(const Ctx &c, int ks) {
    dim3 grid(c.N / Cf::BN, c.M / Cf::BM, ks);
    const int ktp = c.ksteps / ks;
    gemm_classic<Cf><<<grid, Cf::THREADS, Cf::SMEM>>>(
        c.dA, c.dB, c.dWsC, c.dC, c.M, c.N, c.K, ktp, ks, 0);
    if (ks > 1)
        reduce_k<<<(unsigned)(((size_t)c.M * c.N + 255) / 256), 256>>>(
            c.dWsC, c.dC, (size_t)c.M * c.N, ks);
}

template <class Cf>
static void launch_stream(const Ctx &c) {
    cudaMemsetAsync(c.dSlot, 0, c.numTiles * sizeof(int));
    cudaMemsetAsync(c.dDone, 0, c.numTiles * sizeof(int));
    gemm_stream<Cf><<<c.P, Cf::THREADS, Cf::SMEM>>>(
        c.dA, c.dB, c.dWsS, c.dC, c.M, c.N, c.K, c.dCnt, c.dSlot, c.dDone,
        c.maxsplit, c.numMT, c.numTiles, c.ksteps);
}

static void launch_config(const Ctx &c, int cfg) {
    switch (cfg) {
        case kOldKs1:   launch_classic<CFG_OLD>(c, 1); break;
        case kOldKs4:   launch_classic<CFG_OLD>(c, 4); break;
        case kN8Ks1:    launch_classic<CFG_N8>(c, 1); break;
        case kN8PKs1:   launch_classic<CFG_N8P>(c, 1); break;
        case kN8_1Ks1:  launch_classic<CFG_N8_1>(c, 1); break;
        case kN8Ks2:    launch_classic<CFG_N8>(c, 2); break;
        case kN8Ks4:    launch_classic<CFG_N8>(c, 4); break;
        case kN8Ks8:    launch_classic<CFG_N8>(c, 8); break;
        case kOldEpi:   launch_classic<CFG_OLD_EPI>(c, 1); break;
        case kN8Epi:    launch_classic<CFG_N8_EPI>(c, 1); break;
        case kBigM:     launch_classic<CFG_BIG_M>(c, 1); break;
        case kBigN:     launch_classic<CFG_BIG_N>(c, 1); break;
        case kN8Stream: launch_stream<CFG_N8>(c); break;
        case kN8PStream:launch_stream<CFG_N8P>(c); break;
    }
}

template <class Cf>
static void setup_kernel(const void *fn, int smem) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}

int main(int argc, char **argv) {
    Shape sh;
    sh.M = argc > 1 ? atoi(argv[1]) : 4096;
    sh.N = argc > 2 ? atoi(argv[2]) : 4096;
    sh.K = argc > 3 ? atoi(argv[3]) : 4096;
    const int iters = argc > 4 ? atoi(argv[4]) : 30;
    const char *which = argc > 5 ? argv[5] : "all";

    const int M = sh.M, N = sh.N, K = sh.K;
    if (M % 128 || N % 128 || K % 32) {
        printf("need M%%128==0 N%%128==0 K%%32==0\n");
        return 1;
    }

    // data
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

    int numMT = M / 128, numNT = N / 128;
    int numTiles = numMT * numNT;
    int ksteps = K / 32;

    // --- stream-K schedule (host side): P resident CTAs, equal work slices ---
    // Set the smem attribute FIRST: the occupancy query below returns 0 if the
    // kernel's 49152 B request exceeds the 48 KiB default.
    setup_kernel<CFG_OLD>((const void *)gemm_classic<CFG_OLD>, CFG_OLD::SMEM);
    setup_kernel<CFG_N8>((const void *)gemm_classic<CFG_N8>, CFG_N8::SMEM);
    setup_kernel<CFG_N8P>((const void *)gemm_classic<CFG_N8P>, CFG_N8P::SMEM);
    setup_kernel<CFG_N8_1>((const void *)gemm_classic<CFG_N8_1>, CFG_N8_1::SMEM);
    setup_kernel<CFG_OLD_EPI>((const void *)gemm_classic<CFG_OLD_EPI>, CFG_OLD_EPI::SMEM);
    setup_kernel<CFG_N8_EPI>((const void *)gemm_classic<CFG_N8_EPI>, CFG_N8_EPI::SMEM);
    setup_kernel<CFG_BIG_M>((const void *)gemm_classic<CFG_BIG_M>, CFG_BIG_M::SMEM);
    setup_kernel<CFG_BIG_N>((const void *)gemm_classic<CFG_BIG_N>, CFG_BIG_N::SMEM);
    setup_kernel<CFG_N8>((const void *)gemm_stream<CFG_N8>, CFG_N8::SMEM);
    setup_kernel<CFG_N8P>((const void *)gemm_stream<CFG_N8P>, CFG_N8P::SMEM);

    int dev = 0, nsm = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    int occ = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemm_stream<CFG_N8>,
                                                     CFG_N8::THREADS, CFG_N8::SMEM));
    long long Pll = (long long)nsm * occ;
    long long U = (long long)numTiles * ksteps;
    int P = (int)std::min<long long>(Pll, U);
    if (P < 1) { printf("no resident CTAs (occ=%d nsm=%d)\n", occ, nsm); return 1; }
    std::vector<int> tcount(numTiles, 0);
    for (int c = 0; c < P; c++) {
        long long a = (long long)c * U / P, b = (long long)(c + 1) * U / P;
        for (long long u = a; u < b;) {
            int t = (int)(u / ksteps);
            tcount[t]++;
            u = (long long)(t + 1) * ksteps;
        }
    }
    int maxsplit = 1;
    for (int c : tcount) maxsplit = std::max(maxsplit, c);
    int splitTiles = 0;
    for (int c : tcount) splitTiles += (c > 1);

    float *dWsC, *dWsS;
    CK(cudaMalloc(&dWsC, (size_t)4 * M * N * 4));                  // split-K partials
    CK(cudaMalloc(&dWsS, (size_t)maxsplit * numTiles * 128 * 128 * 4));
    int *dCnt, *dSlot, *dDone;
    CK(cudaMalloc(&dCnt, numTiles * sizeof(int)));
    CK(cudaMalloc(&dSlot, numTiles * sizeof(int)));
    CK(cudaMalloc(&dDone, numTiles * sizeof(int)));
    CK(cudaMemcpy(dCnt, tcount.data(), numTiles * sizeof(int), cudaMemcpyHostToDevice));

    const int KS = 4;
    if (ksteps % KS) { printf("K/32 must divide %d\n", KS); return 1; }

    printf("shape M=%d N=%d K=%d | SM=%d occ=%d P=%d U=%lld maxsplit=%d "
           "splitTiles=%d/%d\n", M, N, K, nsm, occ, P, U, maxsplit, splitTiles,
           numTiles);

    Ctx cx;
    cx.dA = dA; cx.dB = dB; cx.dC = dC;
    cx.dWsC = dWsC; cx.dWsS = dWsS;
    cx.dCnt = dCnt; cx.dSlot = dSlot; cx.dDone = dDone;
    cx.M = M; cx.N = N; cx.K = K; cx.ksteps = ksteps; cx.KS = KS;
    cx.numMT = numMT; cx.numTiles = numTiles; cx.maxsplit = maxsplit; cx.P = P;

    // Select the configs named on the command line.
    std::vector<int> sel;
    auto want = [&](const char *s) { return !strcmp(which, "all") || !strcmp(which, s); };
    const bool ab = !strcmp(which, "ab");
    // "epiab": the epilogue question in one interleaved run -- shipped direct
    // store vs the same kernel landing C through smem, plus the 8w variant.
    if (!strcmp(which, "epiab")) {
        sel.push_back(kOldKs1); sel.push_back(kOldEpi);
        sel.push_back(kN8Ks1);  sel.push_back(kN8Epi);
    }
    if (want("old") || ab) { sel.push_back(kOldKs1); sel.push_back(kOldKs4); }
    if (want("new") || ab) { sel.push_back(kN8Ks1); }
    if (want("new")) { sel.push_back(kN8PKs1); sel.push_back(kN8_1Ks1);
                       if (ksteps % 2 == 0) sel.push_back(kN8Ks2);
                       if (ksteps % 4 == 0) sel.push_back(kN8Ks4);
                       if (ksteps % 8 == 0) sel.push_back(kN8Ks8); }
    if (want("epi")) { sel.push_back(kOldEpi); sel.push_back(kN8Epi); }
    if (want("big")) {
        if (M % 256 == 0) sel.push_back(kBigM);
        if (N % 256 == 0) sel.push_back(kBigN);
    }
    if (want("stream")) { sel.push_back(kN8Stream); sel.push_back(kN8PStream); }
    if (sel.empty()) {
        // default "all"
        for (int c = 0; c < kNumConfigs; c++) sel.push_back(c);
    }

    // --- correctness of each config (sample-based, O(K) reference) ---
    int samples = (M * N > 4000000) ? 60 : 400;
    for (int cfg : sel) {
        CK(cudaMemset(dC, 0, hC.size() * 2));
        launch_config(cx, cfg);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));
        std::mt19937 r2(7);
        int bad = 0;
        double worst = 0;
        for (int t = 0; t < samples; t++) {
            int i = r2() % M, j = r2() % N;
            float ref = 0;
            for (int k = 0; k < K; k++)
                ref += __half2float(hA[(size_t)i * K + k]) *
                       __half2float(hB[(size_t)k * N + j]);
            float got = __half2float(hC[(size_t)i * N + j]);
            double err = std::fabs(got - ref) / std::max(1.0, (double)std::fabs(ref));
            worst = std::max(worst, err);
            if (err > 1e-2) bad++;
        }
        printf("  %-26s correctness %s (%d/%d bad, worst %.2e)\n", kConfigName[cfg],
               bad ? "FAIL" : "ok", bad, samples, worst);
        if (bad) return 2;

        // warm
        for (int w = 0; w < 3; w++) launch_config(cx, cfg);
        CK(cudaDeviceSynchronize());
    }

    // --- interleaved timing: round-robin so every config sees the same clock ---
    std::vector<std::vector<float>> ms(sel.size());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int it = 0; it < iters; it++)
        for (size_t ri = 0; ri < sel.size(); ri++) {
            cudaEventRecord(e0);
            launch_config(cx, sel[ri]);
            cudaEventRecord(e1);
            CK(cudaEventSynchronize(e1));
            float t = 0;
            cudaEventElapsedTime(&t, e0, e1);
            ms[ri].push_back(t);
        }

    printf("\nshape M=%d N=%d K=%d  (%.2f GFLOP/launch), %d iters interleaved\n",
           M, N, K, 2.0 * M * N * K / 1e9, iters);
    printf("%-26s %10s %10s %10s %8s\n", "config", "min ms", "med ms", "best TF/s",
           "%cuBLAS");
    for (size_t ri = 0; ri < sel.size(); ri++) {
        auto v = ms[ri];
        std::sort(v.begin(), v.end());
        float mn = v.front(), md = v[v.size() / 2];
        double tf = 2.0 * M * N * K / mn / 1e9;
        printf("%-26s %10.3f %10.3f %10.1f %7.0f%%\n", kConfigName[sel[ri]], mn, md,
               tf, tf / 96.4 * 100.0);
    }
    return 0;
}
