// Warp-specialized cp.async GEMM: the structure the tcgen05 arc settled on
// (a dedicated producer warp gated on empty/full mbarriers, no __syncthreads
// inside the K loop), ported onto the instruction set a PTX JIT can actually
// compile -- i.e. the shipped route's mma.sync.m16n8k16 + cp.async.cg, NOT
// tcgen05.
//
// WHY THIS FILE EXISTS. On Thor the driver JIT refuses every tcgen05 op
// (INVALID_PTX) and the NVX loader dies with DEVICE_LOST on a precompiled
// tcgen05 cubin, so a kernel vkop can launch through VK_NV(X)_cuda_kernel_launch
// is capped at the legacy mma.sync level. What may transfer is the pipeline
// *shape* that took the hand-written tcgen05 kernel from 19% to 76% of cuBLAS:
// one warp owns the staging copy, the compute warps never issue it, and the
// hand-off is an mbarrier pair per stage instead of __syncthreads.
//
// The shipped kernel (gemm_f16_swz.cu) has every warp issue both the cp.async
// burst AND the ldmatrix/mma, with a __syncthreads per K tile. This file keeps
// the exact winning geometry (per-warp 64x64, XOR swizzle) and only splits the
// roles:
//
//   warp NWC   (last)  producer: waits empty[s], issues the stage's cp.async
//                      burst (32 lanes cover the tile), arms full[s] through
//                      cp.async.mbarrier.arrive.noinc (sm_80+, JIT-safe).
//   warps 0..NWC-1     consumers: wait full[s] with parity, ldmatrix + mma,
//                      arrive empty[s]. The epilogue is theirs too, bracketed
//                      by a named barrier (bar.sync 1, TCONS) so the producer
//                      warp is not forced to participate.
//
// It is deliberately NOT wired into the engine: the measurement decides.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// ------------------------------------------------------------------ helpers --
__device__ __forceinline__ void ws_cpa16(void *s, const void *g) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void ws_cpa16_or_zero(void *s, const void *g,
                                                 bool pred) {
    if (pred) {
        ws_cpa16(s, g);
    } else {
        *reinterpret_cast<uint4 *>(s) = make_uint4(0, 0, 0, 0);
    }
}
__device__ __forceinline__ unsigned ws_smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ws_ldsm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ws_ldsm_x2(unsigned (&r)[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ws_ldsm_x2_trans(unsigned (&r)[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ws_mma_f16(float (&d)[4], const unsigned (&a)[4],
                                           const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ws_mma_bf16(float (&d)[4], const unsigned (&a)[4],
                                            const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ int ws_swz_chunk(int chunk, int row) {
    return (chunk & ~3) | ((chunk ^ row) & 3);
}

// ----------------------------------------------------------------- mbarrier --
// sm_80 mbarrier + the cp.async completion hook. Both are plain PTX the driver
// JIT compiles (they are what CUTLASS's Ampere pipeline emits), which is the
// whole point of this variant.
__device__ __forceinline__ void ws_mbar_init(uint64_t *bar, unsigned count) {
    unsigned a = ws_smem_u32(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count));
}
__device__ __forceinline__ void ws_mbar_arrive(uint64_t *bar) {
    unsigned a = ws_smem_u32(bar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a)
                 : "memory");
}
// Arrive-on-completion: the barrier flips when every prior cp.async issued by
// THIS thread has landed. `.noinc` keeps the expected-arrival count fixed at
// the mbarrier.init value, so the count is the number of producing lanes.
//
// `.noinc` is PTX 8.0 / sm_90+; on sm_89 ptxas takes it and the hardware
// misbehaves. WS_CPA_JOIN=1 uses the sm_80-safe spelling instead: the producer
// lane retires its copies with cp.async.commit_group + wait_group, then does a
// plain mbarrier.arrive (which decrements the count), so empty/full are armed
// with an explicit count and nothing rides the async proxy.
#ifndef WS_CPA_JOIN
#define WS_CPA_JOIN 0
#endif

// Producer warps per CTA: 1 is the shipped shape (one warp owns the copy, the
// rest compute). 2 halves the per-lane cp.async count and exists only to test
// whether a measured result is issue-width bound.
#ifndef WS_PWARPS
#define WS_PWARPS 1
#endif

// Nanoseconds a waiter sleeps between polls (0 = a bare spin). At 2 CTA/SM the
// producer and the consumers are co-resident, so a tight spin loop competes for
// issue slots with the very warps it is feeding; this knob measures whether that
// contention is what makes warp specialization lose in the shipped occupancy.
#ifndef WS_SPIN
#define WS_SPIN 0
#endif

// 1: one warp-elected arrive releases a consumed stage; 0: every consumer
// thread arrives. Both are correct (the barrier's expected count is armed to
// match). 0 is the default because it MEASURED faster -- 69.8 vs 65.3 TF/s for
// ws4_s4 at 4096^3: the per-thread arrive spreads 128 atomics over the stage's
// 4 K-steps for free, while a warp-elected arrive inserts a __syncwarp on the
// critical path right after the last mma.
#ifndef WS_ELECT
#define WS_ELECT 0
#endif
__device__ __forceinline__ void ws_cpa_arrive(uint64_t *bar) {
#if WS_CPA_JOIN
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    unsigned a = ws_smem_u32(bar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a)
                 : "memory");
#else
    unsigned a = ws_smem_u32(bar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(a)
                 : "memory");
#endif
}
// Bounded: a barrier bug must fail the launch, not wedge the board.
// try_wait (with its hint operand) is sm_90+; Ampere/Ada have test_wait, which
// is a plain non-blocking poll. Both are ordinary PTX the JIT compiles -- the
// reason this variant can run through VK_NV_cuda_kernel_launch at all.
__device__ __forceinline__ bool ws_mbar_wait(uint64_t *bar, unsigned phase) {
    unsigned a = ws_smem_u32(bar);
    for (int it = 0; it < 4000000; ++it) {
        unsigned ok;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile(
            "{\n\t.reg .pred P;\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\n\t"
            "selp.b32 %0, 1, 0, P;\n\t}"
            : "=r"(ok)
            : "r"(a), "r"(phase)
            : "memory");
#else
        asm volatile(
            "{\n\t.reg .pred P;\n\t"
            "mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2;\n\t"
            "selp.b32 %0, 1, 0, P;\n\t}"
            : "=r"(ok)
            : "r"(a), "r"(phase)
            : "memory");
#endif
        if (ok) return true;
#if WS_SPIN
        __nanosleep(WS_SPIN);
#endif
    }
    return false;
}
// Named barrier over the consumer threads only (the producer warp stays out).
__device__ __forceinline__ void ws_bar_sync_cons(int nthreads) {
    asm volatile("bar.sync 1, %0;\n" ::"r"(nthreads));
}

// ------------------------------------------------------------ consumer epi --
// store_epi from gemm_f16_swz.cu, but over the consumer group: the two
// __syncthreads become the consumer-only named barrier and the stream-out
// stride is the consumer thread count. The producer warp is gone by now.
template <typename OUT, int TBM, int TBN, int TWTM, int TWTN, int TCONS,
          int TEPIPAD>
__device__ __forceinline__ void ws_store_epi(
    OUT *__restrict__ C, int N, int bm, int bn, int mw, int nw, __half *smem,
    const float (&acc)[TWTM / 16][TWTN / 8][4], int rows_valid) {
    constexpr int kMT = TWTM / 16, kNT = TWTN / 8;
    constexpr int ST = TBN + TEPIPAD;
    OUT *sc = reinterpret_cast<OUT *>(smem);
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    ws_bar_sync_cons(TCONS);
#pragma unroll
    for (int mt = 0; mt < kMT; mt++)
#pragma unroll
        for (int nt = 0; nt < kNT; nt++) {
            const int lr = mw * TWTM + mt * 16 + gid;
            const int lc = nw * TWTN + nt * 8 + tig * 2;
            float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
            float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
            if constexpr (std::is_same<OUT, __half>::value) {
                sc[(size_t)lr * ST + lc] = __float2half(v0);
                sc[(size_t)lr * ST + lc + 1] = __float2half(v1);
                sc[(size_t)(lr + 8) * ST + lc] = __float2half(v2);
                sc[(size_t)(lr + 8) * ST + lc + 1] = __float2half(v3);
            } else {
                sc[(size_t)lr * ST + lc] = __float2bfloat16(v0);
                sc[(size_t)lr * ST + lc + 1] = __float2bfloat16(v1);
                sc[(size_t)(lr + 8) * ST + lc] = __float2bfloat16(v2);
                sc[(size_t)(lr + 8) * ST + lc + 1] = __float2bfloat16(v3);
            }
        }
    ws_bar_sync_cons(TCONS);
    const int chunks = TBN / 8;
    const int total = rows_valid * chunks;
    for (int ci = threadIdx.x; ci < total; ci += TCONS) {
        const int r = ci / chunks;
        const int c8 = (ci % chunks) * 8;
        *reinterpret_cast<uint4 *>(C + (size_t)(bm + r) * N + (bn + c8)) =
            *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8);
    }
}

// --------------------------------------------------------------- WS kernel --
// Same tile / swizzle / addressing as gemm16_body; the only structural change
// is that staging is warp NWC's private job and the hand-off is mbarrier
// parity instead of __syncthreads.
template <typename E, typename OUT, bool TRANSP_B, int TBM, int TBN, int TBK,
          int TSTG, int TWM, int TWN, int TWTM, int TWTN, int TEPIPAD>
__device__ __forceinline__ void gemm16_ws_body(const E *__restrict__ A,
                                               const E *__restrict__ B,
                                               OUT *__restrict__ C, int M,
                                               int N, int K, int KTP,
                                               int l2swiz) {
    constexpr int NWC = TWM * TWN;    // consumer warps
    constexpr int kNCons = NWC * 32;  // consumer threads
    constexpr int kSAStage = TBM * TBK;
    constexpr int kSBStage = TBK * TBN;
    constexpr int kMT = TWTM / 16, kNT = TWTN / 8;

    extern __shared__ __half smem_raw[];
    E *sA = reinterpret_cast<E *>(smem_raw);
    E *sB = sA + kSAStage * TSTG;
    // The epilogue reuses the ring as a TBM x (TBN+TEPIPAD) half scratch tile,
    // exactly as the shipped kernel does -- but this variant also spends shared
    // memory on its mbarriers, so the budget is tighter and the fit is checked
    // here instead of being left to an out-of-bounds shared write.
    constexpr int kRingBytes = (kSAStage + kSBStage) * TSTG * 2;
    constexpr int kEpiBytes = TBM * (TBN + TEPIPAD) * 2;
    static_assert(kEpiBytes <= kRingBytes,
                  "epilogue scratch must fit the stage ring");
    __shared__ __align__(8) uint64_t full_bar[TSTG];
    __shared__ __align__(8) uint64_t empty_bar[TSTG];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int plane = (warp - NWC) * 32 + lane;  // 0..kPLanes-1
    constexpr int kPWarps = WS_PWARPS;   // producer warps
    constexpr int kPLanes = kPWarps * 32;
    const bool producer = (warp >= NWC);

    int bm = blockIdx.y * TBM;
    int bn = blockIdx.x * TBN;
    // The L2 band mapping is blockIdx-only, so producer and consumers derive
    // the same (bm, bn) without communicating it.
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
            bm = tm_ * TBM;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * TBN;
        }
    }
    const bool tail = bm + TBM > M;
    const int rows_left = tail ? (M - bm) : TBM;

    if (producer && lane == 0) {
#pragma unroll
        for (int s = 0; s < TSTG; s++) {
            ws_mbar_init(&full_bar[s], kPLanes);  // one arrive per producing lane
            // Armed with whichever arrive the build uses: the warp count for
            // the elected form, the thread count for the per-thread one.
#if WS_ELECT
            ws_mbar_init(&empty_bar[s], NWC);
#else
            ws_mbar_init(&empty_bar[s], kNCons);
#endif
        }
    }
    // mbarrier.init is a shared-memory write every consumer must see before its
    // first wait. A block-wide __syncthreads executed by ALL threads (not
    // inside a branch) is the cheapest correct fence, and runs once.
    __syncthreads();

    // ---------------------------------------------------------- producer --
    if (producer) {
        // The staging walk: identical chunk arithmetic to the shipped issue(),
        // but spread over one warp. 32 lanes cover 32/(TBK/8) rows per step for
        // A and 32/(TBN/8) for B, so one warp instruction moves 512 B.
        constexpr int A_CPR = TBK / 8;  // 16-byte chunks per A row
        constexpr int A_ROWS = kPLanes / A_CPR;
        constexpr int A_ITERS = (TBM * TBK / 8) / kPLanes;
        const int a_row0 = plane / A_CPR;
        const int a_chunk = plane % A_CPR;
        const int a_c8 = a_chunk * 8;
        // a_sbase is a CONSTANT lane offset; the swizzle depends on the
        // ROW, so it is applied per iteration inside the walk below.
        const int a_sbase = a_row0 * TBK + a_c8;
        const int a_sstride = A_ROWS * TBK;
        // A_ROWS == 8 here, and the XOR only touches the low two chunk bits,
        // so the swizzle is constant across this lane's iterations.
        static_assert(A_ROWS % 4 == 0, "A row stride must preserve the XOR period");
        const int a_swz = ws_swz_chunk(a_chunk, a_row0) * 8 - a_c8;
        const size_t a_gstride = (size_t)A_ROWS * K;

        constexpr int B_CPR = TRANSP_B ? TBK / 8 : TBN / 8;
        constexpr int B_ROW_W = TRANSP_B ? TBK : TBN;
        constexpr int B_ROWS = kPLanes / B_CPR;
        constexpr int B_ITERS = (TBK * TBN / 8) / kPLanes;
        const int b_row0 = plane / B_CPR;
        const int b_chunk = plane % B_CPR;
        const int b_c8 = b_chunk * 8;
        const int b_sbase = b_row0 * B_ROW_W + b_c8;
        const int b_sstride = B_ROWS * B_ROW_W;
        const size_t b_gstride =
            (size_t)B_ROWS * (TRANSP_B ? (size_t)K : (size_t)N);
        // B_ROWS is 2 for a 128-wide tile staged by one warp, so the row (and
        // therefore the XOR) DOES change every iteration: compute it per step.
        // It is two integer ops on a hoisted row value, not a memory access.
        int b_swz[B_ITERS];
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            b_swz[i] = ws_swz_chunk(b_chunk, b_row0 + i * B_ROWS) * 8 - b_c8;

        for (int m = 0; m < KTP; m++) {
            const int s = m % TSTG;
            // Slot s was last consumed at m - TSTG. The k-th fill of slot s
            // is k = m / TSTG and waits on the (k-1)-th empty completion,
            // whose parity is (k-1) & 1.
            if (m >= TSTG) {
                if (!ws_mbar_wait(&empty_bar[s], (unsigned)((m / TSTG - 1) & 1)))
                    return;
            }
            E *dA = sA + s * kSAStage;
            E *dB = sB + s * kSBStage;
            const int kt = m;
            const E *gA = A + (size_t)bm * K + (size_t)kt * TBK +
                          (size_t)a_row0 * K + a_c8;
            const E *gB =
                TRANSP_B ? B + (size_t)(bn + b_row0) * K + (size_t)kt * TBK + b_c8
                         : B + (size_t)(kt * TBK) * N + bn + (size_t)b_row0 * N +
                               b_c8;
            if (tail) {
#pragma unroll
                for (int i = 0; i < A_ITERS; i++)
                    ws_cpa16_or_zero(dA + a_sbase + i * a_sstride + a_swz,
                                     gA + i * a_gstride,
                                     a_row0 + i * A_ROWS < rows_left);
            } else {
#pragma unroll
                for (int i = 0; i < A_ITERS; i++)
                    ws_cpa16(dA + a_sbase + i * a_sstride + a_swz,
                             gA + i * a_gstride);
            }
#pragma unroll
            // The XOR swizzle is a function of the shared TILE's row, so it
            // rides the per-iteration address (see b_swz above).
#pragma unroll
            for (int i = 0; i < B_ITERS; i++)
                ws_cpa16(dB + b_sbase + i * b_sstride + b_swz[i],
                         gB + i * b_gstride);
            // Fires when this lane's copies have landed; with .noinc the
            // arrival count is the lane count fixed at init.
            ws_cpa_arrive(&full_bar[s]);
        }
        return;
    }

    // ---------------------------------------------------------- consumers --
    const int mw = warp % TWM;
    const int nw = warp / TWM;

    float acc[kMT][kNT][4];
#pragma unroll
    for (int i = 0; i < kMT; i++)
#pragma unroll
        for (int j = 0; j < kNT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    const int a3 = (lane & 15) & 3;
    unsigned rowA[kMT];
#pragma unroll
    for (int mt = 0; mt < kMT; mt++)
        rowA[mt] = (unsigned)(mw * TWTM + mt * 16 + (lane & 15)) * TBK;
    const unsigned colAbase = (unsigned)(lane >> 4);
    const int b3 = (lane & 15) & 3;
    unsigned colB[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; nt++) {
        int chunk = nw * (TWTN / 8) + nt;
        colB[nt] = (unsigned)ws_swz_chunk(chunk, b3) * 8;
    }
    const unsigned rowB0 = (unsigned)(lane & 15) * TBN;

    auto b_addr = [&](int nt, int k16) -> unsigned {
        if constexpr (TRANSP_B) {
            const int n_row = nw * TWTN + nt * 8 + (lane & 7);
            const int chunk = k16 * 2 + ((lane >> 3) & 1);
            return (unsigned)(n_row * TBK + ws_swz_chunk(chunk, n_row) * 8);
        } else {
            return rowB0 + (unsigned)k16 * 16 * TBN + colB[nt];
        }
    };

    for (int m = 0; m < KTP; m++) {
        const int buf = m % TSTG;
        if (!ws_mbar_wait(&full_bar[buf], (unsigned)((m / TSTG) & 1))) return;
        const unsigned oA = (unsigned)(buf * kSAStage * 2);
        const unsigned oB = (unsigned)(buf * kSBStage * 2);
        unsigned a[2][kMT][4], b[2][kNT][2];
#pragma unroll
        for (int mt = 0; mt < kMT; mt++) {
            unsigned sc = ws_swz_chunk((int)colAbase + 0, a3) * 8;
            ws_ldsm_x4(a[0][mt], ws_smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
        }
#pragma unroll
        for (int nt = 0; nt < kNT; nt++) {
            const unsigned ad = oB + b_addr(nt, 0) * 2;
            if constexpr (TRANSP_B)
                ws_ldsm_x2(b[0][nt], ws_smem_u32(sB) + ad);
            else
                ws_ldsm_x2_trans(b[0][nt], ws_smem_u32(sB) + ad);
        }
#pragma unroll
        for (int k16 = 0; k16 < TBK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < TBK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < kMT; mt++) {
                    unsigned sc = ws_swz_chunk((int)colAbase + 2 * k1, a3) * 8;
                    ws_ldsm_x4(a[nxt][mt],
                               ws_smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
                }
#pragma unroll
                for (int nt = 0; nt < kNT; nt++) {
                    const unsigned ad = oB + b_addr(nt, k1) * 2;
                    if constexpr (TRANSP_B)
                        ws_ldsm_x2(b[nxt][nt], ws_smem_u32(sB) + ad);
                    else
                        ws_ldsm_x2_trans(b[nxt][nt], ws_smem_u32(sB) + ad);
                }
            }
#pragma unroll
            for (int mt = 0; mt < kMT; mt++)
#pragma unroll
                for (int nt = 0; nt < kNT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        ws_mma_f16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                    else
                        ws_mma_bf16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                }
        }
        // This stage is free once every consumer warp has finished reading it.
        // The arrive is WARP-ELECTED: ldmatrix and mma are warp-synchronous, so
        // all 32 lanes are past the last read at the same point, and the
        // mbarrier is armed with the warp count. Doing it per THREAD (what an
        // earlier version did) issues 4-8x more shared-memory atomics on one
        // address per chunk, which is pure contention on the critical path.
#if WS_ELECT
        __syncwarp();
        if (lane == 0) ws_mbar_arrive(&empty_bar[buf]);
#else
        ws_mbar_arrive(&empty_bar[buf]);
#endif
    }

    ws_store_epi<OUT, TBM, TBN, TWTM, TWTN, kNCons, TEPIPAD>(
        C, N, bm, bn, mw, nw, smem_raw, acc, rows_left);
}

// ------------------------------------------------------------------ entries --
#define WS_ENTRY(NAME, BMv, BNv, STv, WMv, WNv, WTMv, WTNv, PAD, THREADS,    \
                 MINB)                                                       \
    extern "C" __global__ void __launch_bounds__(THREADS, MINB)              \
        NAME(const __half *__restrict__ A, const __half *__restrict__ B,     \
             __half *__restrict__ C, int M, int N, int K, int KTP,           \
             int l2swiz) {                                                   \
        gemm16_ws_body<__half, __half, false, BMv, BNv, 32, STv, WMv, WNv,    \
                       WTMv, WTNv, PAD>(A, B, C, M, N, K, KTP, l2swiz);       \
    }

// 128x128x32, 4 consumer warps (64x64) + 1 producer: the shipped geometry,
// same 48 KiB at S=3 so the shipped 2-CTA/SM configuration is the control.
// S=2 exists for the NVX path: its dynamic-smem cap is 49152 B and STATIC
// shared memory counts against the same limit, so a 3-stage ring (49152) plus
// the 96 B of mbarriers over-subscribes and the submit dies with DEVICE_LOST.
// S=2 (32768 + 96) fits, and the same-stage shipped build is the control.
// S=2 only fits with an UNPADDED epilogue scratch: the ring is 32 KiB
// and the padded scratch is 34 KiB, so pad 0 is what makes it legal at all.
WS_ENTRY(vkop_gemm_f16_ws4_s2, 128, 128, 2, 2, 2, 64, 64, 0, (4 + WS_PWARPS) * 32, 2)
WS_ENTRY(vkop_gemm_f16_ws4_s3, 128, 128, 3, 2, 2, 64, 64, 8, (4 + WS_PWARPS) * 32, 2)
WS_ENTRY(vkop_gemm_f16_ws4_s3_1blk, 128, 128, 3, 2, 2, 64, 64, 8, (4 + WS_PWARPS) * 32, 1)
WS_ENTRY(vkop_gemm_f16_ws4_s4, 128, 128, 4, 2, 2, 64, 64, 8, (4 + WS_PWARPS) * 32, 1)
WS_ENTRY(vkop_gemm_f16_ws4_s6, 128, 128, 6, 2, 2, 64, 64, 8, (4 + WS_PWARPS) * 32, 1)
// 128x256x32, 8 consumer warps (64x64) + 1 producer: one CTA/SM either way, so
// the producer warp costs no occupancy. The native tuned config measured 59.8
// TF/s here with all 8 warps staging.
WS_ENTRY(vkop_gemm_f16_ws8_s3, 128, 256, 3, 2, 4, 64, 64, 8, (8 + WS_PWARPS) * 32, 1)
WS_ENTRY(vkop_gemm_f16_ws8_s4, 128, 256, 4, 2, 4, 64, 64, 8, (8 + WS_PWARPS) * 32, 1)
