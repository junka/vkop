// v25 = DEDICATED WARP ROLES (CUTLASS SM100 architecture), the thing v24 got
// wrong. Read this before touching the synchronization.
//
// WHY v24 WEDGED (root cause, now understood): v24 kept the 128-thread v23 body
// and merely wrapped it in a per-tile loop. But its epilogue passes
// __syncthreads() ONCE PER N-CHUNK (4x/tile) while the producer and MMA warps
// pass it ONCE PER TILE. Both are physical barrier 0 with an expected count of
// 128, so the per-tile pass counts differ (4 epilogue passes vs 1 producer + 1
// MMA pass) and the generations desynchronize after the first chunk: the
// epilogue's chunk-1 bar.sync waits for warps that already left for the next
// tile's mainloop, which waits on a full_bar nobody will fill. Permanent hang.
// No amount of barrier re-init or phase bookkeeping fixes a mismatched-pass-count
// block-wide barrier. The fix is architectural, not a patch.
//
// THE FIX: warp specialization, exactly as cutlass/gemm/kernel/
// sm100_gemm_tma_warpspecialized.hpp does it. Roles (256 threads = 8 warps):
//   warp 0  (LEADER CTA only)  MMA issuer. Runs tile-after-tile, ahead.
//   warp 1  (both CTAs)        TMA A/B producer.
//   warps 2-3                  idle (kept only so the epilogue warps land on
//                              warps 4-7, i.e. threadIdx 128..255, which is the
//                              128-thread TMEM subpartition mapping).
//   warps 4-7 (both CTAs)      epilogue warpgroup: TMEM -> reg -> smem -> TMA store.
// NO __syncthreads() and NO bar.sync in the steady state. Each group synchronizes
// only through the barrier it owns, so a group can never be held hostage by
// another group's pass count.
//
// THE ACCUMULATOR PIPELINE (cutlass PipelineUmmaAsync, sm100_pipeline.hpp:119):
// a ring of kAccStages TMEM accumulator stages, full/empty barriers over them.
//   * MMA warp: wait acc_empty[s] (that stage's TMEM is free) -> run the K-loop
//     for the tile -> tcgen05.commit multicast 0x3 on acc_full[s].
//   * epilogue warpgroup: wait acc_full[s] -> read the 4 TMEM chunks -> arrive
//     acc_empty[s] -> THEN fill smem and issue the TMA stores.
// Stage count is 2 here, and that is not a guess: cutlass
// sm100_umma_builder.inl:259 computes
//   AccumulatorPipelineStageCount = TotalTmem / (CtaTileM * CtaTileN)
// where CtaTileShape = TileShape / AtomThrShapeMNK = 256x256/2 = **128x256 per
// CTA**, so (128*512)/(128*256) = 2 (capped at 4). Two stages x 256 cols = 512 =
// all of TMEM. (An earlier note in this repo claimed 1 stage by plugging in the
// 256x256 cluster tile; that was wrong -- CtaTileShape is per-CTA.)
//
// RELEASE-BEFORE-STORE is the whole point (sm100_epilogue_tma_warpspecialized.hpp:
// 883-890): the accumulator stage is released right after the LAST TMEM load,
// before the R->S copy and before the TMA store. So MMA(tile t+1) -- a different
// warp, into a different TMEM stage -- starts while the epilogue is still
// converting, staging and DMA-storing tile t. That is what hides the ~9% HBM
// write exposure that v23 (TMA store, no overlap) could not hide.
//
// SAFETY: every wait is bounded (200 x 1 ms). No unbounded barrier exists in the
// steady state, so a bookkeeping bug fails out in well under a second instead of
// pinning the GPU in D-state. Mainloop barriers are byte-identical to v20/v23
// (2SM TMA peer-bit-masked into the leader's full_bar; mma_bar released by
// tcgen05.commit multicast 0x3).
//
// Phases are pure functions of the loop index (never incremental state, never a
// "the ring returns to parity at tile boundaries" invariant -- that assumption
// was one of v24's fragilities):
//   full_bar/mma_bar at global chunk gg :  phase = (gg / kStages) & 1
//   acc_full  at tile t                  :  phase = (t / kAccStages) & 1
//   acc_empty at tile t                  :  phase = 1 ^ ((t / kAccStages) & 1)
//   (acc_empty starts "empty", so the first kAccStages acquires pass immediately)
//
// Grid: gridDim.x = 2*nclusters; cluster cid walks the SWIZZLED tile order
// round-robin ({cid, cid+ncl, ...}) so the live clusters stay spatially adjacent
// and share A/B in L2.
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/arch/cluster_sm90.hpp>

using namespace cute;

namespace {
constexpr int kM = 256, kN = 256, kBK = 64;
constexpr int kThreads = 256;              // 8 warps: see role map in header
constexpr int kEpiTid0 = 128;              // warp 4 lane 0 == epilogue thread 0
constexpr int kEpiThreads = 128;
constexpr int kMhalf = kM / 2, kNhalf = kN / 2;
constexpr int kAPer = kMhalf * kBK;        // 8192 halfs = 16 KiB per A stage (per CTA)
constexpr int kBPer = kNhalf * kBK;        // 8192 halfs = 16 KiB per B stage (per CTA)
constexpr int kStHalfs = kAPer + kBPer;
constexpr int kStBytes = kStHalfs * 2;     // one CTA's half (A+B)  = 32 KiB
constexpr int kBothBytes = kStBytes * 2;   // both CTAs            = 64 KiB (2SM)
#ifndef NSTAGES
#define NSTAGES 4
#endif
constexpr int kStages = NSTAGES;           // mainloop A/B ring depth
// ---- accumulator pipeline (TMEM stages) ----
constexpr int kAccStages = 2;              // (128*512)/(128*256); see header
constexpr int kTmemStageCols = kN;         // 256 accumulator columns per stage
constexpr int kTmemCols = kAccStages * kTmemStageCols;   // 512 == all of TMEM
// Epilogue staging: N-chunked, each chunk a contiguous 128x64 fp16 block = 16 KiB
// (the TMA store box is {N:64, M:128}). A buffer SEPARATE from the stage ring.
constexpr int kEpiCols = 64;
constexpr int kEpiRows = kMhalf;
constexpr int kEpiNChunk = kN / kEpiCols;              // 4
constexpr int kEpiChunkEls = kEpiRows * kEpiCols;      // 8192 halfs
constexpr int kEpiBytes = kEpiNChunk * kEpiChunkEls * 2;  // 64 KiB
constexpr int kSmemFor = kStages * kStBytes + kEpiBytes + 2048;
using Elm = half_t;
using MmaAtom = SM100_MMA_F16BF16_2x1SM_SS<Elm, Elm, float, kM, kN,
                                           UMMA::Major::K, UMMA::Major::K>;

__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
// Bounded wait: 200 x 1 ms = 0.2 s. A bookkeeping bug makes every waiting warp
// time out quickly and converge on the shared fail_flag, instead of spinning for
// hours and pinning the GPU in D-state.
__device__ __forceinline__ bool wait_bar(uint32_t addr, uint32_t phase) {
    for (int it = 0; it < 200; ++it) {
        uint32_t p;
        asm volatile("{\n\t.reg .pred P1;\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, "
                     "0xf4240;\n\tselp.b32 %0, 1, 0, P1;\n\t}"
                     : "=r"(p) : "r"(addr), "r"(phase) : "memory");
        if (p) return true;
    }
    return false;
}
// 2SM bulk tensor copy: cta_group::2. The mbarrier pointer is masked with
// Sm100MmaPeerBitMask (0xFEFFFFFF) so BOTH CTAs' transaction bytes update
// CTA0's (the pair's even CTA's) barrier -- CUTLASS SM100_TMA_2SM_LOAD_2D.
__device__ __forceinline__ void tma2d_2sm(void *dst, const void *tm, int x, int y,
                                          uint32_t bar) {
    uint32_t b = bar & 0xFEFFFFFFu;
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile"
        ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
            "r"(sm_u(dst)), "l"(tm), "r"(x), "r"(y), "r"(b)
        : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::
                     "r"(bar), "r"(bytes));
}
// Plain per-CTA TMA STORE: smem (linear row-major box {N:64,M:128}) -> gmem tile
// at (x,y). One thread issues it; the DMA engine drains it.
__device__ __forceinline__ void tma_store_2d(const void *smem_src, const void *tm,
                                             int x, int y) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n" ::
            "l"(tm), "r"(x), "r"(y), "r"(sm_u(smem_src))
        : "memory");
}
__device__ __forceinline__ void tma_store_commit() {
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void tma_store_wait0() {
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
// Arrive on THIS CTA's barrier.
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
// Arrive on the LEADER CTA's barrier (cutlass umma_arrive_2x1SM_sm0): the peer
// bit is cleared so both CTAs' epilogue threads count into CTA0's barrier.
__device__ __forceinline__ void mb_arrive_sm0(uint32_t bar) {
    uint32_t b = bar & 0xFEFFFFFFu;
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" ::"r"(b) : "memory");
}
} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v25(const __grid_constant__ CUtensorMap ta,
                              const __grid_constant__ CUtensorMap tb,
                              const __grid_constant__ CUtensorMap td,
                              __half *__restrict__ C, int M, int N, int K,
                              int l2swiz, int smem_size) {
    // HARD CONTRACT: the epilogue group is warps 4-7 and the accumulator
    // pipeline's empty barrier expects kAccStages*... arrivals from all 128 of
    // them. Launching with fewer threads means those arrivals never come ->
    // every bounded wait fails. Bail instead of misbehaving.
    if (blockDim.x < kThreads) {
        if ((threadIdx.x & 31) == 0 && blockIdx.x == 0)
            printf("v25 ERROR: needs %d threads, got %d\n", kThreads, (int)blockDim.x);
        return;
    }
    // HARD CONTRACT: the dynamic smem must hold the ring PLUS the standalone
    // 64 KiB epilogue buffer. Short-changing it means the epilogue writes past
    // the end of dynamic smem, which wedges the board (not a recoverable fault).
    // Check BEFORE any barrier: a clean early return, no GPU damage.
    if (kSmemFor > (int)smem_size) {
        if ((threadIdx.x & 31) == 0 && blockIdx.x == 0)
            printf("v25 ERROR: needs %d B dynamic smem, got %d\n", kSmemFor,
                   (int)smem_size);
        if (threadIdx.x == 0 && blockIdx.x == 0) __threadfence();
        return;
    }
    extern __shared__ char smem_raw[];
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    const bool leader = (crank == 0);

    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    auto sA = [&](int p) { return pool + p * kStHalfs; };
    auto sB = [&](int p) { return pool + p * kStHalfs + kAPer; };
    // Epilogue staging buffer AFTER the ring (must not alias it: the producer
    // keeps filling the ring while the epilogue stages/stores a previous tile).
    Elm *epi_smem = pool + kStages * kStHalfs;

    // Persistent tile assignment, round-robin over the SWIZZLED linear order.
    const int gN = N / kN, gM = M / kM, ntiles = gN * gM;
    const int nclusters = gridDim.x / 2;
    const int cid = blockIdx.x / 2;
    const int G = l2swiz;
    auto tile_xy = [&](int lin, int &tm, int &tn) {
        tm = lin / gN; tn = lin % gN;
        if (G > 0 && gN % G == 0 && gM % G == 0) {
            const int grp = lin / (G * G), inGrp = lin % (G * G);
            const int groupsN = gN / G;
            const int gm = grp / groupsN, gn = grp % groupsN;
            tm = gm * G + inGrp / G;
            tn = gn * G + inGrp % G;
        }
    };
    const int tiles_here = (ntiles - cid + nclusters - 1) / nclusters;
    const int nchunks = (K + kBK - 1) / kBK;

    const int warp = threadIdx.x >> 5;
    const bool is_mma  = (warp == 0 && leader);   // leader CTA only
    const bool is_prod = (warp == 1);             // both CTAs
    const bool is_epi  = (warp >= 4);             // both CTAs, 128 threads
    const int  etid    = threadIdx.x - kEpiTid0;  // 0..127 inside the warpgroup

    auto mkA = [&](int p) {
        return make_tensor(make_smem_ptr(sA(p)),
                           tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                         Shape<Int<kMhalf>, Int<kBK>>{}));
    };
    auto mkB = [&](int p) {
        return make_tensor(make_smem_ptr(sB(p)),
                           tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                         Shape<Int<kNhalf>, Int<kBK>>{}));
    };

    // ------------------------------ barriers ------------------------------
    // Mainloop (identical to v20/v23).
    __shared__ __align__(8) uint64_t full_bar[kStages];   // CTA0-only; both halves aggregate
    __shared__ __align__(8) uint64_t mma_bar[kStages];    // per CTA; MMA-done (multicast)
    // Accumulator pipeline (TMEM stage ring).
    __shared__ __align__(8) uint64_t acc_full[kAccStages];   // per CTA; MMA commit (multicast)
    __shared__ __align__(8) uint64_t acc_empty[kAccStages];  // leader CTA only; 256 arrivals
    // Epilogue-group-private barriers (never touched by the other warps).
    __shared__ __align__(8) uint64_t epi_fill;   // 128 arrivals (the warpgroup)
    __shared__ __align__(8) uint64_t epi_drain;  // 1 arrival (epi thread 0, after wait_group)
    __shared__ int fail_flag;

    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&full_bar[p])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
        }
        for (int s = 0; s < kAccStages; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&acc_full[s])));
            // 2 CTAs x 128 epilogue threads all arrive on the leader's copy.
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 256;\n" ::"r"(sm_u(&acc_empty[s])));
        }
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::
                         "r"(sm_u(&epi_fill)), "r"(kEpiThreads));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&epi_drain)));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    __syncthreads();

    // TMEM: kAccStages accumulators, kTmemCols == 512 == the whole TMEM.
    __shared__ __align__(8) uint32_t tmem_sh[1];
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(kTmemCols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n" ::: "memory");
    }
    __syncthreads();
    const uint32_t tmem_acc = tmem_sh[0];

    TiledMMA tiled_mma = make_tiled_mma(
        MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_256, _256, _64>{});
    auto thr_mma = tiled_mma.get_slice(crank);
    Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kN>>{});
    tC.data() = tmem_acc;

    // Stage one chunk into ring slot p. Each CTA writes its own smem half but the
    // 2SM TMA reports the bytes into CTA0's full_bar[p]; only the leader arms the
    // barrier, with the doubled byte count.
    auto produce = [&](int k0, int p, int ar, int bc) {
        if ((threadIdx.x & 31) == 0) {   // lane 0 of the producer warp
            const uint32_t bar = sm_u(&full_bar[p]);
            if (leader) mb_expect(bar, (uint32_t)kBothBytes);
            tma2d_2sm(sA(p), &ta, k0, ar, bar);
            tma2d_2sm(sB(p), &tb, k0, bc, bar);
        }
    };

    // =====================================================================
    //                           producer warp (v)
    // =====================================================================
    // Runs tile-after-tile over the whole persistent range, gated only on the
    // slot's empty barrier. nchunks may be < kStages, so the first kStages
    // fills of the whole launch skip the empty wait (phase function below makes
    // that automatic: mma_bar starts un-flipped, so phase 1 passes at once).
    if (is_prod) {
        int gg = 0;
        bool ok = true;
        for (int tl = 0; tl < tiles_here && ok; ++tl) {
            int tm, tn; tile_xy(cid + tl * nclusters, tm, tn);
            const int ar = tm * kM + crank * kMhalf;
            const int bc = tn * kN + crank * kNhalf;
            for (int c = 0; c < nchunks; ++c, ++gg) {
                const int slot = gg % kStages;
                const uint32_t eph = 1u ^ (uint32_t)((gg / kStages) & 1);
                if (!wait_bar(sm_u(&mma_bar[slot]), eph)) { ok = false; break; }
                produce(c * kBK, slot, ar, bc);
            }
        }
        if (!ok) fail_flag = 1;
    }

    // =====================================================================
    //                           MMA warp (leader)
    // =====================================================================
    // The accumulator pipeline's producer: acquire TMEM stage s (empty), run the
    // tile's K-loop, then commit acc_full[s] to the epilogue warpgroup. It walks
    // AHEAD of the epilogue by up to kAccStages tiles -- that is the overlap.
    else if (is_mma) {
        bool ok = true;
        int gg = 0;
        for (int tl = 0; tl < tiles_here && ok; ++tl) {
            const int s = tl % kAccStages;
            // Wait the TMEM stage is free. First kAccStages tiles: phase 1 (pass).
            const uint32_t eph = 1u ^ (uint32_t)((tl / kAccStages) & 1);
            if (!wait_bar(sm_u(&acc_empty[s]), eph)) { ok = false; break; }
            // This tile accumulates into TMEM stage s: columns
            // [s*kTmemStageCols, +256). Offset the C fragment's base address so
            // the UMMA writes there and the epilogue (which applies the same
            // offset) reads it back.
            tC.data() = tmem_acc + (uint32_t)(s * kTmemStageCols);
            bool first = true;
            for (int c = 0; c < nchunks; ++c, ++gg) {
                const int p = gg % kStages;
                const uint32_t fu = (uint32_t)((gg / kStages) & 1);
                if (!wait_bar(sm_u(&full_bar[p]), fu)) { ok = false; break; }
                Tensor ca = mkA(p);
                Tensor cb = mkB(p);
                Tensor fA = thr_mma.partition_fragment_A(ca);
                Tensor fB = thr_mma.partition_fragment_B(cb);
                tiled_mma.accumulate_ = first ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
                for (int kb = 0; kb < size<2>(fA); ++kb) {
                    cute::gemm(tiled_mma, fA(_, _, kb), fB(_, _, kb), tC);
                    tiled_mma.accumulate_ = UMMA::ScaleOut::One;
                }
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                if (threadIdx.x == 0)
                    asm volatile(
                        "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                        "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                            "r"(sm_u(&mma_bar[p])), "h"((uint16_t)0x3));
                first = false;
            }
            if (!ok) break;
            // Publish the completed accumulator stage to BOTH CTAs' epilogues
            // (cutlass PipelineUmmaAsync::producer_commit -> umma_arrive_multicast).
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if (threadIdx.x == 0)
                asm volatile(
                    "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                    "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                        "r"(sm_u(&acc_full[s])), "h"((uint16_t)0x3));
        }
        if (!ok) fail_flag = 1;
    }

    // =====================================================================
    //                        epilogue warpgroup (warps 4-7)
    // =====================================================================
    else if (is_epi) {
        bool ok = true;
        uint32_t drain_ph = 0;
        for (int tl = 0; tl < tiles_here && ok; ++tl) {
            const int s = tl % kAccStages;
            int tm, tn; tile_xy(cid + tl * nclusters, tm, tn);
            const int crow0 = tm * kM + crank * kMhalf;
            const int gcol0 = tn * kN;
            const uint32_t fph = (uint32_t)((tl / kAccStages) & 1);

            // (1) Wait this stage's accumulator. This is the consumer_wait of the
            //     accumulator pipeline: it blocks until the MMA warp has finished
            //     tile tl into TMEM stage s.
            if (!wait_bar(sm_u(&acc_full[s]), fph)) { ok = false; break; }

#ifdef NOEPI
            // CEILING BUILD (-DNOEPI): the epilogue waits its accumulator and
            // releases it immediately, then does no TMEM read, no convert, no
            // store. This measures the pure mainloop + accumulator-pipeline
            // ceiling -- the throughput the rest of the kernel could reach if
            // the epilogue were free. Compare against the full build to split
            // "epilogue still exposed" from "mainloop limit".
            mb_arrive_sm0(sm_u(&acc_empty[s]));
            continue;   // NOEPI: nothing else to do for this tile
#endif // NOEPI
            // (2) The previous tile's TMA stores must be done before we overwrite
            //     epi_smem. They have been draining under the mainloop of THIS
            //     tile, so in steady state this costs ~nothing.
#ifndef SKIPSTORE
            if (etid == 0) tma_store_wait0();
#endif
            {
                // The draining thread publishes completion to the warpgroup.
                if (etid == 0) mb_arrive(sm_u(&epi_drain));
                if (!wait_bar(sm_u(&epi_drain), drain_ph)) { ok = false; break; }
                drain_ph ^= 1;
            }

            // (3) TMEM -> regs -> smem, chunk by chunk. Register footprint stays at
            //     64 floats/thread (v12's fix for v8's 1 KiB spill). The
            //     accumulator stage is RELEASED right after the last TMEM load and
            //     BEFORE the stores are issued, exactly as cutlass does
            //     (sm100_epilogue_tma_warpspecialized.hpp:886) so MMA(tl+1) can
            //     start while our stores are still in flight.
            //
            //     The proxy fence is PER CHUNK, before that chunk's store. It is
            //     NOT cumulative over future writes: it orders only smem writes
            //     that have already executed. Hoisting it above the loop was tried
            //     and is WRONG (bad=15/256 at 4096^3) -- chunks 1..3 had not been
            //     written yet, so their stores could read stale smem. CUTLASS
            //     fences per subtile for the same reason.
            for (int ci = 0; ci < kEpiNChunk; ++ci) {
                const int c0 = ci * kEpiCols;
                Elm *chunk = epi_smem + ci * kEpiChunkEls;
                auto sEpi = make_tensor(make_smem_ptr(chunk),
                                        make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                    make_stride(Int<kEpiCols>{}, _1{})));
                Tensor tCslab = make_tensor(tC.data() + s * kTmemStageCols + c0,
                                            make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                        Stride<_65536, _1>{}));
                auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, tCslab);
                auto thr_t2r = tiled_t2r.get_slice(etid);
                Tensor tTR_tAcc = thr_t2r.partition_S(tCslab);
                Tensor tTR_sEpi = thr_t2r.partition_D(sEpi);
                Tensor rAcc = make_tensor<float>(shape(tTR_sEpi));
                copy(tiled_t2r, tTR_tAcc, rAcc);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (ci == kEpiNChunk - 1) {
                    // Last TMEM read of this stage -> release it to the MMA warp.
                    // All 2*128 epilogue threads arrive on the LEADER's barrier
                    // (256 arrivals), matching acc_empty's init count.
                    mb_arrive_sm0(sm_u(&acc_empty[s]));
                }
                for (int i = 0; i < size(rAcc); ++i) tTR_sEpi(i) = (Elm)rAcc(i);
                // (4) Publish the chunk for the DMA. epi_fill is this group's own
                //     barrier: the other warps never touch it, so no cross-group
                //     pass-count can ever desynchronize it (v24's failure mode).
                mb_arrive(sm_u(&epi_fill));
                //     epi_fill flips once per chunk fill across the whole launch;
                //     this is its global fill index, so the parity is stateless.
                const int gfill = tl * kEpiNChunk + ci;
                if (!wait_bar(sm_u(&epi_fill), (uint32_t)(gfill & 1))) { ok = false; break; }
                if (etid == 0) {
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#ifndef SKIPSTORE
                    tma_store_2d(chunk, &td, gcol0 + c0, crow0);
                    tma_store_commit();
#endif
                }
            }
        }
        // (5) FINAL drain of the last tile's stores (this thread issued them).
#ifndef SKIPSTORE
        if (etid == 0) tma_store_wait0();
#endif
        if (!ok) fail_flag = 1;
    }

    // All roles reunite only at the very end (this is outside the steady state,
    // and every wait above is bounded, so no warp can still be spinning here).
    __syncthreads();
    // Dealloc BEFORE the failure return, so a bug never leaks TMEM into the next
    // launch on this SM (both CTAs' warp 0 must reach the cta_group::2 dealloc).
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    }
    if (fail_flag) return;
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v25(const CUtensorMap,
                                                        const CUtensorMap,
                                                        const CUtensorMap,
                                                        __half *, int, int, int, int,
                                                        int) {}
#endif
