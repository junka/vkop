// !!! KNOWN DEADLOCK -- DO NOT RUN ON A SHARED/PRODUCTION BOARD !!!
// This persistent-2SM variant WEDGES the board (D-state, needs smtool machine
// restart) on the very first multi-tile launch (e.g. 512^3 ncl=1 = 4 tiles). It
// was attempted 4 ways (continuous-gc phases, per-tile barrier re-init +
// cluster_sync, divergence-free fail_flag, per-tile phase-array reset with the
// nchunks%kStages==0 invariant) and every one deadlocks. The single-tile path is
// identical to the working v23; the failure is specifically in re-running the
// 2SM warp-specialized mainloop for a SECOND tile within one cluster launch. The
// root cause is not yet isolated (see README). Kept only as a record; the
// deliverable is v20 (producer warp) + v23 (TMA store).
//
// Original intent follows.
// v24 = v23 (TMA-store epilogue) made PERSISTENT so tile t's TMA store drains
// under tile t+1's mainloop -- recovering the ~9% HBM-write exposure that Step 16
// showed TMA store alone cannot hide in a non-persistent kernel.
//
// Why this differs from v22 (which wedged / ran at half speed):
//   * SINGLE TMEM accumulator, not two. The TMEM->smem FILL happens between
//     tiles anyway (all 4 warps needed: TMEM datapath = warp%4), so there is
//     nothing to gain from double-buffering the accumulator -- only the store is
//     worth overlapping, and one accumulator suffices for that.
//   * 128 threads, SAME warp split as v20: warp 0 (leader) = MMA, warp 1 (both
//     CTAs) = TMA producer, all 4 warps fill the epilogue. No extra idle warps
//     (v22's 8-warp epilogue group sat polling and halved the mainloop).
//   * The only new overlap is ASYNC STORE: each tile's per-chunk TMA stores are
//     issued and committed but NOT waited; they drain while the next tile's MMA
//     runs; the next epilogue waits them (cp.async.bulk.wait_group.read 0) before
//     it reuses epi_smem.
//
// REQUIRED: epi_smem is a SEPARATE 64 KiB buffer AFTER the stage ring (it must
// not alias the ring, or tile t+1's producer overwrites it while tile t's store
// reads it). So the launch smem = NSTAGES*32768 + 65536 + 2048; with 64 KiB epi
// that caps NSTAGES at 4 (198656 B) on the 227 KiB BM10B smem. Persistent tile
// assignment is ROUND-ROBIN over the SWIZZLED linear order (contiguous chunks
// put the live clusters ~ntiles/ncl apart -> zero shared A/B in L2).
//
// Grid: launch gridDim.x = 2*nclusters (argv9 nclusters > 0); each cluster walks
// its tiles {cid, cid+ncl, cid+2ncl, ...}. TMEM is allocated once and reused.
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
constexpr int kM = 256, kN = 256, kBK = 64, kThreads = 128;
constexpr int kMhalf = kM / 2, kNhalf = kN / 2;
constexpr int kAPer = kMhalf * kBK;   // 8192 halfs = 16 KiB per A stage (per CTA)
constexpr int kBPer = kNhalf * kBK;   // 8192 halfs = 16 KiB per B stage (per CTA)
constexpr int kStHalfs = kAPer + kBPer;
constexpr int kStBytes = kStHalfs * 2;    // one CTA's half (A+B)  = 32 KiB
constexpr int kBothBytes = kStBytes * 2;  // both CTAs            = 64 KiB (2SM)
constexpr int kTmemCols = kN;
#ifndef NSTAGES
#define NSTAGES 3
#endif
constexpr int kStages = NSTAGES;
// Epilogue staging: N-chunked, each chunk a contiguous 128x64 fp16 block = 16 KiB
// (the TMA store box is {N:64, M:128}). Whole tile = 4 chunks = 64 KiB, a buffer
// SEPARATE from the stage ring (see file header).
constexpr int kEpiCols = 64;
constexpr int kEpiRows = kMhalf;
constexpr int kEpiNChunk = kN / kEpiCols;             // 4
constexpr int kEpiChunkEls = kEpiRows * kEpiCols;     // 8192 halfs
constexpr int kEpiBytes = kEpiNChunk * kEpiChunkEls * 2;  // 64 KiB
// Required dynamic smem: ring + standalone epi buffer + 1 KiB alignment slack.
constexpr int kSmemFor = kStages * kStBytes + kEpiBytes + 2048;
using Elm = half_t;
using MmaAtom = SM100_MMA_F16BF16_2x1SM_SS<Elm, Elm, float, kM, kN,
                                           UMMA::Major::K, UMMA::Major::K>;
__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ bool wait_bar(uint32_t addr, uint32_t phase) {
    // SAFETY (v24): 200 x 1 ms = 0.2 s. A deadlock makes EVERY waiting warp time
    // out within 0.2 s and converge on the following __syncthreads(), so the
    // kernel returns (ok=false) in <1 s instead of spinning 2.2 h and pinning the
    // GPU in D-state (which needs a machine restart). Debug-friendly.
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
// CTA0's (the pair's even CTA's) barrier -- this is the CUTLASS
// SM100_TMA_2SM_LOAD_2D recipe that replaces a software cross-CTA barrier.
__device__ __forceinline__ void tma2d_2sm(void *dst, const void *tm, int x, int y,
                                          uint32_t bar) {
    uint32_t b = bar & 0xFEFFFFFFu;
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile"
        ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
            "r"(sm_u(dst)), "l"(tm), "r"(x), "r"(y), "r"(b)
        : "memory");
}
// Arm the FULL barrier: expect `bytes` tx-bytes on the next completion (count 1
// arrival). Only the leader does this, with the doubled (both-CTA) byte count.
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::
                     "r"(bar), "r"(bytes));
}
// Plain per-CTA TMA STORE: smem (linear row-major box {N,Mhalf}) -> gmem tile at
// (x,y). One thread issues it; the DMA engine drains it. The caller must
// fence.proxy.async.shared::cta first (smem writes visible to the async proxy)
// and commit+wait the bulk group after.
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

} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v24(const __grid_constant__ CUtensorMap ta,
                             const __grid_constant__ CUtensorMap tb,
                             const __grid_constant__ CUtensorMap td,
                             __half *__restrict__ C, int M, int N, int K,
                             int l2swiz) {
    extern __shared__ char smem_raw[];
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    const bool leader = (crank == 0);

    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    auto sA = [&](int p) { return pool + p * kStHalfs; };
    auto sB = [&](int p) { return pool + p * kStHalfs + kAPer; };
    // Standalone epilogue buffer AFTER the stage ring (must not alias the ring).
    Elm *epi_smem = pool + kStages * kStHalfs;

    // Persistent tile assignment: cluster cid (blockIdx.x/2) walks the SWIZZLED
    // linear tile order round-robin: {cid, cid+ncl, cid+2*ncl, ...}. Round-robin
    // (not contiguous) keeps the ~ncl concurrently-live clusters spatially
    // adjacent so they share A rows / B cols in L2.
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

    const int warp = threadIdx.x >> 5;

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

    __shared__ __align__(8) uint64_t full_bar[kStages];  // CTA0-only; both halves aggregate here
    __shared__ __align__(8) uint64_t mma_bar[kStages];   // empty: MMA-done (multicast to both)
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&full_bar[p])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    __syncthreads();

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

    // Stage chunk k0 into slot p: each CTA writes its own smem half (its own A
    // rows / B cols) but the 2SM TMA reports the bytes into CTA0's full_bar[p].
    // Only the leader arms the barrier, and with the DOUBLED byte count.
    auto produce = [&](int k0, int p, int ar, int bc) {
        if ((threadIdx.x & 31) == 0) {   // lane 0 of the calling (producer) warp
            const uint32_t bar = sm_u(&full_bar[p]);
            if (leader) mb_expect(bar, (uint32_t)kBothBytes);
            tma2d_2sm(sA(p), &ta, k0, ar, bar);
            tma2d_2sm(sB(p), &tb, k0, bc, bar);
        }
    };

    const int nchunks = (K + kBK - 1) / kBK;

    // ---- WARP SPECIALIZATION (v20) ----
    // v19 timing: the mainloop stalls ~0.29us/chunk on full_bar (TMA arrival),
    // and the old single-path loop also paid a __syncthreads + the refill's
    // mma_bar wait on the MMA-issue critical path. Here we split roles so MMA
    // issue never blocks on refill, and refill never blocks on the MMA's
    // __syncthreads:
    //   * warp 1 (BOTH CTAs) = TMA producer: for each chunk, wait empty
    //     (mma_bar[slot]) then arm+issue the 2SM TMA.
    //   * warp 0 (LEADER CTA) = MMA consumer: for each chunk, wait full_bar[p],
    //     issue the tcgen05 MMA, commit mma_bar[p].
    //   * after the loop the leader commits a dedicated done_bar (multicast 0x3);
    //     every thread of both CTAs waits it before the epilogue.
    // Every wait is bounded -> a bug fails out, never wedges.
    __shared__ __align__(8) uint64_t done_bar;
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&done_bar)));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    // ---- PERSISTENT per-tile loop: v23's exact per-tile body, wrapped ----
    // KEY: for every shape this kernel targets, nchunks (8/16/32/64/128) is a
    // multiple of kStages=4, so each ring slot is used an EVEN number of times per
    // tile => every barrier returns to parity 0 at the tile boundary, identical to
    // the initial state. Hence resetting the per-slot phase arrays to 0 at each
    // tile start is EXACTLY correct -- no barrier re-init and no cross-CTA
    // cluster_sync is needed (those two were what wedged earlier v24 attempts).
    // The only cross-tile state is the deferred TMA store: tile t's stores are
    // committed but not waited; they drain under tile t+1's mainloop; the top of
    // the next tile waits them (tma_store_wait0) before epi_smem/ring reuse.
    // Control flow is divergence-free: a failed bounded wait sets the SHARED
    // fail_flag; loop exits are all after a __syncthreads, never mid-block.
    const bool is_epi = !(warp == 1) && !(warp == 0 && leader);
    for (int tl = 0; tl < tiles_here; ++tl) {
        int tm, tn; tile_xy(cid + tl * nclusters, tm, tn);
        const int ar = tm * kM + crank * kMhalf;
        const int bc = tn * kN + crank * kNhalf;
        __syncthreads();

        uint32_t txph[kStages], mmaph[kStages];
        for (int p = 0; p < kStages; ++p) { txph[p] = 0; mmaph[p] = 0; }

        if (warp == 1) {
            for (int g = 0; g < nchunks && !fail_flag; ++g) {
                const int slot = g % kStages;
                if (g >= kStages) {
                    if (!wait_bar(sm_u(&mma_bar[slot]), mmaph[slot])) { fail_flag = 1; break; }
                    mmaph[slot] ^= 1;
                }
                produce(g * kBK, slot, ar, bc);
            }
        } else if (warp == 0 && leader) {
            bool first = true;
            for (int c = 0; c < nchunks && !fail_flag; ++c) {
                const int p = c % kStages;
                if (!wait_bar(sm_u(&full_bar[p]), txph[p])) { fail_flag = 1; break; }
                txph[p] ^= 1;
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
            if (threadIdx.x == 0)
                asm volatile(
                    "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                    "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                        "r"(sm_u(&done_bar)), "h"((uint16_t)0x3));
        }
        if (!fail_flag && is_epi) {
            // peer warp0 + warps 2/3 wait the tile's accumulator. done_bar flips
            // phase once per tile, so wait (tl&1). (None of these warps committed
            // done_bar, but the leader's multicast 0x3 arrives on THIS CTA's copy.)
        }
        // EVERYONE waits done_bar (incl. producer/MMA warps, as in v20/v23).
        if (!fail_flag) { if (!wait_bar(sm_u(&done_bar), (uint32_t)(tl & 1))) fail_flag = 1; }
        __syncthreads();
        if (fail_flag) break;                    // uniform: fail_flag after a barrier

        const int crow0 = tm * kM + crank * kMhalf;
        const int gcol0 = tn * kN;
        // The PREVIOUS tile's TMA store has been draining under THIS tile's
        // mainloop. Drain it now (before we refill epi_smem for this tile's fill).
        if (threadIdx.x == 0 && tl > 0) tma_store_wait0();
        __syncthreads();
        for (int ci = 0; ci < kEpiNChunk; ++ci) {
            const int c0 = ci * kEpiCols;
            Elm *chunk = epi_smem + ci * kEpiChunkEls;
            auto sEpi = make_tensor(make_smem_ptr(chunk),
                                    make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                make_stride(Int<kEpiCols>{}, _1{})));
            Tensor tCslab = make_tensor(tC.data() + c0,
                                        make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                    Stride<_65536, _1>{}));
            auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, tCslab);
            auto thr_t2r = tiled_t2r.get_slice(threadIdx.x);
            Tensor tTR_tAcc = thr_t2r.partition_S(tCslab);
            Tensor tTR_sEpi = thr_t2r.partition_D(sEpi);
            Tensor rAcc = make_tensor<float>(shape(tTR_sEpi));
            copy(tiled_t2r, tTR_tAcc, rAcc);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
            for (int i = 0; i < size(rAcc); ++i) tTR_sEpi(i) = (Elm)rAcc(i);
            __syncthreads();
            if (threadIdx.x == 0) {
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                tma_store_2d(chunk, &td, gcol0 + c0, crow0);
                tma_store_commit();
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) tma_store_wait0();
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v24(const CUtensorMap,
                                                        const CUtensorMap,
                                                        const CUtensorMap,
                                                        __half *, int, int, int, int) {}
#endif
