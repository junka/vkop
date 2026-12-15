// v8 = v5 with the per-chunk `cluster_sync` removed, replaced by CUTLASS
// `PipelineTmaUmmaAsync`'s actual mechanism: the 2SM (cta_group::2) TMA.
//
// WHY v7 WEDGED (and why this is different): v7 made the leader `mapa` to the
// peer's tx_bar and `mbarrier.try_wait` it remotely. But `mbarrier.try_wait` is
// `.shared::cta` -- it can only observe the *executing* CTA's own smem window.
// A remote wait never flips -> hangs. CUTLASS never waits a remote barrier.
// `PipelineTmaUmmaAsync` instead relies on the 2SM TMA hardware: an async copy
// issued with `cta_group::2` routes its transaction bytes to the *even* CTA of
// the pair (the mbarrier pointer is masked with Sm100MmaPeerBitMask=0xFEFFFFFF,
// clearing the peer bit). So both CTAs' halves report into CTA0's OWN full
// barrier; CTA0 waits its own barrier and the wait already implies the peer's
// half landed. That hardware aggregation is exactly what cluster_sync emulated.
//
// Faithful transformation of v5:
//   * tx_bar[p] (per-CTA "my half landed")  ->  full_bar[p] (CTA0-only; both
//     CTAs' TMA contributions aggregate here). Armed ONCE by the leader with the
//     DOUBLED tx-bytes (2*(A+B)=64 KiB), matching CUTLASS TmaTransactionBytes =
//     size(AtomThrShapeMNK)*(A+B).
//   * staging tma2d (plain)                 ->  tma2d_2sm (cta_group::2, peer-
//     bit-masked barrier). Each CTA still writes its OWN smem half (A rows
//     [a_row0..], B cols [b_col0..]) under its own local smem address; only the
//     *barrier* is redirected to CTA0.
//   * per-chunk `cluster_sync()`             ->  GONE. The leader's single wait
//     on full_bar[p] (its own) now covers both halves.
//   * mma_bar[p] empty barrier unchanged: leader's tcgen05.commit.cta_group::2
//     ...multicast::cluster to mask 0x3 releases both CTAs' empty barrier.
//
// Every wait is bounded (8000 try_wait retries), so a barrier bug fails out
// instead of wedging the board -- same safety property that makes v5 safe.
// v23 = v20 (producer-warp mainloop, unchanged) with the epilogue's smem->gmem
// store upgraded from SIMT coalesced writes to a single TMA store per CTA tile.
//
// WHY: CUTLASS's SM100 epilogue (sm100_epilogue_tma_warpspecialized.hpp) does
// SMEM->GMEM with `SM90_TMA_STORE` -- one thread issues one bulk-tensor copy that
// the DMA engine drains, instead of 4 warps of per-lane vector stores. v20's
// epilogue already stages the tile through smem (epi_smem, row-major 128x256
// fp16); v23 keeps that fill EXACTLY as-is and only replaces the store loop with:
//     fence.proxy.async.shared::cta     (make smem writes visible to the DMA proxy)
//     cp.async.bulk.tensor.2d.global.shared::cta.bulk_group  [desc,{x,y}],[smem]
//     cp.async.bulk.commit_group
//     cp.async.bulk.wait_group.read 0
// Each CTA stores its own 128 rows (not cta_group::2 -- plain per-CTA 2D store).
// The tensor map `td` is built host-side with box {N:256 fast, M:128 slow} and
// SWIZZLE_NONE, i.e. the linear row-major elt offset == smem offset, so the TMA
// source address is just epi_smem (no swizzle permutation to replicate).
//
// Mainloop, barriers, TMEM epilogue read are byte-identical to v20.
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
using Elm = half_t;
using MmaAtom = SM100_MMA_F16BF16_2x1SM_SS<Elm, Elm, float, kM, kN,
                                           UMMA::Major::K, UMMA::Major::K>;
__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ bool wait_bar(uint32_t addr, uint32_t phase) {
    for (int it = 0; it < 8000; ++it) {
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
vkop_tcgen05_gemm_f16_2sm_v23(const __grid_constant__ CUtensorMap ta,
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

    int tile_m = blockIdx.z, tile_n = blockIdx.y;
    if (l2swiz > 0) {
        const uint gN = gridDim.y, gM = gridDim.z, G = (uint)l2swiz;
        if (gN > G || gM > G) {
            const uint lin = blockIdx.z * gN + blockIdx.y;
            const uint grp = lin / (G * G), inGrp = lin % (G * G);
            const uint groupsN = (gN + G - 1) / G;
            const uint gm = grp / groupsN, gn = grp % groupsN;
            tile_m = (int)(gm * G + inGrp / G);
            tile_n = (int)(gn * G + inGrp % G);
        }
    }

    const int warp = threadIdx.x >> 5;
    const int a_row0 = tile_m * kM + crank * kMhalf;
    const int b_col0 = tile_n * kN + crank * kNhalf;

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
    auto produce = [&](int k0, int p) {
        if ((threadIdx.x & 31) == 0) {   // lane 0 of the calling (producer) warp
            const uint32_t bar = sm_u(&full_bar[p]);
            if (leader) mb_expect(bar, (uint32_t)kBothBytes);
            tma2d_2sm(sA(p), &ta, k0, a_row0, bar);
            tma2d_2sm(sB(p), &tb, k0, b_col0, bar);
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

    uint32_t txph[kStages], mmaph[kStages];
    for (int p = 0; p < kStages; ++p) { txph[p] = 0; mmaph[p] = 0; }
    bool ok = true;

    if (warp == 1) {
        // PRODUCER: fill all chunks, gated only on the slot's empty barrier.
        for (int g = 0; g < nchunks && ok; ++g) {
            const int slot = g % kStages;
            if (g >= kStages) {
                if (!wait_bar(sm_u(&mma_bar[slot]), mmaph[slot])) { ok = false; break; }
                mmaph[slot] ^= 1;
            }
            produce(g * kBK, slot);
        }
    } else if (warp == 0 && leader) {
        // MMA CONSUMER (leader CTA only).
        bool first = true;
        for (int c = 0; c < nchunks && ok; ++c) {
            const int p = c % kStages;
            const uint32_t fu = txph[p];
            if (!wait_bar(sm_u(&full_bar[p]), fu)) { ok = false; break; }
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
        // Signal all MMAs of this CTA's tile done (both CTAs' epilogues wait it).
        if (ok && threadIdx.x == 0)
            asm volatile(
                "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                    "r"(sm_u(&done_bar)), "h"((uint16_t)0x3));
    }
    // Everyone (both CTAs, all warps) waits the accumulator before reading TMEM.
    if (!wait_bar(sm_u(&done_bar), 0)) ok = false;
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;

    const int crow0 = tile_m * kM + crank * kMhalf;
    const int gcol0 = tile_n * kN;
    // EPILOGUE FIX (v12): v8's epilogue loaded the WHOLE 128x256 tmem slab into
    // rAcc = 256 floats/thread (1 KiB) -> ptxas spilled it as a 1040-byte stack
    // frame (local memory), giving a fully serial TMEM->local->gmem path at
    // ~6.7 us/tile (measured: noepi 2.33ms vs epi 4.04ms @4096^3 K=4096).
    // Instead: walk the tile in N-chunks of kEpiCols columns, TMEM->regs in small
    // pieces, convert to fp16 and stage through the (now free) smem ring so the
    // gmem store is coalesced and vectorized. Registers stay tiny; no spill.
    constexpr int kEpiCols = 64;                 // 64 fp16 = 128 B vectors
    constexpr int kEpiRows = kMhalf;             // 128 rows (this CTA's half)
    constexpr int kEpiNChunk = kN / kEpiCols;    // 4 chunks of 64 cols
    constexpr int kEpiChunkEls = kEpiRows * kEpiCols;   // 8192 halfs = 16 KiB
    Elm *epi_smem = (Elm *)(smem_raw + (aligned - sbase));  // reuse stage pool
    // v23 (TMA store, OVERLAPPED): each chunk is stored to gmem by its OWN TMA
    // store, issued right after that chunk's fill, so the DMA drains chunk i
    // while the threads fill chunk i+1 (CUTLASS "delay the store by one
    // iteration"). To make each chunk a single contiguous TMA source box, the
    // chunk is staged CONTIGUOUSLY (128x64, stride kEpiCols) at
    // epi_smem + ci*kEpiChunkEls, not as a strided column slab of a 128x256
    // array. The TMA store box is therefore {N:64, M:128} (host `td`).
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
        // This chunk's smem is complete across all threads; publish + store it.
        __syncthreads();
#ifndef SKIPSTORE
        if (threadIdx.x == 0) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            tma_store_2d(chunk, &td, gcol0 + c0, crow0);
            tma_store_commit();
        }
#endif
    }
    // All stores committed; drain them (only thread 0 issued/committed, so only
    // it can wait), then barrier so every thread sees completion before exit.
#ifndef SKIPSTORE
    if (threadIdx.x == 0) tma_store_wait0();
#endif
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v23(const CUtensorMap,
                                                        const CUtensorMap,
                                                        const CUtensorMap,
                                                        __half *, int, int, int, int) {}
#endif
