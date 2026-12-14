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

__device__ unsigned long long vkop_v9t_timing[8];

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
} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v19(const __grid_constant__ CUtensorMap ta,
                             const __grid_constant__ CUtensorMap tb,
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
        if (threadIdx.x == 0) {
            const uint32_t bar = sm_u(&full_bar[p]);
            if (leader) mb_expect(bar, (uint32_t)kBothBytes);
            tma2d_2sm(sA(p), &ta, k0, a_row0, bar);
            tma2d_2sm(sB(p), &tb, k0, b_col0, bar);
        }
    };

    const int nchunks = (K + kBK - 1) / kBK;
    const int prime = kStages - 1 < nchunks ? kStages - 1 : nchunks;
    for (int j = 0; j < prime; ++j) produce(j * kBK, j);
    int issued = prime;

    uint32_t mmaphase[kStages];
    for (int p = 0; p < kStages; ++p) mmaphase[p] = 0;
    bool first = true, ok = true;
    const bool timer = leader && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0;
    unsigned long long tFull = 0, tSync = 0, tMma = 0, tRefillWait = 0, tProduce = 0;
    for (int c = 0; c < nchunks && ok; ++c) {
        const int p = c % kStages;
        const uint32_t fu = (uint32_t)((c / kStages) & 1);
        unsigned long long t0 = timer ? clock64() : 0;
        if (leader) {
            // Wait OUR OWN full_bar[p]. The 2SM TMA has aggregated the peer's
            // half's tx-bytes here too, so this single wait covers both halves
            // -- exactly what the old per-chunk cluster_sync did.
            if (!wait_bar(sm_u(&full_bar[p]), fu)) { ok = false; break; }
            unsigned long long t1 = timer ? clock64() : 0;
            if (timer) tFull += t1 - t0;
            __syncthreads();
            unsigned long long t2 = timer ? clock64() : 0;
            if (timer) tSync += t2 - t1;
            if (warp == 0) {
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
            }
            first = false;
        }
        // Refill: BOTH CTAs stage chunk `issued` into slot issued%kStages, gated
        // on mma_bar[slot] (that slot's MMA done; multicast to both CTAs). The
        // leader additionally arms full_bar[slot] with the doubled byte count.
        if (issued < nchunks) {
            const int slot = issued % kStages;
            const int prevchunk = issued - kStages;
            if (prevchunk >= 0) {
                if (!wait_bar(sm_u(&mma_bar[slot]), mmaphase[slot])) { ok = false; break; }
                mmaphase[slot] ^= 1;
            }
            produce(issued * kBK, slot);
            ++issued;
        }
    }
    if (ok) {
        const int lastp = (nchunks - 1) % kStages;
        if (!wait_bar(sm_u(&mma_bar[lastp]), mmaphase[lastp])) ok = false;
    }
    if (timer && threadIdx.x == 0) {
        vkop_v9t_timing[0] = tFull;        // full_bar wait
        vkop_v9t_timing[1] = tSync;        // __syncthreads
        vkop_v9t_timing[2] = tMma;         // (unused placeholder)
        vkop_v9t_timing[3] = tRefillWait;  // (unused)
        vkop_v9t_timing[4] = (unsigned long long)nchunks;
    }
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;

#define NOEPI
#ifdef NOEPI
    // TRUE mainloop-only ceiling: skip the entire epilogue (TMEM read + smem fill
    // + store). Only the mainloop + dealloc remain.
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    return;
#endif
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
    Elm *epi_smem = (Elm *)(smem_raw + (aligned - sbase));  // reuse stage pool (96 KiB)
    // v14: do ALL chunk TMEM->reg->smem first, then ONE sync, then ALL coalesced
    // stores, then ONE sync. v12 paid 2 __syncthreads per chunk (8 total); at
    // ~100 ns each that was a big slice of the epilogue. Whole-tile smem = 64 KiB
    // (fits the reused 96 KiB ring). Each chunk writes its own smem column block,
    // so the fill loop needs no sync between chunks.
    for (int ci = 0; ci < kEpiNChunk; ++ci) {
        const int c0 = ci * kEpiCols;
        auto sEpi = make_tensor(make_smem_ptr(epi_smem + c0),
                                make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                            make_stride(Int<kN>{}, _1{})));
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
    }
    __syncthreads();
    // v16: WARP-coalesced store. v14 gave each THREAD a whole row, so the 32 lanes
    // of a warp wrote 32 rows 8 KiB (N*2) apart -> 32 separate sectors, ~112 GB/s.
    // Instead each warp covers one row: lane l writes vector l and l+32 etc. of that
    // row, so a warp's 32 lanes touch 32*16B = 512B of one contiguous row -> fully
    // coalesced. 4 warps loop rows in steps of 4.
    {
        auto sAll = make_tensor(make_smem_ptr(epi_smem),
                                make_layout(Shape<Int<kEpiRows>, Int<kN>>{},
                                            make_stride(Int<kN>{}, _1{})));
        constexpr int kVecPerRow = kN / 8;          // 32 uint4 per 256-col row
        const int lane = threadIdx.x & 31;
        const int nwarp = blockDim.x >> 5;          // 4
        const int wid = warp;
        for (int r = wid; r < kEpiRows; r += nwarp) {
            const uint4 *s4 = (const uint4 *)&sAll(r, 0);
            uint4 *d4 = (uint4 *)((Elm *)C + (size_t)(crow0 + r) * N + gcol0);
            #pragma unroll
            for (int v = lane; v < kVecPerRow; v += 32) d4[v] = s4[v];
        }
    }
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v19(const CUtensorMap,
                                                        const CUtensorMap,
                                                        __half *, int, int, int, int) {}
#endif
