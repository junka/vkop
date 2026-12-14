// v10 = v8 made PERSISTENT to chase the L2-reuse half of the cuBLAS gap.
//
// v8/v9 established: the PipelineTmaUmmaAsync barrier is reproduced, cluster_sync
// is gone, and at 4096^3 the kernel reads the raw 1.07 GB at ~265 GB/s (~100% HBM)
// with ZERO reuse, while cuBLAS needs ~4x L2 reuse. Deeper stages and a per-launch
// 2D super-group did nothing -- because a 2x1 cluster puts only ~7 clusters
// co-resident and a fresh grid launch has no cross-wave reuse.
//
// v10 launches a SMALL persistent grid (nclusters clusters, ~= SM/2) and each
// cluster strides over many output tiles. At a given time step the co-resident
// clusters work on a contiguous block of nclusters tiles, so with a row-major
// linear order they share the SAME A panel (same M-tile row) -> A traffic / (tiles
// sharing the row), i.e. real L2 reuse from co-residency, not from one wave.
//
// Barrel bookkeeping (the part that must be exactly right):
//   * One CONTINUOUS pipeline over global chunk g = tile_local*nchunks + c across
//     all of this cluster's tiles. Producer stays kStages-1 ahead (lookahead may
//     cross into the NEXT tile; produce(g) derives that tile's coords itself).
//   * full_bar[p] / mma_bar[p] (p = g % kStages) carry their phase across tiles via
//     per-slot toggle counters (exactly v8's txphase/mmaphase, just not reset).
//   * The epilogue must NOT touch mma_bar (that completion is awaited by a later
//     refill; awaiting it twice hangs). Instead, at tile end the leader issues a
//     separate tcgen05.commit to epi_bar (multicast 0x3); both CTAs wait epi_bar
//     before reading TMEM. This is CUTLASS's accumulator-pipeline pattern.
//   * One cluster_sync after the epilogue, so neither CTA's next-tile MMA
//     (scale Zero) overwrites TMEM before both halves are read. Once per tile.
//
// Every wait stays bounded -> a barrier bug fails out, never wedges. Same safety
// property as v5/v8.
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
constexpr int kAPer = kMhalf * kBK;
constexpr int kBPer = kNhalf * kBK;
constexpr int kStHalfs = kAPer + kBPer;
constexpr int kStBytes = kStHalfs * 2;    // one CTA's half (A+B) = 32 KiB
constexpr int kBothBytes = kStBytes * 2;  // both CTAs = 64 KiB (2SM aggregate)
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
// Map a linear tile id -> (tile_m, tile_n), with an optional GxG super-group
// swizzle. MUST be a bijection over [0, gM*gN): only applied when G divides both
// dims (else fall back to row-major) so no tile is dropped or duplicated. Pure
// function of lin so the producer's lookahead derives a future tile's coords
// identically to the consumer.
__device__ __forceinline__ void tile_xy(int lin, int gN, int gM, int G,
                                        int &tm, int &tn) {
    tm = lin / gN;
    tn = lin % gN;
    if (G > 0 && gN % G == 0 && gM % G == 0) {
        const int grp = lin / (G * G), inGrp = lin % (G * G);
        const int groupsN = gN / G;
        const int gm = grp / groupsN, gn = grp % groupsN;
        tm = gm * G + inGrp / G;
        tn = gn * G + inGrp % G;
    }
}
} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v13(const __grid_constant__ CUtensorMap ta,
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

    const int gN = N / kN, gM = M / kM, ntiles = gN * gM;
    const int nclusters = gridDim.x / 2;
    const int cid = blockIdx.x / 2;
    // tiles handled by this cluster: tile_local -> tile_linear = tl*nclusters+cid
    const int tiles_here = (ntiles - cid + nclusters - 1) / nclusters;
    const int G = l2swiz;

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

    __shared__ __align__(8) uint64_t full_bar[kStages];  // CTA0-local; both halves aggregate
    __shared__ __align__(8) uint64_t mma_bar[kStages];   // empty: MMA done (multicast both)
    __shared__ __align__(8) uint64_t epi_bar;            // accumulator ready (per tile)
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&full_bar[p])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
        }
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&epi_bar)));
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

    const int nchunks = (K + kBK - 1) / kBK;
    const long total = (long)tiles_here * nchunks;

    // Produce global chunk gi into slot gi%kStages. Each CTA writes its own smem
    // half of the tile that chunk gi belongs to; only the leader arms the barrier
    // with the doubled byte count, and the 2SM TMA reports both halves to CTA0's
    // full_bar[slot].
    auto produce = [&](long gi) {
        const int slot = (int)(gi % kStages);
        const int c = (int)(gi % nchunks);
        const int tl = (int)(gi / nchunks);
        int tm, tn;
        tile_xy(tl * nclusters + cid, gN, gM, G, tm, tn);
        const int ar = tm * kM + crank * kMhalf;
        const int bc = tn * kN + crank * kNhalf;
        if (threadIdx.x == 0) {
            const uint32_t bar = sm_u(&full_bar[slot]);
            if (leader) mb_expect(bar, (uint32_t)kBothBytes);
            tma2d_2sm(sA(slot), &ta, c * kBK, ar, bar);
            tma2d_2sm(sB(slot), &tb, c * kBK, bc, bar);
        }
    };

    // Per-slot phase counters, carried across tiles (v8's txphase/mmaphase).
    uint32_t txph[kStages], mmaph[kStages];
    for (int p = 0; p < kStages; ++p) { txph[p] = 0; mmaph[p] = 0; }

    long g_issued = 0;
    const long prime = (long)(kStages - 1) < total ? (kStages - 1) : total;
    for (long j = 0; j < prime; ++j) produce(j);
    g_issued = prime;

    bool ok = true;
    uint32_t epi_phase = 0;
    long g = 0;
    for (int tl = 0; tl < tiles_here && ok; ++tl) {
        int curm, curn;
        tile_xy(tl * nclusters + cid, gN, gM, G, curm, curn);
        for (int c = 0; c < nchunks && ok; ++c) {
            const int p = (int)(g % kStages);
            const uint32_t fu = txph[p];
            if (leader) {
                if (!wait_bar(sm_u(&full_bar[p]), fu)) { ok = false; break; }
                txph[p] ^= 1;
                __syncthreads();
                if (warp == 0) {
                    Tensor ca = mkA(p);
                    Tensor cb = mkB(p);
                    Tensor fA = thr_mma.partition_fragment_A(ca);
                    Tensor fB = thr_mma.partition_fragment_B(cb);
                    tiled_mma.accumulate_ = (c == 0) ? UMMA::ScaleOut::Zero
                                                     : UMMA::ScaleOut::One;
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
            }
            // Refill: keep the producer kStages-1 ahead. Gate on mma_bar of the
            // chunk that last used this slot (per-slot phase), then produce.
            if (g_issued < total) {
                const int slot = (int)(g_issued % kStages);
                if (g_issued >= kStages) {
                    if (!wait_bar(sm_u(&mma_bar[slot]), mmaph[slot])) { ok = false; break; }
                    mmaph[slot] ^= 1;
                }
                produce(g_issued);
                ++g_issued;
            }
            ++g;
        }
        if (!ok) break;
        // Tile end: leader commits a fresh accumulator-done barrier (all MMAs of
        // this tile included), both CTAs wait it, then read TMEM. mma_bar is left
        // untouched (a later refill still owes its completion).
        if (leader && warp == 0 && threadIdx.x == 0)
            asm volatile(
                "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                    "r"(sm_u(&epi_bar)), "h"((uint16_t)0x3));
        if (!wait_bar(sm_u(&epi_bar), epi_phase)) { ok = false; break; }
        epi_phase ^= 1;

        // Epilogue: this CTA writes its own kMhalf-row half of the tile. Chunked
        // along N and staged through smem (v12's fix) so nothing spills to local
        // memory and the global store is coalesced/vectorized.
        const int crow0 = curm * kM + crank * kMhalf;
        const int gcol0 = curn * kN;
        constexpr int kEpiCols = 64;
        constexpr int kEpiRows = kMhalf;
        Elm *epi_smem = pool + kStages * kStHalfs;  // dedicated, beyond the ring
        for (int c0 = 0; c0 < kN; c0 += kEpiCols) {
            auto sEpi = make_tensor(make_smem_ptr(epi_smem),
                                    make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                make_stride(Int<kEpiCols>{}, _1{})));
            Tensor tCslab = make_tensor(tC.data() + c0,
                                        make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                    Stride<_65536, _1>{}));
            auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{}, tCslab);
            auto thr_t2r = tiled_t2r.get_slice(threadIdx.x);
            Tensor tTR_tAcc = thr_t2r.partition_S(tCslab);
            Tensor tTR_sEpi = thr_t2r.partition_D(sEpi);
            Tensor rAcc = make_tensor<float>(shape(tTR_sEpi));
            copy(tiled_t2r, tTR_tAcc, rAcc);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
            for (int i = 0; i < size(rAcc); ++i) tTR_sEpi(i) = (Elm)rAcc(i);
            __syncthreads();
            {
                const int r = threadIdx.x;
                const Elm *src = &sEpi(r, 0);
                Elm *dst = (Elm *)C + (size_t)(crow0 + r) * N + (gcol0 + c0);
                const uint4 *s4 = (const uint4 *)src;
                uint4 *d4 = (uint4 *)dst;
                #pragma unroll
                for (int v = 0; v < kEpiCols / 8; ++v) d4[v] = s4[v];
            }
            __syncthreads();
        }

        // Both CTAs must finish reading TMEM before the next tile's MMA (scale
        // Zero) overwrites it. Once per tile -- cheap.
        cluster_sync();
    }
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v13(const CUtensorMap,
                                                         const CUtensorMap,
                                                         __half *, int, int, int, int) {}
#endif
