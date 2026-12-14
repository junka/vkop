// v22 = v20 (producer warp) + PERSISTENT + double-buffered TMEM accumulator so
// the epilogue of tile t overlaps the mainloop of tile t+1.
//
// Why: v21 (no-epi) runs 111.3 TF/s at 4096^3 G=2 but v20 (full) is 97.9 -> the
// epilogue is still ~12% exposed because in a non-persistent kernel it runs
// after the mainloop with nothing to overlap. Persistent + 2 TMEM stages + a
// dedicated epilogue warpgroup hides it (only the final tile's epilogue shows).
//
// Thread layout (192 = 6 warps):
//   warp 0        : MMA issuer (LEADER CTA only; peer warp 0 idles)
//   warp 1        : TMA producer (BOTH CTAs)
//   warps 2..5    : epilogue, 128 threads (BOTH CTAs), epi_tid = tid-64 in [0,128)
//
// Tile assignment: PERSISTENT, cluster cid handles a CONTIGUOUS chunk of the
// G-swizzled linear tile order (NOT round-robin -- v13 round-robin destroyed
// swizzle locality and regressed). Contiguous chunks keep the GxG reuse within
// a cluster's run.
//
// Accumulator pipeline (2 stages, TMEM cols 0-255 and 256-511):
//   * acc_ready[s] : leader commits (tcgen05.commit multicast 0x3) after tile t's
//     last MMA; both CTAs' epilogue wait their own copy, then drain TMEM stage s.
//   * acc_free[s]  : each CTA's epilogue arrives on the LEADER's copy (mapa,
//     arrive_count=2) when its half of stage s is drained; leader's MMA waits it
//     before reusing stage s for tile t+2.
//   * mainloop full_bar/mma_bar carry their per-slot phase across the whole
//     global chunk stream (producer stays kStages-1 ahead, may cross tiles).
//
// Epilogue-internal sync uses named barrier 1 (128 threads) -- NOT __syncthreads,
// which would deadlock against the concurrently-running producer/MMA warps.
//
// WEDGE POST-MORTEM (2026-12-14): the first v22 run left the board wedged (D-state
// processes, needed `smtool machinerestart`). Two mechanical defects, both now
// fixed:
//   1. SMEM OVERFLOW. v22's epilogue runs CONCURRENTLY with the producer filling
//      the stage ring, so it cannot alias the ring like v20 does -- it must live
//      AFTER it. But the run passed only 132096 B while S=4's ring alone is
//      131072 B, so the 64 KiB epilogue buffer (65536 B starting at kStages*32K)
//      was entirely out of bounds -> OOB smem writes -> fault/hang. The launch
//      smem MUST be  kStages*32768 + 65536 + 2048 (see smem_for below).
//   2. THREAD COUNT. The epilogue is warps 4-7 (warpgroup-aligned 128 for the
//      TMEM datapath) and `bar.sync 1,128` needs all of them; the wedge run used
//      192 threads, so warps 6-7 did not exist and that barrier could never
//      complete. Hard-required 256 threads, bailed out otherwise.
//   3. The "bounded" wait was 8000 x 1 ms = 2.2 h, indistinguishable from a wedge;
//      now 400 x 1 ms = 0.4 s so a logic bug fails out fast instead of pinning the
//      GPU.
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
constexpr int kM = 256, kN = 256, kBK = 64, kThreads = 256;
constexpr int kMhalf = kM / 2, kNhalf = kN / 2;
constexpr int kAPer = kMhalf * kBK;
constexpr int kBPer = kNhalf * kBK;
constexpr int kStHalfs = kAPer + kBPer;
constexpr int kStBytes = kStHalfs * 2;
constexpr int kBothBytes = kStBytes * 2;
constexpr int kTmemCols = kN;          // per accumulator stage
constexpr int kAccStage = 2;           // 2 accumulator stages (2*256 = 512 = full TMEM)
#ifndef NSTAGES
#define NSTAGES 4
#endif
constexpr int kStages = NSTAGES;
constexpr int kEpiBytes = kMhalf * kN * 2;          // 128*256 fp16 = 64 KiB
// Required dynamic smem: stage ring + epilogue buffer + 1 KiB alignment slack.
constexpr int kSmemFor = kStages * kStBytes + kEpiBytes + 2048;
using Elm = half_t;
using MmaAtom = SM100_MMA_F16BF16_2x1SM_SS<Elm, Elm, float, kM, kN,
                                           UMMA::Major::K, UMMA::Major::K>;
__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ bool wait_bar(uint32_t addr, uint32_t phase) {
    // SAFETY: a genuinely-missing signal must FAIL OUT in well under a second,
    // not spin in D-state for hours (8000 x 1 ms = 2.2 h looked like a board
    // wedge and needed a machine restart to clear). 400 x 1 ms = 0.4 s max, then
    // fail_flag is set and the kernel converges + returns an error.
    for (int it = 0; it < 400; ++it) {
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
// Arrive on a barrier living in the leader CTA (rank 0) from either CTA.
__device__ __forceinline__ void mb_arrive_cluster(uint32_t local_bar, uint32_t bytes_unused) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local_bar), "r"(0u));
    (void)bytes_unused;
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(r) : "memory");
}
// 128-thread named barrier (the epilogue warpgroup), independent of __syncthreads.
__device__ __forceinline__ void bar_epi() {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
}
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
vkop_tcgen05_gemm_f16_2sm_v22(const __grid_constant__ CUtensorMap ta,
                              const __grid_constant__ CUtensorMap tb,
                              __half *__restrict__ C, int M, int N, int K,
                              int l2swiz) {
    // HARD CONTRACT: the epilogue is warps 4-7 (a warpgroup-aligned 128 for the
    // TMEM datapath) and bar.sync 1,128 needs them all resident. Launching with
    // <256 threads means those warps do not exist and the named barrier can never
    // complete -> permanent hang. Bail immediately instead.
    if (blockDim.x < kThreads) {
        if ((threadIdx.x & 31) == 0 && blockIdx.x == 0)
            printf("v22 ERROR: needs %d threads, got %d\n", kThreads, (int)blockDim.x);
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
    Elm *epi_smem = pool + kStages * kStHalfs;   // after the ring

    const int gN = N / kN, gM = M / kM, ntiles = gN * gM;
    const int nclusters = gridDim.x / 2;
    const int cid = blockIdx.x / 2;
    const int G = l2swiz;
    // Tile assignment. Round-robin over the SWIZZLED linear order, NOT contiguous
    // chunks: contiguous gave cluster cid tiles [cid*nt/7, (cid+1)*nt/7), so the 7
    // concurrently-live clusters were ~37 tiles apart and shared NO A/B in L2
    // (measured 34 TF/s = exactly 1 GiB traffic / 243 GB/s). Round-robin puts the
    // live set on swizzled-linear tiles {0..6} = one GxG super-group, i.e. spatially
    // adjacent -> the same inter-cluster L2 reuse the non-persistent grid gets.
    // (This is NOT v13's mistake: v13 round-robined the RAW index, destroying the
    // swizzle; here the swizzle is applied inside tile_xy AFTER the assignment.)
    const int tile_step = nclusters;
    const int base = cid;
    const int tiles_here = (ntiles - cid + nclusters - 1) / nclusters;
    const int endt = base + tiles_here * nclusters;

    const int warp = threadIdx.x >> 5;
    const int nchunks = (K + kBK - 1) / kBK;
    const long total = (long)tiles_here * nchunks;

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

    __shared__ __align__(8) uint64_t full_bar[kStages];
    __shared__ __align__(8) uint64_t mma_bar[kStages];
    __shared__ __align__(8) uint64_t acc_ready[kAccStage];
    __shared__ __align__(8) uint64_t acc_free[kAccStage];
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&full_bar[p])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
        }
        for (int s = 0; s < kAccStage; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&acc_ready[s])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;\n" ::"r"(sm_u(&acc_free[s])));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    __syncthreads();

    __shared__ __align__(8) uint32_t tmem_sh[1];
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(kTmemCols * kAccStage) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n" ::: "memory");
    }
    __syncthreads();
    const uint32_t tmem_base = tmem_sh[0];

    TiledMMA tiled_mma = make_tiled_mma(
        MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_256, _256, _64>{});
    auto thr_mma = tiled_mma.get_slice(crank);

    auto produce = [&](long gi, int ar, int bc) {
        if ((threadIdx.x & 31) == 0) {
            const int slot = (int)(gi % kStages);
            const int c = (int)(gi % nchunks);
            const uint32_t bar = sm_u(&full_bar[slot]);
            if (leader) mb_expect(bar, (uint32_t)kBothBytes);
            tma2d_2sm(sA(slot), &ta, c * kBK, ar, bar);
            tma2d_2sm(sB(slot), &tb, c * kBK, bc, bar);
        }
    };

    if (warp == 2) {
        // PRODUCER (both CTAs): feed all chunks of all this cluster's tiles.
        uint32_t mmaph[kStages];
        for (int p = 0; p < kStages; ++p) mmaph[p] = 0;
        for (long g = 0; g < total; ++g) {
            const int slot = (int)(g % kStages);
            if (g >= kStages) {
                if (!wait_bar(sm_u(&mma_bar[slot]), mmaph[slot])) { fail_flag = 1; return; }
                mmaph[slot] ^= 1;
            }
            const int tl = (int)(g / nchunks);
            const int c = (int)(g % nchunks);
            int tm, tn;
            tile_xy(base + tl * tile_step, gN, gM, G, tm, tn);
            produce(g, tm * kM + crank * kMhalf, tn * kN + crank * kNhalf);
        }
    } else if (warp == 0 && leader) {
        // MMA (leader): per tile, K-loop into TMEM stage s=t&1, commit acc_ready[s].
        uint32_t txph[kStages];
        for (int p = 0; p < kStages; ++p) txph[p] = 0;
        uint32_t free_ph[kAccStage] = {0, 0};
        long g = 0;
        for (int tl = 0; tl < tiles_here && !fail_flag; ++tl) {
            const int s = tl & 1;
            const uint32_t tbase = tmem_base + s * kTmemCols;
            Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kN>>{});
            tC.data() = tbase;
            if (tl >= kAccStage) {
                if (!wait_bar(sm_u(&acc_free[s]), free_ph[s])) { fail_flag = 1; break; }
                free_ph[s] ^= 1;
            }
            bool first = true;
            for (int c = 0; c < nchunks; ++c, ++g) {
                const int p = (int)(g % kStages);
                const uint32_t fu = txph[p];
                if (!wait_bar(sm_u(&full_bar[p]), fu)) { fail_flag = 1; break; }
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
            // Tile done: signal both CTAs' epilogue that accumulator stage s is ready.
            if (threadIdx.x == 0)
                asm volatile(
                    "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                    "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                        "r"(sm_u(&acc_ready[s])), "h"((uint16_t)0x3));
        }
    } else if (warp >= 4) {
        // EPILOGUE (both CTAs). MUST be a warpgroup-aligned 128 (warps 4-7):
        // the TMEM load's datapath is warp%4, so the group must start at a
        // multiple of 4. epi_tid 0..127 maps to physical warps 4..7 (%4=0..3).
        const int epi_tid = threadIdx.x - 128;
        uint32_t ready_ph[kAccStage] = {0, 0};
        constexpr int kEpiCols = 64;
        constexpr int kEpiRows = kMhalf;
        constexpr int kEpiNChunk = kN / kEpiCols;
        const int lane = threadIdx.x & 31;
        const int ewid = (threadIdx.x - 128) >> 5;   // 0..3
        for (int tl = 0; tl < tiles_here && !fail_flag; ++tl) {
            const int s = tl & 1;
            if (!wait_bar(sm_u(&acc_ready[s]), ready_ph[s])) { fail_flag = 1; break; }
            ready_ph[s] ^= 1;
            int curm, curn;
            tile_xy(base + tl * tile_step, gN, gM, G, curm, curn);
            const uint32_t tbase = tmem_base + s * kTmemCols;
            const int crow0 = curm * kM + crank * kMhalf;
            const int gcol0 = curn * kN;
            // A tmem-engine tensor for this accumulator stage (same construction
            // the MMA branch uses), then slab it per N-chunk.
            Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kN>>{});
            tC.data() = tbase;
            // TMEM -> regs -> smem (all chunks), then one coalesced gmem pass.
            for (int ci = 0; ci < kEpiNChunk; ++ci) {
                const int c0 = ci * kEpiCols;
                auto sEpi = make_tensor(make_smem_ptr(epi_smem + c0),
                                        make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                    make_stride(Int<kN>{}, _1{})));
                Tensor tCslab = make_tensor(tC.data() + c0,
                                            make_layout(Shape<Int<kEpiRows>, Int<kEpiCols>>{},
                                                        Stride<_65536, _1>{}));
                auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, tCslab);
                auto thr_t2r = tiled_t2r.get_slice(epi_tid);
                Tensor tTR_tAcc = thr_t2r.partition_S(tCslab);
                Tensor tTR_sEpi = thr_t2r.partition_D(sEpi);
                Tensor rAcc = make_tensor<float>(shape(tTR_sEpi));
                copy(tiled_t2r, tTR_tAcc, rAcc);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                for (int i = 0; i < size(rAcc); ++i) tTR_sEpi(i) = (Elm)rAcc(i);
            }
            bar_epi();
            {
                auto sAll = make_tensor(make_smem_ptr(epi_smem),
                                        make_layout(Shape<Int<kEpiRows>, Int<kN>>{},
                                                    make_stride(Int<kN>{}, _1{})));
                constexpr int kVecPerRow = kN / 8;
                for (int r = ewid; r < kEpiRows; r += 4) {
                    const uint4 *s4 = (const uint4 *)&sAll(r, 0);
                    uint4 *d4 = (uint4 *)((Elm *)C + (size_t)(crow0 + r) * N + gcol0);
                    #pragma unroll
                    for (int v = lane; v < kVecPerRow; v += 32) d4[v] = s4[v];
                }
            }
            bar_epi();
            // Signal stage s free: one arrival per CTA onto the LEADER's barrier.
            if (epi_tid == 0) mb_arrive_cluster(sm_u(&acc_free[s]), 0);
        }
    }
    // Converge all roles, then tear down.
    __syncthreads();
    if (fail_flag) return;
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_base), "r"(kTmemCols * kAccStage) : "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v22(const CUtensorMap,
                                                         const CUtensorMap,
                                                         __half *, int, int, int, int) {}
#endif
