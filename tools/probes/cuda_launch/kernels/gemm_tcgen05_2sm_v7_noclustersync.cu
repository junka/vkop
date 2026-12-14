// v7 = v5 with the per-chunk cluster_sync REMOVED and replaced by CUTLASS's
// doubled-tx-bytes full barrier. v6's clock64 decomposition measured the stall
// per chunk as: tx-arrival 0.10us, syncthreads+cluster_sync 0.55us, MMA 0.20us,
// refill 0.30us -- so the bare barrier.cluster round-trip is the single biggest
// cost (48%). CUTLASS never does a standalone cluster barrier: it arms the
// leader's per-stage full barrier with the tx-byte count of BOTH CTAs' halves
// (TmaTransactionBytes = size(AtomThrShapeMNK) * ... = 2x here), so ONE wait on
// the leader's full barrier already implies the peer's half landed.
//
// *** WARNING: THIS VERSION WEDGES THE BOARD (D-state, needs a reboot). ***
// The scheme below (leader mapa-waits the peer's tx_bar) is not equivalent to
// CUTLASS's -- the per-CTA arm/produce and the leader-only consume have no
// cross-CTA ordering, so the leader can wait a peer tx_bar whose arm/phase is
// off, hanging forever. Kept only as the record of that attempt; the correct
// version must reuse cutlass::PipelineTmaUmmaAsync's full/empty pair rather than
// hand-roll it. DO NOT RUN.

// Minimal change from v5: same synchronous loop, but
//   * both CTAs issue their A+B half as cp.async.bulk.tensor .multicast to the
//     LEADER's full_bar[p] (mapa'ed),
//   * leader arms full_bar[p] with kBothBytes and waits it (implies peer landed),
//   * the per-chunk cluster_sync() is gone,
//   * refill still gates on mma_bar[p] (MMA-done, multicast to both CTAs).
//
// SAFETY: barrier-topology mistakes wedge the board. Test small (K<=1024) first.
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
constexpr int kBothBytes = kStBytes * 2;  // both CTAs = 64 KiB (doubled tx)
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
__device__ __forceinline__ void tma2d(void *dst, const void *tm, int x, int y,
                                      uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
        ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
            "r"(sm_u(dst)), "l"(tm), "r"(x), "r"(y), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::
                     "r"(bar), "r"(bytes));
}
// Leader's full_bar[p] address as seen from this CTA (mapa rank 0).
__device__ __forceinline__ uint32_t peer_addr(uint32_t local, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
    return r;
}
} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v7(const __grid_constant__ CUtensorMap ta,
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

    __shared__ __align__(8) uint64_t tx_bar[kStages];   // local: this CTA's half landed
    __shared__ __align__(8) uint64_t mma_bar[kStages];
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&tx_bar[p])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();  // one-time init visibility only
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

    // The PEER CTA's tx_bar[p] address (mapa), for the leader to wait on.
    const uint32_t peer_tx0 = peer_addr(sm_u(&tx_bar[0]), crank ^ 1u);
    constexpr uint32_t kBarStride = sizeof(uint64_t);
    auto peer_tx = [&](int p) { return peer_tx0 + p * kBarStride; };

    // Each CTA stages its own half into its OWN tx_bar[p] (no cross-CTA arming
    // race: arm and produce are same-CTA, exactly as in v5).
    auto produce = [&](int k0, int p) {
        if (threadIdx.x == 0) {
            const uint32_t bar = sm_u(&tx_bar[p]);
            mb_expect(bar, (uint32_t)kStBytes);
            tma2d(sA(p), &ta, k0, a_row0, bar);
            tma2d(sB(p), &tb, k0, b_col0, bar);
        }
    };

    const int nchunks = (K + kBK - 1) / kBK;
    const int prime = kStages - 1 < nchunks ? kStages - 1 : nchunks;
    for (int j = 0; j < prime; ++j) produce(j * kBK, j);
    int issued = prime;

    // Phase for stage p on use u is u&1. The consumer (leader) waits full_bar[p]
    // at phase (c/kStages)&1; refill gates mma_bar[p] the same way.
    uint32_t mmaphase[kStages];
    for (int p = 0; p < kStages; ++p) mmaphase[p] = 0;
    bool first = true, ok = true;
    for (int c = 0; c < nchunks && ok; ++c) {
        const int p = c % kStages;
        const uint32_t fu = (uint32_t)((c / kStages) & 1);
        // EVERY CTA waits its own half (cta-local tx_bar). The leader additionally
        // waits the PEER's tx_bar, so "both halves landed" replaces cluster_sync.
        if (threadIdx.x == 0) {
            if (!wait_bar(sm_u(&tx_bar[p]), fu)) ok = false;
        }
        __syncthreads();
        if (!ok) break;
        if (leader) {
            if (threadIdx.x == 0) {
                if (!wait_bar(peer_tx(p), fu)) ok = false;
            }
            __syncthreads();
            if (!ok) break;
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
        // Refill: both CTAs stage chunk `issued` into slot issued%kStages, gated
        // on mma_bar[slot] (that slot's MMA done, multicast to both CTAs).
        if (issued < nchunks) {
            const int slot = issued % kStages;
            const int prevchunk = issued - kStages;
            if (prevchunk >= 0) {
                if (threadIdx.x == 0) {
                    if (!wait_bar(sm_u(&mma_bar[slot]), mmaphase[slot])) ok = false;
                }
                __syncthreads();
                if (!ok) break;
                mmaphase[slot] ^= 1;
            }
            produce(issued * kBK, slot);
            ++issued;
        }
    }
    if (ok) {
        const int lastp = (nchunks - 1) % kStages;
        if (threadIdx.x == 0) {
            if (!wait_bar(sm_u(&mma_bar[lastp]), mmaphase[lastp])) ok = false;
        }
    }
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;

    const int crow0 = tile_m * kM + crank * kMhalf;
    const int gcol0 = tile_n * kN;
    Tensor gC = make_tensor(
        make_gmem_ptr((Elm *)C + (size_t)crow0 * N + gcol0),
        make_layout(Shape<Int<kMhalf>, Int<kN>>{}, make_stride(N, _1{})));
    Tensor tCslab = make_tensor(tC.data(),
                                make_layout(Shape<Int<kMhalf>, Int<kN>>{},
                                            Stride<_65536, _1>{}));
    auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tCslab);
    auto thr_t2r = tiled_t2r.get_slice(threadIdx.x);
    Tensor tTR_tAcc = thr_t2r.partition_S(tCslab);
    Tensor tTR_gC = thr_t2r.partition_D(gC);
    Tensor rAcc = make_tensor<float>(shape(tTR_gC));
    copy(tiled_t2r, tTR_tAcc, rAcc);
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    for (int i = 0; i < size(rAcc); ++i) tTR_gC(i) = (Elm)rAcc(i);

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v7(const CUtensorMap,
                                                        const CUtensorMap,
                                                        __half *, int, int, int, int) {}
#endif
