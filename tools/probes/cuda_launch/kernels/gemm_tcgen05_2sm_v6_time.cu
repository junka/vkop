// v5 = TMA + tcgen05 (2SM cluster). Identical to v3 EXCEPT the operand staging:
// instead of 2048 cp.async LDGSTS per chunk (issued by all 128 threads, tracked
// by cp.async groups), each CTA's thread 0 issues TWO cp.async.bulk.tensor
// instructions (A-half + B-half) whose completion is tracked by an mbarrier's
// hardware tx-byte count. This is the apples-to-apples answer to "does TMA move
// the hand-written tcgen05 kernel's ceiling above the cp.async one?", holding
// tile / cluster / MMA / epilogue fixed.
//
// v4's clock64 decomposition showed the cp.async path pays ~1.33 us/chunk
// (0.78 arrival+sync + 0.55 refill-issue) against a 0.18 us async MMA issue, so
// this swap is exactly the right lever to test.
//
// Layout: SWIZZLE_NONE + INTER (no-swizzle) UMMA smem atoms -- the descriptor
// recipe already proven on Thor (core/CudaBridge.cpp tma_encode, kernels/
// gemm_tma.cu). No-swizzle costs some MMA smem bank-conflict throughput but is
// the low-risk correct-first baseline; adding SW128 is a follow-up.
//
// A [M][K] row-major (K fast); B [K][N] row-major (N fast), matching v3's
// addressing. Each CTA stages its own cluster half: A rows [a_row0..], B cols
// [b_col0..]. One tx-barrier per stage; the proven per-chunk cluster_sync keeps
// the leader from issuing before the peer's TMA half lands.
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

using namespace cute;

namespace {
constexpr int kM = 256, kN = 256, kBK = 64, kThreads = 128;
constexpr int kMhalf = kM / 2, kNhalf = kN / 2;
constexpr int kAPer = kMhalf * kBK;   // 8192 halfs = 16 KiB per A stage
constexpr int kBPer = kNhalf * kBK;   // 8192 halfs = 16 KiB per B stage
constexpr int kStHalfs = kAPer + kBPer;
constexpr int kStBytes = kStHalfs * 2; // 32 KiB per stage
constexpr int kTmemCols = kN;
#ifndef NSTAGES
#define NSTAGES 3
#endif
constexpr int kStages = NSTAGES;
using Elm = half_t;
// TN layout: A major K ([M][K], K fast), B major K ([N][K], K fast). Both operands
// are then the SAME K-major SW128 atom tiled shape, so a single contiguous TMA
// box reproduces each. (B as MN-major interleaves its two 64-wide N-atoms every
// 1024 B, which one box cannot write -- that was the bad=196 bug.)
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
// TMA 2D bulk copy (shared::cluster, mbarrier tx-bytes completion).
__device__ __forceinline__ void tma2d(void *dst, const void *tm, int x, int y,
                                      uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
        ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
            "r"(sm_u(dst)), "l"(tm), "r"(x), "r"(y), "r"(bar)
        : "memory");
}
// mbarrier: set the expected tx-byte count for the next load(s) (count 1 arrival).
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::
                     "r"(bar), "r"(bytes));
}
} // namespace

__device__ unsigned long long vkop_v6t_timing[8];
extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v6t(const __grid_constant__ CUtensorMap ta,
                             const __grid_constant__ CUtensorMap tb,
                             __half *__restrict__ C, int M, int N, int K,
                             int l2swiz) {
    unsigned long long tmA = 0, tmB = 0, tmC = 0, tmD = 0;
    extern __shared__ char smem_raw[];
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    const bool leader = (crank == 0);
    const bool timer = (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
                        threadIdx.x == 0 && crank == 0);

    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    auto sA = [&](int p) { return pool + p * kStHalfs; };
    auto sB = [&](int p) { return pool + p * kStHalfs + kAPer; };

    int tile_m = blockIdx.z, tile_n = blockIdx.y;
    // L2 rasterization. l2swiz encodes a 2D super-group G x G (G = (l2swiz>>8)&0xFF
    // in the high byte is unused; here l2swiz is G directly, 0 = row-major). A
    // super-group is a GxG block of output tiles visited contiguously, so its A
    // rows (G*256) and B cols (G*256) stay resident in L2 across the G*G tiles.
    // This is the classic CUTLASS "super-group" order, stronger than a 1-D band.
    if (l2swiz > 0) {
        const uint gN = gridDim.y, gM = gridDim.z, G = (uint)l2swiz;
        if (gN > G || gM > G) {
            // linear cluster id over (m,n)
            const uint lin = blockIdx.z * gN + blockIdx.y;
            const uint tilesPerGrp = G * G;
            const uint grp = lin / tilesPerGrp;
            const uint inGrp = lin % tilesPerGrp;
            // grid of groups
            const uint groupsN = (gN + G - 1) / G, groupsM = (gM + G - 1) / G;
            const uint gm = grp / groupsN, gn = grp % groupsN;
            const uint lm = inGrp / G, ln = inGrp % G;
            tile_m = (int)(gm * G + lm);
            tile_n = (int)(gn * G + ln);
        }
    }

    const int warp = threadIdx.x >> 5;
    const int a_row0 = tile_m * kM + crank * kMhalf;
    const int b_col0 = tile_n * kN + crank * kNhalf;

    // Both A and B use the K-major SW128 atom (TN layout); each is one box.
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

    __shared__ __align__(8) uint64_t mma_bar[kStages];
    __shared__ __align__(8) uint64_t tx_bar[kStages];
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&tx_bar[p])));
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

    // TMA staging: thread 0 issues the CTA's A-half and B-half into stage p.
    // Both are K-major [half][K] tiles, so each is ONE box {fast=K:64, slow:128}.
    // A global: (fast=K k0, slow=M a_row0).  B global: (fast=K k0, slow=N b_col0).
    auto stage = [&](int k0, int p) {
        if (threadIdx.x == 0) {
            const uint32_t bar = sm_u(&tx_bar[p]);
            mb_expect(bar, (uint32_t)kStBytes);
            tma2d(sA(p), &ta, k0, a_row0, bar);
            tma2d(sB(p), &tb, k0, b_col0, bar);
        }
    };

    const int nchunks = (K + kBK - 1) / kBK;
    // Prime kStages-1 chunks.
    const int prime = kStages - 1 < nchunks ? kStages - 1 : nchunks;
    for (int j = 0; j < prime; ++j) stage(j * kBK, j);
    int issued = prime;

    uint32_t txphase[kStages], mmaphase[kStages];
    for (int p = 0; p < kStages; ++p) { txphase[p] = 0; mmaphase[p] = 0; }
    bool first = true, ok = true;
    for (int c = 0; c < nchunks && ok; ++c) {
        const int p = c % kStages;
        unsigned long long t0 = timer ? clock64() : 0;
        // Chunk c's TMA data must have landed (hardware tx-byte count).
        if (!wait_bar(sm_u(&tx_bar[p]), txphase[p])) { ok = false; break; }
        txphase[p] ^= 1;
        unsigned long long t1 = timer ? clock64() : 0;
        if (timer) tmA += t1 - t0;  // tx-arrival wait (producer warp could hide)
        __syncthreads();
        cluster_sync(); // peer's half of chunk c in smem
        unsigned long long t2 = timer ? clock64() : 0;
        if (timer) tmB += t2 - t1;  // syncthreads + cluster_sync

        if (leader && warp == 0) {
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
        unsigned long long t3 = timer ? clock64() : 0;
        if (timer) tmC += t3 - t2;  // MMA issue

        // Refill: stage chunk `issued` into slot issued%kStages, whose buffer was
        // last consumed by chunk issued-kStages; that MMA must be done first.
        if (issued < nchunks) {
            const int slot = issued % kStages;
            const int prevchunk = issued - kStages;
            if (prevchunk >= 0) {
                if (!wait_bar(sm_u(&mma_bar[slot]), mmaphase[slot])) { ok = false; break; }
                mmaphase[slot] ^= 1;
            }
            stage(issued * kBK, slot);
            ++issued;
        }
        unsigned long long t4 = timer ? clock64() : 0;
        if (timer) tmD += t4 - t3;  // MMA-done-wait + refill TMA issue
    }
    if (ok) {
        const int lastp = (nchunks - 1) % kStages;
        if (!wait_bar(sm_u(&mma_bar[lastp]), mmaphase[lastp])) ok = false;
    }
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;
    if (timer) {
        vkop_v6t_timing[0] = tmA;                          // tx-arrival wait
        vkop_v6t_timing[1] = tmB;                          // syncthreads+cluster_sync
        vkop_v6t_timing[2] = tmC;                          // MMA issue
        vkop_v6t_timing[3] = tmD;                          // mma-wait + refill TMA
        vkop_v6t_timing[4] = (unsigned long long)nchunks;  // chunk count
    }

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
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v5(const CUtensorMap,
                                                        const CUtensorMap,
                                                        __half *, int, int, int, int) {}
#endif
