// WIP / BROKEN -- DO NOT RUN. Three-stage ring-pipelined 256x256 tcgen05 GEMM.
// Status: DEADLOCKS the GPU (wedges the board; needs a reboot). The ring's
// slot-reuse mbarrier wait + cp.async wait_group accounting is wrong. Kept as a
// starting point; the verified, working kernel is gemm_tcgen05_256.cu (2-stage,
// 21.6 TF/s at 4096^3). Fix the sync before any GPU run.
//
// Original intent: the 2-stage 256-tile kernel is latency/stall-bound (165 GB/s
// of the 250 HBM ceiling, 1.5 TF/s/CTA of the 12.4 instruction ceiling), so a
// deeper prefetch ring should pay. The cp.async staging still overlaps the UMMA.
//
#include <cstdint>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

using namespace cute;

namespace {
// 256x256 output tile per CTA (vs 128x128), raising arithmetic intensity from
// 64 to 128 FLOP/byte -- the same intensity cuBLAS's s256x256x64 reaches, but
// WITHOUT a 2-CTA cluster: one CTA uses a M=128,N=256 cta_group::1 atom tiled
// 2x in M and 512 TMEM columns (two 128x256 fp32 accumulators). Predicted DRAM
// floor at 4096^3: ~4.3 ms => ~32 TF/s, ~2.2x the 128x128 kernel's 14.5.
constexpr int kM = 256, kN = 256, kBK = 64, kThreads = 128;
constexpr int kTileHalfs = kM * kBK;          // 16384 halfs per A stage (32 KiB)
constexpr int kTileBytes = kTileHalfs * 2;
constexpr int kTmemCols = 512;                // 2 x 256-col accumulators
using Elm = half_t;
// Atom stays M=128 (cta_group::1 limit); Tile<256,...> tiles it 2x in M.
using MmaAtom = SM100_MMA_F16BF16_SS<Elm, Elm, float, 128, kN, UMMA::Major::K,
                                     UMMA::Major::MN>;
__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
// cute::gemm's SM100 atom self-elects ONE LANE PER WARP, so the issue loop must
// run in exactly one warp (N warps -> N MMAs and N barrier arrivals into a
// barrier init'd for 1 -> parity never flips; that hang wedged the board once).
// Bounded mbarrier wait: never spin forever (an unbounded spin is unkillable in
// D-state); bail after ~8 s so a wrong descriptor cannot wedge the GPU.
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
} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_256s3(const __half *__restrict__ A,
                           const __half *__restrict__ B, __half *__restrict__ C,
                           int M, int N, int K, int GM, int GN) {
    extern __shared__ char smem_raw[];
    // The SW128 swizzle atom repeats every 1024 B, so align the pool to 1024 B
    // (well past the 128 B the descriptor needs) and give each 16 KiB stage a
    // 1024 B-aligned base. Request kSmemBytes = 4*16 KiB + 1024 slack.
    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    // STAGES-deep ring of A and B 32 KiB tiles (STAGES=3 -> 6*32 KiB = 192 KiB,
    // under the 232 KiB opt-in). More stages let the cp.async run further ahead
    // of the UMMA, which matters now the kernel is latency-bound (~165 GB/s of
    // the 250 HBM ceiling, 1.5 TF/s/CTA of the 12.4 instruction ceiling).
    Elm *sA[3] = {pool + 0 * kTileHalfs, pool + 1 * kTileHalfs,
                  pool + 2 * kTileHalfs};
    Elm *sB[3] = {pool + 3 * kTileHalfs, pool + 4 * kTileHalfs,
                  pool + 5 * kTileHalfs};
    constexpr int kStages = 3;

    const int warp = threadIdx.x >> 5;

    // Build an A or B smem tensor from a raw stage pointer. The layout and
    // atom match the verified single-stage kernel exactly; only the base
    // pointer varies by stage. Constructing fresh (rather than selecting a
    // pre-built tensor with a runtime ternary) keeps the smem-pointer swizzle
    // flag intact -- a ternary-selected tensor produced a bad descriptor and
    // faulted the engine on the degenerate single-chunk case.
    auto mkA = [&](int st) {
        return make_tensor(make_smem_ptr(sA[st]),
                           tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                         Shape<Int<kM>, Int<kBK>>{}));
    };
    auto mkB = [&](int st) {
        return make_tensor(make_smem_ptr(sB[st]),
                           tile_to_shape(UMMA::Layout_MN_SW128_Atom<Elm>{},
                                         Shape<Int<kN>, Int<kBK>>{}));
    };
    const int tile_m0 = blockIdx.y, tile_n0 = blockIdx.x;
    // L2-aware 2D rasterization. At the 256x256 tile a 4x4 group's A+B working
    // set is 4*256*K*2 + 4*256*K*2 = 16 MB at K=4096, which fits the 24 MB L2,
    // so a group shares its A rows / B cols in L2 and cuts DRAM traffic ~4x.
    // (Useless at 128x128 where the group working set blew past L2.) Exact
    // bijection; the host guarantees gridM%GM==0 == gridN%GN==0.
    int tile_m = tile_m0, tile_n = tile_n0;
    if (GM > 0 && GN > 0) {
        const int gridM = gridDim.y, gridN = gridDim.x;
        int lin = blockIdx.y * gridN + blockIdx.x;
        int per = GM * GN, gid = lin / per, rem = lin % per, ng = gridN / GN;
        tile_m = (gid / ng) * GM + rem / GN;
        tile_n = (gid % ng) * GN + rem % GN;
    }
    const int a_row0 = tile_m * kM, b_col0 = tile_n * kN;

    // One mbarrier PER STAGE, not one shared. The UMMA is async: with a single
    // barrier, commits for two different chunks can both land before either is
    // waited, advancing the phase by 2 (same parity) so a later try_wait.parity
    // can never match -> the drain spins and wedges the board. With a barrier
    // per slot, each slot's commit and wait strictly alternate (a slot is only
    // refilled after its own previous MMA is confirmed done), so no barrier ever
    // has more than one outstanding arrival and parity stays exact.
    __shared__ __align__(8) uint64_t mma_bar[kStages];
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int s = 0; s < kStages; ++s)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[s])));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    uint32_t mma_phase[kStages] = {0, 0, 0};
    bool slot_commit[kStages] = {false, false, false};
    __shared__ __align__(8) uint32_t tmem_sh[1];
    if (warp == 0)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(kTmemCols) : "memory");
    __syncthreads();
    const uint32_t tmem_acc = tmem_sh[0];

    TiledMMA tiled_mma = make_tiled_mma(
        MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_256, _256, _64>{});
    auto thr_mma = tiled_mma.get_slice(threadIdx.x);
    Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kN>>{});
    tC.data() = tmem_acc;

    // Issue the cp.async for one BK chunk into the given stage tensors. All
    // indexing goes through the CUTE tensors so the swizzle is authoritative.
    auto stage = [&](int k0, auto const &a, auto const &b) {
        const int per = kM * kBK / kThreads; // 64 halfs / thread (A)
        for (int i = 0; i < per; i += 8) {
            int idx = threadIdx.x * per + i, r = idx / kBK, c = idx % kBK;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&a(r, c))),
                         "l"(A + (size_t)(a_row0 + r) * K + (k0 + c)));
        }
        const int per2 = kBK * kN / kThreads;
        for (int i = 0; i < per2; i += 8) {
            int idx = threadIdx.x * per2 + i, kk = idx / kN, n = idx % kN;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&b(n, kk))),
                         "l"(B + (size_t)(k0 + kk) * N + (b_col0 + n)));
        }
    };

    const int nchunks = (K + kBK - 1) / kBK;
    // Prologue: pre-load chunks 0 .. kStages-2 into slots 0..kStages-2, one
    // cp.async group each.
    int pro = nchunks < kStages - 1 ? nchunks : kStages - 1;
    for (int c = 0; c < pro; ++c) {
        stage(c * kBK, mkA(c % kStages), mkB(c % kStages));
        asm volatile("cp.async.commit_group;\n");
    }
    int inflight = pro; // cp.async groups committed but not yet waited on

    bool first = true;
    bool ok = true;
    for (int c = 0; c < nchunks && ok; ++c) {
        const int cur = c % kStages;
        // Wait until chunk c's group has landed (cp.async.wait_group needs an
        // immediate, and inflight <= kStages-1 = 2 here).
        switch (inflight > 0 ? inflight - 1 : 0) {
        case 0: asm volatile("cp.async.wait_group 0;\n"); break;
        case 1: asm volatile("cp.async.wait_group 1;\n"); break;
        default: asm volatile("cp.async.wait_group 2;\n"); break;
        }
        if (inflight > 0) inflight--;
        __syncthreads(); // slot cur fully visible to all threads

        // ---- UMMA over chunk c, committed to THIS slot's barrier (one warp) ----
        if (warp == 0) {
            Tensor ca = mkA(cur);
            Tensor cb = mkB(cur);
            Tensor fA = thr_mma.partition_fragment_A(ca);
            Tensor fB = thr_mma.partition_fragment_B(cb);
            tiled_mma.accumulate_ =
                first ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
            int nk = size<2>(fA);
            for (int kb = 0; kb < nk; ++kb) {
                cute::gemm(tiled_mma, fA(_, _, kb), fB(_, _, kb), tC);
                tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
            first = false;
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if (threadIdx.x == 0)
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one."
                             "shared::cluster.b64 [%0];\n" ::"r"(sm_u(&mma_bar[cur])));
        }
        slot_commit[cur] = true;

        // Refill the slot of chunk c-1 (slot (c-1)%S) with chunk c+kStages-1,
        // but only after chunk c-1's MMA (which read that slot) is done. Its
        // barrier is mma_bar[(c-1)%S]; wait then reuse. This is the only place a
        // slot is overwritten, and it always follows a confirmed MMA on the same
        // barrier -> commit/wait strictly alternate per barrier.
        if (c + kStages - 1 < nchunks) {
            int prev = (c - 1 + kStages) % kStages; // slot of chunk c-1 (only if c>=1)
            if (c >= 1 && slot_commit[prev]) {
                if (!wait_bar(sm_u(&mma_bar[prev]), mma_phase[prev])) { ok = false; break; }
                mma_phase[prev] ^= 1;
                slot_commit[prev] = false;
            }
            int fill = (c + kStages - 1) % kStages;
            stage((c + kStages - 1) * kBK, mkA(fill), mkB(fill));
            asm volatile("cp.async.commit_group;\n");
            inflight++;
        }
    }
    // Drain: wait every slot's final MMA so the epilogue sees the full
    // accumulation. Per-barrier, so exact.
    for (int s = 0; s < kStages && ok; ++s) {
        if (slot_commit[s] && !wait_bar(sm_u(&mma_bar[s]), mma_phase[s])) ok = false;
    }
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;

    // ---- read TMEM back: tmem -> registers -> global C ----
    // Tile<256,256,64> over an M=128 atom yields tC ((128,256),2,1): two MMA
    // tiles in M, each a 128x256 accumulator. The 2nd M-tile lives at TMEM
    // column offset +256 (tC's tile stride is 256). Build each tile's tensor
    // explicitly -- tC(_,mi,0) collapses to rank-1 and partition_S rejects it,
    // while tensor<0>(tC) only covers mi==0. C's row pitch is N, not kN.
    const int mTiles = kM / 128;
    for (int mi = 0; mi < mTiles; ++mi) {
        Tensor tCmi = make_tensor(tC.data() + mi * 256,
                                  make_layout(Shape<_128, Int<kN>>{},
                                              Stride<_65536, _1>{}));
        auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tCmi);
        auto thr_t2r = tiled_t2r.get_slice(threadIdx.x);
        Tensor gC = make_tensor(
            make_gmem_ptr((Elm *)C + (size_t)(a_row0 + mi * 128) * N + b_col0),
            make_layout(Shape<_128, Int<kN>>{}, make_stride(N, _1{})));
        Tensor tTR_tAcc = thr_t2r.partition_S(tCmi);
        Tensor tTR_gC = thr_t2r.partition_D(gC);
        Tensor rAcc = make_tensor<float>(shape(tTR_gC));
        copy(tiled_t2r, tTR_tAcc, rAcc);
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
        for (int i = 0; i < size(rAcc); ++i) tTR_gC(i) = (Elm)rAcc(i);
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_256s3(const __half *,
                                                      const __half *, __half *,
                                                      int, int, int, int, int) {}
#endif
