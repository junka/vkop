// Two-stage software-pipelined tcgen05 fp16 GEMM -- experiment toward closing
// the gap the single-stage kernel (gemm_tcgen05.cu, gemm_tcgen05_bench) measured
// at ~12 TF/s vs cuBLAS 133. The isolated MMA microbench (microbench.cu) showed
// the tcgen05 INSTRUCTION alone reaches 173 TF/s on all 14 SMs, and HBM is
// 250 GB/s, so the single-stage kernel is neither compute- nor bandwidth-bound:
// it stalls because load and MMA are strictly serialized (no overlap). This
// kernel overlaps the cp.async of chunk c+1 with the UMMA of chunk c.
//
// Same 128x128 CTA tile, BK=64, as the verified single-stage kernel; every
// descriptor is the SAME type as that kernel (no runtime-sliced swizzled layout,
// which produced a bad smem descriptor and faulted the engine last attempt).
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
// 128x256 output tile per CTA -- the SAME shape the 256x256 kernel builds, but
// halved in M so it uses only 256 of the 512 TMEM columns. That lets TWO CTAs
// co-reside on one SM (smem 96 KiB with 2 stages, 2*96=192 < 233 KiB; TMEM
// 2*256 = 512 cols exactly). Two resident CTAs give the hardware two
// independent MMA streams to overlap, which the 256x256 tile (1 CTA/SM, all
// TMEM) cannot -- that is the mechanism the shipped mma.sync kernel uses to
// reach 31-36 TF/s. Intensity is 128 FLOP/B, same as 256x256.
constexpr int kM = 128, kN = 256, kBK = 64, kThreads = 128;
constexpr int kTileHalfs = kM * kBK;          // 8192 halfs per A stage (16 KiB)
constexpr int kTileBytes = kTileHalfs * 2;
constexpr int kTmemCols = 256;                // one 128x256 fp32 accumulator
using Elm = half_t;
// One M=128 atom fills the whole tile; Tile tiles it once in M.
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
vkop_tcgen05_gemm_f16_128x256(const __half *__restrict__ A,
                           const __half *__restrict__ B, __half *__restrict__ C,
                           int M, int N, int K, int GM, int GN) {
    extern __shared__ char smem_raw[];
    // The SW128 swizzle atom repeats every 1024 B, so align the pool to 1024 B.
    // A stage is kM*kBK halfs (16 KiB); B stage is kBK*kN halfs (32 KiB) -- they
    // DIFFER for a rectangular 128x256 tile, so space them by their own sizes.
    //
    // CB POOL SIZE: the pool is exactly 2*kAStage + 2*kBStage = 98304 B, but the
    // forward alignment shift below can move it up by up to 1008 B if smem_raw
    // is not already 1024-aligned. So the LAUNCH MUST REQUEST AT LEAST 99328 B
    // (pool + 1024). Launching with exactly 98304 overruns the allocation and
    // wedges the board. Use 114000 for 2 CTAs/SM (2*114000<233472) or 120000 to
    // force 1 CTA/SM.
    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    constexpr int kAStage = kM * kBK;   // 8192 halfs (16 KiB)
    constexpr int kBStage = kBK * kN;   // 16384 halfs (32 KiB)
    Elm *sA[2] = {pool + 0 * kAStage, pool + 1 * kAStage};
    Elm *sB[2] = {pool + 2 * kAStage + 0 * kBStage, pool + 2 * kAStage + 1 * kBStage};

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
    // L2-aware CTA rasterization, ported verbatim from the shipped cp.async
    // kernel gemm_f16_swz.cu's swizzleWorkgroup. The default x-fastest launch
    // (grid.x = N tiles, grid.y = M tiles) puts one wavefront of CTAs on a
    // single M row, so B's column block is read by every M row but evicted
    // before the next arrives. Remap so a concurrent band covers a compact
    // gridM x l2swiz rectangle: B blocks stay resident across M rows. `GN` is
    // reused as the band width l2swiz (N tiles per band); 0 = plain row-major.
    // Measured +14% on the shipped kernel at 4096^3 (l2swiz 2..16 all ~36 TF/s);
    // our prior raster experiments used a different (group-tile) mapping that
    // did nothing -- this is the version that measurably works.
    int tile_m = tile_m0, tile_n = tile_n0;
    if (GN > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y, sw_ = (uint)GN;
        if (gN_ > sw_) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = sw_ * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * sw_;
            const uint bandW_ = min(sw_, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            tile_m = (int)tm_;
            tile_n = (int)(bandN0_ + idx_ - tm_ * bandW_);
        }
    }
    const int a_row0 = tile_m * kM, b_col0 = tile_n * kN;

    __shared__ __align__(8) uint64_t mma_bar;
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar)));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __shared__ __align__(8) uint32_t tmem_sh[1];
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(kTmemCols) : "memory");
        // Release the allocation PERMIT immediately after allocating, so a second
        // CTA co-resident on this SM can allocate its own TMEM. Holding it until
        // the epilogue deadlocks the peer CTA's tcgen05.alloc (the wedge this
        // 2-CTA/SM kernel hit). The 256x256 kernel never saw this because it is
        // 1 CTA/SM. This matches CUTLASS: allocate() then release_allocation_lock().
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
    __syncthreads();
    const uint32_t tmem_acc = tmem_sh[0];

    TiledMMA tiled_mma = make_tiled_mma(
        MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_128, _256, _64>{});
    auto thr_mma = tiled_mma.get_slice(threadIdx.x);
    Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kN>>{});
    tC.data() = tmem_acc;

    // Issue the cp.async for one BK chunk into the given stage tensors. All
    // indexing goes through the CUTE tensors so the swizzle is authoritative.
    //
    // COALESCED SCHEDULING: the source kernel walked each thread's chunk with a
    // fixed stride (threadIdx.x * per), so at any instant a warp's 32 cp.async
    // requests sat 2*K*2 bytes apart (A) / 512 bytes apart (B) -- 32 distinct
    // sectors, 16 of 32 B used -> ~2x wasted DRAM reads. Here a global chunk
    // index `g` (= r*kBK + c for A, kk*kN + n for B) is assigned round-robin so
    // that lane L, step i covers g = i*kThreads + L: consecutive lanes take
    // consecutive 16 B chunks of the SAME row, i.e. two full 128 B lines per
    // warp step. The swizzled smem target a(r,c)/b(n,kk) is applied per element
    // exactly as before, so the layout/descriptor are unchanged.
    auto stage = [&](int k0, auto const &a, auto const &b) {
        const int nA = kM * kBK; // halfs per A stage (16384)
        for (int g = threadIdx.x * 8; g < nA; g += kThreads * 8) {
            int r = g / kBK, c = g % kBK;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&a(r, c))),
                         "l"(A + (size_t)(a_row0 + r) * K + (k0 + c)));
        }
        const int nB = kBK * kN; // halfs per B stage (16384)
        for (int g = threadIdx.x * 8; g < nB; g += kThreads * 8) {
            int kk = g / kN, n = g % kN;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&b(n, kk))),
                         "l"(B + (size_t)(k0 + kk) * N + (b_col0 + n)));
        }
    };

    const int nchunks = (K + kBK - 1) / kBK;
    stage(0, mkA(0), mkB(0));
    asm volatile("cp.async.commit_group;\n");

    uint32_t phase = 0; // mma_bar phase: one flip per completed chunk-MMA
    bool first = true;
    bool ok = true;
    for (int c = 0; c < nchunks && ok; ++c) {
        // Before overwriting stage (c+1)&1 -- which is the buffer chunk c-1's
        // UMMA read -- that UMMA must be done. (c+1)&1 == (c-1)&1.
        if (c >= 1) {
            if (!wait_bar(sm_u(&mma_bar), phase)) { ok = false; break; }
            phase ^= 1;
        }
        // Issue chunk c+1's loads into the other stage; they overlap the UMMA
        // of chunk c issued below.
        if (c + 1 < nchunks) {
            int nst = (c + 1) & 1;
            stage((c + 1) * kBK, mkA(nst), mkB(nst));
            asm volatile("cp.async.commit_group;\n");
            // pending: G_c and G_{c+1}; keep one flying while G_c lands.
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads(); // stage c fully visible to all threads
        // (no proxy fence: cp.async and UMMA both use the async proxy, exactly
        // as in the verified single-stage kernel.)

        // ---- UMMA over chunk c (one warp; see header note) ----
        const int cur = c & 1;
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
                             "shared::cluster.b64 [%0];\n" ::"r"(sm_u(&mma_bar)));
        }
    }
    // The final chunk's UMMA must finish before the epilogue reads TMEM.
    if (ok && !wait_bar(sm_u(&mma_bar), phase)) ok = false;
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;

    // ---- read TMEM back: tmem -> registers -> global C ----
    // Single 128x256 accumulator. Build the tensor the SAME way the verified
    // 256x256 kernel builds each of its M-tiles (explicit 128 x kN layout from
    // tC.data(), reset at column 0) rather than tensor<0>(tC): for a 128x256
    // Tile, tensor<0> carried the wrong TMEM stride and read 22/256 bad.
    Tensor tCmi = make_tensor(tC.data(),
                              make_layout(Shape<_128, Int<kN>>{},
                                          Stride<_65536, _1>{}));
    Tensor gC = make_tensor(make_gmem_ptr((Elm *)C + (size_t)a_row0 * N + b_col0),
                            make_layout(Shape<Int<kM>, Int<kN>>{},
                                        make_stride(N, _1{})));
    auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tCmi);
    auto thr_t2r = tiled_t2r.get_slice(threadIdx.x);
    Tensor tTR_tAcc = thr_t2r.partition_S(tCmi);
    Tensor tTR_gC = thr_t2r.partition_D(gC);
    Tensor rAcc = make_tensor<float>(shape(tTR_gC));
    copy(tiled_t2r, tTR_tAcc, rAcc);
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    for (int i = 0; i < size(rAcc); ++i) tTR_gC(i) = (Elm)rAcc(i);

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
        // (alloc permit was already released right after allocate)
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_128x256(const __half *,
                                                      const __half *, __half *,
                                                      int, int, int, int, int) {}
#endif
