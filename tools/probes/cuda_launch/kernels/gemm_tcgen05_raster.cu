// Two-stage software-pipelined tcgen05 fp16 GEMM + L2-aware CTA rasterization.
//
// The pipelined kernel (gemm_tcgen05_pipe.cu) runs at 211 GB/s = 84% of the
// measured HBM copy bandwidth on 4096^3, i.e. it streams the full ~2 GB of raw
// A/B traffic (each tile re-read grid times) through DRAM. cuBLAS does the same
// shape 8x faster than that zero-L2-reuse floor, so its edge is L2 reuse, not
// more compute. This kernel tests the cheapest, hardware-free lever for that:
// remap blockIdx -> (tile_m, tile_n) so a GROUP of tiles runs together and
// shares its A rows / B cols in L2. With an 8x4 group the group working set is
// 8*128*K*2 + 4*128*K*2 bytes; at K=4096 that is 12 MB < the 24 MB L2, so 32
// groups replace 1024 independent CTAs and the re-read traffic drops ~5x.
// The kernel body is otherwise identical to the verified pipelined kernel.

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
constexpr int kM = 128, kN = 128, kBK = 64, kThreads = 128;
constexpr int kTileHalfs = kM * kBK;          // 8192 halfs per stage (16 KiB)
constexpr int kTileBytes = kTileHalfs * 2;
using Elm = half_t;
using MmaAtom = SM100_MMA_F16BF16_SS<Elm, Elm, float, kM, kN, UMMA::Major::K,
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
vkop_tcgen05_gemm_f16_raster(const __half *__restrict__ A,
                           const __half *__restrict__ B, __half *__restrict__ C,
                           int M, int N, int K, int GM, int GN) {
    extern __shared__ char smem_raw[];
    // The SW128 swizzle atom repeats every 1024 B, so align the pool to 1024 B
    // (well past the 128 B the descriptor needs) and give each 16 KiB stage a
    // 1024 B-aligned base. Request kSmemBytes = 4*16 KiB + 1024 slack.
    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    Elm *sA[2] = {pool + 0 * kTileHalfs, pool + 1 * kTileHalfs};
    Elm *sB[2] = {pool + 2 * kTileHalfs, pool + 3 * kTileHalfs};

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
    // ---- L2-aware 2D CTA rasterization --------------------------------
    // Map the linear block id to (tile_m, tile_n) through a GM x GN tile
    // group, instead of the default blockIdx.y/.x. Of the ~14 CTAs Thor keeps
    // resident, a naive row maps them to 1 shared A tile + 14 distinct B
    // tiles; a P x Q group maps them to P A + Q B tiles for P*Q products, so
    // the group's A+B working set is (P+Q) tiles instead of (1+PQ). Group sizes
    // are passed in so they can be swept; the caller guarantees
    // gridM%GM==0 == gridN%GN==0, so the mapping is an exact bijection.
    const int gridM = gridDim.y, gridN = gridDim.x;
    int tile_m, tile_n;
    if (GM > 0 && GN > 0) {
        int lin = blockIdx.y * gridN + blockIdx.x;
        int per = GM * GN;
        int gid = lin / per;
        int rem = lin % per;
        int ng = gridN / GN;           // groups along N
        int grp_m = gid / ng, grp_n = gid % ng;
        tile_m = grp_m * GM + rem / GN; // n fast within group
        tile_n = grp_n * GN + rem % GN;
    } else {
        tile_m = blockIdx.y;
        tile_n = blockIdx.x;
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
    if (warp == 0)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(128) : "memory");
    __syncthreads();
    const uint32_t tmem_acc = tmem_sh[0];

    TiledMMA tiled_mma = make_tiled_mma(
        MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_128, _128, _64>{});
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
    // C's global row pitch is N (matrix width), NOT the tile width kN.
    Tensor gC = make_tensor(make_gmem_ptr((Elm *)C + (size_t)a_row0 * N + b_col0),
                            make_layout(Shape<Int<kM>, Int<kN>>{},
                                        make_stride(N, _1{})));
    Tensor tC0 = tensor<0>(tC);
    auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tC0);
    auto thr_t2r = tiled_t2r.get_slice(threadIdx.x);
    Tensor tTR_tAcc = thr_t2r.partition_S(tC0);
    Tensor tTR_gC = thr_t2r.partition_D(gC);
    Tensor rAcc = make_tensor<float>(shape(tTR_gC));
    copy(tiled_t2r, tTR_tAcc, rAcc);
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    for (int i = 0; i < size(rAcc); ++i) tTR_gC(i) = (Elm)rAcc(i);

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(128) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_raster(const __half *,
                                                      const __half *, __half *,
                                                      int, int, int, int, int) {}
#endif
