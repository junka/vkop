// Minimal, CORRECT tcgen05 (Blackwell UMMA) fp16 GEMM, compiled to a cubin
// offline and loaded through libcuda (which bypasses the PTX JIT that refuses
// tcgen05 -- see tools/probes/cuda_launch/README.md). This is path 1: a plain
// single-tile kernel whose only purpose is to measure what the tcgen05
// instruction itself reaches on Thor, interleaved with cuBLAS in one process.
//
// NOT pipelined: one K-chunk staged at a time (cp.async), no 2-CTA cluster, no
// TMA, no warp specialization. It is the floor, not cuBLAS's 130 TF/s -- that
// number is CUTLASS's s256x256x64 2-SM TMA kernel.
//
// The UMMA is ASYNC. Its completion is signalled through an mbarrier that the
// MMA commits to (tcgen05.commit.mbarrier). Before we read TMEM or restage the
// SMEM the MMA just read, we must wait on that barrier with the right phase.
// (tcgen05.wait::ld only orders TMEM *loads*, not the MMA itself -- skipping
// the commit/wait is exactly the hang this kernel first hit.)
//
// Tile: CTA computes a 128x128 output tile. K runs in BK=64 chunks; each chunk
// is one UMMA K-step of 64 (4 atom MMAs of K=16). A [M,K] row-major, B [K,N]
// row-major, C [M,N] row-major fp16.
//   grid = (N/128, M/128)   block = 128 threads (4 warps, 4 TMEM subpartitions)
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
constexpr int kM = 128;
constexpr int kN = 128;
constexpr int kBK = 64;
constexpr int kThreads = 128;
using Elm = half_t;
// A is row-major [M,K] -> K is contiguous -> Major::K.
// B is row-major [K,N] -> N is contiguous -> Major::MN. (The earlier K-major B
// wrote n-contiguous global bytes into a K-contiguous tile: a silent transpose.)
using MmaAtom = SM100_MMA_F16BF16_SS<Elm, Elm, float, kM, kN, UMMA::Major::K,
                                     UMMA::Major::MN>;
__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
// cute::gemm's SM100 atom self-elects ONE LANE PER WARP (elect_one_sync inside
// SM100_MMA_F16BF16_SS::fma). So the MMA issue loop must run in exactly ONE
// warp: N warps would issue N MMAs and N mbarrier arrivals into a barrier
// initialized for 1 -- phase parity never lines up and try_wait spins forever.
// That was the original hang that wedged the board. The tcgen05.commit below is
// issued by a single thread, thread 0, inside `if (warp == 0)`.
// Bounded mbarrier wait: returns true once `phase` completes, false after
// ~kCap ms. The bound is what keeps a mis-issued MMA from hanging the GPU
// forever (an unbounded spin is unkillable in D-state and needs a reboot).
__device__ __forceinline__ bool wait_bar(uint32_t addr, uint32_t phase) {
    constexpr int kCap = 8000; // * ~1 ms hint -> ~8 s worst case, ~us when OK
    for (int it = 0; it < kCap; ++it) {
        uint32_t p;
        asm volatile("{\n\t.reg .pred P1;\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, "
                     "0xf4240;\n\t"
                     "selp.b32 %0, 1, 0, P1;\n\t}"
                     : "=r"(p)
                     : "r"(addr), "r"(phase)
                     : "memory");
        if (p) return true;
    }
    return false;
}
} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16(const __half *__restrict__ A, const __half *__restrict__ B,
                      __half *__restrict__ C, int M, int N, int K) {
    extern __shared__ char smem_raw[];
    Elm *sA_ptr = (Elm *)smem_raw;                  // [128][64] swizzled
    Elm *sB_ptr = (Elm *)(smem_raw + 128 * 64 * 2); // [128][64] swizzled

    const int warp = threadIdx.x >> 5;

    // A [M,K]: K-contiguous -> K-major swizzle atom over (M,K).
    // B [N,K] in the tile's own (MN,K) coordinate -> N-contiguous -> MN-major.
    Tensor sA = make_tensor(make_smem_ptr(sA_ptr),
                            tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                          Shape<Int<kM>, Int<kBK>>{}));
    Tensor sB = make_tensor(make_smem_ptr(sB_ptr),
                            tile_to_shape(UMMA::Layout_MN_SW128_Atom<Elm>{},
                                          Shape<Int<kN>, Int<kBK>>{}));

    const int tile_m = blockIdx.y, tile_n = blockIdx.x;
    const int a_row0 = tile_m * kM, b_col0 = tile_n * kN;

    // ---- mbarrier the UMMA commits into (1 arrival per commit) ----
    __shared__ __align__(8) uint64_t mma_bar;
    __shared__ int fail_flag; // set if a bounded barrier wait times out
    if (threadIdx.x == 0) {
        fail_flag = 0;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar)));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    // ---- TMEM: 128 columns, allocated warp-wide by warp 0 ----
    __shared__ __align__(8) uint32_t tmem_addr_sh[1];
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_addr_sh)),
                     "r"(128) : "memory");
    }
    __syncthreads();
    const uint32_t tmem_acc = tmem_addr_sh[0];

    TiledMMA tiled_mma = make_tiled_mma(
        MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_128, _128, _64>{});
    auto thr_mma = tiled_mma.get_slice(threadIdx.x);
    Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kN>>{});
    tC.data() = tmem_acc;
    Tensor tCsA = thr_mma.partition_fragment_A(sA);
    Tensor tCsB = thr_mma.partition_fragment_B(sB);

    uint32_t phase = 0;
    bool first = true;
    for (int k0 = 0; k0 < K; k0 += kBK) {
        __syncthreads(); // prior MMA consumed sA/sB (we waited below already)
        // ---- stage A[128,64], B(kk,n) into smem ----
        {
            const int total = kM * kBK, per = total / kThreads; // 64 halves
            for (int i = 0; i < per; i += 8) {
                int idx = threadIdx.x * per + i;
                int r = idx / kBK, c = idx % kBK;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                                 "r"(sm_u(&sA(r, c))),
                             "l"(A + (size_t)(a_row0 + r) * K + (k0 + c)));
            }
        }
        {
            const int total = kBK * kM, per = total / kThreads; // 64 (kk,n)
            for (int i = 0; i < per; i += 8) {
                int idx = threadIdx.x * per + i;
                int kk = idx / kN, n = idx % kN;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                                 "r"(sm_u(&sB(n, kk))),
                             "l"(B + (size_t)(k0 + kk) * N + (b_col0 + n)));
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        // ---- issue UMMA over the BK chunk, then commit to the mbarrier ----
        // Only ONE warp runs the issue loop: the SM100 atom self-elects one
        // lane *per warp*, so N warps would issue N MMAs and N arrivals.
        // That was the original hang (barrier init for 1, got 4).
        if (warp == 0) {
            tiled_mma.accumulate_ =
                first ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
            int nk = size<2>(tCsA); // BK/(256b/16b) = 64/16 = 4 sub-MMAs
            for (int kb = 0; kb < nk; ++kb) {
                cute::gemm(tiled_mma, tCsA(_, _, kb), tCsB(_, _, kb), tC);
                tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
            first = false;
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if (threadIdx.x == 0) {
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one."
                             "shared::cluster.b64 [%0];\n" ::"r"(sm_u(&mma_bar)));
            }
            // Wait (bounded) for the MMA to finish reading smem before the
            // next restage overwrites it.
            if (!wait_bar(sm_u(&mma_bar), phase)) fail_flag = 1;
        }
        phase ^= 1;
        __syncthreads();
        if (fail_flag) return; // barrier never completed: bail instead of wedging

    }

    // ---- read TMEM back: tmem -> registers -> global C ----
    // The row pitch of C in GLOBAL memory is N (the full matrix width), NOT the
    // tile width kN. Hardcoding kN only works when N == 128; for N > 128 each row
    // would be written at a kN-stride, overlapping neighbours -- the deterministic
    // corruption seen at N=256. Use the runtime stride.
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

    // ---- free TMEM ----
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc),
                     "r"(128) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16(const __half *, const __half *,
                                                 __half *, int, int, int) {}
#endif
