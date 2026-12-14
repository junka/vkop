// Minimal 2-CTA-cluster cta_group::2 UMMA correctness probe. NO pipeline, NO TMA,
// ONE K-chunk. Proves the exact 2-SM mechanics before building the full GEMM:
//   - 2-CTA cluster (cluster dim x=2), CTA rank r in {0,1}
//   - BOTH CTAs tcgen05.alloc.cta_group::2 (256 cols), same smem offset
//   - CTA r stages A rows [r*128 .. r*128+127] and B cols [r*128 .. r*128+127]
//     (the CUTLASS split: A M-split, B N-split, K full) into IDENTICAL smem
//     layouts (peer reads at same offset)
//   - leader (rank 0) issues one tcgen05.mma.cta_group::2 (M=256,N=256,K=16),
//     then tcgen05.commit.cta_group::2 .multicast .cluster to both full barriers
//   - each CTA reads its own TMEM slab (rows [r*128..), all 256 cols) to C
// Verifies C = A*B against nothing here (host checks). If this hangs or is
// wrong, the full 256x512 GEMM cannot be built on it.
//
// Fixed M=256,N=256,K=16 (one MMA). Output tile 256x256 across the pair.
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
constexpr int kM = 256, kN = 256, kK = 64;      // one BK chunk (SW128 needs K%64)
constexpr int kMhalf = kM / 2, kNhalf = kN / 2; // per-CTA halves
constexpr int kThreads = 128;
using Elm = half_t;

// 2-SM atom: M=256, N=256, K=16.
using MmaAtom = SM100_MMA_F16BF16_2x1SM_SS<Elm, Elm, float, kM, kN,
                                          UMMA::Major::K, UMMA::Major::MN>;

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
} // namespace

// Progress marker: each CTA records the last milestone it reached into prog[crank]
// via a volatile store + threadfence, so even if the kernel hangs the host can
// read how far each CTA got (diagnosis instead of a blind timeout).
__device__ __forceinline__ void mark(volatile int *p, int v) {
    *p = v;
    __threadfence();
}

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_umma2sm_probe(const __half *__restrict__ A, const __half *__restrict__ B,
                   __half *__restrict__ C, int M, int N, int K, int *prog) {
    extern __shared__ char smem_raw[];
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    const bool leader = (crank == 0);
    volatile int *prog_self = prog + crank; // this CTA's progress slot
    if (threadIdx.x == 0) mark(prog_self, 1); // entered

    // --- smem: one A tile (128 x K) and one B tile (128 x K), N-major B ---
    // A stores rows [crank*128 ..), shape (128 rows, K). B stores cols
    // [crank*128 ..), shape (128 cols, K) so both CTAs use the SAME layout and
    // the peer reads its half at the same offset.
    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    constexpr int kAPer = kMhalf * kK; // 128*16
    constexpr int kBPer = kNhalf * kK; // 128*16
    Elm *sA = pool;
    Elm *sB = pool + kAPer;

    auto mkA = [&]() {
        return make_tensor(make_smem_ptr(sA),
                           tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                         Shape<Int<kMhalf>, Int<kK>>{}));
    };
    auto mkB = [&]() {
        return make_tensor(make_smem_ptr(sB),
                           tile_to_shape(UMMA::Layout_MN_SW128_Atom<Elm>{},
                                         Shape<Int<kNhalf>, Int<kK>>{}));
    };

    // --- barriers: full (MMA done) per CTA, init count 1 ---
    __shared__ __align__(8) uint64_t full_bar;
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&full_bar)));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }

    // Cluster rendezvous BEFORE allocating TMEM. CUTLASS does pipeline_init_wait
    // (cluster-wide sync) before tmem_allocator.allocate; cta_group::2 alloc
    // needs both CTAs present, so allocating first deadlocks. (This order bug
    // hung the board once -- no fault, just a cluster-internal hang.)
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    __syncthreads();
    if (crank == 0 && threadIdx.x == 0) mark(prog_self, 2); // cluster synced

    // --- TMEM: BOTH CTAs alloc cta_group::2, same smem offset ---
    __shared__ __align__(8) uint32_t tmem_sh[1];
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(kN) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n" ::: "memory");
    }
    __syncthreads(); // tmem_sh written by warp 0, visible to all
    const uint32_t tmem_acc = tmem_sh[0];
    if (threadIdx.x == 0) mark(prog_self, 3); // TMEM allocated

    // --- stage this CTA's halves of A and B ---
    {
        Tensor a = mkA();
        Tensor b = mkB();
        const int arow0 = crank * kMhalf, bcol0 = crank * kNhalf;
        // Coalesced: each 16B chunk covers 8 contiguous elements along the
        // tensor's FAST axis, and the chunk start must step by 8 so 16B chunks
        // tile without overlap and every smem dst is 16B-aligned. A is K-major
        // (fast = K): c = g%kK steps by 8. B is MN-major (fast = N): the N dim,
        // NOT K, is the modulus -- using kK here made n step by 1, so &b(1,..)
        // was a 2B-aligned dst and the 16B cp.async never retired (wait_group
        // hung forever; both CTAs stuck at milestone 3 -> board wedge, no Xid).
        for (int g = threadIdx.x * 8; g < kAPer; g += kThreads * 8) {
            int r = g / kK, c = g % kK;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&a(r, c))),
                         "l"(A + (size_t)(arow0 + r) * K + c));
        }
        for (int g = threadIdx.x * 8; g < kBPer; g += kThreads * 8) {
            int n = g % kNhalf, kk = g / kNhalf;
            // B is [K][N] row-major; store as [n][kk] N-major tile. n is the
            // fast axis and steps by 8 (16B = 8 halfs along N).
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&b(n, kk))),
                         "l"(B + (size_t)kk * N + (bcol0 + n)));
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();
    // Cluster-wide barrier: the 2-SM MMA (issued by the leader) reads BOTH
    // CTAs' smem halves, so the leader must not issue until the PEER CTA's
    // staging cp.async has landed too. A cta-local __syncthreads only covers
    // this CTA. CUTLASS expresses this with a full barrier whose tx-bytes are
    // doubled across the pair; for this one-shot probe a cluster arrive/wait is
    // the direct equivalent. (Without it the leader can race the follower's
    // staging and read stale peer smem -> silently wrong C, or a wedge.)
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (threadIdx.x == 0) mark(prog_self, 4); // staged (both CTAs)

    // --- one 2-SM MMA, leader only ---
    // 2SM atom is already M=256,N=256,K=16; pin Tile<_256,_256,_64> so the K
    // extent tiles 64/16 = 4 atom-K steps (mirrors the working 1-SM kernel).
    // Without this the bare tiled_mma folds to the atom's K=16 and computes
    // only 1/4 of the K=64 chunk -> silently wrong C.
    TiledMMA tiled_mma = make_tiled_mma(
        MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{}, Tile<_256, _256, _64>{});
    auto thr_mma = tiled_mma.get_slice(crank); // CTA-half = cluster rank
    Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kN>>{});
    tC.data() = tmem_acc;

    if (leader && threadIdx.x < 32) {
        Tensor ca = mkA();
        Tensor cb = mkB();
        Tensor fA = thr_mma.partition_fragment_A(ca);
        Tensor fB = thr_mma.partition_fragment_B(cb);
        tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
        for (int kb = 0; kb < size<2>(fA); ++kb) {
            cute::gemm(tiled_mma, fA(_, _, kb), fB(_, _, kb), tC);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
        }
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        if (threadIdx.x == 0) {
            mark(prog_self, 5); // MMA issued, about to commit
            // Multicast commit: flips BOTH CTAs' full barrier (mask 0b11).
            asm volatile(
                "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                    "r"(sm_u(&full_bar)), "h"((uint16_t)0x3));
        }
    }

    // --- both CTAs wait their full barrier, then read their TMEM slab ---
    bool ok = wait_bar(sm_u(&full_bar), 0);
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (threadIdx.x == 0) mark(prog_self, ok ? 6 : 60); // 60 = wait timed out
    if (fail_flag) return;

    // Each CTA's TMEM holds rows [crank*128..) x all N cols, at the SAME base
    // address tmem_acc. So the readback is exactly a 128 x N fp32 tile from
    // tmem_acc -- the same shape the 1-SM 128-row kernels read. Build the tmem
    // tensor explicitly (as the working 256 kernel does) rather than going
    // through partition_C, whose 2SM fragment rank trips CUTE's asserts here.
    const int crow0 = crank * kMhalf;
    Tensor gC = make_tensor(make_gmem_ptr((Elm *)C + (size_t)crow0 * N + 0),
                            make_layout(Shape<Int<kMhalf>, Int<kN>>{},
                                        make_stride(N, _1{})));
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
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kN) : "memory");
    }
}
#else
extern "C" __global__ void vkop_umma2sm_probe(const __half *, const __half *,
                                              __half *, int, int, int, int *) {}
#endif
