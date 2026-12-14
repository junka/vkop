// Pipelined 2-CTA-cluster tcgen05 fp16 GEMM, WIDE tile (256x512 per cluster).
//
// Same proven cluster machinery as gemm_tcgen05_2sm.cu (bad=0 probe + pipeline),
// but each cluster computes a 256(M) x 512(N) output tile so the arithmetic
// intensity is M*N/(M+N) = 256*512/768 = 170 FLOP/B (vs 128 for the 256x256
// pair, which reads the same bytes as a single 256 CTA and was a net loss).
// Each CTA then holds 128 rows x 512 cols = its FULL 512-column TMEM.
//
// The 512-wide N is done as TWO independent 256-N atoms (NOT one N=512 tile):
//   - atom ni in {0,1} is the proven 256x256 cta_group::2 atom; its accumulator
//     lives at TMEM column offset ni*256 in each CTA.
//   - both atoms share the CTA's A-half (rows [crank*128..)); atom ni consumes
//     B-half cols [ni*256 + crank*128 .. +128) (the atom N-split, shifted by the
//     atom's 256-col block).
//   - per chunk the leader issues both atoms' MMAs and commits ONCE; the single
//     multicast commit flips both CTAs' full barrier after all of them.
// This mirrors the 1-SM 256 kernel tiling its M atom 2x, applied to N.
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
constexpr int kM = 256, kN = 512, kBK = 64, kThreads = 128;
constexpr int kMhalf = kM / 2, kNatom = 256, kNhalf = kNatom / 2; // per-atom CTA half=128
constexpr int kNAtoms = kN / kNatom;            // 2
constexpr int kAPer = kMhalf * kBK;             // 8192 halfs = 16 KiB per A stage
constexpr int kBPer = kNhalf * kBK;             // 8192 halfs = 16 KiB per B-atom stage
constexpr int kTmemCols = kN;                   // 512 cols per CTA (full TMEM)
using Elm = half_t;
// Atom is a single 256x256 cta_group::2 UMMA (no extra tiling; ni loops by hand).
using MmaAtom = SM100_MMA_F16BF16_2x1SM_SS<Elm, Elm, float, kM, kNatom,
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

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm512(const __half *__restrict__ A,
                             const __half *__restrict__ B, __half *__restrict__ C,
                             int M, int N, int K, int flags) {
    extern __shared__ char smem_raw[];
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    const bool leader = (crank == 0);

    // 1024 B-aligned pool. Per K-stage: A 16 KiB + (2 atoms x 16 KiB) B = 48 KiB;
    // two stages = 96 KiB. Host requests 96 KiB + 1024 slack.
    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    Elm *sA[2] = {pool + 0 * kAPer, pool + 1 * kAPer};
    Elm *sB[2][kNAtoms];
    for (int st = 0; st < 2; ++st)
        for (int ni = 0; ni < kNAtoms; ++ni)
            sB[st][ni] = pool + 2 * kAPer + (st * kNAtoms + ni) * kBPer;

    const int warp = threadIdx.x >> 5;
    const int tile_m = blockIdx.z, tile_n = blockIdx.y;
    const int a_row0 = tile_m * kM + crank * kMhalf;
    const int b_base = tile_n * kN; // this cluster's first N col
    (void)N;

    auto mkA = [&](int st) {
        return make_tensor(make_smem_ptr(sA[st]),
                           tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                         Shape<Int<kMhalf>, Int<kBK>>{}));
    };
    auto mkB = [&](int st, int ni) {
        return make_tensor(make_smem_ptr(sB[st][ni]),
                           tile_to_shape(UMMA::Layout_MN_SW128_Atom<Elm>{},
                                         Shape<Int<kNhalf>, Int<kBK>>{}));
    };

    __shared__ __align__(8) uint64_t mma_bar;
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar)));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }

    cluster_sync(); // rendezvous before cta_group::2 TMEM alloc
    __syncthreads();

    __shared__ __align__(8) uint32_t tmem_sh[1];
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(kTmemCols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n" ::: "memory");
    }
    __syncthreads();
    const uint32_t tmem_acc = tmem_sh[0];

    TiledMMA tiled_mma = make_tiled_mma(MMA_Atom<MmaAtom>{});
    auto thr_mma = tiled_mma.get_slice(crank);
    // Base accumulator fragment over one atom; .data() is the TMEM iterator the
    // readback slabs are built from (tmem_ptr + column offset, as the 1-SM
    // kernel does with tC.data()+mi*256). A raw uint32_t is not an iterator.
    Tensor tCbase = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kNatom>>{});
    tCbase.data() = tmem_acc;

    // Coalesced stage of chunk k0 into stage st. A is K-major (c=g%kBK); B is
    // MN-major so N is the fast axis (n=g%kNhalf). Per atom ni the CTA stages
    // B-half cols [b_base + ni*256 + crank*128 .. +128).
    auto stage = [&](int k0, int st) {
        Tensor a = mkA(st);
        for (int g = threadIdx.x * 8; g < kAPer; g += kThreads * 8) {
            int r = g / kBK, c = g % kBK;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&a(r, c))),
                         "l"(A + (size_t)(a_row0 + r) * K + (k0 + c)));
        }
        for (int ni = 0; ni < kNAtoms; ++ni) {
            Tensor b = mkB(st, ni);
            const int bcol0 = b_base + ni * kNatom + crank * kNhalf;
            for (int g = threadIdx.x * 8; g < kBPer; g += kThreads * 8) {
                int n = g % kNhalf, kk = g / kNhalf;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                                 "r"(sm_u(&b(n, kk))),
                             "l"(B + (size_t)(k0 + kk) * N + (bcol0 + n)));
            }
        }
    };

    const int nchunks = (K + kBK - 1) / kBK;
    stage(0, 0);
    asm volatile("cp.async.commit_group;\n");

    uint32_t phase = 0;
    bool first = true, ok = true;
    for (int c = 0; c < nchunks && ok; ++c) {
        if (c >= 1) {
            if (!wait_bar(sm_u(&mma_bar), phase)) { ok = false; break; }
            phase ^= 1;
        }
        if (c + 1 < nchunks) {
            stage((c + 1) * kBK, (c + 1) & 1);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        cluster_sync(); // peer's half of chunk c in smem before the MMA

        if (leader && warp == 0) {
            const int cur = c & 1;
            Tensor ca = mkA(cur);
            Tensor fA = thr_mma.partition_fragment_A(ca);
            for (int ni = 0; ni < kNAtoms; ++ni) {
                Tensor cb = mkB(cur, ni);
                Tensor fB = thr_mma.partition_fragment_B(cb);
                Tensor tC = partition_fragment_C(tiled_mma, Shape<Int<kM>, Int<kNatom>>{});
                tC.data() = tCbase.data() + ni * kNatom;
                tiled_mma.accumulate_ = first ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
                for (int kb = 0; kb < size<2>(fA); ++kb) {
                    cute::gemm(tiled_mma, fA(_, _, kb), fB(_, _, kb), tC);
                    tiled_mma.accumulate_ = UMMA::ScaleOut::One;
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if (threadIdx.x == 0)
                asm volatile(
                    "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                    "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                        "r"(sm_u(&mma_bar)), "h"((uint16_t)0x3));
        }
        first = false;
    }
    if (ok && !wait_bar(sm_u(&mma_bar), phase)) ok = false;
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;

    // Read each atom's 128 x 256 TMEM slab (rows [crank*128..)) -> global C.
    const int crow0 = tile_m * kM + crank * kMhalf;
    for (int ni = 0; ni < kNAtoms; ++ni) {
        const int gcol0 = b_base + ni * kNatom;
        Tensor gC = make_tensor(
            make_gmem_ptr((Elm *)C + (size_t)crow0 * N + gcol0),
            make_layout(Shape<Int<kMhalf>, Int<kNatom>>{}, make_stride(N, _1{})));
        Tensor tCslab = make_tensor(tCbase.data() + ni * kNatom,
                                    make_layout(Shape<Int<kMhalf>, Int<kNatom>>{},
                                                Stride<_65536, _1>{}));
        auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tCslab);
        auto thr_t2r = tiled_t2r.get_slice(threadIdx.x);
        Tensor tTR_tAcc = thr_t2r.partition_S(tCslab);
        Tensor tTR_gC = thr_t2r.partition_D(gC);
        Tensor rAcc = make_tensor<float>(shape(tTR_gC));
        copy(tiled_t2r, tTR_tAcc, rAcc);
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
        for (int i = 0; i < size(rAcc); ++i) tTR_gC(i) = (Elm)rAcc(i);
    }

    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm512(const __half *, const __half *,
                                                        __half *, int, int, int, int) {}
#endif
