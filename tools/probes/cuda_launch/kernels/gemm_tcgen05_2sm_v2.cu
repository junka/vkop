// Hand-written 2-CTA-cluster tcgen05 GEMM, iteration 2 = v1 (gemm_tcgen05_2sm.cu,
// proven bit-exact, 20.2 TF/s) PLUS CTA rasterization (L2 swizzle). Single
// variable on purpose: on the CUTLASS SM100 kernel the same swizzle turned
// 46% -> 92% at 4096^3, and v1 launched in plain row-major order with no
// rasterization at all. This measures what that one change buys on the
// hand-written kernel before any pipeline restructure.
//
// Everything else (tile 256x256, cluster (2,1,1), 2-stage cp.async pipeline, the
// per-chunk bare cluster_sync, leader-issued 2-SM MMA + multicast commit,
// per-CTA TMEM readback) is identical to v1 so the delta is purely the swizzle.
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
constexpr int kM = 256, kN = 256, kBK = 64, kThreads = 128;
constexpr int kMhalf = kM / 2, kNhalf = kN / 2;
constexpr int kAPer = kMhalf * kBK;
constexpr int kBPer = kNhalf * kBK;
constexpr int kStageHalfs = kAPer; // 16 KiB per buffer; A0,A1,B0,B1 contiguous
constexpr int kTmemCols = kN;
using Elm = half_t;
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

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v2(const __half *__restrict__ A,
                             const __half *__restrict__ B, __half *__restrict__ C,
                             int M, int N, int K, int l2swiz) {
    extern __shared__ char smem_raw[];
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    const bool leader = (crank == 0);

    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    Elm *pool = (Elm *)(smem_raw + (aligned - sbase));
    Elm *sA[2] = {pool + 0 * kStageHalfs, pool + 1 * kStageHalfs};
    Elm *sB[2] = {pool + 2 * kStageHalfs, pool + 3 * kStageHalfs};

    // ---- CTA rasterization (L2 swizzle): remap the linear block index so a
    // concurrent band of clusters covers a compact gridM x l2swiz rectangle of
    // N-tiles, keeping the B column blocks resident in L2 across M rows. ----
    int tile_m = blockIdx.z, tile_n = blockIdx.y;
    if (l2swiz > 0) {
        const uint gN = gridDim.y, gM = gridDim.z, sw = (uint)l2swiz;
        if (gN > sw) {
            const uint lin = blockIdx.z * gN + blockIdx.y;
            const uint bandSz = sw * gM;
            const uint band = lin / bandSz;
            const uint bandN0 = band * sw;
            const uint bandW = min(sw, gN - bandN0);
            const uint idx = lin - band * bandSz;
            const uint tm = idx / bandW;
            tile_m = (int)tm;
            tile_n = (int)(bandN0 + idx - tm * bandW);
        }
    }

    const int warp = threadIdx.x >> 5;
    const int a_row0 = tile_m * kM + crank * kMhalf;
    const int b_col0 = tile_n * kN + crank * kNhalf;
    (void)N;

    auto mkA = [&](int st) {
        return make_tensor(make_smem_ptr(sA[st]),
                           tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                         Shape<Int<kMhalf>, Int<kBK>>{}));
    };
    auto mkB = [&](int st) {
        return make_tensor(make_smem_ptr(sB[st]),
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

    auto stage = [&](int k0, int st) {
        Tensor a = mkA(st);
        Tensor b = mkB(st);
        for (int g = threadIdx.x * 8; g < kAPer; g += kThreads * 8) {
            int r = g / kBK, c = g % kBK;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&a(r, c))),
                         "l"(A + (size_t)(a_row0 + r) * K + (k0 + c)));
        }
        for (int g = threadIdx.x * 8; g < kBPer; g += kThreads * 8) {
            int n = g % kNhalf, kk = g / kNhalf;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&b(n, kk))),
                         "l"(B + (size_t)(k0 + kk) * N + (b_col0 + n)));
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
        cluster_sync();

        if (leader && warp == 0) {
            const int cur = c & 1;
            Tensor ca = mkA(cur);
            Tensor cb = mkB(cur);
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
                        "r"(sm_u(&mma_bar)), "h"((uint16_t)0x3));
        }
        first = false;
    }
    if (ok && !wait_bar(sm_u(&mma_bar), phase)) ok = false;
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
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v2(const __half *, const __half *,
                                                        __half *, int, int, int, int) {}
#endif
