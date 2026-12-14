// Hand-written 2-CTA-cluster tcgen05 GEMM, iteration 3: the decisive test of
// WHY the hand-written kernel sits at ~20 TF/s while CUTLASS's SM100 kernel hits
// ~125. v1/v2 used a 2-stage pipeline that tightly serializes load and MMA (it
// waits chunk c-1's MMA before issuing chunk c+1's load), and at 1 CTA/SM -- the
// tcgen05 hard cap -- there is no co-resident CTA to hide that latency. v3 is a
// proper STAGES-deep ring buffer (default 4): kStages-1 chunks in flight, each
// stage has its own MMA-done barrier, so loads for chunk c+kStages-1 overlap the
// MMA of chunk c and the SM never drains.
//
// Everything else matches v1: tile 256x256, cluster (2,1,1), per-chunk bare
// cluster_sync (kept -- removing it wedges the board), leader-issued 2-SM MMA +
// multicast commit, per-CTA TMEM readback, optional L2 swizzle.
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
constexpr int kAPer = kMhalf * kBK; // 8192 halfs per A stage
constexpr int kBPer = kNhalf * kBK; // 8192 halfs per B stage
constexpr int kStHalfs = kAPer + kBPer; // 32 KiB per stage (A then B)
constexpr int kTmemCols = kN;
#ifndef NSTAGES
#define NSTAGES 4
#endif
constexpr int kStages = NSTAGES;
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

// v4 = v3 + per-chunk phase timers (clock64). Zero protocol change: it only
// decomposes the ~1.2us/chunk stall into (A) data-arrival wait, (B) syncthreads
// + cluster_sync, (C) MMA issue, (D) refill issue, so we can tell how much a
// TMA producer could actually recover. Leader thread 0 accumulates into the
// device-wide array and writes it out at the end; the bench reads it back via
// cuModuleGetGlobal. Not a deliverable kernel -- an instrumented v3.
__device__ unsigned long long vkop_v4_timing[8];
extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm_v4(const __half *__restrict__ A,
                             const __half *__restrict__ B, __half *__restrict__ C,
                             int M, int N, int K, int l2swiz) {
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
    if (l2swiz > 0) {
        const uint gN = gridDim.y, gM = gridDim.z, sw = (uint)l2swiz;
        if (gN > sw) {
            const uint lin = blockIdx.z * gN + blockIdx.y;
            const uint bandSz = sw * gM, band = lin / bandSz, bandN0 = band * sw;
            const uint bandW = min(sw, gN - bandN0), idx = lin - band * bandSz;
            const uint tm = idx / bandW;
            tile_m = (int)tm;
            tile_n = (int)(bandN0 + idx - tm * bandW);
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
                           tile_to_shape(UMMA::Layout_MN_SW128_Atom<Elm>{},
                                         Shape<Int<kNhalf>, Int<kBK>>{}));
    };

    __shared__ __align__(8) uint64_t mma_bar[kStages];
    __shared__ int fail_flag;
    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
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

    auto stage = [&](int k0, int p) {
        Tensor a = mkA(p);
        Tensor b = mkB(p);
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
    // Prime kStages-1 chunks (one commit group each), all in flight.
    const int prime = kStages - 1 < nchunks ? kStages - 1 : nchunks;
    for (int j = 0; j < prime; ++j) {
        stage(j * kBK, j);
        asm volatile("cp.async.commit_group;\n");
    }
    int issued = prime;

    uint32_t phase[kStages];
    for (int p = 0; p < kStages; ++p) phase[p] = 0;
    bool first = true, ok = true;
    for (int c = 0; c < nchunks && ok; ++c) {
        const int p = c % kStages;
        // Chunk c's cp.async group must have landed. Groups still in flight are
        // for chunks c+1 .. c+prime-1 (== issued-1-c of them).
        const int inflight = issued - 1 - c;
        unsigned long long t0 = timer ? clock64() : 0;
        switch (inflight) {
            case 0: asm volatile("cp.async.wait_group 0;\n"); break;
            case 1: asm volatile("cp.async.wait_group 1;\n"); break;
            case 2: asm volatile("cp.async.wait_group 2;\n"); break;
            case 3: asm volatile("cp.async.wait_group 3;\n"); break;
            default: asm volatile("cp.async.wait_group 4;\n"); break;
        }
        __syncthreads();
        cluster_sync(); // peer's half of chunk c in smem
        unsigned long long t1 = timer ? clock64() : 0;
        if (timer) tmA += t1 - t0;  // data-arrival + syncthreads + cluster_sync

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
        unsigned long long t2 = timer ? clock64() : 0;
        if (timer) tmC += t2 - t1;  // MMA issue

        // Refill: stage chunk `issued` into slot issued%kStages, which was last
        // consumed by chunk issued-kStages; its MMA must be done before overwrite.
        if (issued < nchunks) {
            const int slot = issued % kStages;
            const int prevchunk = issued - kStages;
            if (prevchunk >= 0) {
                if (!wait_bar(sm_u(&mma_bar[slot]), phase[slot])) { ok = false; break; }
                phase[slot] ^= 1;
            }
            stage(issued * kBK, slot);
            asm volatile("cp.async.commit_group;\n");
            ++issued;
        }
        unsigned long long t3 = timer ? clock64() : 0;
        if (timer) tmD += t3 - t2;  // refill issue
    }
    // Final MMA (last chunk) must finish before the TMEM readback.
    if (ok) {
        const int lastp = (nchunks - 1) % kStages;
        if (!wait_bar(sm_u(&mma_bar[lastp]), phase[lastp])) ok = false;
    }
    if (!ok) fail_flag = 1;
    __syncthreads();
    if (fail_flag) return;
    if (timer) {
        vkop_v4_timing[0] = tmA;                          // data-arrival + sync
        vkop_v4_timing[1] = tmC;                          // MMA issue
        vkop_v4_timing[2] = tmD;                          // refill issue
        vkop_v4_timing[3] = (unsigned long long)nchunks; // chunk count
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
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm_v3(const __half *, const __half *,
                                                        __half *, int, int, int, int) {}
#endif
