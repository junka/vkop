// Microbenchmark pair used to attribute the tcgen05 GEMM's 12 TF/s:
//   vkop_bw_copy  -- a plain float4 streaming copy, to measure the board's real
//                    achievable HBM read+write bandwidth at the current clock.
//   vkop_mma_only -- an isolated tcgen05 fp16 UMMA loop: A/B are staged into
//                    smem ONCE, then the MMA is issued `iters` times with no
//                    per-iteration load and no TMEM readback. This is the
//                    tensor-core instruction ceiling of one CTA (times the
//                    number of CTAs launched), with memory taken out of the
//                    picture entirely.
// Both are compiled to a cubin (sm_101a) and loaded via libcuda, bypassing the
// PTX JIT that refuses tcgen05. See tools/probes/cuda_launch/README.md.
#include <cstdint>
#include <cuda_fp16.h>

extern "C" __global__ void vkop_bw_copy(const float4 *__restrict__ src,
                                        float4 *__restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) dst[i] = src[i];
}

// Read-only streaming sum. The GEMM staging is read-dominated (A/B in, C out is
// tiny), so the read-only ceiling -- not the copy r+w number -- is the wall a
// well-fed GEMM actually hits. Each thread reads float4s and folds them into a
// register; a single store at the end keeps it from being optimised away.
extern "C" __global__ void vkop_bw_read(const float4 *__restrict__ src,
                                        size_t n4, float *__restrict__ out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (; i < n4; i += stride) {
        float4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    if (s == 1.2345e30f) out[0] = s; // never true; defeats DCE
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

using namespace cute;
namespace {
constexpr int kM = 128, kN = 128, kBK = 64, kThreads = 128;
using Elm = half_t;
using MmaAtom = SM100_MMA_F16BF16_SS<Elm, Elm, float, kM, kN, UMMA::Major::K,
                                     UMMA::Major::MN>;
__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
// Bounded wait (same reasoning as gemm_tcgen05.cu: never spin forever).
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
vkop_mma_only(const __half *__restrict__ A, const __half *__restrict__ B,
              __half *__restrict__ C, int iters) {
    extern __shared__ char raw[];
    Elm *sA = (Elm *)raw;
    Elm *sB = (Elm *)(raw + 128 * 64 * 2);
    const int warp = threadIdx.x >> 5;

    Tensor tA = make_tensor(make_smem_ptr(sA),
                            tile_to_shape(UMMA::Layout_K_SW128_Atom<Elm>{},
                                          Shape<Int<kM>, Int<kBK>>{}));
    Tensor tB = make_tensor(make_smem_ptr(sB),
                            tile_to_shape(UMMA::Layout_MN_SW128_Atom<Elm>{},
                                          Shape<Int<kN>, Int<kBK>>{}));

    __shared__ __align__(8) uint64_t bar;
    __shared__ int fail;
    __shared__ __align__(8) uint32_t tm[1];
    if (threadIdx.x == 0) {
        fail = 0;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&bar)));
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (warp == 0)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tm)), "r"(128) : "memory");

    // Stage A/B once (contents are irrelevant to timing; this just puts real
    // bytes in the swizzled tiles the MMA will read).
    {
        const int per = kM * kBK / kThreads;
        for (int i = 0; i < per; i += 8) {
            int idx = threadIdx.x * per + i, r = idx / kBK, c = idx % kBK;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&tA(r, c))), "l"(A + (size_t)r * kBK + c));
        }
        const int per2 = kBK * kN / kThreads;
        for (int i = 0; i < per2; i += 8) {
            int idx = threadIdx.x * per2 + i, kk = idx / kN, n = idx % kN;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                             "r"(sm_u(&tB(n, kk))), "l"(B + (size_t)kk * kN + n));
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();
    const uint32_t tmem = tm[0];

    TiledMMA mma = make_tiled_mma(MMA_Atom<MmaAtom>{}, Layout<Shape<_1, _1, _1>>{},
                                  Tile<_128, _128, _64>{});
    auto thr = mma.get_slice(threadIdx.x);
    Tensor tC = partition_fragment_C(mma, Shape<Int<kM>, Int<kN>>{});
    tC.data() = tmem;
    Tensor cA = thr.partition_fragment_A(tA);
    Tensor cB = thr.partition_fragment_B(tB);

    if (warp == 0) {
        mma.accumulate_ = UMMA::ScaleOut::One;
        const int nk = size<2>(cA); // 4 atom MMAs (K=16 each) per 64-deep tile
        for (int it = 0; it < iters; ++it)
            for (int kb = 0; kb < nk; ++kb)
                cute::gemm(mma, cA(_, _, kb), cB(_, _, kb), tC);
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        if (threadIdx.x == 0)
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one."
                         "shared::cluster.b64 [%0];\n" ::"r"(sm_u(&bar)));
        if (!wait_bar(sm_u(&bar), 0)) fail = 1;
    }
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem), "r"(128) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
    if (fail) C[0] = __float2half(-1.0f); // signal a timeout to the host
}
#else
extern "C" __global__ void vkop_mma_only(const __half *, const __half *,
                                         __half *, int) {}
#endif
