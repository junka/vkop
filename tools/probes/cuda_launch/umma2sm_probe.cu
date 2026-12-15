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
//
// HOST AND DEVICE ARE ONE TRANSLATION UNIT. They used to be a .cpp driver plus
// a separate kernels/umma2sm_probe.cu compiled to a .cubin, and that split let
// the kernel source be deleted while the driver kept pointing at a cubin that no
// longer had a builder. The host driver is appended below the device code.
//
// This is the ONE probe that still needs CUTLASS: its A tile is K-major and its
// B tile is MN-major (UMMA::Major::MN), and the MN-major smem descriptor's
// leading/stride-byte offsets are not documented outside make_umma_desc. The
// production kernel (kernels/gemm_tcgen05_2sm_v25_nocute.cu) is K-major for both
// operands, which is why it could be de-CuTe'd and this cannot. Building it:
//   tools/probes/cuda_launch/build.sh --with-cutlass <cutlass_unpack_dir>
#include <cstdint>
#include <cuda_fp16.h>

// CuTe is INCLUDED OUTSIDE the __CUDA_ARCH__ guard: the host pass must see the
// declarations too, or nvcc emits a device stub referencing ::cute / ::cuda
// symbols the host translation unit never declared.
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

using namespace cute;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000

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

// ======================= host driver =======================
#include <cuda.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0); // unbuffered: progress must reach us even if the host later wedges
    // libcuda path (the tcgen05 instruction set is refused by the PTX JIT, so
    // the module must be SASS). build.sh emits <exe>.cubin next to the binary
    // from this same source file, so the two can never drift.
    const char *cub = argc > 1 ? argv[1] : "umma2sm_probe.cubin";
    const int M = 256, N = 256, K = 64;
    DRV(cuInit(0));
    CUdevice dev; DRV(cuDeviceGet(&dev, 0));
    CUcontext ctx; DRV(cuCtxCreate(&ctx, 0, dev));
    CUmodule mod; DRV(cuModuleLoad(&mod, cub));
    CUfunction fn; DRV(cuModuleGetFunction(&fn, mod, "vkop_umma2sm_probe"));

    // smem: A half 128*64*2=16384, B half 16384 -> pool 32768 + 1024 slack = 33792
    const int smem = 33792;
    DRV(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));

    size_t aN = (size_t)M * K, bN = (size_t)K * N, cN = (size_t)M * N;
    std::vector<__half> hA(aN), hB(bN), hC(cN);
    srand(7);
    for (size_t i = 0; i < aN; ++i) hA[i] = __float2half((float)(rand() % 100) / 100.0f - 0.5f);
    for (size_t i = 0; i < bN; ++i) hB[i] = __float2half((float)(rand() % 100) / 100.0f - 0.5f);

    CUdeviceptr dA, dB, dC;
    DRV(cuMemAlloc(&dA, aN * 2)); DRV(cuMemAlloc(&dB, bN * 2)); DRV(cuMemAlloc(&dC, cN * 2));
    DRV(cuMemcpyHtoD(dA, hA.data(), aN * 2));
    DRV(cuMemcpyHtoD(dB, hB.data(), bN * 2));
    DRV(cuMemsetD8(dC, 0, cN * 2));

    // Mapped host memory for live progress: the host can read prog[] even if the
    // kernel hangs, so a cluster deadlock is diagnosable (which CTA reached what).
    int *hProg = nullptr;
    DRV(cuMemHostAlloc((void **)&hProg, 64, CU_MEMHOSTALLOC_DEVICEMAP));
    hProg[0] = hProg[1] = 0;
    CUdeviceptr dProg = 0;
    DRV(cuMemHostGetDevicePointer((CUdeviceptr *)&dProg, hProg, 0));

    int aM = M, aN2 = N, aK = K;
    void *params[] = {&dA, &dB, &dC, &aM, &aN2, &aK, &dProg};

    CUlaunchAttribute attr[1];
    attr[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attr[0].value.clusterDim.x = 2; attr[0].value.clusterDim.y = 1; attr[0].value.clusterDim.z = 1;
    CUlaunchConfig cfg;
    cfg.gridDimX = 2; cfg.gridDimY = 1; cfg.gridDimZ = 1;
    cfg.blockDimX = 128; cfg.blockDimY = 1; cfg.blockDimZ = 1;
    cfg.sharedMemBytes = smem; cfg.hStream = 0;
    cfg.attrs = attr; cfg.numAttrs = 1;

    CUresult lr = cuLaunchKernelEx(&cfg, fn, params, nullptr);
    printf("launch=%d grid=2 cluster=2\n", (int)lr);
    if (lr) return 2;

    // Poll the mapped progress buffer for up to ~10s BEFORE synchronising, so a
    // cluster deadlock reports how far each CTA got instead of just timing out.
    // Milestones: 1 entered, 2 cluster-synced, 3 tmem-alloced, 4 staged,
    // 5 MMA issued, 6 MMA done, 60 barrier-wait timed out.
    for (int it = 0; it < 100; ++it) {
        if (hProg[0] >= 60 || hProg[1] >= 60 ||
            (hProg[0] >= 6 && hProg[1] >= 6)) break;
        usleep(100000);
    }
    printf("progress CTA0=%d CTA1=%d (1 enter,2 sync,3 tmem,4 staged,5 mma,6 done,60 wait-timeout)\n",
           hProg[0], hProg[1]);
    if (hProg[0] < 6 || hProg[1] < 6) {
        printf("STALLED before completion -- not calling sync (would hang). kill and reboot.\n");
        fflush(stdout);
        // Skip CUDA teardown (which can block in D-state on a stuck context);
        // the process exits, leaving the diagnosis in prog[].
        _exit(3);
    }
    DRV(cuCtxSynchronize());

    std::vector<__half> hCout(cN);
    DRV(cuMemcpyDtoH(hCout.data(), dC, cN * 2));

    double maxerr = 0; long bad = 0, tot = 0;
    for (int i = 0; i < M; i += 8) {
        for (int j = 0; j < N; j += 8) {
            double acc = 0;
            for (int kk = 0; kk < K; ++kk)
                acc += __half2float(hA[(size_t)i * K + kk]) * __half2float(hB[(size_t)kk * N + j]);
            double got = __half2float(hCout[(size_t)i * N + j]);
            double e = std::fabs(got - acc);
            if (e > 0.05 * std::fabs(acc) + 1.0) { bad++; if (e > maxerr) maxerr = e; }
            tot++;
        }
    }
    printf("2SM UMMA PROBE %dx%dx%d: samples=%ld bad=%ld maxerr=%.4f\n", M, N, K, tot, bad, maxerr);
    printf("sample (0,0): got=%.3f  C(128,0): got=%.3f\n",
           __half2float(hCout[0]), __half2float(hCout[(size_t)128 * N + 0]));
    return bad ? 1 : 0;
}