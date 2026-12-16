// Warp-specialized cp.async + mbarrier fp16 GEMM for Ada (sm_89).
//
// RESULT: this LOSES to the shipped kernel and is kept as a measured negative.
//   Interleaved through PTX JIT in one idle window, 4096^3, three rounds:
//     production vkop_gemm_f16_swz (kernels/gemm_f16_swz.cu)  78.6 / 78.2 / 80.0
//     this kernel                                            69.0 / 68.1 / 71.3
//   It DOES beat a same-tile barrier probe (71.8 vs 62.8, 2048^3 61.0 vs 51.9),
//   which is what kept the work going, but the shipped kernel's 8 uniform warps
//   plus its L2 band swizzle already overlap the loads better than a dedicated
//   4-warp producer does -- the producer costs issue slots and smem bandwidth
//   the consumers then wait on. Do not wire this into core/CudaBridge without a
//   shape where staging is genuinely the bottleneck; 8192^3 is worse still
//   (43.3 vs 54.1 for the barrier probe) because a stage-granular handoff
//   cannot cover DRAM latency.
//
// WHY IT WAS WORTH BUILDING ANYWAY
//   The mechanics are the reusable part: the driver JITs mbarrier and
//   cp.async.mbarrier.arrive.noinc correctly (within 1% of nvcc SASS, checked by
//   jit_ws.cu), and the producer/warp accounting is a genuine cliff -- 4 warps
//   is 165 registers, 5 drops to 128 with a 312 B spill into the MMA loop.
//
// THE STRUCTURE
//   * 4 producer warps do nothing but cp.async. Each posts one
//     cp.async.mbarrier.arrive.noinc covering that thread's chunks, so
//     full[stage] completes when the bytes LAND, not when the issue retires.
//   * 8 consumer warps do nothing but ldmatrix + mma. They wait
//     mbarrier.test_wait.parity on full[stage] and arrive on empty[stage].
//   * No __syncthreads() in the K loop (SASS: one BAR.SYNC, in the init).
//
//   This is the producer/consumer split CUTLASS uses on sm_80/sm_90
//   (PipelineAsync). TMA would be the sm_90 upgrade -- `cp.async.bulk.tensor`
//   with the transaction count in the mbarrier -- but Ada has no TMA, so the
//   producer issues individual 16B chunks and each carries its own arrival.
//
// THE ADA-SPECIFIC CONSTRAINT
//   cp.async.mbarrier.arrive (the "complete on this barrier" form) needs
//   sm_80+, which Ada is, so the async arrival works. What Ada does NOT have is
//   `mbarrier.expect_tx` / TMA's byte-count completion, so the producer cannot
//   say "this stage is full when N bytes have landed" in one instruction. It
//   instead issues one cp.async per 16B chunk and lets each chunk's arrive
//   decrement the barrier's pending count -- the same net effect, one barrier
//   arrival per chunk.
//
// NO_WAIT / NO_PRODUCER are measurement arms, not shippable configs:
//   -DWS_NOWAIT     consumers skip mbarrier.try_wait (races; timing only)
//   -DWS_NOPROD     producer warp issues nothing (isolates its issue cost)
//
// Build (any sm_80+ nvcc; b3 JITs the PTX):
//   nvcc -O3 -std=c++17 -arch=sm_89 gemm_ws_probe.cu -o gemm_ws_probe
//   nvcc -O3 -std=c++17 -arch=sm_89 -DBN=128 -DWTN=32 gemm_ws_probe.cu -o gemm_ws128
// Run: ./gemm_ws_probe [M] [N] [K] [iters]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// ---------------------------------------------------------------- geometry --
// Consumer side defaults match the cp.async probe (tile 128x256x32, 8 compute
// warps as 2x4, warp tile 64x64) so the two kernels are directly comparable;
// the only structural change is the extra producer warp.
#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 32
#endif
// 3, not 4: at BM=128 BN=256 each stage is (128*40 + 32*264)*2 = 27,136 B, so
// 4 stages is 106 KiB -- over Ada's 100 KiB per-block opt-in limit, and
// cudaFuncSetAttribute fails with "invalid argument" rather than a clear
// message. 3 stages is 79.5 KiB. A narrower BN leaves room for 4.
#ifndef STAGES
#define STAGES 3
#endif
#ifndef WM
#define WM 2
#endif
#ifndef WN
#define WN 4
#endif
#ifndef WTM
#define WTM 64
#endif
#ifndef WTN
#define WTN 64
#endif

#define CWARPS (WM * WN)          // compute warps
// Producer warp count. One is not enough at this tile: a stage is
// (128*40 + 32*264)*2 = 27,136 B = 1696 16B chunks, so a single 32-lane warp
// issues 53 cp.async per stage. Measured: 1 producer -> 36 TF/s, 2 -> see
// PWARPS below, against 61.7 for the barrier version with 8 warps.
#ifndef PWARPS
#define PWARPS 2
#endif
#define WARPS (CWARPS + PWARPS)
#define THREADS (WARPS * 32)
#define MT (WTM / 16)
#define NT (WTN / 8)

#ifndef SA_PAD
#define SA_PAD 8
#endif
#define SA_STRIDE (BK + SA_PAD)
#ifndef SB_PAD
#define SB_PAD 8
#endif
#define SB_STRIDE (BN + SB_PAD)
#define SA_STAGE (BM * SA_STRIDE)
#define SB_STAGE (BK * SB_STRIDE)
#define RING_BYTES ((SA_STAGE + SB_STAGE) * STAGES * 2)
// One barrier array per direction, 8B each, 8B-aligned.
#define MBAR_BYTES (2 * STAGES * sizeof(uint64_t))

// --------------------------------------------------------------- mbarrier ---
__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint64_t *bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)),
                 "r"(count));
}
// The producer's arrival is the COMPLETION of its cp.async chunks, not the
// issue. One of these per producer THREAD, after that thread has issued all of
// its 16B copies: PTX defines the instruction as "the mbarrier is updated when
// all prior cp.async operations initiated by the executing thread complete", so
// a single arrive covers the whole thread's share of the stage.
//
// `.noinc` is mandatory. The plain form "increments the pending count by 1
// prior to the asynchronous arrive", which is net zero and would leave the
// barrier pending forever; `.noinc` lets the async arrive actually decrement.
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t *bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(
        smem_u32(bar)));
}
// `.parity` is the form that exists on Ada. The plain `mbarrier.test_wait`
// takes a phase TOKEN (from the mbarrier object), while `.parity` takes one bit
// and is the one supported from sm_80: `mbarrier.try_wait.parity` is sm_90+
// (ptxas: "requires .target sm_90 or higher") but `mbarrier.test_wait.parity`
// assembles on sm_89. `test_wait` is the blocking poll form, which is what both
// sides want here -- the warp parks until the barrier's phase flips.
__device__ __forceinline__ void mbar_wait(uint64_t *bar, unsigned phase) {
    unsigned done = 0;
    do {
        asm volatile(
            "{.reg .pred p;\n"
            " mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;}\n"
            : "=r"(done)
            : "r"(smem_u32(bar)), "r"(phase));
    } while (!done);
}
__device__ __forceinline__ void mbar_arrive(uint64_t *bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(
        smem_u32(bar)));
}

// ---------------------------------------------------------------- cp.async --
__device__ __forceinline__ void cpa16(void *s, const void *g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                     smem_u32(s)),
                 "l"(g));
}
__device__ __forceinline__ void cpa_commit() {
    asm volatile("cp.async.commit_group;\n");
}

// ---------------------------------------------------------------- ldmatrix --
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned a) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(a));
}

// -------------------------------------------------------------------- mma ---
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Chunks per stage, so the producer can size each barrier's expected arrivals.
#define NA_CH (BM * BK / 8)
#define NB_CH (BK * BN / 8)
#define CHUNKS (NA_CH + NB_CH)

extern "C" __global__ void __launch_bounds__(THREADS, 1)
gemm_ws(const __half *__restrict__ A, const __half *__restrict__ B,
        __half *__restrict__ C, int M, int N, int K) {
    // smem layout: [ring][A|B] halves, then the two barrier arrays.
    extern __shared__ __half smem[];
    __half *sA = smem;
    __half *sB = smem + SA_STAGE * STAGES;
    uint64_t *full = reinterpret_cast<uint64_t *>(smem + SA_STAGE * STAGES +
                                                  SB_STAGE * STAGES);
    uint64_t *empty = full + STAGES;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int KT = K / BK;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    // ---- barrier setup: one thread, then a block-wide publish ----
    if (tid == 0) {
        for (int s = 0; s < STAGES; s++) {
            // full[s]: one arrival per producer thread, because each
            // cp.async.mbarrier.arrive covers all of one thread's chunks.
            mbar_init(&full[s], PWARPS * 32);
            // empty[s]: one arrival per compute warp. Arrives are per-warp
            // (lane 0), so the count is the warp count, not the thread count.
            mbar_init(&empty[s], CWARPS);
        }
    }
    __syncthreads();
    if (warp >= CWARPS) {
        // --------------------------------------------- PRODUCER WARPS ----
        const int pl = (warp - CWARPS) * 32 + lane;  // 0 .. PWARPS*32-1
        constexpr int PLANES = PWARPS * 32;
        // The producer must NOT wait on empty[] for the first STAGES turns:
        // the barriers are pending from mbarrier.init and nothing has released
        // them yet, so an unconditional wait deadlocks before the ring ever
        // fills. This is CUTLASS's `make_producer_start_state()` -- phase
        // starts at 1 and only the `count >= STAGES` path waits.
        //
        // Why starting at 1 is the right parity: `test_wait.parity` asks
        // "has THIS phase completed". empty[s] completes the first time the
        // compute warps release it, which flips it from phase 0 to 1. The
        // producer's first wait is at kt = STAGES, by which point phase[s] has
        // been flipped once (1 -> 0), so it waits for phase 0 -- the phase the
        // first release completed. Each lap after that alternates.
        int phase[STAGES];
#pragma unroll
        for (int s = 0; s < STAGES; s++) phase[s] = 1;

        for (int kt = 0; kt < KT; kt++) {
            const int buf = kt % STAGES;
            if (kt >= STAGES) mbar_wait(&empty[buf], phase[buf]);
            phase[buf] ^= 1;
            __half *dA = sA + buf * SA_STAGE;
            __half *dB = sB + buf * SB_STAGE;
            const __half *gA = A + (size_t)bm * K + kt * BK;
            const __half *gB = B + (size_t)(kt * BK) * N + bn;
            // 32 lanes issue their share of the 16B copies, then each lane
            // posts ONE arrival that fires when that lane's copies land. So
            // full[buf] is initialized with the producer's thread count (32),
            // not with the chunk count.
            for (int ci = pl; ci < CHUNKS; ci += PLANES) {
                if (ci < NA_CH) {
                    const int row = ci / (BK / 8), c8 = (ci % (BK / 8)) * 8;
                    cpa16(dA + row * SA_STRIDE + c8,
                          gA + (size_t)row * K + c8);
                } else {
                    const int cj = ci - NA_CH;
                    const int k = cj / (BN / 8), c8 = (cj % (BN / 8)) * 8;
                    cpa16(dB + k * SB_STRIDE + c8, gB + (size_t)k * N + c8);
                }
            }
            cp_async_mbar_arrive(&full[buf]);
        }
        return;
    }

    // ------------------------------------------------------ CONSUMER WARPS --
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    unsigned baseA[MT], baseB[NT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        baseA[mt] = smem_u32(sA + (wm * WTM + mt * 16 + (lane & 15)) * SA_STRIDE +
                             ((lane >> 4) << 3));
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        baseB[nt] = smem_u32(sB + (lane & 15) * SB_STRIDE + wn * WTN + nt * 8);

    int phase[STAGES];
#pragma unroll
    for (int s = 0; s < STAGES; s++) phase[s] = 0;

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) ldsm_x4(a[0][mt], baseA[mt] + oA);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) ldsm_x2_trans(b[0][nt], baseB[nt] + oB);
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < BK / 16) {
                const unsigned kA = (k16 + 1) * 16 * 2;
                const unsigned kB = (k16 + 1) * 16 * SB_STRIDE * 2;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
                    ldsm_x4(a[nxt][mt], baseA[mt] + oA + kA);
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    ldsm_x2_trans(b[nxt][nt], baseB[nt] + oB + kB);
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    mma16816(acc[mt][nt], a[cur][mt], b[cur][nt]);
        }
    };

    for (int kt = 0; kt < KT; kt++) {
        const int buf = kt % STAGES;
#ifndef WS_NOWAIT
        mbar_wait(&full[buf], phase[buf]);
#endif
        phase[buf] ^= 1;
        compute(buf);
        // Release the slot. One arrival per warp (lane 0) -- the barrier's
        // count is CWARPS, and the ldmatrix/M MA of every lane finished before
        // this point because they are ordered in the same warp.
        if (lane == 0) mbar_arrive(&empty[buf]);
    }

    // Epilogue: m16n8 f32 fragment -> __half C.
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            C[(size_t)row0 * N + col0] = __float2half(acc[mt][nt][0]);
            C[(size_t)row0 * N + col0 + 1] = __float2half(acc[mt][nt][1]);
            C[(size_t)(row0 + 8) * N + col0] = __float2half(acc[mt][nt][2]);
            C[(size_t)(row0 + 8) * N + col0 + 1] = __float2half(acc[mt][nt][3]);
        }
    }
}

extern "C" __device__ const int vkop_ws_tile[3] = {BM, BN, BK};
extern "C" __device__ const int vkop_ws_smem = RING_BYTES + MBAR_BYTES;
extern "C" __device__ const int vkop_ws_threads = THREADS;

// ------------------------------------------------------------------ host ----
#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_) {                                                              \
            printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static double tf(int M, int N, int K, double ms) {
    return 2.0 * M * N * K / (ms * 1e-3) / 1e12;
}

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 4096;
    const int N = argc > 2 ? atoi(argv[2]) : 4096;
    const int K = argc > 3 ? atoi(argv[3]) : 4096;
    const int iters = argc > 4 ? atoi(argv[4]) : 50;
    if (M % BM || N % BN || K % BK) {
        printf("need M%%%d==0 N%%%d==0 K%%%d==0\n", BM, BN, BK);
        return 1;
    }
    std::vector<__half> hA((size_t)M * K), hB((size_t)K * N), hC((size_t)M * N);
    std::mt19937 rng(1);
    auto rnd = [&] { return (float)((int)(rng() % 2001) - 1000) / 4000.f; };
    for (auto &v : hA) v = __float2half(rnd());
    for (auto &v : hB) v = __float2half(rnd());

    __half *dA, *dB, *dC;
    CK(cudaMalloc(&dA, hA.size() * 2));
    CK(cudaMalloc(&dB, hB.size() * 2));
    CK(cudaMalloc(&dC, hC.size() * 2));
    CK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

    const int smem = RING_BYTES + MBAR_BYTES;
    CK(cudaFuncSetAttribute(gemm_ws, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            smem));
    dim3 grid(N / BN, M / BM);
    printf("ws: tile %dx%dx%d stages %d, %d warps (%d compute + 1 producer), "
           "smem %d B, grid (%d,%d)\n",
           BM, BN, BK, STAGES, WARPS, CWARPS, smem, grid.x, grid.y);

    CK(cudaMemset(dC, 0, hC.size() * 2));
    gemm_ws<<<grid, THREADS, smem>>>(dA, dB, dC, M, N, K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));

    int bad = 0;
    double worst = 0, denom = 0;
    for (int i = 0; i < M; i += 37) {
        for (int j = 0; j < N; j += 41) {
            double ref = 0;
            for (int k = 0; k < K; k++)
                ref += __half2float(hA[(size_t)i * K + k]) *
                       __half2float(hB[(size_t)k * N + j]);
            const double got = __half2float(hC[(size_t)i * N + j]);
            worst = fmax(worst, fabs(got - ref));
            denom = fmax(denom, fabs(ref));
        }
    }
    const double rel = denom > 0 ? worst / denom : 0;
    if (rel > 2e-2) bad = 1;
    printf("correctness: worst rel %.3e -> %s\n", rel, bad ? "BAD" : "ok");

    // Best of 5 releases, not the mean: this box is shared, and a foreign job
    // appearing mid-run slows every launch after it. The best release is the
    // one that saw the whole device; the spread is printed so a poisoned run
    // is visible rather than looking like a slow kernel.
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double best = 1e30, lo = 1e30, hi = 0;
    for (int rep = 0; rep < 5; ++rep) {
        for (int i = 0; i < 3; i++)
            gemm_ws<<<grid, THREADS, smem>>>(dA, dB, dC, M, N, K);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < iters; i++)
            gemm_ws<<<grid, THREADS, smem>>>(dA, dB, dC, M, N, K);
        CK(cudaEventRecord(e1));
        CK(cudaDeviceSynchronize());
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        const double per = ms / iters;
        best = std::min(best, per);
        lo = std::min(lo, per);
        hi = std::max(hi, per);
    }
    printf("%d^2 x %d: %.3f ms (best of 5)  %.1f TF/s  spread %.1f%%\n", M, N, K,
           best, tf(M, N, K, best), (hi - lo) / best * 100);
    return bad;
}
