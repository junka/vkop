// Paired (interleaved) A/B of two GEMM PTX arms in ONE process.
//
// Why a separate driver: on b3 the SM clock sits anywhere between 1500 and 3105
// MHz depending on what else is running, and a cross-process A/A run measured
// +27 %. Numbers taken in different windows are therefore not comparable, and
// that has already produced two wrong conclusions here (a "WS is +61 %" that was
// really -12 %, and a "JIT is 40 % slower than cubin" that was really 1 %).
// The only sound comparison is alternating the two arms inside one process, so
// that both see the same clock, and looking at the PER-ROUND ratio, so a slow
// window cancels out of the answer.
//
// Usage:
//   jit_pair <ptxA> <entryA> <warpsA> <ptxB> <entryB> <warpsB> \
//            <M> <N> <K> <iters> [rounds] [bnA] [bnB] [bkA] [bkB] \
//            [stagesA] [stagesB]
//
// Both arms use the production gemm_f16_swz signature and geometry:
//   A, B, W, C, M, N, K, KTP, KS, L2  with  warps * 32 threads and
//   (128*32 + 32*BN) * 3 * 2 bytes of dynamic smem.
// warpsA/warpsB are the TOTAL warps each PTX was built to run with: WARPS +
// WS_PRODUCERS, i.e. (WM*WN) + -DWS_PRODUCERS. The shipped kernel is 4, the
// side probe's shape is 12. Total, not producer count, because the compute
// warps change too when -DWM/-DWN do -- deriving it from the producer count
// launched 4 warps at a 8-compute-warp kernel and hung on a barrier that could
// never reach its arrival count. bnA/bnB are the -DBN each PTX was built with
// (default 128, the shipped tile). Dynamic smem is identical either way -- the WS barriers are static
// shared, because the in-command-buffer route caps the dynamic request at
// 49152 B, which the ring already is.
//
// Build: nvcc -O2 -std=c++17 -arch=sm_89 jit_pair.cu -lcuda -o jit_pair
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static char *read_file(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) {
        perror(p);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    const long s = ftell(f);
    fseek(f, 0, SEEK_SET);
    auto *b = static_cast<char *>(malloc(s + 1));
    if (fread(b, 1, s, f) != static_cast<size_t>(s)) exit(2);
    fclose(f);
    b[s] = 0;
    *n = s;
    return b;
}
#define CK(x)                                                                  \
    do {                                                                       \
        CUresult r_ = (x);                                                     \
        if (r_) {                                                              \
            const char *s_ = "?";                                              \
            cuGetErrorString(r_, &s_);                                         \
            printf("CU error %d (%s) at line %d\n", (int)r_, s_, __LINE__);    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static double tf(int M, int N, int K, double ms) {
    return 2.0 * M * N * K / (ms * 1e-3) / 1e12;
}

namespace {
constexpr int BK_DEFAULT = 32;
// Dynamic smem for a tile. BN, BK, BM and the stage count are all per-arm
// properties, not constants of the driver: the shipped kernel is
// 128x128x32 s3 (49152 B), the side probe was 128x256x32, and the cuBLAS-shaped
// arms add a 160-row CTA.
constexpr int smem_for(int BM, int BN, int BK, int stages) {
    return (BM * BK + BK * BN) * stages * 2;
}

struct Arm {
    const char *ptx_path = nullptr;
    const char *entry = nullptr;
    int warps = 4;
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    int threads = 0;
    int bn = 128;
    int bk = BK_DEFAULT;
    int stages = 3;   // the shipped STAGES
    int bm_n = 128;   // the BN this PTX was built with (-DBN)
    int bm_m = 128;   // the BM this PTX was built with (-DBM)
    int pad = 0;      // extra dynamic smem, JIT_PAIR_PAD_x (occupancy probe)
    int smem = 0;     // dynamic smem actually requested
    int bm_bk = BK_DEFAULT;   // the BK this PTX was built with (-DBK)
    int bm_stages = 3;        // the STAGES this PTX was built with (-DSTAGES)
    int gx = 0, gy = 0;
    int ctas_per_sm = 0;
    std::vector<double> runs;   // ms per launch, one per round
    int bad = 0;
    double worst_rel = 0;
};
} // namespace

int main(int argc, char **argv) {
    if (argc < 11) {
        printf("usage: jit_pair <ptxA> <entryA> <warpsA> <ptxB> <entryB> "
               "<warpsB> <M> <N> <K> <iters> [rounds] [bnA] [bnB]\n");
        return 2;
    }
    Arm arm[2];
    arm[0].ptx_path = argv[1];
    arm[0].entry = argv[2];
    arm[0].warps = atoi(argv[3]);
    arm[1].ptx_path = argv[4];
    arm[1].entry = argv[5];
    arm[1].warps = atoi(argv[6]);
    // Optional per-arm BN, appended so the older 11-argument invocations keep
    // meaning what they meant (both arms 128).
    if (argc > 12) arm[0].bm_n = atoi(argv[12]);
    if (argc > 13) arm[1].bm_n = atoi(argv[13]);
    if (argc > 14) arm[0].bm_bk = atoi(argv[14]);
    if (argc > 15) arm[1].bm_bk = atoi(argv[15]);
    if (argc > 16) arm[0].bm_stages = atoi(argv[16]);
    if (argc > 17) arm[1].bm_stages = atoi(argv[17]);
    // Per-arm BM, same reason as BN: the cuBLAS-shaped arm is a 160-row CTA and
    // the grid, the smem request and the cross-check all have to agree with what
    // the PTX was built as.
    if (argc > 18) arm[0].bm_m = atoi(argv[18]);
    if (argc > 19) arm[1].bm_m = atoi(argv[19]);
    const int M = atoi(argv[7]), N = atoi(argv[8]), K = atoi(argv[9]);
    const int iters = atoi(argv[10]);
    const int rounds = argc > 11 ? atoi(argv[11]) : 5;
    // M does NOT have to be a multiple of BM: the kernel stages the M-remainder
    // with cpa16_or_zero and the epilogue writes only rows_left rows, which is
    // what lets a 160-row CTA run on M=4096 (25 full tiles + a 96-row tail). The
    // old check was a leftover from before that tail path existed. N still has to
    // divide, because there is no N tail.
    for (int a = 0; a < 2; ++a) {
        if (N % arm[a].bm_n) {
            printf("arm %c: N=%d is not a multiple of its BN=%d\n", 'A' + a, N,
                   arm[a].bm_n);
            return 2;
        }
    }

    CK(cuInit(0));
    CUdevice dev;
    CK(cuDeviceGet(&dev, 0));
    char gname[128];
    CK(cuDeviceGetName(gname, sizeof(gname), dev));
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CK(cuCtxSetCurrent(ctx));
    printf("device: %s\n", gname);

    // JIT_PAIR_CUBLAS=1 replaces arm B's TIMING with cublasGemmEx (arm B's PTX
    // is still loaded, but only so the shared B operand buffer is the same one;
    // pass any valid PTX as B). See the bench section for why this lives here.
    const bool cublas_b = std::getenv("JIT_PAIR_CUBLAS") != nullptr;

    // ---- load both modules up front: the JIT cost is per process, not per arm
    size_t lens[2] = {0, 0};
    char *src[2] = {nullptr, nullptr};
    for (int a = 0; a < 2; ++a) {
        src[a] = read_file(arm[a].ptx_path, &lens[a]);
        CUresult r = cuModuleLoadDataEx(&arm[a].mod, src[a], 0, nullptr, nullptr);
        if (r) {
            const char *s = "?";
            cuGetErrorString(r, &s);
            printf("JIT REJECTED arm %c: %s -> %d (%s)\n", 'A' + a,
                   arm[a].ptx_path, (int)r, s);
            return 1;
        }
        CK(cuModuleGetFunction(&arm[a].fn, arm[a].mod, arm[a].entry));
        arm[a].threads = arm[a].warps * 32;
        if (arm[a].warps < 1 || arm[a].warps > 32) {
            printf("arm %c: warps=%d out of range\n", 'A' + a, arm[a].warps);
            return 2;
        }
        arm[a].bn = arm[a].bm_n;
        arm[a].bk = arm[a].bm_bk;
        arm[a].stages = arm[a].bm_stages;
        if (N % arm[a].bn) {
            printf("arm %c: N=%d is not a multiple of its BN=%d\n", 'A' + a, N,
                   arm[a].bn);
            return 2;
        }
        arm[a].gx = N / arm[a].bn;
        arm[a].gy = (M + arm[a].bm_m - 1) / arm[a].bm_m;
        // Occupancy control: JIT_PAIR_PAD_A / _B add bytes to the dynamic smem
        // REQUEST without the kernel touching them. That isolates "how much does
        // 1 CTA/SM cost" from "how does this variant differ", which every
        // geometry change otherwise confounds (a bigger tile changes both at
        // once). The kernel's own indexing is derived from -DBM/-DBN/-DSTAGES,
        // so padding is inert: it only moves the occupancy calculation.
        {
            char envn[32];
            snprintf(envn, sizeof(envn), "JIT_PAIR_PAD_%c", 'A' + a);
            const char *pad = std::getenv(envn);
            arm[a].pad = pad ? atoi(pad) : 0;
        }
        arm[a].smem = smem_for(arm[a].bm_m, arm[a].bn, arm[a].bk, arm[a].stages) +
                      arm[a].pad;
        CK(cuFuncSetAttribute(arm[a].fn,
                              CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                              arm[a].smem));
        // Occupancy is the first thing to check on a warp-specialized variant:
        // adding producer warps changes the CTA's register footprint, and one
        // extra warp can drop the device from 2 CTAs/SM to 1. Printing it stops
        // that from being mistaken for the cost of the schedule itself.
        CK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &arm[a].ctas_per_sm, arm[a].fn, arm[a].threads, arm[a].smem));
    }

    // ---- operands: one A and one B shared by both arms, so the only variable
    // between them is the kernel
    std::vector<__half> hA(static_cast<size_t>(M) * K),
        hB(static_cast<size_t>(K) * N);
    std::mt19937 rng(1);
    auto rnd = [&] {
        return static_cast<float>((int)(rng() % 2001) - 1000) / 4000.f;
    };
    for (auto &v : hA) v = __float2half(rnd());
    for (auto &v : hB) v = __float2half(rnd());

    CUdeviceptr dA, dB, dC;
    CK(cuMemAlloc(&dA, hA.size() * 2));
    CK(cuMemAlloc(&dB, hB.size() * 2));
    CK(cuMemAlloc(&dC, static_cast<size_t>(M) * N * 2));
    CK(cuMemcpyHtoD(dA, hA.data(), hA.size() * 2));
    CK(cuMemcpyHtoD(dB, hB.data(), hB.size() * 2));

    // KTP is the number of K tiles THIS block walks, not the tile's K width:
    // the body loops `for (n = 0; n < KTP; n++)` from blockIdx.z*KTP, so the
    // launch passes K/BK/KS. Passing the tile width instead computes 1/KS of
    // the reduction -- a wrong answer that also runs proportionally faster,
    // which is how an earlier probe "beat" the instruction ceiling at 319 TF/s.
    // KTP and the smem per arm differ if the arms' BK differ, so the arg block
    // is rebuilt per launch below.
    int32_t pM = M, pN = N, pK = K, pKS = 1, pL2 = 0;
    auto launch = [&](Arm &a) {
        int32_t ktp = K / a.bk;
        void *args[] = {&dA, &dB, &dB, &dC, &pM, &pN, &pK, &ktp, &pKS, &pL2};
        return cuLaunchKernel(a.fn, a.gx, a.gy, 1, a.threads, 1, 1,
                              a.smem, nullptr, args, nullptr);
    };
    auto sync_run = [&](Arm &a, int n) {
        for (int i = 0; i < n; ++i) {
            CUresult r = launch(a);
            if (r) {
                const char *s = "?";
                cuGetErrorString(r, &s);
                printf("launch failed: %d (%s)\n", (int)r, s);
                return false;
            }
        }
        CUresult r = cuCtxSynchronize();
        if (r) {
            const char *s = "?";
            cuGetErrorString(r, &s);
            printf("sync failed: %d (%s)\n", (int)r, s);
            return false;
        }
        return true;
    };

    // ---- correctness per arm, against a sampled scalar reference
    for (int a = 0; a < 2; ++a) {
        CK(cuMemsetD8(dC, 0, static_cast<size_t>(M) * N * 2));
        if (!sync_run(arm[a], 1)) return 1;
        std::vector<__half> hC(static_cast<size_t>(M) * N);
        CK(cuMemcpyDtoH(hC.data(), dC, hC.size() * 2));
        double worst = 0, denom = 0;
        for (int i = 0; i < M; i += 61) {
            for (int j = 0; j < N; j += 67) {
                double ref = 0;
                for (int k = 0; k < K; k++)
                    ref += __half2float(hA[static_cast<size_t>(i) * K + k]) *
                           __half2float(hB[static_cast<size_t>(k) * N + j]);
                const double got =
                    __half2float(hC[static_cast<size_t>(i) * N + j]);
                worst = fmax(worst, fabs(got - ref));
                denom = fmax(denom, fabs(ref));
            }
        }
        arm[a].worst_rel = denom > 0 ? worst / denom : 0;
        arm[a].bad = !(denom > 0 && arm[a].worst_rel < 2e-2);
        printf("arm %c: %-24s warps=%2d  CTA/SM=%d (=> %2d warps/SM)  rel "
               "%.3e -> %s\n",
               'A' + a, arm[a].ptx_path, arm[a].threads / 32,
               arm[a].ctas_per_sm, arm[a].ctas_per_sm * arm[a].threads / 32,
               arm[a].worst_rel, arm[a].bad ? "BAD" : "ok");
        // Per-64x64-quadrant error: a wrong answer confined to one quadrant (one
        // compute warp) reads very differently from one that is wrong
        // everywhere (the staging, or the handoff).
        for (int qm = 0; qm < 2; ++qm) {
            for (int qn = 0; qn < 2; ++qn) {
                double w = 0, d = 0;
                for (int i = qm * 64; i < qm * 64 + 64 && i < M; i += 7) {
                    for (int j = qn * 64; j < qn * 64 + 64 && j < N; j += 7) {
                        double ref = 0;
                        for (int k = 0; k < K; k++)
                            ref += __half2float(hA[(size_t)i * K + k]) *
                                   __half2float(hB[(size_t)k * N + j]);
                        w = fmax(w, fabs(
                                        __half2float(hC[(size_t)i * N + j]) -
                                        ref));
                        d = fmax(d, fabs(ref));
                    }
                }
                printf("   quadrant m[%3d..%3d) n[%3d..%3d): rel %.3e\n",
                       qm * 64, qm * 64 + 64, qn * 64, qn * 64 + 64,
                       d > 0 ? w / d : 0);
            }
        }
    }
    if (arm[0].bad || (!cublas_b && arm[1].bad)) {
        // JIT_PAIR_ALLOW_BAD=1 is for diagnostics-only arms (a kernel built with
        // WS_NOWAIT, which deliberately skips the consumer's wait). Timing a
        // wrong kernel is meaningless as a result but tells you what the correct
        // one has to beat.
        const char *allow = std::getenv("JIT_PAIR_ALLOW_BAD");
        if (!allow || allow[0] != '1') {
            printf("REFUSING TO TIME A WRONG KERNEL\n");
            return 1;
        }
        printf("WARNING: timing a kernel that did not verify "
               "(JIT_PAIR_ALLOW_BAD=1) -- the numbers are an upper bound on a "
               "schedule, not a result\n");
    }

    // ---- optional: arm B IS cuBLAS, timed in the same process --------------
    //
    // Cross-process comparison has repeatedly produced wrong conclusions on
    // this shared box (the clock swings 210 <-> 2205 MHz between runs), so the
    // only trustworthy "how far from cuBLAS are we" number is one where both
    // arms are timed alternately in one process, exactly as arm-vs-arm is.
    // JIT_PAIR_CUBLAS=1 makes arm B a cublasGemmEx call on the same operands.
    cublasHandle_t cb = nullptr;
    if (cublas_b) {
        if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) {
            printf("cublasCreate failed\n");
            return 1;
        }
        cublasSetPointerMode(cb, CUBLAS_POINTER_MODE_HOST);
        // Pin the handle to the same stream the cuEvent pair records on. Without
        // this the handle uses the legacy default stream while the events sit on
        // the per-thread default stream, the interval can close before the work
        // is accounted for, and cuBLAS reads low (76.7 TF/s against its own
        // 96.6 measured standalone). B300-style boxes make this silent.
        cublasSetStream(cb, nullptr);
        // f16 in, f16 out on the same row-major buffers. cuBLAS is column-major,
        // so C = A*B in row-major is C^T = B^T*A^T in column-major: swap the
        // roles (the N x M view) exactly as cublas_baseline.cu does.
        arm[1].ctas_per_sm = 0;   // not a function: no occupancy to report
    }
    float cb_one = 1.f, cb_zero = 0.f;
    auto launch_cublas = [&]() {
        // Column-major: C(N x M) = B^T(N x K) * A^T(K x M).
        cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &cb_one,
                     (const void *)dB, CUDA_R_16F, N, (const void *)dA,
                     CUDA_R_16F, K, &cb_zero, (void *)dC, CUDA_R_16F, N,
                     CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };

    // ---- warm up both, then interleave
    for (int a = 0; a < 2; ++a) {
        if (cublas_b && a == 1) {
            for (int i = 0; i < 3; ++i) launch_cublas();
            CK(cuStreamSynchronize(nullptr));
        } else if (!sync_run(arm[a], 3)) {
            return 1;
        }
    }

    CUevent e0, e1;
    CK(cuEventCreate(&e0, 0));
    CK(cuEventCreate(&e1, 0));
    auto timed = [&](Arm &a) -> double {
        const bool is_cb = cublas_b && &a == &arm[1];
        cuEventRecord(e0, nullptr);
        for (int i = 0; i < iters; ++i) {
            if (is_cb) launch_cublas();
            else launch(a);
        }
        cuEventRecord(e1, nullptr);
        cuEventSynchronize(e1);
        float ms = 0;
        cuEventElapsedTime(&ms, e0, e1);
        return ms / iters;
    };
    for (int r = 0; r < rounds; ++r) {
        // Alternate the order each round too, so a warming/cooling trend over
        // the run does not systematically favour the arm that always goes first.
        if (r & 1) {
            arm[1].runs.push_back(timed(arm[1]));
            arm[0].runs.push_back(timed(arm[0]));
        } else {
            arm[0].runs.push_back(timed(arm[0]));
            arm[1].runs.push_back(timed(arm[1]));
        }
    }
    CK(cuEventDestroy(e0));
    CK(cuEventDestroy(e1));

    // ---- report: per-round ratio is the answer, absolute ms is context
    auto best = [](const std::vector<double> &v) {
        return *std::min_element(v.begin(), v.end());
    };
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::vector<double> ratio;
    for (int r = 0; r < rounds; ++r)
        ratio.push_back(arm[1].runs[r] / arm[0].runs[r]);   // B slower => >1

    printf("\nround |      A ms     A TF/s |      B ms     B TF/s |  B/A\n");
    for (int r = 0; r < rounds; ++r)
        printf("%5d | %9.3f %10.1f | %9.3f %10.1f | %.4f\n", r,
               arm[0].runs[r], tf(M, N, K, arm[0].runs[r]), arm[1].runs[r],
               tf(M, N, K, arm[1].runs[r]), ratio[r]);

    const double bA = best(arm[0].runs), bB = best(arm[1].runs);
    std::vector<double> sr = ratio;
    std::sort(sr.begin(), sr.end());
    printf("\nbest    A %.3f ms  %.1f TF/s | B %.3f ms  %.1f TF/s\n", bA,
           tf(M, N, K, bA), bB, tf(M, N, K, bB));
    printf("median  A %.3f ms  %.1f TF/s | B %.3f ms  %.1f TF/s\n",
           median(arm[0].runs), tf(M, N, K, median(arm[0].runs)),
           median(arm[1].runs), tf(M, N, K, median(arm[1].runs)));
    printf("B/A per round: min %.4f  median %.4f  max %.4f   (>1 means B "
           "slower)\n",
           sr.front(), sr[sr.size() / 2], sr.back());
    printf("VERDICT %dx%dx%d: %s by %.1f%% (median per-round ratio, %d rounds "
           "x %d iters)\n",
           M, N, K, sr[sr.size() / 2] > 1 ? "B slower" : "B faster",
           fabs(sr[sr.size() / 2] - 1) * 100, rounds, iters);
    return 0;
}
