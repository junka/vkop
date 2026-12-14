// Host driver for the minimal 2-CTA-cluster cta_group::2 UMMA probe. Launches
// vkop_umma2sm_probe as ONE 2-CTA cluster (grid=(2,1,1), cluster=(2,1,1)),
// computes a 256x256 fp16 GEMM over K=64 and checks C against a CPU reference.
// If this passes, the 2-SM MMA + multicast-commit + per-CTA TMEM readback all
// work and the full 256x512 pipelined GEMM can be built on top.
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
