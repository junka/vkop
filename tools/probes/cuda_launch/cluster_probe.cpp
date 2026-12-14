// Host side of the cluster smoke test. Loads cluster_probe.cubin via libcuda and
// launches it with a cluster dimension, using cuLaunchKernelEx + the
// CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION attribute. Prints per-CTA rank/cluster
// id and validates the cluster barrier did not hang.
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)

int main(int argc, char **argv) {
    const char *cub = argc > 1 ? argv[1] : "cluster_probe.cubin";
    int gridx = argc > 2 ? atoi(argv[2]) : 4;   // must be a multiple of cluster x
    int clx = argc > 3 ? atoi(argv[3]) : 2;

    DRV(cuInit(0));
    CUdevice dev; DRV(cuDeviceGet(&dev, 0));
    CUcontext ctx; DRV(cuCtxCreate(&ctx, 0, dev));
    CUmodule mod; DRV(cuModuleLoad(&mod, cub));
    CUfunction fn; DRV(cuModuleGetFunction(&fn, mod, "vkop_cluster_probe"));

    int *dout; DRV(cuMemAlloc((CUdeviceptr *)&dout, gridx * sizeof(int)));
    DRV(cuMemsetD8((CUdeviceptr)dout, 0xff, gridx * sizeof(int)));

    // cluster dims must be a divisor of the grid.
    CUlaunchAttribute attr[1];
    attr[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attr[0].value.clusterDim.x = (unsigned)clx;
    attr[0].value.clusterDim.y = 1;
    attr[0].value.clusterDim.z = 1;
    CUlaunchConfig cfg;
    cfg.gridDimX = gridx; cfg.gridDimY = 1; cfg.gridDimZ = 1;
    cfg.blockDimX = 128; cfg.blockDimY = 1; cfg.blockDimZ = 1;
    cfg.sharedMemBytes = 0;
    cfg.hStream = 0;
    cfg.attrs = attr; cfg.numAttrs = 1;

    void *params[] = {&dout};
    CUresult lr = cuLaunchKernelEx(&cfg, fn, params, nullptr);
    printf("cuLaunchKernelEx grid=%d cluster=%d -> %d\n", gridx, clx, (int)lr);
    if (lr) return 2;
    DRV(cuCtxSynchronize());

    int *h = (int *)malloc(gridx * sizeof(int));
    DRV(cuMemcpyDtoH(h, (CUdeviceptr)dout, gridx * sizeof(int)));
    for (int i = 0; i < gridx; ++i) {
        int crank = (h[i] >> 24) & 0xFF;
        int cid = h[i] & 0xFFFF;
        int bx = (h[i] >> 16) & 0xFF;
        printf("  block %d: raw=0x%08x clusterrank=%d clusterid=%d blockidx=%d lowbit=%d\n",
               i, (unsigned)h[i], crank, cid, bx, h[i] & 1);
    }
    printf("CLUSTER PROBE OK (rendezvous completed)\n");
    return 0;
}
