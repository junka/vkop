// Stage-1 cluster smoke test: NO tcgen05, NO TMA. Proves only that the launch
// layer can start a 2-CTA cluster and that the cluster identity registers and
// the cluster barrier behave. If this hangs or faults, the 2SM route is blocked
// at the launch layer and nothing should be built on top of it.
//
// Host and device are ONE translation unit: the kernel is compiled into the
// executable, so there is no separate .cubin to build first. That split is what
// let the kernel source be deleted while this driver still referenced it.
//
//   cluster_probe [gridx] [clusterx]
//   defaults: grid 4, cluster 2.  gridx must be a multiple of clusterx.
//
// X-compile (x86 host -> Thor), then scp and run:
//   $SDK/bin/nvcc -ccbin aarch64-linux-gnu-g++ -arch=sm_101a -std=c++17 \
//     -o cluster_probe cluster_probe.cu -L$SDK/targets/aarch64-linux/lib -lcuda
//
// The kernel is arch-neutral (cluster identity + barrier only), so a plain
// `nvcc -arch=sm_89` build runs it on an Ada host as well.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

extern "C" __global__ void __launch_bounds__(128)
vkop_cluster_probe(int *out) {
    // Cluster rank within the cluster (0 or 1), and the cluster id.
    unsigned crank, cid;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cid));

    // Cluster-wide barrier: arrive then wait. Both CTAs must be co-resident, so
    // if clusters do not work this never completes.
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    // One thread per CTA records its identity.
    if (threadIdx.x == 0) {
        out[blockIdx.x] = (int)((crank << 24) | (cid & 0xFFFF));
        out[blockIdx.x] |= (blockIdx.x << 16);
    }
}

#define CK(x) do{cudaError_t e_=(x);if(e_){printf("CUDA %s=%d (%s) line %d\n",#x,(int)e_,cudaGetErrorString(e_),__LINE__);return 1;}}while(0)

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int gridx = argc > 1 ? atoi(argv[1]) : 4;
    int clx = argc > 2 ? atoi(argv[2]) : 2;
    if (clx <= 0 || gridx % clx) {
        printf("gridx (%d) must be a positive multiple of clusterx (%d)\n",
               gridx, clx);
        return 1;
    }

    int *dout = nullptr;
    CK(cudaMalloc(&dout, gridx * sizeof(int)));
    CK(cudaMemset(dout, 0xff, gridx * sizeof(int)));

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(gridx, 1, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = nullptr;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = (unsigned)clx;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t lr =
        cudaLaunchKernelEx(&cfg, vkop_cluster_probe, (int *)dout);
    printf("cudaLaunchKernelEx grid=%d cluster=%d -> %d (%s)\n", gridx, clx,
           (int)lr, cudaGetErrorString(lr));
    if (lr) return 2;

    cudaError_t wr = cudaDeviceSynchronize();
    if (wr) { printf("sync -> %d (%s)\n", (int)wr, cudaGetErrorString(wr)); return 3; }

    int *h = (int *)malloc(gridx * sizeof(int));
    CK(cudaMemcpy(h, dout, gridx * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < gridx; ++i) {
        int crank = (h[i] >> 24) & 0xFF;
        int cid = h[i] & 0xFFFF;
        int bx = (h[i] >> 16) & 0xFF;
        printf("  block %d: raw=0x%08x clusterrank=%d clusterid=%d blockidx=%d\n",
               i, (unsigned)h[i], crank, cid, bx);
    }
    printf("CLUSTER PROBE OK (rendezvous completed)\n");
    free(h);
    cudaFree(dout);
    return 0;
}
