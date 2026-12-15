// Host launcher: load a cubin via the CUDA driver API and time a kernel whose
// body is mma_peak's 8 independent accumulator chains (NW=8 below). Aarch64, so
// it can run on the Thor board. Takes cubin, entry, blocks, thr, iters.
//
// To make the default work, emit the cubin from mma_peak.cu:
//   nvcc -cubin -arch=sm_101a mma_peak.cu -o mma_peak.cubin
//   ./launch_cubin mma_peak.cubin _Z10peak_indepPfi
// (The old default, peak_cuda.cubin with _Z4peakPfi, has no source left in the
// tree -- that kernel is peak_indep in mma_peak.cu now, under the name above.)
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d\n",#x,(int)r_);return 1;}}while(0)

int main(int argc,char**argv){
    const char* cub=argc>1?argv[1]:"mma_peak.cubin";
    const char* ent=argc>2?argv[2]:"_Z10peak_indepPfi";
    int blocks=argc>3?atoi(argv[3]):28;
    int thr=argc>4?atoi(argv[4]):256;
    int iters=argc>5?atoi(argv[5]):100000;
    DRV(cuInit(0));
    CUdevice dev; DRV(cuDeviceGet(&dev,0));
    CUcontext ctx; DRV(cuCtxCreate(&ctx,0,dev));
    CUmodule mod; DRV(cuModuleLoad(&mod,cub));
    CUfunction fn; DRV(cuModuleGetFunction(&fn,mod,ent));
    CUdeviceptr out; DRV(cuMemAlloc(&out,4));
    void* params[]={&out,&iters};
    // warmup
    for(int w=0;w<5;w++) DRV(cuLaunchKernel(fn,blocks,1,1,thr,1,1,0,0,params,0));
    DRV(cuCtxSynchronize());
    CUevent e0,e1; cuEventCreate(&e0,0); cuEventCreate(&e1,0);
    float best=1e9f;
    for(int r=0;r<5;r++){
        cuEventRecord(e0,0);
        for(int i=0;i<3;i++) DRV(cuLaunchKernel(fn,blocks,1,1,thr,1,1,0,0,params,0));
        cuEventRecord(e1,0); DRV(cuEventSynchronize(e1));
        float ms; cuEventElapsedTime(&ms,e0,e1); ms/=3.f;
        if(ms<best) best=ms;
    }
    double warps=(double)blocks*thr/32.0;
    // kernel hardcodes NW=8 chains
    double mmas=warps*iters*8.0;
    printf("blocks=%3d thr=%3d iters=%d: %.4f ms  %.1f TF/s\n",
           blocks,thr,iters,best,mmas*4096.0/best/1e9);
    return 0;
}
