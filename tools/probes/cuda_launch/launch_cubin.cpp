// Host launcher: load a cubin via the CUDA driver API and time the peak kernel.
// Aarch64, so it can run on the Thor board. Takes cubin, entry, blocks, thr, iters.
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d\n",#x,(int)r_);return 1;}}while(0)

int main(int argc,char**argv){
    const char* cub=argc>1?argv[1]:"peak_cuda.cubin";
    const char* ent=argc>2?argv[2]:"_Z4peakPfi";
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
