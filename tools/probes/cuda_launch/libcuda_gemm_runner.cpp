// Demonstrate the libcuda fallback payload: run the SHIPPED cp.async GEMM
// (gemm_f16_swz) through a libcuda context at STAGES=3 (48 KiB, the NVX cap)
// and STAGES=4 (64 KiB, only libcuda's 228 KiB allows), and verify bit-exact.
// This is the concrete case the NVX path cannot do: a deeper pipeline.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)

// value witness: v(j) = ((j % 7) - 3) as used by the probe pattern.
static float wpat(int j){ return (float)((j % 7) - 3); }

int main(int argc,char**argv){
  const char* cub = argc>1?argv[1]:"gemm_swz_s3.cubin";
  int M=argc>2?atoi(argv[2]):512, N=argc>3?atoi(argv[3]):512, K=argc>4?atoi(argv[4]):512;
  int KS=1; int l2=argc>5?atoi(argv[5]):0;
  DRV(cuInit(0));
  CUdevice dev; DRV(cuDeviceGet(&dev,0));
  CUcontext ctx;
  DRV(cuDevicePrimaryCtxRetain(&ctx, dev));   // CUDA 13: cuCtxCreate is v4
  DRV(cuCtxSetCurrent(ctx));                   // make it current or cuModuleLoad = INVALID_CONTEXT
  CUmodule mod; DRV(cuModuleLoad(&mod,cub));
  CUfunction fn; DRV(cuModuleGetFunction(&fn,mod,"vkop_gemm_f16_swz"));
  // opt in to the full 228 KiB dynamic smem (the point of this path)
  DRV(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,65536));
  int shmem=0; cuFuncGetAttribute(&shmem,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,fn);
  printf("max dynamic smem now = %d\n",shmem);

  size_t aN=(size_t)M*K, bN=(size_t)K*N, cN=(size_t)M*N;
  std::vector<__half> hA(aN), hB(bN); std::vector<__half> hC(cN);
  for(size_t i=0;i<aN;i++) hA[i]=__float2half(1.0f);            // A all ones
  for(int k=0;k<K;k++) for(int j=0;j<N;j++) hB[(size_t)k*N+j]=__float2half(wpat(j)); // B[k][j]
  CUdeviceptr dA,dB,dC,dWs;
  DRV(cuMemAlloc(&dA,aN*2)); DRV(cuMemAlloc(&dB,bN*2)); DRV(cuMemAlloc(&dC,cN*2));
  DRV(cuMemAlloc(&dWs,(size_t)KS*M*N*4));
  DRV(cuMemcpyHtoD(dA,hA.data(),aN*2)); DRV(cuMemcpyHtoD(dB,hB.data(),bN*2));
  DRV(cuMemsetD8(dC,0,cN*2));

  int KTP=(K+32-1)/32;
  void* params[]={&dA,&dB,&dWs,&dC,&M,&N,&K,&KTP,&KS,&l2};
  int T=4*32; // WARPS(4) * 32
  CUresult lr=cuLaunchKernel(fn,N/128,M/128,1,T,1,1,65536,0,params,0);
  printf("launch=%d\n",(int)lr);
  DRV(cuCtxSynchronize());
  DRV(cuMemcpyDtoH(hC.data(),dC,cN*2));
  // expect C[m][j] = K * wpat(j)
  int bad=0; double maxe=0;
  for(int m=0;m<M;m++) for(int j=0;j<N;j++){
    float want=(float)K*wpat(j); float got=__half2float(hC[(size_t)m*N+j]);
    double e=std::fabs(got-want); if(e>maxe)maxe=e; if(e>0.05f)bad++;
  }
  printf("%s  M=%d N=%d K=%d KS=%d : bad=%d maxerr=%.4f\n",cub,M,N,K,KS,bad,maxe);
  // Time the same shape over the SAME cudaMalloc'd buffers, so the number is
  // comparable to the bridge's dmabuf-imported launch: if they differ, the
  // import path (Tegra sysmem) is the cost, not the kernel.
  {
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    int reps=20; float best=1e9f;
    for(int r=0;r<reps;r++){
      cudaEventRecord(e0);
      cuLaunchKernel(fn,N/128,M/128,1,T,1,1,65536,0,params,0);
      cudaEventRecord(e1); cudaEventSynchronize(e1);
      float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<best)best=ms;
    }
    double tf=2.0*M*N*K/best/1e9;
    printf("TIMING cudaMalloc %dx%dx%d: %.3f ms %.1f TF/s (min of %d)\n",
           M,N,K,best,tf,reps);
  }
  return bad?3:0;
}
