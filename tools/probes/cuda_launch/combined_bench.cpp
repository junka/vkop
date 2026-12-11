// Clock-controlled comparison: cuBLAS (tcgen05 path via libcuda) vs a plain
// mma.sync (HMMA) kernel, interleaved round-robin in ONE process so both see
// the same SM clock on this thermally-throttled shared part. Reports min per
// kernel. This is the honest compute-ceiling gap.
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>

#define DRV(x) do{CUresult r_=(x);if(r_){printf("CU %s=%d\n",#x,(int)r_);return 1;}}while(0)
#define CB(x) do{cublasStatus_t s_=(x);if(s_){printf("CUBLAS %d\n",(int)s_);return 1;}}while(0)

int main(int c,char**v){
  int M=c>1?atoi(v[1]):4096, N=c>2?atoi(v[2]):4096, K=c>3?atoi(v[3]):4096;
  int reps=c>4?atoi(v[4]):12;

  // --- cuBLAS setup ---
  cublasHandle_t h; CB(cublasCreate(&h));
  float one=1.f, zero=0.f;
  __half *A,*B,*C;
  if(cudaMalloc(&A,(size_t)M*K*2)) {printf("malloc A\n");return 1;}
  if(cudaMalloc(&B,(size_t)K*N*2)) {printf("malloc B\n");return 1;}
  if(cudaMalloc(&C,(size_t)M*N*2)) {printf("malloc C\n");return 1;}
  cudaMemset(A,0,(size_t)M*K*2); cudaMemset(B,0,(size_t)K*N*2);
  auto cublas_run=[&]{
    cublasStatus_t s_=cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&one,B,CUDA_R_16F,N,A,CUDA_R_16F,K,&zero,C,CUDA_R_16F,N,CUDA_R_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if(s_) printf("CUBLAS %d\n",(int)s_);
  };

  // --- mma.sync peak kernel via driver API ---
  DRV(cuInit(0)); CUdevice dev; DRV(cuDeviceGet(&dev,0));
  CUcontext ctx; DRV(cuCtxCreate(&ctx,0,dev));
  CUmodule mod; DRV(cuModuleLoad(&mod,"peak_cuda.cubin"));
  CUfunction fn; DRV(cuModuleGetFunction(&fn,mod,"_Z4peakPfi"));
  CUdeviceptr pout; DRV(cuMemAlloc(&pout,4));
  int iters=60000;
  void* pp[]={&pout,&iters};
  int blocks=28, thr=256;
  auto peak_run=[&]{ cuLaunchKernel(fn,blocks,1,1,thr,1,1,0,0,pp,0); };

  // warm both
  for(int w=0;w<3;w++){ cublas_run(); peak_run(); }
  cudaDeviceSynchronize();

  // interleave: per rep, time cublas and peak with events, same clock window
  double bestCb=1e9, bestPk=1e9;
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  for(int r=0;r<reps;r++){
    cudaEventRecord(e0);
    cublas_run();
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<bestCb)bestCb=ms;

    cudaEventRecord(e0);
    peak_run();
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms,e0,e1); if(ms<bestPk)bestPk=ms;
  }
  double cbTf=2.0*M*N*K/bestCb/1e9;
  double warps=(double)blocks*thr/32.0;
  double pkTf=warps*iters*8.0*4096.0/bestPk/1e9;
  printf("interleaved, same clock window (%d reps, min):\n", reps);
  printf("  cuBLAS f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n",M,N,K,bestCb,cbTf);
  printf("  mma.sync peak (%d blk): %8.3f ms  %6.1f TF/s\n",blocks,bestPk,pkTf);
  printf("  ratio cuBLAS/mma.sync = %.2fx\n", cbTf/pkTf);
  return 0;
}
