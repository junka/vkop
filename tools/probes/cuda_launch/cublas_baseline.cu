// What does cuBLAS actually reach on this Ada for the shapes we care about?
// That is the "ceiling" the CUDA-bridge GEMM must be judged against.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>

#define CK(x) do{cudaError_t e_=(x);if(e_){printf("CUDA %s\n",cudaGetErrorString(e_));return 1;}}while(0)
#define CB(x) do{cublasStatus_t s_=(x);if(s_){printf("CUBLAS %d\n",(int)s_);return 1;}}while(0)

int main(int argc, char**argv) {
  int M=argc>1?atoi(argv[1]):4096, N=argc>2?atoi(argv[2]):4096, K=argc>3?atoi(argv[3]):4096;
  int iters=argc>4?atoi(argv[4]):50;
  cublasHandle_t h; CB(cublasCreate(&h));
  float one=1.f, zero=0.f;
  __half *A,*B,*C; float *Cf;
  CK(cudaMalloc(&A,(size_t)M*K*2)); CK(cudaMalloc(&B,(size_t)K*N*2));
  // C fp16 out (typical for inference), and also test fp32 accumulate out
  CK(cudaMalloc(&C,(size_t)M*N*2)); CK(cudaMalloc(&Cf,(size_t)M*N*4));
  CK(cudaMemset(A,0,(size_t)M*K*2)); CK(cudaMemset(B,0,(size_t)K*N*2));

  cudaEvent_t t0,t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
  auto bench=[&](const char*name,bool cf32){
    // warmup
    for(int w=0;w<3;w++){
      if(cf32) CB(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&one,B,CUDA_R_16F,N,A,CUDA_R_16F,K,&zero,Cf,CUDA_R_32F,N,CUDA_R_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      else     CB(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&one,B,CUDA_R_16F,N,A,CUDA_R_16F,K,&zero,C ,CUDA_R_16F,N,CUDA_R_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    cudaEventRecord(t0);
    for(int i=0;i<iters;i++){
      if(cf32) cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&one,B,CUDA_R_16F,N,A,CUDA_R_16F,K,&zero,Cf,CUDA_R_32F,N,CUDA_R_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      else     cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&one,B,CUDA_R_16F,N,A,CUDA_R_16F,K,&zero,C ,CUDA_R_16F,N,CUDA_R_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms,t0,t1); ms/=iters;
    double tf=2.0*M*N*K/ms/1e9;
    printf("cuBLAS fp16 %-6s M=%5d N=%5d K=%5d: %8.3f ms  %7.1f TF/s\n",name,M,N,K,ms,tf);
    return 0;
  };
  bench("f16out",false);
  bench("f32out",true);

  // int8
  int8_t *A8,*B8; int32_t *C8;
  CK(cudaMalloc(&A8,(size_t)M*K)); CK(cudaMalloc(&B8,(size_t)K*N)); CK(cudaMalloc(&C8,(size_t)M*N*4));
  cudaMemset(A8,0,(size_t)M*K); cudaMemset(B8,0,(size_t)K*N);
  int32_t ione=1,izero=0;
  for(int w=0;w<3;w++) cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&ione,B8,CUDA_R_8I,N,A8,CUDA_R_8I,K,&izero,C8,CUDA_R_32I,N,CUDA_R_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  cudaEventRecord(t0);
  for(int i=0;i<iters;i++) cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&ione,B8,CUDA_R_8I,N,A8,CUDA_R_8I,K,&izero,C8,CUDA_R_32I,N,CUDA_R_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  cudaEventRecord(t1); cudaEventSynchronize(t1);
  { float ms; cudaEventElapsedTime(&ms,t0,t1); ms/=iters;
    printf("cuBLAS int8   M=%5d N=%5d K=%5d: %8.3f ms  %7.1f TF/s\n",M,N,K,ms,2.0*M*N*K/ms/1e9); }
  return 0;
}
