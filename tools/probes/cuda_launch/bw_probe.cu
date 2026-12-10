#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
// pure device copy to establish achievable DRAM bandwidth
__global__ void copyk(const float4*a,float4*b,size_t n){size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)b[i]=a[i];}
int main(){
  size_t bytes=1024ull*1024*1024; size_t n=bytes/16;
  float4 *a,*b; cudaMalloc(&a,bytes); cudaMalloc(&b,bytes); cudaMemset(a,1,bytes);
  dim3 g(1024), bl(256);
  for(int w=0;w<3;w++) copyk<<<(unsigned)((n+255)/256),256>>>(a,b,n);
  cudaDeviceSynchronize();
  cudaEvent_t t0,t1; cudaEventCreate(&t0);cudaEventCreate(&t1);
  cudaEventRecord(t0);
  for(int i=0;i<20;i++) copyk<<<(unsigned)((n+255)/256),256>>>(a,b,n);
  cudaEventRecord(t1); cudaEventSynchronize(t1);
  float ms; cudaEventElapsedTime(&ms,t0,t1); ms/=20;
  printf("copy: %.3f ms  %.1f GB/s (r+w)\n", ms, 2.0*bytes/ms/1e6);
  return 0;
}
