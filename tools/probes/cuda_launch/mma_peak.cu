// TRUE tensor throughput: 8 INDEPENDENT accumulators per warp, so the MMAs are
// not a dependency chain. This is the real machine ceiling for mma.m16n8k16.
#include <cstdio>
#include <cstdlib>
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__global__ void peak_indep(float* out, int iters) {
    float d[8][4]; unsigned a[4]={threadIdx.x,1,2,3}, b[2]={4,5};
    #pragma unroll
    for(int i=0;i<8;i++){d[i][0]=d[i][1]=d[i][2]=d[i][3]=0;}
    for (int it=0; it<iters; ++it)
      #pragma unroll
      for(int i=0;i<8;i++) mma(d[i],a,b);
    float s=0; for(int i=0;i<8;i++) s+=d[i][0]+d[i][1]+d[i][2]+d[i][3];
    if (threadIdx.x==999) out[0]=s;
}
int main(int argc,char**argv){
    int blocks=argc>1?atoi(argv[1]):192, thr=argc>2?atoi(argv[2]):256, iters=argc>3?atoi(argv[3]):100000;
    float* out; cudaMalloc(&out,4);
    cudaEvent_t t0,t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    peak_indep<<<blocks,thr>>>(out,iters); cudaDeviceSynchronize();
    cudaEventRecord(t0); peak_indep<<<blocks,thr>>>(out,iters); cudaEventRecord(t1);
    cudaEventSynchronize(t1); float ms; cudaEventElapsedTime(&ms,t0,t1);
    double warps=(double)blocks*thr/32, mmas=warps*iters*8, flops=mmas*4096;
    printf("blocks=%d thr=%d: %.1f TFLOP/s (independent accumulators)\n",blocks,thr,flops/ms/1e9);
    return 0;
}
