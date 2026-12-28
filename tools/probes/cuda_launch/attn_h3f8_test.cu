// Standalone b3 A/B harness for the H3 fp8 self-attention kernel
// (tools/probes/cuda_launch/kernels/attn_flash_h3f8.cu) on captured H3 block
// tensors: three-kernel pipeline (row-quant Q/K, tile-transposed quant V,
// attention), interleaved same-process against the shipped bf16 flash kernel.
//
// Build (b3):
//   C=/data2/wjjdata/cuda132
//   $C/cuda_nvcc/bin/nvcc -O3 -std=c++17 -arch=sm_89 \
//     -I$C/cuda_cudart/targets/x86_64-linux/include \
//     -I$C/cuda_crt/targets/x86_64-linux/include \
//     -I$C/cuda_cccl/targets/x86_64-linux/include \
//     -I/home/wjj/vkop_cfl/tools/probes/cuda_launch/kernels \
//     -L$C/cuda_cudart/targets/x86_64-linux/lib -lcudart \
//     -DATTN_REP=1 -DATTN_WARPS=8 -DATTN_CHUNK=4 -DATTN_FLASH_M=16 -DATTN_BF16=1 \
//     attn_h3f8_test.cu -o attn_h3f8_test
// Usage: attn_h3f8_test CAPDIR NODE   (reads <NODE>_in{0,1,2}.bin, bf16)
// Result on b3, block 0 (S=75904, H=56, D=128): fp8 1946 ms vs bf16 2156 ms
// (0.903x), fp8-vs-bf16 relL2 0.89%. With the swizzle + cp.async double
// buffer + PS fold (~0.85x cumulative) the standalone harness reports fp8
// ~1730 ms vs bf16 ~2700-3000 ms (box clock drift; compare the ratio).
// Interleaved A/B: preq5 fp8 attention vs shipped bf16 flash kernel on the
// captured H3 block tensors. Same process, alternating launches, median of 9.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "attn_decode_f16.cu"
#include "attn_flash_h3f8.cu"

#define CK(x) do{cudaError_t e_=(x);if(e_!=cudaSuccess){printf("CUD err %s %d\n",cudaGetErrorString(e_),__LINE__);exit(1);}}while(0)
static float bf2f(unsigned short h){unsigned u=(unsigned)h<<16;float f;__builtin_memcpy(&f,&u,4);return f;}
int main(int argc,char**argv){
    const std::string cap=argv[1], node=argv[2];
    const int S=75904,H=56;
    const int S_stride=((S+15)/16)*16;
    const size_t nb=(size_t)S*H*D*2;
    auto load=[&](const char*tag)->unsigned short*{
        std::string p=cap+"/"+node+"_"+tag+".bin"; FILE*f=fopen(p.c_str(),"rb");
        if(!f){printf("no %s\n",p.c_str());exit(1);}
        unsigned short*d; CK(cudaMalloc(&d,nb));
        size_t done=0; const size_t chunk=256ull<<20; std::vector<unsigned char> buf(chunk);
        while(done<nb){size_t n=std::min(chunk,nb-done); if(fread(buf.data(),1,n,f)!=n)exit(1); CK(cudaMemcpy((char*)d+done,buf.data(),n,cudaMemcpyHostToDevice)); done+=n;}
        fclose(f); return d;};
    unsigned short *Q=load("in0"),*K=load("in1"),*V=load("in2");
    unsigned char *qb,*kb,*vtb; float *sq,*sk,*svtile;
    CK(cudaMalloc(&qb,(size_t)S*H*D)); CK(cudaMalloc(&kb,(size_t)S*H*D));
    CK(cudaMalloc(&vtb,(size_t)H*D*S_stride));
    CK(cudaMalloc(&sq,(size_t)S*H*4)); CK(cudaMalloc(&sk,(size_t)S*H*4));
    CK(cudaMalloc(&svtile,(size_t)(S/BC+1)*H*4));
    __nv_bfloat16 *out_f8, *out_bf; CK(cudaMalloc(&out_f8,nb)); CK(cudaMalloc(&out_bf,nb));
    auto qrun=[&](unsigned short*src,unsigned char*dst,float*sc){
        vkop_attn_h3f8_quant_rows<<<dim3(S,H),32>>>((const __nv_bfloat16*)src,dst,sc,S,H,0); CK(cudaGetLastError());};
    qrun(Q,qb,sq); qrun(K,kb,sk);
    vkop_attn_h3f8_quant_v_tile<<<dim3((S+BC-1)/BC,H),256>>>((const __nv_bfloat16*)V,vtb,svtile,S,H,S_stride);
    CK(cudaDeviceSynchronize());
    const float scale=1.0f/sqrtf(128.0f);
    const int ntiles=(S+BR-1)/BR;
    CK(cudaFuncSetAttribute(vkop_attn_flash_h3f8, cudaFuncAttributeMaxDynamicSharedMemorySize, SHM));
    auto launch_f8=[&](){ vkop_attn_flash_h3f8<<<dim3(H*ntiles),TH,SHM>>>(qb,kb,vtb,sq,sk,svtile,out_f8,H,S,S,S_stride,scale); CK(cudaGetLastError());};
    auto launch_bf=[&](){
        vkop_attn_flash_bf16<<<dim3(H*ntiles),ATTN_WARPS*32>>>(
            (const __nv_bfloat16*)Q, nullptr, nullptr, nullptr, (float*)out_bf, nullptr,
            H,H,S,D,0,(const __nv_bfloat16*)K,(const __nv_bfloat16*)V,
            S,0,1,0,scale,1.0f,0,0,nullptr,S,0,H*D,D,H*D,D,H*D,D,H*D,D,0,0,nullptr);
        CK(cudaGetLastError());};
    launch_f8(); launch_bf(); CK(cudaDeviceSynchronize());
    // accuracy: both vs each other (bf16 is ~0.2%, fp8 ~1.1% vs fp64)
    {
        const int rows[]={0,100,4096,S/2}, heads[]={0,27,55};
        std::vector<unsigned short> a(D), b(D); double d2=0,r2=0;
        for(int h:heads) for(int r:rows){
            CK(cudaMemcpy(a.data(), out_f8+((size_t)r*H+h)*D, D*2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), out_bf+((size_t)r*H+h)*D, D*2, cudaMemcpyDeviceToHost));
            for(int d=0;d<D;++d){double x=bf2f(a[d]), y=bf2f(b[d]); d2+=(x-y)*(x-y); r2+=y*y;}}
        printf("fp8 vs bf16 relL2 %.4g\n", sqrt(d2/(r2+1e-30)));
    }
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> tf, tb;
    for(int i=0;i<9;++i){
        float ms=0;
        CK(cudaEventRecord(e0)); launch_f8(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms,e0,e1)); tf.push_back(ms);
        CK(cudaEventRecord(e0)); launch_bf(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms,e0,e1)); tb.push_back(ms);
    }
    std::sort(tf.begin(), tf.end()); std::sort(tb.begin(), tb.end());
    printf("median of 9: fp8(formal) %.1f ms   bf16 %.1f ms   ratio %.3f\n", tf[4], tb[4], tf[4]/tb[4]);
    return 0;
}
