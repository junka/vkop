#include <cstdint>
#include <cstdio>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ unsigned sm_u(const void*p){return(unsigned)__cvta_generic_to_shared(p);}
// tcgen05.alloc is warp-wide (.sync.aligned): exactly one full warp must run it.
extern "C" __global__ void __launch_bounds__(128)
vkop_tc_alloc(int* out) {
    __shared__ __align__(8) unsigned tmem[1];
    int tid=threadIdx.x;
    if(tid==0) out[0]=10;
    __syncthreads();
    if(tid<32){ // warp 0, all lanes
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"::"r"(sm_u(tmem)),"r"(32));
    }
    __syncthreads();
    if(tid==0) out[1]=20;
    unsigned taddr=tmem[0];
    if(tid==0) out[2]=(int)taddr;
    __syncthreads();
    if(tid<32){
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"::"r"(taddr),"r"(32));
    }
    if(tid==0) out[3]=30;
}
#else
extern "C" __global__ void vkop_tc_alloc(int* out){ out[0]=-1; }
#endif
