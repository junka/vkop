// Stage-2: cluster-distributed shared memory + cluster-scoped mbarrier, still
// NO tcgen05 and NO TMA. Proves the exact mechanism 2-SM UMMA depends on: CTA0
// can signal an mbarrier that lives in CTA1's shared memory through the cluster
// address space (mapa), and CTA1 can wait on it. If this hangs, the 2SM MMA
// (whose remote producer signals the consumer's smem barrier) cannot work.
#include <cstdint>

__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

extern "C" __global__ void __launch_bounds__(128)
vkop_dsmem_probe(int *out) {
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    __shared__ __align__(8) uint64_t bar;

    if (threadIdx.x == 0) {
        // count 1: a single remote arrive from CTA0 completes it.
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&bar)));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    // cluster rendezvous: both barriers initialised before anyone signals.
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    if (crank == 0) {
        if (threadIdx.x == 0) {
            // map CTA1's barrier into the cluster address space and arrive it.
            uint32_t peer_bar;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                         : "=r"(peer_bar)
                         : "r"(sm_u(&bar)), "r"(1u));
            asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0], %1;\n" ::
                             "r"(peer_bar), "r"(1u) : "memory");
            out[blockIdx.x] = 0xC0A00000;
        }
    } else {
        if (threadIdx.x == 0) {
            uint32_t p = 0;
            for (int it = 0; it < 100000 && !p; ++it)
                asm volatile("{\n\t.reg .pred P;\n\t"
                             "mbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0, "
                             "0xf4240;\n\tselp.b32 %0,1,0,P;\n\t}"
                             : "=r"(p) : "r"(sm_u(&bar)) : "memory");
            out[blockIdx.x] = 0xC1A00000 | (p & 1);
        }
    }
}
