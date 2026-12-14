// Stage-1 cluster smoke test: NO tcgen05, NO TMA. Proves only that libcuda on
// Thor can launch a 2-CTA cluster and that the cluster identity registers and
// the cluster barrier behave. Each CTA writes its cluster rank / ctaid to a
// distinct slot; a cluster barrier rendezvous proves both CTAs are co-resident.
// If this hangs or faults, the 2SM route is blocked at the launch layer and we
// must not build tcgen05 on top of it.
#include <cstdint>

extern "C" __global__ void __launch_bounds__(128)
vkop_cluster_probe(int *out) {
    // cluster rank within the cluster (0 or 1), and cluster id.
    uint32_t crank, cid;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cid));

    // Cluster-wide barrier: arrive then wait. smem barrier object, distributed
    // across the cluster (init by CTA0), so both CTAs rendezvous. If clusters
    // don't work this never completes.
    __shared__ __align__(8) uint64_t bar;
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::
                         "r"((uint32_t)__cvta_generic_to_shared(&bar)),
                     "r"(2) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    // One thread per CTA records identity.
    if (threadIdx.x == 0) {
        out[blockIdx.x] = (int)((crank << 24) | (cid & 0xFFFF));
        out[blockIdx.x] |= (blockIdx.x << 16);
    }
}
