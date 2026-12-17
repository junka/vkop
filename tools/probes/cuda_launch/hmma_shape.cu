// Pure tensor-core throughput by instruction shape, no memory traffic at all.
//
// Question: does m16n8k16 (what this kernel issues) deliver the same MAC/s as
// m16n8k8 (what the cuBLAS kernel on b3 issues), per SM at fixed occupancy?
// Items 2 and 3 of the rewrite plan both assume it does not matter; if the two
// shapes measure the same, rewriting to m16n8k8 buys nothing.
//
// Each kernel runs LOOP iterations of a fixed block of HMMA, with no LDSM, no
// LDG, no STS, no barrier inside the loop. MACs are therefore exact:
//   k16 body: 16 mma * 16*8*16
//   k8  body: 16 mma * 16*8*8
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define LOOP 2048

__global__ void k16(const float *in, float *out) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
    unsigned b[2] = {0x3c003c00u, 0x3c003c00u};
    float d[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) d[i][j] = in[i];
    for (int it = 0; it < LOOP; it++) {
#pragma unroll
        for (int i = 0; i < 16; i++)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                  "r"(b[1]));
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    if (s == 12345.f) out[threadIdx.x] = s;
}

// Same 16 accumulators, same register pressure, half the K per instruction.
__global__ void k8(const float *in, float *out) {
    unsigned a[2] = {0x3c003c00u, 0x3c003c00u};
    unsigned b = 0x3c003c00u;
    float d[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) d[i][j] = in[i];
    for (int it = 0; it < LOOP; it++) {
#pragma unroll
        for (int i = 0; i < 16; i++)
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};\n"
                : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                : "r"(a[0]), "r"(a[1]), "r"(b));
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    if (s == 12345.f) out[threadIdx.x] = s;
}

// The k8 body issued twice per k16-equivalent, so both kernels do the same MACs
// per loop iteration. This is the shape cuBLAS actually has (128 mma per loop).
__global__ void k8x2(const float *in, float *out) {
    unsigned a[2] = {0x3c003c00u, 0x3c003c00u};
    unsigned b = 0x3c003c00u;
    float d[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) d[i][j] = in[i];
    for (int it = 0; it < LOOP; it++) {
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int i = 0; i < 16; i++)
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};\n"
                    : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                    : "r"(a[0]), "r"(a[1]), "r"(b));
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    if (s == 12345.f) out[threadIdx.x] = s;
}

static double bench(void (*k)(const float *, float *), int warps, int ctas,
                    double macs_per_loop) {
    float *d_in, *d_out;
    cudaMalloc(&d_in, 64 * sizeof(float));
    cudaMalloc(&d_out, 64 * sizeof(float));
    cudaMemset(d_in, 0, 64 * sizeof(float));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    // warm
    k<<<ctas, warps * 32>>>(d_in, d_out);
    cudaDeviceSynchronize();
    const int reps = 20;
    cudaEventRecord(e0);
    for (int i = 0; i < reps; i++) k<<<ctas, warps * 32>>>(d_in, d_out);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= reps;
    double tf = macs_per_loop * 2.0 * (double)warps * (double)ctas /
                (ms * 1e-3) / 1e12;
    cudaFree(d_in);
    cudaFree(d_out);
    return tf;
}

int main() {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    printf("%s  %d SMs  clock %.0f MHz\n", p.name, p.multiProcessorCount,
           p.clockRate / 1000.0);
    const double m16 = (double)LOOP * 16 * 16 * 8 * 16;
    const double m8 = (double)LOOP * 16 * 16 * 8 * 8;

    // cudaFuncAttributes regs
    cudaFuncAttributes at;
    cudaFuncGetAttributes(&at, k16);
    printf("k16 regs=%d\n", at.numRegs);
    cudaFuncGetAttributes(&at, k8);
    printf("k8  regs=%d\n", at.numRegs);
    cudaFuncGetAttributes(&at, k8x2);
    printf("k8x2 regs=%d\n", at.numRegs);

    int nsm = p.multiProcessorCount;
    // Sweep block size (= warps/SM at 1 CTA/SM) and CTA count.
    for (int w : {4, 8}) {
        double a = bench(k16, w, nsm, m16);
        double b = bench(k8, w, nsm, m8);
        double c = bench(k8x2, w, nsm, 2 * m8);
        printf("warps/CTA=%d  1 CTA/SM : k16 %.1f  k8 %.1f  k8x2 %.1f TF/s\n",
               w, a, b, c);
        double a2 = bench(k16, w, 2 * nsm, m16);
        double b2 = bench(k8, w, 2 * nsm, m8);
        double c2 = bench(k8x2, w, 2 * nsm, 2 * m8);
        printf("warps/CTA=%d  2 CTA/SM : k16 %.1f  k8 %.1f  k8x2 %.1f TF/s\n",
               w, a2, b2, c2);
    }
    return 0;
}
