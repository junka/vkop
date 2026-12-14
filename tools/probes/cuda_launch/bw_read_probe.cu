// Read-only DRAM bandwidth probe: pure streaming reads, reduction so nothing is
// dead-code-eliminated. Answers the one number the GEMM attribution rests on:
// what is the achievable HBM *read* bandwidth on Thor (vs the 245 GB/s figure
// that came from a copy, r+w). Also runs at the GEMM's ~1 GB footprint.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
__global__ void readk(const float4 *__restrict__ a, size_t n, float *__restrict__ sink) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (; i < n; i += stride) {
        float4 v = a[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5678f) *sink = acc;  // never true: keep acc live, no write traffic
}
int main(int argc, char **argv) {
    size_t bytes = 1024ull * 1024 * 1024;      // 1 GiB, ~ the 4096^3 raw A+B
    if (argc > 1) bytes = (size_t)atoll(argv[1]) * 1024 * 1024;
    size_t n = bytes / 16;
    float4 *a; float *sink;
    cudaMalloc(&a, bytes); cudaMalloc(&sink, 4);
    cudaMemset(a, 1, bytes);
    int grid = 14 * 8, blk = 256;               // saturate the 14 SMs
    readk<<<grid, blk>>>(a, n, sink); cudaDeviceSynchronize();
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    int reps = 20;
    cudaEventRecord(t0);
    for (int i = 0; i < reps; ++i) readk<<<grid, blk>>>(a, n, sink);
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1); ms /= reps;
    printf("read: %.3f ms  %.1f GB/s  (%.1f MiB footprint, grid=%d blk=%d)\n",
           ms, bytes / ms / 1e6, bytes / 1048576.0, grid, blk);
    return 0;
}
