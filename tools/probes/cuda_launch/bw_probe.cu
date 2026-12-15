// DRAM bandwidth of the board, two modes in one source (no CUTLASS needed;
// microbench.cu carries the CuTe-gated equivalents as `bw`/`bwread`):
//
//   ./bw_probe copy [MB] [reps]   float4 streaming copy  -> r+w GB/s
//   ./bw_probe read [MB] [reps]   float4 streaming read  -> read-only GB/s
//
// The read-only number is the one the GEMM attribution rests on: staging is
// read-dominated, so that -- not the copy r+w figure -- is the wall a well-fed
// GEMM actually hits. Default 1 GiB, about the 4096^3 raw A+B footprint.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Pure copy: r+w bandwidth.
__global__ void copyk(const float4 *a, float4 *b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) b[i] = a[i];
}

// Read-only: a reduction keeps nothing dead-code-eliminated without write traffic.
__global__ void readk(const float4 *__restrict__ a, size_t n, float *__restrict__ sink) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (; i < n; i += stride) {
        float4 v = a[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5678f) *sink = acc;   // never true: keeps acc live, no write
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "copy";
    long MB   = argc > 2 ? atol(argv[2]) : 1024;
    int  reps = argc > 3 ? atoi(argv[3]) : 20;
    size_t bytes = (size_t)MB << 20, n = bytes / 16;
    int grid = 14 * 8, blk = 256;   // saturate the 14 SMs

    float4 *a, *b; float *sink;
    cudaMalloc(&a, bytes);
    cudaMalloc(&b, bytes);
    cudaMalloc(&sink, 4);
    cudaMemset(a, 1, bytes);

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    // min over reps: the part's SM clock swings, so the best window is the one
    // least polluted by a down-clock moment.
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(t0);
        if (!strcmp(mode, "read")) readk<<<grid, blk>>>(a, n, sink);
        else                      copyk<<<grid, blk>>>(a, b, n);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1); if (ms < best) best = ms;
    }
    if (!strcmp(mode, "read"))
        printf("read: %.3f ms  %.1f GB/s (read-only, %ld MiB)\n", best, bytes / best / 1e6, MB);
    else
        printf("copy: %.3f ms  %.1f GB/s (r+w, %ld MiB)\n", best, 2.0 * bytes / best / 1e6, MB);
    return 0;
}
