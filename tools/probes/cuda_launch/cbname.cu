// Print the NAME of every kernel cuBLAS launches, via CUPTI KERNEL ACTIVITY.
//
// Why: the whole "same shape as cuBLAS" comparison rests on WHICH kernel cuBLAS
// picks for 4096^3 fp16 in / fp16 out. Its cubins carry ~34 variants whose names
// encode tilesize x K x stage x warpsize, and the SASS analysis is only valid for
// the one that actually runs.
//
// Uses CUPTI_ACTIVITY_KIND_KERNEL rather than the driver-API callback: the
// callback's parameter block is not in the public header (CUpti_CallbackData has
// no `paramValue`), while the activity record carries funcName, the grid and
// block dims and the static+dynamic smem directly.
//
// Buffer protocol: CUPTI calls on_request to get a buffer, fills it, and calls
// on_complete. Records are pulled with cuptiActivityGetNextRecord inside
// on_complete, which is the documented shape for the >=5.x activity API.
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cupti.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define BUF_SZ (4 * 1024 * 1024)

struct Hit {
    std::string name;
    unsigned gx, gy, gz, bx, smem, ssmem, regs;
};
static std::vector<Hit> g_hits;

static void CUPTIAPI on_request(uint8_t **buf, size_t *sz, size_t *max) {
    *buf = static_cast<uint8_t *>(malloc(BUF_SZ));
    *sz = BUF_SZ;
    *max = 0;
}

static void CUPTIAPI on_complete(CUcontext ctx, uint32_t streamId, uint8_t *buf,
                                 size_t sz, size_t valid) {
    CUpti_Activity *rec = nullptr;
    while (true) {
        CUptiResult r = cuptiActivityGetNextRecord(buf, valid, &rec);
        if (r == CUPTI_ERROR_MAX_LIMIT_REACHED || r != CUPTI_SUCCESS) break;
        if (rec->kind != CUPTI_ACTIVITY_KIND_KERNEL &&
            rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
            continue;
        auto *k = reinterpret_cast<CUpti_ActivityKernel4 *>(rec);
        const char *nm = k->name ? k->name : "?";
        if (!strstr(nm, "gemm") && !strstr(nm, "xmma")) continue;
        Hit hh;
        hh.name = nm;
        hh.gx = k->gridX;
        hh.gy = k->gridY;
        hh.gz = k->gridZ;
        hh.bx = k->blockX;
        hh.smem = k->dynamicSharedMemory;
        hh.ssmem = k->staticSharedMemory;
        hh.regs = k->registersPerThread;
        g_hits.push_back(hh);
    }
    free(buf);
}

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 4096;
    const int N = argc > 2 ? atoi(argv[2]) : 4096;
    const int K = argc > 3 ? atoi(argv[3]) : 4096;
    const int iters = argc > 4 ? atoi(argv[4]) : 2;

    cuptiActivityRegisterCallbacks(on_request, on_complete);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);

    cublasHandle_t h;
    cublasCreate(&h);
    float one = 1.f, zero = 0.f;
    __half *A, *B, *C;
    cudaMalloc(&A, (size_t)M * K * 2);
    cudaMalloc(&B, (size_t)K * N * 2);
    cudaMalloc(&C, (size_t)M * N * 2);
    // NON-ZERO inputs: the timing probe memsets to 0, and a driver is free to
    // take a different path for an all-zero operand.
    std::vector<__half> hA((size_t)M * K), hB((size_t)K * N);
    for (size_t i = 0; i < hA.size(); i++)
        hA[i] = __float2half((float)((int)(i % 97) - 48) / 100.f);
    for (size_t i = 0; i < hB.size(); i++)
        hB[i] = __float2half((float)((int)(i % 89) - 44) / 100.f);
    cudaMemcpy(A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice);

    for (int i = 0; i < iters; i++)
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F,
                     N, A, CUDA_R_16F, K, &zero, C, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaDeviceSynchronize();
    cuptiActivityFlushAll(1);
    cudaDeviceSynchronize();
    cuptiActivityFlushAll(1);

    printf("\n=== cuBLAS kernels launched (M=%d N=%d K=%d, %d iters) ===\n", M,
           N, K, iters);
    for (auto &x : g_hits)
        printf("  %s\n    grid=(%u,%u,%u) block=%u smem_dyn=%u smem_static=%u regs=%u\n",
               x.name.c_str(), x.gx, x.gy, x.gz, x.bx, x.smem, x.ssmem, x.regs);
    printf("total matching launches: %zu\n", g_hits.size());
    return 0;
}
