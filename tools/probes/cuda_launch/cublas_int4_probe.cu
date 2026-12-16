// cuBLAS reference for a quantized-weight GEMM on the H3 DiT shapes (b3 / Ada).
//
// Question: how does the CUDA-bridge int4 arm (cuda_int4: nibble decode + mma
// inside the kernel, fp32 accumulate) compare with what cuBLAS can do on THE
// SAME BOARD and THE SAME SHAPE?
//
// What this board can and cannot do, measured (cuBLAS 13.4.1, sm_89):
//   * there is no int4 GEMM in cuBLAS. CUDA_R_4I is a STORAGE marker; there is
//     no kernel behind it, and cublasGemmEx rejects it (INVALID_VALUE).
//     int4 is not a compute type anywhere -- it is always fed to int8 MMA
//     (mma.sync .s4.s8.s32) or dequantized to fp16/nvfp4 first.
//   * int8 x int8 -> s32 works, but ONLY when M % 128 == 0 (M=1024 ok,
//     M=1018/1028/1032 NOT_SUPPORTED). So the real H3 body shape (m=1018)
//     cannot use cuBLAS int8 either; it must be padded to 1024 or fall back.
//   * fp16 dense always works.
//
// So the cuBLAS-side analogue of cuda_int4 is measured as a two-step pipeline:
//   dequant int4 -> int8 on the device  +  int8 GEMM
// which is the minimum work cuBLAS needs to consume int4 storage. The bridge
// does that whole sequence inside one kernel, which is the structural reason
// it wins if it wins.
//
// Build (b3):
//   C=/data2/wjjdata/cuda132
//   nvcc -O3 -arch=sm_89 cublas_int4_probe.cu \
//     -I$C/libcublas/targets/x86_64-linux/include \
//     -I$C/cuda_cudart/targets/x86_64-linux/include \
//     -I$C/cuda_crt/targets/x86_64-linux/include \
//     -I$C/cuda_cccl/targets/x86_64-linux/include \
//     -I$C/cuda_nvcc/targets/x86_64-linux/include \
//     -L$C/libcublas/targets/x86_64-linux/lib \
//     -L$C/cuda_cudart/targets/x86_64-linux/lib \
//     -lcublas -lcublasLt -lcudart -o cublas_int4_probe
//   LD_LIBRARY_PATH=$C/libcublas/targets/x86_64-linux/lib:$C/cuda_cudart/targets/x86_64-linux/lib \
//     ./cublas_int4_probe [M] [N] [K] [reps]

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <library_types.h>

// Decode one int4 per byte -> one int8 per byte. This is the unpack cuBLAS
// needs before it can touch int4 storage.
__global__ void unpack4to8(const uint8_t *__restrict__ src,
                           int8_t *__restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t b = src[i >> 1];
    int v = (i & 1) ? (b >> 4) : (b & 0xF);
    dst[i] = (int8_t)(v - 8);   // unsigned code 0..15 -> signed -8..7
}

static const char *st(cublasStatus_t s) {
    switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "LICENSE_ERROR";
    }
    return "UNKNOWN";
}

// Layout: cuBLAS is column-major, so the vkop call
//   C[M,N] = A_act[M,K] @ B_w[K,N]
// becomes cuBLAS(m=N, n=M, k=K), with B_w read as col-major [N,K] and A_act as
// col-major [K,M]. Output is [N,M] col-major == [M,N] row-major.

// fp16 x fp16 -> fp16, fp32 accumulate.
static bool time_f16(cublasHandle_t h, int M, int N, int K, const void *dW,
                     const void *dA, void *dC, int reps, float *ms_out) {
    static const float alpha = 1.0f, beta = 0.0f;
    auto call = [&]() {
        return cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dW,
                            CUDA_R_16F, N, dA, CUDA_R_16F, K, &beta, dC,
                            CUDA_R_16F, N, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    for (int i = 0; i < 3; ++i) {
        cublasStatus_t s = call();
        if (s != CUBLAS_STATUS_SUCCESS) {
            std::printf("  -> %s\n", st(s));
            return false;
        }
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) {
        if (call() != CUBLAS_STATUS_SUCCESS) {
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return false;
        }
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    *ms_out = ms / reps;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return true;
}

// int8 x int8 -> s32. Both operands integer, 32-bit integer accumulator.
static bool time_i8(cublasHandle_t h, int M, int N, int K, const void *dW8,
                    const void *dA8, int32_t *dC32, int reps, float *ms_out) {
    static const int32_t one = 1, zero = 0;
    auto call = [&]() {
        return cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dW8,
                            CUDA_R_8I, N, dA8, CUDA_R_8I, K, &zero, dC32,
                            CUDA_R_32I, N, CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    for (int i = 0; i < 3; ++i) {
        cublasStatus_t s = call();
        if (s != CUBLAS_STATUS_SUCCESS) {
            std::printf("  -> %s%s\n", st(s),
                        s == CUBLAS_STATUS_NOT_SUPPORTED ?
                        "  (cuBLAS int8 requires M % 128 == 0)" : "");
            return false;
        }
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) {
        if (call() != CUBLAS_STATUS_SUCCESS) {
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return false;
        }
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    *ms_out = ms / reps;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return true;
}

// int4 storage -> int8 storage (device unpack) -> int8 GEMM. Timed as one
// pipeline: this is the cheapest way cuBLAS can consume int4 weights.
static bool time_i4_via_i8(cublasHandle_t h, int M, int N, int K,
                           const void *dW4, int8_t *dW8, const void *dA8,
                           int32_t *dC32, int reps, float *ms_out,
                           float *ms_unpack) {
    const size_t wn = (size_t)K * N;
    const int tpb = 256;
    const int bpg = (int)((wn + tpb - 1) / tpb);
    static const int32_t one = 1, zero = 0;
    auto call = [&]() {
        unpack4to8<<<bpg, tpb>>>((const uint8_t *)dW4, dW8, wn);
        return cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dW8,
                            CUDA_R_8I, N, dA8, CUDA_R_8I, K, &zero, dC32,
                            CUDA_R_32I, N, CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    for (int i = 0; i < 3; ++i) {
        cublasStatus_t s = call();
        if (s != CUBLAS_STATUS_SUCCESS) {
            std::printf("  -> %s%s\n", st(s),
                        s == CUBLAS_STATUS_NOT_SUPPORTED ?
                        "  (cuBLAS int8 requires M % 128 == 0)" : "");
            return false;
        }
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    // unpack alone
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) unpack4to8<<<bpg, tpb>>>((const uint8_t *)dW4, dW8, wn);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(ms_unpack, e0, e1);
    *ms_unpack /= reps;
    // pipeline
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) {
        if (call() != CUBLAS_STATUS_SUCCESS) {
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return false;
        }
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    *ms_out = ms / reps;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return true;
}

static void report(const char *label, float ms, long M, long N, long K) {
    if (ms <= 0) return;
    double tflops = 2.0 * M * N * K / (ms * 1e-3) / 1e12;
    std::printf("  %-40s %8.3f ms   %7.2f TF/s\n", label, ms, tflops);
}

int main(int argc, char **argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 1024;
    const int N = argc > 2 ? std::atoi(argv[2]) : 7168;
    const int K = argc > 3 ? std::atoi(argv[3]) : 5376;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 20;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
    std::printf("gpu: %s  sm_%d%d   M=%d N=%d K=%d  (%.2f GMAC)  reps=%d\n",
                prop.name, prop.major, prop.minor, M, N, K,
                (double)M * N * K / 1e9, reps);
    std::printf("weight int4: %.1f MB   int8: %.1f MB   fp16: %.1f MB\n",
                (double)K * N / 2 / 1e6, (double)K * N / 1e6,
                (double)K * N * 2 / 1e6);

    const size_t wn = (size_t)K * N, an = (size_t)M * K;

    std::vector<__half> hW16(wn), hA16(an);
    for (size_t i = 0; i < wn; ++i) hW16[i] = __float2half((float)((int)(i % 13) - 6) / 16.f);
    for (size_t i = 0; i < an; ++i) hA16[i] = __float2half((float)((int)(i % 17) - 8) / 16.f);
    std::vector<int8_t> hW8(wn), hA8(an);
    for (size_t i = 0; i < wn; ++i) hW8[i] = (int8_t)((int)(i % 33) - 16);
    for (size_t i = 0; i < an; ++i) hA8[i] = (int8_t)((int)(i % 31) - 15);
    // int4 storage: two codes per byte, unsigned 0..15.
    std::vector<uint8_t> hW4(wn / 2);
    for (size_t i = 0; i < hW4.size(); ++i)
        hW4[i] = (uint8_t)((((i * 7) % 16) << 4) | (i % 16));

    void *dW16 = nullptr, *dA16 = nullptr, *dW8 = nullptr, *dA8 = nullptr,
         *dW4 = nullptr, *dC16 = nullptr;
    int32_t *dC32 = nullptr;
    auto up = [](void **p, const void *src, size_t bytes) {
        if (cudaMalloc(p, bytes) != cudaSuccess) return false;
        return cudaMemcpy(*p, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!up(&dW16, hW16.data(), wn * 2) || !up(&dA16, hA16.data(), an * 2) ||
        !up(&dW8, hW8.data(), wn) || !up(&dA8, hA8.data(), an) ||
        !up(&dW4, hW4.data(), wn / 2) ||
        cudaMalloc(&dC16, (size_t)M * N * 2) != cudaSuccess ||
        cudaMalloc(&dC32, (size_t)M * N * 4) != cudaSuccess) {
        std::printf("alloc/copy failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return 1;

    float ms = 0.f, ms_fp16 = 0.f, ms_i8 = 0.f, ms_i4 = 0.f, ms_up = 0.f;

    std::printf("\n[1] fp16 dense weight, fp16 activation\n");
    if (time_f16(h, M, N, K, dW16, dA16, dC16, reps, &ms)) {
        report("cuBLAS fp16 x fp16 -> fp16", ms, M, N, K);
        ms_fp16 = ms;
    }

    ms = 0.f;
    std::printf("\n[2] int8 x int8 -> s32   (Ada's integer tensor core)\n");
    if (time_i8(h, M, N, K, dW8, dA8, dC32, reps, &ms)) {
        report("cuBLAS int8 x int8 -> s32", ms, M, N, K);
        ms_i8 = ms;
    }

    ms = 0.f;
    std::printf("\n[3] int4 storage -> unpack to int8 -> int8 GEMM\n");
    if (time_i4_via_i8(h, M, N, K, dW4, (int8_t *)dW8, dA8, dC32, reps, &ms,
                       &ms_up)) {
        std::printf("  %-40s %8.3f ms   (%.1f GB/s write)\n",
                    "  int4 -> int8 unpack kernel", ms_up,
                    (double)K * N / (ms_up * 1e-3) / 1e9 / 2);
        report("cuBLAS int4(unpack->int8) pipeline", ms, M, N, K);
        ms_i4 = ms;
    }

    std::printf("\n[4] int4 as a compute type: does cuBLAS have one?\n");
    {
        static const float alpha = 1.0f, beta = 0.0f;
        // CUDA_R_4I as an operand type, no unpack, no scale table.
        cublasStatus_t s = cublasGemmEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dW4, CUDA_R_4I, N,
            dA8, CUDA_R_8I, K, &beta, dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        std::printf("  cublasGemmEx with CUDA_R_4I operand -> %s (%d)\n",
                    st(s), (int)s);
        std::printf("  (CUDA_R_4I is a storage marker; no kernel backs it on\n"
                    "   sm_89. int4 always computes as int8 MMA or dequantizes.)\n");
    }

    std::printf("\n--- summary, M=%d N=%d K=%d ---\n", M, N, K);
    report("cuBLAS fp16 dense", ms_fp16, M, N, K);
    report("cuBLAS int8 x int8", ms_i8, M, N, K);
    report("cuBLAS int4 (unpack->int8)", ms_i4, M, N, K);
    if (ms_fp16 > 0 && ms_i8 > 0)
        std::printf("  int8 vs fp16: %.2fx faster\n", ms_fp16 / ms_i8);
    if (ms_fp16 > 0 && ms_i4 > 0)
        std::printf("  int4(unpack->int8) vs fp16: %.2fx\n", ms_fp16 / ms_i4);

    cublasDestroy(h);
    cudaFree(dW16); cudaFree(dA16); cudaFree(dW8); cudaFree(dA8);
    cudaFree(dW4); cudaFree(dC16); cudaFree(dC32);
    return 0;
}
