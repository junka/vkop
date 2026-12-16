// cuBLAS reference for fp8 on the H3 DiT shapes (b3 / Ada, sm_89).
//
// Question: does cuBLAS support fp8 at all on this board, and if so how fast?
//
// Answer, measured (cuBLAS 13.4.1, sm_89, RTX 4000 Ada):
//   * YES, but only through cublasLt, only E4M3, and only in the TN layout
//     (TRANSA=T, TRANSB=N). Every other combination returns NOT_SUPPORTED from
//     cublasLtMatmulAlgoGetHeuristic:
//       e4m3 A=T B=N  -> found=1     <- the only one that works
//       e4m3 A=N B=N  -> NOT_SUPPORTED
//       e4m3 A=N B=T  -> NOT_SUPPORTED
//       e4m3 A=T B=T  -> NOT_SUPPORTED
//       e5m2 A=T B=N  -> NOT_SUPPORTED  (E5M2 has no kernel on sm_89)
//   * cublasGemmEx (the simpler API) cannot express it: CUDA_R_8F_E4M3 operands
//     return INVALID_VALUE regardless of output type or compute type. The Lt
//     path is the only way in.
//   * The hardware is fine: mma.sync.aligned.m16n8k32.f32.e4m3.e4m3.f32
//     assembles for sm_89 and measures 203.9 TF/s peak (fp16 m16n8k16: 106.3).
//
// The TN constraint is not incidental. vkop stores the activation as row-major
// [M,K] and the weight as [K,N]; read as column-major, A_act is "K-major" (the
// T operand) and W is "N-row" (the N operand), so the natural vkop layout IS
// the TN layout. That is why the shipped fp8 coopmat route can use fp8 here
// (see the fp8-coopmat-gemm-rate-measured memory) while a plain GemmEx caller
// cannot.
//
// Build (b3):
//   C=/data2/wjjdata/cuda132
//   nvcc -O3 -arch=sm_89 cublas_fp8_probe.cu \
//     -I$C/libcublas/targets/x86_64-linux/include \
//     -I$C/cuda_cudart/targets/x86_64-linux/include \
//     -I$C/cuda_crt/targets/x86_64-linux/include \
//     -I$C/cuda_cccl/targets/x86_64-linux/include \
//     -I$C/cuda_nvcc/targets/x86_64-linux/include \
//     -L$C/libcublas/targets/x86_64-linux/lib \
//     -L$C/cuda_cudart/targets/x86_64-linux/lib \
//     -lcublas -lcublasLt -lcudart -o cublas_fp8_probe
//   LD_LIBRARY_PATH=$C/libcublas/targets/x86_64-linux/lib:$C/cuda_cudart/targets/x86_64-linux/lib \
//     ./cublas_fp8_probe [M] [N] [K] [reps]

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <cublasLt.h>
#include <library_types.h>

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

// C[M,N] = A[M,K] @ W[K,N], laid out exactly as vkop stores the operands.
// Column-major reading: A is [K,M] (ld=K, hence TRANSA=T), W is [K,N] (ld=K,
// TRANSB=N), C is [M,N] (ld=M). This TN shape is the only fp8 form cuBLAS
// offers on sm_89.
static bool time_lt(int M, int N, int K, cudaDataType_t abt, size_t asz,
                    cudaDataType_t cdt, size_t csz, int reps, float *ms_out,
                    const char *label, bool verbose) {
    void *A = nullptr, *W = nullptr, *C = nullptr, *ws = nullptr;
    const size_t wsz = (size_t)128 << 20;
    if (cudaMalloc(&A, (size_t)M * K * asz) ||
        cudaMalloc(&W, (size_t)K * N * asz) ||
        cudaMalloc(&C, (size_t)M * N * csz) ||
        cudaMalloc(&ws, wsz)) {
        std::printf("  %-24s alloc failed\n", label);
        return false;
    }
    // 0x3c38: a non-degenerate byte pattern that is finite in e4m3 and 1.0-ish
    // in fp16/bf16 low bytes; the value does not matter for a rate measurement.
    cudaMemset(A, 0x3c, (size_t)M * K * asz);
    cudaMemset(W, 0x3c, (size_t)K * N * asz);

    cublasLtHandle_t lt = nullptr;
    cublasLtCreate(&lt);
    cublasLtMatmulDesc_t d = nullptr;
    bool ok = true;
    ok = ok && cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F) == 0;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayout_t la = nullptr, lw = nullptr, lc = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&la, abt, K, M, K) == 0;
    ok = ok && cublasLtMatrixLayoutCreate(&lw, abt, K, N, K) == 0;
    ok = ok && cublasLtMatrixLayoutCreate(&lc, cdt, M, N, M) == 0;
    if (!ok) {
        std::printf("  %-24s descriptor setup failed\n", label);
        return false;
    }

    cublasLtMatmulPreference_t pf = nullptr;
    cublasLtMatmulPreferenceCreate(&pf);
    cublasLtMatmulPreferenceSetAttribute(
        pf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz));

    cublasLtMatmulHeuristicResult_t he{};
    int found = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, d, la, lw, lc, lc, pf,
                                                       1, &he, &found);
    if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
        if (verbose)
            std::printf("  %-24s no algo (%s, found=%d)\n", label, st(hs), found);
        return false;
    }

    const float one = 1.f, zero = 0.f;
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    auto call = [&]() -> cublasStatus_t {
        return cublasLtMatmul(lt, d, &one, A, la, W, lw, &zero, C, lc, C, lc,
                              &he.algo, ws, wsz, stream);
    };
    if (call() != CUBLAS_STATUS_SUCCESS) {
        std::printf("  %-24s run failed\n", label);
        return false;
    }
    for (int i = 0; i < 10; ++i) call();
    cudaStreamSynchronize(stream);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < reps; ++i) call();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    *ms_out = ms / reps;
    std::printf("  %-24s %8.3f ms  %7.1f TF/s\n", label, *ms_out,
                2.0 * M * N * K / (*ms_out * 1e-3) / 1e12);

    cublasLtMatmulPreferenceDestroy(pf);
    cublasLtMatmulDescDestroy(d);
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lw);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtDestroy(lt);
    cudaFree(A); cudaFree(W); cudaFree(C); cudaFree(ws);
    return true;
}

int main(int argc, char **argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 1024;
    const int N = argc > 2 ? std::atoi(argv[2]) : 7168;
    const int K = argc > 3 ? std::atoi(argv[3]) : 5376;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 20;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
    std::printf("gpu: %s  sm_%d%d   M=%d N=%d K=%d  reps=%d\n", prop.name,
                prop.major, prop.minor, M, N, K, reps);

    std::printf("\n[1] the supported forms: fp16 dense vs fp8-e4m3, same TN path\n");
    float ms16 = 0.f, ms8 = 0.f;
    bool have16 = time_lt(M, N, K, CUDA_R_16F, 2, CUDA_R_16F, 2, reps, &ms16,
                          "fp16 -> fp16", true);
    bool have8 = time_lt(M, N, K, CUDA_R_8F_E4M3, 1, CUDA_R_16F, 2, reps, &ms8,
                         "e4m3 -> fp16", true);

    std::printf("\n[2] which forms cuBLAS refuses on sm_89 (heuristic only)\n");
    struct Arm { cudaDataType_t t; const char *n; };
    const Arm arms[] = {
        {CUDA_R_8F_E5M2, "e5m2 TN"},
        {CUDA_R_8F_E4M3, "e4m3 TN"},
    };
    for (const auto &a : arms) {
        float dummy = 0.f;
        time_lt(256, 256, 256, a.t, 1, CUDA_R_16F, 2, 1, &dummy,
                a.n, /*verbose=*/true);
    }
    std::printf("  (256^3, so the e4m3 row that runs shows a launch-overhead\n"
                "   rate, not a throughput one -- availability is the point.\n"
                "   A=N/B=N, A=N/B=T and A=T/B=T all return NOT_SUPPORTED for\n"
                "   e4m3 as well; TN is the only layout with a kernel. E5M2 has\n"
                "   none in any layout.)\n");

    if (have16 && have8) {
        std::printf("\n--- summary, M=%d N=%d K=%d ---\n", M, N, K);
        std::printf("  fp8 e4m3: %.3f ms (%.1f TF/s)\n", ms8,
                    2.0 * M * N * K / (ms8 * 1e-3) / 1e12);
        std::printf("  fp16    : %.3f ms (%.1f TF/s)\n", ms16,
                    2.0 * M * N * K / (ms16 * 1e-3) / 1e12);
        std::printf("  ratio   : %.2fx faster in fp8\n", ms16 / ms8);
    }
    return 0;
}
