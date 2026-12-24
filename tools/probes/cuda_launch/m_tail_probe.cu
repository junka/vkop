// M-remainder (tail) correctness for every kernel body in gemm_f16_swz.cu.
//
// The bridge pads M up to whole 128-row tiles, zeros the staging of rows past
// the real M, and each epilogue writes only the valid rows. This checks that
// against a CPU reference, on the shapes that motivated it (H3's DiT runs 2050
// rows, its reduced form 672) and the boundaries around the 128 tile, for the
// dense [K][N] / [N][K], bf16, byte-weight, int4 and int8xint8 arms.
//
//   ./m_tail_probe
#include <cstdio>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/gemm_f16_swz.cu"

static const int GRP = 64;          // int4 scale group
static const float AS = 0.0193f;    // int8xint8 activation scale
static const float CACHE = 0.1f;    // explicit quantization scales

static unsigned long long st = 0x9E3779B97F4A7C15ull;
static unsigned rnd() {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    return (unsigned)(st >> 16);
}
// A small nonzero-ish fp16 value in [-1, 1].
static float small() { return ((int)(rnd() % 2001) - 1000) * 5e-4f; }

static int finish(const char *name, int M, int N, __half *dC, __half *hC,
                  const double *ref, int taked) {
    if (taked) { printf("  %-14s M=%5d -> launch failed\n", name, M); return 1; }
    int bad = 0; double worst = 0, worst_abs = 0, refmax = 0;
    for (int i = 0; i < M * N; i++) {
        const double got = __half2float(hC[i]);
        if (!std::isfinite(got)) { bad++; continue; }
        const double err = std::fabs(got - ref[i]);
        refmax = std::max(refmax, std::fabs(ref[i]));
        worst_abs = std::max(worst_abs, err);
        worst = std::max(worst, err / (std::fabs(ref[i]) + 1e-3));
        if (err > 1e-2 + 2e-2 * std::fabs(ref[i])) bad++;
    }
    printf("  %-14s M=%5d N=%4d -> %s  (%d/%d bad, rel %.2e, abs %.2e, refmax %.1f)\n",
           name, M, N, bad ? "FAIL" : "ok", bad, M * N, worst, worst_abs, refmax);
    return bad ? 2 : 0;
}

static int run_f16(int M, int N, int K, bool transb) {
    __half *hA = new __half[(size_t)M * K];
    __half *hB = new __half[(size_t)N * K];   // logical W[n][k]
    double *ref = new double[(size_t)M * N]();
    for (size_t i = 0; i < (size_t)M * K; i++) hA[i] = __float2half(small());
    for (size_t i = 0; i < (size_t)N * K; i++) hB[i] = __float2half(small() * 4);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++)
                s += __half2float(hA[(size_t)m * K + k]) *
                     __half2float(hB[(size_t)n * K + k]);
            ref[(size_t)m * N + n] = s;
        }
    __half *dA, *dB, *dC = nullptr;
    cudaMalloc(&dA, (size_t)M * K * 2);
    cudaMalloc(&dB, (size_t)N * K * 2);
    cudaMalloc(&dC, (size_t)M * N * 2);
    cudaMemcpy(dA, hA, (size_t)M * K * 2, cudaMemcpyHostToDevice);
    if (transb) {
        // B is [N][K] row n = W[n][*]; that is already hB.
        cudaMemcpy(dB, hB, (size_t)N * K * 2, cudaMemcpyHostToDevice);
    } else {
        __half *t = new __half[(size_t)N * K];
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++) t[(size_t)k * N + n] = hB[(size_t)n * K + k];
        cudaMemcpy(dB, t, (size_t)N * K * 2, cudaMemcpyHostToDevice);
        delete[] t;
    }
    cudaMemset(dC, 0, (size_t)M * N * 2);
    dim3 g(N / BN, (M + BM - 1) / BM, 1);
    if (transb)
        vkop_gemm_f16_tb_swz<<<g, WARPS * 32, SMEM_BYTES>>>(
            dA, dB, nullptr, dC, M, N, K, K / BK, 1, 0);
    else
        vkop_gemm_f16_swz<<<g, WARPS * 32, SMEM_BYTES>>>(
            dA, dB, nullptr, dC, M, N, K, K / BK, 1, 0);
    int taked = cudaDeviceSynchronize() != cudaSuccess;
    __half *hC = new __half[(size_t)M * N];
    cudaMemcpy(hC, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    int rc = finish(transb ? "fp16 [N][K]" : "fp16 [K][N]", M, N, dC, hC, ref,
                    taked);
    delete[] hA; delete[] hB; delete[] ref; delete[] hC;
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return rc;
}

static int run_bf16(int M, int N, int K) {
    __nv_bfloat16 *hA = new __nv_bfloat16[(size_t)M * K];
    __nv_bfloat16 *hB = new __nv_bfloat16[(size_t)K * N];
    double *ref = new double[(size_t)M * N]();
    for (size_t i = 0; i < (size_t)M * K; i++) hA[i] = __float2bfloat16(small());
    for (size_t i = 0; i < (size_t)K * N; i++) hB[i] = __float2bfloat16(small() * 4);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++)
                s += __bfloat162float(hA[(size_t)m * K + k]) *
                     __bfloat162float(hB[(size_t)k * N + n]);
            ref[(size_t)m * N + n] = s;
        }
    __nv_bfloat16 *dA, *dB, *dC;
    cudaMalloc(&dA, (size_t)M * K * 2);
    cudaMalloc(&dB, (size_t)K * N * 2);
    cudaMalloc(&dC, (size_t)M * N * 2);
    cudaMemcpy(dA, hA, (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, (size_t)K * N * 2, cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, (size_t)M * N * 2);
    dim3 g(N / BN, (M + BM - 1) / BM, 1);
    vkop_gemm_bf16_swz<<<g, WARPS * 32, SMEM_BYTES>>>(dA, dB, nullptr, dC, M, N,
                                                      K, K / BK, 1, 0);
    int taked = cudaDeviceSynchronize() != cudaSuccess;
    __nv_bfloat16 *hb = new __nv_bfloat16[(size_t)M * N];
    cudaMemcpy(hb, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    __half *hC = new __half[(size_t)M * N];
    for (size_t i = 0; i < (size_t)M * N; i++)
        hC[i] = __float2half(__bfloat162float(hb[i]));
    delete[] hb;
    int rc = finish("bf16", M, N, nullptr, hC, ref, taked);
    delete[] hA; delete[] hB; delete[] ref; delete[] hC;
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return rc;
}

static int run_s8w(int M, int N, int K) {
    __half *hA = new __half[(size_t)M * K];
    signed char *hB = new signed char[(size_t)K * N];
    float *hSc = new float[N];
    double *ref = new double[(size_t)M * N]();
    for (size_t i = 0; i < (size_t)M * K; i++) hA[i] = __float2half(small());
    for (size_t i = 0; i < (size_t)K * N; i++)
        hB[i] = (signed char)((int)(rnd() % 255) - 127);
    for (int n = 0; n < N; n++) hSc[n] = CACHE * (0.5f + (rnd() % 100) / 100.f);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++)
                s += __half2float(hA[(size_t)m * K + k]) *
                     (double)hB[(size_t)k * N + n];
            ref[(size_t)m * N + n] = s * hSc[n];
        }
    __half *dA, *dC; signed char *dB; float *dSc;
    cudaMalloc(&dA, (size_t)M * K * 2);
    cudaMalloc(&dB, (size_t)K * N);
    cudaMalloc(&dC, (size_t)M * N * 2);
    cudaMalloc(&dSc, (size_t)N * sizeof(float));
    cudaMemcpy(dA, hA, (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, (size_t)K * N, cudaMemcpyHostToDevice);
    cudaMemcpy(dSc, hSc, (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, (size_t)M * N * 2);
    dim3 g(N / BN, (M + BM - 1) / BM, 1);
    vkop_gemm_s8_swz<<<g, WARPS * 32, 49152>>>(dA, (unsigned char *)dB,
                                                    nullptr, dC, dSc, M, N, K,
                                                    K / BK, 1, 0);
    int taked = cudaDeviceSynchronize() != cudaSuccess;
    __half *hC = new __half[(size_t)M * N];
    cudaMemcpy(hC, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    int rc = finish("int8 weight", M, N, nullptr, hC, ref, taked);
    delete[] hA; delete[] hB; delete[] hSc; delete[] ref; delete[] hC;
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dSc);
    return rc;
}

static int run_int4(int M, int N, int K) {
    __half *hA = new __half[(size_t)M * K];
    unsigned char *hBn = new unsigned char[(size_t)K * N / 2];
    int *hQ = new int[(size_t)K * N];       // dequantized nibble per element
    double *ref = new double[(size_t)M * N]();
    for (size_t i = 0; i < (size_t)M * K; i++) hA[i] = __float2half(small());
    for (size_t i = 0; i < (size_t)K * N; i += 2) {
        const int lo = (int)(rnd() & 15), hi = (int)(rnd() & 15);
        hBn[i / 2] = (unsigned char)(lo | (hi << 4));
        hQ[i] = lo >= 8 ? lo - 16 : lo;
        hQ[i + 1] = hi >= 8 ? hi - 16 : hi;
    }
    // scale table [K/GRP][N]
    const int gsz = K / GRP;
    float *hSc = new float[(size_t)gsz * N];
    for (size_t i = 0; i < (size_t)gsz * N; i++)
        hSc[i] = CACHE * (0.5f + (rnd() % 100) / 100.f);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++)
                s += __half2float(hA[(size_t)m * K + k]) *
                     (double)hQ[(size_t)k * N + n] * hSc[(size_t)(k / GRP) * N + n];
            ref[(size_t)m * N + n] = s;
        }
    __half *dA, *dC; unsigned char *dB; float *dSc;
    cudaMalloc(&dA, (size_t)M * K * 2);
    cudaMalloc(&dB, (size_t)K * N / 2);
    cudaMalloc(&dC, (size_t)M * N * 2);
    cudaMalloc(&dSc, (size_t)gsz * N * sizeof(float));
    cudaMemcpy(dA, hA, (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hBn, (size_t)K * N / 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dSc, hSc, (size_t)gsz * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, (size_t)M * N * 2);
    dim3 g(N / BN, (M + BM - 1) / BM, 1);
    vkop_gemm_int4_swz<<<g, WARPS * 32, 46080>>>(
        dA, dB, nullptr, dC, (const unsigned char *)dSc, nullptr, M, N, K, K / BK,
        1, 0, GRP);
    int taked = cudaDeviceSynchronize() != cudaSuccess;
    __half *hC = new __half[(size_t)M * N];
    cudaMemcpy(hC, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    int rc = finish("int4 weight", M, N, nullptr, hC, ref, taked);
    delete[] hA; delete[] hBn; delete[] hQ; delete[] hSc; delete[] ref;
    delete[] hC;
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dSc);
    return rc;
}

static int run_s8x8(int M, int N, int K) {
    signed char *hA = new signed char[(size_t)M * K];
    signed char *hB = new signed char[(size_t)N * K];
    float *hSc = new float[N];
    double *ref = new double[(size_t)M * N]();
    for (size_t i = 0; i < (size_t)M * K; i++)
        hA[i] = (signed char)((int)(rnd() % 255) - 127);
    for (size_t i = 0; i < (size_t)N * K; i++)
        hB[i] = (signed char)((int)(rnd() % 255) - 127);
    for (int n = 0; n < N; n++) hSc[n] = CACHE * (0.5f + (rnd() % 100) / 100.f);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            long long acc = 0;
            for (int k = 0; k < K; k++)
                acc += (int)hA[(size_t)m * K + k] * (int)hB[(size_t)n * K + k];
            ref[(size_t)m * N + n] = (double)acc * hSc[n] * AS;
        }
    signed char *dA, *dB; __half *dC; float *dSc;
    cudaMalloc(&dA, (size_t)M * K);
    cudaMalloc(&dB, (size_t)N * K);
    cudaMalloc(&dC, (size_t)M * N * 2);
    cudaMalloc(&dSc, (size_t)N * sizeof(float));
    cudaMemcpy(dA, hA, (size_t)M * K, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, (size_t)N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(dSc, hSc, (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, (size_t)M * N * 2);
    dim3 g(N / kS8BN, (M + kS8BM - 1) / kS8BM, 1);
    vkop_gemm_s8x8_swz<<<g, WARPS * 32, S8_SMEM_BYTES>>>(
        dA, dB, nullptr, dC, dSc, AS, M, N, K, K / kS8BK, 1, 0);
    int taked = cudaDeviceSynchronize() != cudaSuccess;
    __half *hC = new __half[(size_t)M * N];
    cudaMemcpy(hC, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    int rc = finish("int8xint8", M, N, nullptr, hC, ref, taked);
    delete[] hA; delete[] hB; delete[] hSc; delete[] ref; delete[] hC;
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dSc);
    return rc;
}

int main() {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
    const int rows[] = {2050, 672, 129, 128, 256, 257, 1151};
    int rc = 0;
    for (int M : rows) {
        rc |= run_f16(M, 128, 128, false);
        rc |= run_f16(M, 128, 128, true);
        rc |= run_bf16(M, 128, 128);
        rc |= run_s8w(M, 128, 128);
        rc |= run_int4(M, 128, 128);
        rc |= run_s8x8(M, 128, 128);
    }
    printf("%s\n", rc ? "SOME FAILED" : "ALL OK");
    return rc;
}
