// Does the SHIPPED int8xint8 arm (vkop_gemm_s8x8_swz, inside gemm_f16_swz.cu)
// compute A[M][K] (int8) * B[N][K]^T (int8) * ascale * Sc[n], written as fp16?
//
// Pulls the real kernel source in, so this is the same body the bridge binds.
// Shapes respect the bridge geometry (M,N % 128, K % 32) plus split-K.
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cuda_fp16.h>

#include "kernels/gemm_f16_swz.cu"

struct Shape { int M, N, K, ks; };

static unsigned long long st = 88172645463325252ull;
static unsigned rnd() {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    return (unsigned)(st >> 16);
}

// ascale / wscale chosen so the fp16 output is well inside range.
static const float kAScale = 0.0172f;
static const float kWScale = 0.0213f;

static int check(const Shape &s) {
    const size_t neA = (size_t)s.M * s.K, neB = (size_t)s.N * s.K;
    signed char *hA = new signed char[neA];
    signed char *hB = new signed char[neB];
    float *hS = new float[s.N];
    for (size_t i = 0; i < neA; i++) hA[i] = (signed char)((int)(rnd() % 255) - 127);
    for (size_t i = 0; i < neB; i++) hB[i] = (signed char)((int)(rnd() % 255) - 127);
    for (int n = 0; n < s.N; n++) hS[n] = kWScale * (0.5f + (float)(rnd() % 100) / 100.f);

    signed char *dA, *dB; float *dS, *dW = nullptr; __half *dC;
    cudaMalloc(&dA, neA); cudaMalloc(&dB, neB);
    cudaMalloc(&dS, s.N * sizeof(float));
    cudaMalloc(&dC, (size_t)s.M * s.N * 2);
    // Fused split-K on the quantized fp32 plane: per-tile uint32 counters
    // (zeroed once; the last split resets them) followed by a fp32 [M][N]
    // accumulation plane. See splitk_plane_accumulate in gemm_f16_swz.cu.
    const size_t tiles =
        (size_t)(s.N / kS8BN) * (size_t)((s.M + kS8BM - 1) / kS8BM);
    const size_t ws_bytes =
        tiles * sizeof(unsigned) + (size_t)s.M * s.N * sizeof(float);
    if (s.ks > 1) cudaMalloc(&dW, ws_bytes);
    cudaMemcpy(dA, hA, neA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, neB, cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS, s.N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, (size_t)s.M * s.N * 2);
    if (s.ks > 1) cudaMemset(dW, 0, tiles * sizeof(unsigned));

    const int KTP = (s.K / kS8BK) / s.ks;
    dim3 grid(s.N / kS8BN, (s.M + kS8BM - 1) / kS8BM, s.ks);
    vkop_gemm_s8x8_swz<<<grid, WARPS * 32, S8_SMEM_BYTES>>>(
        dA, dB, dW, dC, dS, kAScale, s.M, s.N, s.K, KTP, s.ks, 0);
    cudaError_t e = cudaDeviceSynchronize();
    if (e) { printf("  launch: %s\n", cudaGetErrorString(e)); return 1; }

    __half *hC = new __half[(size_t)s.M * s.N];
    cudaMemcpy(hC, dC, (size_t)s.M * s.N * 2, cudaMemcpyDeviceToHost);

    // Reference in double: C[m][n] = sum_k A[m][k] * B[n][k], then * scales.
    int bad = 0; double worst_rel = 0, worst_abs = 0;
    const size_t total = (size_t)s.M * s.N;
    for (int m = 0; m < s.M; m++)
        for (int n = 0; n < s.N; n++) {
            long long acc = 0;
            for (int k = 0; k < s.K; k++)
                acc += (int)hA[(size_t)m * s.K + k] * (int)hB[(size_t)n * s.K + k];
            const double ref = (double)acc * hS[n] * kAScale;
            const double got = __half2float(hC[(size_t)m * s.N + n]);
            const double a = std::fabs(got - ref);
            const double r = a / (std::fabs(ref) + 1e-3);
            worst_abs = std::max(worst_abs, a);
            worst_rel = std::max(worst_rel, r);
            if (r > 5e-2) bad++;
        }
    printf("  %4d x %5d x %5d ks=%d -> %s  (%d/%zu bad, worst rel %.3e, abs %.3e)\n",
           s.M, s.N, s.K, s.ks, bad ? "FAIL" : "ok", bad, total, worst_rel,
           worst_abs);
    delete[] hA; delete[] hB; delete[] hS; delete[] hC;
    cudaFree(dA); cudaFree(dB); cudaFree(dS); cudaFree(dC);
    if (dW) cudaFree(dW);
    return bad ? 2 : 0;
}

int main() {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    printf("%s (sm_%d%d, smem/block %zu, need %d)\n", p.name, p.major, p.minor,
           p.sharedMemPerBlock, S8_SMEM_BYTES);
    Shape shapes[] = {{128, 128, 32, 1},   {128, 128, 256, 1},
                      {384, 256, 160, 1},  {256, 384, 224, 1},
                      {512, 512, 512, 1},  {128, 1024, 2048, 1},
                      {2048, 1024, 2048, 1}, {512, 2048, 6144, 1},
                      {256, 256, 512, 2},  {256, 256, 512, 4},
                      {512, 1024, 2048, 8},
                      {129, 256, 512, 3}};
    int rc = 0;
    for (const Shape &s : shapes) rc |= check(s);
    printf("%s\n", rc ? "SOME FAILED" : "ALL OK");
    return rc;
}
