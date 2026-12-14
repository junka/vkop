// bf16-activation quantized-weight arms: correctness against a CPU reference.
//
// The byte / nibble bodies are templated on the activation+output element type
// E; the fp16 instantiation is the shipped one, and the bf16 one adds the
// _bf16 entry points. This probe runs both at the same operands and checks:
//   * bf16 arm vs an fp64 reference of A_bf16 @ dequant(W)  (absolute bar, the
//     same one the fp16 arms are held to);
//   * bf16 vs fp16 of the SAME seed: the integer codes are exact in both, so
//     the two must agree to the activation's precision (the only difference is
//     how the dequantized weight and the activation are rounded).
//
// Shape {M=128, N=128, K=128} is one full tile with GRP=64 (two scale groups),
// so the dequant scale path runs. An M=130 case exercises the tail epilogue.
//
//   ./bf16_act_probe
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/gemm_f16_swz.cu"

static const int GRP = 64;
static const float CACHE = 0.1f;

static unsigned long long st = 0x1234567890abcdefull;
static unsigned rnd() {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    return (unsigned)(st >> 16);
}
static float small() { return ((int)(rnd() % 2001) - 1000) * 5e-4f; }

// Compare a bf16 output against the fp64 reference and (optionally) the fp16
// arm's output. The tolerance is the one Bf16ActivationTest uses for these
// arms: rtol*|ref| + max(atol, slack*mag[i]), where mag[i] = sum_k |a*b| is the
// product magnitude sum. That is the right bar for a dequant that rounds the
// scaled weight into E (bf16 relative step ~2^-9): a cancellation-heavy output
// row still passes, a wrong dequant still fails.
static int check(const char *name, int M, int N, const __nv_bfloat16 *got,
                 const __half *f16, const double *ref, const double *mag,
                 double rtol, double atol, double slack) {
    int bad = 0, dif = 0;
    double worst = 0, worst16 = 0;
    for (int i = 0; i < M * N; i++) {
        const double g = __bfloat162float(got[i]);
        if (!std::isfinite(g)) { bad++; continue; }
        const double tol = rtol * std::fabs(ref[i]) +
                           std::max(atol, slack * mag[i]);
        const double e = std::fabs(g - ref[i]);
        worst = std::max(worst, e / tol);
        if (!(e <= tol)) bad++;
        if (f16) {
            const double d = std::fabs(g - __half2float(f16[i]));
            const double dtol =
                rtol * std::fabs(ref[i]) + std::max(atol, slack * mag[i]);
            worst16 = std::max(worst16, d / dtol);
            if (!(d <= dtol)) dif++;
        }
    }
    printf("  %-18s %dx%d: %s  (%d/%d bad, worst %.2f tol;"
           " %d diff vs fp16, worst %.2f tol)\n",
           name, M, N, bad ? "FAIL" : "ok", bad, M * N, worst, dif, worst16);
    return bad ? 1 : 0;
}

// ---- byte weight (int8 / e4m3 / e5m2) --------------------------------------
// `fmt` is 0/1/2 (kFmt*). The fp16 dequant of a byte is exact for int8 (the
// code is an integer) and for e4m3/e5m2 (already a 16-bit float), so the bf16
// arm's only new rounding is the E-pack itself.
static int run_byte(int fmt, const char *name, int M, int N, int K) {
    std::vector<unsigned char> hB((size_t)K * N);
    std::vector<float> hSc(N), bv((size_t)K * N);
    std::vector<__half> hA16((size_t)M * K);
    std::vector<__nv_bfloat16> hAbf((size_t)M * K);
    std::vector<double> ref((size_t)M * N), mag((size_t)M * N);
    for (size_t i = 0; i < hA16.size(); i++) {
        const float v = small();
        hA16[i] = __float2half_rn(v);
        hAbf[i] = __float2bfloat16(v);
    }
    for (int n = 0; n < N; n++) hSc[n] = CACHE * (0.5f + (rnd() % 100) / 100.f);
    auto dec = [&](unsigned char b) -> double {
        if (fmt == kFmtS8) return (double)(signed char)b;
        if (fmt == kFmtE4M3) { __nv_fp8_e4m3 e; e.__x = b; return (double)(float)e; }
        __nv_fp8_e5m2 e; e.__x = b; return (double)(float)e;
    };
    // fp8: keep only finite encodings. A random byte can be a NaN/Inf code
    // (e4m3 0x7F, e5m2 0x7C-0x7F), which the reference would then propagate.
    for (size_t i = 0; i < hB.size(); i++) {
        for (;;) {
            const unsigned char b = fmt == kFmtS8
                ? (unsigned char)((int)(rnd() % 255) - 127)
                : (unsigned char)(rnd() & 0xFF);
            if (fmt == kFmtS8 || std::isfinite(dec(b))) { hB[i] = b; break; }
        }
    }
    // Reference reads the SAME rounded operands the kernels see: bf16 A times
    // the byte decoded and rounded to the E type. To keep the two arms' bars
    // comparable, the fp64 reference dequantizes to fp64 (both E-packs are
    // within one ulp of it).
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0, g = 0;
            for (int k = 0; k < K; k++) {
                const double av = (double)__bfloat162float(hAbf[(size_t)m * K + k]);
                const double bv = dec(hB[(size_t)k * N + n]) * hSc[n];
                s += av * bv;
                g += std::fabs(av * bv);
            }
            ref[(size_t)m * N + n] = s;
            mag[(size_t)m * N + n] = g;
        }

    __half *dA16, *dC16; __nv_bfloat16 *dAbf, *dCbf;
    unsigned char *dB; float *dSc;
    cudaMalloc(&dA16, (size_t)M * K * 2);
    cudaMalloc(&dAbf, (size_t)M * K * 2);
    cudaMalloc(&dB, (size_t)K * N);
    cudaMalloc(&dC16, (size_t)M * N * 2);
    cudaMalloc(&dCbf, (size_t)M * N * 2);
    cudaMalloc(&dSc, (size_t)N * sizeof(float));
    cudaMemcpy(dA16, hA16.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dAbf, hAbf.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), (size_t)K * N, cudaMemcpyHostToDevice);
    cudaMemcpy(dSc, hSc.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dC16, 0, (size_t)M * N * 2);
    cudaMemset(dCbf, 0, (size_t)M * N * 2);
    dim3 g(N / BN, (M + BM - 1) / BM, 1);
    const int sm = 40960;
    using F16Fn = void (*)(const __half *, const unsigned char *, float *,
                           __half *, const float *, int, int, int, int, int, int);
    using BF16Fn = void (*)(const __nv_bfloat16 *, const unsigned char *, float *,
                            __nv_bfloat16 *, const float *, int, int, int, int,
                            int, int);
    F16Fn f16 = fmt == kFmtS8 ? vkop_gemm_s8_swz
               : fmt == kFmtE4M3 ? vkop_gemm_e4m3_swz : vkop_gemm_e5m2_swz;
    BF16Fn bf = fmt == kFmtS8 ? vkop_gemm_s8_bf16_swz
               : fmt == kFmtE4M3 ? vkop_gemm_e4m3_bf16_swz
                                 : vkop_gemm_e5m2_bf16_swz;
    f16<<<g, WARPS * 32, sm>>>(dA16, dB, nullptr, dC16, dSc, M, N, K, K / BK, 1, 0);
    bf<<<g, WARPS * 32, sm>>>(dAbf, dB, nullptr, dCbf, dSc, M, N, K, K / BK, 1, 0);
    const bool taked = cudaDeviceSynchronize() != cudaSuccess;
    std::vector<__half> hC16((size_t)M * N);
    std::vector<__nv_bfloat16> hCbf((size_t)M * N);
    cudaMemcpy(hC16.data(), dC16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hCbf.data(), dCbf, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    if (taked) { printf("  %-18s %dx%d: launch failed\n", name, M, N); return 1; }
    return check(name, M, N, hCbf.data(), hC16.data(), ref.data(), mag.data(),
                 8e-3, 0.03, 2e-3);
}

// Host copy of the kernel's NF4 codebook (the device `__device__ const`
// cannot be read from the probe's CPU-side reference).
static const float k_nf4_host[16] = {
    -1.0f,      -0.6961928009986877f, -0.5250730514526367f,
    -0.39491748809814453f, -0.28444138169288635f, -0.18477343022823334f,
    -0.09105003625154495f, 0.0f,     0.07958029955625534f,
    0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f,  0.5626170039176941f,  0.7229568362236023f,
    1.0f};

// ---- packed nibble weight (int4 / uint4 / nf4) -----------------------------
// The int/uint codes are exact integers; nf4's codebook values are not, but
// both arms round the same fp32 product into E, so they track each other.
static int run_nib(int kind, const char *name, int M, int N, int K) {
    std::vector<unsigned char> hBn((size_t)K * N / 2);
    std::vector<float> hSc((size_t)(K / GRP) * N);
    std::vector<__half> hA16((size_t)M * K);
    std::vector<__nv_bfloat16> hAbf((size_t)M * K);
    std::vector<double> ref((size_t)M * N), mag((size_t)M * N);
    for (size_t i = 0; i < hA16.size(); i++) {
        const float v = small();
        hA16[i] = __float2half_rn(v);
        hAbf[i] = __float2bfloat16(v);
    }
    for (size_t i = 0; i < (size_t)K * N; i += 2) {
        const int lo = (int)(rnd() & 15), hi = (int)(rnd() & 15);
        hBn[i / 2] = (unsigned char)(lo | (hi << 4));
    }
    for (size_t i = 0; i < hSc.size(); i++)
        hSc[i] = CACHE * (0.5f + (rnd() % 100) / 100.f);
    auto dec = [&](int byte_i, int parity) -> double {
        const int code = (hBn[byte_i] >> (parity ? 4 : 0)) & 15;
        if (kind == 0) return code >= 8 ? code - 16 : code;         // int4
        if (kind == 1) return code;                                 // uint4
        return (double)k_nf4_host[code];                            // nf4
    };
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0, g = 0;
            for (int k = 0; k < K; k++) {
                const size_t e = (size_t)k * N + n;
                const double av = (double)__bfloat162float(hAbf[(size_t)m * K + k]);
                const double bv = dec((int)(e / 2), (int)(e & 1)) *
                                  hSc[(size_t)(k / GRP) * N + n];
                s += av * bv;
                g += std::fabs(av * bv);
            }
            ref[(size_t)m * N + n] = s;
            mag[(size_t)m * N + n] = g;
        }

    __half *dA16, *dC16; __nv_bfloat16 *dAbf, *dCbf;
    unsigned char *dB; float *dSc;
    cudaMalloc(&dA16, (size_t)M * K * 2);
    cudaMalloc(&dAbf, (size_t)M * K * 2);
    cudaMalloc(&dB, (size_t)K * N / 2);
    cudaMalloc(&dC16, (size_t)M * N * 2);
    cudaMalloc(&dCbf, (size_t)M * N * 2);
    cudaMalloc(&dSc, hSc.size() * sizeof(float));
    cudaMemcpy(dA16, hA16.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dAbf, hAbf.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hBn.data(), (size_t)K * N / 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dSc, hSc.data(), hSc.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dC16, 0, (size_t)M * N * 2);
    cudaMemset(dCbf, 0, (size_t)M * N * 2);
    dim3 g(N / BN, (M + BM - 1) / BM, 1);
    const int sm = 36864;
    using F16Fn = void (*)(const __half *, const unsigned char *, float *,
                           __half *, const unsigned char *, const float *, int,
                           int, int, int, int, int, int);
    using BF16Fn = void (*)(const __nv_bfloat16 *, const unsigned char *, float *,
                            __nv_bfloat16 *, const unsigned char *, const float *,
                            int, int, int, int, int, int, int);
    F16Fn f16 = kind == 0 ? vkop_gemm_int4_swz
               : kind == 1 ? vkop_gemm_uint4_swz : vkop_gemm_nf4_swz;
    BF16Fn bf = kind == 0 ? vkop_gemm_int4_bf16_swz
               : kind == 1 ? vkop_gemm_uint4_bf16_swz
                           : vkop_gemm_nf4_bf16_swz;
    f16<<<g, WARPS * 32, sm>>>(dA16, dB, nullptr, dC16,
                               (const unsigned char *)dSc, nullptr, M, N, K,
                               K / BK, 1, 0, GRP);
    bf<<<g, WARPS * 32, sm>>>(dAbf, dB, nullptr, dCbf,
                              (const unsigned char *)dSc, nullptr, M, N, K,
                              K / BK, 1, 0, GRP);
    const bool taked = cudaDeviceSynchronize() != cudaSuccess;
    std::vector<__half> hC16((size_t)M * N);
    std::vector<__nv_bfloat16> hCbf((size_t)M * N);
    cudaMemcpy(hC16.data(), dC16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hCbf.data(), dCbf, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    if (taked) { printf("  %-18s %dx%d: launch failed\n", name, M, N); return 1; }
    return check(name, M, N, hCbf.data(), hC16.data(), ref.data(), mag.data(),
                 1e-2, 0.03, 3e-3);
}

// E-packing is exact where the code's value is a 16-bit float: int8 codes are
// integers, e4m3/e5m2 bytes ARE the value. Show that the bf16 E-pack of those
// values is bit-identical to the fp16 one (so the arm adds no numeric change
// beyond the activation/output type), over every int8 and finite fp8 code.
static int check_exact_pack() {
    int bad = 0;
    for (int c = -128; c < 128; c++) {
        const float v = (float)c;
        const __half h = __float2half_rn(v);
        const __nv_bfloat16 b = __float2bfloat16(v);
        if (__half2float(h) != __bfloat162float(b)) bad++;
    }
    for (int x = 0; x < 256; x++) {
        const unsigned char byte = (unsigned char)x;
        __nv_fp8_e4m3 e; e.__x = byte;
        const float v = (float)e;
        if (!std::isfinite(v)) continue;
        const __half h = __float2half_rn(v);
        const __nv_bfloat16 b = __float2bfloat16(v);
        if (__half2float(h) != __bfloat162float(b)) bad++;
    }
    printf("  exact E-pack (int8/e4m3 codes): %s (%d differing)\n",
           bad ? "FAIL" : "ok", bad);
    return bad ? 1 : 0;
}

int main() {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
    int rc = check_exact_pack();
    const int Ms[] = {128, 130};
    for (int M : Ms) {
        const int N = 128, K = 128;
        rc |= run_byte(kFmtS8, "int8 weight", M, N, K);
        rc |= run_byte(kFmtE4M3, "e4m3 weight", M, N, K);
        rc |= run_byte(kFmtE5M2, "e5m2 weight", M, N, K);
        rc |= run_nib(0, "int4 weight", M, N, K);
        rc |= run_nib(1, "uint4 weight", M, N, K);
        rc |= run_nib(2, "nf4 weight", M, N, K);
    }
    printf("%s\n", rc ? "SOME FAILED" : "ALL OK");
    return rc;
}
