// Correctness probe for the shipped fp8 x fp8 bf16 row-quant arm
// (--matmul-quant fp8row448): pulls the real kernel source in, so this is the
// same two kernels the bridge launches.
//
//   vkop_gemm_f8_quant_rows   bf16 A [M][K] -> E4M3 bytes + per-row fp32 scale
//   vkop_gemm_e4m3x8_bf16_swz fp8 x fp8 m16n8k32 GEMM -> bf16 C [M][N]
//   vkop_gemm_e4m3x8_bf16_swiglu_swz  same, silu(g)*u over gate/up octets
//
// Build (b3):
//   C=/data2/wjjdata/cuda132
//   $C/cuda_nvcc/bin/nvcc -O3 -std=c++17 -arch=sm_89 \
//     -I$C/cuda_cudart/targets/x86_64-linux/include \
//     -I$C/cuda_crt/targets/x86_64-linux/include \
//     -I$C/cuda_cccl/targets/x86_64-linux/include \
//     -I/home/wjj/vkop_cfl/tools/probes/cuda_launch/kernels \
//     -L$C/cuda_cudart/targets/x86_64-linux/lib -lcudart \
//     f8row_bf16_probe.cu -o f8row_bf16_probe
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "kernels/gemm_f16_swz.cu"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUD err %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); \
} } while (0)

static unsigned long long st = 0x9e3779b97f4a7c15ull;
static unsigned rnd() {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    return static_cast<unsigned>(st >> 16);
}
static float smallf() { return (static_cast<int>(rnd() % 4001) - 2000) * 2.5e-4f; }

static float bf16_to_f(unsigned short h) {
    unsigned u = (unsigned)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static unsigned short f_to_bf16(float f) {
    unsigned u;
    std::memcpy(&u, &f, 4);
    // round to nearest even (matches __float2bfloat16 rounding reasonably close)
    unsigned r = u + 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(r >> 16);
}

// E4M3FN decode (bias 7, 3 mantissa bits, 0x7f/0xff NaN).
static float e4m3_decode(unsigned char c) {
    const int s = (c >> 7) & 1;
    const int e = (c >> 3) & 15;
    const int m = c & 7;
    float v;
    if (e == 0) {
        v = (float)m / 8.0f * (1.0f / 64.0f);  // subnormal: m/8 * 2^-6
    } else if (e == 15 && m == 7) {
        v = NAN;
    } else {
        v = (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
    }
    return s ? -v : v;
}

// E4M3FN round-to-nearest-even encode with saturation to +-448 (mirrors
// cvt.rn.satfinite.e4m3x2.f32). Table of finite positive codes 0..126 is
// monotonic; binary search and tie-to-even mantissa.
static unsigned char e4m3_encode(float x) {
    if (std::isnan(x)) return 0x7f;
    const int sign = std::signbit(x) ? 0x80 : 0;
    float a = std::fabs(x);
    if (a >= 448.0f) return (unsigned char)(sign | 0x7e);
    float vals[127];
    for (int c = 0; c < 127; c++) {
        const int e = c >> 3, m = c & 7;
        vals[c] = (e == 0) ? ((float)m / 8.0f) * ldexpf(1.0f, -6)
                           : (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
    }
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (vals[mid] < a) lo = mid + 1; else hi = mid;
    }
    int c = lo;
    if (c > 0) {
        const float d_hi = vals[c] - a;
        const float d_lo = a - vals[c - 1];
        if (d_lo < d_hi) c = c - 1;
        else if (d_lo == d_hi) {
            // tie: choose the even code (LSB 0)
            if (c & 1) c = c - 1;
        }
    }
    return (unsigned char)(sign | c);
}

struct Shape { int M, N, K, ks; bool swiglu; };

static int check(const Shape &s, bool verbose = true) {
    const int N_out = s.swiglu ? s.N / 2 : s.N;
    const size_t neA = (size_t)s.M * s.K, neB = (size_t)s.K * s.N;
    std::vector<__nv_bfloat16> hA(neA);
    for (size_t i = 0; i < neA; i++)
        hA[i] = __float2bfloat16_rn(smallf() * (0.5f + (rnd() % 100) / 100.f));
    std::vector<unsigned char> hB(neB);
    for (size_t i = 0; i < neB; i++) {
        // random finite e4m3 byte (avoid 0x7f/0xff NaN)
        unsigned char c;
        do c = (unsigned char)(rnd() & 0xff);
        while ((c & 0x7f) == 0x7f);
        hB[i] = c;
    }
    std::vector<float> hSc(s.N);
    for (auto &v : hSc) v = 0.25f + (rnd() % 16) / 8.0f;

    __nv_bfloat16 *dA = nullptr, *dC = nullptr;
    unsigned char *dB = nullptr, *dAq = nullptr;
    float *dS = nullptr, *dRs = nullptr, *dW = nullptr;
    CK(cudaMalloc(&dA, neA * 2));
    CK(cudaMalloc(&dB, neB));
    CK(cudaMalloc(&dS, hSc.size() * 4));
    CK(cudaMalloc(&dC, (size_t)s.M * N_out * 2));
    CK(cudaMalloc(&dAq, neA));
    CK(cudaMalloc(&dRs, (size_t)s.M * 4));
    const size_t tiles =
        (size_t)(s.N / 64) * (size_t)((s.M + 127) / 128);
    if (s.ks > 1)
        CK(cudaMalloc(&dW, tiles * 4 + (size_t)s.M * s.N * 4));
    CK(cudaMemcpy(dA, hA.data(), neA * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), neB, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS, hSc.data(), hSc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dC, 0, (size_t)s.M * N_out * 2));
    if (s.ks > 1) CK(cudaMemset(dW, 0, tiles * 4));

    // 1. row quantize
    vkop_gemm_f8_quant_rows<<<s.M, 256>>>(
        (const __nv_bfloat16 *)dA, dAq, dRs, s.M, s.K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    // 2. GEMM
    const int bk = (s.K % 64 == 0) ? 64 : 32;
    const int KTP = (s.K / bk) / s.ks;
    const int smem = (s.K % 64 == 0) ? 49152 : 32768;
    dim3 grid(s.N / 64, (s.M + 127) / 128, s.ks);
    if (s.swiglu) {
        CK(cudaFuncSetAttribute(vkop_gemm_e4m3x8_bf16_swiglu_swz,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        vkop_gemm_e4m3x8_bf16_swiglu_swz<<<grid, 128, smem>>>(
            dAq, dB, dW, dC, dS, dRs, s.M, s.N, s.K, KTP, s.ks, 0);
    } else {
        CK(cudaFuncSetAttribute(vkop_gemm_e4m3x8_bf16_swz,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        vkop_gemm_e4m3x8_bf16_swz<<<grid, 128, smem>>>(
            dAq, dB, dW, dC, dS, dRs, s.M, s.N, s.K, KTP, s.ks, 0);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    // Read back quantized A and scales; verify qrows against CPU reference.
    std::vector<unsigned char> hAq(neA);
    std::vector<unsigned short> hAraw(neA);
    std::vector<float> hRs(s.M);
    std::vector<unsigned short> hC((size_t)s.M * N_out);
    CK(cudaMemcpy(hAq.data(), dAq, neA, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hAraw.data(), dA, neA * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hRs.data(), dRs, (size_t)s.M * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hC.data(), dC, (size_t)s.M * N_out * 2,
                  cudaMemcpyDeviceToHost));

    int qbad = 0;
    double max_scale_rel = 0;
    for (int m = 0; m < s.M; m++) {
        float mx = 0.f;
        for (int k = 0; k < s.K; k++)
            mx = std::fmax(mx, std::fabs(bf16_to_f(hAraw[(size_t)m * s.K + k])));
        const float want = std::fmax(mx, 1e-12f) / 448.0f;
        const float inv = 1.0f / want;
        const double srel = std::fabs(hRs[m] - want) / (want + 1e-30);
        if (srel > max_scale_rel) max_scale_rel = srel;
        for (int k = 0; k < s.K; k++) {
            const float a = bf16_to_f(hAraw[(size_t)m * s.K + k]);
            const unsigned char want_c = e4m3_encode(a * inv);
            const unsigned char got_c = hAq[(size_t)m * s.K + k];
            if (want_c != got_c) {
                if (qbad < 5 && verbose)
                    printf("  qdiff row %d k %d a=%.8g want 0x%02x got 0x%02x\n",
                           m, k, a, want_c, got_c);
                qbad++;
            }
        }
    }

    // Reference: exact double sum over dequantized quantized operands.
    // C[m][n] = sum_k (e4m3(Aq)*Rs[m]) * (e4m3(B)*Sc[n])
    std::vector<double> aq_deq(neA);
    for (int m = 0; m < s.M; m++)
        for (int k = 0; k < s.K; k++)
            aq_deq[(size_t)m * s.K + k] =
                (double)e4m3_decode(hAq[(size_t)m * s.K + k]) * hRs[m];
    std::vector<double> b_deq(neB);
    for (int k = 0; k < s.K; k++)
        for (int n = 0; n < s.N; n++)
            b_deq[(size_t)k * s.N + n] =
                (double)e4m3_decode(hB[(size_t)k * s.N + n]) * hSc[n];

    double d2 = 0, r2 = 0, worst_abs = 0, worst_ref = 0;
    double worst_seg_rel = 0;
    int bad = 0;
    auto bf16_round_f = [](double v) {
        return (double)bf16_to_f(f_to_bf16((float)v));
    };
    auto bf16_ulp = [&](double v) {
        const double a = (double)bf16_to_f(f_to_bf16((float)v));
        return a != 0.0 ? std::ldexp(1.0, std::ilogb(std::fabs(a)) - 7) : 0.0;
    };
    for (int m = 0; m < s.M; m++) {
        for (int n = 0; n < N_out; n++) {
            double ref;
            double l1 = 0;  // sum |terms|: scale of fp8-MMA accumulation error
            double l1_g = 0, l1_u = 0, gv = 0, uv = 0;
            if (s.swiglu) {
                // Interleaved gate/up octets: output col n = 4*(n/4) + (n%4)
                // reads gate col gbase and up col gbase+4? The kernel pairs
                // gate/up lanes 8 apart in its [K][2N] weight with octet
                // interleave (four gate then four up): column 8*q + j is gate
                // of up-column 4*q + j, column 8*q + 4 + j is its up.
                const int ocol = 4 * (n / 4) + (n % 4);
                const int gbase = 8 * (ocol / 4) + (ocol % 4);
                const int ubase = gbase + 4;
                for (int k = 0; k < s.K; k++) {
                    const double p = aq_deq[(size_t)m * s.K + k];
                    const double gq = p * b_deq[(size_t)k * s.N + gbase];
                    const double uq = p * b_deq[(size_t)k * s.N + ubase];
                    gv += gq;
                    uv += uq;
                    l1_g += std::fabs(gq);
                    l1_u += std::fabs(uq);
                }
                l1 = l1_g + l1_u;
                const float gr = bf16_to_f(f_to_bf16((float)gv));
                const float ur = bf16_to_f(f_to_bf16((float)uv));
                const double silu = (double)gr / (1.0 + std::exp(-(double)gr));
                ref = silu * (double)ur;
            } else {
                double acc = 0;
                for (int k = 0; k < s.K; k++) {
                    const double q = aq_deq[(size_t)m * s.K + k] *
                                     b_deq[(size_t)k * s.N + n];
                    acc += q;
                    l1 += std::fabs(q);
                }
                ref = acc;
            }
            // The kernel writes bf16, so the elementwise comparison is against
            // the reference rounded to bf16: an absolute tolerance against the
            // unrounded sum flags ordinary bf16 output rounding on canceling
            // elements (relL2 is still reported against the unrounded sum).
            const float ref_f = (float)ref;
            const double ref_rounded = bf16_to_f(f_to_bf16(ref_f));
            const double got = bf16_to_f(hC[(size_t)m * N_out + n]);
            const double diff = std::fabs(got - ref);
            const double diff_r = std::fabs(got - ref_rounded);
            d2 += diff * diff;
            r2 += ref * ref;
            if (diff > worst_abs) { worst_abs = diff; worst_ref = std::fabs(ref); }
            // b3's fp8 MMA accumulates in a narrower-than-fp32 datapath (~13
            // mantissa bits, see the FP8_SEG comment in gemm_f16_swz.cu), so on
            // canceling elements the absolute error scales with sum|terms|,
            // not with the result. Allow 2 bf16 ulps of the rounded reference
            // plus 2^-12 * L1 (a few times the measured datapath resolution).
            const double seg_err = l1 > 0 ? diff_r / l1 : 0.0;
            if (seg_err > worst_seg_rel) worst_seg_rel = seg_err;
            bool this_bad;
            if (s.swiglu) {
                // Swiglu rounds g and u to bf16 BEFORE silu(g)*u. The kernel's
                // g/u differ from the reference by at most dg/du (the fp8-MMA
                // datapath resolution, 2^-12 * L1), so the kernel's bf16-rounded
                // g/u differ by at most dg + ulp(g) (rounding is Lipschitz).
                // silu is 1.1-Lipschitz. Compare `got` against that analytic
                // bound plus one bf16 output ulp.
                const double dg = std::ldexp(l1_g, -12);
                const double du = std::ldexp(l1_u, -12);
                const double gr = bf16_round_f(gv);
                const double ur = bf16_round_f(uv);
                const double err_g = dg + bf16_ulp(gr);
                const double err_u = du + bf16_ulp(ur);
                const double silu = gr / (1.0 + std::exp(-gr));
                const double bound = 1.1 * (std::fabs(ur) + err_u) * err_g +
                                     (std::fabs(silu) + 0.1) * err_u +
                                     2.0 * bf16_ulp(ref_rounded) + 1e-6;
                this_bad = diff_r > bound;
                if (getenv("F8ROW_PROBE_DBG") &&
                    bad < atoi(getenv("F8ROW_PROBE_DBG")))
                    printf("    %s m=%d n=%d got=%.9g ref=%.9g "
                           "gv=%.4g uv=%.4g dg=%.3g du=%.3g bound=%.3g "
                           "diff=%.3g\n",
                           this_bad ? "bad" : "ok", m, n, got, ref, gv, uv,
                           dg, du, bound, diff_r);
            } else {
                const double ulp = bf16_ulp(ref_rounded);
                this_bad = diff_r >
                           2.0 * ulp + std::ldexp(l1, -12) + 1e-6;
                if (this_bad && getenv("F8ROW_PROBE_DBG") &&
                    bad < atoi(getenv("F8ROW_PROBE_DBG")))
                    printf("    bad m=%d n=%d got=%.9g ref=%.9g refr=%.9g "
                           "diff=%.3e ulp=%.3e l1=%.3e\n",
                           m, n, got, ref, ref_rounded, diff_r, ulp, l1);
            }
            if (this_bad) bad++;
        }
    }
    const double relL2 = std::sqrt(d2 / (r2 + 1e-30));
    if (verbose) {
        printf("  %4d x %5d x %5d ks=%d %s: qbad=%d max_scale_rel=%.2e "
               "relL2=%.3e worst_abs=%.3e (ref %.3e) bad=%d/%zu -> %s\n",
               s.M, s.N, s.K, s.ks, s.swiglu ? "swiglu" : "plain", qbad,
               max_scale_rel, relL2, worst_abs, worst_ref, bad,
               (size_t)s.M * N_out,
               (bad || qbad || relL2 > 2e-2) ? "FAIL" : "ok");
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dS); cudaFree(dC);
    cudaFree(dAq); cudaFree(dRs);
    if (dW) cudaFree(dW);
    return (bad || qbad || relL2 > 2e-2) ? 1 : 0;
}

int main() {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    printf("%s (sm_%d%d, smem/block %zu)\n", p.name, p.major, p.minor,
           p.sharedMemPerBlock);
    Shape shapes[] = {
        {128, 64, 64, 1, false},
        {128, 64, 96, 1, false},   // K % 64 != 0 (BK=32 path)
        {128, 64, 160, 1, false},  // BK=32, multiple of 32
        {256, 128, 256, 1, false},
        {77, 128, 192, 1, false},  // M tail
        {129, 64, 32, 1, false},   // M tail, K=32
        {256, 256, 512, 2, false},
        {256, 256, 512, 4, false},
        {129, 128, 192, 2, false}, // tail + split-K + BK=32
        {512, 512, 1024, 1, false},
        {513, 128, 320, 1, false},
        // swiglu: N is 2*N_up (interleaved gate/up octets)
        {128, 128, 64, 1, true},
        {128, 256, 512, 1, true},
        {256, 256, 512, 2, true},
        {77, 128, 96, 1, true},
        {129, 256, 192, 3, true},
    };
    int rc = 0;
    for (const Shape &s : shapes) rc |= check(s);
    printf("%s\n", rc ? "SOME FAILED" : "ALL OK");
    return rc;
}
