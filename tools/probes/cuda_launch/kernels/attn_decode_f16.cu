// Copyright 2026 @junka
// Decode-step attention (q_len == 1) through VK_NV_cuda_kernel_launch.
//
// The shape a decode round actually presents, read off the KV-cache export: Q
// is [1, Hq, 1, D], K/V are [1, Hkv, L, D] with Hq/Hkv == 4 (GQA), D = 128, and
// L grows every round. This is a GEMV, not a GEMM -- one multiply per byte
// loaded -- so the Vulkan coopmat path, whose whole cost model is amortising
// fragment loads against MMA work, has nothing to amortise here. What decides
// the time is how fast K and V can be streamed, which is a bandwidth and
// occupancy problem, not a tile problem.
//
// Three things dominate, and all three are organised around here:
//
//   * GQA. The 4 query heads of a group all score the SAME KV rows. Reading K
//     and V per query head would move 4x the bytes for the same answer, so one
//     workgroup owns a KV head and keeps ATTN_REP independent accumulators,
//     reading every K row and every V row exactly once. The REP score
//     reductions are independent chains, so their latencies interleave.
//
//   * Occupancy. The whole decode problem is Hkv * splits workgroups, and Hkv
//     is 2 here -- two blocks cannot fill 48 SMs whatever the tile shape. The
//     host picks `splits` from L and the SM count; each split walks a
//     contiguous row range and leaves a (m, l, acc) triple that a combine pass
//     merges with the same exp2 arithmetic (vkop_attn_combine_f16 below).
//
//   * The softmax rescale chain. The naive online-softmax update is serial:
//     every row must wait on exp2(m_run - m_new) before it can touch the
//     accumulator, so a warp's throughput is one exp2 latency per row no
//     matter how many warps are resident. ATTN_CHUNK rows are therefore
//     scored first and folded in with ONE rescale, turning a per-row
//     dependency into a per-chunk one. Measured on b3 at L=4096: chunking
//     plus __exp2f took 259 -> see README.
//
// Layout (the part that matters for speed): one WARP owns one KV row. With
// D = 128 a warp's 32 lanes x 4 dims x 2 bytes tile exactly one 256-byte row,
// so every K and V read is a single fully-coalesced transaction and no shared
// staging is needed in the inner loop at all. Each warp keeps its own online
// softmax in registers; the warps merge through shared memory once, at the end.
//
// Numerics: fp32 accumulate, online softmax in the log2 domain (the same
// convention as the Vulkan kernels, so a partial combines with the arithmetic
// the existing combine pass already uses). P is NOT quantized: there is no MMA
// here to feed, and rounding P to int8/fp8 is a cost those kernels pay to reach
// a tensor core this one does not use. __exp2f is the approx form (2 ulp),
// which softmax weights cannot tell apart from the exact one. Measured abs
// error vs an fp64 reference on b3: 1.2e-7 at peak |out| 0.46.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#ifndef ATTN_D
#define ATTN_D 128
#endif
// Warps per workgroup == KV rows in flight per step.
#ifndef ATTN_WARPS
#define ATTN_WARPS 8
#endif
// Query heads served per KV head (GQA group size). The host asserts this
// matches Hq / Hkv exactly.
#ifndef ATTN_REP
#define ATTN_REP 4
#endif
// Rows scored before one rescale. Registers cost ATTN_CHUNK * (ATTN_REP + 2)
// floats; 4 keeps the block at 64-ish registers so occupancy stays at the
// register limit rather than the smem one.
#ifndef ATTN_CHUNK
#define ATTN_CHUNK 4
#endif
// The production kernel writes the op's fp16 output; the standalone probe
// builds with -DATTN_OUT_F16=0 to keep fp32 for its fp64 comparison. The
// split/combine path is unaffected -- partials are always fp32.
#ifndef ATTN_OUT_F16
#define ATTN_OUT_F16 1
#endif

#define ATTN_THREADS (ATTN_WARPS * 32)
// Halves one lane owns. 32 lanes * 4 == 128 == a whole row, so the row read is
// one coalesced 256 B transaction per warp.
#define ATTN_PER (ATTN_D / 32)

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// log2(e): the kernel runs softmax in base 2 (ex2 is the hardware instruction,
// and CUDA has no __exp2f), but the scale and the mask it is handed are in
// NATURAL units -- the Vulkan kernel's `exp(s - m)`. Folding this factor into
// the score is what makes 2^(x*log2e) == e^x; without it the softmax runs at
// temperature 1/ln2 and every weight is wrong by a few 1e-3 (measured: 3.5e-3
// against a 3e-5 Vulkan baseline, which looks exactly like a race).
#define ATTN_LOG2E 1.4426950408889634f

// 2^x through the hardware instruction directly. CUDA has no __exp2f, and
// exp2f() lowers to exactly ex2.approx.f32 on sm_80+ (verified in the PTX and
// SASS), which is what the previous inline asm emitted. -inf maps to 0, which
// is what the callers rely on for empty splits and dead lanes.
__device__ __forceinline__ float exp2_approx(float x) { return exp2f(x); }

// ---- E4M3 codec: bitwise, matching shaders/common/kv_cache_quant.comp ----
// The fp8 cache's on-disk bytes must match the Vulkan encoder byte for byte
// (the non-in-place cache-bytes test compares them), and the operands' bytes
// were produced by the same e4m3_encode convention, so the decode/encode here
// mirror that shader rather than using <cuda_fp8.h>'s converters (whose
// overflow maps to NaN 0x7f where this format saturates at 0x7e).
__device__ __forceinline__ float e4m3_decode_bits(unsigned b) {
    const unsigned m = b & 0x7Fu;
    const float v = m > 7u ? __uint_as_float((m + 960u) << 20u)
                           : (float)m * 0.001953125f;
    return (b & 0x80u) != 0u ? -v : v;
}

// Hardware decode of two E4M3 bytes into two floats (cvt.rn.f16x2.e4m3x2 on
// sm_89+, bit-exact with e4m3_decode_bits for every finite code). E4M3
// 0x7f is NaN; a cache never holds NaN, and the F16 round-trip matches the
// bitwise decoder for all values up to 448.
__device__ __forceinline__ float2 e4m3x2_decode(unsigned short w) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(w, __NV_E4M3);
    const __half2 h = __halves2half2(__ushort_as_half(hr.x),
                                     __ushort_as_half(hr.y));
    return __half22float2(h);
}

__device__ __forceinline__ unsigned e4m3_encode_bits(float x) {
    const unsigned sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float a = fabsf(x);
    unsigned code;
    if (a >= 0.015625f) {
        const unsigned bits = __float_as_uint(a);
        int e32 = int((bits >> 23u) & 0xFFu) - 127;
        const float frac =
            a / __uint_as_float((unsigned)(e32 + 127) << 23u) - 1.0f;
        int m_i = int(rintf(frac * 8.0f));
        if (m_i >= 8) {
            m_i = 0;
            e32 += 1;
        }
        const int e_code = e32 + 7;
        code = (e_code > 15) ? 0x7Eu : ((unsigned(e_code) << 3u) | unsigned(m_i));
    } else {
        code = unsigned(rintf(a / 0.001953125f));
    }
    return sign | min(code, 0x7Eu);
}

} // namespace

struct AttnDecodeArgs {
    const __half *q; // [Hq, 1, D]
    __half *k;       // [Hkv, L, D], head pitch == hpitch (also appended to)
    __half *v;       // [Hkv, L, D], head pitch == hpitch
    // Additive mask, [1,1,1,kv] fp16 with one query row, or 0 for none. The
    // real exporter always passes one (a causal graph's qk_bias), and on a
    // single row it is just a per-history-position addend -- so it costs one
    // extra load per row and no branch beyond the hoisted `has_mask`.
    const __half *mask;
    float *out;  // [Hq, D] fp16 when ATTN_OUT_F16, else fp32
    float *part; // [splits, Hq, D+2] otherwise (acc.., m, l)
    int Hq, Hkv, L, D;
    // Elements between consecutive heads of K/V. The real cache is one
    // allocation [1, 2, Hkv, max_kv, D] shared by past and present, so the
    // head pitch is max_kv * D while L is only the live row count -- decoding
    // must not assume the two agree.
    int hpitch;
    // This round's fresh K/V rows [Hkv, S, D] and the cache row they go at.
    // The kernel appends its OWN KV head's rows before reading them, so no
    // second launch is needed: two CUDA launches recorded into one Vulkan
    // command buffer have no ordering between them, and the attention read
    // raced the append (measured: 3.5e-3 error against a 2e-5 Vulkan baseline,
    // plus a 130 ms driver recovery on one round).
    const __half *knew;
    const __half *vnew;
    int S;
    int kv_past;
    int splits;
    int has_mask;
    float scale;  // 1/sqrt(D) * q_scale * k_scale
    float vscale; // v dequant scale (1.0 for a plain fp16 cache)
    // Combined V: > 0 when vnew is a rank-3 [S, C_total] buffer and this KV
    // head's V row starts at vnew_off + hkv*D inside each row.
    int vnew_stride;
    int vnew_off;
};

// MODE:
//   0 = plain fp16 (the shipped kernel): q/k/v/knew/vnew are fp16 and the
//       cache is fp16; cache_scale is unused.
//   1 = fp8 (E4M3) KV cache: k/v point at the byte cache, knew/vnew stay fp16,
//       q/mask stay fp16. Each cache row is D bytes, a head is hpitch bytes;
//       fresh rows are divided by cache_scale and encoded, history is decoded
//       on read (raw E4M3 values; the host folds cache_scale into scale and
//       vscale, so the decoded value here is the unscaled byte).
//   2 = fp8 (E4M3) Q/K/V operands, no cache: q/k/v are bytes, knew/vnew are
//       unused (S == 0). Raw E4M3 values are read; the host folds
//       q_scale*k_scale into scale and v_scale into vscale.
template <int MODE>
__device__ __forceinline__ void attn_decode_body(
    const void *q_, void *k_, void *v_, const __half *mask, float *out,
    float *part, int Hq, int Hkv, int L, int D, int hpitch,
    const __half *knew, const __half *vnew, int S, int kv_past, int splits,
    int has_mask, float scale, float vscale, int vnew_stride, int vnew_off,
    float cache_scale) {
    const AttnDecodeArgs a{
        reinterpret_cast<const __half *>(q_), reinterpret_cast<__half *>(k_),
        reinterpret_cast<__half *>(v_), mask, out, part, Hq, Hkv, L, D,
        hpitch, knew, vnew, S, kv_past, splits, has_mask, scale, vscale,
        vnew_stride, vnew_off};
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hkv = blockIdx.x;
    const int sl = blockIdx.y;

    const int per = (a.L + a.splits - 1) / a.splits;
    const int j0 = sl * per;
    const int j1 = min(a.L, j0 + per);
    const int d0 = lane * ATTN_PER;

    // ---- append this round's fresh rows, for this block's KV head ----
    // Both the block's copy and its read cover only `hkv`'s rows, so a single
    // __syncthreads() orders them. Blocks that share a KV head (the splits)
    // write the same bytes, which is redundant but never racy in effect.
    if constexpr (MODE == 0) {
        if (a.knew && a.vnew && a.S > 0) {
            const int e2n = a.D / 2;
            for (int i = tid; i < a.S * e2n; i += ATTN_THREADS) {
                const int e2 = i % e2n, r = i / e2n;
                const size_t src = ((size_t)hkv * a.S + r) * a.D + e2 * 2;
                const size_t dst = (size_t)hkv * a.hpitch +
                                   (size_t)(a.kv_past + r) * a.D + e2 * 2;
                *reinterpret_cast<__half2 *>(a.k + dst) =
                    *reinterpret_cast<const __half2 *>(a.knew + src);
                const size_t vsrc =
                    a.vnew_stride > 0
                        ? (size_t)r * (size_t)a.vnew_stride +
                              (size_t)a.vnew_off + (size_t)hkv * a.D +
                              (size_t)e2 * 2
                        : src;
                *reinterpret_cast<__half2 *>(a.v + dst) =
                    *reinterpret_cast<const __half2 *>(a.vnew + vsrc);
            }
            __syncthreads();
        }
    } else if constexpr (MODE == 1) {
        if (a.knew && a.vnew && a.S > 0) {
            const float inv = 1.0f / cache_scale;
            const size_t total = (size_t)a.S * a.D;
            for (size_t i = tid; i < total; i += ATTN_THREADS) {
                const int d = (int)(i % a.D), r = (int)(i / a.D);
                const size_t src = ((size_t)hkv * a.S + r) * a.D + d;
                const size_t dst = (size_t)hkv * a.hpitch +
                                   (size_t)(a.kv_past + r) * a.D + d;
                const unsigned char kb =
                    e4m3_encode_bits(__half2float(a.knew[src]) * inv);
                const size_t vsrc =
                    a.vnew_stride > 0
                        ? (size_t)r * (size_t)a.vnew_stride +
                              (size_t)a.vnew_off + (size_t)hkv * a.D + d
                        : src;
                const unsigned char vb =
                    e4m3_encode_bits(__half2float(a.vnew[vsrc]) * inv);
                reinterpret_cast<unsigned char *>(a.k)[dst] = kb;
                reinterpret_cast<unsigned char *>(a.v)[dst] = vb;
            }
            __syncthreads();
        }
    }

    // Q for every query head in this KV head's group: read once, held in regs.
    float qr[ATTN_REP][ATTN_PER];
#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h) {
        const size_t qbase = (size_t)(hkv * ATTN_REP + h) * a.D + d0;
        if constexpr (MODE == 2) {
            const unsigned char *qp =
                reinterpret_cast<const unsigned char *>(q_) + qbase;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                qr[h][e] = e4m3_decode_bits(__ldg(qp + e));
        } else {
            const __half *qp = a.q + qbase;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                qr[h][e] = __half2float(__ldg(qp + e));
        }
    }

    float acc[ATTN_REP][ATTN_PER];
#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h)
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            acc[h][e] = 0.f;
    float m_run[ATTN_REP], l_run[ATTN_REP];
#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h) {
        m_run[h] = -INFINITY;
        l_run[h] = 0.f;
    }

    // This warp's rows: j0+warp, stride ATTN_WARPS, ATTN_CHUNK at a time.
    const __half *kp = a.k + (size_t)hkv * a.hpitch + (size_t)j0 * a.D;
    const __half *vp = a.v + (size_t)hkv * a.hpitch + (size_t)j0 * a.D;
    const unsigned char *kpb = reinterpret_cast<const unsigned char *>(k_) +
                               (size_t)hkv * a.hpitch + (size_t)j0 * a.D;
    const unsigned char *vpb = reinterpret_cast<const unsigned char *>(v_) +
                               (size_t)hkv * a.hpitch + (size_t)j0 * a.D;
    for (int r0 = warp; r0 < (j1 - j0); r0 += ATTN_WARPS * ATTN_CHUNK) {
        // ---- score the chunk: ATTN_CHUNK rows, fully independent ----
        float d[ATTN_CHUNK][ATTN_REP];
        float vrow[ATTN_CHUNK][ATTN_PER];
        // Per-row additive mask, already scaled. Held outside the head loop
        // because every query head shares it (the mask is [1,1,S,kv] -- no head
        // axis).
        float madd[ATTN_CHUNK];
        bool live[ATTN_CHUNK];
        int nlive = 0;
#pragma unroll
        for (int c = 0; c < ATTN_CHUNK; ++c) {
            const int r = r0 + c * ATTN_WARPS;
            live[c] = r < (j1 - j0);
            // Rows past the end read a duplicate of the last live one rather
            // than branching: the value is discarded via `live`, and an
            // out-of-range address would be a fault, not just a wrong number.
            const int rr = live[c] ? r : (j1 - j0) - 1;
            const size_t off = (size_t)rr * a.D + d0;
            float kv_row[ATTN_PER];
            if constexpr (MODE != 0) {
                // Collect the four dims this lane owns with ONE 32-bit load:
                // d0 is a multiple of 4 (ATTN_PER == 4 at D=128) and every
                // row/head pitch is a multiple of 4 bytes, so the four bytes
                // are one aligned word. Four independent byte loads cost 4x
                // the instructions for the same cache line and were part of
                // why the first fp8 version measured slower than fp16.
                unsigned vw = 0, kw = 0;
                if constexpr (ATTN_PER == 4) {
                    vw = __ldg(reinterpret_cast<const unsigned *>(vpb + off));
                    kw = __ldg(reinterpret_cast<const unsigned *>(kpb + off));
                    const float2 v0 = e4m3x2_decode((unsigned short)(vw & 0xFFFFu));
                    const float2 v1 = e4m3x2_decode((unsigned short)(vw >> 16));
                    const float2 k0 = e4m3x2_decode((unsigned short)(kw & 0xFFFFu));
                    const float2 k1 = e4m3x2_decode((unsigned short)(kw >> 16));
                    vrow[c][0] = v0.x; vrow[c][1] = v0.y;
                    vrow[c][2] = v1.x; vrow[c][3] = v1.y;
                    kv_row[0] = k0.x; kv_row[1] = k0.y;
                    kv_row[2] = k1.x; kv_row[3] = k1.y;
                } else {
#pragma unroll
                    for (int e = 0; e < ATTN_PER; ++e) {
                        vrow[c][e] = e4m3_decode_bits(__ldg(vpb + off + e));
                        kv_row[e] = e4m3_decode_bits(__ldg(kpb + off + e));
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e)
                    vrow[c][e] = __half2float(__ldg(vp + off + e));
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e)
                    kv_row[e] = __half2float(__ldg(kp + off + e));
            }
            // The additive mask is indexed by the ABSOLUTE history position
            // j0+rr, not by rr: each split walks its own slice of the same
            // [1,1,1,kv] row, so a slice-relative index would read a
            // neighbour's addends. The score it joins is `QK*scale + mask`, so
            // the mask is NOT scaled -- it rides on top, exactly as the Vulkan
            // kernel adds it after its own * scale.
            madd[c] = 0.f;
            if (a.has_mask) {
                const float mv =
                    (lane == 0) ? __half2float(__ldg(a.mask + j0 + rr)) : 0.f;
                madd[c] = __shfl_sync(0xffffffffu, mv, 0);
            }
#pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                float s = 0.f;
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e)
                    s += qr[h][e] * kv_row[e];
                d[c][h] = s;
            }
            if (live[c])
                ++nlive;
        }
        // Independent reduction chains: their shuffle latencies overlap. The
        // scale and the mask both land here, once per row rather than per head.
        // Both terms are in natural units, so both take the log2e factor.
        const float l2e = ATTN_LOG2E;
#pragma unroll
        for (int c = 0; c < ATTN_CHUNK; ++c)
#pragma unroll
            for (int h = 0; h < ATTN_REP; ++h)
                d[c][h] = (warp_sum(d[c][h]) * a.scale + madd[c]) * l2e;

                // ---- one rescale for the whole chunk ----
#pragma unroll
        for (int h = 0; h < ATTN_REP; ++h) {
            float cm = -INFINITY;
#pragma unroll
            for (int c = 0; c < ATTN_CHUNK; ++c)
                if (live[c])
                    cm = fmaxf(cm, d[c][h]);
            const float m_new = fmaxf(m_run[h], cm);
            const float alpha = exp2_approx(m_run[h] - m_new);
            float p[ATTN_CHUNK];
            float lsum = 0.f;
#pragma unroll
            for (int c = 0; c < ATTN_CHUNK; ++c) {
                p[c] = live[c] ? exp2_approx(d[c][h] - m_new) : 0.f;
                lsum += p[c];
            }
            l_run[h] = l_run[h] * alpha + lsum;
            m_run[h] = m_new;
            // The rescale touches the accumulator once per chunk, and each of
            // the CHUNK terms is an independent FMA into it.
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e) {
                float s = acc[h][e] * alpha;
#pragma unroll
                for (int c = 0; c < ATTN_CHUNK; ++c)
                    s += p[c] * vrow[c][e];
                acc[h][e] = s;
            }
        }
        (void)nlive;
    }

    // ---- merge the workgroup's warps ----
    // Each lane owns its own ATTN_PER dims, so the merge is per-lane: the
    // running (m, l) are warp-wide scalars and every lane of a warp holds the
    // same value, so lane 0 publishes and everybody combines identically.
    __shared__ float s_m[ATTN_WARPS][ATTN_REP];
    __shared__ float s_l[ATTN_WARPS][ATTN_REP];
    __shared__ float s_acc[ATTN_WARPS][ATTN_REP][ATTN_D];
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < ATTN_REP; ++h) {
            s_m[warp][h] = m_run[h];
            s_l[warp][h] = l_run[h];
        }
    }
#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h)
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            s_acc[warp][h][d0 + e] = acc[h][e];
    __syncthreads();

#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h) {
        float m_all = -INFINITY;
        for (int w = 0; w < ATTN_WARPS; ++w)
            m_all = fmaxf(m_all, s_m[w][h]);
        float l_all = 0.f;
        float fin[ATTN_PER];
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            fin[e] = 0.f;
        for (int w = 0; w < ATTN_WARPS; ++w) {
            // A warp that saw no row has m = -inf and contributes nothing.
            if (s_m[w][h] == -INFINITY)
                continue;
            const float wgt = exp2_approx(s_m[w][h] - m_all);
            l_all += s_l[w][h] * wgt;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                fin[e] += s_acc[w][h][d0 + e] * wgt;
        }
        const int hq = hkv * ATTN_REP + h;
        if (a.splits == 1) {
            // Y is the Attention op's fp16 output, so the store is a half2 when
            // ATTN_PER is even (it is 4 here). ATTN_OUT_F16=0 keeps fp32, which
            // is what the standalone probe compares against a fp64 reference.
#if ATTN_OUT_F16
            __half *o =
                reinterpret_cast<__half *>(a.out) + (size_t)hq * a.D + d0;
            const float inv = a.vscale / (l_all + 1e-30f);
#pragma unroll
            for (int e = 0; e < ATTN_PER; e += 2)
                *reinterpret_cast<__half2 *>(o + e) =
                    __floats2half2_rn(fin[e] * inv, fin[e + 1] * inv);
#else
            float *o = a.out + (size_t)hq * a.D + d0;
            const float inv = a.vscale / (l_all + 1e-30f);
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                o[e] = fin[e] * inv;
#endif
        } else if (warp == 0) {
            // [splits, Hq, D + 2]: acc, then (m, l) so a combine pass can merge
            // slices with the same exp2 arithmetic used above.
            float *base = a.part + ((size_t)sl * a.Hq + hq) * (a.D + 2);
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                base[d0 + e] = fin[e];
            if (lane == 0) {
                base[a.D] = m_all;
                base[a.D + 1] = l_all;
            }
        }
    }
}

// Plain fp16 decode kernel (the shipped 21-parameter entry). Kept as its own
// symbol and parameter list so existing callers and probes are unchanged.
// MINBLK=2 keeps the register budget at the fp16 kernel's 64 regs/thread for
// 2 CTAs/SM occupancy; the fp8 cache build otherwise lands on 72 regs and
// loses a wave at every L (measured 0.91-0.95x of the fp16 kernel).
extern "C" __global__ void __launch_bounds__(ATTN_THREADS, 2)
    vkop_attn_decode_f16(const __half *q, __half *k, __half *v,
                         const __half *mask, float *out, float *part, int Hq,
                         int Hkv, int L, int D, int hpitch, const __half *knew,
                         const __half *vnew, int S, int kv_past, int splits,
                         int has_mask, float scale, float vscale,
                         int vnew_stride, int vnew_off) {
    attn_decode_body<0>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                        vnew, S, kv_past, splits, has_mask, scale, vscale,
                        vnew_stride, vnew_off, 1.0f);
}

// fp8 (E4M3) KV cache: 22 parameters (the 21 above plus cache_scale). The
// cache pointers are bytes ([Hkv, L, D] rows, head pitch hpitch bytes); Q,
// the fresh K/V rows and the mask stay fp16.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS, 2)
    vkop_attn_decode_f16_f8cache(const __half *q, unsigned char *k,
                                 unsigned char *v, const __half *mask,
                                 float *out, float *part, int Hq, int Hkv,
                                 int L, int D, int hpitch, const __half *knew,
                                 const __half *vnew, int S, int kv_past,
                                 int splits, int has_mask, float scale,
                                 float vscale, int vnew_stride, int vnew_off,
                                 float cache_scale) {
    attn_decode_body<1>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                        vnew, S, kv_past, splits, has_mask, scale, vscale,
                        vnew_stride, vnew_off, cache_scale);
}

// fp8 (E4M3) Q/K/V operands, no cache: 21 parameters, same order as the plain
// entry; q/k/v are bytes and knew/vnew/S/kv_past are ignored.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS, 2)
    vkop_attn_decode_f8(const unsigned char *q, unsigned char *k,
                        unsigned char *v, const __half *mask, float *out,
                        float *part, int Hq, int Hkv, int L, int D, int hpitch,
                        const __half *knew, const __half *vnew, int S,
                        int kv_past, int splits, int has_mask, float scale,
                        float vscale, int vnew_stride, int vnew_off) {
    attn_decode_body<2>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                        vnew, S, kv_past, splits, has_mask, scale, vscale,
                        vnew_stride, vnew_off, 1.0f);
}

// Merge [splits, Hq, D+2] partials into [Hq, D]. One lane per ATTN_PER dims,
// one warp per query head, so this is a copy-sized epilogue next to the main
// kernel's streaming.
extern "C" __global__ void __launch_bounds__(32)
    vkop_attn_combine_f16(const float *part, float *out, int Hq, int D,
                          int splits, float vscale) {
    const int hq = blockIdx.x;
    const int lane = threadIdx.x;
    const int d0 = lane * ATTN_PER;
    float m_all = -INFINITY;
    for (int s = 0; s < splits; ++s)
        m_all = fmaxf(m_all, part[((size_t)s * Hq + hq) * (D + 2) + D]);

    float l_all = 0.f;
    float fin[ATTN_PER];
#pragma unroll
    for (int e = 0; e < ATTN_PER; ++e)
        fin[e] = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float *base = part + ((size_t)s * Hq + hq) * (D + 2);
        const float m = base[D];
        if (m == -INFINITY)
            continue;
        const float wgt = exp2_approx(m - m_all);
        l_all += base[D + 1] * wgt;
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            fin[e] += base[d0 + e] * wgt;
    }
#if ATTN_OUT_F16
    __half *o = reinterpret_cast<__half *>(out) + (size_t)hq * D + d0;
    const float inv = vscale / (l_all + 1e-30f);
#pragma unroll
    for (int e = 0; e < ATTN_PER; e += 2)
        *reinterpret_cast<__half2 *>(o + e) =
            __floats2half2_rn(fin[e] * inv, fin[e + 1] * inv);
#else
    float *o = out + (size_t)hq * D + d0;
    const float inv = vscale / (l_all + 1e-30f);
#pragma unroll
    for (int e = 0; e < ATTN_PER; ++e)
        o[e] = fin[e] * inv;
#endif
}
