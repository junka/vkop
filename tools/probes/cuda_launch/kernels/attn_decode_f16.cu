// Copyright 2026 @junka
// Decode-step attention (q_len == 1) through VK_NV_cuda_kernel_launch, plus
// its general "row" and tiled "flash" forms and paged KV pool addressing.
//
// The decode shape a round actually presents, read off the KV-cache export: Q
// is [1, Hq, 1, D], K/V are [1, Hkv, L, D] with Hq/Hkv == rep (GQA), D = 128,
// and L grows every round. This is a GEMV, not a GEMM -- one multiply per byte
// loaded -- so the Vulkan coopmat path, whose whole cost model is amortising
// fragment loads against MMA work, has nothing to amortise here. What decides
// the time is how fast K and V can be streamed, which is a bandwidth and
// occupancy problem, not a tile problem.
//
// Three things dominate, and all three are organised around here:
//
//   * GQA. The REP query heads of a group all score the SAME KV rows. Reading K
//     and V per query head would move REP x the bytes for the same answer, so one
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
//
// Generalisation (row / flash / paged):
//
//   * Row form (vkop_attn_decode_*): one workgroup per (kv head, KV slice,
//     query row) -- grid (Hkv, splits, Qrows), so the decode shape is exactly
//     grid (Hkv, splits, 1) and unchanged in speed. Q/K_new/V_new/Y each carry
//     their own layout (row/head element strides computed on the host from the
//     per-operand seq_major bits), the additive mask is indexed [B,S,kv] flat,
//     causal masks j > kv_past + s per query row, and a combined rank-3 V is
//     addressed through vnew_stride/vnew_off.
//
//   * Tiled "flash" form (vkop_attn_flash_f16): one workgroup per (kv head,
//     BR-query-row tile, KV slice) -- the CUDA counterpart of
//     attention_flash.comp. Eight warps each own one m16 tile (16 query
//     (head, row) pairs of one kv head's GQA group); every K/V tile (BC = 64
//     rows) is staged once in shared
//     for all warps, so each K/V element is read once per BR*REP query rows
//     instead of once per row. QK^T and PV run on the tensor cores
//     (mma.m16n8k16, ldmatrix staging), one m16 tile per warp;
//     BR = ATTN_WARPS * ATTN_FLASH_M / ATTN_REP (64 query rows per block at
//     REP=2). Accumulators/softmax state match the row form's math (log2
//     domain, fp32, online rescale).
//
//   * Paged KV pool: the cache form's history rows come from a pool laid out
//     [N_pages, 2, Hkv, 64, D] through a uint32 page table (page = table[j>>6],
//     row = ((page*2 + c)*Hkv + h)*64 + (j & 63)), exactly attn_kv_row() in
//     shaders/common/attention_state.comp. This is orthogonal to row/flash:
//     both use the same kv_row() helper. Fresh rows (positions >= kv_past) are
//     ALWAYS read directly from the K_new/V_new inputs (as the Vulkan kernels
//     do), so attention never waits on a cache append; one designated
//     workgroup per kv head appends the fresh rows into the cache/pool at the
//     end for following rounds (present == past is required for this route).
//
//   * Cache-less form (has_cache == 0): kv_past is 0 and all KV rows come
//     from the K/V input operands (the "fresh" path), with no append.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef ATTN_D
#define ATTN_D 128
#endif
// Warps per workgroup: KV rows in flight per step (row form), and the query
// row groups of the tiled form.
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
// Flash form: query (head, row) pairs per warp mma tile (m16n8k16 -> 16).
// Each warp owns ATTN_FLASH_M pairs for the whole KV loop; the CTA owns
// ATTN_WARPS * ATTN_FLASH_M pairs = ATTN_FLASH_BR query rows of the GQA group
// (8 * 16 / 2 = 64 rows at rep 2).
#ifndef ATTN_FLASH_M
#define ATTN_FLASH_M 16
#endif
// Flash form: KV positions staged per shared-memory tile. Divides the 64-row
// page.
#ifndef ATTN_FLASH_BC
#define ATTN_FLASH_BC 64
#endif
// Shared row stride for K/V staging, in halfs: head_dim + 16 bytes of bank
// padding (8 halfs), so the 16-byte ldmatrix accesses across rows hit distinct
// banks. Must stay a multiple of 8 halfs (16 B).
#define ATTN_FLASH_STRIDE (ATTN_D + 8)
#define ATTN_FLASH_STRIDE_H2 (ATTN_FLASH_STRIDE / 2)
#define ATTN_FLASH_ROW_BYTES (ATTN_FLASH_STRIDE * 2)

#define ATTN_THREADS (ATTN_WARPS * 32)
// Halves one lane owns. 32 lanes * 4 == 128 == a whole row, so the row read is
// one coalesced 256 B transaction per warp.
#define ATTN_PER (ATTN_D / 32)
#define ATTN_FLASH_BR (ATTN_WARPS * ATTN_FLASH_M / ATTN_REP)

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Four contiguous 16-bit elements (one lane's ATTN_PER=4 row slice) through
// one 64-bit read and two half2 conversions instead of four scalar 16-bit
// loads. Only valid when the element offset is a multiple of 4 (all D=128
// row/head strides are).
__device__ __forceinline__ void load_half4(const __half *p, float *out) {
    union {
        uint2 u;
        __half2 h[2];
    } v;
    v.u = __ldg(reinterpret_cast<const uint2 *>(p));
    const float2 f0 = __half22float2(v.h[0]);
    const float2 f1 = __half22float2(v.h[1]);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
}

// log2(e): the kernel runs softmax in base 2 (ex2 is the hardware instruction,
// and CUDA has no __exp2f), but the scale and the mask it is handed are in
// NATURAL units -- the Vulkan kernel's `exp(s - m)`. Folding this factor into
// the score is what makes 2^(x*log2e) == e^x; without it the softmax runs at
// temperature 1/ln2 and every weight is wrong by a few 1e-3 (measured: 3.5e-3
// against a 3e-5 Vulkan baseline, which looks exactly like a race).
#define ATTN_LOG2E 1.4426950408889634f
// Running-max / empty-partial sentinel: -FLT_MAX, not -inf, so
// exp2(m - m_new) of two "empty" values is 1 instead of NaN (an all-masked
// row must produce zeros, not NaNs). Masked scores themselves stay -inf so
// exp2(-inf - m) == 0.
#define ATTN_M_INIT (-3.402823466e38f)

// 2^x through the hardware instruction directly. exp2f() lowers to
// ex2.approx.f32 plus a denormal-range guard (FSETP + FMUL 0.5 before and
// FMUL after every exp2); softmax inputs are <= 0 shifted scores, for which a
// result below the denormal range underflows to 0 anyway, so the ftz form is
// equivalent and drops 2 instructions per exp2 (measured +2% on b3). -inf maps
// to 0, which is what the callers rely on for empty splits and dead lanes.
__device__ __forceinline__ float exp2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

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

__device__ __forceinline__ unsigned pack_half2_bits(float a, float b) {
    union {
        __half2 h;
        unsigned u;
    } v;
    v.h = __floats2half2_rn(a, b);
    return v.u;
}

// Hardware E4M3 pack of two floats into one 16-bit pair (cvt.rn.satfinite
// .e4m3x2.f32 on sm_89+). Bit-exact with e4m3_encode_bits for every finite
// value except -0 (the shader's encoder maps -0 to 0x00, the hardware to
// 0x80): both decode to zero, and the cache writer's inputs are nonzero fp16
// rows, so the bytes compare equal on everything a cache actually holds.
__device__ __forceinline__ unsigned short e4m3x2_encode(float a, float b) {
    unsigned short out;
    asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n"
        : "=h"(out)
        : "f"(a), "f"(b));
    return out;
}

// Eight E4M3 bytes (one 8-byte row chunk, the width of one 16-byte shared
// staging chunk after decode) to eight fp16 values packed into a uint4,
// each multiplied by `scale`. The flash MODE 1 path passes cache_scale so
// staged history rows carry real units (fresh rows are raw fp16); MODE 2
// passes 1.0f (the host folds operand scales into a.scale/a.vscale).
__device__ __forceinline__ uint4 f8_chunk_to_half(uint2 v, float scale) {
    const float2 f0 = e4m3x2_decode((unsigned short)(v.x & 0xFFFFu));
    const float2 f1 = e4m3x2_decode((unsigned short)(v.x >> 16));
    const float2 f2 = e4m3x2_decode((unsigned short)(v.y & 0xFFFFu));
    const float2 f3 = e4m3x2_decode((unsigned short)(v.y >> 16));
    return make_uint4(pack_half2_bits(f0.x * scale, f0.y * scale),
                      pack_half2_bits(f1.x * scale, f1.y * scale),
                      pack_half2_bits(f2.x * scale, f2.y * scale),
                      pack_half2_bits(f3.x * scale, f3.y * scale));
}

} // namespace

// ELEMENT addressing shared by the row and flash bodies. Every layout is the
// per-operand layout bits AttentionPC.seq_major carries (shaders/common/
// seq_layout.comp): a row is D contiguous elements under either order, and
// what changes is the row/head stride. Batch is always 1 for this route (the
// cache form enforces it; the host declines batch > 1 for the cache-less one).
//
// The fresh KV row count `kv_new` is the seq axis of K/V operands: `seq` with a
// cache, `kv_len` without one. Query row count is `qrows` (== seq).
struct AttnArgs {
    const void *q;   // [Hq, qrows, D] fp16 (or bytes in MODE 2)
    void *k;         // cache: [Hkv, cap, D] base of K half; no-cache: unused
    void *v;         // cache: [Hkv, cap, D] base of V half; no-cache: unused
    const __half *mask; // additive [qrows, kv] fp16, or 0
    float *out;      // Y, fp16 when ATTN_OUT_F16
    float *part;     // [splits, Hq*qrows, D+2] fp32 when splits > 1
    unsigned *cnt;   // [Hq*qrows] split-completion counters (splits > 1)
    const __half *knew; // fresh K rows (or all K rows without a cache)
    const __half *vnew; // fresh V rows (or all V rows without a cache)
    const unsigned *page; // paged pool page table, or 0 (contiguous)
    int Hq, Hkv, L, D;
    int hpitch;      // elements between consecutive K/V cache heads
    int qrows;       // query rows (seq)
    int kv_past;
    int splits;
    int has_mask;
    int has_cache;
    float scale;
    float vscale;
    float cache_scale;
    // Address strides in ELEMENTS for query row / query head / fresh KV row /
    // fresh KV head / output row / output head.
    int q_row_off, q_head_off;
    int k_row_off, k_head_off;
    int v_row_off, v_head_off;
    int y_row_off, y_head_off;
    // Combined rank-3 V ([qrows, C_total]) when v_combined_stride > 0: fresh
    // row r starts at r*v_combined_stride + v_combined_off, and this head's
    // row at +(hkv*D). v_row_off / v_head_off are ignored in that form.
    int v_combined_stride;
    int v_combined_off;
    int causal;   // 1: mask j > (L - qrows) + s
    int paged;    // 1: pool addressing through `page`
    int qrow;     // row form: this block's query row (blockIdx.z)
};

template <int MODE>
struct ElemT;
template <>
struct ElemT<0> { using type = __half; };
template <>
struct ElemT<1> { using type = unsigned char; };
template <>
struct ElemT<2> { using type = unsigned char; };
template <>
struct ElemT<3> { using type = __nv_bfloat16; };

// Element offset for logical KV position j, channel c (0 K, 1 V), kv head h.
// History (j < kv_past with a cache) addresses the cache/pool; otherwise the
// fresh part addresses knew/vnew. `base_sel` picks the base pointer: 0 = the
// cache (`a.k`/`a.v`), 1 = the fresh input (`a.knew`/`a.vnew`).
__device__ __forceinline__ void kv_elem_off(const AttnArgs &a, int c, int h,
                                            int j, int &base_sel, int &off) {
    if (a.has_cache && j < a.kv_past) {
        base_sel = 0;
        if (a.paged) {
            const int p = int(__ldg(a.page + (j >> 6)));
            // Pool layout [N_pages, 2, Hkv, 64, D]: a.k and a.v both hold the
            // pool base, so the channel picks its half here.
            off = ((((p * 2 + c) * a.Hkv + h) << 6) + (j & 63)) * a.D;
        } else {
            // a.k / a.v are already the K half and the V half; hpitch is the
            // element pitch between consecutive KV heads.
            off = h * a.hpitch + j * a.D;
        }
        return;
    }
    base_sel = 1;
    const int r = j - a.kv_past;
    if (c == 1 && a.v_combined_stride > 0) {
        off = r * a.v_combined_stride + a.v_combined_off + h * a.D;
        return;
    }
    const int roff = c == 0 ? a.k_row_off : a.v_row_off;
    const int hoff = c == 0 ? a.k_head_off : a.v_head_off;
    off = r * roff + h * hoff;
}

// Addresses of fresh row r of kv head h in channel c: where its fp16 source
// lives and where it lands in the cache/pool (ELEMENT offset for MODE 0,
// BYTE offset for the fp8 cache).
__device__ __forceinline__ void fresh_row_locs(const AttnArgs &a, int c, int h,
                                               int r, const __half *&src,
                                               int &src_off, int &dst_off) {
    const int j = a.kv_past + r;
    const int D = a.D;
    if (c == 1 && a.v_combined_stride > 0) {
        src = a.vnew;
        src_off = r * a.v_combined_stride + a.v_combined_off + h * D;
    } else {
        src = c == 0 ? a.knew : a.vnew;
        src_off = r * (c == 0 ? a.k_row_off : a.v_row_off) +
                  h * (c == 0 ? a.k_head_off : a.v_head_off);
    }
    if (a.paged) {
        const int p = int(__ldg(a.page + (j >> 6)));
        dst_off = ((((p * 2 + c) * a.Hkv + h) << 6) + (j & 63)) * D;
    } else {
        dst_off = h * a.hpitch + j * D;
    }
}

// Copy one fresh KV row j = kv_past + r of kv head h into the cache/pool.
// `c` selects K (0) or V (1). Handles the per-operand fresh layouts, the
// combined rank-3 V, the paged pool and the fp8 cache encode.
template <int MODE>
__device__ __forceinline__ void append_fresh_row(const AttnArgs &a, int c,
                                                 int h, int r) {
    using CT = typename ElemT<MODE>::type;
    const int D = a.D;
    const __half *src;
    int src_off, dst_off;
    fresh_row_locs(a, c, h, r, src, src_off, dst_off);
    // Contiguous: a.k / a.v are already the K and V halves. Paged: both point
    // at the pool base and the channel picks its half above.
    CT *dst = reinterpret_cast<CT *>(c == 0 ? a.k : a.v) + (size_t)dst_off;
    if constexpr (MODE == 0) {
        const __half *s = src + src_off;
        for (int d = 0; d < D; d += 2) {
            *reinterpret_cast<__half2 *>(dst + d) =
                *reinterpret_cast<const __half2 *>(s + d);
        }
    } else if constexpr (MODE == 1) {
        const __half *s = src + src_off;
        const float inv = 1.0f / a.cache_scale;
        for (int d = 0; d < D; ++d)
            dst[d] = (unsigned char)e4m3_encode_bits(__half2float(s[d]) * inv);
    }
}

// Block-cooperative append of every fresh row of kv head h: one 4-element
// chunk per thread, flattened over [channel, fresh row, D/4], so adjacent
// lanes touch adjacent 4-byte words of a row (the per-thread whole-row loop
// above issued 1-byte stores with a D-byte stride between lanes and measured
// 25-155 us on L20 for one prefill chunk). Falls back to the per-row loop
// when a stride is not a multiple of 4 elements (not reachable at D=128).
template <int MODE>
__device__ __forceinline__ void append_fresh_rows(const AttnArgs &a, int h,
                                                  int nfresh, int tid,
                                                  int part = 0, int nparts = 1) {
    if constexpr (MODE == 0 || MODE == 1) {
        const int D = a.D;
        if (nparts < 1) nparts = 1;
        const bool vec_ok =
            (D & 3) == 0 && (a.k_row_off & 3) == 0 &&
            (a.v_row_off & 3) == 0 && (a.k_head_off & 3) == 0 &&
            (a.v_head_off & 3) == 0 &&
            (a.v_combined_stride <= 0 ||
             ((a.v_combined_stride & 3) == 0 && (a.v_combined_off & 3) == 0)) &&
            (a.paged || (a.hpitch & 3) == 0) &&
            (((reinterpret_cast<uintptr_t>(a.k) |
               reinterpret_cast<uintptr_t>(a.v) |
               reinterpret_cast<uintptr_t>(a.knew) |
               reinterpret_cast<uintptr_t>(a.vnew)) &
              7) == 0);
        if (!vec_ok) {
            if (part != 0) return;
            for (int i = tid; i < nfresh; i += ATTN_THREADS) {
                append_fresh_row<MODE>(a, 0, h, i);
                append_fresh_row<MODE>(a, 1, h, i);
            }
            return;
        }
        const int cw = D >> 2; // 4-element chunks per row
        const int total = 2 * nfresh * cw;
        const int step = nparts * ATTN_THREADS;
        if constexpr (MODE == 1) {
            const float inv = 1.0f / a.cache_scale;
            for (int idx = part * ATTN_THREADS + tid; idx < total;
                 idx += step) {
                const int w = idx % cw;
                const int row = idx / cw;
                const int r = row % nfresh;
                const int c = row / nfresh;
                const __half *src;
                int src_off, dst_off;
                fresh_row_locs(a, c, h, r, src, src_off, dst_off);
                const __half *s = src + src_off + (w << 2);
                const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(s));
                const __half2 h0 = *reinterpret_cast<const __half2 *>(&raw.x);
                const __half2 h1 = *reinterpret_cast<const __half2 *>(&raw.y);
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const unsigned short b0 = e4m3x2_encode(f0.x * inv, f0.y * inv);
                const unsigned short b1 = e4m3x2_encode(f1.x * inv, f1.y * inv);
                const unsigned word = (unsigned)b0 | ((unsigned)b1 << 16u);
                unsigned char *d =
                    reinterpret_cast<unsigned char *>(c == 0 ? a.k : a.v) +
                    dst_off + (w << 2);
                *reinterpret_cast<unsigned *>(d) = word;
            }
        } else {
            for (int idx = part * ATTN_THREADS + tid; idx < total;
                 idx += step) {
                const int w = idx % cw;
                const int row = idx / cw;
                const int r = row % nfresh;
                const int c = row / nfresh;
                const __half *src;
                int src_off, dst_off;
                fresh_row_locs(a, c, h, r, src, src_off, dst_off);
                const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(
                    src + src_off + (w << 2)));
                __half *d = reinterpret_cast<__half *>(c == 0 ? a.k : a.v) +
                            dst_off + (w << 2);
                *reinterpret_cast<uint2 *>(d) = raw;
            }
        }
    }
}

// ---- fused split-K combine -------------------------------------------------
// Splits of one (query head, query row) serialize through a per-row counter
// in `a.cnt` (zeroed once at allocation; the last split resets it to 0), so a
// split launch and its combine are ONE CUDA launch. Two CUDA launches inside
// one Vulkan command buffer are NOT ordered by vkCmdPipelineBarrier (measured:
// a separate append launch raced the attention launch), so a second combine
// launch would race the partial writes it reads.
//
// Each split block writes its partial, runs __threadfence(), then bumps the
// row's counter; the block that observes the old value == splits-1 reads all
// splits' partials (volatile loads bypass any stale L1 line) and writes Y.
__device__ __forceinline__ void combine_partials_row(const AttnArgs &a, int hq,
                                                     int s) {
    const int lane = threadIdx.x & 31;
    const int d0 = lane * ATTN_PER;
    const int D = a.D;
    const int PD = D + 2;
    const int nrows = a.Hq * a.qrows;
    const int row = hq * a.qrows + s;
    volatile const float *vp = a.part;
    float m_all = ATTN_M_INIT;
    for (int sl = 0; sl < a.splits; ++sl)
        m_all = fmaxf(m_all, vp[((size_t)sl * nrows + row) * PD + D]);
    float l_all = 0.f;
    float fin[ATTN_PER];
#pragma unroll
    for (int e = 0; e < ATTN_PER; ++e)
        fin[e] = 0.f;
    for (int sl = 0; sl < a.splits; ++sl) {
        const size_t base = ((size_t)sl * nrows + row) * PD;
        const float m = vp[base + D];
        if (m <= ATTN_M_INIT) continue;
        const float wgt = exp2_approx(m - m_all);
        l_all += vp[base + D + 1] * wgt;
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            fin[e] += vp[base + d0 + e] * wgt;
    }
    const float inv = a.vscale / (l_all + 1e-30f);
#if ATTN_OUT_F16
    __half *o = reinterpret_cast<__half *>(a.out) +
                (size_t)(s * a.y_row_off + hq * a.y_head_off + d0);
#pragma unroll
    for (int e = 0; e < ATTN_PER; e += 2)
        *reinterpret_cast<__half2 *>(o + e) =
            __floats2half2_rn(fin[e] * inv, fin[e + 1] * inv);
#else
    float *o = a.out + (size_t)(s * a.y_row_off + hq * a.y_head_off + d0);
#pragma unroll
    for (int e = 0; e < ATTN_PER; ++e)
        o[e] = fin[e] * inv;
#endif
}

// Bump the row's split counter (lane 0) and combine if this is the last split.
// Every lane of the owning warp calls this so the shfl stays uniform. The
// caller has already fenced the partial writes and __syncwarp()ed.
__device__ __forceinline__ void split_ticket(const AttnArgs &a, int hq, int s) {
    const int lane = threadIdx.x & 31;
    const int row = hq * a.qrows + s;
    unsigned old = 0;
    if (lane == 0) old = atomicAdd(&a.cnt[row], 1u);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == (unsigned)(a.splits - 1)) {
        if (lane == 0) atomicExch(&a.cnt[row], 0u);
        combine_partials_row(a, hq, s);
    }
}

// __shared__ scratch the row body's cross-warp merge uses, sized by the
// compile-time geometry (static so the host passes smem = 0).
struct RowShm {
    float m[ATTN_WARPS][ATTN_REP];
    float l[ATTN_WARPS][ATTN_REP];
    float acc[ATTN_WARPS][ATTN_REP][ATTN_D];
};

// Scalar params are forwarded one by one (a by-value struct parameter hung the
// GPU on this driver -- see core/CudaBridge.cpp).
template <int MODE>
__device__ __forceinline__ void attn_decode_body(
    const void *q_, void *k_, void *v_, const __half *mask, float *out,
    float *part, int Hq, int Hkv, int L, int D, int hpitch,
    const __half *knew, const __half *vnew, int S, int kv_past, int splits,
    int has_mask, float scale, float vscale, int vnew_stride, int vnew_off,
    float cache_scale, const unsigned *page, int qrows, int has_cache,
    int q_row_off, int q_head_off, int k_row_off, int k_head_off, int v_row_off,
    int v_head_off, int y_row_off, int y_head_off, int causal, int paged,
    unsigned *cnt) {
    AttnArgs a{};
    a.q = q_;
    a.k = k_;
    a.v = v_;
    a.mask = mask;
    a.out = out;
    a.part = part;
    a.cnt = cnt;
    a.knew = knew;
    a.vnew = vnew;
    a.page = page;
    a.Hq = Hq;
    a.Hkv = Hkv;
    a.L = L;
    a.D = D;
    a.hpitch = hpitch;
    a.qrows = qrows;
    a.kv_past = kv_past;
    a.splits = splits;
    a.has_mask = has_mask;
    a.has_cache = has_cache;
    a.scale = scale;
    a.vscale = vscale;
    a.cache_scale = cache_scale;
    a.q_row_off = q_row_off;
    a.q_head_off = q_head_off;
    a.k_row_off = k_row_off;
    a.k_head_off = k_head_off;
    a.v_row_off = v_row_off;
    a.v_head_off = v_head_off;
    a.y_row_off = y_row_off;
    a.y_head_off = y_head_off;
    a.v_combined_stride = vnew_stride;
    a.v_combined_off = vnew_off;
    a.causal = causal;
    a.paged = paged;
    a.qrow = 0;
    (void)S;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hkv = blockIdx.x % a.Hkv;
    const int s = blockIdx.x / a.Hkv; // query row
    const int sl = blockIdx.y;

    const int per = (a.L + a.splits - 1) / a.splits;
    const int j0 = sl * per;
    const int j1 = min(a.L, j0 + per);
    const int d0 = lane * ATTN_PER;

    // Append this round's fresh rows, once per KV head. All qrows blocks of a
    // KV head share the work in disjoint slices (the block's s index picks
    // the slice), so a long prefill does not serialize the whole encode in one
    // block per head. Blocks that append write identical bytes; none reads
    // them this launch (attention reads fresh rows from knew/vnew).
    if (sl == 0 && a.has_cache && a.knew && a.vnew && a.L > a.kv_past) {
        append_fresh_rows<MODE>(a, hkv, a.L - a.kv_past, tid, s, a.qrows);
    }

    // Q for every query head in this KV head's group, for query row s.
    const unsigned char *qbytes = reinterpret_cast<const unsigned char *>(q_);
    float qr[ATTN_REP][ATTN_PER];
    const int q_row_base = s * a.q_row_off;
#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h) {
        const int hq = hkv * ATTN_REP + h;
        const int qbase = q_row_base + hq * a.q_head_off + d0;
        if constexpr (MODE == 2) {
            const unsigned char *qp = qbytes + qbase;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                qr[h][e] = e4m3_decode_bits(__ldg(qp + e));
        } else {
            const __half *qp = reinterpret_cast<const __half *>(q_) + qbase;
            if constexpr (MODE == 0 && ATTN_PER == 4) {
                load_half4(qp, qr[h]);
            } else {
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e)
                    qr[h][e] = __half2float(__ldg(qp + e));
            }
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
        m_run[h] = ATTN_M_INIT;
        l_run[h] = 0.f;
    }

    // This warp's rows: j0+warp, stride ATTN_WARPS, ATTN_CHUNK at a time.
    for (int r0 = warp; r0 < (j1 - j0); r0 += ATTN_WARPS * ATTN_CHUNK) {
        // ---- score the chunk: ATTN_CHUNK rows, fully independent ----
        float d[ATTN_CHUNK][ATTN_REP];
        float vrow[ATTN_CHUNK][ATTN_PER];
        float madd[ATTN_CHUNK];
        bool live[ATTN_CHUNK];
#pragma unroll
        for (int c = 0; c < ATTN_CHUNK; ++c) {
            const int r = r0 + c * ATTN_WARPS;
            live[c] = r < (j1 - j0);
            // Dead chunk slots keep live/correct addresses by reusing the last
            // live row (the value is discarded via `live`).
            const int rr = live[c] ? r : (j1 - j0) - 1;
            const int j = j0 + rr;
            float kv_row[ATTN_PER];
            int ksel, vsel, koff, voff;
            kv_elem_off(a, 0, hkv, j, ksel, koff);
            kv_elem_off(a, 1, hkv, j, vsel, voff);
            const size_t ko = (size_t)koff + (size_t)d0;
            const size_t vo = (size_t)voff + (size_t)d0;
            if constexpr (MODE == 0) {
                const __half *hkp =
                    reinterpret_cast<const __half *>(ksel ? a.knew : a.k) + ko;
                const __half *hvp =
                    reinterpret_cast<const __half *>(vsel ? a.vnew : a.v) + vo;
                if constexpr (ATTN_PER == 4) {
                    load_half4(hkp, kv_row);
                    load_half4(hvp, vrow[c]);
                } else {
#pragma unroll
                    for (int e = 0; e < ATTN_PER; ++e)
                        kv_row[e] = __half2float(__ldg(hkp + e));
#pragma unroll
                    for (int e = 0; e < ATTN_PER; ++e)
                        vrow[c][e] = __half2float(__ldg(hvp + e));
                }
            } else if constexpr (MODE == 1) {
                // History is E4M3 bytes; decode and apply cache_scale so staged
                // values are in real units. Fresh rows are raw fp16, matching
                // the Vulkan kernels (fresh rows are never round-tripped for
                // the current round's attention). a.scale/a.vscale therefore
                // carry no cache_scale for MODE 1.
                const float cs = a.cache_scale;
                if (ksel) {
                    const __half *hkp =
                        reinterpret_cast<const __half *>(a.knew) + ko;
                    if constexpr (ATTN_PER == 4) {
                        load_half4(hkp, kv_row);
                    } else {
#pragma unroll
                        for (int e = 0; e < ATTN_PER; ++e)
                            kv_row[e] = __half2float(__ldg(hkp + e));
                    }
                } else {
                    const unsigned char *kpb =
                        reinterpret_cast<const unsigned char *>(a.k) + ko;
                    if constexpr (ATTN_PER == 4) {
                        const unsigned kw =
                            __ldg(reinterpret_cast<const unsigned *>(kpb));
                        const float2 k0 =
                            e4m3x2_decode((unsigned short)(kw & 0xFFFFu));
                        const float2 k1 =
                            e4m3x2_decode((unsigned short)(kw >> 16));
                        kv_row[0] = k0.x * cs; kv_row[1] = k0.y * cs;
                        kv_row[2] = k1.x * cs; kv_row[3] = k1.y * cs;
                    } else {
#pragma unroll
                        for (int e = 0; e < ATTN_PER; ++e)
                            kv_row[e] =
                                e4m3_decode_bits(__ldg(kpb + e)) * cs;
                    }
                }
                if (vsel) {
                    const __half *hvp =
                        reinterpret_cast<const __half *>(a.vnew) + vo;
                    if constexpr (ATTN_PER == 4) {
                        load_half4(hvp, vrow[c]);
                    } else {
#pragma unroll
                        for (int e = 0; e < ATTN_PER; ++e)
                            vrow[c][e] = __half2float(__ldg(hvp + e));
                    }
                } else {
                    const unsigned char *vpb =
                        reinterpret_cast<const unsigned char *>(a.v) + vo;
                    if constexpr (ATTN_PER == 4) {
                        const unsigned vw =
                            __ldg(reinterpret_cast<const unsigned *>(vpb));
                        const float2 v0 =
                            e4m3x2_decode((unsigned short)(vw & 0xFFFFu));
                        const float2 v1 =
                            e4m3x2_decode((unsigned short)(vw >> 16));
                        vrow[c][0] = v0.x * cs; vrow[c][1] = v0.y * cs;
                        vrow[c][2] = v1.x * cs; vrow[c][3] = v1.y * cs;
                    } else {
#pragma unroll
                        for (int e = 0; e < ATTN_PER; ++e)
                            vrow[c][e] =
                                e4m3_decode_bits(__ldg(vpb + e)) * cs;
                    }
                }
            } else {
                // MODE 2: Q/K/V operands are E4M3 bytes, no cache; the
                // operand buffers arrive through a.k/a.v (knew/vnew unused).
                const unsigned char *kpb =
                    reinterpret_cast<const unsigned char *>(a.k) + ko;
                const unsigned char *vpb =
                    reinterpret_cast<const unsigned char *>(a.v) + vo;
                if constexpr (ATTN_PER == 4) {
                    const unsigned vw =
                        __ldg(reinterpret_cast<const unsigned *>(vpb));
                    const unsigned kw =
                        __ldg(reinterpret_cast<const unsigned *>(kpb));
                    const float2 v0 =
                        e4m3x2_decode((unsigned short)(vw & 0xFFFFu));
                    const float2 v1 =
                        e4m3x2_decode((unsigned short)(vw >> 16));
                    const float2 k0 =
                        e4m3x2_decode((unsigned short)(kw & 0xFFFFu));
                    const float2 k1 =
                        e4m3x2_decode((unsigned short)(kw >> 16));
                    vrow[c][0] = v0.x; vrow[c][1] = v0.y;
                    vrow[c][2] = v1.x; vrow[c][3] = v1.y;
                    kv_row[0] = k0.x; kv_row[1] = k0.y;
                    kv_row[2] = k1.x; kv_row[3] = k1.y;
                } else {
#pragma unroll
                    for (int e = 0; e < ATTN_PER; ++e) {
                        vrow[c][e] = e4m3_decode_bits(__ldg(vpb + e));
                        kv_row[e] = e4m3_decode_bits(__ldg(kpb + e));
                    }
                }
            }
            // Additive mask [qrows, kv] flat (batch 1): absolute position j.
            madd[c] = 0.f;
            if (a.has_mask) {
                const float mv =
                    (lane == 0) ? __half2float(__ldg(a.mask + (size_t)s * a.L + j))
                                : 0.f;
                madd[c] = __shfl_sync(0xffffffffu, mv, 0);
            }
            // Causal: query row s sits at absolute position (L - qrows) + s
            // (kv_past with a cache, 0 past for a plain prefill). Positions
            // past the diagonal are masked to -inf; exp2(-inf - m) = 0.
            if (a.causal && j > (a.L - a.qrows) + s) madd[c] = -INFINITY;
#pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                float sc = 0.f;
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e)
                    sc += qr[h][e] * kv_row[e];
                d[c][h] = sc;
            }
        }
        // Independent reduction chains: their shuffle latencies overlap. The
        // scale and the mask both land here, once per row rather than per head.
        // Both terms are in natural units, so both take the log2e factor.
        const float l2e = ATTN_LOG2E;
#pragma unroll
        for (int c = 0; c < ATTN_CHUNK; ++c) {
            const bool is_neginf = madd[c] == -INFINITY;
#pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                float x = warp_sum(d[c][h]) * a.scale + madd[c];
                // A true -inf mask/causal entry stays -inf; log2e * -inf is
                // -inf anyway, but guard against NaN from a dead lane's
                // arithmetic when every entry is masked.
                d[c][h] = is_neginf ? -INFINITY : x * l2e;
            }
        }

        // ---- one rescale for the whole chunk ----
#pragma unroll
        for (int h = 0; h < ATTN_REP; ++h) {
            float cm = ATTN_M_INIT;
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
                float sc = acc[h][e] * alpha;
#pragma unroll
                for (int c = 0; c < ATTN_CHUNK; ++c)
                    sc += p[c] * vrow[c][e];
                acc[h][e] = sc;
            }
        }
    }

    // ---- merge the workgroup's warps ----
    // Each lane owns its own ATTN_PER dims, so the merge is per-lane: the
    // running (m, l) are warp-wide scalars and every lane of a warp holds the
    // same value, so lane 0 publishes and everybody combines identically.
    __shared__ RowShm shm;
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < ATTN_REP; ++h) {
            shm.m[warp][h] = m_run[h];
            shm.l[warp][h] = l_run[h];
        }
    }
#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h)
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            shm.acc[warp][h][d0 + e] = acc[h][e];
    __syncthreads();

#pragma unroll
    for (int h = 0; h < ATTN_REP; ++h) {
        float m_all = ATTN_M_INIT;
        for (int w = 0; w < ATTN_WARPS; ++w)
            m_all = fmaxf(m_all, shm.m[w][h]);
        float l_all = 0.f;
        float fin[ATTN_PER];
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            fin[e] = 0.f;
        for (int w = 0; w < ATTN_WARPS; ++w) {
            const float wgt = exp2_approx(shm.m[w][h] - m_all);
            l_all += shm.l[w][h] * wgt;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                fin[e] += shm.acc[w][h][d0 + e] * wgt;
        }
        const int hq = hkv * ATTN_REP + h;
        if (a.splits == 1) {
            // Y is the Attention op's fp16 output: row head/row element strides
            // from the per-operand layout. ATTN_OUT_F16=0 keeps fp32, which is
            // what the standalone probe compares against a fp64 reference.
#if ATTN_OUT_F16
            __half *o = reinterpret_cast<__half *>(a.out) +
                        (size_t)(s * a.y_row_off + hq * a.y_head_off + d0);
            const float inv = a.vscale / (l_all + 1e-30f);
#pragma unroll
            for (int e = 0; e < ATTN_PER; e += 2)
                *reinterpret_cast<__half2 *>(o + e) =
                    __floats2half2_rn(fin[e] * inv, fin[e + 1] * inv);
#else
            float *o = a.out + (size_t)(s * a.y_row_off + hq * a.y_head_off + d0);
            const float inv = a.vscale / (l_all + 1e-30f);
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                o[e] = fin[e] * inv;
#endif
        } else if (warp == 0) {
            // [splits, Hq*qrows, D + 2]: acc, then (m, l) so the fused combine
            // below merges slices with the same exp2 arithmetic used above.
            const int row = hq * a.qrows + s;
            float *base =
                a.part + ((size_t)sl * (size_t)(a.Hq * a.qrows) + row) *
                             (size_t)(a.D + 2);
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                base[d0 + e] = fin[e];
            if (lane == 0) {
                base[a.D] = m_all;
                base[a.D + 1] = l_all;
            }
        }
    }
    if (a.splits > 1 && warp == 0) {
        // Fused split-K combine (see combine_partials_row): only warp 0 wrote
        // partials, so it fences them and runs the per-row split ticket.
        // Fence EVERY lane's stores before lane 0's atomic, hence
        // __threadfence() then __syncwarp() (the reverse leaves the other
        // lanes' partials un-fenced when the counter is bumped).
        __threadfence();
        __syncwarp();
#pragma unroll
        for (int h = 0; h < ATTN_REP; ++h)
            split_ticket(a, hkv * ATTN_REP + h, s);
    }
}

// ---------------------------------------------------------------------------
// Tiled "flash" form: BR query rows of a kv head's GQA group per workgroup,
// K/V staged in shared per BC-row tile, QK^T and PV on the tensor cores.
//
// Geometry: the block owns BR*REP query (head, row) pairs as one stacked
// matrix M = BR*REP. Each warp owns one m16 tile (16 pairs = 8 consecutive
// query rows of both heads), so ATTN_WARPS warps cover M = 128 at rep 2.
// The KV tile is BC = 64 rows staged in shared (bank-padded stride).
//
//   * QK^T: A = Q m16 x k16 fragments are loaded once from global into
//     registers (8 k16 chunks = 32 regs) before the KV loop; B = K^T uses
//     ldmatrix.x2 (non-trans) on the [BC][D] K tile, which is already in the
//     n-major fragment layout. mma.m16n8k16.f32.f16 for every n8 column group.
//   * Softmax: the m16n8 accumulator layout puts each row's 8 columns of an
//     n8 group in the 4 tig lanes of a quad, so row max / sum reduce with two
//     shfl_xor(1,2) inside the quad -- no shared memory.
//   * PV: the probability matrix P (m16 x BC) is already in the A fragment
//     layout (the n8 pair of the score accumulators packs directly into the
//     two k16 halves); V uses ldmatrix.x4.trans pairing two n8 D tiles.
//
// Fresh rows are addressed exactly like the row form but through the shared
// staging; one designated block (split 0, tile 0) appends.
// ---------------------------------------------------------------------------
// The staging rows are raw 32-bit words (two 16-bit elements) so the same
// buffer serves fp16 (MODE 0/1), fp8-decoded-to-fp16 (MODE 2) and bf16
// (MODE 3): ldmatrix reads the 16-bit lanes without caring which format they
// hold, and the matching mma instruction picks the interpretation.
struct __align__(16) FlashShm {
    unsigned k[ATTN_FLASH_BC][ATTN_FLASH_STRIDE_H2];
    unsigned v[ATTN_FLASH_BC][ATTN_FLASH_STRIDE_H2];
};

__device__ __forceinline__ unsigned fsh_smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
#ifdef ATTN_DBUF
__device__ __forceinline__ void fsh_cp_async16(unsigned dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void fsh_cp_async16_z(unsigned dst, const void *src,
                                                 int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(n));
}
__device__ __forceinline__ void fsh_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void fsh_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif
__device__ __forceinline__ void fsh_ldsm_x2(unsigned (&r)[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}
__device__ __forceinline__ void fsh_ldsm_x4_trans(unsigned (&r)[4],
                                                  unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void fsh_mma_f16(float (&d)[4],
                                            const unsigned (&a)[4],
                                            const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void fsh_mma_bf16(float (&d)[4],
                                             const unsigned (&a)[4],
                                             const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int MODE>
__device__ __forceinline__ void fsh_mma(float (&d)[4],
                                        const unsigned (&a)[4],
                                        const unsigned (&b)[2]) {
    if constexpr (MODE == 3)
        fsh_mma_bf16(d, a, b);
    else
        fsh_mma_f16(d, a, b);
}
__device__ __forceinline__ unsigned fsh_half2_bits(__half2 h) {
    union {
        __half2 h;
        unsigned u;
    } v;
    v.h = h;
    return v.u;
}
__device__ __forceinline__ unsigned fsh_bf2_bits(__nv_bfloat162 h) {
    union {
        __nv_bfloat162 h;
        unsigned u;
    } v;
    v.h = h;
    return v.u;
}
__device__ __forceinline__ float fsh_quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}
__device__ __forceinline__ float fsh_quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

// Split-K combine for one row owned by a 4-lane quad (tig = 0..3): each lane
// owns 2 dims per n8 D tile (16 tiles -> 32 dims), so the quad writes the
// whole 128-dim output row. The per-row ticket is broadcast with a per-group
// shfl, and every lane in the warp calls it (pass `valid` so an invalid row's
// group never bumps its counter).
template <int MODE>
__device__ __forceinline__ void flash_combine_quad(const AttnArgs &a, int hq,
                                                   int s, int tig) {
    const int D = a.D;
    const int PD = D + 2;
    const int nrows = a.Hq * a.qrows;
    const int row = hq * a.qrows + s;
    volatile const float *vp = a.part;
    float m_all = ATTN_M_INIT;
    for (int sl = 0; sl < a.splits; ++sl)
        m_all = fmaxf(m_all, vp[((size_t)sl * nrows + row) * PD + D]);
    float l_all = 0.f;
    float fin[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) fin[i] = 0.f;
    for (int sl = 0; sl < a.splits; ++sl) {
        const size_t base = ((size_t)sl * nrows + row) * PD;
        const float m = vp[base + D];
        if (m <= ATTN_M_INIT) continue;
        const float wgt = exp2_approx(m - m_all);
        l_all += vp[base + D + 1] * wgt;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = nt * 8 + 2 * tig;
            fin[2 * nt] += vp[base + d] * wgt;
            fin[2 * nt + 1] += vp[base + d + 1] * wgt;
        }
    }
    const float inv = a.vscale / (l_all + 1e-30f);
#if ATTN_OUT_F16
    if constexpr (MODE == 3) {
        __nv_bfloat16 *o =
            reinterpret_cast<__nv_bfloat16 *>(a.out) +
            (size_t)(s * a.y_row_off + hq * a.y_head_off);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = nt * 8 + 2 * tig;
            *reinterpret_cast<__nv_bfloat162 *>(o + d) =
                __floats2bfloat162_rn(fin[2 * nt] * inv,
                                      fin[2 * nt + 1] * inv);
        }
    } else {
        __half *o = reinterpret_cast<__half *>(a.out) +
                    (size_t)(s * a.y_row_off + hq * a.y_head_off);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = nt * 8 + 2 * tig;
            *reinterpret_cast<__half2 *>(o + d) = __floats2half2_rn(
                fin[2 * nt] * inv, fin[2 * nt + 1] * inv);
        }
    }
#else
    float *o = a.out + (size_t)(s * a.y_row_off + hq * a.y_head_off);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d = nt * 8 + 2 * tig;
        o[d] = fin[2 * nt] * inv;
        o[d + 1] = fin[2 * nt + 1] * inv;
    }
#endif
}

template <int MODE>
__device__ __forceinline__ void flash_split_ticket(const AttnArgs &a, int hq,
                                                   int s, int tig, bool valid) {
    const int lane = threadIdx.x & 31;
    const unsigned qmask = 0xFu << (lane & ~3);
    const int row = hq * a.qrows + s;
    unsigned old = 0;
    if (valid && tig == 0) old = atomicAdd(&a.cnt[row], 1u);
    // Per-quad mask: the combine branch below is per row (per quad), so other
    // quads in the warp may be inside flash_combine_quad when this shfl runs.
    old = __shfl_sync(qmask, old, lane & ~3);
    if (valid && old == (unsigned)(a.splits - 1)) {
        if (tig == 0) atomicExch(&a.cnt[row], 0u);
        flash_combine_quad<MODE>(a, hq, s, tig);
    }
}

template <int MODE>
__device__ __forceinline__ void attn_flash_body(
    const void *q_, void *k_, void *v_, const __half *mask, float *out,
    float *part, int Hq, int Hkv, int L, int D, int hpitch,
    const __half *knew, const __half *vnew, int S, int kv_past, int splits,
    int has_mask, float scale, float vscale, int vnew_stride, int vnew_off,
    float cache_scale, const unsigned *page, int qrows, int has_cache,
    int q_row_off, int q_head_off, int k_row_off, int k_head_off, int v_row_off,
    int v_head_off, int y_row_off, int y_head_off, int causal, int paged,
    unsigned *cnt) {
    AttnArgs a{};
    a.q = q_;
    a.k = k_;
    a.v = v_;
    a.mask = mask;
    a.out = out;
    a.part = part;
    a.cnt = cnt;
    a.knew = knew;
    a.vnew = vnew;
    a.page = page;
    a.Hq = Hq;
    a.Hkv = Hkv;
    a.L = L;
    a.D = D;
    a.hpitch = hpitch;
    a.qrows = qrows;
    a.kv_past = kv_past;
    a.splits = splits;
    a.has_mask = has_mask;
    a.has_cache = has_cache;
    a.scale = scale;
    a.vscale = vscale;
    a.cache_scale = cache_scale;
    a.q_row_off = q_row_off;
    a.q_head_off = q_head_off;
    a.k_row_off = k_row_off;
    a.k_head_off = k_head_off;
    a.v_row_off = v_row_off;
    a.v_head_off = v_head_off;
    a.y_row_off = y_row_off;
    a.y_head_off = y_head_off;
    a.v_combined_stride = vnew_stride;
    a.v_combined_off = vnew_off;
    a.causal = causal;
    a.paged = paged;
    a.qrow = 0;
    (void)S;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    // Query tiles fastest inside a kv head (block = hkv*ntiles + tile): on a
    // multi-query-head-per-kv-head group (rep > 1) and especially on MHA
    // (rep == 1, where every head has its own K/V) the concurrently resident
    // CTAs then walk the SAME K/V head in lockstep, so each K/V row is fetched
    // from DRAM once and served to the rest from L2 instead of being re-read
    // by every query tile of every head.
    const int ntiles = (a.qrows + ATTN_FLASH_BR - 1) / ATTN_FLASH_BR;
    const int bid = (int)blockIdx.x;
    const int hkv = bid / ntiles;
    const int tile = bid - hkv * ntiles;
    const int sl = blockIdx.y;
    const int row0 = tile * ATTN_FLASH_BR;

    const int per = (a.L + a.splits - 1) / a.splits;
    const int j0 = sl * per;
    const int j1 = min(a.L, j0 + per);
    // A causal block never needs a KV position past the diagonal of its LAST
    // query row: every row of this BR-row tile sees only j <= lim_last. This
    // halves a causal prefill's KV tiles (and makes late splits empty when a
    // prefill's kv_len is the query length). Non-causal leaves j_end == j1.
    const int qrow_last = min(row0 + ATTN_FLASH_BR - 1, a.qrows - 1);
    const int lim_last =
        a.causal ? ((a.L - a.qrows) + qrow_last) : (a.L - 1);
    const int j_end = min(j1, lim_last + 1);

    // Append fresh rows once per kv head. All (tile, split) blocks of a KV
    // head share the work in disjoint slices; with one tile and one split
    // this collapses to the old tile==0, split==0 owner. Attention reads fresh
    // rows from knew/vnew, so no block depends on this write until next round.
#ifdef ATTN_DBUF
    if constexpr (MODE == 3) {
        // Cache-less bf16 never appends (has_cache is 0), but keeping the
        // block in the original owner-only loop shape preserves ptxas's
        // scheduling of the ATTN_DBUF main loop. The generic cooperative call
        // below changes the prologue enough that ptxas hoists QK HMMAs/loads
        // differently and loses ~8% (measured tx L20 S=19804: 102.6 vs 111.3
        // ms). The default (non-ATTN_DBUF) build keeps the shared form.
        if (sl == 0 && tile == 0 && a.has_cache && a.knew && a.vnew &&
            a.L > a.kv_past) {
            const int nfresh = a.L - a.kv_past;
            for (int i = tid; i < nfresh; i += ATTN_THREADS) {
                append_fresh_row<MODE>(a, 0, hkv, i);
                append_fresh_row<MODE>(a, 1, hkv, i);
            }
        }
    } else if (a.has_cache && a.knew && a.vnew && a.L > a.kv_past) {
        const int nparts = ntiles * a.splits;
        append_fresh_rows<MODE>(a, hkv, a.L - a.kv_past, tid,
                                tile + sl * ntiles, nparts);
    }
#else
    if (a.has_cache && a.knew && a.vnew && a.L > a.kv_past) {
        const int nparts = ntiles * a.splits;
        append_fresh_rows<MODE>(a, hkv, a.L - a.kv_past, tid,
                                tile + sl * ntiles, nparts);
    }
#endif

    const unsigned char *qbytes = reinterpret_cast<const unsigned char *>(q_);
    // Load a half2 of Q for pair g (0..BR*REP-1) at dim koff (even). Invalid
    // query rows and pairs past qrows read as zero.
    auto load_q2 = [&](int g, int koff) -> unsigned {
        const int qs = row0 + g / ATTN_REP;
        if (qs >= a.qrows) return 0u;
        const int qh = hkv * ATTN_REP + (g % ATTN_REP);
        const size_t base =
            (size_t)qs * a.q_row_off + (size_t)qh * a.q_head_off + koff;
        if constexpr (MODE == 3) {
            const unsigned short *p =
                reinterpret_cast<const unsigned short *>(q_) + base;
            return __ldg(reinterpret_cast<const unsigned *>(p));
        } else if constexpr (MODE == 2) {
            const unsigned char *p = qbytes + base;
            const unsigned short w =
                __ldg(reinterpret_cast<const unsigned short *>(p));
            const float2 f = e4m3x2_decode(w);
            return fsh_half2_bits(__floats2half2_rn(f.x, f.y));
        } else {
            const __half *p =
                reinterpret_cast<const __half *>(q_) + base;
            return fsh_half2_bits(__ldg(reinterpret_cast<const __half2 *>(p)));
        }
    };

    // This lane's two m16 rows (gid and gid+8) inside the warp's tile.
    const int g0 = warp * ATTN_FLASH_M + gid;
    const int g1 = g0 + 8;
    const int qs0 = row0 + g0 / ATTN_REP;
    const int qs1 = row0 + g1 / ATTN_REP;
    const int qh0 = hkv * ATTN_REP + (g0 % ATTN_REP);
    const int qh1 = hkv * ATTN_REP + (g1 % ATTN_REP);
    const bool valid0 = qs0 < a.qrows;
    const bool valid1 = qs1 < a.qrows;
    const int lim0 = a.causal ? ((a.L - a.qrows) + qs0) : 0x7fffffff;
    const int lim1 = a.causal ? ((a.L - a.qrows) + qs1) : 0x7fffffff;

    // Q A-fragments: one m16k16 per k16 chunk (D / 16 = 8 chunks), held in
    // registers for the whole KV loop.
    unsigned qf[ATTN_D / 16][4];
#pragma unroll
    for (int kk = 0; kk < ATTN_D / 16; ++kk) {
        const int k0 = kk * 16 + 2 * tig;
        qf[kk][0] = load_q2(g0, k0);
        qf[kk][1] = load_q2(g1, k0);
        qf[kk][2] = load_q2(g0, k0 + 8);
        qf[kk][3] = load_q2(g1, k0 + 8);
    }

    float m_run0 = ATTN_M_INIT, l_run0 = 0.f;
    float m_run1 = ATTN_M_INIT, l_run1 = 0.f;
    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.f;

#ifdef ATTN_DBUF
    extern __shared__ __align__(16) unsigned char fsh_dyn[];
    FlashShm *shm_all = reinterpret_cast<FlashShm *>(fsh_dyn);
    FlashShm &shm = shm_all[0];
    const int HW = a.D / 2; // half2 words per row
    const unsigned kbase = fsh_smem_u32(&shm_all[0].k[0][0]);
    const unsigned vbase = fsh_smem_u32(&shm_all[0].v[0][0]);
#else
    __shared__ FlashShm shm;
    const int HW = a.D / 2; // half2 words per row
    const unsigned kbase = fsh_smem_u32(&shm.k[0][0]);
    const unsigned vbase = fsh_smem_u32(&shm.v[0][0]);
#endif

    // Cache-less bf16 K/V rows at the standard strides (H3 self-attention):
    // stage with 16-byte vector loads and one shift for the row offset. The
    // generic element loop below costs an integer divide per element plus a
    // branchy kv_elem_off per word and issues 32-bit loads; measured with a
    // clock64 phase split on b3 (S=19804), staging was 8441 of 14870 cycles
    // per KV tile (57%). This path took the kernel from 31.9 to 60.5 TF/s at
    // S=19804 and 26.2 to 59.5 TF/s at S=75904.
    //
    // Pipelined: the NEXT tile's loads are issued into registers before
    // QK/softmax/PV of the current tile and stored to shared only after the
    // trailing __syncthreads(), so global load latency overlaps the ~6000
    // cycles of tensor-core work instead of sitting in front of it.
    const bool fast_stage =
        (MODE == 3 ? !a.has_cache
                   : (MODE == 0 || MODE == 2 || (MODE == 1 && a.has_cache))) &&
        a.v_combined_stride <= 0 && !a.paged &&
        (a.k_row_off & 7) == 0 && (a.v_row_off & 7) == 0 &&
        (a.k_head_off & 7) == 0 && (a.v_head_off & 7) == 0 &&
        (MODE == 2
             ? (((reinterpret_cast<uintptr_t>(a.k) |
                  reinterpret_cast<uintptr_t>(a.v)) &
                 7) == 0)
             : (((reinterpret_cast<uintptr_t>(a.knew) |
                  reinterpret_cast<uintptr_t>(a.vnew)) &
                 15) == 0 &&
                (!a.has_cache ||
                 ((a.hpitch & 7) == 0 &&
                  ((reinterpret_cast<uintptr_t>(a.k) |
                    reinterpret_cast<uintptr_t>(a.v)) & 15) == 0))));

    // Staging layout: STAGE_VEC uint4 chunks per row; a warp reads two whole
    // rows (lanes 0..15 = chunk columns 0..15 of one row, coalesced), and each
    // thread owns one chunk column (sw) of a row slot (sr) that advances by
    // ROWS_PASS per pass, so the chunk column is loop-invariant and K then V
    // is a compile-time split (no per-element mat select).
    constexpr int STAGE_VEC = ATTN_D / 8; // uint4 chunks per row
    static_assert(STAGE_VEC == 16, "staging assumes 16-byte chunks per row");
    constexpr int ROWS_PASS = ATTN_THREADS / STAGE_VEC;
    static_assert(ATTN_FLASH_BC % ROWS_PASS == 0, "tile rows divide threads");
    constexpr int K_ITERS = ATTN_FLASH_BC / ROWS_PASS;
    constexpr int STAGE_ITERS = 2 * K_ITERS;
    const int sr = tid / STAGE_VEC;              // row slot (0..ROWS_PASS-1)
    const int sw = tid - sr * STAGE_VEC;         // chunk column (0..15)
    const uint4 *kp = nullptr;   // fresh rows, 16-bit (MODE 0/3/1)
    const uint4 *vp = nullptr;
    const uint4 *kc = nullptr;   // cache rows, raw fp16 (MODE 0)
    const uint4 *vc = nullptr;
    const uint2 *kc8 = nullptr;  // fp8 cache rows (MODE 1), 8 B per chunk
    const uint2 *vc8 = nullptr;
    const uint2 *kf8 = nullptr;  // fp8 operand rows (MODE 2), 8 B per chunk
    const uint2 *vf8 = nullptr;
    int krs = 0, vrs = 0; // fresh / operand row strides in 16-bit uint4 chunks
    int krs8 = 0, vrs8 = 0; // fp8 row strides in 8-byte uint2 chunks
    constexpr int F8_VECS = ATTN_D / 8; // 8-byte chunks per fp8 row
    if constexpr (MODE == 3 || MODE == 0 || MODE == 1) {
        kp = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const unsigned short *>(a.knew) +
            (size_t)hkv * a.k_head_off);
        vp = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const unsigned short *>(a.vnew) +
            (size_t)hkv * a.v_head_off);
        krs = a.k_row_off >> 3;
        vrs = a.v_row_off >> 3;
        if constexpr (MODE == 0) {
            if (a.has_cache) {
                kc = reinterpret_cast<const uint4 *>(
                    reinterpret_cast<const unsigned short *>(a.k) +
                    (size_t)hkv * a.hpitch);
                vc = reinterpret_cast<const uint4 *>(
                    reinterpret_cast<const unsigned short *>(a.v) +
                    (size_t)hkv * a.hpitch);
            }
        }
        if constexpr (MODE == 1) {
            // fp8 cache rows: D bytes = F8_VECS 8-byte chunks per row; the
            // head pitch is in BYTES (host contract for an fp8 cache).
            kc8 = reinterpret_cast<const uint2 *>(
                reinterpret_cast<const unsigned char *>(a.k) +
                (size_t)hkv * a.hpitch);
            vc8 = reinterpret_cast<const uint2 *>(
                reinterpret_cast<const unsigned char *>(a.v) +
                (size_t)hkv * a.hpitch);
        }
    }
    if constexpr (MODE == 2) {
        kf8 = reinterpret_cast<const uint2 *>(
            reinterpret_cast<const unsigned char *>(a.k) +
            (size_t)hkv * a.k_head_off);
        vf8 = reinterpret_cast<const uint2 *>(
            reinterpret_cast<const unsigned char *>(a.v) +
            (size_t)hkv * a.v_head_off);
        krs8 = a.k_row_off >> 3;
        vrs8 = a.v_row_off >> 3;
    }
    uint4 pv[STAGE_ITERS];
    // A full tile is wholly inside [kv_past, j_end) (fresh rows) or wholly
    // in [0, kv_past) (cache history, contiguous), so the loads need no
    // predicate/select. Only the one tile that straddles kv_past (or the tail
    // tile) takes the per-row path.
    auto stage_load = [&](int tbase) {
        if constexpr (MODE == 3 || MODE == 0 || MODE == 1 || MODE == 2) {
            const bool full_fresh =
                tbase >= a.kv_past &&
                tbase + ATTN_FLASH_BC <= j_end &&
                tbase + ATTN_FLASH_BC <= a.L;
            const bool full_hist =
                (MODE == 0 || MODE == 1) && a.has_cache &&
                tbase + ATTN_FLASH_BC <= a.kv_past &&
                tbase + ATTN_FLASH_BC <= j_end &&
                tbase + ATTN_FLASH_BC <= a.L;
            if (full_hist) {
                if constexpr (MODE == 0) {
                    const uint4 *kb = kc + (size_t)tbase * STAGE_VEC + sw;
                    const uint4 *vb = vc + (size_t)tbase * STAGE_VEC + sw;
#pragma unroll
                    for (int it = 0; it < K_ITERS; ++it) {
                        const int rr = sr + it * ROWS_PASS;
                        pv[it] = __ldg(kb + (size_t)rr * STAGE_VEC);
                        pv[K_ITERS + it] =
                            __ldg(vb + (size_t)rr * STAGE_VEC);
                    }
                } else if constexpr (MODE == 1) {
                    // Decode 8 E4M3 bytes per chunk (one uint2) into a 16-byte
                    // fp16 shared chunk, applying cache_scale so staged history
                    // is in real units like Vulkan's kvq_word.
                    const uint2 *kb = kc8 + (size_t)tbase * F8_VECS + sw;
                    const uint2 *vb = vc8 + (size_t)tbase * F8_VECS + sw;
                    const float cs = a.cache_scale;
#pragma unroll
                    for (int it = 0; it < K_ITERS; ++it) {
                        const int rr = sr + it * ROWS_PASS;
                        pv[it] = f8_chunk_to_half(
                            __ldg(kb + (size_t)rr * F8_VECS), cs);
                        pv[K_ITERS + it] = f8_chunk_to_half(
                            __ldg(vb + (size_t)rr * F8_VECS), cs);
                    }
                }
            } else if (full_fresh) {
                if constexpr (MODE == 2) {
                    const uint2 *kb = kf8 + (size_t)tbase * krs8 + sw;
                    const uint2 *vb = vf8 + (size_t)tbase * vrs8 + sw;
#pragma unroll
                    for (int it = 0; it < K_ITERS; ++it) {
                        const int rr = sr + it * ROWS_PASS;
                        pv[it] = f8_chunk_to_half(
                            __ldg(kb + (size_t)rr * krs8), 1.0f);
                        pv[K_ITERS + it] = f8_chunk_to_half(
                            __ldg(vb + (size_t)rr * vrs8), 1.0f);
                    }
                } else {
                    const int rbase = tbase - a.kv_past;
                    const uint4 *kb = kp + (size_t)rbase * krs + sw;
                    const uint4 *vb = vp + (size_t)rbase * vrs + sw;
#pragma unroll
                    for (int it = 0; it < K_ITERS; ++it) {
                        const int rr = sr + it * ROWS_PASS;
                        pv[it] = __ldg(kb + (size_t)rr * krs);
                        pv[K_ITERS + it] = __ldg(vb + (size_t)rr * vrs);
                    }
                }
            } else {
#pragma unroll
                for (int it = 0; it < K_ITERS; ++it) {
                    const int rr = sr + it * ROWS_PASS;
                    const int j = tbase + rr;
                    const bool ok = j < j_end && j < a.L;
                    uint4 kw = make_uint4(0, 0, 0, 0);
                    uint4 vw = make_uint4(0, 0, 0, 0);
                    if (ok) {
                        if constexpr (MODE == 0) {
                            if (a.has_cache && j < a.kv_past) {
                                const uint4 *kb =
                                    kc + (size_t)j * STAGE_VEC + sw;
                                const uint4 *vb =
                                    vc + (size_t)j * STAGE_VEC + sw;
                                kw = __ldg(kb);
                                vw = __ldg(vb);
                            } else {
                                const int r = j - a.kv_past;
                                const uint4 *kb =
                                    kp + (size_t)r * krs + sw;
                                const uint4 *vb =
                                    vp + (size_t)r * vrs + sw;
                                kw = __ldg(kb);
                                vw = __ldg(vb);
                            }
                        } else if constexpr (MODE == 1) {
                            if (a.has_cache && j < a.kv_past) {
                                const uint2 *kb =
                                    kc8 + (size_t)j * F8_VECS + sw;
                                const uint2 *vb =
                                    vc8 + (size_t)j * F8_VECS + sw;
                                kw = f8_chunk_to_half(__ldg(kb), a.cache_scale);
                                vw = f8_chunk_to_half(__ldg(vb), a.cache_scale);
                            } else {
                                const int r = j - a.kv_past;
                                const uint4 *kb =
                                    kp + (size_t)r * krs + sw;
                                const uint4 *vb =
                                    vp + (size_t)r * vrs + sw;
                                kw = __ldg(kb);
                                vw = __ldg(vb);
                            }
                        } else if constexpr (MODE == 2) {
                            const uint2 *kb = kf8 + (size_t)j * krs8 + sw;
                            const uint2 *vb = vf8 + (size_t)j * vrs8 + sw;
                            kw = f8_chunk_to_half(__ldg(kb), 1.0f);
                            vw = f8_chunk_to_half(__ldg(vb), 1.0f);
                        } else {
                            const int r = j - a.kv_past;
                            const uint4 *kb = kp + (size_t)r * krs + sw;
                            const uint4 *vb = vp + (size_t)r * vrs + sw;
                            kw = __ldg(kb);
                            vw = __ldg(vb);
                        }
                    }
                    pv[it] = kw;
                    pv[K_ITERS + it] = vw;
                }
            }
        }
    };
    auto stage_store = [&]() {
        if constexpr (MODE == 3 || MODE == 0 || MODE == 1 || MODE == 2) {
#pragma unroll
            for (int it = 0; it < K_ITERS; ++it) {
                const int rr = sr + it * ROWS_PASS;
                unsigned *kd = &shm.k[rr][0] + sw * 4;
                unsigned *vd = &shm.v[rr][0] + sw * 4;
                *reinterpret_cast<uint4 *>(kd) = pv[it];
                *reinterpret_cast<uint4 *>(vd) = pv[K_ITERS + it];
            }
        }
    };
#ifdef ATTN_DBUF
    auto cp_issue = [&](int buf, int tbase) {
        if constexpr (MODE == 3) {
            const unsigned kdst =
                kbase + (unsigned)(buf * (int)sizeof(FlashShm));
            const unsigned vdst =
                vbase + (unsigned)(buf * (int)sizeof(FlashShm));
            const bool full_fresh =
                tbase >= a.kv_past &&
                tbase + ATTN_FLASH_BC <= j_end &&
                tbase + ATTN_FLASH_BC <= a.L;
            if (full_fresh) {
                const int rbase = tbase - a.kv_past;
                const uint4 *kb = kp + (size_t)rbase * krs + sw;
                const uint4 *vb = vp + (size_t)rbase * vrs + sw;
#pragma unroll
                for (int it = 0; it < K_ITERS; ++it) {
                    const int rr = sr + it * ROWS_PASS;
                    const unsigned off = (unsigned)rr * ATTN_FLASH_ROW_BYTES +
                                         (unsigned)sw * 16;
                    fsh_cp_async16(kdst + off, kb + (size_t)rr * krs);
                    fsh_cp_async16(vdst + off, vb + (size_t)rr * vrs);
                }
            } else {
#pragma unroll
                for (int it = 0; it < K_ITERS; ++it) {
                    const int rr = sr + it * ROWS_PASS;
                    const int j = tbase + rr;
                    const bool ok = j < j_end && j < a.L;
                    const int r = ok ? (j - a.kv_past) : 0;
                    const uint4 *kb = kp + (size_t)r * krs + sw;
                    const uint4 *vb = vp + (size_t)r * vrs + sw;
                    const unsigned off = (unsigned)rr * ATTN_FLASH_ROW_BYTES +
                                         (unsigned)sw * 16;
                    fsh_cp_async16_z(kdst + off, kb, ok ? 16 : 0);
                    fsh_cp_async16_z(vdst + off, vb, ok ? 16 : 0);
                }
            }
            fsh_cp_commit();
        }
    };
    int par = 0;
#endif
    if (fast_stage) {
#ifdef ATTN_DBUF
        if constexpr (MODE == 3) {
            if (j0 < j_end) cp_issue(0, j0);
        } else if constexpr (MODE == 0 || MODE == 1 || MODE == 2) {
            if (j0 < j_end) stage_load(j0);
        }
#else
        if constexpr (MODE == 3 || MODE == 0 || MODE == 1 || MODE == 2) {
            if (j0 < j_end) stage_load(j0);
        }
#endif
    }

    // Fast path (all four modes): warps 0-3 (lead) and 4-7 (lag) run their QK
    // phases staggered by one named barrier so the tensor pipe is never left
    // idle while one half of the warps does softmax/staging. The lead group
    // arrives on barrier 1 right after its QK; the lag group waits there
    // before starting its own. Every warp still meets the trailing
    // __syncthreads() each tile, which also retires barrier 1 for reuse.
    // Measured on b3 (S=19804, in-process interleaved, bit-exact): bf16 1.046x,
    // fp16 1.056x, fp8 operands 1.071x.
    const bool qk_stagger =
        (MODE == 3 || MODE == 0 || MODE == 1 || MODE == 2) && fast_stage;
    for (int t0 = j0; t0 < j_end; t0 += ATTN_FLASH_BC) {
        // ---- cooperative K/V tile staging ----
        if (fast_stage) {
#ifdef ATTN_DBUF
            if constexpr (MODE == 3) {
                fsh_cp_wait0();
                __syncthreads();
            } else if constexpr (MODE == 0 || MODE == 1 || MODE == 2) {
                stage_store();
            }
#else
            if constexpr (MODE == 3 || MODE == 0 || MODE == 1 || MODE == 2) {
                // Two passes so all STAGE_ITERS loads are in flight before the
                // first store; interleaving load/store per chunk serialises
                // them (measured 46.2 vs 60.5 TF/s on b3 at S=19804).
                stage_store();
            }
#endif
        } else {
        const int elems = ATTN_FLASH_BC * HW;
        for (int i = tid; i < elems; i += ATTN_THREADS) {
            const int rr = i / HW;
            const int w = i - rr * HW;
            const int j = t0 + rr;
            unsigned kb = 0u, vb = 0u;
            if (j < j_end) {
                if constexpr (MODE == 0) {
                    int ksel, vsel, koff, voff;
                    kv_elem_off(a, 0, hkv, j, ksel, koff);
                    kv_elem_off(a, 1, hkv, j, vsel, voff);
                    const __half *kp = reinterpret_cast<const __half *>(
                                           ksel ? static_cast<const void *>(a.knew)
                                                : a.k) +
                                       koff;
                    const __half *vp = reinterpret_cast<const __half *>(
                                           vsel ? static_cast<const void *>(a.vnew)
                                                : a.v) +
                                       voff;
                    kb = fsh_half2_bits(
                        *reinterpret_cast<const __half2 *>(kp + w * 2));
                    vb = fsh_half2_bits(
                        *reinterpret_cast<const __half2 *>(vp + w * 2));
                } else if constexpr (MODE == 3) {
                    // bf16 operands, cache-less: load the two bf16 values as
                    // one 32-bit word; ldmatrix + mma.bf16 consume the bits.
                    int ksel, vsel, koff, voff;
                    kv_elem_off(a, 0, hkv, j, ksel, koff);
                    kv_elem_off(a, 1, hkv, j, vsel, voff);
                    const unsigned short *kp =
                        reinterpret_cast<const unsigned short *>(
                            ksel ? static_cast<const void *>(a.knew) : a.k) +
                        koff;
                    const unsigned short *vp =
                        reinterpret_cast<const unsigned short *>(
                            vsel ? static_cast<const void *>(a.vnew) : a.v) +
                        voff;
                    kb = __ldg(reinterpret_cast<const unsigned *>(kp + w * 2));
                    vb = __ldg(reinterpret_cast<const unsigned *>(vp + w * 2));
                } else if constexpr (MODE == 1) {
                    // fp8 cache history is decoded to fp16 in shared and scaled
                    // by cache_scale (matching Vulkan's kvq_word); fresh rows
                    // arrive as raw fp16 and are encoded only when appended.
                    int ksel, vsel, koff, voff;
                    kv_elem_off(a, 0, hkv, j, ksel, koff);
                    kv_elem_off(a, 1, hkv, j, vsel, voff);
                    if (ksel == 0) {
                        const unsigned char *kp =
                            reinterpret_cast<const unsigned char *>(a.k) + koff;
                        const float2 f0 = e4m3x2_decode(
                            *reinterpret_cast<const unsigned short *>(kp + w * 2));
                        kb = fsh_half2_bits(__floats2half2_rn(
                            f0.x * a.cache_scale, f0.y * a.cache_scale));
                    } else {
                        const __half *kp =
                            reinterpret_cast<const __half *>(a.knew) + koff;
                        kb = fsh_half2_bits(
                            *reinterpret_cast<const __half2 *>(kp + w * 2));
                    }
                    if (vsel == 0) {
                        const unsigned char *vp =
                            reinterpret_cast<const unsigned char *>(a.v) + voff;
                        const float2 f0 = e4m3x2_decode(
                            *reinterpret_cast<const unsigned short *>(vp + w * 2));
                        vb = fsh_half2_bits(__floats2half2_rn(
                            f0.x * a.cache_scale, f0.y * a.cache_scale));
                    } else {
                        const __half *vp =
                            reinterpret_cast<const __half *>(a.vnew) + voff;
                        vb = fsh_half2_bits(
                            *reinterpret_cast<const __half2 *>(vp + w * 2));
                    }
                } else {
                    // fp8 operands, no cache: K/V bytes are fp8 too.
                    const unsigned char *kbp =
                        reinterpret_cast<const unsigned char *>(a.k) +
                        (size_t)j * a.k_row_off + (size_t)hkv * a.k_head_off;
                    const unsigned char *vbp =
                        reinterpret_cast<const unsigned char *>(a.v) +
                        (size_t)j * a.v_row_off + (size_t)hkv * a.v_head_off;
                    const float2 f0 = e4m3x2_decode(
                        *reinterpret_cast<const unsigned short *>(kbp + w * 2));
                    const float2 f1 = e4m3x2_decode(
                        *reinterpret_cast<const unsigned short *>(vbp + w * 2));
                    kb = fsh_half2_bits(__floats2half2_rn(f0.x, f0.y));
                    vb = fsh_half2_bits(__floats2half2_rn(f1.x, f1.y));
                }
            }
            shm.k[rr][w] = kb;
            shm.v[rr][w] = vb;
        }
        }
#ifdef ATTN_DBUF
        if (!(MODE == 3 && fast_stage)) __syncthreads();
#else
        __syncthreads();
#endif
        if (qk_stagger && warp >= 4)
            asm volatile("bar.sync 1, 256;" ::: "memory");
#ifdef ATTN_DBUF
        const unsigned kbc = kbase + (unsigned)(par * (int)sizeof(FlashShm));
        const unsigned vbc = vbase + (unsigned)(par * (int)sizeof(FlashShm));
#endif

        // ---- QK^T: scores m16 x BC ----
        float sc[ATTN_FLASH_BC / 8][4];
#pragma unroll
        for (int j = 0; j < ATTN_FLASH_BC / 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) sc[j][c] = 0.f;
#pragma unroll
        for (int kk = 0; kk < ATTN_D / 16; ++kk) {
            const int chunk = kk * 2 + ((lane >> 3) & 1);
#pragma unroll
            for (int j = 0; j < ATTN_FLASH_BC / 8; ++j) {
                const int row = j * 8 + (lane & 7);
                const unsigned addr =
#ifdef ATTN_DBUF
                    kbc
#else
                    kbase
#endif
                    + (unsigned)(row * ATTN_FLASH_ROW_BYTES + chunk * 16);
                unsigned b[2];
                fsh_ldsm_x2(b, addr);
                fsh_mma<MODE>(sc[j], qf[kk], b);
            }
        }

        if (qk_stagger && warp < 4)
            asm volatile("bar.arrive 1, 256;" ::: "memory");

        // Issue the NEXT tile's K/V loads here, after QK. Issued before QK
        // (as the first version did), ptxas gave the prefetch LDGs the same
        // scoreboard barrier as the prologue Q loads and the first QK HMMA
        // waited on the NEXT tile's loads (ncu: 13.6% of all stall samples on
        // that one HMMA, long_scoreboard 80%). After QK they have softmax +
        // PV (~2700 cycles) to complete, and the next iteration's STS is the
        // only consumer.
        if (fast_stage) {
#ifdef ATTN_DBUF
            if constexpr (MODE == 3) {
                const int tn = t0 + ATTN_FLASH_BC;
                if (tn < j_end) cp_issue(par ^ 1, tn);
            } else if constexpr (MODE == 0 || MODE == 1 || MODE == 2) {
                const int tn = t0 + ATTN_FLASH_BC;
                if (tn < j_end) stage_load(tn);
            }
#else
            if constexpr (MODE == 3 || MODE == 0 || MODE == 1 || MODE == 2) {
                const int tn = t0 + ATTN_FLASH_BC;
                if (tn < j_end) stage_load(tn);
            }
#endif
        }

        // ---- online softmax in log2 domain ----
        // Interior-tile fast path: no mask, no causal bound, all BC columns
        // and all BR rows in range. Skips 32 predicated mask loads and ~5
        // predicates per score element (293 ISETP + 64 FSEL per tile in the
        // general path, measured 57.4 -> 64.6 TF/s on b3 at S=19804).
        // An interior tile is plain when no additive mask is present and
        // every column is visible to every row of this block: for a causal
        // call that means the tile ends at or before the diagonal of the
        // block's FIRST row (lim of row0). The diagonal tile keeps the
        // per-element causal/[...] path.
        const int lim_first =
            a.causal ? ((a.L - a.qrows) + row0) : 0x7fffffff;
        const bool fast_sm =
            (MODE == 3 || MODE == 0 || MODE == 1 || MODE == 2) &&
            !a.has_mask &&
            valid0 && valid1 && row0 + ATTN_FLASH_BR <= a.qrows &&
            t0 + ATTN_FLASH_BC <= j_end &&
            t0 + ATTN_FLASH_BC <= lim_first;
        if (fast_sm) {
            const float s2 = a.scale * ATTN_LOG2E;
#pragma unroll
            for (int j = 0; j < ATTN_FLASH_BC / 8; ++j) {
                sc[j][0] *= s2;
                sc[j][1] *= s2;
                sc[j][2] *= s2;
                sc[j][3] *= s2;
            }
        } else {
#pragma unroll
        for (int j = 0; j < ATTN_FLASH_BC / 8; ++j) {
            const int jc = t0 + j * 8 + 2 * tig;
            float mask0a = 0.f, mask0b = 0.f, mask1a = 0.f, mask1b = 0.f;
            auto mask_at = [&](size_t idx) -> float {
                if constexpr (MODE == 3)
                    return __bfloat162float(__ldg(
                        reinterpret_cast<const __nv_bfloat16 *>(a.mask) + idx));
                else
                    return __half2float(__ldg(a.mask + idx));
            };
            if (a.has_mask) {
                if (valid0 && jc < a.L)
                    mask0a = mask_at((size_t)qs0 * a.L + jc);
                if (valid0 && jc + 1 < a.L)
                    mask0b = mask_at((size_t)qs0 * a.L + jc + 1);
                if (valid1 && jc < a.L)
                    mask1a = mask_at((size_t)qs1 * a.L + jc);
                if (valid1 && jc + 1 < a.L)
                    mask1b = mask_at((size_t)qs1 * a.L + jc + 1);
            }
            auto eval = [&](float dot, bool rv, int lim, float madd,
                            int jcol) -> float {
                if (!rv || jcol >= j_end) return -INFINITY;
                if (a.causal && jcol > lim) return -INFINITY;
                const float x = dot * a.scale + madd;
                return x * ATTN_LOG2E;
            };
            sc[j][0] = eval(sc[j][0], valid0, lim0, mask0a, jc);
            sc[j][1] = eval(sc[j][1], valid0, lim0, mask0b, jc + 1);
            sc[j][2] = eval(sc[j][2], valid1, lim1, mask1a, jc);
            sc[j][3] = eval(sc[j][3], valid1, lim1, mask1b, jc + 1);
        }
        }
        float mx0 = ATTN_M_INIT, mx1 = ATTN_M_INIT;
#pragma unroll
        for (int j = 0; j < ATTN_FLASH_BC / 8; ++j) {
            mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
            mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
        }
        mx0 = fsh_quad_max(mx0);
        mx1 = fsh_quad_max(mx1);
        const float mn0 = fmaxf(m_run0, mx0);
        const float mn1 = fmaxf(m_run1, mx1);
        const float alpha0 = exp2_approx(m_run0 - mn0);
        const float alpha1 = exp2_approx(m_run1 - mn1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < ATTN_FLASH_BC / 8; ++j) {
            sc[j][0] = exp2_approx(sc[j][0] - mn0);
            sc[j][1] = exp2_approx(sc[j][1] - mn0);
            sc[j][2] = exp2_approx(sc[j][2] - mn1);
            sc[j][3] = exp2_approx(sc[j][3] - mn1);
            ls0 += sc[j][0] + sc[j][1];
            ls1 += sc[j][2] + sc[j][3];
        }
        ls0 = fsh_quad_sum(ls0);
        ls1 = fsh_quad_sum(ls1);
        l_run0 = l_run0 * alpha0 + ls0;
        l_run1 = l_run1 * alpha1 + ls1;
        m_run0 = mn0;
        m_run1 = mn1;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            acc[nt][0] *= alpha0;
            acc[nt][1] *= alpha0;
            acc[nt][2] *= alpha1;
            acc[nt][3] *= alpha1;
        }

        // ---- PV: P (m16 x BC) times V (BC x 128) ----
#pragma unroll
        for (int q = 0; q < ATTN_FLASH_BC / 16; ++q) {
            unsigned ap[4];
            if constexpr (MODE == 3) {
                ap[0] = fsh_bf2_bits(
                    __floats2bfloat162_rn(sc[2 * q][0], sc[2 * q][1]));
                ap[1] = fsh_bf2_bits(
                    __floats2bfloat162_rn(sc[2 * q][2], sc[2 * q][3]));
                ap[2] = fsh_bf2_bits(
                    __floats2bfloat162_rn(sc[2 * q + 1][0], sc[2 * q + 1][1]));
                ap[3] = fsh_bf2_bits(
                    __floats2bfloat162_rn(sc[2 * q + 1][2], sc[2 * q + 1][3]));
            } else {
                ap[0] = fsh_half2_bits(
                    __floats2half2_rn(sc[2 * q][0], sc[2 * q][1]));
                ap[1] = fsh_half2_bits(
                    __floats2half2_rn(sc[2 * q][2], sc[2 * q][3]));
                ap[2] = fsh_half2_bits(
                    __floats2half2_rn(sc[2 * q + 1][0], sc[2 * q + 1][1]));
                ap[3] = fsh_half2_bits(
                    __floats2half2_rn(sc[2 * q + 1][2], sc[2 * q + 1][3]));
            }
            const int krow = q * 16 + (lane & 15);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int group = 2 * p + ((lane >> 4) & 1);
                const unsigned addr =
#ifdef ATTN_DBUF
                    vbc
#else
                    vbase
#endif
                    + (unsigned)(krow * ATTN_FLASH_ROW_BYTES + group * 16);
                unsigned r[4];
                fsh_ldsm_x4_trans(r, addr);
                const unsigned b0[2] = {r[0], r[1]};
                const unsigned b1[2] = {r[2], r[3]};
                fsh_mma<MODE>(acc[2 * p], ap, b0);
                fsh_mma<MODE>(acc[2 * p + 1], ap, b1);
            }
        }
#ifdef ATTN_DBUF
        if (!(MODE == 3 && fast_stage)) __syncthreads();
        if (MODE == 3 && fast_stage) par ^= 1;
#else
        __syncthreads();
#endif
    }

    // ---- store ----
    const int PD = a.D + 2;
    const int nrows = a.Hq * a.qrows;
    if (a.splits == 1) {
        auto store_row = [&](int qs, int qh, int c0, float inv) {
            const size_t off = (size_t)(qs * a.y_row_off + qh * a.y_head_off);
#if ATTN_OUT_F16
            if constexpr (MODE == 3) {
                __nv_bfloat16 *o =
                    reinterpret_cast<__nv_bfloat16 *>(a.out) + off;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const int d = nt * 8 + 2 * tig;
                    *reinterpret_cast<__nv_bfloat162 *>(o + d) =
                        __floats2bfloat162_rn(acc[nt][c0] * inv,
                                              acc[nt][c0 + 1] * inv);
                }
            } else {
                __half *o = reinterpret_cast<__half *>(a.out) + off;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const int d = nt * 8 + 2 * tig;
                    *reinterpret_cast<__half2 *>(o + d) =
                        __floats2half2_rn(acc[nt][c0] * inv,
                                          acc[nt][c0 + 1] * inv);
                }
            }
#else
            float *o = a.out + off;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d = nt * 8 + 2 * tig;
                o[d] = acc[nt][c0] * inv;
                o[d + 1] = acc[nt][c0 + 1] * inv;
            }
#endif
        };
        if (valid0) store_row(qs0, qh0, 0, a.vscale / (l_run0 + 1e-30f));
        if (valid1) store_row(qs1, qh1, 2, a.vscale / (l_run1 + 1e-30f));
    } else {
        if (valid0) {
            const int row = qh0 * a.qrows + qs0;
            float *base =
                a.part + ((size_t)sl * (size_t)nrows + row) * (size_t)PD;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d = nt * 8 + 2 * tig;
                base[d] = acc[nt][0];
                base[d + 1] = acc[nt][1];
            }
            if (tig == 0) {
                base[a.D] = m_run0;
                base[a.D + 1] = l_run0;
            }
        }
        if (valid1) {
            const int row = qh1 * a.qrows + qs1;
            float *base =
                a.part + ((size_t)sl * (size_t)nrows + row) * (size_t)PD;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d = nt * 8 + 2 * tig;
                base[d] = acc[nt][2];
                base[d + 1] = acc[nt][3];
            }
            if (tig == 0) {
                base[a.D] = m_run1;
                base[a.D + 1] = l_run1;
            }
        }
        __threadfence();
        __syncwarp();
        flash_split_ticket<MODE>(a, qh0, qs0, tig, valid0);
        flash_split_ticket<MODE>(a, qh1, qs1, tig, valid1);
    }
}

#ifdef ATTN_BF16
// bf16 operands, cache-less (H3 self-attention): MODE 3 flash body with
// mma.f32.bf16.bf16.f32, compiled in its own PTX with ATTN_REP=1 (MHA).
// Same 35-parameter list as vkop_attn_flash_f16; the host passes the same
// attribute/argument block. Only the flash entry is built in this blob.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS)
    vkop_attn_flash_bf16(const __nv_bfloat16 *q, __nv_bfloat16 *k,
                         __nv_bfloat16 *v, const __nv_bfloat16 *mask,
                         float *out, float *part, int Hq, int Hkv, int L,
                         int D, int hpitch, const __nv_bfloat16 *knew,
                         const __nv_bfloat16 *vnew, int S, int kv_past,
                         int splits, int has_mask, float scale, float vscale,
                         int vnew_stride, int vnew_off, const unsigned *page,
                         int qrows, int has_cache, int q_row_off,
                         int q_head_off, int k_row_off, int k_head_off,
                         int v_row_off, int v_head_off, int y_row_off,
                         int y_head_off, int causal, int paged,
                         unsigned *cnt) {
    attn_flash_body<3>(
        q, k, v, reinterpret_cast<const __half *>(mask), out, part, Hq, Hkv, L,
        D, hpitch, reinterpret_cast<const __half *>(knew),
        reinterpret_cast<const __half *>(vnew), S, kv_past, splits, has_mask,
        scale, vscale, vnew_stride, vnew_off, 1.0f, page, qrows, has_cache,
        q_row_off, q_head_off, k_row_off, k_head_off, v_row_off, v_head_off,
        y_row_off, y_head_off, causal, paged, cnt);
}
#else
// Plain fp16 decode/row kernel: 21 leading parameters kept in the original
// order, then the generalisation fields (see core/CudaBridge.cpp's flattened
// list). MINBLK=2 keeps the register budget at 64 regs/thread for 2 CTAs/SM
// occupancy.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS, 2)
    vkop_attn_decode_f16(const __half *q, __half *k, __half *v,
                         const __half *mask, float *out, float *part, int Hq,
                         int Hkv, int L, int D, int hpitch, const __half *knew,
                         const __half *vnew, int S, int kv_past, int splits,
                         int has_mask, float scale, float vscale,
                         int vnew_stride, int vnew_off, const unsigned *page,
                         int qrows, int has_cache, int q_row_off,
                         int q_head_off, int k_row_off, int k_head_off,
                         int v_row_off, int v_head_off, int y_row_off,
                         int y_head_off, int causal, int paged,
                         unsigned *cnt) {
    attn_decode_body<0>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                        vnew, S, kv_past, splits, has_mask, scale, vscale,
                        vnew_stride, vnew_off, 1.0f, page, qrows, has_cache,
                        q_row_off, q_head_off, k_row_off, k_head_off, v_row_off,
                        v_head_off, y_row_off, y_head_off, causal,
                       paged, cnt);
}

// fp8 (E4M3) KV cache: the same parameters plus cache_scale at the end.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS, 2)
    vkop_attn_decode_f16_f8cache(const __half *q, unsigned char *k,
                                 unsigned char *v, const __half *mask,
                                 float *out, float *part, int Hq, int Hkv,
                                 int L, int D, int hpitch, const __half *knew,
                                 const __half *vnew, int S, int kv_past,
                                 int splits, int has_mask, float scale,
                                 float vscale, int vnew_stride, int vnew_off,
                                 float cache_scale, const unsigned *page,
                                 int qrows, int has_cache, int q_row_off,
                                 int q_head_off, int k_row_off, int k_head_off,
                                 int v_row_off, int v_head_off, int y_row_off,
                                 int y_head_off, int causal, int paged,
                         unsigned *cnt) {
    attn_decode_body<1>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                        vnew, S, kv_past, splits, has_mask, scale, vscale,
                        vnew_stride, vnew_off, cache_scale, page, qrows,
                        has_cache, q_row_off, q_head_off, k_row_off, k_head_off,
                        v_row_off, v_head_off, y_row_off, y_head_off, causal,
                       paged, cnt);
}

// fp8 (E4M3) Q/K/V operands, no cache: q/k/v are bytes; k/v point at the
// operand buffers and knew/vnew/S/kv_past are ignored.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS, 2)
    vkop_attn_decode_f8(const unsigned char *q, unsigned char *k,
                        unsigned char *v, const __half *mask, float *out,
                        float *part, int Hq, int Hkv, int L, int D, int hpitch,
                        const __half *knew, const __half *vnew, int S,
                        int kv_past, int splits, int has_mask, float scale,
                        float vscale, int vnew_stride, int vnew_off,
                        const unsigned *page, int qrows, int has_cache,
                        int q_row_off, int q_head_off, int k_row_off,
                        int k_head_off, int v_row_off, int v_head_off,
                        int y_row_off, int y_head_off, int causal, int paged,
                         unsigned *cnt) {
    attn_decode_body<2>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                        vnew, S, kv_past, splits, has_mask, scale, vscale,
                        vnew_stride, vnew_off, 1.0f, page, qrows, has_cache,
                        q_row_off, q_head_off, k_row_off, k_head_off, v_row_off,
                        v_head_off, y_row_off, y_head_off, causal,
                       paged, cnt);
}

// Tiled flash form (fp16 cache or fp16 operands; MODE 0 covers both).
extern "C" __global__ void __launch_bounds__(ATTN_THREADS)
    vkop_attn_flash_f16(const __half *q, __half *k, __half *v,
                        const __half *mask, float *out, float *part, int Hq,
                        int Hkv, int L, int D, int hpitch, const __half *knew,
                        const __half *vnew, int S, int kv_past, int splits,
                        int has_mask, float scale, float vscale,
                        int vnew_stride, int vnew_off, const unsigned *page,
                        int qrows, int has_cache, int q_row_off,
                        int q_head_off, int k_row_off, int k_head_off,
                        int v_row_off, int v_head_off, int y_row_off,
                        int y_head_off, int causal, int paged,
                         unsigned *cnt) {
    attn_flash_body<0>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                       vnew, S, kv_past, splits, has_mask, scale, vscale,
                       vnew_stride, vnew_off, 1.0f, page, qrows, has_cache,
                       q_row_off, q_head_off, k_row_off, k_head_off, v_row_off,
                       v_head_off, y_row_off, y_head_off, causal,
                       paged, cnt);
}

// Tiled flash over an fp8 cache (history decoded on staging into shared).
extern "C" __global__ void __launch_bounds__(ATTN_THREADS)
    vkop_attn_flash_f16_f8cache(const __half *q, unsigned char *k,
                                unsigned char *v, const __half *mask,
                                float *out, float *part, int Hq, int Hkv,
                                int L, int D, int hpitch, const __half *knew,
                                const __half *vnew, int S, int kv_past,
                                int splits, int has_mask, float scale,
                                float vscale, int vnew_stride, int vnew_off,
                                float cache_scale, const unsigned *page,
                                int qrows, int has_cache, int q_row_off,
                                int q_head_off, int k_row_off, int k_head_off,
                                int v_row_off, int v_head_off, int y_row_off,
                                int y_head_off, int causal, int paged,
                         unsigned *cnt) {
    attn_flash_body<1>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                       vnew, S, kv_past, splits, has_mask, scale, vscale,
                       vnew_stride, vnew_off, cache_scale, page, qrows,
                       has_cache, q_row_off, q_head_off, k_row_off, k_head_off,
                       v_row_off, v_head_off, y_row_off, y_head_off, causal,
                       paged, cnt);
}

// Tiled flash over fp8 (E4M3) Q/K/V operands, no cache.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS)
    vkop_attn_flash_f8(const unsigned char *q, unsigned char *k,
                       unsigned char *v, const __half *mask, float *out,
                       float *part, int Hq, int Hkv, int L, int D, int hpitch,
                       const __half *knew, const __half *vnew, int S,
                       int kv_past, int splits, int has_mask, float scale,
                       float vscale, int vnew_stride, int vnew_off,
                       const unsigned *page, int qrows, int has_cache,
                       int q_row_off, int q_head_off, int k_row_off,
                       int k_head_off, int v_row_off, int v_head_off,
                       int y_row_off, int y_head_off, int causal, int paged,
                         unsigned *cnt) {
    attn_flash_body<2>(q, k, v, mask, out, part, Hq, Hkv, L, D, hpitch, knew,
                       vnew, S, kv_past, splits, has_mask, scale, vscale,
                       vnew_stride, vnew_off, 1.0f, page, qrows, has_cache,
                       q_row_off, q_head_off, k_row_off, k_head_off, v_row_off,
                       v_head_off, y_row_off, y_head_off, causal,
                       paged, cnt);
}

// Merge [splits, Hq*qrows, D+2] partials into Y. One warp (32 lanes) per
// (hq, s) row, grid (Hq, qrows): each lane owns ATTN_PER dims.
// Partial m is in the log2 domain the row/flash partials store (exp2).
extern "C" __global__ void __launch_bounds__(32)
    vkop_attn_combine_f16(const float *part, float *out, int Hq, int qrows,
                          int D, int splits, int y_row_off, int y_head_off,
                          float vscale) {
    const int idx = blockIdx.x;
    const int hq = idx / qrows;
    const int s = idx - hq * qrows;
    const int lane = threadIdx.x;
    const int d0 = lane * ATTN_PER;
    const int row = idx;
    const int nrows = Hq * qrows;
    const int PD = D + 2;
    float m_all = ATTN_M_INIT;
    for (int sl = 0; sl < splits; ++sl)
        m_all = fmaxf(m_all,
                      part[((size_t)sl * nrows + row) * PD + D]);

    float l_all = 0.f;
    float fin[ATTN_PER];
#pragma unroll
    for (int e = 0; e < ATTN_PER; ++e)
        fin[e] = 0.f;
    for (int sl = 0; sl < splits; ++sl) {
        const float *base = part + ((size_t)sl * nrows + row) * PD;
        const float m = base[D];
        if (m <= ATTN_M_INIT) continue;
        const float wgt = exp2_approx(m - m_all);
        l_all += base[D + 1] * wgt;
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            fin[e] += base[d0 + e] * wgt;
    }
#if ATTN_OUT_F16
    __half *o = reinterpret_cast<__half *>(out) +
                (size_t)(s * y_row_off + hq * y_head_off + d0);
    const float inv = vscale / (l_all + 1e-30f);
#pragma unroll
    for (int e = 0; e < ATTN_PER; e += 2)
        *reinterpret_cast<__half2 *>(o + e) =
            __floats2half2_rn(fin[e] * inv, fin[e + 1] * inv);
#else
    float *o = out + (size_t)(s * y_row_off + hq * y_head_off + d0);
    const float inv = vscale / (l_all + 1e-30f);
#pragma unroll
    for (int e = 0; e < ATTN_PER; ++e)
        o[e] = fin[e] * inv;
#endif
}
#endif  // ATTN_BF16
