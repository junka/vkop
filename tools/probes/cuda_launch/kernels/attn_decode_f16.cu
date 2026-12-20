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
//     attention_flash.comp. Eight warps each own RPERW query rows of one kv
//     head's GQA group; every K/V tile (BC = 16 rows) is staged once in shared
//     for all warps, so each K/V element is read once per BR*REP query rows
//     instead of once per row. BR = ATTN_WARPS * ATTN_FLASH_R / ATTN_REP
//     (32 query rows per block at REP=2). Accumulators/softmax state match
//     the row form's math (log2 domain, fp32, chunked rescale).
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
// Flash form: query rows of the GQA group owned by one warp. 4 x 8 warps = 32
// query rows per workgroup (BR = 32 / ATTN_REP: 16 at rep 2, 32 at rep 1).
#ifndef ATTN_FLASH_R
#define ATTN_FLASH_R 4
#endif
// Flash form: KV positions staged per shared-memory tile. Divides the 64-row
// page, so a tile never straddles a page-table entry.
#ifndef ATTN_FLASH_BC
#define ATTN_FLASH_BC 16
#endif

#define ATTN_THREADS (ATTN_WARPS * 32)
// Halves one lane owns. 32 lanes * 4 == 128 == a whole row, so the row read is
// one coalesced 256 B transaction per warp.
#define ATTN_PER (ATTN_D / 32)
#define ATTN_FLASH_BR (ATTN_WARPS * ATTN_FLASH_R / ATTN_REP)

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
// Running-max / empty-partial sentinel: -FLT_MAX, not -inf, so
// exp2(m - m_new) of two "empty" values is 1 instead of NaN (an all-masked
// row must produce zeros, not NaNs). Masked scores themselves stay -inf so
// exp2(-inf - m) == 0.
#define ATTN_M_INIT (-3.402823466e38f)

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

// Copy one fresh KV row j = kv_past + r of kv head h into the cache/pool.
// `c` selects K (0) or V (1). Handles the per-operand fresh layouts, the
// combined rank-3 V, the paged pool and the fp8 cache encode.
template <int MODE>
__device__ __forceinline__ void append_fresh_row(const AttnArgs &a, int c,
                                                 int h, int r) {
    using CT = typename ElemT<MODE>::type;
    const int j = a.kv_past + r;
    const int D = a.D;
    const __half *src;
    int src_off;
    if (c == 1 && a.v_combined_stride > 0) {
        src = a.vnew;
        src_off = r * a.v_combined_stride + a.v_combined_off + h * D;
    } else {
        src = c == 0 ? a.knew : a.vnew;
        src_off = r * (c == 0 ? a.k_row_off : a.v_row_off) +
                  h * (c == 0 ? a.k_head_off : a.v_head_off);
    }
    int dst_off;
    if (a.paged) {
        const int p = int(__ldg(a.page + (j >> 6)));
        dst_off = ((((p * 2 + c) * a.Hkv + h) << 6) + (j & 63)) * D;
    } else {
        dst_off = h * a.hpitch + j * D;
    }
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

    // ---- append this round's fresh rows, once per KV head ----
    // Attention reads fresh rows (j >= kv_past) straight from knew/vnew, so no
    // block depends on this write; the designated block (split 0, query row 0)
    // makes the cache/pool correct for the NEXT round. Blocks that append write
    // identical bytes; none reads them.
    if (sl == 0 && s == 0 && a.has_cache && a.knew && a.vnew &&
        a.L > a.kv_past) {
        const int nfresh = a.L - a.kv_past;
        for (int i = tid; i < nfresh; i += ATTN_THREADS) {
            append_fresh_row<MODE>(a, 0, hkv, i);
            append_fresh_row<MODE>(a, 1, hkv, i);
        }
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
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e)
                    kv_row[e] = __half2float(__ldg(hkp + e));
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e)
                    vrow[c][e] = __half2float(__ldg(hvp + e));
            } else if constexpr (MODE == 1) {
                // History is E4M3 bytes (raw units, host folds cache_scale into
                // scale/vscale). Fresh rows are fp16: round-trip them through
                // the cache codec so they carry the same raw units, matching
                // what the cache holds for the next round.
                const float inv = 1.0f / a.cache_scale;
                if (ksel) {
                    const __half *hkp =
                        reinterpret_cast<const __half *>(a.knew) + ko;
#pragma unroll
                    for (int e = 0; e < ATTN_PER; ++e) {
                        const float x = __half2float(__ldg(hkp + e)) * inv;
                        kv_row[e] = e4m3_decode_bits(e4m3_encode_bits(x));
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
                        kv_row[0] = k0.x; kv_row[1] = k0.y;
                        kv_row[2] = k1.x; kv_row[3] = k1.y;
                    } else {
#pragma unroll
                        for (int e = 0; e < ATTN_PER; ++e)
                            kv_row[e] = e4m3_decode_bits(__ldg(kpb + e));
                    }
                }
                if (vsel) {
                    const __half *hvp =
                        reinterpret_cast<const __half *>(a.vnew) + vo;
#pragma unroll
                    for (int e = 0; e < ATTN_PER; ++e) {
                        const float x = __half2float(__ldg(hvp + e)) * inv;
                        vrow[c][e] = e4m3_decode_bits(e4m3_encode_bits(x));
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
                        vrow[c][0] = v0.x; vrow[c][1] = v0.y;
                        vrow[c][2] = v1.x; vrow[c][3] = v1.y;
                    } else {
#pragma unroll
                        for (int e = 0; e < ATTN_PER; ++e)
                            vrow[c][e] = e4m3_decode_bits(__ldg(vpb + e));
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
// K/V staged in shared per BC-row tile. Warp w owns RPERW query rows; each lane
// owns ATTN_PER head dims for every row it owns (the same lane-per-dim mapping
// as the row form, so V reads and output stores are coalesced).
//
// Block row layout: the workgroup's rows are indexed g = 0 .. BR*REP-1, with
// warp w owning g = w*RPERW + r. The (query head, query row) of g is
//   h = hkv*REP + (g % REP),  s = row0 + (g / REP)
// i.e. head varies fastest so a warp's RPERW rows cover consecutive query rows
// of one head (REP=2, RPERW=4: rows s..s+1 of two heads).
//
// Fresh rows are addressed exactly like the row form but through the shared
// staging; one designated block (split 0, tile 0) appends.
// ---------------------------------------------------------------------------
struct FlashShm {
    __half2 k[ATTN_FLASH_BC][ATTN_D / 2];
    __half2 v[ATTN_FLASH_BC][ATTN_D / 2];
};

#define FLASH_RPERW ATTN_FLASH_R
#define FLASH_RTOT (ATTN_FLASH_BR * ATTN_REP)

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
    const int hkv = blockIdx.x % a.Hkv;
    const int tile = blockIdx.x / a.Hkv;
    const int sl = blockIdx.y;
    const int row0 = tile * ATTN_FLASH_BR;

    const int per = (a.L + a.splits - 1) / a.splits;
    const int j0 = sl * per;
    const int j1 = min(a.L, j0 + per);

    // Append fresh rows once per kv head (split 0, tile 0).
    if (sl == 0 && tile == 0 && a.has_cache && a.knew && a.vnew &&
        a.L > a.kv_past) {
        const int nfresh = a.L - a.kv_past;
        for (int i = tid; i < nfresh; i += ATTN_THREADS) {
            append_fresh_row<MODE>(a, 0, hkv, i);
            append_fresh_row<MODE>(a, 1, hkv, i);
        }
    }

    const int d0 = lane * ATTN_PER;

    // Each warp's query rows: g = warp*RPERW + r.
    int qh[FLASH_RPERW];
    int qs[FLASH_RPERW];
    float qr[FLASH_RPERW][ATTN_PER];
    float m_run[FLASH_RPERW], l_run[FLASH_RPERW];
    float acc[FLASH_RPERW][ATTN_PER];
    const unsigned char *qbytes = reinterpret_cast<const unsigned char *>(q_);
#pragma unroll
    for (int r = 0; r < FLASH_RPERW; ++r) {
        const int g = warp * FLASH_RPERW + r;
        qh[r] = hkv * ATTN_REP + (g % ATTN_REP);
        qs[r] = row0 + (g / ATTN_REP);
        m_run[r] = ATTN_M_INIT;
        l_run[r] = 0.f;
#pragma unroll
        for (int e = 0; e < ATTN_PER; ++e)
            acc[r][e] = 0.f;
        const bool valid = qs[r] < a.qrows;
        const int qbase = (valid ? qs[r] : 0) * a.q_row_off + qh[r] * a.q_head_off + d0;
        if constexpr (MODE == 2) {
            const unsigned char *qp = qbytes + qbase;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                qr[r][e] = valid ? e4m3_decode_bits(__ldg(qp + e)) : 0.f;
        } else {
            const __half *qp = reinterpret_cast<const __half *>(q_) + qbase;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                qr[r][e] = valid ? __half2float(__ldg(qp + e)) : 0.f;
        }
    }

    __shared__ FlashShm shm;
    const int HW = a.D / 2; // half2 words per row
    // Cooperative tile load: each thread copies whole half2 words for both K
    // and V of the tile's BC logical KV rows.
    const int elems = ATTN_FLASH_BC * HW;
    for (int t0 = j0; t0 < j1; t0 += ATTN_FLASH_BC) {
        for (int i = tid; i < elems; i += ATTN_THREADS) {
            const int rr = i / HW;
            const int w = i - rr * HW;
            const int j = t0 + rr;
            __half2 kk = __floats2half2_rn(0.f, 0.f);
            __half2 vv = __floats2half2_rn(0.f, 0.f);
            if (j < j1) {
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
                    kk = *reinterpret_cast<const __half2 *>(kp + w * 2);
                    vv = *reinterpret_cast<const __half2 *>(vp + w * 2);
                } else if constexpr (MODE == 1) {
                    // fp8 cache history is decoded to fp16 in shared; fresh
                    // rows arrive as fp16 and are encoded only when appended.
                    int ksel, vsel, koff, voff;
                    kv_elem_off(a, 0, hkv, j, ksel, koff);
                    kv_elem_off(a, 1, hkv, j, vsel, voff);
                    if (ksel == 0) {
                        const unsigned char *kp =
                            reinterpret_cast<const unsigned char *>(a.k) + koff;
                        const float2 f0 = e4m3x2_decode(
                            *reinterpret_cast<const unsigned short *>(kp + w * 2));
                        kk = __floats2half2_rn(f0.x, f0.y);
                    } else {
                        const __half *kp =
                            reinterpret_cast<const __half *>(a.knew) + koff;
                        const float inv = 1.0f / a.cache_scale;
                        const __half2 h = *reinterpret_cast<const __half2 *>(kp + w * 2);
                        const float2 f = __half22float2(h);
                        kk = __floats2half2_rn(
                            e4m3_decode_bits(e4m3_encode_bits(f.x * inv)),
                            e4m3_decode_bits(e4m3_encode_bits(f.y * inv)));
                    }
                    if (vsel == 0) {
                        const unsigned char *vp =
                            reinterpret_cast<const unsigned char *>(a.v) + voff;
                        const float2 f0 = e4m3x2_decode(
                            *reinterpret_cast<const unsigned short *>(vp + w * 2));
                        vv = __floats2half2_rn(f0.x, f0.y);
                    } else {
                        const __half *vp =
                            reinterpret_cast<const __half *>(a.vnew) + voff;
                        const float inv = 1.0f / a.cache_scale;
                        const __half2 h = *reinterpret_cast<const __half2 *>(vp + w * 2);
                        const float2 f = __half22float2(h);
                        vv = __floats2half2_rn(
                            e4m3_decode_bits(e4m3_encode_bits(f.x * inv)),
                            e4m3_decode_bits(e4m3_encode_bits(f.y * inv)));
                    }
                } else {
                    // fp8 operands, no cache: K/V bytes are fp8 too.
                    const unsigned char *kb =
                        reinterpret_cast<const unsigned char *>(a.k) +
                        (size_t)j * a.k_row_off + (size_t)hkv * a.k_head_off;
                    const unsigned char *vb =
                        reinterpret_cast<const unsigned char *>(a.v) +
                        (size_t)j * a.v_row_off + (size_t)hkv * a.v_head_off;
                    const float2 f0 = e4m3x2_decode(
                        *reinterpret_cast<const unsigned short *>(kb + w * 2));
                    const float2 f1 = e4m3x2_decode(
                        *reinterpret_cast<const unsigned short *>(vb + w * 2));
                    kk = __floats2half2_rn(f0.x, f0.y);
                    vv = __floats2half2_rn(f1.x, f1.y);
                }
            }
            shm.k[rr][w] = kk;
            shm.v[rr][w] = vv;
        }
        __syncthreads();

        // Score the tile for each owned query row (online softmax, log2 domain).
        const int tn = min(ATTN_FLASH_BC, j1 - t0);
        float sc[FLASH_RPERW][ATTN_FLASH_BC];
#pragma unroll
        for (int r = 0; r < FLASH_RPERW; ++r) {
            const bool row_ok = qs[r] < a.qrows;
            const int lim =
                a.causal ? ((a.L - a.qrows) + qs[r]) : 0x7fffffff;
#pragma unroll
            for (int c = 0; c < ATTN_FLASH_BC; ++c) {
                if (!row_ok || c >= tn) {
                    sc[r][c] = -INFINITY;
                    continue;
                }
                const int j = t0 + c;
                float dot = 0.f;
#pragma unroll
                for (int e = 0; e < ATTN_PER; ++e) {
                    const int w = (d0 + e) >> 1;
                    const int hi = (d0 + e) & 1;
                    const __half2 kk = shm.k[c][w];
                    const float kf = hi ? __half2float(__high2half(kk))
                                        : __half2float(__low2half(kk));
                    dot += qr[r][e] * kf;
                }
                dot = warp_sum(dot) * a.scale;
                if (a.has_mask) {
                    const float mv =
                        (lane == 0)
                            ? __half2float(__ldg(a.mask + (size_t)qs[r] * a.L + j))
                            : 0.f;
                    dot += __shfl_sync(0xffffffffu, mv, 0);
                }
                sc[r][c] = (j > lim) ? -INFINITY : dot * ATTN_LOG2E;
            }
        }
        // One online-softmax step over the whole tile.
#pragma unroll
        for (int r = 0; r < FLASH_RPERW; ++r) {
            float tm = ATTN_M_INIT;
#pragma unroll
            for (int c = 0; c < ATTN_FLASH_BC; ++c)
                tm = fmaxf(tm, sc[r][c]);
            const float m_new = fmaxf(m_run[r], tm);
            const float alpha = exp2_approx(m_run[r] - m_new);
            float p[ATTN_FLASH_BC];
            float lsum = 0.f;
#pragma unroll
            for (int c = 0; c < ATTN_FLASH_BC; ++c) {
                p[c] = exp2_approx(sc[r][c] - m_new);
                lsum += p[c];
            }
            l_run[r] = l_run[r] * alpha + lsum;
            m_run[r] = m_new;
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                acc[r][e] *= alpha;
            // P.V over the tile rows: each lane owns dims d0..d0+3.
#pragma unroll
            for (int c = 0; c < ATTN_FLASH_BC; ++c) {
                const float pc = p[c];
                if (pc == 0.f) continue;
#pragma unroll
                for (int e = 0; e < ATTN_PER; e += 2) {
                    const int w = (d0 + e) >> 1;
                    const __half2 vv = shm.v[c][w];
                    acc[r][e] += pc * __half2float(__low2half(vv));
                    acc[r][e + 1] += pc * __half2float(__high2half(vv));
                }
            }
        }
        __syncthreads();
    }

    // Store: output or partials.
#pragma unroll
    for (int r = 0; r < FLASH_RPERW; ++r) {
        if (qs[r] >= a.qrows) continue;
        const int s = qs[r];
        const int hq = qh[r];
        if (a.splits == 1) {
            const float inv = a.vscale / (l_run[r] + 1e-30f);
#if ATTN_OUT_F16
            __half *o = reinterpret_cast<__half *>(a.out) +
                        (size_t)(s * a.y_row_off + hq * a.y_head_off + d0);
#pragma unroll
            for (int e = 0; e < ATTN_PER; e += 2)
                *reinterpret_cast<__half2 *>(o + e) =
                    __floats2half2_rn(acc[r][e] * inv, acc[r][e + 1] * inv);
#else
            float *o = a.out +
                       (size_t)(s * a.y_row_off + hq * a.y_head_off + d0);
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                o[e] = acc[r][e] * inv;
#endif
        } else {
            const int row = hq * a.qrows + s;
            float *base =
                a.part + ((size_t)sl * (size_t)(a.Hq * a.qrows) + row) *
                             (size_t)(a.D + 2);
#pragma unroll
            for (int e = 0; e < ATTN_PER; ++e)
                base[d0 + e] = acc[r][e];
            if (lane == 0) {
                // Partials are in the log2 domain, the same convention as the
                // row form (combine folds with exp2).
                base[a.D] = m_run[r];
                base[a.D + 1] = l_run[r];
            }
        }
    }
    if (a.splits > 1) {
        // Fused split-K combine: every warp owns its rows' partials, so each
        // warp fences and tickets its own rows (no block-wide barrier). Fence
        // first, then sync, so every lane's partial is visible before the
        // counter bump.
        __threadfence();
        __syncwarp();
#pragma unroll
        for (int r = 0; r < FLASH_RPERW; ++r) {
            if (qs[r] >= a.qrows) continue;
            split_ticket(a, qh[r], qs[r]);
        }
    }
}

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
