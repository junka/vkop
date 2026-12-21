// Copyright 2026 @junka
// See Metal3Bridge.hpp.
#define VK_USE_PLATFORM_METAL_EXT 1
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/Metal3Bridge.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanSemaphore.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vkop {
namespace metal3 {
namespace {

// Decode GEMV / small-M GEMM. One threadgroup = 256 threads.
//   非 SwiGLU: thread owns 4 contiguous output columns, threadgroup tile 1024
//              columns; SwiGLU: thread owns 8 columns (4 gate + 4 up),
//              threadgroup tile 2048 columns.
//   B is read with one vector load per k along N (dense: 4x16-bit = 8 B;
//   byte weight: 4x8-bit = 4 B), which is what reaches the DRAM ceiling.
//   K is split into ns slices: each (column tile, slice) threadgroup writes
//   its fp32 partials to part[ns][M][N]; gemv_reduce sums them and runs the
//   epilogue (per-column scale, round to AT, SwiGLU) into C.
// A dense 16-bit B is read in place; a byte weight is decoded per load
// (int8 sign extend, fp8 e4m3fn / e5m2 bit decode) and scaled in the epilogue,
// matching the Vulkan W8A16 routes' order (acc in fp32, then scale, then
// round to the output type).
const char *kGemvSrc = R"(
#include <metal_stdlib>
using namespace metal;

struct GP { int M, N, K, ks, ns, pad0, pad1, pad2; };

#if AT_BF16
typedef ushort T16;
inline float t16_to_f(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort f_to_t16(float f) {
    uint u = as_type<uint>(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
#else
typedef half T16;
inline float t16_to_f(half h) { return float(h); }
inline half f_to_t16(float f) { return half(f); }
#endif

#if WMODE == 1
inline float dec_byte(uchar b) {
#if FMT == 0
    return float(int(b) - ((b & 0x80u) ? 256 : 0));
#elif FMT == 1
    // e4m3fn: move sign to half bit 15 and the rest up 7 (value * 2^-8).
    return float(as_type<half>(ushort(((uint(b) & 0x80u) << 8) |
                                      ((uint(b) & 0x7Fu) << 7)))) * 256.0f;
#else
    // e5m2: the high byte of an IEEE half.
    return float(as_type<half>(ushort(uint(b) << 8)));
#endif
}
inline float4 ld4_b(device const uchar *p) {
    const uint w = *(device const uint *)p;
    return float4(dec_byte(uchar(w & 0xFFu)), dec_byte(uchar((w >> 8) & 0xFFu)),
                  dec_byte(uchar((w >> 16) & 0xFFu)), dec_byte(uchar(w >> 24)));
}
#endif

#if WMODE == 0
inline float4 ld4_16(device const uchar *p) {
#if AT_BF16
    const uint2 r = *(device const uint2 *)p;
    return float4(t16_to_f(ushort(r.x & 0xFFFFu)), t16_to_f(ushort(r.x >> 16)),
                  t16_to_f(ushort(r.y & 0xFFFFu)), t16_to_f(ushort(r.y >> 16)));
#else
    return float4(*(device const half4 *)p);
#endif
}
#endif

#define NG (SWIGLU ? 2 : 1)

kernel void gemv_main(device const uchar *A [[buffer(0)]],
                      device const uchar *B [[buffer(1)]],
                      device float *P [[buffer(2)]],
                      constant GP &p [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const int wid = SWIGLU ? 8 : 4;
    const int col = (int(tg.x) * 256 + int(tid)) * wid;
    if (col >= p.N) return;
    const int k0 = int(tg.y) * p.ks;
    const int k1 = min(p.K, k0 + p.ks);
    if (k1 <= k0) return;
#if ROWS == 1
    // M = 1 decode hot path: plain vector accumulators (no array indexing, so
    // the MSL compiler keeps all four/eight lanes in registers).
    float4 acc0 = float4(0.0f);
#if SWIGLU
    float4 acc1 = float4(0.0f);
#endif
    for (int k = k0; k < k1; ++k) {
        const float a = t16_to_f(*(device const T16 *)(A + size_t(k) * 2));
#if WMODE == 0
        const size_t bo = (size_t(k) * p.N + col) * 2;
        acc0 += a * ld4_16(B + bo);
#if SWIGLU
        acc1 += a * ld4_16(B + bo + 8);
#endif
#else
        const size_t bo = size_t(k) * p.N + col;
        acc0 += a * ld4_b(B + bo);
#if SWIGLU
        acc1 += a * ld4_b(B + bo + 4);
#endif
#endif
    }
    device float *dst = P + size_t(tg.y) * p.N + col;
    dst[0] = acc0.x;
    dst[1] = acc0.y;
    dst[2] = acc0.z;
    dst[3] = acc0.w;
#if SWIGLU
    dst[4] = acc1.x;
    dst[5] = acc1.y;
    dst[6] = acc1.z;
    dst[7] = acc1.w;
#endif
#else
    float acc[ROWS][NG][4];
    for (int r = 0; r < ROWS; ++r)
        for (int g = 0; g < NG; ++g)
            for (int j = 0; j < 4; ++j) acc[r][g][j] = 0.0f;
    for (int k = k0; k < k1; ++k) {
        float av[ROWS];
        for (int r = 0; r < ROWS; ++r)
            av[r] = r < p.M
                        ? t16_to_f(*(device const T16 *)(A + (size_t(r) * p.K + k) * 2))
                        : 0.0f;
#if WMODE == 0
        const size_t bo = (size_t(k) * p.N + col) * 2;
        const float4 w0 = ld4_16(B + bo);
        const float4 w1 = SWIGLU ? ld4_16(B + bo + 8) : float4(0.0f);
#else
        const size_t bo = size_t(k) * p.N + col;
        const float4 w0 = ld4_b(B + bo);
        const float4 w1 = SWIGLU ? ld4_b(B + bo + 4) : float4(0.0f);
#endif
        for (int r = 0; r < ROWS; ++r) {
            const float a = av[r];
            acc[r][0][0] += a * w0.x;
            acc[r][0][1] += a * w0.y;
            acc[r][0][2] += a * w0.z;
            acc[r][0][3] += a * w0.w;
#if SWIGLU
            acc[r][1][0] += a * w1.x;
            acc[r][1][1] += a * w1.y;
            acc[r][1][2] += a * w1.z;
            acc[r][1][3] += a * w1.w;
#endif
        }
    }
    for (int r = 0; r < ROWS; ++r) {
        if (r >= p.M) break;
        device float *dst = P + (size_t(tg.y) * p.M + r) * p.N + col;
        for (int j = 0; j < 4; ++j) dst[j] = acc[r][0][j];
#if SWIGLU
        for (int j = 0; j < 4; ++j) dst[4 + j] = acc[r][1][j];
#endif
    }
#endif
}

kernel void gemv_reduce(device const float *P [[buffer(0)]],
                        device const float *S [[buffer(1)]],
                        device uchar *C [[buffer(2)]],
                        constant GP &p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    const int nout = SWIGLU ? (p.N >> 1) : p.N;
    if (gid >= uint(p.M * nout)) return;
    const int r = int(gid) / nout;
    const int o = int(gid) - r * nout;
#if SWIGLU
    const int gc = (o >> 2) * 8 + (o & 3);
    float vg = 0.0f, vu = 0.0f;
    for (int z = 0; z < p.ns; ++z) {
        const device float *q = P + (size_t(z) * p.M + r) * p.N;
        vg += q[gc];
        vu += q[gc + 4];
    }
#if WMODE == 1
    vg *= S[gc];
    vu *= S[gc + 4];
#endif
    const float gt = t16_to_f(f_to_t16(vg));
    const float up = t16_to_f(f_to_t16(vu));
    *(device T16 *)(C + (size_t(r) * nout + o) * 2) =
        f_to_t16(gt / (1.0f + exp(-gt)) * up);
#else
    float v = 0.0f;
    for (int z = 0; z < p.ns; ++z) v += P[(size_t(z) * p.M + r) * p.N + o];
#if WMODE == 1
    v *= S[o];
#endif
    *(device T16 *)(C + (size_t(r) * nout + o) * 2) = f_to_t16(v);
#endif
}
)";

// Flash attention, plain MSL 3 compute. core/MetalBridge.mm's tensor-op kernel
// is the Metal 4 form of the same contract (and the same host struct); this
// one runs on any Metal GPU.
//
// One thread owns NV = D / TPR elements of one query row and a lane group of
// TPR threads shares that row: Q's slice stays in registers, a BC-row K tile is
// scored with a partial dot plus a cross-lane reduction, the tile's log2
// scores stay in registers, and O is accumulated from the V tile by the same
// lane group. FA2 ordering -- the running max moves once per tile and O is
// rescaled once -- so the softmax costs no barriers. No threadgroup memory at
// all: the rows of one head in a threadgroup re-read the same K/V tile through
// L1.
//
// K/V are addressed by (batch, head, row) strides, so [B,H,S,D], seq-major
// [B,S,H,D] and a KV cache's [2,Hkv,cap,D] slab are the same kernel (V arrives
// at the V slab via the host's byte offset). Y uses Q's strides. Query head h
// reads kv head h / rep (GQA), so the rows of one threadgroup -- BQ consecutive
// ones of the flat (head, query row) space, tg.x -- usually share K/V through
// L1.
// tg.y is the kv slice: the host splits the range into ns of them so a decode
// round has more than B*H threadgroups to stream with. With ns > 1 a slice
// writes its fp32 O and (m, l) per row for attn_comb to merge, else it writes
// Y directly.
// CAUSAL: query row r sees kv rows j <= past + r (past = kv - S in AP). MASK:
// an additive ET bias [B, S, kv].
const char *kAttnSrc = R"(
#include <metal_stdlib>
using namespace metal;

#define TB 256
#define TPR (TB / BQ)
#define NV (D / TPR)
#define L2E 1.4426950408889634f

#if ET_BF16
typedef ushort T16;
inline float t2f(ushort b) { return as_type<float>(uint(b) << 16); }
inline T16 f2t(float f) {
    uint u = as_type<uint>(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return T16(u >> 16);
}
#else
typedef half T16;
inline float t2f(half h) { return float(h); }
inline T16 f2t(float f) { return T16(f); }
#endif

inline float4 ld4(device const T16 *p) {
#if ET_BF16
    const uint2 r = *(device const uint2 *)p;
    return float4(t2f(ushort(r.x & 0xFFFFu)), t2f(ushort(r.x >> 16)),
                  t2f(ushort(r.y & 0xFFFFu)), t2f(ushort(r.y >> 16)));
#else
    return float4(*(device const half4 *)p);
#endif
}

inline void st4(device T16 *p, float4 v) {
#if ET_BF16
    *(device uint2 *)p = uint2(uint(f2t(v.x)) | (uint(f2t(v.y)) << 16),
                               uint(f2t(v.z)) | (uint(f2t(v.w)) << 16));
#else
    *(device half4 *)p = half4(v);
#endif
}

// fp8 (E4M3) cache: one byte per element, decoded with the same bit trick as
// kGemvSrc's FMT 1 and the same values as the Vulkan codec
// (kv_cache_quant.comp e4m3_decode, subnormals and -0 included). KVF8 makes
// K/V byte pointers; their strides stay element counts, which for a byte cache
// is the byte count.
// The half the bit trick lands on is the cache value times 2^-8 (E4M3's bias
// is 8 below the half one), so the *2^8 is folded into the K score scale and
// into V's one O scale instead of costing a multiply per element.
inline float f8d(uint b) {
    return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7))));
}
inline float4 ld4f8(device const uchar *p) {
    const uint w = *(device const uint *)p;
    return float4(f8d(w & 0xFFu), f8d((w >> 8) & 0xFFu), f8d((w >> 16) & 0xFFu),
                  f8d(w >> 24));
}
// fp32 -> E4M3 byte, round-to-nearest-even, saturating at 0x7e (0x7f is Inf /
// NaN). A line-for-line port of kv_cache_quant.comp's e4m3_encode, so a row
// this kernel writes is bit-identical to one the Vulkan append writes; the
// input is already divided by the per-tensor cache scale.
inline uint f8e(float x) {
    const uint sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float a = fabs(x);
    uint code;
    if (a >= 0.015625f) {
        const uint bits = as_type<uint>(a);
        int e32 = int((bits >> 23u) & 0xFFu) - 127;
        const float frac = a / as_type<float>(uint(e32 + 127) << 23u) - 1.0f;
        int m_i = int(rint(frac * 8.0f));
        if (m_i >= 8) {
            m_i = 0;
            e32 += 1;
        }
        const int e_code = e32 + 7;
        code = (e_code > 15) ? 0x7Eu : ((uint(e_code) << 3u) | uint(m_i));
    } else {
        code = uint(rint(a / 0.001953125f));
    }
    return sign | min(code, 0x7Eu);
}
#if ET_BF16
inline float2 t2f2(uint w) {
    return float2(t2f(ushort(w & 0xFFFFu)), t2f(ushort(w >> 16)));
}
#else
inline float2 t2f2(uint w) {
    return float2(float(as_type<half>(ushort(w & 0xFFFFu))),
                  float(as_type<half>(ushort(w >> 16))));
}
#endif
#if KVF8
#define KVT const uchar
#define KVL4(p) ld4f8(p)
// The cache's dequant factor, 2^8 included (see f8d). K folds it into the score
// scale -- a uniform positive factor on every score -- and V into the single O
// store, so neither costs anything per element.
#define VSCALE (p.kv_scale * 256.0f)
#else
#define KVT const T16
#define KVL4(p) ld4(p)
#define VSCALE 1.0f
#endif

struct AP {
    int S, kv, head0, H, rep, q_rs, k_rs, past;
    float scale, kv_scale;
    int ns, per, nrows, hd;
    long q_hs, q_bs, k_hs, k_bs;
};

kernel void attn(device const T16 *q [[buffer(0)]],
                 device KVT *k [[buffer(1)]],
                 device KVT *v [[buffer(2)]],
                 device T16 *y [[buffer(3)]],
                 constant AP &p [[buffer(4)]],
                 device const T16 *mask [[buffer(5)]],
                 device float *po [[buffer(6)]],
                 device float *pml [[buffer(7)]],
                 uint3 tg [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(tid) / TPR, part = int(tid) - r * TPR;
    // Rows are the flat (head, query row) space: a threadgroup covers BQ
    // consecutive ones, so a decode round (S = 1) puts eight heads in one
    // threadgroup instead of eight lane groups on one row. tg.y carries the
    // kv slice, which the whole threadgroup shares.
    const int row = p.head0 * p.S + int(tg.x) * BQ + r;
    if (row >= p.nrows) return;
    const int slice = int(tg.y);
    const int z = row / p.S, sr = row - z * p.S;
    const int b = z / p.H, h = z - b * p.H, hk = h / p.rep;
    const long d0 = long(part) * NV;
    const long qo = long(b) * p.q_bs + long(h) * p.q_hs + long(sr) * p.q_rs + d0;
    const long kbo = long(b) * p.k_bs + long(hk) * p.k_hs + d0;
    float4 qv[NV / 4];
    #pragma unroll
    for (int c = 0; c < NV / 4; ++c) qv[c] = ld4(q + qo + c * 4);
    const float c2 = p.scale * L2E * VSCALE;
    const int kv0 = slice * p.per;
    int kv1 = min(p.kv, kv0 + p.per);
#if CAUSAL
    kv1 = min(kv1, p.past + sr + 1);
#endif
#if MASK
    device const T16 *mrow = mask + (long(b) * p.S + sr) * p.kv;
#endif
    float4 acc[NV / 4];
    #pragma unroll
    for (int c = 0; c < NV / 4; ++c) acc[c] = float4(0.0f);
    float m = -1.0e30f, l = 0.0f;
    for (int jt = kv0; jt < kv1; jt += BC) {
        float sc[BC];
        // Score the whole tile with constant loop bounds: the padding rows of
        // a short last tile read the last visible row and score -inf, which
        // keeps sc[] in registers (a `j < lim` loop spills it).
        #pragma unroll
        for (int j = 0; j < BC; ++j) {
            const int jr = jt + j;
            const int jc = min(jr, kv1 - 1);
            const long ko = kbo + long(jc) * p.k_rs;
            float a = 0.0f;
            #pragma unroll
            for (int c = 0; c < NV / 4; ++c) a += dot(qv[c], KVL4(k + ko + c * 4));
            #pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1)
                a += simd_shuffle_xor(a, ushort(o));
            a *= c2;
#if MASK
            a += t2f(mrow[jc]) * L2E;
#endif
            sc[j] = jr < kv1 ? a : -INFINITY;
        }
        float mx = -INFINITY;
        #pragma unroll
        for (int j = 0; j < BC; ++j) mx = max(mx, sc[j]);
        if (mx > m) {
            const float al = exp2(m - mx);
            m = mx;
            l *= al;
            #pragma unroll
            for (int c = 0; c < NV / 4; ++c) acc[c] *= al;
        }
        #pragma unroll
        for (int j = 0; j < BC; ++j) {
            const int jr = jt + j;
            const int jc = min(jr, kv1 - 1);
            const float e = exp2(sc[j] - m);
            l += e;
            const long vo2 = kbo + long(jc) * p.k_rs;
            #pragma unroll
            for (int c = 0; c < NV / 4; ++c) acc[c] += e * KVL4(v + vo2 + c * 4);
        }
    }
    const long yo = long(b) * p.q_bs + long(h) * p.q_hs + long(sr) * p.q_rs + d0;
    if (p.ns == 1) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        #pragma unroll
        for (int c = 0; c < NV / 4; ++c) st4(y + yo + c * 4, acc[c] * (inv * VSCALE));
    } else {
        // [ns, B*H*S, D] fp32 partials, (m, l) in the second buffer.
        const long idx = long(slice) * p.nrows + row;
        const long o0 = idx * D + d0;
        #pragma unroll
        for (int c = 0; c < NV / 4; ++c)
            *(device float4 *)(po + o0 + c * 4) = acc[c] * VSCALE;
        if (part == 0) {
            pml[idx * 2] = m;
            pml[idx * 2 + 1] = l;
        }
    }
}

// Split-KV combine: Y[row] = sum_i e_i O_i / sum_i e_i l_i with
// e_i = exp2(m_i - M) and M the largest m over the slices -- O_i already holds
// sum_j exp2(s_j - m_i) v_j, so only the denominator weights by l_i. A slice
// that saw no row at all has l = 0 and drops out.
kernel void attn_comb(device const float *po [[buffer(0)]],
                      device const float *pml [[buffer(1)]],
                      device T16 *y [[buffer(2)]],
                      constant AP &p [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    const long idx = long(gid) / p.hd;
    if (idx >= long(p.nrows)) return;
    const int d = int(long(gid) - idx * p.hd);
    const int z = int(idx / p.S), s = int(idx - long(z) * p.S);
    const int b = z / p.H, h = z - b * p.H;
    float M = -INFINITY;
    for (int i = 0; i < p.ns; ++i) M = max(M, pml[(long(i) * p.nrows + idx) * 2]);
    float L = 0.0f, o = 0.0f;
    for (int i = 0; i < p.ns; ++i) {
        const long q2 = (long(i) * p.nrows + idx) * 2;
        const float mm = pml[q2], ll = pml[q2 + 1];
        if (ll <= 0.0f) continue;
        // O_i already holds sum_j exp2(s_j - m_i) v_j: rescale by m_i alone,
        // and only the denominator carries l_i.
        const float w = exp2(mm - M);
        L += w * ll;
        o += w * po[(long(i) * p.nrows + idx) * p.hd + d];
    }
    const long yo = long(b) * p.q_bs + long(h) * p.q_hs + long(s) * p.q_rs + d;
    y[yo] = f2t(L > 0.0f ? o / L : 0.0f);
}

// KV cache append (the Metal 4 kernel's contract): the S fresh K/V rows (src,
// row r of kv head hk at word hk * s_hs + r * s_rs) land at cache rows
// [past, past + S) of dst ([2, Hkv, dcap, D]); with hist, rows [0, past) are
// copied from the old cache ([2, Hkv, scap, D]) too. One thread per word.
struct CP { int W, Hkv, S, past, dcap, scap, s_rs, s_hs, hist; float kscale; };
kernel void kv_append(device const uint *kn [[buffer(0)]], device const uint *vn [[buffer(1)]],
                      device const uint *old [[buffer(2)]], device uint *dst [[buffer(3)]],
                      constant CP &p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const int rows = p.hist ? p.past + p.S : p.S;
    const int total = 2 * p.Hkv * rows * p.W;
    if (int(gid) >= total) return;
    const int w = int(gid) % p.W;
    int t = int(gid) / p.W;
    const int j = (p.hist ? 0 : p.past) + t % rows;
    t /= rows;
    const int hk = t % p.Hkv, cmp = t / p.Hkv;
    uint val;
    if (j < p.past) {
        val = old[(size_t(cmp * p.Hkv + hk) * p.scap + j) * p.W + w];
    } else {
        const size_t o = size_t(hk) * p.s_hs + size_t(j - p.past) * p.s_rs + w;
        val = cmp == 0 ? kn[o] : vn[o];
    }
    dst[(size_t(cmp * p.Hkv + hk) * p.dcap + j) * p.W + w] = val;
}

// The fp8 twin of kv_append: one word per lane is still four elements, but a
// cache row is D bytes (p.W = D / 4) instead of D halves. History rows are a
// straight byte-word copy (the old cache is fp8 too) and the S fresh rows are
// encoded from the compute dtype, matching kv_cache_quant.comp's copy_cache_f8.
kernel void kv_append_f8(device const uint *kn [[buffer(0)]],
                         device const uint *vn [[buffer(1)]],
                         device const uint *old [[buffer(2)]],
                         device uint *dst [[buffer(3)]],
                         constant CP &p [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    const int rows = p.hist ? p.past + p.S : p.S;
    const int total = 2 * p.Hkv * rows * p.W;
    if (int(gid) >= total) return;
    const int w = int(gid) % p.W;
    int t = int(gid) / p.W;
    const int j = (p.hist ? 0 : p.past) + t % rows;
    t /= rows;
    const int hk = t % p.Hkv, cmp = t / p.Hkv;
    uint word;
    if (j < p.past) {
        word = old[(size_t(cmp * p.Hkv + hk) * p.scap + j) * p.W + w];
    } else {
        // This lane owns elements [4w, 4w + 4) of the fresh row, i.e. the two
        // compute-dtype words at 2w and 2w + 1 (s_rs / s_hs are in those words).
        const size_t o = size_t(hk) * p.s_hs + size_t(j - p.past) * p.s_rs + (w << 1);
        const float2 a = t2f2(cmp == 0 ? kn[o] : vn[o]);
        const float2 b = t2f2(cmp == 0 ? kn[o + 1] : vn[o + 1]);
        const float inv = 1.0f / p.kscale;
        word = f8e(a.x * inv) | (f8e(a.y * inv) << 8u) | (f8e(b.x * inv) << 16u) |
               (f8e(b.y * inv) << 24u);
    }
    dst[(size_t(cmp * p.Hkv + hk) * p.dcap + j) * p.W + w] = word;
}
)";
// Default rows per K tile: 32 keeps the tile's scores (BC floats per thread)
// in registers and still amortises the cross-lane reduction over NV dots. The
// D = 128 kernels take the BC 16 variant instead (see attention() below), where
// the smaller score array buys back the registers the tile needs.
const int kAttnBC = 32;

struct Bridge {
    bool ok = false;
    VkDevice vk = VK_NULL_HANDLE;
    PFN_vkExportMetalObjectsEXT export_fn = nullptr;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    std::unordered_map<int, id<MTLComputePipelineState>> main_ps, reduce_ps;

    // Attention variants by attn_variant(), compiled on first use; kv_append:
    // the KV-cache row copier; attn_comb the split-KV combine. attn_ok: the
    // probe variant compiled at init (proves the MSL toolchain).
    std::unordered_map<int, id<MTLComputePipelineState>> attn_ps;
    // KV append variants: activation type << 0 | fp8 cache << 1.
    std::unordered_map<int, id<MTLComputePipelineState>> kv_append;
    std::unordered_map<int, id<MTLComputePipelineState>> attn_comb;
    bool attn_ok = false;
    // Split-KV partials: fp32 O [ns, rows, D] and (m, l) [ns, rows, 2] per row.
    id<MTLBuffer> po = nil, pml = nil;
    std::vector<id<MTLBuffer>> po_old, pml_old;
    // Split-K fp32 partials (private, grown geometrically). Command buffers
    // hold unretained references, so a replaced buffer is kept alive in
    // part_old (growth is rare).
    id<MTLBuffer> part = nil;
    std::vector<id<MTLBuffer>> part_old;
    std::unique_ptr<VulkanSemaphore> done_sem; // Metal -> Vulkan
    id<MTLSharedEvent> done_event = nil;
    uint64_t done_val = 0;
    std::mutex mu;

    id<MTLBuffer> buffer(const VulkanBuffer &b, VkDeviceSize *off) {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        b.memory_range(&mem, off);
        VkExportMetalBufferInfoEXT bi{};
        bi.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_BUFFER_INFO_EXT;
        bi.memory = mem;
        VkExportMetalObjectsInfoEXT oi{};
        oi.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
        oi.pNext = &bi;
        export_fn(vk, &oi);
        if (!bi.mtlBuffer) throw std::runtime_error("metal3: buffer export failed");
        return bi.mtlBuffer;
    }
    id<MTLSharedEvent> event(VkSemaphore s) {
        VkExportMetalSharedEventInfoEXT ei{};
        ei.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT;
        ei.semaphore = s;
        VkExportMetalObjectsInfoEXT oi{};
        oi.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
        oi.pNext = &ei;
        export_fn(vk, &oi);
        if (!ei.mtlSharedEvent) throw std::runtime_error("metal3: semaphore export failed");
        return ei.mtlSharedEvent;
    }
};

id<MTLComputePipelineState> compile(id<MTLDevice> dev, const char *defs, const char *src,
                                    const char *fn, const char *what) {
    // Plain Metal 3: no MTLLanguageVersion4_0 / metal_tensor headers, so this
    // compiles with any macOS SDK (the default language version is enough).
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithFormat:@"%s%s", defs, src]
                                           options:nil
                                             error:&err];
    id<MTLComputePipelineState> ps = nil;
    if (lib) ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(fn)] error:&err];
    if (!ps)
        std::fprintf(stderr, "[metal3] %s unavailable (%s): %s\n", what, defs,
                     err ? err.localizedDescription.UTF8String : "nil");
    return ps;
}

// Variant key: bf16 | swiglu << 1 | wmode << 2 | kfmt << 4 | rowsel << 8
// (kfmt: 0 int8, 1 e4m3fn, 2 e5m2 used under wmode 1; rowsel: 0=1,1=2,2=4,3=8).
int gemv_key(const Gemv &g) {
    const int wmode = g.fmt == 0 ? 0 : 1;
    const int kfmt = g.fmt == 0 ? 0 : g.fmt - 1;
    const int rowsel = g.M <= 1 ? 0 : g.M <= 2 ? 1 : g.M <= 4 ? 2 : 3;
    return (g.bf16 ? 1 : 0) | (g.swiglu ? 2 : 0) | (wmode << 2) | (kfmt << 4) |
           (rowsel << 8);
}

id<MTLComputePipelineState> gemv_pipeline(Bridge &br, int variant, bool reduce) {
    auto &ps = (reduce ? br.reduce_ps : br.main_ps)[variant];
    if (!ps) {
        const int rsel = (variant >> 8) & 3;
        const int rows = rsel == 0 ? 1 : rsel == 1 ? 2 : rsel == 2 ? 4 : 8;
        char defs[256];
        snprintf(defs, sizeof defs,
                 "#define AT_BF16 %d\n#define WMODE %d\n#define FMT %d\n"
                 "#define SWIGLU %d\n#define ROWS %d\n",
                 variant & 1, (variant >> 2) & 1, (variant >> 4) & 3,
                 (variant >> 1) & 1, rows);
        ps = compile(br.dev, defs, kGemvSrc, reduce ? "gemv_reduce" : "gemv_main",
                     reduce ? "Metal 3 GEMV reduce" : "Metal 3 GEMV");
    }
    return ps;
}

// Host mirror of kAttnSrc's AP (same field order, so the kernel's constant
// buffer and this struct agree byte for byte).
struct AP {
    int S, kv, head0, H, rep, q_rs, k_rs, past;
    float scale, kv_scale;
    int ns, per, nrows, hd;
    long q_hs, q_bs, k_hs, k_bs;
};
static_assert(sizeof(AP) == 88, "metal3: AP layout drifted from the MSL one");

// Host mirror of kAttnSrc's kv_append CP.
struct CP {
    int W, Hkv, S, past, dcap, scap, s_rs, s_hs, hist;
    float kscale;
};

// Attention pipeline key: half | causal << 1 | mask << 2 | (D == 128) << 3 |
// bqsel << 4 (bqsel: 0 = 8 rows per threadgroup, 1 = 16, 2 = 32) | bc16 << 6 |
// fp8 K/V << 7.
int attn_variant(const Attn &a, int bq, int bc) {
    return (a.half ? 1 : 0) | (a.causal ? 2 : 0) | (a.mask ? 4 : 0) |
           (a.D == 128 ? 8 : 0) | ((bq == 8 ? 0 : bq == 16 ? 1 : 2) << 4) |
           ((bc == 16 ? 1 : 0) << 6) | ((a.kv_fmt != 0 ? 1 : 0) << 7);
}

id<MTLComputePipelineState> attn_pipeline(Bridge &br, int variant) {
    auto &ps = br.attn_ps[variant];
    if (!ps) {
        const int bs = (variant >> 4) & 3;
        char defs[224];
        snprintf(defs, sizeof defs,
                 "#define ET_BF16 %d\n#define BQ %d\n#define BC %d\n#define D %d\n"
                 "#define CAUSAL %d\n#define MASK %d\n#define KVF8 %d\n",
                 (variant & 1) ? 0 : 1, bs == 0 ? 8 : bs == 1 ? 16 : 32,
                 ((variant >> 6) & 1) ? 16 : kAttnBC, (variant & 8) ? 128 : 64,
                 (variant >> 1) & 1, (variant >> 2) & 1, (variant >> 7) & 1);
        ps = compile(br.dev, defs, kAttnSrc, "attn", "Metal 3 attention");
    }
    return ps;
}

// The split-KV combine stores the activation type (so it is built per ET) and
// the KV append copies 32-bit words -- except into an fp8 cache, where a fresh
// row has to be encoded, hence one build per (ET, fp8).
id<MTLComputePipelineState> attn_aux(Bridge &br, bool combine, bool half,
                                     bool fp8 = false) {
    const int key = combine ? (half ? 1 : 0) : ((half ? 1 : 0) | (fp8 ? 2 : 0));
    auto &ps = combine ? br.attn_comb[key] : br.kv_append[key];
    if (!ps) {
        char defs[224];
        snprintf(defs, sizeof defs,
                 "#define ET_BF16 %d\n#define BQ 16\n#define BC %d\n#define D 128\n"
                 "#define CAUSAL 0\n#define MASK 0\n#define KVF8 %d\n",
                 half ? 0 : 1, kAttnBC, fp8 ? 1 : 0);
        ps = compile(br.dev, defs, kAttnSrc,
                     combine ? "attn_comb" : fp8 ? "kv_append_f8" : "kv_append",
                     combine ? "Metal 3 attention combine"
                             : fp8 ? "Metal 3 fp8 KV append" : "Metal 3 KV append");
    }
    return ps;
}

// Dev-only integer override for the tile parameters (unset -> def).
int attn_env(const char *name, int def) {
    const char *e = std::getenv(name);
    return e ? std::atoi(e) : def;
}

Bridge *bridge_for(VulkanDevice *vdev) {
    static std::mutex mu;
    // Never destroyed: owns a VkSemaphore whose VkDevice may go first.
    static auto *all = new std::unordered_map<VkDevice, std::unique_ptr<Bridge>>();
    std::lock_guard<std::mutex> lk(mu);
    VkDevice vk = vdev->getLogicalDevice();
    auto &slot = (*all)[vk];
    if (slot) return slot.get();
    slot = std::make_unique<Bridge>();
    Bridge &br = *slot;
    br.vk = vk;
    const char *env = std::getenv("VKOP_METAL3");
    if (env && env[0] == '0') return slot.get();
    if (!vdev->is_support_timeline_semaphore()) return slot.get();
    br.export_fn = reinterpret_cast<PFN_vkExportMetalObjectsEXT>(
        vkGetDeviceProcAddr(vk, "vkExportMetalObjectsEXT"));
    if (!br.export_fn) return slot.get();
    @autoreleasepool {
        VkExportMetalDeviceInfoEXT di{};
        di.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT;
        VkExportMetalObjectsInfoEXT oi{};
        oi.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
        oi.pNext = &di;
        br.export_fn(vk, &oi);
        br.dev = di.mtlDevice;
        if (!br.dev) return slot.get();
        // Compile the dense fp16 M=1 variant now: it proves the MSL toolchain
        // works on this OS/GPU before any MatMul is routed here.
        if (!gemv_pipeline(br, 0, false) || !gemv_pipeline(br, 0, true)) {
            br.main_ps.clear();
            br.reduce_ps.clear();
            return slot.get();
        }
        // Likewise the attention kernel (fp16, D = 128, causal, 16-row tile)
        // before Attention routes a round here.
        const char *aenv = std::getenv("VKOP_METAL3_ATTN");
        if (!(aenv && aenv[0] == '0'))
            br.attn_ok = attn_pipeline(br, 1 | 2 | 8 | (1 << 4)) != nil;
        br.queue = [br.dev newCommandQueue];
        br.done_sem = std::make_unique<VulkanSemaphore>(vk, true, 0);
        try {
            br.done_event = br.event(br.done_sem->getSemaphore());
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[metal3] %s\n", e.what());
            return slot.get();
        }
        br.ok = br.queue && br.done_event;
    }
    return slot.get();
}

} // namespace

bool supported(VulkanDevice *dev) { return dev && bridge_for(dev)->ok; }

void gemv(VulkanDevice *vdev, const Gemv &g, VkSemaphore after_sem,
          uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val) {
    Bridge &br = *bridge_for(vdev);
    std::lock_guard<std::mutex> lk(br.mu);
    @autoreleasepool {
        const int M = g.M, N = g.N, K = g.K;
        const int wid = g.swiglu ? 8 : 4;
        const int cols_per_tg = 256 * wid;
        const int col_tiles = (N + cols_per_tg - 1) / cols_per_tg;
        // Fill the GPU with threadgroups: split K until ~64 run (4 per CU on
        // the 16-CU 560X); keep at least 64 K steps per split.
        static const int tg_target = [] {
            const char *e = std::getenv("VKOP_METAL3_TG");
            return e ? std::atoi(e) : 64;
        }();
        int ns = (tg_target + col_tiles - 1) / col_tiles;
        ns = std::min(ns, std::max(1, K / 64));
        ns = std::max(1, ns);
        int ks = (K + ns - 1) / ns;
        ns = (K + ks - 1) / ks;
        const int key = gemv_key(g);
        id<MTLComputePipelineState> ps = gemv_pipeline(br, key, false);
        id<MTLComputePipelineState> red = gemv_pipeline(br, key, true);
        if (!ps || !red)
            throw std::runtime_error("metal3: GEMV variant failed to compile");
        const NSUInteger need = NSUInteger(ns) * NSUInteger(M) * NSUInteger(N) * sizeof(float);
        if (!br.part || br.part.length < need) {
            if (br.part) br.part_old.push_back(br.part);
            br.part = [br.dev newBufferWithLength:std::max<NSUInteger>(need, br.part ? br.part.length * 2 : 0)
                                          options:MTLResourceStorageModePrivate];
            if (!br.part) throw std::runtime_error("metal3: partial buffer allocation failed");
        }
        VkDeviceSize ao = 0, bo = 0, co = 0, so = 0;
        id<MTLBuffer> ma = br.buffer(*g.a, &ao), mb = br.buffer(*g.b, &bo),
                      mc = br.buffer(*g.c, &co);
        id<MTLBuffer> ms = g.s ? br.buffer(*g.s, &so) : mb;
        if (!g.s) so = bo;
        id<MTLCommandBuffer> cb = [br.queue commandBufferWithUnretainedReferences];
        if (after_sem != VK_NULL_HANDLE)
            [cb encodeWaitForEvent:br.event(after_sem) value:after_val];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        const int p[8] = {M, N, K, ks, ns, 0, 0, 0};
        [e setComputePipelineState:ps];
        [e setBuffer:ma offset:ao atIndex:0];
        [e setBuffer:mb offset:bo atIndex:1];
        [e setBuffer:br.part offset:0 atIndex:2];
        [e setBytes:p length:sizeof p atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger(col_tiles), NSUInteger(ns), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        // gemv_reduce reads the partials the previous dispatch wrote.
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:red];
        [e setBuffer:br.part offset:0 atIndex:0];
        [e setBuffer:ms offset:so atIndex:1];
        [e setBuffer:mc offset:co atIndex:2];
        [e setBytes:p length:sizeof p atIndex:3];
        const NSUInteger nout = NSUInteger(g.swiglu ? N / 2 : N);
        [e dispatchThreads:MTLSizeMake(NSUInteger(M) * nout, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb encodeSignalEvent:br.done_event value:++br.done_val];
        [cb commit];
        *done_sem = br.done_sem->getSemaphore();
        *done_val = br.done_val;
    }
}

bool attention_supported(VulkanDevice *dev) {
    if (!dev) return false;
    Bridge *br = bridge_for(dev);
    return br->ok && br->attn_ok;
}

bool attention_eligible(VulkanDevice *dev, int heads, int S, int D) {
    if (!dev || heads < 1 || S < 1 || (D != 64 && D != 128)) return false;
    return attention_supported(dev);
}

void attention(VulkanDevice *vdev, const Attn &a, VkSemaphore after_sem,
               uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val) {
    Bridge &br = *bridge_for(vdev);
    std::lock_guard<std::mutex> lk(br.mu);
    @autoreleasepool {
        // Rows per threadgroup and kv rows per tile. Fewer threads per row
        // means wider loads per kv row (NV = D / TPR halves) but fewer lane
        // groups to fill the machine, and a 32-row tile costs BC floats of
        // scores per thread in registers. Measured on the 560X (this probe,
        // heat-soaked min of 3 x 20): D = 128 wants the 8-row tile with
        // BC = 16 -- decode kv 4096 0.355 -> 0.328 ms, S = 16 0.779 -> 0.613,
        // S = 64 2.652 -> 2.031, prefill 256 @ kv 1024 11.23 -> 7.60 ms
        // (0.30 TFLOP/s) against the 32-row / BC 32 form; decode at kv 1024
        // is a wash (0.25-0.28 ms either way). D = 64 cannot use 32 threads
        // per row (NV >= 4) and was not measured with BC 16, so it keeps its
        // old tiles.
        const int bq = a.D == 64 ? (a.S <= 16 ? 16 : 32) : 8;
        const int bc = a.D == 64 ? kAttnBC : 16;
        // Dev knobs for tile sweeps (VKOP_METAL3_ATTN_BQ=8|16|32,
        // VKOP_METAL3_ATTN_BC=16|32); anything else keeps the defaults.
        const int bqe = attn_env("VKOP_METAL3_ATTN_BQ", 0);
        const int bce = attn_env("VKOP_METAL3_ATTN_BC", 0);
        const int bq_ = (bqe == 8 || bqe == 16 || bqe == 32) ? bqe : bq;
        const int bc_ = (bce == 16 || bce == 32) ? bce : bc;
        id<MTLComputePipelineState> ps = attn_pipeline(br, attn_variant(a, bq_, bc_));
        if (!ps)
            throw std::runtime_error("metal3: attention variant failed to compile");
        if (a.append && !attn_aux(br, false, a.half, a.kv_fmt != 0))
            throw std::runtime_error("metal3: KV append failed to compile");
        // A decode round has only B*H threadgroups to stream a long K/V with,
        // so split the kv range until ~VKOP_METAL3_ATTN_TG run (4 per CU on
        // the 16-CU 560X), keeping >= 2 tiles per slice: each slice then
        // writes its partial O and the combine merges them.
        static const int tgt = [] {
            const char *e = std::getenv("VKOP_METAL3_ATTN_TG");
            return e ? std::atoi(e) : 128;
        }();
        const int nz = a.B * a.H;
        const int nrows = nz * a.S;
        int ns = 1;
        if (a.S <= 16) {
            const int groups = (nrows + bq_ - 1) / bq_;  // threadgroups per slice
            ns = std::max(1, (tgt + groups - 1) / groups);
            ns = std::min(ns, std::max(1, a.kv / (bc_ * 2)));
        }
        int per = (a.kv + ns - 1) / ns;
        per = ((per + bc_ - 1) / bc_) * bc_;  // whole tiles
        ns = std::max(1, (a.kv + per - 1) / per);
        if (ns > 1 && !attn_aux(br, true, a.half))
            throw std::runtime_error("metal3: attention combine failed to compile");
        if (ns > 1) {
            const NSUInteger need_o = NSUInteger(ns) * NSUInteger(nrows) *
                                      NSUInteger(a.D) * sizeof(float);
            if (!br.po || br.po.length < need_o) {
                if (br.po) br.po_old.push_back(br.po);
                br.po = [br.dev newBufferWithLength:std::max<NSUInteger>(need_o, 4096)
                                            options:MTLResourceStorageModePrivate];
                if (!br.po) throw std::runtime_error("metal3: partial O allocation failed");
            }
            const NSUInteger need_ml = NSUInteger(ns) * NSUInteger(nrows) * 2 * sizeof(float);
            if (!br.pml || br.pml.length < need_ml) {
                if (br.pml) br.pml_old.push_back(br.pml);
                br.pml = [br.dev newBufferWithLength:std::max<NSUInteger>(need_ml, 4096)
                                             options:MTLResourceStorageModePrivate];
                if (!br.pml) throw std::runtime_error("metal3: partial (m, l) allocation failed");
            }
        }
        VkDeviceSize qo = 0, ko = 0, vo = 0, yo = 0, mo = 0;
        id<MTLBuffer> mq = br.buffer(*a.q, &qo), mk = br.buffer(*a.k, &ko),
                      mv = br.buffer(*a.v, &vo), my = br.buffer(*a.y, &yo);
        id<MTLBuffer> mm = a.mask ? br.buffer(*a.mask, &mo) : mq;
        if (!a.mask) mo = qo;
        // An fp8 cache row is D bytes, so V's slab offset is an element count
        // as-is; the 16-bit forms need the *2.
        const VkDeviceSize vbyte =
            vo + VkDeviceSize(a.v_off) * (a.kv_fmt ? 1 : 2);
        AP p{a.S, a.kv, 0, a.H, a.rep, a.q_rs, a.k_rs, a.kv - a.S, a.scale,
             a.kv_scale, ns, per, nrows, a.D, a.q_hs, a.q_bs, a.k_hs, a.k_bs};
        // The macOS GPU watchdog kills a command buffer that runs for seconds:
        // split the heads so each stays near 0.5 s, at a pessimistic 2 TFLOP/s
        // (SIMT fp16 on the 560X peaks under that). One queue keeps the order.
        const double fph =
            4.0 * double(a.S) * a.kv * a.D * (a.causal ? 0.5 : 1.0);
        const int per_cb = std::max(1, std::min(nz, int(0.5 * 2e12 / fph)));
        for (int z0 = 0; z0 < nz; z0 += per_cb) {
            const int nh = std::min(per_cb, nz - z0);
            id<MTLCommandBuffer> cb = [br.queue commandBufferWithUnretainedReferences];
            if (z0 == 0 && after_sem != VK_NULL_HANDLE)
                [cb encodeWaitForEvent:br.event(after_sem) value:after_val];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (z0 == 0 && a.append) {
                VkDeviceSize no = 0, wo = 0, oo = 0;
                id<MTLBuffer> mkn = br.buffer(*a.kn, &no), mvn = br.buffer(*a.vn, &wo);
                id<MTLBuffer> mold = a.old ? br.buffer(*a.old, &oo) : mk;
                if (!a.old) oo = ko;
                CP cp{a.kv_fmt ? a.D / 4 : a.D / 2, a.Hkv, a.S, a.past, a.dcap,
                      a.scap, a.s_rs, a.s_hs, a.old ? 1 : 0, a.kv_scale};
                const long total = 2L * a.Hkv * (a.old ? a.past + a.S : a.S) *
                                   (a.kv_fmt ? a.D / 4 : a.D / 2);
                [e setComputePipelineState:attn_aux(br, false, a.half,
                                                    a.kv_fmt != 0)];
                [e setBuffer:mkn offset:no atIndex:0];
                [e setBuffer:mvn offset:wo atIndex:1];
                [e setBuffer:mold offset:oo atIndex:2];
                [e setBuffer:mk offset:ko atIndex:3];
                [e setBytes:&cp length:sizeof cp atIndex:4];
                [e dispatchThreads:MTLSizeMake(NSUInteger(total), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [e setComputePipelineState:ps];
            [e setBuffer:mq offset:qo atIndex:0];
            [e setBuffer:mk offset:ko atIndex:1];
            [e setBuffer:mv offset:vbyte atIndex:2];
            [e setBuffer:my offset:yo atIndex:3];
            p.head0 = z0;
            [e setBytes:&p length:sizeof p atIndex:4];
            [e setBuffer:mm offset:mo atIndex:5];
            [e setBuffer:(ns > 1 ? br.po : mk) offset:(ns > 1 ? 0 : ko) atIndex:6];
            [e setBuffer:(ns > 1 ? br.pml : mk) offset:(ns > 1 ? 0 : ko) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((nh * a.S + bq_ - 1) / bq_, ns, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const bool last = z0 + nh >= nz;
            if (last && ns > 1) {
                // Merge the split-KV partials in the same command buffer: a
                // second commit per attention round costs more on the AMD
                // driver than the combine itself.
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:attn_aux(br, true, a.half)];
                [e setBuffer:br.po offset:0 atIndex:0];
                [e setBuffer:br.pml offset:0 atIndex:1];
                [e setBuffer:my offset:yo atIndex:2];
                [e setBytes:&p length:sizeof p atIndex:3];
                [e dispatchThreads:MTLSizeMake(NSUInteger(nrows) * NSUInteger(a.D), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [e endEncoding];
            if (last) [cb encodeSignalEvent:br.done_event value:++br.done_val];
            [cb commit];
        }
        *done_sem = br.done_sem->getSemaphore();
        *done_val = br.done_val;
    }
}

} // namespace metal3
} // namespace vkop
