// Copyright 2025 @junka
// See MetalBridge.hpp.
#define VK_USE_PLATFORM_METAL_EXT 1
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/MetalBridge.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanSemaphore.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace vkop {
namespace metal4 {
namespace {

// Tile: TM x TN outputs per threadgroup of 4 simdgroups; B is dequantized KC
// rows at a time into threadgroup bf16, and the fp32 tile goes through
// threadgroup memory for the bf16 / SwiGLU store (TM*TN*4 + KC*TN*2 bytes).
// The B tile and the fp32 output tile share one threadgroup block (they are
// live at different times): max(KC*TN*2, TM*TN*4) bytes.
// VKOP_METAL4_TILE=TM,TN,KC overrides (experiments).
int kTM = 64, kTN = 64, kKC = 64;
// kq weights: stage B transposed (KQT, see kGemmW4Src). VKOP_METAL4_KQT=0/1.
int kKqT = 0;

const char *kGemmW4Src = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct P { int M, N, K, group, ks, ns, pad0, pad1; };

// AT: the activation / output element type (bfloat or half).
// WMODE 0: b is a 4-bit payload [K, N] (eight nibbles per uint), scaled per
//          (K group, column) while B is staged. FMT 0 signed int4, 1 uint4,
//          2 NF4 (s fp32 [K / group, N]), 3 NVFP4 E2M1 (s one e4m3 byte per
//          (16-row block, column), times gs[0]).
// WMODE 1: b is one byte per value [K, N] (row-major), s fp32 [N], applied to
//          the accumulator in the epilogue. FMT 0 int8, 1 e4m3fn, 2 e5m2 --
//          all exact in bf16 and fp16.
// WMODE 2: b is a dense AT [K, N], read in place (no staging, no scale).
// WMODE 3: b is the K-major affine low-bit payload (core::ElemKind::kKq2;
//          shaders/buffer/matmul_lowbit.comp has the layout), FMT = BITS
//          (2, 3, 4): column n is a run of K / 32 blocks of BITS words. s is
//          the fp16 (scale, zero) table [N, K / group, 2]; w = scale *
//          (code - zero), applied while B is staged. One thread decodes one whole
//          32-k block of one column per step. KQT 1 stages B transposed
//          ([TN][KC + 8], transpose_right) so a thread's 32 values are
//          contiguous; KQT 0 stages [KC][TN] like the other modes.
// BIAS:    bias fp32 [N] added after the scale (before SwiGLU).
// SPLIT:   split-K: threadgroup z sums k in [z * ks, z * ks + ks) and writes
//          its fp32 tile to part[z][M][N]; gemm_reduce then sums the ns
//          slices and runs the epilogue (scale / bias / rounding / SwiGLU),
//          so the result matches the unsplit kernel up to fp32 summation
//          order. For small M, where N / TN threadgroups cannot fill the GPU.
// TM:      rows per tile (64, or 32 / 16 for small M).

// fp8 e4m3fn: its bits moved into an IEEE half's (sign to bit 15, the rest
// shifted up 7) are the value times 2^-8, subnormals included (NaN codes
// ignored). e4m3_raw leaves that 2^-8 out for the caller to fold.
inline float e4m3_raw(uint b) {
    return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7))));
}
inline float e4m3_val(uint b) { return e4m3_raw(b) * 256.0f; }
// fp8 e5m2 is the high byte of an IEEE half.
inline float e5m2_val(uint b) { return float(as_type<half>(ushort(b << 8))); }

constant float kNF4[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
    0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
    0.7229568362236023f, 1.0f};

// FMT 3 (E2M1, sign/2 exponent/1 mantissa): the same half-bit move (to bits
// 15 and 11..9) gives the value times 2^-14; the staging folds 2^14 (and
// e4m3_raw's 2^8) into the scale.
inline float dec4(uint q) {
#if FMT == 0
    return float(int(q << 28) >> 28);
#elif FMT == 1
    return float(q);
#elif FMT == 2
    return kNF4[q];
#else
    return float(as_type<half>(ushort(((q & 8u) << 12) | ((q & 7u) << 9))));
#endif
}
inline float dec8(uint b) {
#if FMT == 0
    return float(int(b << 24) >> 24);
#elif FMT == 1
    return e4m3_val(b);
#else
    return e5m2_val(b);
#endif
}
kernel void gemm_w4(device const AT *a [[buffer(0)]],
                    device const uint *b [[buffer(1)]],
                    device const float *s [[buffer(2)]],
                    device AT *c [[buffer(3)]],
                    constant P &p [[buffer(4)]],
                    device const float *bias [[buffer(5)]],
                    device const float *gs [[buffer(6)]],
                    device float *part [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]],
                    uint lid [[thread_index_in_threadgroup]]) {
    const int M = p.M, N = p.N;
    const int row0 = int(tg.y) * TM, col0 = int(tg.x) * TN;
    // this threadgroup's k range (the whole K unless SPLIT)
    const int kbeg = int(tg.z) * p.ks, K = min(p.K, kbeg + p.ks);
#if WMODE == 2
    constexpr int SH = TM * TN;
#elif WMODE == 3 && KQT
    constexpr int KST = KC + 8;
    constexpr int SH = (TN * KST * 2 > TM * TN * 4 ? TN * KST * 2 : TM * TN * 4) / 4;
#else
    constexpr int SH = (KC * TN * 2 > TM * TN * 4 ? KC * TN * 2 : TM * TN * 4) / 4;
#endif
    threadgroup float shm[SH];
    threadgroup float *sc = shm;
    auto A = tensor<device AT, dextents<int32_t, 2>, tensor_inline>(
        (device AT *)a, dextents<int32_t, 2>(p.K, M));
#if WMODE == 3 && KQT
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
#else
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
#endif
    matmul2d<desc, execution_simdgroups<4>> op;
    // M edge: m stays dynamic, so the op bounds-checks the last row block.
    auto mA0 = A.slice<KC, dynamic_extent>(kbeg, row0);
#if WMODE == 2
    auto B = tensor<device AT, dextents<int32_t, 2>, tensor_inline>(
        (device AT *)b, dextents<int32_t, 2>(N, p.K));
    auto mB0 = B.slice<TN, KC>(col0, kbeg);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k0 = kbeg; k0 < K; k0 += KC) {
        auto mA = A.slice<KC, dynamic_extent>(k0, row0);
        auto mB = B.slice<TN, KC>(col0, k0);
        op.run(mA, mB, acc);
    }
#else
    threadgroup AT *sb = (threadgroup AT *)shm;
#if WMODE == 3 && KQT
    auto tB = tensor<threadgroup AT, dextents<int32_t, 2>, tensor_inline>(
        sb, dextents<int32_t, 2>(KC, TN), array<int32_t, 2>{1, KST});
#else
    auto tB = tensor<threadgroup AT, dextents<int32_t, 2>, tensor_inline>(
        sb, dextents<int32_t, 2>(TN, KC));
#endif
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const int wpr = N >> 3;  // words (eight codes) per B row
#if WMODE == 1
    device const uint2 *b8 = (device const uint2 *)b;
#elif WMODE == 3
    device const half2 *sm2 = (device const half2 *)s;
    const int nb = p.K >> 5, ngr = p.K / p.group;
#endif
    for (int k0 = kbeg; k0 < K; k0 += KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if WMODE == 1
        for (int e = int(lid); e < KC * (TN / 8); e += 128) {
            const int r = e / (TN / 8), cw = e - r * (TN / 8);
            const uint2 w = b8[(k0 + r) * wpr + (col0 >> 3) + cw];
            threadgroup AT *dst = sb + r * TN + cw * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst[j] = AT(dec8((w.x >> (8 * j)) & 0xFFu));
                dst[4 + j] = AT(dec8((w.y >> (8 * j)) & 0xFFu));
            }
        }
#elif WMODE == 3
        for (int e = int(lid); e < (KC / 32) * TN; e += 128) {
            const int cl = e % TN, blk = e / TN;
            const int n = col0 + cl, kb = (k0 >> 5) + blk;
            const float2 sv = float2(sm2[n * ngr + (kb << 5) / p.group]);
            device const uint *wp = b + (size_t(n) * nb + kb) * FMT;
#if FMT == 4
            const uint4 wv = *(device const uint4 *)wp;
#elif FMT == 2
            const uint2 wv = *(device const uint2 *)wp;
#else
            const uint2 wv = uint2(wp[0], wp[1]);  // 3-word blocks: 4-byte aligned only
            const uint wh = wp[2];
#endif
#if KQT
            threadgroup AT *dst = sb + cl * KST + blk * 32;
#define KQ_DST(i) dst[i]
#else
            threadgroup AT *dst = sb + blk * 32 * TN + cl;
#define KQ_DST(i) dst[(i) * TN]
#endif
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
#if FMT == 4
                const uint q = (wv[i >> 3] >> (8 * (i & 3) + 4 * ((i >> 2) & 1))) & 15u;
#elif FMT == 2
                const uint q = (wv[i >> 4] >> (8 * (i & 3) + 2 * ((i >> 2) & 3))) & 3u;
#else
                const uint q = ((wv[i >> 4] >> (8 * (i & 3) + 2 * ((i >> 2) & 3))) & 3u) |
                               (((wh >> (8 * (i & 3) + (i >> 2))) & 1u) << 2);
#endif
                KQ_DST(i) = AT(sv.x * (float(q) - sv.y));
            }
#undef KQ_DST
        }
#else
#if FMT == 3
        const float gsc = gs[0] * 4194304.0f;  // 2^22: e4m3_raw and E2M1 bits
        device const uchar *s8 = (device const uchar *)s;
#endif
        for (int e = int(lid); e < KC * (TN / 8); e += 128) {
            const int r = e / (TN / 8), cw = e - r * (TN / 8);
            const uint w = b[(k0 + r) * wpr + (col0 >> 3) + cw];
            const int si = ((k0 + r) / p.group) * N + col0 + cw * 8;
            threadgroup AT *dst = sb + r * TN + cw * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
#if FMT == 3
                const float sj = e4m3_raw(uint(s8[si + j])) * gsc;
#else
                const float sj = s[si + j];
#endif
                dst[j] = AT(dec4((w >> (4 * j)) & 0xFu) * sj);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = A.slice<KC, dynamic_extent>(k0, row0);
        op.run(mA, tB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // last op.run read sb
#endif
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        sc, dextents<int32_t, 2>(TN, TM));
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int rows = min(TM, M - row0);
#if SPLIT
    for (int e = int(lid); e < rows * (TN / 4); e += 128) {
        const int r = e / (TN / 4), o = e - r * (TN / 4);
        *((device float4 *)(part + (size_t(tg.z) * M + row0 + r) * N + col0) + o) =
            *((threadgroup const float4 *)(sc + r * TN) + o);
    }
#else
    // The product as the Vulkan routes produce it: scaled, rounded to AT,
    // then (BIAS) plus the column bias and rounded again.
    auto val = [&](threadgroup const float *t, int j, int col) {
        float v = t[j];
#if WMODE == 1
        v *= s[col];
#endif
#if BIAS
        v = float(AT(v)) + bias[col];
#endif
        return float(AT(v));
    };
#if SWIGLU
    // every 8 columns: 4 gate then the same 4 up -> 4 outputs, row N / 2
    const int no = N >> 1;
    for (int e = int(lid); e < rows * (TN / 8); e += 128) {
        const int r = e / (TN / 8), o = e - r * (TN / 8);
        threadgroup const float *t = sc + r * TN + o * 8;
        const int cb = col0 + o * 8;
        device AT *dst = c + size_t(row0 + r) * no + (col0 >> 1) + o * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gt = val(t, j, cb + j), up = val(t, 4 + j, cb + 4 + j);
            dst[j] = AT(gt / (1.0f + exp(-gt)) * up);
        }
    }
#else
    for (int e = int(lid); e < rows * (TN / 8); e += 128) {
        const int r = e / (TN / 8), o = e - r * (TN / 8);
        threadgroup const float *t = sc + r * TN + o * 8;
        const int cb = col0 + o * 8;
        device AT *dst = c + size_t(row0 + r) * N + cb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = AT(val(t, j, cb + j));
    }
#endif
#endif  // SPLIT
}

// Split-K reduce: one thread per (row, 8 columns) sums the ns fp32 slices of
// part and runs gemm_w4's epilogue.
kernel void gemm_reduce(device const float *s [[buffer(2)]],
                        device AT *c [[buffer(3)]],
                        constant P &p [[buffer(4)]],
                        device const float *bias [[buffer(5)]],
                        device const float *part [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    const int M = p.M, N = p.N, w8 = N >> 3;
    if (int(gid) >= M * w8) return;
    const int r = int(gid) / w8, cb = (int(gid) - r * w8) * 8;
    float t[8];
    {
        device const float4 *q = (device const float4 *)(part + size_t(r) * N + cb);
        float4 lo = q[0], hi = q[1];
        for (int z = 1; z < p.ns; ++z) {
            q = (device const float4 *)(part + (size_t(z) * M + r) * N + cb);
            lo += q[0];
            hi += q[1];
        }
        for (int j = 0; j < 4; ++j) { t[j] = lo[j]; t[4 + j] = hi[j]; }
    }
    auto val = [&](int j, int col) {
        float v = t[j];
#if WMODE == 1
        v *= s[col];
#endif
#if BIAS
        v = float(AT(v)) + bias[col];
#endif
        return float(AT(v));
    };
#if SWIGLU
    device AT *dst = c + size_t(r) * (N >> 1) + (cb >> 1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gt = val(j, cb + j), up = val(4 + j, cb + 4 + j);
        dst[j] = AT(gt / (1.0f + exp(-gt)) * up);
    }
#else
    device AT *dst = c + size_t(r) * N + cb;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = AT(val(j, cb + j));
#endif
}
)";

// Flash attention (benchmark/metal4_attention_probe.mm, "wide" form): one
// threadgroup of NSG simdgroups owns BQ query rows of a head and walks K/V in
// BC-row steps. Q·Kᵀ and P·V are execution_simdgroups<NSG> matmul2d ops (the
// shape that reaches the tensor units' rate); S goes through threadgroup
// memory (rows padded so column-wise lane access spreads over the banks); the
// online softmax is plain SIMT code, TPR threads per row, in log2 units, and
// rescales lazily (FA3): a row's reference max moves only when the new max
// exceeds it by more than 2^8, so O is rescaled only on the steps where some
// row moved. P is rounded to ET for P·V (P <= 2^8, safe in fp16).
//
// ET: bfloat or half. Heads z = head0 + tg.y over B*H; query head h of batch b
// reads kv head h / rep (GQA). Every operand is addressed by (batch, head,
// row) strides, so [B,H,S,D], seq-major [B,S,H,D] and a KV cache's
// [2,Hkv,cap,D] slab are all the same kernel. Y uses Q's strides.
// CAUSAL: query row r sees kv rows j <= past + r (past = kv - S); tiles past
// a block's last visible row are skipped. MASK: an additive ET bias [B,S,kv].
const char *kAttnSrc = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define NT (NSG * 32)
#define TPR (NT / BQ)
#define SST (BC + 4)
#define PST (BC + 8)
#define TH 8.0f
using TT = tensor<device ET, dextents<int32_t, 2>, tensor_inline>;
struct AP {
    int S, kv, head0, H, rep, q_rs, k_rs, past;
    float scale;
    int pad;
    long q_hs, q_bs, k_hs, k_bs;
};

kernel void attn(device ET *q [[buffer(0)]], device ET *k [[buffer(1)]],
                 device ET *v [[buffer(2)]], device ET *y [[buffer(3)]],
                 constant AP &p [[buffer(4)]],
                 device const ET *mask [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sS[BQ * SST];
    threadgroup ET sP[BQ * PST];
    threadgroup float sA[BQ], sL[BQ];
    threadgroup int sF[2];  // some row's max moved this step (ping-pong)
    const int S = p.S, KV = p.kv;
    const int row0 = int(tg.x) * BQ;
    const int z = p.head0 + int(tg.y);
    const int b = z / p.H, h = z - b * p.H, hk = h / p.rep;
    const size_t qb = size_t(b) * size_t(p.q_bs) + size_t(h) * size_t(p.q_hs);
    const size_t kb = size_t(b) * size_t(p.k_bs) + size_t(hk) * size_t(p.k_hs);
    TT Q(q + qb, dextents<int32_t, 2>(D, S), array<int32_t, 2>{1, p.q_rs});
    TT K(k + kb, dextents<int32_t, 2>(D, KV), array<int32_t, 2>{1, p.k_rs});
    TT V(v + kb, dextents<int32_t, 2>(D, KV), array<int32_t, 2>{1, p.k_rs});
    auto tS = tensor<threadgroup float, extents<int32_t, BC, BQ>, tensor_inline>(
        sS, extents<int32_t, BC, BQ>(), array<int32_t, 2>{1, SST});
    auto tP = tensor<threadgroup ET, extents<int32_t, BC, BQ>, tensor_inline>(
        sP, extents<int32_t, BC, BQ>(), array<int32_t, 2>{1, PST});
    constexpr auto dqk = matmul2d_descriptor(BQ, BC, D, false, true, false,
                                             matmul2d_descriptor::mode::multiply);
    constexpr auto dpv = matmul2d_descriptor(BQ, D, BC, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dqk, execution_simdgroups<NSG>> qk;
    matmul2d<dpv, execution_simdgroups<NSG>> pv;
    auto mQ = Q.slice(0, row0);
    auto mK0 = K.slice(0, 0);
    auto mV0 = V.slice(0, 0);
    auto sT = qk.get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto oT = pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    const float c = p.scale * 1.4426950408889634f;
    const int r = tid / TPR, part = tid % TPR;
    // finite start: a row whose first tile is all masked keeps p = 0, not NaN
    float m = -1e30f, l = 0.0f;
    if (tid < 2) sF[tid] = 0;
    int fp = 0;
#if CAUSAL
    const int kv_end = min(KV, p.past + row0 + BQ);
    const int vis = p.past + row0 + r;  // this row's last visible kv row
#else
    const int kv_end = KV;
#endif
#if MASK
    const bool mrow = row0 + r < S;
    device const ET *mr = mask + (size_t(b) * S + size_t(mrow ? row0 + r : 0)) * KV;
#endif
    for (int kv0 = 0; kv0 < kv_end; kv0 += BC, fp ^= 1) {
        auto mK = K.slice(0, kv0);
        auto mV = V.slice(0, kv0);
        qk.run(mQ, mK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if CAUSAL
        const int lim = min(min(BC, KV - kv0), vis - kv0 + 1);
#else
        const int lim = min(BC, KV - kv0);
#endif
        threadgroup float *srow = sS + r * SST;
#if MASK
        if (mrow)
            for (int j = part; j < lim; j += TPR)
                srow[j] = srow[j] * c + float(mr[kv0 + j]) * 1.4426950408889634f;
        else
            for (int j = part; j < lim; j += TPR) srow[j] *= c;
        const float cs = 1.0f;
#else
        const float cs = c;
#endif
        float mx = -INFINITY;
        for (int j = part; j < lim; j += TPR) mx = max(mx, srow[j]);
        for (int o = TPR / 2; o > 0; o >>= 1) mx = max(mx, simd_shuffle_xor(mx, ushort(o)));
        mx *= cs;
        float a = 1.0f;
        if (mx > m + TH) { a = fast::exp2(m - mx); m = mx; l *= a; }
        float sum = 0.0f;
        threadgroup ET *prow = sP + r * PST;
        for (int j = part; j < BC; j += TPR) {
            const float pj = j < lim ? fast::exp2(srow[j] * cs - m) : 0.0f;
            sum += pj;
            prow[j] = ET(pj);
        }
        for (int o = TPR / 2; o > 0; o >>= 1) sum += simd_shuffle_xor(sum, ushort(o));
        l += sum;
        if (part == 0) sA[r] = a;
        if (a != 1.0f && kv0 != 0) sF[fp] = 1;
        // the next step's flag was last read before this step's first barrier
        if (tid == 0) sF[fp ^ 1] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sF[fp]) {
            for (uint16_t i = 0; i < oT.get_capacity(); ++i)
                if (oT.is_valid_element(i)) oT[i] *= sA[oT.get_multidimensional_index(i)[1]];
        }
        pv.run(tP, mV, oT);
    }
    if (part == 0) sL[r] = l > 0.0f ? 1.0f / l : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (!oT.is_valid_element(i)) continue;
        auto ix = oT.get_multidimensional_index(i);
        const int rr = row0 + ix[1];
        if (rr < S) y[qb + size_t(rr) * p.q_rs + ix[0]] = ET(oT[i] * sL[ix[1]]);
    }
}

// KV cache append: the S fresh K/V rows (src, row r of kv head hk at
// hk * s_hs + r * s_rs, in 32-bit words) land at cache rows [past, past + S)
// of dst ([2, Hkv, dcap, D]); with hist, rows [0, past) are copied from the old
// cache ([2, Hkv, scap, D]) too. One thread per word.
struct CP { int W, Hkv, S, past, dcap, scap, s_rs, s_hs, hist; };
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
)";
const int kBQ = 64, kBC = 64, kANSG = 4;

struct Bridge {
    bool ok = false;
    VkDevice vk = VK_NULL_HANDLE;
    PFN_vkExportMetalObjectsEXT export_fn = nullptr;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    // GEMM variants by gemm_variant(), compiled on first use; gemm_red: the
    // split-K reduce of a SPLIT variant.
    std::unordered_map<int, id<MTLComputePipelineState>> gemm, gemm_red;
    // Split-K fp32 partials (private, grown on demand). Command buffers are
    // made with unretained references, so a replaced buffer stays alive in
    // part_old (growth is rare and geometric).
    id<MTLBuffer> part = nil;
    std::vector<id<MTLBuffer>> part_old;
    // Attention variants by attn_variant(), compiled on first use; attn_ok:
    // the bf16 D=128 form compiled at init (proves the toolchain).
    std::unordered_map<int, id<MTLComputePipelineState>> attn;
    id<MTLComputePipelineState> kv_append = nil;
    bool attn_ok = false;
    std::unique_ptr<VulkanSemaphore> done_sem;           // Metal -> Vulkan
    id<MTLSharedEvent> done_event = nil;
    uint64_t done_val = 0;
    std::mutex mu;
    // No caches: a freed VkDeviceMemory / VkSemaphore handle can come back for
    // a new object, and the export itself is a pointer lookup in MoltenVK.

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
        if (!bi.mtlBuffer) throw std::runtime_error("metal4: buffer export failed");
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
        if (!ei.mtlSharedEvent) throw std::runtime_error("metal4: semaphore export failed");
        return ei.mtlSharedEvent;
    }
};

id<MTLComputePipelineState> compile(id<MTLDevice> dev, const char *defs, const char *src,
                                    const char *fn, const char *what) {
    MTLCompileOptions *opt = [MTLCompileOptions new];
    if (@available(macOS 26.0, *)) {
        opt.languageVersion = MTLLanguageVersion4_0;
    } else {
        return nil;
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithFormat:@"%s%s", defs, src]
                                           options:opt
                                             error:&err];
    id<MTLComputePipelineState> ps = nil;
    if (lib) ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(fn)] error:&err];
    if (!ps)
        std::fprintf(stderr, "[metal4] %s unavailable (%s): %s\n", what, defs,
                     err.localizedDescription.UTF8String);
    return ps;
}

// Small-M plan of a kq GEMM (see kq_plan): tile rows and K splits.
struct Plan {
    int tm = 0;  // 0: kTM
    int ns = 1;  // K splits (1: none)
    int ks = 0;  // k per split, a multiple of kKC
};

// Pipeline key: bias | swiglu << 1 | half << 2 | wmode << 3 | fmt << 5 |
// kqt << 8 | tm << 9 (0 kTM, 1 32, 2 16) | split << 11; wmode 0 4-bit, 1
// byte, 2 dense, 3 kq (fmt = its bits); half: fp16 activations (else bf16).
// Caller holds br.mu (or is init).
int gemm_variant(const GemmW4 &g, const Plan &pl = Plan()) {
    const int wmode = g.kq ? 3 : g.dense ? 2 : (g.w8 ? 1 : 0);
    const int fmt = g.kq ? g.kq : g.dense ? 0 : g.fmt;
    const int tmc = pl.tm == 32 ? 1 : pl.tm == 16 ? 2 : 0;
    return (g.bias ? 1 : 0) | (g.swiglu ? 2 : 0) | (g.half ? 4 : 0) | (wmode << 3) |
           (fmt << 5) | ((g.kq && kKqT) ? 256 : 0) | (tmc << 9) | (pl.ns > 1 ? 2048 : 0);
}

id<MTLComputePipelineState> gemm_pipeline(Bridge &br, int variant, bool reduce = false) {
    auto &ps = (reduce ? br.gemm_red : br.gemm)[variant];
    if (!ps) {
        const int tmc = (variant >> 9) & 3;
        char defs[320];
        snprintf(defs, sizeof defs,
                 "#define TM %d\n#define TN %d\n#define KC %d\n#define WMODE %d\n#define AT %s\n"
                 "#define SWIGLU %d\n#define BIAS %d\n#define FMT %d\n#define KQT %d\n"
                 "#define SPLIT %d\n",
                 tmc == 1 ? 32 : tmc == 2 ? 16 : kTM, kTN, kKC, (variant >> 3) & 3,
                 (variant & 4) ? "half" : "bfloat", (variant >> 1) & 1, variant & 1,
                 (variant >> 5) & 7, (variant >> 8) & 1, (variant >> 11) & 1);
        ps = compile(br.dev, defs, kGemmW4Src, reduce ? "gemm_reduce" : "gemm_w4",
                     reduce ? "tensor-op GEMM reduce" : "tensor-op GEMM");
    }
    return ps;
}

// Tile rows / split-K for a kq GEMM. The 64-row tile grid has only N / 64 *
// ceil(M / 64) threadgroups, too few to fill the GPU at small M (each one
// walks all of K serially); split K over ns threadgroups (fp32 partials +
// gemm_reduce) and use a shorter tile when M is small.
// VKOP_METAL4_KQ_TM=64/32/16 and VKOP_METAL4_KQ_SPLIT=S (1: off) force them.
Plan kq_plan(const GemmW4 &g) {
    static const int env_tm = [] {
        const char *e = std::getenv("VKOP_METAL4_KQ_TM");
        return e ? std::atoi(e) : 0;
    }();
    static const int env_split = [] {
        const char *e = std::getenv("VKOP_METAL4_KQ_SPLIT");
        return e ? std::atoi(e) : 0;
    }();
    Plan pl;
    if (!g.kq || kTM != 64) return pl;
    // The smallest tile that holds every row once (a second row tile would
    // dequantize B twice), 64 above M = 32.
    int tm = g.force_tm ? g.force_tm : env_tm;
    if (tm != 64 && tm != 32 && tm != 16) tm = g.M <= 16 ? 16 : g.M <= 32 ? 32 : 64;
    pl.tm = tm == 64 ? 0 : tm;
    // Split K until ~kTargetTgs threadgroups run (4 per core on the 40-core
    // M5 Max; benchmark/metal4_kq_probe.cpp "t": Qwen3-4B o / down at M <= 64
    // best at 4-8 splits, qkv at 2, gate_up (304 column tiles) unsplit).
    constexpr int kTargetTgs = 160;
    const int tiles = (g.N / kTN) * ((g.M + tm - 1) / tm);
    int ns = g.force_split > 0   ? g.force_split
             : env_split > 0     ? env_split
                                 : (kTargetTgs + tiles - 1) / tiles;
    const int kblocks = g.K / kKC;
    if (g.force_split <= 0 && env_split <= 0)
        ns = std::min(ns, std::max(1, kblocks / 4));  // >= 4 k-steps per split
    ns = std::max(1, std::min(ns, kblocks));
    const int per = (kblocks + ns - 1) / ns;
    pl.ks = per * kKC;
    pl.ns = (kblocks + per - 1) / per;
    return pl;
}

// Attention key: causal | mask << 1 | half << 2 | (D == 128) << 3.
int attn_variant(int D, bool half, bool causal, bool mask) {
    return (causal ? 1 : 0) | (mask ? 2 : 0) | (half ? 4 : 0) | (D == 128 ? 8 : 0);
}

id<MTLComputePipelineState> attn_pipeline(Bridge &br, int variant) {
    auto &ps = br.attn[variant];
    if (!ps) {
        char defs[192];
        snprintf(defs, sizeof defs,
                 "#define BQ %d\n#define BC %d\n#define NSG %d\n#define D %d\n#define ET %s\n"
                 "#define CAUSAL %d\n#define MASK %d\n",
                 kBQ, kBC, kANSG, (variant & 8) ? 128 : 64, (variant & 4) ? "half" : "bfloat",
                 variant & 1, (variant >> 1) & 1);
        ps = compile(br.dev, defs, kAttnSrc, "attn", "tensor-op attention");
        if (ps && !br.kv_append) br.kv_append = compile(br.dev, defs, kAttnSrc, "kv_append", "kv append");
    }
    return ps;
}

Bridge *bridge_for(VulkanDevice *vdev) {
    static std::mutex mu;
    // Never destroyed: a bridge owns a VkSemaphore, and static destruction
    // would run after the VkDevice is gone.
    static auto *all = new std::unordered_map<VkDevice, std::unique_ptr<Bridge>>();
    std::lock_guard<std::mutex> lk(mu);
    VkDevice vk = vdev->getLogicalDevice();
    auto &slot = (*all)[vk];
    if (slot) return slot.get();
    slot = std::make_unique<Bridge>();
    Bridge &br = *slot;
    br.vk = vk;
    const char *env = std::getenv("VKOP_METAL4");
    if (env && env[0] == '0') return slot.get();
    if (!vdev->is_support_timeline_semaphore()) return slot.get();
    if (const char *t = std::getenv("VKOP_METAL4_TILE"))
        std::sscanf(t, "%d,%d,%d", &kTM, &kTN, &kKC);
    if (const char *t = std::getenv("VKOP_METAL4_KQT")) kKqT = std::atoi(t) != 0;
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
        if (@available(macOS 26.0, *)) {
        } else {
            return slot.get();
        }
        // Compile the int4 plain variant now: it proves the tensor-op
        // toolchain works on this OS (the others compile on first use).
        if (!gemm_pipeline(br, 0)) return slot.get();
        const char *aenv = std::getenv("VKOP_METAL4_ATTN");
        if (!(aenv && aenv[0] == '0')) {
            br.attn_ok = attn_pipeline(br, attn_variant(128, false, false, false)) != nil;
        }
        br.queue = [br.dev newCommandQueue];
        br.done_sem = std::make_unique<VulkanSemaphore>(vk, true, 0);
        try {
            br.done_event = br.event(br.done_sem->getSemaphore());
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[metal4] %s\n", e.what());
            return slot.get();
        }
        br.ok = br.queue && br.done_event;
    }
    return slot.get();
}

} // namespace

bool supported(VulkanDevice *dev) { return dev && bridge_for(dev)->ok; }

bool gemm_w4_eligible(int M, int N, int K, int group) {
    return M >= 1 && N % kTN == 0 && K % kKC == 0 && group > 0 && group % 2 == 0 &&
           K % group == 0;
}

bool gemm_w8_eligible(int M, int N, int K) { return M >= 1 && N % kTN == 0 && K % kKC == 0; }

bool gemm_dense_eligible(int M, int N, int K) {
    return M >= 1 && N % kTN == 0 && K % kKC == 0;
}

bool gemm_kq_eligible(int M, int N, int K, int group) {
    return M >= 1 && N % kTN == 0 && K % kKC == 0 && kKC % 32 == 0 && group > 0 &&
           group % 32 == 0 && K % group == 0;
}

void gemm_w4(VulkanDevice *vdev, const GemmW4 &g, VkSemaphore after_sem,
             uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val) {
    Bridge &br = *bridge_for(vdev);
    std::lock_guard<std::mutex> lk(br.mu);
    @autoreleasepool {
        VkDeviceSize ao = 0, bo = 0, so = 0, co = 0;
        id<MTLBuffer> ma = br.buffer(*g.a, &ao), mb = br.buffer(*g.b, &bo),
                      mc = br.buffer(*g.c, &co);
        // a dense B has no scale table: bind B again in its slot (unread)
        id<MTLBuffer> ms = g.s ? br.buffer(*g.s, &so) : mb;
        if (!g.s) so = bo;
        id<MTLCommandBuffer> cb = [br.queue commandBufferWithUnretainedReferences];
        if (after_sem != VK_NULL_HANDLE) [cb encodeWaitForEvent:br.event(after_sem) value:after_val];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        const Plan pl = kq_plan(g);
        const int variant = gemm_variant(g, pl);
        id<MTLComputePipelineState> ps = gemm_pipeline(br, variant);
        id<MTLComputePipelineState> red = pl.ns > 1 ? gemm_pipeline(br, variant, true) : nil;
        if (!ps || (pl.ns > 1 && !red))
            throw std::runtime_error("metal4: GEMM variant failed to compile");
        if (pl.ns > 1) {
            const NSUInteger need = NSUInteger(pl.ns) * g.M * g.N * sizeof(float);
            if (!br.part || br.part.length < need) {
                if (br.part) br.part_old.push_back(br.part);
                br.part = [br.dev newBufferWithLength:std::max<NSUInteger>(need, br.part ? br.part.length * 2 : 0)
                                              options:MTLResourceStorageModePrivate];
                if (!br.part) throw std::runtime_error("metal4: split-K scratch allocation failed");
            }
        }
        [e setComputePipelineState:ps];
        [e setBuffer:ma offset:ao atIndex:0];
        [e setBuffer:mb offset:bo atIndex:1];
        [e setBuffer:ms offset:so atIndex:2];
        [e setBuffer:mc offset:co atIndex:3];
        if (g.bias) {
            VkDeviceSize bo2 = 0;
            id<MTLBuffer> mbias = br.buffer(*g.bias, &bo2);
            [e setBuffer:mbias offset:bo2 atIndex:5];
        } else {
            [e setBuffer:ms offset:so atIndex:5];  // unread
        }
        if (g.gscale) {
            VkDeviceSize go = 0;
            id<MTLBuffer> mg = br.buffer(*g.gscale, &go);
            [e setBuffer:mg offset:go atIndex:6];
        } else {
            [e setBuffer:ms offset:so atIndex:6];  // unread
        }
        const int tm = pl.tm ? pl.tm : kTM;
        const int p[8] = {g.M, g.N, g.K, (g.w8 || g.dense) && !g.kq ? 0 : g.group,
                          pl.ns > 1 ? pl.ks : g.K, pl.ns, 0, 0};
        [e setBytes:p length:sizeof p atIndex:4];
        [e setBuffer:(pl.ns > 1 ? br.part : ms) offset:(pl.ns > 1 ? 0 : so) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(g.N / kTN, (g.M + tm - 1) / tm, pl.ns)
            threadsPerThreadgroup:MTLSizeMake(ps.threadExecutionWidth * 4, 1, 1)];
        if (pl.ns > 1) {
            // a serial encoder: the reduce starts after every partial landed
            [e setComputePipelineState:red];
            [e dispatchThreads:MTLSizeMake(NSUInteger(g.M) * (g.N / 8), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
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
    if (heads < 1 || S < 1 || (D != 64 && D != 128) || !dev) return false;
    return attention_supported(dev);
}

void attention(VulkanDevice *vdev, const Attn &a, VkSemaphore after_sem,
               uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val) {
    Bridge &br = *bridge_for(vdev);
    std::lock_guard<std::mutex> lk(br.mu);
    @autoreleasepool {
        id<MTLComputePipelineState> ps =
            attn_pipeline(br, attn_variant(a.D, a.half, a.causal, a.mask != nullptr));
        if (!ps || (a.append && !br.kv_append))
            throw std::runtime_error("metal4: attention variant failed to compile");
        VkDeviceSize qo = 0, ko = 0, vo = 0, yo = 0, mo = 0;
        id<MTLBuffer> mq = br.buffer(*a.q, &qo), mk = br.buffer(*a.k, &ko),
                      mv = br.buffer(*a.v, &vo), my = br.buffer(*a.y, &yo);
        id<MTLBuffer> mm = a.mask ? br.buffer(*a.mask, &mo) : mq;
        if (!a.mask) mo = qo;
        const VkDeviceSize vbyte = vo + VkDeviceSize(a.v_off) * 2;
        // The macOS GPU watchdog kills a command buffer that runs for
        // seconds: split the heads so each command buffer stays near 0.5 s
        // (at a pessimistic 10 TFLOP/s). One queue keeps them in order.
        const int nz = a.B * a.H;
        const double flops_per_head =
            4.0 * double(a.S) * a.kv * a.D * (a.causal ? 0.5 : 1.0);
        const int per_cb = std::max(1, std::min(nz, int(0.5 * 10e12 / flops_per_head)));
        struct {
            int S, kv, head0, H, rep, q_rs, k_rs, past;
            float scale;
            int pad;
            long q_hs, q_bs, k_hs, k_bs;
        } p{a.S, a.kv, 0, a.H, a.rep, a.q_rs, a.k_rs, a.kv - a.S, a.scale, 0,
            a.q_hs, a.q_bs, a.k_hs, a.k_bs};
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
                struct { int W, Hkv, S, past, dcap, scap, s_rs, s_hs, hist; } cp{
                    a.D / 2, a.Hkv, a.S, a.past, a.dcap, a.scap, a.s_rs, a.s_hs, a.old ? 1 : 0};
                const long total = 2L * a.Hkv * (a.old ? a.past + a.S : a.S) * (a.D / 2);
                [e setComputePipelineState:br.kv_append];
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
            [e dispatchThreadgroups:MTLSizeMake((a.S + kBQ - 1) / kBQ, nh, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * kANSG, 1, 1)];
            [e endEncoding];
            if (z0 + nh >= nz) [cb encodeSignalEvent:br.done_event value:++br.done_val];
            [cb commit];
        }
        *done_sem = br.done_sem->getSemaphore();
        *done_val = br.done_val;
    }
}

} // namespace metal4
} // namespace vkop
