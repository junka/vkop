// Probe: flash attention on Metal 4 tensor ops (MetalPerformancePrimitives
// matmul2d, the M5 GPU's neural accelerators), at MiniMax-H3's DiT shape:
// bf16 Q/K/V [H, S, 128] (head-major), no mask, not causal.
//
// Each simdgroup owns BR query rows and walks K/V in BC-column steps (FA2):
//   S  = Q·Kᵀ           matmul2d(BR, BC, 128, transpose_right), fp32 cooperative
//   m, l online softmax  reduce_rows (max / sum) on the cooperative tile;
//                        per-row m / l / alpha in threadgroup memory
//   O  = O*alpha + P·V   P converted to a bf16 cooperative left input,
//                        matmul2d(BR, 128, BC, multiply_accumulate)
// The row reductions and cooperative left inputs need a single-simdgroup
// execution scope, hence one independent FA2 walker per simdgroup.
//
//   clang++ -O2 -std=c++17 -fobjc-arc benchmark/metal4_attention_probe.mm \
//     -o build/metal4_attention_probe -framework Metal -framework Foundation
//   build/metal4_attention_probe [S ...]       (default 2687 17375 34919)
// Env: FA_BR, FA_BC, FA_NSG (tile), FA_H (heads, default 56).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const char *kSrc = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define D 128
using TT = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;

kernel void fa(device bfloat *q [[buffer(0)]], device bfloat *k [[buffer(1)]],
               device bfloat *v [[buffer(2)]], device bfloat *y [[buffer(3)]],
               constant int &S [[buffer(4)]], constant float &scale [[buffer(5)]],
               uint2 tg [[threadgroup_position_in_grid]],
               ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ta[NSG][BR];
    const int row0 = (int(tg.x) * NSG + sg) * BR;
    if (row0 >= S) return;  // uniform per simdgroup: the ops' scope
    const size_t hb = size_t(tg.y) * size_t(S) * D;
    TT Q(q + hb, dextents<int32_t, 2>(D, S));
#if KT
    TT K(k + hb, dextents<int32_t, 2>(S, D));  // pre-transposed [D][S]
#define KSL(c) K.slice(c, 0)
#else
    TT K(k + hb, dextents<int32_t, 2>(D, S));
#define KSL(c) K.slice(0, c)
#endif
    TT V(v + hb, dextents<int32_t, 2>(D, S));
    constexpr auto dqk = matmul2d_descriptor(BR, BC, D, false, !KT, false,
                                             matmul2d_descriptor::mode::multiply);
    constexpr auto dpv = matmul2d_descriptor(BR, D, BC, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dqk, execution_simdgroup> qk;
    matmul2d<dpv, execution_simdgroup> pv;

    auto mQ = Q.slice(0, row0);
    auto cQ = qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    cQ.load(mQ);
    auto mK0 = KSL(0);
    auto mV0 = V.slice(0, 0);
    auto sT = qk.get_destination_cooperative_tensor<decltype(cQ), decltype(mK0), float>();
    auto pB = qk.get_destination_cooperative_tensor<decltype(cQ), decltype(mK0), bfloat>();
    auto rT = qk.get_row_reduction_destination_cooperative_tensor<decltype(cQ), decltype(mK0), float>();
    // running max (log2 units) and sum, one per row
    auto mT = qk.get_row_reduction_destination_cooperative_tensor<decltype(cQ), decltype(mK0), float>();
    auto lT = qk.get_row_reduction_destination_cooperative_tensor<decltype(cQ), decltype(mK0), float>();
    for (uint16_t i = 0; i < rT.get_capacity(); ++i)
        if (rT.is_valid_element(i)) { mT[i] = -INFINITY; lT[i] = 0.0f; }
    auto pA0 = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto oT = pv.get_destination_cooperative_tensor<decltype(pA0), decltype(mV0), float>();
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    threadgroup float *al = &ta[sg][0];
    const float c = scale * 1.4426950408889634f;
    for (int kv0 = 0; kv0 < S; kv0 += BC) {
        auto mK = KSL(kv0);
        auto mV = V.slice(0, kv0);
        qk.run(cQ, mK, sT);
        const int lim = S - kv0;  // valid columns in this step
        if (lim < BC) {
            for (uint16_t i = 0; i < sT.get_capacity(); ++i)
                if (sT.is_valid_element(i) && sT.get_multidimensional_index(i)[0] >= lim)
                    sT[i] = -INFINITY;
        }
        reduce_rows(sT, rT, reduction_operation::max, -INFINITY);
        // Lazy rescale (FA3): a row's reference max moves only when its new
        // max exceeds it by more than 2^TH, so P stays <= 2^TH and O is
        // rescaled rarely.
        bool need = false;
        for (uint16_t i = 0; i < rT.get_capacity(); ++i)
            if (rT.is_valid_element(i) && rT[i] * c > mT[i] + TH) need = true;
        if (simd_any(need)) {
            for (uint16_t i = 0; i < rT.get_capacity(); ++i) {
                if (!rT.is_valid_element(i)) continue;
                const float mo = mT[i], mn = max(mo, rT[i] * c);
                const float a = fast::exp2(mo - mn);  // 0 on the first step
                lT[i] *= a;
                mT[i] = mn;
                al[rT.get_multidimensional_index(i)[0]] = a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (kv0 != 0) {
                for (uint16_t i = 0; i < oT.get_capacity(); ++i)
                    if (oT.is_valid_element(i)) oT[i] *= al[oT.get_multidimensional_index(i)[1]];
            }
        }
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (!sT.is_valid_element(i)) continue;
            auto mi = mT.map_iterator(sT.get_iterator(i));
            const float p = fast::exp2(sT[i] * c - *mi);
            sT[i] = p;
            pB[i] = bfloat(p);
        }
        reduce_rows(sT, rT, reduction_operation::sum, 0.0f);
        for (uint16_t i = 0; i < rT.get_capacity(); ++i)
            if (rT.is_valid_element(i)) lT[i] += rT[i];
        auto pA = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>(pB);
        pv.run(pA, mV, oT);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < rT.get_capacity(); ++i)
        if (rT.is_valid_element(i)) al[rT.get_multidimensional_index(i)[0]] = 1.0f / lT[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (!oT.is_valid_element(i)) continue;
        auto ix = oT.get_multidimensional_index(i);
        const int r = row0 + ix[1];
        if (r < S) y[hb + size_t(r) * D + ix[0]] = bfloat(oT[i] * al[ix[1]]);
    }
}

// K/V tiles staged in threadgroup memory once per threadgroup and shared by
// its NSG simdgroups (each still owns BR query rows). TKT: the K tile is
// stored transposed ([D][BC]) so Q·Kᵀ needs no transposed operand.
using TG2 = tensor<threadgroup bfloat, extents<int32_t, D, BC>, tensor_inline>;
using TG2T = tensor<threadgroup bfloat, extents<int32_t, BC, D>, tensor_inline>;
kernel void fa_tg(device bfloat *q [[buffer(0)]], device bfloat *k [[buffer(1)]],
                  device bfloat *v [[buffer(2)]], device bfloat *y [[buffer(3)]],
                  constant int &S [[buffer(4)]], constant float &scale [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float ta[NSG][BR];
    threadgroup bfloat sk[BC * D], sv[BC * D];
    const int row0 = (int(tg.x) * NSG + sg) * BR;
    const bool live = row0 < S;  // uniform per simdgroup
    const size_t hb = size_t(tg.y) * size_t(S) * D;
    TT Q(q + hb, dextents<int32_t, 2>(D, S));
#if TKT
    TG2T tK(sk, extents<int32_t, BC, D>());
#else
    TG2 tK(sk, extents<int32_t, D, BC>());
#endif
    TG2 tV(sv, extents<int32_t, D, BC>());
    constexpr auto dqk = matmul2d_descriptor(BR, BC, D, false, !TKT, false,
                                             matmul2d_descriptor::mode::multiply);
    constexpr auto dpv = matmul2d_descriptor(BR, D, BC, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dqk, execution_simdgroup> qk;
    matmul2d<dpv, execution_simdgroup> pv;

    auto mQ = Q.slice(0, live ? row0 : 0);
    auto cQ = qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (live) cQ.load(mQ);
    auto sT = qk.get_destination_cooperative_tensor<decltype(cQ), decltype(tK), float>();
    auto pB = qk.get_destination_cooperative_tensor<decltype(cQ), decltype(tK), bfloat>();
    auto rT = qk.get_row_reduction_destination_cooperative_tensor<decltype(cQ), decltype(tK), float>();
    auto mT = qk.get_row_reduction_destination_cooperative_tensor<decltype(cQ), decltype(tK), float>();
    auto lT = qk.get_row_reduction_destination_cooperative_tensor<decltype(cQ), decltype(tK), float>();
    for (uint16_t i = 0; i < rT.get_capacity(); ++i)
        if (rT.is_valid_element(i)) { mT[i] = -INFINITY; lT[i] = 0.0f; }
    auto pA0 = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto oT = pv.get_destination_cooperative_tensor<decltype(pA0), decltype(tV), float>();
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    threadgroup float *al = &ta[sg][0];
    const float c = scale * 1.4426950408889634f;
    const device uint4 *k4 = (const device uint4 *)(k + hb);
    const device uint4 *v4 = (const device uint4 *)(v + hb);
    constexpr int NV = BC * D / 8;  // uint4 per tile
    for (int kv0 = 0; kv0 < S; kv0 += BC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = tid; e < NV; e += NSG * 32) {
            const int j = e / (D / 8), d8 = e % (D / 8);
            const bool in = kv0 + j < S;
            const uint4 kw = in ? k4[size_t(kv0 + j) * (D / 8) + d8] : uint4(0);
            const uint4 vw = in ? v4[size_t(kv0 + j) * (D / 8) + d8] : uint4(0);
            ((threadgroup uint4 *)sv)[e] = vw;
#if TKT
            const thread bfloat *kb = (const thread bfloat *)&kw;
            for (int t = 0; t < 8; ++t) sk[(d8 * 8 + t) * BC + j] = kb[t];
#else
            ((threadgroup uint4 *)sk)[e] = kw;
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live) continue;
        qk.run(cQ, tK, sT);
#if ABL == 1
        for (uint16_t i = 0; i < sT.get_capacity(); ++i)
            if (sT.is_valid_element(i)) pB[i] = bfloat(sT[i]);
#else
        const int lim = S - kv0;
        if (lim < BC) {
            for (uint16_t i = 0; i < sT.get_capacity(); ++i)
                if (sT.is_valid_element(i) && sT.get_multidimensional_index(i)[0] >= lim)
                    sT[i] = -INFINITY;
        }
        reduce_rows(sT, rT, reduction_operation::max, -INFINITY);
        bool need = false;
        for (uint16_t i = 0; i < rT.get_capacity(); ++i)
            if (rT.is_valid_element(i) && rT[i] * c > mT[i] + TH) need = true;
        if (simd_any(need)) {
            for (uint16_t i = 0; i < rT.get_capacity(); ++i) {
                if (!rT.is_valid_element(i)) continue;
                const float mo = mT[i], mn = max(mo, rT[i] * c);
                const float a = fast::exp2(mo - mn);
                lT[i] *= a;
                mT[i] = mn;
                al[rT.get_multidimensional_index(i)[0]] = a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (kv0 != 0) {
                for (uint16_t i = 0; i < oT.get_capacity(); ++i)
                    if (oT.is_valid_element(i)) oT[i] *= al[oT.get_multidimensional_index(i)[1]];
            }
        }
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (!sT.is_valid_element(i)) continue;
            auto mi = mT.map_iterator(sT.get_iterator(i));
            const float p = fast::exp2(sT[i] * c - *mi);
            sT[i] = p;
            pB[i] = bfloat(p);
        }
        reduce_rows(sT, rT, reduction_operation::sum, 0.0f);
        for (uint16_t i = 0; i < rT.get_capacity(); ++i)
            if (rT.is_valid_element(i)) lT[i] += rT[i];
#endif
        auto pA = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>(pB);
        pv.run(pA, tV, oT);
    }
    if (!live) return;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < rT.get_capacity(); ++i)
        if (rT.is_valid_element(i)) al[rT.get_multidimensional_index(i)[0]] = 1.0f / lT[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (!oT.is_valid_element(i)) continue;
        auto ix = oT.get_multidimensional_index(i);
        const int r = row0 + ix[1];
        if (r < S) y[hb + size_t(r) * D + ix[0]] = bfloat(oT[i] * al[ix[1]]);
    }
}

// Wide form: one threadgroup (NSG simdgroups) cooperates on a BQ x BC tile:
// Q·Kᵀ and P·V are execution_simdgroups<NSG> matmuls (the shape that reaches
// the tensor units' rate), S goes through threadgroup memory, and the online
// softmax runs as plain SIMT code (TPR threads per row).
#ifndef BQ
#define BQ 64
#endif
#define NT (NSG * 32)
#define TPR (NT / BQ)
kernel void fa_wide(device bfloat *q [[buffer(0)]], device bfloat *k [[buffer(1)]],
                    device bfloat *v [[buffer(2)]], device bfloat *y [[buffer(3)]],
                    constant int &S [[buffer(4)]], constant float &scale [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]]) {
#define SST (BC + SPAD)  // padded row strides: column-wise lane access
#define PST (BC + 2 * SPAD) // hits distinct banks
    threadgroup float sS[BQ * SST];
#if INPLACE
    // P (bf16) overwrites S row by row: P[r][j] lands on the first half of
    // S row r, so it only clobbers S[r][j/2], which every lane of the row has
    // already read (lanes of a row step through j together).
    threadgroup bfloat *sP = (threadgroup bfloat *)sS;
#define PSTRIDE (2 * BC)
#else
    threadgroup bfloat sP[BQ * PST];
#define PSTRIDE PST
#endif
    threadgroup float sA[BQ], sL[BQ];
    threadgroup int sF[2];  // "some row's max moved" this step (ping-pong)
    const int row0 = int(tg.x) * BQ;
    const size_t hb = size_t(tg.y) * size_t(S) * D;
    TT Q(q + hb, dextents<int32_t, 2>(D, S));
#if KT
    TT K(k + hb, dextents<int32_t, 2>(S, D));
#else
    TT K(k + hb, dextents<int32_t, 2>(D, S));
#endif
    TT V(v + hb, dextents<int32_t, 2>(D, S));
    auto tS = tensor<threadgroup float, extents<int32_t, BC, BQ>, tensor_inline>(
        sS, extents<int32_t, BC, BQ>(), array<int32_t, 2>{1, SST});
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BC, BQ>, tensor_inline>(
        sP, extents<int32_t, BC, BQ>(), array<int32_t, 2>{1, PSTRIDE});
    constexpr auto dqk = matmul2d_descriptor(BQ, BC, D, false, !KT, false,
                                             matmul2d_descriptor::mode::multiply);
    constexpr auto dpv = matmul2d_descriptor(BQ, D, BC, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dqk, execution_simdgroups<NSG>> qk;
    matmul2d<dpv, execution_simdgroups<NSG>> pv;
    auto mQ = Q.slice(0, row0);
    auto mK0 = KSL(0);
    auto mV0 = V.slice(0, 0);
    auto sT = qk.get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto oT = pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    const float c = scale * 1.4426950408889634f;
    const int r = tid / TPR, part = tid % TPR;  // softmax: TPR threads per row
    float m = -INFINITY, l = 0.0f;
    if (tid < 2) sF[tid] = 0;
    int fp = 0;
    for (int kv0 = 0; kv0 < S; kv0 += BC, fp ^= 1) {
        auto mK = KSL(kv0);
        auto mV = V.slice(0, kv0);
#if ABL != 3
        qk.run(mQ, mK, sT);
#endif
#if ABL == 2 || ABL == 3 || ABL == 5
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int lim = min(BC, S - kv0);
        threadgroup const float *srow = sS + r * SST;
        float mx = -INFINITY;
        for (int j = part; j < lim; j += TPR) mx = max(mx, srow[j]);
        for (int o = TPR / 2; o > 0; o >>= 1) mx = max(mx, simd_shuffle_xor(mx, ushort(o)));
        mx *= c;
        float a = 1.0f;
        if (mx > m + TH) { a = fast::exp2(m - mx); m = mx; l *= a; }
        float sum = 0.0f;
        threadgroup bfloat *prow = sP + r * PSTRIDE;
        for (int j = part; j < BC; j += TPR) {
            const float pj = j < lim ? fast::exp2(srow[j] * c - m) : 0.0f;
            sum += pj;
            prow[j] = bfloat(pj);
        }
        for (int o = TPR / 2; o > 0; o >>= 1) sum += simd_shuffle_xor(sum, ushort(o));
        l += sum;
        if (part == 0) sA[r] = a;
        if (a != 1.0f && kv0 != 0) sF[fp] = 1;
        if (tid == 0) sF[fp ^ 1] = 0;  // next step's flag (read last step, before the barrier)
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if ABL != 6
        if (sF[fp]) {
            for (uint16_t i = 0; i < oT.get_capacity(); ++i)
                if (oT.is_valid_element(i)) oT[i] *= sA[oT.get_multidimensional_index(i)[1]];
        }
#endif
#endif
#if ABL == 5
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) if (sT.is_valid_element(i)) l += sT[i];
#elif ABL != 4
        pv.run(tP, mV, oT);
#else
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) if (sT.is_valid_element(i)) l += sT[i];
#endif
    }
    if (part == 0) sL[r] = 1.0f / l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (!oT.is_valid_element(i)) continue;
        auto ix = oT.get_multidimensional_index(i);
        const int rr = row0 + ix[1];
        if (rr < S) y[hb + size_t(rr) * D + ix[0]] = bfloat(oT[i] * sL[ix[1]]);
    }
}
)";

static uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}
static float from_bf16(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static int env_int(const char *n, int d) {
    const char *e = getenv(n);
    return e ? atoi(e) : d;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const int BR = env_int("FA_BR", 16), BC = env_int("FA_BC", 64), NSG = env_int("FA_NSG", 4);
        const int H = env_int("FA_H", 56), D = 128;
        const bool wide = env_int("FA_STAGE", 0) == 2;
        const int BQ = env_int("FA_BQ", 64);
        std::vector<int> seqs;
        for (int i = 1; i < argc; ++i) seqs.push_back(atoi(argv[i]));
        if (seqs.empty()) seqs = {2687, 17375, 34919};
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        std::string src = "#define BR " + std::to_string(BR) + "\n#define BC " + std::to_string(BC) +
                          "\n#define NSG " + std::to_string(NSG) + "\n#define KT " + std::to_string(env_int("FA_KT", 0)) + "\n#define TKT " + std::to_string(env_int("FA_TKT", 0)) + "\n#define ABL " + std::to_string(env_int("FA_ABL", 0)) + "\n#define BQ " + std::to_string(env_int("FA_BQ", 64)) + "\n#define INPLACE " + std::to_string(env_int("FA_INPLACE", 0)) + "\n#define SPAD " + std::to_string(env_int("FA_SPAD", 0)) + "\n#define TH " + std::to_string(env_int("FA_TH", 8)) + ".0f\n" + kSrc;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion4_0;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:opt error:&err];
        if (!lib) {
            printf("compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> ps =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:env_int("FA_STAGE", 0) == 2 ? @"fa_wide" : env_int("FA_STAGE", 0) ? @"fa_tg" : @"fa"] error:&err];
        if (!ps) {
            printf("pipeline failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("BR %d BC %d NSG %d: maxThreads %lu, tg mem %lu\n", BR, BC, NSG,
               (unsigned long)ps.maxTotalThreadsPerThreadgroup, (unsigned long)ps.staticThreadgroupMemoryLength);
        id<MTLCommandQueue> cq = [dev newCommandQueue];
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for (int S : seqs) {
            const size_t n = size_t(H) * S * D;
            id<MTLBuffer> bq = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
            uint16_t *pq = (uint16_t *)bq.contents, *pk = (uint16_t *)bk.contents, *pv = (uint16_t *)bv.contents;
            // Q, K spread so the logits span ~±8 (a peaked softmax), V uniform.
            for (size_t i = 0; i < n; ++i) {
                pq[i] = to_bf16(u(rng) * 1.6f);
                pk[i] = to_bf16(u(rng) * 1.6f);
                pv[i] = to_bf16(u(rng));
            }
            memset(by.contents, 0xFF, n * 2);
            std::vector<uint16_t> kref(pk, pk + n);
            if (env_int("FA_KT", 0))
                for (int h = 0; h < H; ++h)
                    for (int j = 0; j < S; ++j)
                        for (int d = 0; d < D; ++d)
                            pk[size_t(h) * S * D + size_t(d) * S + j] = kref[size_t(h) * S * D + size_t(j) * D + d];
            pk = kref.data();
            const float scale = 0.08837890625f;
            auto run = [&](int reps) {
                id<MTLCommandBuffer> last;
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) {
                    id<MTLCommandBuffer> cb = [cq commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:ps];
                    [e setBuffer:bq offset:0 atIndex:0];
                    [e setBuffer:bk offset:0 atIndex:1];
                    [e setBuffer:bv offset:0 atIndex:2];
                    [e setBuffer:by offset:0 atIndex:3];
                    [e setBytes:&S length:4 atIndex:4];
                    [e setBytes:&scale length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(wide ? (S + BQ - 1) / BQ : (S + NSG * BR - 1) / (NSG * BR), H, 1)
                      threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
                    [e endEncoding];
                    [cb commit];
                    last = cb;
                }
                [last waitUntilCompleted];
                if (last.error) printf("  GPU error: %s\n", last.error.localizedDescription.UTF8String);
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            };
            run(1);
            // fp64 reference on sampled rows (incl. the last rows) of a few heads
            const uint16_t *py = (const uint16_t *)by.contents;
            double worst = 0, sum2 = 0, ref2 = 0;
            int bad = 0, checked = 0;
            std::vector<double> sc(S);
            for (int t = 0; t < 24; ++t) {
                const int h = t % H == 0 ? 0 : int(rng() % H);
                const int r = t < 4 && S > t ? S - 1 - t : int(rng() % S);
                const size_t hb = size_t(h) * S * D;
                double mx = -1e300;
                for (int j = 0; j < S; ++j) {
                    double s = 0;
                    for (int d = 0; d < D; ++d)
                        s += double(from_bf16(pq[hb + size_t(r) * D + d])) * from_bf16(pk[hb + size_t(j) * D + d]);
                    sc[j] = s * scale;
                    mx = std::max(mx, sc[j]);
                }
                double l = 0;
                for (int j = 0; j < S; ++j) l += (sc[j] = std::exp(sc[j] - mx));
                for (int d = 0; d < D; ++d) {
                    double o = 0;
                    for (int j = 0; j < S; ++j) o += sc[j] * from_bf16(pv[hb + size_t(j) * D + d]);
                    o /= l;
                    const double got = from_bf16(py[hb + size_t(r) * D + d]);
                    const double e = std::fabs(got - o);
                    worst = std::max(worst, e);
                    sum2 += e * e;
                    ref2 += o * o;
                    bad += !(e <= 2e-2 + 2e-2 * std::fabs(o));
                    ++checked;
                }
            }
            const double ms = run(env_int("FA_REPS", 10));
            const double tf = 4.0 * H * double(S) * S * D / ms / 1e9;
            printf("S %6d H %d: %s (%d/%d bad, worst abs %.3g, rel rms %.3g)  %9.2f ms  %6.2f TFLOP/s\n", S,
                   H, bad ? "FAIL" : "ok", bad, checked, worst, std::sqrt(sum2 / ref2), ms, tf);
        }
    }
    return 0;
}
