// Probe: bf16 activations x int4 weights with g128 group scales (vkop's DiT
// weight format) on Metal 4 tensor ops (MetalPerformancePrimitives matmul2d,
// the M5 GPU's neural accelerators). matmul2d lists raw int4 (int4b_format)
// but has no group scales, and macOS 26.3's runtime compiler does not know
// int4b_format yet, so three kernels:
//   raw      bf16 x int8 (int4 values), no scales: the upper bound
//   group    bf16 x int8 (int4 values), one matmul per 128-row K group into a cooperative partial, then
//            partial * scale[g][n] accumulated in registers
//   tgdeq    each K chunk of B dequantized to bf16 in threadgroup memory,
//            then bf16 x bf16 multiply-accumulate (llama.cpp's Metal 4 shape)
// C[M][N] = A[M][K] * (B[K][N] * S[K/128][N]), row-major; B packs two int4
// per byte along N. Inputs are small integers and power-of-two scales, so the
// check against the CPU is exact.
//
//   clang++ -O2 -std=c++17 -fobjc-arc benchmark/metal4_gemm_int4_probe.mm \
//     -o build/metal4_gemm_int4_probe -framework Metal -framework Foundation
//   build/metal4_gemm_int4_probe [M N K]     (default 2688 21504 5376)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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

#define G 128
using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;

#if defined(K_RAW) || defined(K_GROUP)
// int4b_format needs a newer Metal compiler than macOS 26.3's runtime one
// ("unknown type name"), so these two read B as int8 (same values): they
// measure the matmul and the group-scale scheme, not the int4 decode.
using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
#endif

kernel void gemm(device bfloat *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                 device half *s [[buffer(2)]], device float *c [[buffer(3)]],
                 constant int4 &mnk [[buffer(4)]], device char *b8 [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint lid [[thread_index_in_threadgroup]]) {
    const int M = mnk.x, N = mnk.y, K = mnk.z;
    TA A(a, dextents<int32_t, 2>(K, M));
    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(N, M));
    const int row0 = tg.y * TM, col0 = tg.x * TN;
    auto mC = C.slice(col0, row0);
#if defined(K_RAW)
    TB B((device int8_t *)b8, dextents<int32_t, 2>(N, K));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent));
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, row0);
    auto mB = B.slice(col0, 0);
    op.run(mA, mB, mC);
#elif defined(K_GROUP)
    TB B((device int8_t *)b8, dextents<int32_t, 2>(N, K));
    constexpr auto desc = matmul2d_descriptor(TM, TN, G);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = A.slice<G, TM>(0, row0);
    auto mB0 = B.slice<TN, G>(col0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    for (int g = 0; g < K / G; ++g) {
        auto mA = A.slice<G, TM>(g * G, row0);
        auto mB = B.slice<TN, G>(col0, g * G);
        auto part = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, part);
        #pragma unroll
        for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                auto idx = part.get_multidimensional_index(i);
                acc[i] += part[i] * float(s[g * N + col0 + idx[0]]);
            }
        }
    }
    acc.store(mC);
#else  // K_TGDEQ
    threadgroup bfloat sb[KC * TN];
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(TN, KC));
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = A.slice<KC, TM>(0, row0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    const int nb = N / 2;  // bytes per B row
    for (int k0 = 0; k0 < K; k0 += KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // KC x TN nibbles = KC * TN / 8 uints; 128 lanes
        for (int e = int(lid); e < KC * TN / 8; e += 128) {
            const int r = e / (TN / 8), cw = e - r * (TN / 8);
            const uint w = *(device const uint *)(b + size_t(k0 + r) * nb + (col0 >> 1) + cw * 4);
            const int n = cw * 8;
            device const half *sc = s + ((k0 + r) / G) * N + col0 + n;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = int((w >> (4 * j)) & 0xFu);
                sb[r * TN + n + j] = bfloat(float(q >= 8 ? q - 16 : q) * float(sc[j]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = A.slice<KC, TM>(k0, row0);
        op.run(mA, tB, acc);
    }
    acc.store(mC);
#endif
}
)";

int main(int argc, char **argv) {
    @autoreleasepool {
        int M = 2688, N = 21504, K = 5376;
        if (argc == 4) { M = atoi(argv[1]); N = atoi(argv[2]); K = atoi(argv[3]); }
        const int reps = 5, G = 128;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        printf("device: %s  M=%d N=%d K=%d (bf16 x int4 g%d)\n", dev.name.UTF8String, M, N, K, G);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const double flop = 2.0 * M * N * K;

        std::mt19937 rng(1);
        std::vector<int8_t> av(size_t(M) * K), bv(size_t(K) * N);
        std::vector<float> sv(size_t(K / G) * N);
        for (auto &v : av) v = int8_t(int(rng() % 7) - 3);
        for (auto &v : bv) v = int8_t(int(rng() % 7) - 3);
        for (auto &v : sv) v = std::ldexp(1.0f, int(rng() % 3) - 1);  // 0.5, 1, 2

        id<MTLBuffer> A = [dev newBufferWithLength:av.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> B = [dev newBufferWithLength:bv.size() / 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> S = [dev newBufferWithLength:sv.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> B8 = [dev newBufferWithLength:bv.size() options:MTLResourceStorageModeShared];
        memcpy(B8.contents, bv.data(), bv.size());
        id<MTLBuffer> C = [dev newBufferWithLength:size_t(M) * N * 4 options:MTLResourceStorageModeShared];
        for (size_t i = 0; i < av.size(); ++i) {
            float f = av[i]; uint32_t u; memcpy(&u, &f, 4);
            ((uint16_t *)A.contents)[i] = uint16_t(u >> 16);
        }
        uint8_t *bp = (uint8_t *)B.contents;
        for (size_t i = 0; i < bv.size(); i += 2)  // element 2j in the low nibble
            bp[i / 2] = uint8_t((bv[i] & 0xF) | ((bv[i + 1] & 0xF) << 4));
        for (size_t i = 0; i < sv.size(); ++i) ((__fp16 *)S.contents)[i] = sv[i];

        auto ref = [&](int i, int j, bool scaled) {
            double s = 0;
            for (int k = 0; k < K; ++k)
                s += double(av[size_t(i) * K + k]) * bv[size_t(k) * N + j] *
                     (scaled ? sv[size_t(k / G) * N + j] : 1.0);
            return s;
        };

        struct V { const char *name, *def; int tm, tn, kc; bool scaled; };
        const V vars[] = {
            {"raw int8 (no scales)", "K_RAW", 64, 64, 0, false},
            {"raw int8 (no scales)", "K_RAW", 128, 64, 0, false},
            {"group int8 (coop part)", "K_GROUP", 64, 64, 0, true},
            {"group int8 (coop part)", "K_GROUP", 128, 64, 0, true},
            {"tgdeq kc=64", "K_TGDEQ", 64, 64, 64, true},
            {"tgdeq kc=64", "K_TGDEQ", 128, 64, 64, true},
            {"tgdeq kc=128", "K_TGDEQ", 128, 64, 128, true},
            {"tgdeq kc=32", "K_TGDEQ", 128, 64, 32, true},
        };
        for (const auto &v : vars) {
            char defs[256];
            snprintf(defs, sizeof defs, "#define %s 1\n#define TM %d\n#define TN %d\n#define KC %d\n",
                     v.def, v.tm, v.tn, v.kc ? v.kc : 64);
            std::string src = std::string(defs) + kSrc;
            MTLCompileOptions *opt = [MTLCompileOptions new];
            opt.languageVersion = MTLLanguageVersion4_0;
            NSError *err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
            if (!lib) { printf("%-22s %3dx%-3d compile failed:\n%s\n", v.name, v.tm, v.tn, err.localizedDescription.UTF8String); continue; }
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm"] error:&err];
            if (!ps) { printf("%-22s pipeline failed: %s\n", v.name, err.localizedDescription.UTF8String); continue; }
            const int mnk[4] = {M, N, K, 0};
            MTLSize grid = MTLSizeMake(N / v.tn, M / v.tm, 1);
            MTLSize tgs = MTLSizeMake(ps.threadExecutionWidth * 4, 1, 1);
            auto run = [&](int n) {
                id<MTLCommandBuffer> c = [q commandBuffer];
                for (int r = 0; r < n; ++r) {
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    [e setComputePipelineState:ps];
                    [e setBuffer:A offset:0 atIndex:0];
                    [e setBuffer:B offset:0 atIndex:1];
                    [e setBuffer:S offset:0 atIndex:2];
                    [e setBuffer:C offset:0 atIndex:3];
                    [e setBytes:mnk length:sizeof mnk atIndex:4];
                    [e setBuffer:B8 offset:0 atIndex:5];
                    [e dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [e endEncoding];
                }
                [c commit];
                [c waitUntilCompleted];
                return (c.GPUEndTime - c.GPUStartTime) * 1e3;
            };
            memset(C.contents, 0, C.length);
            run(1);
            int bad = 0;
            double worst = 0;
            for (int t = 0; t < 64; ++t) {
                int i = rng() % M, j = rng() % N;
                double r = ref(i, j, v.scaled), g = ((float *)C.contents)[size_t(i) * N + j];
                double e = fabs(g - r) / fmax(1.0, fabs(r));
                worst = fmax(worst, e);
                bad += e > 1e-3;
            }
            run(1);
            double ms = run(reps) / reps;
            printf("%-22s %3dx%-3d %8.3f ms  %6.2f TFLOP/s  check %s (worst rel %.2g)\n", v.name, v.tm, v.tn, ms,
                   flop / ms / 1e9, bad ? "FAIL" : "ok", worst);
        }
    }
    return 0;
}
