// Minimal probe: GEMM throughput of Metal 4 tensor ops (MetalPerformancePrimitives
// matmul2d, which runs on the M5 GPU's neural accelerators) against MPS, outside
// MoltenVK/Vulkan. C[M][N] = A[M][K] * B[K][N], row-major, one kernel per dtype
// combo, compiled at run time (no offline Metal toolchain needed).
//
// Build / run (not part of CMake):
//   clang++ -O2 -std=c++17 -fobjc-arc benchmark/metal4_gemm_probe.mm -o build/metal4_gemm_probe \
//     -framework Metal -framework MetalPerformanceShaders -framework Foundation
//   build/metal4_gemm_probe [M N K]          (default 4096 4096 4096)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// TA/TB/TC element types; TM x TN output tile per threadgroup of 4 simdgroups.
static const char *kSrc = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void gemm(device TA *a [[buffer(0)]], device TB *b [[buffer(1)]],
                 device TC *c [[buffer(2)]], constant int4 &mnk [[buffer(3)]],
                 uint2 tg [[threadgroup_position_in_grid]]) {
    const int M = mnk.x, N = mnk.y, K = mnk.z;
    // extents are innermost-first: A [M][K] -> (K, M), B [K][N] -> (N, K)
    auto A = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(K, M));
    auto B = tensor<device TB, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(N, K));
    auto C = tensor<device TC, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent),
                                              false, false, RELAXED);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, tg.y * TM);
    auto mB = B.slice(tg.x * TN, 0);
    auto mC = C.slice(tg.x * TN, tg.y * TM);
    op.run(mA, mB, mC);
}
)";

struct Combo {
    const char *name, *ta, *tb, *tc;
    int sa, sb, sc;  // element bytes (int4: 1 byte holds 2, sb = 0 marks it)
};

static double now_ms(id<MTLCommandBuffer> cb) {
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        int M = 4096, N = 4096, K = 4096;
        if (argc == 4) { M = atoi(argv[1]); N = atoi(argv[2]); K = atoi(argv[3]); }
        const int reps = 10;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        printf("device: %s  M=%d N=%d K=%d\n", dev.name.UTF8String, M, N, K);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const double flop = 2.0 * M * N * K;

        // Inputs: small integers so every dtype holds them exactly and the
        // check below is exact up to the accumulator.
        std::mt19937 rng(1);
        std::vector<int8_t> ai(size_t(M) * K), bi(size_t(K) * N);
        for (auto &v : ai) v = int8_t(int(rng() % 7) - 3);
        for (auto &v : bi) v = int8_t(int(rng() % 7) - 3);

        auto fill = [&](const char *t, const std::vector<int8_t> &src, size_t bytes) {
            id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            uint8_t *p = (uint8_t *)buf.contents;
            for (size_t i = 0; i < src.size(); ++i) {
                float f = src[i];
                if (!strcmp(t, "half")) { __fp16 h = f; memcpy(p + 2 * i, &h, 2); }
                else if (!strcmp(t, "bfloat")) { uint32_t u; memcpy(&u, &f, 4); uint16_t h = u >> 16; memcpy(p + 2 * i, &h, 2); }
                else if (!strcmp(t, "float")) memcpy(p + 4 * i, &f, 4);
                else if (!strcmp(t, "int8_t")) p[i] = uint8_t(src[i]);
            }
            return buf;
        };
        auto ref = [&](int i, int j) {
            long s = 0;
            for (int k = 0; k < K; ++k) s += long(ai[size_t(i) * K + k]) * bi[size_t(k) * N + j];
            return double(s);
        };
        auto read_c = [&](const char *t, id<MTLBuffer> c, size_t idx) -> double {
            const uint8_t *p = (const uint8_t *)c.contents;
            if (!strcmp(t, "float")) { float f; memcpy(&f, p + 4 * idx, 4); return f; }
            if (!strcmp(t, "half")) { __fp16 h; memcpy(&h, p + 2 * idx, 2); return h; }
            if (!strcmp(t, "int32_t")) { int32_t v; memcpy(&v, p + 4 * idx, 4); return v; }
            if (!strcmp(t, "bfloat")) { uint16_t h; memcpy(&h, p + 2 * idx, 2); uint32_t u = uint32_t(h) << 16; float f; memcpy(&f, &u, 4); return f; }
            return NAN;
        };

        const Combo combos[] = {
            {"half x half -> float", "half", "half", "float", 2, 2, 4},
            {"half x half -> half", "half", "half", "half", 2, 2, 2},
            {"bfloat x bfloat -> float", "bfloat", "bfloat", "float", 2, 2, 4},
            {"half x int8 -> float", "half", "int8_t", "float", 2, 1, 4},
            {"int8 x int8 -> int32", "int8_t", "int8_t", "int32_t", 1, 1, 4},
            {"float x float -> float", "float", "float", "float", 4, 4, 4},
        };
        const int tiles[][2] = {{64, 32}, {64, 64}, {128, 64}};
        for (const auto &cb : combos) {
            id<MTLBuffer> A = fill(cb.ta, ai, ai.size() * cb.sa);
            id<MTLBuffer> B = fill(cb.tb, bi, bi.size() * cb.sb);
            id<MTLBuffer> C = [dev newBufferWithLength:size_t(M) * N * cb.sc options:MTLResourceStorageModeShared];
            for (int relaxed = 0; relaxed < 2; ++relaxed)
            for (const auto &t : tiles) {
                std::string src = kSrc;
                char defs[256];
                snprintf(defs, sizeof defs, "#define TA %s\n#define TB %s\n#define TC %s\n#define TM %d\n#define TN %d\n#define RELAXED %s\n",
                         cb.ta, cb.tb, cb.tc, t[0], t[1], relaxed ? "true" : "false");
                src = defs + src;
                MTLCompileOptions *opt = [MTLCompileOptions new];
                opt.languageVersion = MTLLanguageVersion4_0;
                NSError *err = nil;
                id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
                if (!lib) { printf("%-26s tile %dx%d: compile failed: %s\n", cb.name, t[0], t[1], err.localizedDescription.UTF8String); break; }
                id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm"] error:&err];
                if (!ps) { printf("%-26s pipeline failed: %s\n", cb.name, err.localizedDescription.UTF8String); break; }
                const int mnk[4] = {M, N, K, 0};
                MTLSize grid = MTLSizeMake((N + t[1] - 1) / t[1], (M + t[0] - 1) / t[0], 1);
                MTLSize tgs = MTLSizeMake(ps.threadExecutionWidth * 4, 1, 1);
                auto run = [&](int n) {
                    id<MTLCommandBuffer> c = [q commandBuffer];
                    for (int r = 0; r < n; ++r) {
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        [e setComputePipelineState:ps];
                        [e setBuffer:A offset:0 atIndex:0];
                        [e setBuffer:B offset:0 atIndex:1];
                        [e setBuffer:C offset:0 atIndex:2];
                        [e setBytes:mnk length:sizeof mnk atIndex:3];
                        [e dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                        [e endEncoding];
                    }
                    [c commit];
                    [c waitUntilCompleted];
                    return now_ms(c);
                };
                memset(C.contents, 0, C.length);
                run(1);  // C = A*B (+0): check
                double worst = 0;
                for (int s = 0; s < 64; ++s) {
                    int i = rng() % M, j = rng() % N;
                    double r = ref(i, j), g = read_c(cb.tc, C, size_t(i) * N + j);
                    worst = fmax(worst, fabs(g - r) / fmax(1.0, fabs(r)));
                }
                run(2);  // warm
                double ms = run(reps) / reps;
                printf("%-26s tile %3dx%-3d relaxed=%d  %8.3f ms  %6.2f T%s/s  rel.err %.2g\n", cb.name, t[0], t[1], relaxed,
                       ms, flop / ms / 1e9, strcmp(cb.tc, "int32_t") ? "FLOP" : "OP", worst);
            }
        }

        // MPS reference (fp16 in, fp16 out).
        {
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:N * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * 2 dataType:MPSDataTypeFloat16];
            id<MTLBuffer> A = fill("half", ai, ai.size() * 2), B = fill("half", bi, bi.size() * 2);
            id<MTLBuffer> C = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
            MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:A descriptor:da];
            MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:B descriptor:db];
            MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:C descriptor:dc];
            MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev resultRows:M resultColumns:N interiorColumns:K];
            auto run = [&](int n) {
                id<MTLCommandBuffer> c = [q commandBuffer];
                for (int r = 0; r < n; ++r) [mm encodeToCommandBuffer:c leftMatrix:ma rightMatrix:mb resultMatrix:mc];
                [c commit];
                [c waitUntilCompleted];
                return now_ms(c);
            };
            run(2);
            double ms = run(reps) / reps;
            printf("%-26s                        %8.3f ms  %6.2f TFLOP/s\n", "MPS half -> half", ms, flop / ms / 1e9);
        }
    }
    return 0;
}
