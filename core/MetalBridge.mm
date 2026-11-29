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

const char *kGemmW4Src = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct P { int M, N, K, group; };

kernel void gemm_w4(device const bfloat *a [[buffer(0)]],
                    device const uint *b [[buffer(1)]],
                    device const float *s [[buffer(2)]],
                    device bfloat *c [[buffer(3)]],
                    constant P &p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint lid [[thread_index_in_threadgroup]]) {
    const int M = p.M, N = p.N, K = p.K;
    const int row0 = int(tg.y) * TM, col0 = int(tg.x) * TN;
    constexpr int SH = (KC * TN * 2 > TM * TN * 4 ? KC * TN * 2 : TM * TN * 4) / 4;
    threadgroup float shm[SH];
    threadgroup bfloat *sb = (threadgroup bfloat *)shm;
    threadgroup float *sc = shm;
    auto A = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)a, dextents<int32_t, 2>(K, M));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sb, dextents<int32_t, 2>(TN, KC));
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    // M edge: m stays dynamic, so the op bounds-checks the last row block.
    auto mA0 = A.slice<KC, dynamic_extent>(0, row0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const int wpr = N >> 3;  // uints per B row
    for (int k0 = 0; k0 < K; k0 += KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int g = k0 / p.group;  // KC divides group: one scale row
        for (int e = int(lid); e < KC * (TN / 8); e += 128) {
            const int r = e / (TN / 8), cw = e - r * (TN / 8);
            const uint w = b[(k0 + r) * wpr + (col0 >> 3) + cw];
            device const float *sp = s + g * N + col0 + cw * 8;
            threadgroup bfloat *dst = sb + r * TN + cw * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = int((w >> (4 * j)) & 0xFu);
                dst[j] = bfloat(float(q >= 8 ? q - 16 : q) * sp[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = A.slice<KC, dynamic_extent>(k0, row0);
        op.run(mA, tB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // last op.run read sb
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        sc, dextents<int32_t, 2>(TN, TM));
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int rows = min(TM, M - row0);
#if SWIGLU
    // every 8 columns: 4 gate then the same 4 up -> 4 outputs, row N / 2
    const int no = N >> 1;
    for (int e = int(lid); e < rows * (TN / 8); e += 128) {
        const int r = e / (TN / 8), o = e - r * (TN / 8);
        threadgroup const float *t = sc + r * TN + o * 8;
        device bfloat *dst = c + size_t(row0 + r) * no + (col0 >> 1) + o * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            // the product is rounded to bf16 first, as the Vulkan routes do
            const float gt = float(bfloat(t[j])), up = float(bfloat(t[4 + j]));
            dst[j] = bfloat(gt / (1.0f + exp(-gt)) * up);
        }
    }
#else
    for (int e = int(lid); e < rows * (TN / 8); e += 128) {
        const int r = e / (TN / 8), o = e - r * (TN / 8);
        threadgroup const float *t = sc + r * TN + o * 8;
        device bfloat *dst = c + size_t(row0 + r) * N + col0 + o * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = bfloat(t[j]);
    }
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
// row moved. P is rounded to bf16 for P·V.
const char *kAttnSrc = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define D 128
#define NT (NSG * 32)
#define TPR (NT / BQ)
#define SST (BC + 4)
#define PST (BC + 8)
#define TH 8.0f
using TT = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
struct AP { int S; float scale; int head0; int pad; };

kernel void attn(device bfloat *q [[buffer(0)]], device bfloat *k [[buffer(1)]],
                 device bfloat *v [[buffer(2)]], device bfloat *y [[buffer(3)]],
                 constant AP &p [[buffer(4)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sS[BQ * SST];
    threadgroup bfloat sP[BQ * PST];
    threadgroup float sA[BQ], sL[BQ];
    threadgroup int sF[2];  // some row's max moved this step (ping-pong)
    const int S = p.S;
    const int row0 = int(tg.x) * BQ;
    const size_t hb = size_t(p.head0 + int(tg.y)) * size_t(S) * D;
    TT Q(q + hb, dextents<int32_t, 2>(D, S));
    TT K(k + hb, dextents<int32_t, 2>(D, S));
    TT V(v + hb, dextents<int32_t, 2>(D, S));
    auto tS = tensor<threadgroup float, extents<int32_t, BC, BQ>, tensor_inline>(
        sS, extents<int32_t, BC, BQ>(), array<int32_t, 2>{1, SST});
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BC, BQ>, tensor_inline>(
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
    float m = -INFINITY, l = 0.0f;
    if (tid < 2) sF[tid] = 0;
    int fp = 0;
    for (int kv0 = 0; kv0 < S; kv0 += BC, fp ^= 1) {
        auto mK = K.slice(0, kv0);
        auto mV = V.slice(0, kv0);
        qk.run(mQ, mK, sT);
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
        threadgroup bfloat *prow = sP + r * PST;
        for (int j = part; j < BC; j += TPR) {
            const float pj = j < lim ? fast::exp2(srow[j] * c - m) : 0.0f;
            sum += pj;
            prow[j] = bfloat(pj);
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
const int kBQ = 64, kBC = 64, kANSG = 4;

struct Bridge {
    bool ok = false;
    VkDevice vk = VK_NULL_HANDLE;
    PFN_vkExportMetalObjectsEXT export_fn = nullptr;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> gemm[2] = {nil, nil};  // [swiglu]
    id<MTLComputePipelineState> attn = nil;             // nil: unavailable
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
        for (int sw = 0; sw < 2; ++sw) {
            char defs[160];
            snprintf(defs, sizeof defs, "#define TM %d\n#define TN %d\n#define KC %d\n#define SWIGLU %d\n",
                     kTM, kTN, kKC, sw);
            NSString *src = [NSString stringWithFormat:@"%s%s", defs, kGemmW4Src];
            MTLCompileOptions *opt = [MTLCompileOptions new];
            if (@available(macOS 26.0, *)) {
                opt.languageVersion = MTLLanguageVersion4_0;
            } else {
                return slot.get();
            }
            NSError *err = nil;
            id<MTLLibrary> lib = [br.dev newLibraryWithSource:src options:opt error:&err];
            if (!lib) {
                std::fprintf(stderr, "[metal4] tensor-op GEMM unavailable: %s\n",
                             err.localizedDescription.UTF8String);
                return slot.get();
            }
            br.gemm[sw] = [br.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_w4"]
                                                                error:&err];
            if (!br.gemm[sw]) {
                std::fprintf(stderr, "[metal4] pipeline failed: %s\n",
                             err.localizedDescription.UTF8String);
                return slot.get();
            }
        }
        const char *aenv = std::getenv("VKOP_METAL4_ATTN");
        if (!(aenv && aenv[0] == '0')) {
            char defs[96];
            snprintf(defs, sizeof defs, "#define BQ %d\n#define BC %d\n#define NSG %d\n", kBQ, kBC,
                     kANSG);
            MTLCompileOptions *opt = [MTLCompileOptions new];
            opt.languageVersion = MTLLanguageVersion4_0;
            NSError *err = nil;
            id<MTLLibrary> lib =
                [br.dev newLibraryWithSource:[NSString stringWithFormat:@"%s%s", defs, kAttnSrc]
                                     options:opt
                                       error:&err];
            if (lib)
                br.attn = [br.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"attn"]
                                                                error:&err];
            if (!br.attn)  // the GEMM stays usable
                std::fprintf(stderr, "[metal4] tensor-op attention unavailable: %s\n",
                             err.localizedDescription.UTF8String);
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
    return M >= 1 && N % kTN == 0 && K % kKC == 0 && group > 0 && group % kKC == 0 &&
           K % group == 0;
}

void gemm_w4(VulkanDevice *vdev, const GemmW4 &g, VkSemaphore after_sem,
             uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val) {
    Bridge &br = *bridge_for(vdev);
    std::lock_guard<std::mutex> lk(br.mu);
    @autoreleasepool {
        VkDeviceSize ao = 0, bo = 0, so = 0, co = 0;
        id<MTLBuffer> ma = br.buffer(*g.a, &ao), mb = br.buffer(*g.b, &bo),
                      ms = br.buffer(*g.s, &so), mc = br.buffer(*g.c, &co);
        id<MTLCommandBuffer> cb = [br.queue commandBufferWithUnretainedReferences];
        if (after_sem != VK_NULL_HANDLE) [cb encodeWaitForEvent:br.event(after_sem) value:after_val];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        id<MTLComputePipelineState> ps = br.gemm[g.swiglu ? 1 : 0];
        [e setComputePipelineState:ps];
        [e setBuffer:ma offset:ao atIndex:0];
        [e setBuffer:mb offset:bo atIndex:1];
        [e setBuffer:ms offset:so atIndex:2];
        [e setBuffer:mc offset:co atIndex:3];
        const int p[4] = {g.M, g.N, g.K, g.group};
        [e setBytes:p length:sizeof p atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(g.N / kTN, (g.M + kTM - 1) / kTM, 1)
            threadsPerThreadgroup:MTLSizeMake(ps.threadExecutionWidth * 4, 1, 1)];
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
    return br->ok && br->attn;
}

bool attention_eligible(int heads, int S, int D) { return heads >= 1 && S >= 1 && D == 128; }

void attention(VulkanDevice *vdev, const AttnBF16 &a, VkSemaphore after_sem,
               uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val) {
    Bridge &br = *bridge_for(vdev);
    std::lock_guard<std::mutex> lk(br.mu);
    @autoreleasepool {
        VkDeviceSize qo = 0, ko = 0, vo = 0, yo = 0;
        id<MTLBuffer> mq = br.buffer(*a.q, &qo), mk = br.buffer(*a.k, &ko),
                      mv = br.buffer(*a.v, &vo), my = br.buffer(*a.y, &yo);
        // The macOS GPU watchdog kills a command buffer that runs for
        // seconds: split the heads so each command buffer stays near 0.5 s
        // (at a pessimistic 10 TFLOP/s). One queue keeps them in order.
        const double flops_per_head = 4.0 * double(a.S) * a.S * a.D;
        const int per_cb = std::max(1, std::min(a.heads, int(0.5 * 10e12 / flops_per_head)));
        for (int h0 = 0; h0 < a.heads; h0 += per_cb) {
            const int nh = std::min(per_cb, a.heads - h0);
            id<MTLCommandBuffer> cb = [br.queue commandBufferWithUnretainedReferences];
            if (h0 == 0 && after_sem != VK_NULL_HANDLE)
                [cb encodeWaitForEvent:br.event(after_sem) value:after_val];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:br.attn];
            [e setBuffer:mq offset:qo atIndex:0];
            [e setBuffer:mk offset:ko atIndex:1];
            [e setBuffer:mv offset:vo atIndex:2];
            [e setBuffer:my offset:yo atIndex:3];
            struct { int S; float scale; int head0; int pad; } p{a.S, a.scale, h0, 0};
            [e setBytes:&p length:sizeof p atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((a.S + kBQ - 1) / kBQ, nh, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * kANSG, 1, 1)];
            [e endEncoding];
            if (h0 + nh >= a.heads) [cb encodeSignalEvent:br.done_event value:++br.done_val];
            [cb commit];
        }
        *done_sem = br.done_sem->getSemaphore();
        *done_val = br.done_val;
    }
}

} // namespace metal4
} // namespace vkop
