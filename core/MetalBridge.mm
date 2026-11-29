// Copyright 2025 @junka
// See MetalBridge.hpp.
#define VK_USE_PLATFORM_METAL_EXT 1
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/MetalBridge.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanSemaphore.hpp"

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

struct Bridge {
    bool ok = false;
    VkDevice vk = VK_NULL_HANDLE;
    PFN_vkExportMetalObjectsEXT export_fn = nullptr;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> gemm[2] = {nil, nil};  // [swiglu]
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

} // namespace metal4
} // namespace vkop
