// Probe: Vulkan (MoltenVK) <-> Metal interop through VK_EXT_metal_objects,
// the plumbing a Metal 4 tensor-op kernel inside a vkop graph needs.
//   1. a vkop VulkanBuffer's VkDeviceMemory exported as an MTLBuffer (+offset)
//   2. a vkop command buffer's timeline semaphore exported as MTLSharedEvent:
//      Metal waits on the value Vulkan signals
//   3. a dedicated timeline semaphore Metal signals and Vulkan waits on
// Per round: Vulkan fills A -> Metal C = 2*A + r -> Vulkan copies C to a host
// buffer; checked every round. Then the added latency of one Vulkan->Metal->
// Vulkan hop against the same chain with a Vulkan copy in the middle.
//
//   cmake --build build --target vkop -j16
//   clang++ -O2 -std=gnu++17 -fobjc-arc -DUSE_VMA -DVK_ENABLE_BETA_EXTENSIONS \
//     -DVKOP_DEV_SHADER_ARCHIVE='"'$PWD'/build/vkop_shaders.bin"' \
//     -I. -Imodel -Imodel/SYSTEM -Imodel/generated -I/opt/homebrew/include \
//     benchmark/metal_interop_probe.mm build/libvkop.a build/model/libvload.a \
//     -framework Metal -framework Foundation -o build/metal_interop_probe
#define VK_USE_PLATFORM_METAL_EXT 1
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "vulkan/VulkanSemaphore.hpp"
#include "include/logger.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>

using namespace vkop;

static PFN_vkExportMetalObjectsEXT g_export = nullptr;

static id<MTLDevice> export_device(VkDevice dev) {
    VkExportMetalDeviceInfoEXT di{VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT};
    VkExportMetalObjectsInfoEXT oi{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, &di};
    g_export(dev, &oi);
    return di.mtlDevice;
}
static id<MTLBuffer> export_buffer(VkDevice dev, const VulkanBuffer &b, VkDeviceSize *off) {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    b.memory_range(&mem, off);
    VkExportMetalBufferInfoEXT bi{VK_STRUCTURE_TYPE_EXPORT_METAL_BUFFER_INFO_EXT};
    bi.memory = mem;
    VkExportMetalObjectsInfoEXT oi{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, &bi};
    g_export(dev, &oi);
    return bi.mtlBuffer;
}
static id<MTLSharedEvent> export_event(VkDevice dev, VkSemaphore s) {
    VkExportMetalSharedEventInfoEXT ei{VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT};
    ei.semaphore = s;
    VkExportMetalObjectsInfoEXT oi{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, &ei};
    g_export(dev, &oi);
    return ei.mtlSharedEvent;
}

static const char *kMsl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void k(device const float *a [[buffer(0)]], device float *c [[buffer(1)]],
              constant float &r [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    c[i] = 2.0f * a[i] + r;
}
)";

int main() {
    @autoreleasepool {
        Logger::getInstance().setLevel(LOG_ERROR);
        const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
        auto dev = std::make_shared<VulkanDevice>(phydevs[0]);
        auto cmdpool = std::make_shared<VulkanCommandPool>(dev);
        auto queue = dev->getComputeQueue(0);
        VkDevice vd = dev->getLogicalDevice();
        g_export = reinterpret_cast<PFN_vkExportMetalObjectsEXT>(
            vkop::vkGetDeviceProcAddr(vd, "vkExportMetalObjectsEXT"));
        printf("GPU %s, vkExportMetalObjectsEXT %s\n", dev->getDeviceName().c_str(),
               g_export ? "found" : "MISSING (extension not enabled?)");
        if (!g_export) return 1;

        id<MTLDevice> md = export_device(vd);
        printf("MTLDevice %s (same as system default: %s)\n", md.name.UTF8String,
               md == MTLCreateSystemDefaultDevice() ? "yes" : "no");

        const int n = 1 << 20;
        const VkDeviceSize bytes = size_t(n) * 4;
        const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        auto A = std::make_shared<VulkanBuffer>(dev, bytes, use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto C = std::make_shared<VulkanBuffer>(dev, bytes, use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto H = std::make_shared<VulkanBuffer>(
            dev, bytes, use, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceSize aoff = 0, coff = 0;
        id<MTLBuffer> ma = export_buffer(vd, *A, &aoff);
        id<MTLBuffer> mc = export_buffer(vd, *C, &coff);
        printf("MTLBuffer A %p +%llu (len %lu), C %p +%llu (len %lu)\n", (__bridge void *)ma,
               (unsigned long long)aoff, (unsigned long)ma.length, (__bridge void *)mc,
               (unsigned long long)coff, (unsigned long)mc.length);
        if (!ma || !mc) return 1;

        // Vulkan -> Metal: the producer command buffer's own timeline semaphore.
        VulkanCommandBuffer fill(cmdpool, 0, false), copy(cmdpool, 1, false), mid(cmdpool, 2, false);
        id<MTLSharedEvent> ev_fill = export_event(vd, fill.getSignalSemaphore());
        // Metal -> Vulkan: a dedicated timeline semaphore.
        VulkanSemaphore msem(vd, true, 0);
        id<MTLSharedEvent> ev_m = export_event(vd, msem.getSemaphore());
        printf("MTLSharedEvent producer %p, metal->vk %p\n", (__bridge void *)ev_fill,
               (__bridge void *)ev_m);
        if (!ev_fill || !ev_m) return 1;

        MTLCompileOptions *opt = [MTLCompileOptions new];
        NSError *err = nil;
        id<MTLLibrary> lib = [md newLibraryWithSource:@(kMsl) options:opt error:&err];
        id<MTLComputePipelineState> ps =
            [md newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&err];
        id<MTLCommandQueue> mq = [md newCommandQueue];

        uint64_t mval = 0;
        int bad_rounds = 0;
        auto round = [&](int r, bool check) {
            float fv = float(r + 1);
            uint32_t fbits;
            memcpy(&fbits, &fv, 4);
            fill.begin();
            vkop::vkCmdFillBuffer(fill.get(), A->getBuffer(), A->abs_offset(), bytes, fbits);
            fill.end();
            const uint64_t v1 = fill.submit(queue);

            id<MTLCommandBuffer> cb = [mq commandBuffer];
            [cb encodeWaitForEvent:ev_fill value:v1];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:ma offset:aoff atIndex:0];
            [e setBuffer:mc offset:coff atIndex:1];
            const float rr = float(r);
            [e setBytes:&rr length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb encodeSignalEvent:ev_m value:++mval];
            [cb commit];

            copy.begin();
            VkBufferCopy region{C->abs_offset(), H->abs_offset(), bytes};
            vkop::vkCmdCopyBuffer(copy.get(), C->getBuffer(), H->getBuffer(), 1, &region);
            copy.end();
            copy.addWait(msem.getSemaphore(), mval);
            copy.submit(queue);
            if (check) {
                copy.wait();
                const float *h = static_cast<const float *>(H->getMappedMemory());
                const float want = 2.0f * fv + rr;
                for (int i = 0; i < n; i += 4099)
                    if (h[i] != want) { ++bad_rounds; break; }
            }
        };
        for (int r = 0; r < 20; ++r) round(r, true);
        printf("correctness: %d/20 rounds wrong\n", bad_rounds);

        // Latency: chain of fill -> [Metal | Vulkan copy] -> copy, host wait at the end.
        auto timed = [&](int iters, bool metal) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < iters; ++r) {
                if (metal) {
                    round(r, r == iters - 1);
                } else {
                    float fv = float(r + 1);
                    uint32_t fbits;
                    memcpy(&fbits, &fv, 4);
                    fill.begin();
                    vkop::vkCmdFillBuffer(fill.get(), A->getBuffer(), A->abs_offset(), bytes, fbits);
                    fill.end();
                    const uint64_t v1 = fill.submit(queue);
                    mid.begin();
                    VkBufferCopy rg{A->abs_offset(), C->abs_offset(), bytes};
                    vkop::vkCmdCopyBuffer(mid.get(), A->getBuffer(), C->getBuffer(), 1, &rg);
                    mid.end();
                    mid.addWait(fill.getSignalSemaphore(), v1);
                    const uint64_t v2 = mid.submit(queue);
                    copy.begin();
                    VkBufferCopy region{C->abs_offset(), H->abs_offset(), bytes};
                    vkop::vkCmdCopyBuffer(copy.get(), C->getBuffer(), H->getBuffer(), 1, &region);
                    copy.end();
                    copy.addWait(mid.getSignalSemaphore(), v2);
                    copy.submit(queue);
                    if (r == iters - 1) copy.wait();
                }
                // a command buffer is re-recorded next round: wait for it
                fill.wait();
                copy.wait();
            }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                       .count() / iters;
        };
        timed(10, false);
        timed(10, true);
        const double tv = timed(200, false), tm = timed(200, true);
        printf("per round (fill 4 MB, middle step, copy 4 MB, host wait): vulkan-only %.3f ms, "
               "with Metal hop %.3f ms -> +%.3f ms\n", tv, tm, tm - tv);
    }
    return 0;
}
