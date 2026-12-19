// Copyright 2026 @junka
// Plain Metal 3 GEMV kernels inside a vkop (MoltenVK) graph.
//
// Metal 4 tensor-op kernels (core/MetalBridge) need macOS 26 + Apple Silicon
// matrix units and reach only prefill-sized M. On Intel Macs (AMD / Intel
// GPUs) and every macOS before 26 the only Metal path is ordinary MSL 3
// compute. Decode MatMul is bandwidth-bound: a SIMT GEMV that reads B with
// coalesced 8-byte (16-bit) / 4-byte (byte weight) loads along N reaches the
// DRAM ceiling, which the Vulkan ksplit GEMV's strided column walk does not
// (measured on the Radeon Pro 560X: ~73 GB/s against ~30 GB/s, 1.8-2.6x).
//
// The bridge shares the same plumbing as MetalBridge:
//   - vkop buffers are exported as MTLBuffers (VK_EXT_metal_objects), so the
//     kernels read and write the graph's own VkBuffers with no copies;
//   - the Metal command buffer waits on the timeline value of the last Vulkan
//     submit and signals the bridge's own timeline semaphore, which the next
//     Vulkan submit waits on (VulkanCommandBuffer::foreign_queue_hook).
// A device without the extension / Metal device / timeline semaphores reports
// !supported() and callers keep their Vulkan kernels.
#ifndef CORE_METAL3BRIDGE_HPP_
#define CORE_METAL3BRIDGE_HPP_

#include "vulkan/VulkanLib.hpp"

#include <cstdint>
#include <memory>

namespace vkop {
class VulkanDevice;
class VulkanBuffer;

namespace metal3 {

// C[M, N'] = epilogue(A[M, K] x B[K, N]), row-major operands.
//   fmt 0: dense 16-bit B of the activation's own type (half, or bf16 when
//          bf16 is set), no scale;
//   fmt 1: int8 weight one byte per value [K, N] with an fp32 per-column
//          scale s [N] (W8A16);
//   fmt 2/3: fp8 e4m3fn / e5m2 weight, same scale contract.
// bf16: activation / output / dense weight are bfloat16 (else fp16).
// swiglu: B's columns interleave gate/up four at a time (g0..g3 u0..u3 ...),
// C is silu(g) * u with N' = N / 2.
struct Gemv {
    std::shared_ptr<VulkanBuffer> a, b, s, c;
    int M = 0, N = 0, K = 0;
    int fmt = 0;
    bool bf16 = false;
    bool swiglu = false;
};

// Pure shape gate (no device state), pinned by tests: decode-sized row count,
// N a multiple of 4 (8 under SwiGLU), K >= 1.
inline bool gemv_shape_ok(int M, int N, int K, bool swiglu) {
    if (M < 1 || M > 8 || N < 4 || K < 1) return false;
    if (swiglu ? (N % 8) != 0 : (N % 4) != 0) return false;
    return true;
}

#if defined(__APPLE__)
// The bridge is usable on this device (Metal device + VK_EXT_metal_objects +
// timeline semaphores + the GEMV kernel compiles). VKOP_METAL3=0 forces false.
bool supported(VulkanDevice *dev);
// Encodes and commits the GEMV on the bridge's Metal queue, ordered after
// `after_sem` reaching `after_val` (VK_NULL_HANDLE: no wait). Returns the
// timeline semaphore / value its completion signals, for the next Vulkan
// submit to wait on.
void gemv(VulkanDevice *dev, const Gemv &g, VkSemaphore after_sem,
          uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val);
#else
inline bool supported(VulkanDevice *) { return false; }
inline void gemv(VulkanDevice *, const Gemv &, VkSemaphore, uint64_t,
                 VkSemaphore *, uint64_t *) {}
#endif

} // namespace metal3
} // namespace vkop

#endif // CORE_METAL3BRIDGE_HPP_
