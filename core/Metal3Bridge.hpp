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

// Flash attention in plain MSL 3 compute. The fields are metal4::Attn's, one
// for one (core/MetalBridge.hpp), so ops/Attention.hpp fills whichever bridge
// the device has from the same numbers:
// Y = softmax(Q·Kᵀ * scale [+ mask])·V per head, Q/K/V/Y bf16 or fp16 (half),
// D = 64 or 128. Heads run over B*H; query head h reads kv head h / rep. Each
// operand is addressed in elements by strides: Q (and Y) row q_rs, head q_hs,
// batch q_bs; K and V share k_rs / k_hs / k_bs, V starting v_off elements into
// its buffer (a KV cache stacks K and V in one).
// causal: row r sees kv rows j <= kv - S + r. mask: an additive [B, S, kv]
// bias of the activation type.
// append: first copy the S fresh rows kn / vn (kv head hk, row r at word
// hk * s_hs + r * s_rs) into the cache k ([2, Hkv, dcap, D]) at rows
// [past, past + S); with old != null (present is not the past buffer) the
// history rows [0, past) are copied from old ([2, Hkv, scap, D]) as well.
// K/V are then read from that cache.
struct Attn {
    std::shared_ptr<VulkanBuffer> q, k, v, y, mask;
    std::shared_ptr<VulkanBuffer> kn, vn, old;
    int B = 1, H = 0, rep = 1, S = 0, kv = 0, D = 0;
    float scale = 1.0f;
    bool half = false, causal = false;
    int q_rs = 0, k_rs = 0;
    long q_hs = 0, q_bs = 0, k_hs = 0, k_bs = 0, v_off = 0;
    bool append = false;
    int Hkv = 0, past = 0, dcap = 0, scap = 0, s_rs = 0, s_hs = 0;
    // 1 = K/V (and the cache) hold one E4M3 byte per element dequantized by
    // kv_scale, the per-tensor fp32 factor the Vulkan fp8 cache carries in
    // `cache_scale`. Element strides above stay valid as byte counts (an fp8
    // cache row is D bytes), and the append encodes fresh rows by
    // e4m3(x / kv_scale) with the Vulkan codec's rounding.
    int kv_fmt = 0;
    float kv_scale = 1.0f;
};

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
// The attention kernels compile (VKOP_METAL3_ATTN=0 forces false).
bool attention_supported(VulkanDevice *dev);
// D 64 / 128, S >= 1, heads >= 1.
bool attention_eligible(VulkanDevice *dev, int heads, int S, int D);
// Same contract as gemv.
void attention(VulkanDevice *dev, const Attn &a, VkSemaphore after_sem,
               uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val);
#else
inline bool supported(VulkanDevice *) { return false; }
inline void gemv(VulkanDevice *, const Gemv &, VkSemaphore, uint64_t,
                 VkSemaphore *, uint64_t *) {}
inline bool attention_supported(VulkanDevice *) { return false; }
inline bool attention_eligible(VulkanDevice *, int, int, int) { return false; }
inline void attention(VulkanDevice *, const Attn &, VkSemaphore, uint64_t,
                      VkSemaphore *, uint64_t *) {}
#endif

} // namespace metal3
} // namespace vkop

#endif // CORE_METAL3BRIDGE_HPP_
