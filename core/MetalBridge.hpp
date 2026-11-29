// Copyright 2025 @junka
// Metal 4 tensor-op kernels inside a vkop (MoltenVK) graph.
//
// MoltenVK lowers SPIR-V cooperative matrices to simdgroup_matrix, which tops
// out at ~10-11 TFLOP/s on the M5 Max. The M5 GPU's neural accelerators are
// reached only through Metal 4 tensor ops (MetalPerformancePrimitives
// matmul2d): ~50 TFLOP/s fp16/bf16, ~40 for bf16 x int4 with group scales
// (benchmark/metal4_gemm_*probe.mm); flash attention ~20 against coop8's ~10
// (benchmark/metal4_attention_probe.mm). This bridge runs such a kernel between
// two Vulkan submits on the same memory (VK_EXT_metal_objects):
//   - vkop buffers are exported as MTLBuffers (VulkanBuffer::memory_range);
//   - the Metal command buffer waits on the timeline value of the last Vulkan
//     submit (its semaphore exported as an MTLSharedEvent) and signals the
//     bridge's own timeline semaphore, which the next Vulkan submit waits on
//     (benchmark/metal_interop_probe.mm: no measurable added latency).
// The kernels are compiled at run time (MTLLanguageVersion4_0); a device or OS
// without them reports !supported() and callers keep their Vulkan kernels.
#ifndef CORE_METALBRIDGE_HPP_
#define CORE_METALBRIDGE_HPP_

#include "vulkan/VulkanLib.hpp"

#include <cstdint>
#include <memory>

namespace vkop {
class VulkanDevice;
class VulkanBuffer;

namespace metal4 {

// C[M, N'] = epilogue(A[M, K] (bf16 or fp16) x dequant(B)); C the same type.
//   w8 = false: B a 4-bit payload [K, N] (eight nibbles per uint, element 0
//               low) with a per-(K group, column) scale table [K / group, N];
//               fmt 0 signed int4, 1 unsigned uint4, 2 NF4 codebook index
//               (scales fp32), 3 NVFP4 E2M1 code (scales one e4m3 byte each,
//               times the single fp32 in gscale; group 16);
//   w8 = true:  B one byte per value [K, N] row-major with fp32 column scales
//               [N]; fmt 0 int8, 1 fp8 e4m3fn, 2 fp8 e5m2;
//   dense:      B the activation's own type [K, N] row-major, no scale (s
//               may be null).
// half: fp16 activations / output (else bf16).
// bias (optional): fp32 [N], added to the scaled product (MatMul col_bias=1).
// swiglu: B's columns are interleaved gate/up four at a time and C is
// silu(g) * u, N' = N / 2 (MatMul swiglu=1); else N' = N.
struct GemmW4 {
    std::shared_ptr<VulkanBuffer> a, b, s, c, bias, gscale;
    int M = 0, N = 0, K = 0, group = 0;
    int fmt = 0;
    bool swiglu = false;
    bool w8 = false;
    bool dense = false;
    bool half = false;
};

// Y = softmax(Q·Kᵀ * scale)·V per head, no mask, not causal: bf16 Q/K/V/Y
// [heads, S, D] contiguous (a [B,H,S,D] tensor is B*H heads), or with
// seq_major the [S, heads, D] layout (batch 1), D = 64 or 128.
struct AttnBF16 {
    std::shared_ptr<VulkanBuffer> q, k, v, y;
    int heads = 0, S = 0, D = 0;
    float scale = 1.0f;
    bool seq_major = false;
};

#ifdef __APPLE__
// The bridge for this device is usable (Apple GPU, VK_EXT_metal_objects,
// Metal 4 tensor ops compiled). VKOP_METAL4=0 forces false.
bool supported(VulkanDevice *dev);
// The attention kernel compiled too (VKOP_METAL4_ATTN=0 forces false).
bool attention_supported(VulkanDevice *dev);
bool attention_eligible(VulkanDevice *dev, int heads, int S, int D);
// Same contract as gemm_w4.
void attention(VulkanDevice *dev, const AttnBF16 &a, VkSemaphore after_sem,
               uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val);
// Shapes the 4-bit GEMM takes (N % 64, K % 64, K % group == 0, even group).
bool gemm_w4_eligible(int M, int N, int K, int group);
// The int8 form: N % 64, K % 64.
bool gemm_w8_eligible(int M, int N, int K);
// The dense fp16/bf16 form: N % 64, K % 64.
bool gemm_dense_eligible(int M, int N, int K);
// Encodes and commits the GEMM on the bridge's Metal queue, ordered after
// `after_sem` reaching `after_val` (VK_NULL_HANDLE: no wait). Returns the
// timeline semaphore / value its completion signals, for the next Vulkan
// submit to wait on.
void gemm_w4(VulkanDevice *dev, const GemmW4 &g, VkSemaphore after_sem,
             uint64_t after_val, VkSemaphore *done_sem, uint64_t *done_val);
#else
inline bool supported(VulkanDevice *) { return false; }
inline bool gemm_w4_eligible(int, int, int, int) { return false; }
inline bool gemm_w8_eligible(int, int, int) { return false; }
inline bool gemm_dense_eligible(int, int, int) { return false; }
inline void gemm_w4(VulkanDevice *, const GemmW4 &, VkSemaphore, uint64_t,
                    VkSemaphore *, uint64_t *) {}
inline bool attention_supported(VulkanDevice *) { return false; }
inline bool attention_eligible(VulkanDevice *, int, int, int) { return false; }
inline void attention(VulkanDevice *, const AttnBF16 &, VkSemaphore, uint64_t,
                      VkSemaphore *, uint64_t *) {}
#endif

} // namespace metal4
} // namespace vkop

#endif // CORE_METALBRIDGE_HPP_
