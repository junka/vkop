// Copyright 2026 @junka
// CUDA kernels inside a vkop Vulkan graph (VK_NV_cuda_kernel_launch).
//
// Vulkan's cooperative-matrix path cannot express an asynchronous
// global->shared pipeline: coopMatLoad is a synchronous gather, so a Vulkan
// GEMM stalls on its own weight loads and tops out well under the tensor-core
// ceiling (measured ~40 TF/s fp16 on Ada against cuBLAS 96). A CUDA kernel
// using cp.async pipelines the loads under the MMA instead, and
// VK_NV_cuda_kernel_launch runs such a kernel *inside* a Vulkan command
// buffer -- vkCreateCudaModuleNV takes PTX, vkCreateCudaFunctionNV names the
// entry, vkCmdCudaLaunchKernelNV records the launch. The kernel reads and
// writes the same VkBuffers the graph's other dispatches touch, through their
// device addresses, so nothing is copied across an API boundary.
//
// Unlike core/MetalBridge (a separate Metal queue, chained by timeline
// semaphores), the CUDA launch records into the *same* VkCommandBuffer the op
// is already recording into: no foreign queue, no semaphore handoff. The door
// that matters is that the driver accepts the extension at all -- verified on
// b3 (RTX 4000 Ada, driver 620.73.04) only when VkDevice was created with at
// least one queue (see tools/probes/cuda_launch/README.md for the whole story).
//
// This file is the GEMM half only. The PTX comes from
// tools/probes/cuda_launch/kernels/gemm_f16_swz.cu, compiled at build time by
// nvcc and embedded (VKOP_CUDA_GEMM_PTX_H, generated); a device without the
// extension, or a build without nvcc, reports !supported() and callers keep
// their Vulkan kernels.
#ifndef CORE_CUDABRIDGE_HPP_
#define CORE_CUDABRIDGE_HPP_

#include <vulkan/vulkan.h>

#include <cstdint>

namespace vkop {
class VulkanDevice;

namespace cuda {

// C[M, N] = A[M, K] * B[K, N], 16-bit in, fp32 accumulate, 16-bit out,
// row-major (transB == false). Split-K: the K axis is cut into `ks` slices,
// each slice's block writes an fp32 partial into `ws` ([ks, M, N]), and a
// second kernel sums the slices into C. ks == 1 skips the partials entirely
// (the main kernel writes C directly).
//
// Two operand families:
//   * 16-bit (fp16, bf16): the dense [A, B] pair. The two dtypes are
//     byte-identical tiles -- the mma shape is m16n8k16 either way, the
//     fragments, the swizzle and every address are the same, and the operand
//     width is 2 bytes -- so only the mma mnemonic (f16 vs bf16) and the
//     output conversion differ, and one kernel body serves both. This mirrors
//     the device: b3's coopmat table offers fp16 and bf16 at the same 16x16x16
//     geometry.
//   * byte weight (int8 / fp8-e4m3 / fp8-e5m2): the op's quantized-weight
//     contract [A_fp16, B_byte, scale(N)] -- a per-output-column dequant
//     scale, NOT a dense 8-bit activation. The byte is dequantized to fp16
//     during staging and the scale folds into the epilogue, so the MMA is
//     still plain fp16 (m16n8k16). This is deliberately NOT the 8-bit mma
//     (m16n8k32), which would need both operands 8-bit and a [N][K] B tile.
//
// The operand addresses are VkDeviceAddress values (BDA). vkop's tensors are
// addressable whenever the device enabled BDA, which is the same condition the
// Vulkan BDA kernels already require.
enum class GemmDType { kF16, kBF16, kS8, kE4M3, kE5M2 };

struct GemmF16 {
    VkDeviceAddress a = 0, b = 0, c = 0;
    VkDeviceAddress ws = 0;  // [ks, M, N] fp32 partials; unused when ks == 1
    // Per-output-column dequant scale (fp32[N]). Read only by the byte dtypes;
    // the 16-bit dtypes ignore it (may be 0).
    VkDeviceAddress scale = 0;
    int M = 0, N = 0, K = 0;
    int ks = 1;
    GemmDType dtype = GemmDType::kF16;
};

#if defined(VKOP_CUDA_BRIDGE)
// The bridge is usable: this build embedded the PTX and this device exposes
// one of the two extensions that load a CUDA module -- VK_NV_cuda_kernel_launch
// (Ada-class x86) or VK_NVX_binary_import (Tegra/Thor, which has only the
// older one). VKOP_CUDA=0 forces false.
bool supported(VulkanDevice *dev);

// Shapes the fp16 swizzled GEMM takes. Both tiles are 128x128 and the K stage
// is 32, so M % 128, N % 128, K % 32, and the split-K cut (K/32) % ks == 0.
// ks in [1, 8]. The kernel is a prefill shape: it wants enough rows that the
// (N/128)*(M/128)*ks grid fills the machine (see the split-K rule below).
bool gemm_f16_eligible(int M, int N, int K, int ks);

// Records the launch(es) on `cmd`. `cmd` must already be recording (the op's
// current command buffer); the caller orders it against the surrounding
// dispatches. No host work beyond the vkCmdCudaLaunchKernelNV calls: the
// module/function are created once per device and cached.
void gemm_f16(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd);
#else
inline bool supported(VulkanDevice *) { return false; }
inline bool gemm_f16_eligible(int, int, int, int) { return false; }
inline void gemm_f16(VulkanDevice *, const GemmF16 &, VkCommandBuffer) {}
#endif

} // namespace cuda
} // namespace vkop

#endif // CORE_CUDABRIDGE_HPP_
