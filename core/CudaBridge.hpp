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
class VulkanBuffer;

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
//   * NVFP4 weight (E2M1 nibbles): the contract [A_fp16, B_nibble,
//     block_scale, global_scale]. Two scale levels: one fp32 for the whole
//     tensor, and one e4m3 byte per (16-value K block, column) in a [K/16][N]
//     table. B is two nibbles per byte along N (ONNX FLOAT4E2M1 order) and is
//     dequantized to fp16 during staging with BOTH scales applied -- unlike
//     the per-column byte scale, a block scale varies with K, so it cannot
//     wait for the epilogue.
//   * int4 / uint4 / nf4 (plain 4-bit): the contract [A_fp16, B_nibble,
//     scale(n_groups*N)]. Same packed-nibble staging as NVFP4, but one fp32
//     scale per (K group, column) and a plain decode -- signed [-8,7], unsigned
//     [0,15], or the 16-value NF4 codebook. group % 32 == 0 keeps one BK=32
//     stage inside a single group.
//
// The operand addresses are VkDeviceAddress values (BDA). vkop's tensors are
// addressable whenever the device enabled BDA, which is the same condition the
// Vulkan BDA kernels already require.
enum class GemmDType { kF16, kBF16, kS8, kE4M3, kE5M2, kNvfp4, kInt4, kUint4, kNf4,
                       kS8xS8 };

struct GemmF16 {
    VkDeviceAddress a = 0, b = 0, c = 0;
    VkDeviceAddress ws = 0;  // [ks, M, N] fp32 partials; unused when ks == 1
    // Per-output-column dequant scale (fp32[N]) for the byte dtypes, the
    // [K/16][N] e4m3 block-scale table for NVFP4, or the [K/group][N] fp32
    // table for int4/uint4/nf4. The 16-bit dtypes ignore it (may be 0).
    VkDeviceAddress scale = 0;
    // The per-tensor fp32 factor NVFP4's block scales ride on (one float).
    // Read only by kNvfp4; other dtypes ignore it (may be 0).
    VkDeviceAddress gscale = 0;
    int M = 0, N = 0, K = 0;
    int ks = 1;
    // K group of the scale table: 16 for NVFP4's e4m3 blocks, the weight's
    // group (e.g. 64) for int4/uint4/nf4. Unused by the 16-bit and byte dtypes.
    int group = 0;
    // The per-tensor ACTIVATION scale of an int8 x int8 node (the converter's
    // `a_scale` attribute). Read only by kS8xS8, where the epilogue multiplies
    // acc * scale[n] * a_scale; every other dtype ignores it. One fp32 by
    // value, so the launcher needs no device buffer for it.
    float a_scale = 1.0f;
    // L2 band width in N tiles for the workgroup schedule, 0 = plain
    // row-major. Set it only when the WEIGHT (B, K*N*2 bytes) does not fit the
    // device's L2 -- that is the only regime where it measured ahead (b3 /
    // RTX 4000 Ada, 48 MB L2, cp.async GEMM, warm, interleaved):
    //     B fits:      4096x4096x4096 61.8 -> 59.6,  8192x2048x4096 62.0 -> 62.1
    //     B does not:  1024x16384x4096 39.1 -> 61.0, 512x32768x2048 36.9 -> 55.6
    // 2-8 all measured within a few percent of each other; 2 is the default
    // pick because it also behaves at small gridN.
    int l2swiz = 0;
    GemmDType dtype = GemmDType::kF16;
    // The activation and output element type of a QUANTIZED-WEIGHT arm
    // (kS8/kE4M3/kE5M2/kNvfp4/kInt4/kUint4/kNf4) is bf16 instead of fp16.
    // The dense 16-bit dtypes carry the choice in `dtype` itself (kF16 vs
    // kBF16) and must leave this false. The weight is unaffected -- a quantized
    // weight has no element type; this only picks the mma mnemonic and the
    // rounding used when the dequantized weight is packed into the shared tile
    // (see the kernel's mma_e<E> / f2e16<E>). Meaningless for kS8xS8, whose
    // operands are both int8 and which writes fp16.
    bool act_bf16 = false;
    // B is [N][K] (a MatMul with transB=1, which is how a checkpoint stores a
    // Linear weight). Only the dense 16-bit dtypes have this sibling: the
    // shared tile becomes [BN][BK] -- already column-major for mma.m16n8k16 --
    // so the B fragment drops its ldmatrix .trans. Measured on b3 at the
    // shipped band 16 against the [K][N] arm of the same kernel: 0.96-1.02x on
    // every shape whose weight fits L2, 1.22x slower on one that does not
    // (512x32768, 128 MB: the [N][K] walk issues 64 B per row instead of
    // 256 B). The byte / nibble / NVFP4 arms have no [N][K] staging.
    bool trans_b = false;
    // The VulkanBuffer each address came from, for the libcuda fallback: it
    // needs the buffer to export a dmabuf fd (the raw address is enough for
    // the NVX/NV route). Null on that route; set by the caller when it may
    // take the fallback. A view forwards to its root allocation.
    VulkanBuffer *a_buf = nullptr, *b_buf = nullptr, *c_buf = nullptr;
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
//
// A dense fp16/bf16, ks == 1 shape may instead take the TMA kernel
// (gemm_tma.cu), on an NVX device and only when VKOP_CUDA_TMA is set and the
// build embedded an sm_90+ blob. It encodes two CUtensorMaps via libcuda
// (dlopen'd lazily) and falls back to the cp.async kernel if anything is
// missing; the shared tile is SWIZZLE_NONE. Bit-exact on Thor, ~2x slower than
// cp.async at this identity single-stage layout (see the cuda_launch README).
void gemm_f16(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd);

// The libcuda fallback (last resort). When VKOP_CUDA_FALLBACK is set, the
// GEMM can run on a real libcuda context instead of the NVX/NV in-command-
// buffer launch: the operands' dmabuf fds are imported into CUDA (zero-copy),
// the SAME cp.async PTX is JIT'd by libcuda, and the kernel launches on a
// dedicated CUDA stream. That stream has the full sharedMemPerBlockOptin
// (228 KiB on Thor, against NVX's 49152 cap) and can run tcgen05 from a cubin
// -- the two things the in-command-buffer path cannot. The work is ordered
// against the surrounding Vulkan dispatches through VulkanCommandBuffer's
// foreign-queue hook (a timeline-semaphore handoff, the Metal bridge's
// mechanism), so the caller records it like any other route.
//
// Measured on Thor, warm (min of 20 launches), the imported operands cost
// nothing: 4096^3 runs 8.8 ms on dmabuf-imported memory against 9.3 ms on
// cudaMalloc (2048^3 and 1024^3 identical), bit-exact -- the same kernel at the
// same speed as the NVX route. It is NOT a speed win over NVX for cp.async, and
// STAGES=3 vs STAGES=4 measure the same, so the deeper pipeline is not the
// point here. The gate is that it serializes: the CUDA launch host-completes
// inside the round (see the foreign-queue hook below), so it costs a host wait
// and a segment split the in-buffer NVX route does not. What it uniquely buys
// is a real CUDA stream -- full sharedMemPerBlockOptin (228 KiB) and tcgen05
// from a cubin -- which the in-command-buffer path cannot reach. Returns false
// (caller keeps the NVX route) when the fallback is not requested, not
// available, or the shape/dtype is unsupported. `stages` must be 3, the depth
// the embedded PTX carries.
bool gemm_f16_fallback(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd,
                       int stages);
bool fallback_available(VulkanDevice *dev);
#else
inline bool supported(VulkanDevice *) { return false; }
inline bool gemm_f16_eligible(int, int, int, int) { return false; }
inline void gemm_f16(VulkanDevice *, const GemmF16 &, VkCommandBuffer) {}
inline bool gemm_f16_fallback(VulkanDevice *, const GemmF16 &, VkCommandBuffer,
                              int) { return false; }
inline bool fallback_available(VulkanDevice *) { return false; }
#endif

} // namespace cuda
} // namespace vkop

#endif // CORE_CUDABRIDGE_HPP_
