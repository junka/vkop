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
#include <memory>

namespace vkop {
class VulkanDevice;
class VulkanBuffer;

namespace cuda {

// C[M, N] = A[M, K] * B[K, N], 16-bit in, fp32 accumulate, 16-bit out,
// row-major (transB == false). Split-K is a SINGLE launch: the K axis is cut
// into `ks` slices (uneven allowed -- the first (K/32)%ks slices take one extra
// K tile); the slices of one output tile serialize in the epilogue on a per-tile
// uint32 counter in `ws`. The dense 16-bit arm has split z wait for z-1, add
// its fp32 sum onto the fp16/bf16 tile already in C, store it back and bump
// the counter; the last split resets it to 0 (this matches cuBLAS's 128x128
// split-K SASS). The quantized arms accumulate on a fp32 [M][N] plane after
// the counter prefix instead (their partials are large and cancel, so fp16
// read-add loses 2-10% relative error; see gemm_f16_ws_bytes). Both remove the
// old second reduce launch (which also relied on vkCmdPipelineBarrier ordering
// two CUDA launches, something the driver does not do). ks == 1 skips all of it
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
                       kS8xS8, kE4M3xE4M3, kE5M2xE5M2 };

struct GemmF16 {
    VkDeviceAddress a = 0, b = 0, c = 0;
    // In-kernel split-K workspace: one uint32 counter per output tile
    // (layout = blockIdx.y * gridDim.x + blockIdx.x, i.e.
    // ceil(M/128) * (N/128) words), optionally followed by a fp32 [M][N]
    // accumulation plane for the quantized arms (see gemm_f16_ws_bytes). It
    // must be ZERO before the first launch and is only read/written when
    // ks > 1; the last split of each tile resets its counter to 0, so a buffer
    // zeroed once at allocation stays valid across replays and further
    // launches. Unused (may be 0) when ks == 1.
    VkDeviceAddress ws = 0;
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
    // The per-tensor ACTIVATION scale of an int8 x int8 (kS8xS8) or
    // fp8 x fp8 (kE4M3xE4M3 / kE5M2xE5M2) node (the converter's `a_scale`
    // attribute). The epilogue multiplies acc * scale[n] * a_scale; every
    // other dtype ignores it. One fp32 by value, so the launcher needs no
    // device buffer for it.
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
    // (see the kernel's mma_e<E> / f2e16<E>). Meaningless for kS8xS8 and the
    // fp8 x fp8 pair, whose operands are both bytes and which write fp16.
    bool act_bf16 = false;
    // B is [N][K] (a MatMul with transB=1, which is how a checkpoint stores a
    // Linear weight). The dense 16-bit dtypes and the fp8 x fp8 pair have
    // this sibling ([K][N] is the converted fp8a8 layout, [N][K] the raw
    // checkpoint one): the
    // shared tile becomes [BN][BK] -- already column-major for mma.m16n8k16 --
    // so the B fragment drops its ldmatrix .trans. Measured on b3 at the
    // shipped band 16 against the [K][N] arm of the same kernel: 0.96-1.02x on
    // every shape whose weight fits L2, 1.22x slower on one that does not
    // (512x32768, 128 MB: the [N][K] walk issues 64 B per row instead of
    // 256 B). The byte / nibble / NVFP4 arms have no [N][K] staging.
    bool trans_b = false;
    // SwiGLU gate/up epilogue: B's 2*N columns are gate/up octets g0..g3
    // u0..u3 (the converter's MatMul swiglu=1 layout) and C is the folded
    // [M][N/2] result with silu(g)*u applied in the store. Only the group
    // nibble formats (int4/uint4/nf4) have a swiglu entry; the launch N stays
    // the pre-fold width and the grid walks N/128 tiles.
    bool swiglu = false;
    // fp8 x fp8 with a bf16 activation/output and per-ROW activation scales
    // (--matmul-quant fp8row448): A is the bf16 activation (a_buf), quantized
    // on the fallback stream into `a_fp8` with the row scales in `row_scale`;
    // B is the per-column-scaled fp8 weight (b_buf, scale); C is the bf16
    // output (c_buf). dtype is kE4M3xE4M3, act_bf16 is false (the kernel
    // selects the bf16 entry by name), trans_b is false ([K][N] only).
    bool fp8_row = false;
    // Device addresses of the row-quant scratch: a_fp8 (E4M3 bytes [M][K]) and
    // row_scale (fp32[M]). Unused unless fp8_row.
    VkDeviceAddress a_fp8 = 0, row_scale = 0;
    // The VulkanBuffer each address came from, for the libcuda fallback: it
    // needs the buffer to export a dmabuf fd (the raw address is enough for
    // the NVX/NV route). Null on that route; set by the caller when it may
    // take the fallback. A view forwards to its root allocation.
    //
    // shared_ptr, not a raw pointer: the async handoff keeps the buffers alive
    // until the CUDA stream's completion event fires (the activation pool may
    // otherwise hand a released buffer to a later level of the same round).
    std::shared_ptr<VulkanBuffer> a_buf, b_buf, c_buf;
    // The scale and row-quant scratch buffers, kept alive across the async
    // handoff the same way (fp8_row only).
    std::shared_ptr<VulkanBuffer> scale_buf, a_fp8_buf, row_scale_buf, ws_buf;
};

// ---- pure-logic gates ------------------------------------------------------
// These live OUTSIDE the VKOP_CUDA_BRIDGE switch below because they are plain
// arithmetic: no device, no libcuda, no cubin. Keeping one definition means the
// tests can pin them in either build, and the host gate can never drift from a
// stub copy.

// Shapes the tcgen05 kernel takes: a 256x256 output tile with a 64-deep K
// stage, so M and N must be multiples of 256 and K of 64. ks is always 1 (the
// kernel is a persistent 2-SM cluster and does not split K). There is no tail
// path -- the epilogue writes whole tiles and the persistent cluster assignment
// assumes an exact tile grid. Narrower than the cp.async arms by construction
// (the tile is 4x the area), so a shape that misses these falls back to
// gemm_f16 unchanged.
inline bool gemm_tcgen05_eligible(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0)
        return false;
    return M % 256 == 0 && N % 256 == 0 && K % 64 == 0;
}

// The kernel's `l2swiz` argument selects the persistent tile raster (see
// tile_xy in the kernel):
//   < 0        N-band of width -l2swiz (adjacent N columns swept over all M,
//              serpentine between bands; the last band may be narrow).
//   >= 1000    M-band of height l2swiz - 1000 (adjacent M rows swept over all
//              N; last band may be narrow).
//   0          plain row-major.
//   0 < G < 1000  legacy GxG square group (kept for compatibility; the kernel
//              ignores it unless it divides both tile extents).
// Bands never fall back -- they accept any tile grid -- which is why a
// rectangular or non-divisible shape gets real L2 reuse instead of row-major.
//
// Model: a row-major wavefront of NCL clusters touches 1+NCL A/B slabs of
// 256*K*2 bytes; a band of W holds the working set to ~(1+W) slabs. Thor has
// 16 MiB of L2, so the width comes from the slab budget:
//   K <= 4096 (slab <= 2 MiB): W = 4 (5 slabs = 10 MiB)
//   K >  4096 (slab >= 4 MiB): W = 3 (4 slabs = 16 MiB)
// Orientation and special cases, measured on Thor 2026-12-18 (v27 band raster,
// in-process interleaved with cuBLAS, 6 clusters):
//   - small square grids (gM==gN, T<=64, K<=4096): row-major already fits
//     (2048^3 G=0 127.5 vs -4 125.4; 2048^2x4096 G=0 117.2 vs -4 112); 0.
//   - square, K<=4096: N-band (4096^3 -4 134.7; 4096^2x2048 -4 131.6 vs 0 124).
//   - square, K>4096: M-band (8192^3 1003 100.1 vs -3 63.3; 6144^3 1003 123.6
//     vs -3 106.6; 4096^2x8192 1003 104.8 vs -3 95.6). The two [M][K] and
//     [N][K] operand maps are symmetric, so this is an empirical preference.
//   - wide grid (gN>gM): M-band when the M extent is small (gM<=8) or the grid
//     is very wide (gN>=2*gM) -- sweeping whole M rows keeps the small A side
//     resident (1024x4096x4096 1004 127.6; 2048x4096 1004 127.6; 4096x12288x2048
//     1004 132.2; 1024x8192x2048 1004 128.6; 512x2048 1004 109.6). Else N-band
//     (2560x3072x4096 -4 130.4 vs 1003 121.2).
//   - tall grid (gM>gN): N-band (4096x1024x4096 -4 132.2; 4096x2048x4096 -4
//     125.4 vs 0 118.7; 4096x512x4096 -2 105.2).
// A band is selected only for grids with at least 2 tiles; a 1x1 grid returns 0.
inline int tcgen05_l2_swizzle(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0)
        return 0;
    const int gM = M / 256, gN = N / 256;
    const int ntiles = gM * gN;
    if (ntiles <= 1)
        return 0;
    const long slab = 256L * (long)K * 2;
    const int W = slab <= 2097152L ? 4 : 3;
    if (gM == gN) {
        if (ntiles <= 64 && slab <= 2097152L)
            return 0; // small square grid: row-major already fits L2
        if (slab > 2097152L)
            return 1000 + (W < gM ? W : gM); // deep K: M-band
        return -(W < gN ? W : gN);           // N-band
    }
    if (gN > gM) {
        if (gM <= 8 || gN >= 2 * gM)
            return 1000 + (W < gM ? W : gM); // M-band
        return -(W < gN ? W : gN);           // N-band
    }
    return -(W < gN ? W : gN); // tall grid: N-band
}

// ---- sm_90a TMA + wgmma route (Hopper) ------------------------------------
// Shapes the wgmma kernel takes: persistent tiles 64x64, 64x128 or 128x128
// with a 64-deep K stage. TMA clamps the tensor maps at the exact M/N/K bounds
// (OOB loads fill zero, OOB stores are dropped), so the kernel has no tail path
// and only the row strides have to satisfy TMA's 16-byte alignment:
//   K % 8 == 0  (A [M][K] stride K*2, and B [N][K] when transB=1)
//   N % 8 == 0  (B [K][N] stride N*2, and D [M][N] stride N*2)
// M has no constraint (validated 1/3/9/17/129 rows: TMA boxes beyond M are
// clamped on both the loads and the stores).
inline bool gemm_wgmma_eligible(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0)
        return false;
    return (N % 8) == 0 && (K % 8) == 0;
}

// Tile choice: a small wave-cost model fitted on H20 over 46 shapes
// (M=64..4096, N=1024..151936, K=2048..6144; 3 probe tiles benchmarked each).
// The persistent kernel caps its grid at 78 * occ blocks (3/2/1 CTAs/SM), so
// each tile's cost is dominated by the number of waves ceil(ntiles / cap),
// the active CTAs per SM in the tail wave, and a per-tile epilogue term; the
// model reproduces 42/47 measured winners at 2.4% mean error (the current
// regression rule lost 267% over the same set, e.g. 64x18944 tile64 54.6 vs
// 64x128 42.9 us and 4096^3 tile128 1061 vs tile64 1002 us).
//   tile 0  64x64    occ 3 CTAs/SM (234 blocks): full-wave rate 1.78 TF/s/SM,
//                    tail-wave rate 1.24 (single-CTA) / 1.78 (2-CTA). Best
//                    when its extra waves are nearly empty, and on large M
//                    with moderate N (4096^3 137.2 TF/s vs 129.6 for 128x128).
//   tile 1  64x128   occ 2 CTAs/SM (156 blocks): 1.54 (1-CTA) / 1.76 TF/s/SM.
//                    Wins narrow waves with wide N (64x15104 42.8 vs 51.1 us;
//                    M=128..384 N=151936).
//   tile 2  128x128  occ 1 CTA/SM (78 blocks): 1.77 TF/s/SM. Wins large M with
//                    wide N (4096x151936 18.7 vs 20.5 ms; 1024x151936 4.68 vs
//                    5.11 ms).
// The rates and grid cap are per SM (fitted on the 78-SM H20); pass the
// device's SM count so the wave model scales to other Hopper parts.
inline int gemm_wgmma_tile(int M, int N, int K, int sm = 78) {
    if (M <= 0 || N <= 0)
        return 0;
    static const int kBM[3] = {64, 64, 128};
    static const int kBN[3] = {64, 128, 128};
    static const int kOcc[3] = {3, 2, 1};
    // Per-CTA rate at c active CTAs per SM (TF/s); entries past occ unused.
    static const double kRate[3][3] = {
        {1.23961, 1.78097, 1.78961}, {1.54481, 1.75905, 0.0}, {1.77443, 0, 0}};
    // Per-tile epilogue overhead (us) and fixed launch/latency term (us).
    static const double kEpi[3] = {0.62359, 0.55650, 0.74897};
    const double kLat = 2.39085;
    const int sms = sm > 0 ? sm : 78;
    // Iterate from the largest tile down and keep only strict improvements:
    // exact/near model ties (64x151936, 64x65536) then go to the larger
    // tile, which measured faster on the wide-N tie (309 vs 316 us).
    int best = 2;
    double best_us = 0.0;
    bool have = false;
    for (int ti = 2; ti >= 0; --ti) {
        const int bm = kBM[ti], bn = kBN[ti], occ = kOcc[ti];
        const long long gM = (M + bm - 1) / bm;
        const long long gN = (N + bn - 1) / bn;
        const long long nt = gM * gN;
        const long long cap = (long long)sms * occ;
        const long long nb = nt < cap ? nt : cap;
        const long long q = nt / nb, r = nt % nb;
        const int cb = (int)((nb + sms - 1) / sms);
        const int e = r > 0 ? (int)((r + sms - 1) / sms) : 0;
        if (e > cb)
            continue;
        const double wt = 2.0 * bm * bn * (double)K * 1e-12; // TFLOP
        double us = kLat + kEpi[ti] * (double)(q * cb + e);
        if (q > 0)
            us += (double)(q * cb) * wt * 1e6 / kRate[ti][cb - 1];
        if (e > 0)
            us += (double)e * wt * 1e6 / kRate[ti][e - 1];
        if (!have || us < best_us * (1.0 - 1e-4)) {
            have = true;
            best_us = us;
            best = ti;
        }
    }
    return best;
}

// Dynamic shared bytes of each tile (must match gemm_wgmma.cu's kSmemFor):
//   3 stages * (BM*64 + BN*64) * 2  +  WG * (BN/64) * 64*64*2  +  4096 slack.
inline int gemm_wgmma_smem(int tile) {
    if (tile == 2)
        return 3 * (128 * 64 + 128 * 64) * 2 + 2 * 2 * 64 * 64 * 2 + 4096;
    if (tile == 1)
        return 3 * (64 * 64 + 128 * 64) * 2 + 1 * 2 * 64 * 64 * 2 + 4096;
    return 3 * (64 * 64 + 64 * 64) * 2 + 1 * 1 * 64 * 64 * 2 + 4096;
}

// Launch geometry of a tile: threads and block cap for `sm` SMs (occupancy
// measured on H20: 3/2/1 CTAs per SM for 64x64 / 64x128 / 128x128). The
// persistent kernel loops over tiles, so the grid is min(ntiles, cap).
inline int gemm_wgmma_threads(int tile) {
    return (tile == 2 ? 2 : 1) * 128 + 32;
}
inline int gemm_wgmma_grid(int M, int N, int K, int sm) {
    const int tile = gemm_wgmma_tile(M, N, K, sm);
    const int bm = tile == 2 ? 128 : 64;
    const int bn = tile == 0 ? 64 : 128;
    const int ntiles = ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
    const int occ = tile == 2 ? 1 : (tile == 1 ? 2 : 3);
    const int cap = (sm > 0 ? sm : 78) * occ;
    return ntiles < cap ? ntiles : cap;
}

// ---- small-M transposed tiles (gemm_wgmma_small below) --------------------
// On H20 the main 64-row wgmma tiles pad M=9..32 by 2-7x and stream B from
// HBM at 30-70 TF/s. The small-M route instead computes C^T = B^T A^T with
// wgmma m64n{MP}k16: the 64-ROW dimension is the N tile (B is the wgmma A
// operand) and MP (8, 16 or 32) is the M tile. That reads B once per 64 N
// columns with no M padding: M=16 N=12288 K=2048 18.1 vs 32.9 us (main
// 64x64), M=16 N=151936 K=2048 192 vs 324 us. KS>1 accumulates each split's
// fp32 accumulators into an fp32 plane with atomicAdd and a reduce kernel
// writes the 16-bit C and zeroes the plane (no serial counter chain; measured
// 16x1024x2048 KS=4 7.6 us vs 11.9 us serial; cuBLAS 5.7 us).
//
// Shape rule fitted on H20 sweeps (M=9..64, N=1024..151936, K=2048..6144):
//   * M <= 32: the transposed tile wins every measured shape (incl. narrow N
//     and wide lm_head).
//   * M 33..64: only narrow N (<=2048) with K >= 2048 measured ahead
//     (48x1024x2048 9.8 vs 15.8; 64x2048x6144 22.7 vs 41.8 us); wide N stays
//     on the main tiles (64x4064x2048 main 15.3 vs trans 15.3; N=8192 main
//     wins).
inline bool gemm_wgmma_small(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0)
        return false;
    if (M > 64)
        return false;
    if (M <= 32)
        return true;
    return N <= 2048 && K >= 2048;
}

// MP (the wgmma n dimension = the M tile): 8 for M<=8, 16 for M<=16, else 32.
inline int gemm_wgmma_small_mp(int M) {
    if (M <= 8)
        return 8;
    if (M <= 16)
        return 16;
    return 32;
}

// K splits of a small-M shape, fitted on the atomic-plane sweep (per shape
// best of KS 1/2/4/8; see the measured table in the kernel comments):
//   N >= 8192                       ks=1 (grid already fills the SMs)
//   N  4096                         ks=4 (16x4096x4096 13.3 vs 21.8)
//   N <= 2048, K >= 6144, M > 32    ks=4 (48x2048x6144 22.0 vs 24.1)
//   N <= 2048 otherwise             ks=8 (16x1024x2048 6.6 vs 12.1;
//                                     16x2048x6144 11.0 vs 31.1)
// Clamped to >= 4 K stages (BK=64) per split and <= 8.
inline int gemm_wgmma_small_ks(int M, int N, int K) {
    int ks;
    if (N >= 8192)
        ks = 1;
    else if (N >= 4096)
        ks = 4;
    else if (K >= 6144 && M > 32)
        ks = 4;
    else
        ks = 8;
    const int chunks = (K + 63) / 64;
    if (ks > chunks / 4)
        ks = chunks / 4;
    if (ks < 1)
        ks = 1;
    if (ks > 8)
        ks = 8;
    return ks;
}

// Dynamic shared bytes of the small-M kernel (gemm_wgmma.cu wgmma_small_body
// kSmemFor): 4 stages * (64*64 + MP*64) * 2 + epilogue MP*64*2 + 1 KiB slack.
inline int gemm_wgmma_small_smem(int mp) {
    return 4 * (64 * 64 + mp * 64) * 2 + mp * 64 * 2 + 1024;
}

// CTAs/SM of the small-M kernel measured on H20 (smem 44.0/44.0/54.3 KiB for
// MP 8/16/32 -> 5/5/4).
inline int gemm_wgmma_small_occ(int mp) { return mp <= 16 ? 5 : 4; }

// Output tiles (64 N columns x MP M rows) of a small-M shape.
inline int gemm_wgmma_small_tiles(int M, int N, int mp) {
    return ((N + 63) / 64) * ((M + mp - 1) / mp);
}

// Cluster count for the tcgen05 launch. One cluster is a 2-SM pair, so
// nsm/2 is the ceiling (7 on Thor's 14 SMs). The persistent kernel walks its
// tiles round-robin over `nclusters`, so the count is both an occupancy and an
// L2/power knob. Measured on Thor 2026-12-18 with the band raster, in-process
// interleaved 6 vs 7 clusters (median TF/s):
//   6 wins: 4096^3 133.1 vs 124.8; 2048^3 126.6 vs 115.5; 8192^3 120.1 vs 91.8;
//     4096^2x2048 128.7 vs 123.5; 1024x1024x4096 107.8 vs 91.5; 512x2048x4096
//     107.1 vs 92.0; 768x1024x2048 91.8 vs 82.2; 1024^3 71.2 vs 62.7;
//     4096x12288x2048 131.9 vs 126.6; 1024x4096x4096 126.4 vs 120.7.
//   7 wins: a very narrow N (gN <= 2: 1792x512x4096 104.3 vs 94.6;
//     1792x512x2048 87.1 vs 80.9) or a very wide grid gN >= 8*gM where the
//     kernel is B-streaming bound (1024x8192x2048: 120.5 vs 108.8;
//     512x4096x4096: 105.3 vs 100.7). (3584x1024x4096 is the one measured shape
//     that still prefers 7 -- 116 vs 110 -- by a narrower margin.)
// Why 6 generally: 12 active SMs keep a higher clock and a smaller L2 working
// set than 14. 8192^3 also rules out the old K>=8192 "hold two clusters back"
// heuristic (5 clusters: 99.6 TF/s vs 6: 120.1).
inline int tcgen05_clusters_for(int M, int N, int K, int max_clusters) {
    (void)K;
    if (max_clusters <= 1)
        return max_clusters;
    const int gM = M / 256, gN = N / 256;
    if (gM <= 0 || gN <= 0)
        return max_clusters;
    const int T = gM * gN;
    // Don't launch more clusters than there are tiles.
    int ncl = T < max_clusters ? T : max_clusters;
    if (max_clusters == 7 && ncl == 7 && gN > 2 && gN < 8 * gM)
        ncl = 6;
    return ncl;
}

// ---- decode attention (q_len == 1 over a KV cache) ----
// One query row over a long history is a GEMV: the cost is streaming K and V,
// and the Vulkan row kernel that serves it spends that budget badly (50-91
// GB/s against a 294 GB/s cold-cache ceiling on b3). This kernel serves the
// whole GQA group of a KV head from one workgroup -- K and V are read once, not
// once per query head -- and reaches 90-98% of the ceiling.
//
// The kernel is compiled for ONE GQA group size (VKOP_CUDA_ATTN_REP, default 2)
// and D == 128; attn_decode_eligible() is the host-side gate and must agree with
// it. Splitting the history into `splits` slices fills the device at large L;
// each slice leaves an (acc, m, l) partial that vkop_attn_combine_f16 folds.
struct AttnDecodeF16 {
    VkDeviceAddress q = 0;     // [Hq, 1, D] fp16
    VkDeviceAddress k = 0;     // [Hkv, L, D] fp16, head pitch hpitch
    VkDeviceAddress v = 0;     // [Hkv, L, D] fp16, head pitch hpitch
    VkDeviceAddress out = 0;   // [Hq*qrows, D] fp16 (splits == 1) or fp32
    VkDeviceAddress part = 0;  // [splits, Hq*qrows, D+2] fp32 when splits > 1
    // Split-K is a SINGLE launch: each split writes its partial and bumps the
    // per-(hq, qrow) uint32 counter in `cnt` (zeroed once at allocation; the
    // last split resets it to 0 and folds the partials into `out`). `cnt` is
    // required when splits > 1 (Hq*qrows words).
    // Additive mask [1,1,1,L] fp16 with one query row (0 = none). The exporter
    // always supplies one, and on a single row it is a per-history-position
    // addend -- the kernel applies it after the QK scale, like the Vulkan one.
    VkDeviceAddress mask = 0;
    int Hq = 0, Hkv = 0, L = 0, D = 0;
    // Elements between consecutive K/V heads. The real cache is ONE buffer
    // [1,2,Hkv,max_kv,D] with `present` aliased onto `past`, so the pitch is the
    // CAPACITY (max_kv*D) while L is only the live row count. Passing L*D here
    // reads the wrong rows and is silently wrong, so the caller takes it from
    // the same `src_stride` the Vulkan kernel addresses with.
    int hpitch = 0;
    // This round's fresh K/V rows [Hkv, S, D] and the cache row they append
    // at. The Vulkan dispatch this route replaces also carried the cache
    // append; leaving it out would let the cache keep the prefill's values.
    VkDeviceAddress knew = 0, vnew = 0;
    int S = 0, kv_past = 0;
    // Combined V (rank-3 [B, S, C_total]): > 0 means vnew is that row-major
    // buffer and this head's V starts at vnew_off + hkv*D inside each row.
    int vnew_stride = 0;
    int vnew_off = 0;
    int splits = 1;
    VkDeviceAddress cnt = 0; // [Hq*qrows] uint32 split counters (splits > 1)
    int has_mask = 0;
    float scale = 0.f;   // 1/sqrt(D) * q_scale * k_scale
    float vscale = 1.f;  // V dequant scale (1.0 for a plain fp16 cache)
    // fp8 (E4M3) KV cache: k/v point at the byte cache rows (head pitch
    // `hpitch` BYTES, not elements) while q/knew/vnew stay fp16. Mirrors the
    // Vulkan kernels' contract: history bytes are decoded and multiplied by
    // cache_scale in-kernel (so `scale` and `vscale` carry no cache_scale for
    // this arm; caller passes raw scale and vscale = 1), and fresh rows are
    // read raw fp16 for this round's attention (encoded as value / cache_scale
    // only when appended to the cache). 0 keeps the plain fp16 kernel.
    int cache_fp8 = 0;
    float cache_scale = 1.f;
    // fp8 (E4M3) Q/K/V operands, no cache: q/k/v are bytes and the caller
    // folds q_scale*k_scale into `scale` and v_scale into `vscale`. 0 keeps
    // the fp16-operand kernel.
    int fp8_operands = 0;
    // ---- general form (row / flash / paged / cache-less) ----
    // Paged KV pool: binding 5/6 address a [N_pages, 2, Hkv, 64, D] pool and
    // logical row j comes from page = page[j>>6]. `page` is the device-local
    // page-table allocation (0 when contiguous). `paged` also requires
    // has_cache and present == past (the caller gates that).
    int paged = 0;
    VkDeviceAddress page = 0;
    // 0 = no cache: all KV rows come from knew/vnew (K/V operands), kv_past 0,
    // no append. 1 = cache form (append into k/v, history from cache).
    int has_cache = 1;
    // Query rows (seq). `S` above is the number of fresh KV rows = query rows
    // with a cache, or kv_len without one; qrows is always seq.
    int qrows = 0;
    // Element strides between consecutive query rows / query heads for Q, K_new,
    // V_new and Y. Derived on the host from the per-operand seq_major layout
    // bits (shaders/common/seq_layout.comp), so a row can be [H,S,D] or
    // [S,H,D] independently. Strides are in ELEMENTS for 16-bit operands.
    int q_row_off = 0, q_head_off = 0;
    int k_row_off = 0, k_head_off = 0;
    int v_row_off = 0, v_head_off = 0;
    int y_row_off = 0, y_head_off = 0;
    // 1: per-row causal limit j > kv_past + s (and causal tile skipping).
    // (mask_causal is folded into this by the host and the redundant additive
    // mask is not read.)
    int causal = 0;
    // 0 = row kernel, 1 = tiled flash kernel. Also selects the grid: rows
    // gx = Hkv*qrows, gy = splits; flash gx = Hkv*ceil(qrows/BR), gy = splits
    // with BR = (warps*ATTN_FLASH_M)/REP (computed in the bridge).
    int flash = 0;
    // 1 = bf16 operands (cache-less flash only): selects the bf16 blob and the
    // REP=1 flash geometry (attn_flash_br_bf16). q/knew/vnew/out/mask are bf16.
    int bf16 = 0;
    // The VulkanBuffers behind the addresses above, for the libcuda fallback
    // (which imports their dmabuf fds zero-copy): the raw address is enough
    // for the NVX/NV route, so these stay null there. Cache-less bf16 uses
    // q_buf, k_buf (knew), v_buf (vnew), out_buf and mask_buf (when has_mask).
    // shared_ptr so the async handoff keeps them alive until the CUDA
    // completion event has fired.
    std::shared_ptr<VulkanBuffer> q_buf, k_buf, v_buf, out_buf, mask_buf;
};

// Split-K choice for the cp.async GEMM (pure arithmetic: no device state, so
// the tests pin it and the gate in Matmul cannot drift from it). Returns ks in
// [1, 8].
//
// This replaces the old "fill the grid to 96 blocks" loop, which over-split
// (it picked ks=8 for 256x4096x4096 and ks=2/3 where the K loop was cut too
// short). The model is wave-based on `slots` concurrent CTAs (96 on b3:
// 48 SMs x 2 CTA/SM). With T = (N/128) * ceil(M/128) output tiles and
// kt = K/32 K tiles per column:
//
//   blocks = T * ks, full = blocks / slots, rem = blocks % slots
//   F(rem) = 0            if rem == 0   (exact full wave)
//            0.85         if rem <= slots/2  (half wave: one CTA per SM)
//            1.0          otherwise          (two CTAs on most SMs)
//   cost(ks) = (full + F(rem)) * (kt / ks + 5) + 4 * (ks - 1)
//
//   * kt/ks + 5 is the per-CTA time: the K loop plus 5 K-tiles of fixed
//     prologue/epilogue (weight staging setup, the store epilogue, and the
//     split-K wait/release overhead). The earlier model used 2 there, which
//     made exact-full-wave shapes think ks=3 was free: on T=256 K=2048
//     (2048^3, 4096x1024x2048) cost(3) beat cost(1) by 0.02% and split-K
//     measured 5.7-8.8% SLOWER than ks=1, so the fixed cost is ~5-6 K tiles
//     (fit over the 80-shape sweep: a=5; waves of half or more also cost a
//     full wave -- F=1.0 -- the 0.95 undervalued partial waves such as
//     512x16384x4096).
//   * 4*(ks-1) is the serialized chain: each split past z=0 waits for the
//     previous split's release, reads its fp16 tile back, adds and stores
//     (roughly 4 K-tiles of work each). This is why very small grids stop at
//     ks=4/5 instead of 8.
//   * Split-K is refused when a split gets fewer than 16 K tiles
//     (kt < 16*ks): a short K loop is memory-bound, and cutting it further
//     only grows the chain (measured: 128x4096x512, kt=16, ks=1 wins).
//
// Fitted on b3 (random operands, interleaved with cuBLAS in one process,
// l2swiz=16, ks sweep 1..8 in one process) over 80 shapes (sweep_shapes /
// sweep_shapes2 / sweep_bf16, fp16) x 8 ks values. The predicted ks averages
// 1.212x cuBLAS against ks=1's 1.743x on the 72-shape set; regret >5% only
// on 4 shapes (128x16384x4096, 128x32768x2048, 128x13824x5120 tiny high-N
// rows, 512x512x512 tiny grid). Fused kernel / cuBLAS at the picked ks
// (4096-deep K unless noted):
//   M=128  T=32  ks=3 1.10x   (ks=1 1.80x, ks=2 1.34x, ks=4 1.44x)
//   M=256  T=64  ks=3 1.05x   (ks=1 1.33x)
//   M=384  T=96  ks=1 1.08x   (ks=3 1.18x)
//   M=512  T=128 ks=3 1.04x   (ks=1 1.43x, ks=2 1.12x, ks=4 1.22x)
//   M=640  T=160 ks=3 1.11x   (ks=1 1.20x)
//   M=768  T=192 ks=1 1.00x
//   M=1024 T=256 ks=3 1.10x   (ks=1 1.11x -- tie)
//   M=2048 T=512 ks=2 1.06x   (ks=1 1.09x)
//   M=4096 T=1024 ks=1 1.02x  (ks=3 1.13x)
//   M=128  N=4096 K=512 ks=1 1.22x (ks=3 1.56x; kt=16)
//   M=128  N=1024 K=4096 ks=5      (best 1.65 vs ks=1 4.10x)
//   M=2048 N=2048 K=2048 ks=1 1.09x (ks=3 1.16x)
//   M=512  N=16384 K=4096 ks=2 1.08x (ks=1 1.11x, ks=3 1.11x)
// Model check: 384 rows (T=96), 768 rows (T=192) and the square shapes land
// on exact full waves at ks=1 and stay there.
inline int gemm_split_k_model(int M, int N, int K, int slots, double fixed,
                              double chain, double half_wave) {
    if (M <= 0 || N <= 0 || K <= 0) return 1;
    if (N % 128 || K % 32) return 1;
    if (slots <= 0) return 1;
    const long tiles = (long)(N / 128) * (long)((M + 127) / 128);
    const int ktiles = K / 32;
    if (tiles <= 0 || ktiles <= 0) return 1;
    const long half = slots / 2;
    auto cost = [&](int ks) -> double {
        const long blocks = tiles * (long)ks;
        const long full = blocks / slots;
        const long rem = blocks % slots;
        const double f = rem == 0 ? 0.0 : (rem <= half ? half_wave : 1.0);
        return ((double)full + f) * ((double)ktiles / (double)ks + fixed) +
               chain * (double)(ks - 1);
    };
    const double c1 = cost(1);
    int best = 1;
    double best_cost = c1;
    const int maxks = ktiles < 8 ? ktiles : 8;
    for (int ks = 2; ks <= maxks; ks++) {
        if (ktiles < 16 * ks) break; // too few K tiles per split
        const double c = cost(ks);
        if (c < best_cost) {
            best_cost = c;
            best = ks;
        }
    }
    return best;
}

// Dense 16-bit GEMM split-K. `slots` is the concurrent-block budget; 0 (the
// default) means 2 CTAs/SM x `sm` SMs -- 96 on b3 (sm=48), 184 on a 92-SM
// part. `sm` is the device's SM count from the VK_NV_shader_sm_builtins
// property; VKOP_CUDA_FULL_GRID at the call site overrides `slots` for A/B.
inline int gemm_f16_split_k(int M, int N, int K, int slots = 0, int sm = 48) {
    if (slots <= 0) slots = 2 * (sm > 0 ? sm : 48);
    return gemm_split_k_model(M, N, K, slots, 5.0, 4.0, 0.85);
}

// Whether the fp8 x fp8 kernel runs its small 64x64 tile geometry (4 warps
// 2x2 of 32x32, 32 outputs/thread) instead of the shipped 128x64 tile. The
// kernel's F8_ENTRY64 entries and gemm_f16_swz.cu's launcher must agree with
// this exact rule: the host sizes grid.y = ceil(M/tile_m) and the dynamic
// shared memory from it. Measured on b3 warm kernel time, 64x64 wins only on
// shapes with a small M-tile grid and enough N tiles to fill a wave:
//   M <= 64 or (M <= 128 and N <= 1536), and K % 64 == 0. (M <= 64 covers
//   every N, including the 151936-column lm_head, where 64x64 is neutral to
//   slightly better -- 1x151936x896 0.437 vs 0.447 -- because one M row is
//   still one tile either way.)
// There the 64x64 tile doubles the CTA grid (28 vs 14 blocks on 1x896x4864)
// and, for [N][K] (4 stages * 8 KiB = 32 KiB), fits 3 CTAs/SM (144 slots vs
// 96); times are 0.57-0.85x the 128x64 picks (e.g. 1x896x4864 0.0157 vs
// 0.0212; 1x4864x896 0.0101 vs 0.0136; 128x1536x4096 0.0247 vs 0.0276;
// 1x4096x4096 tb1 0.0184 vs 0.0321). Larger shapes keep 128x64 because
// 64x64 doubles the CTA count once the grid has multiple M tiles or waves
// (128x4096x4096 1.18x slower, 4096^3 1.31x).
inline bool gemm_f8x8_use64(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return false;
    if (K % 64 != 0 || N % 64 != 0) return false;
    return M <= 64 || (M <= 128 && N <= 1536);
}

// Split-K choice for the fp8 x fp8 GEMM arm (gemm_f8x8_swz / _tb_swz and the
// 64x64 *_64_swz entries). Same wave-cost form as gemm_f16_split_k:
//   T = (N/64) * ceil(M/tile_m), kt = K/64 (both walks, K % 64 == 0) else K/32,
//   rf = min(M,tile_m)/tile_m (the fp32 split-plane chain scales with the valid
//   row fraction of the tile),
//   cost = waves(T*ks, slots) * (kt/ks + fixed) + (ch0 + ch1*rf) * (ks-1).
// `slots` is the concurrent-block budget (CTAs per SM x SMs): 2*sm for the
// 128x64 tile and the 64x64 [K][N] walk, 3*sm for the 64x64 [N][K] walk,
// whose 32 KiB stages fit 3 CTAs/SM. `sm` is the device's SM count (the
// VK_NV_shader_sm_builtins property, b3=48, L20=92), defaulting to b3's 48.
// The shape coefficients were fitted on the b3 4-warp BK=64 sweep, where the
// budget is 96/96/144 blocks: the 128x64 tile uses half-wave 0.8, fixed=6,
// ch0=0, ch1=16 (reaches the measured best ks on every [N][K] and 19/20
// [K][N] cells), the 64x64 tile uses fixed=0, half-wave 0.6 with ch0=0, ch1=4
// for [K][N] and ch0=4, ch1=8 for [N][K]. On an L20 sweep (92 SMs, slots
// 184/184/276, 62 shapes x tb x ks 1..4) the same fit has mean regret 1.03 on
// the clean rows vs 1.08 with the fixed 96/144 budget.
// When K % 64 != 0 the kernels take their BK=32 path (twice as many K tiles
// per split and a deeper split reduction), so `fixed` doubles; this is what
// moves b3's K=4128 cells (e.g. 512x896x4128 [N][K]) onto their measured ks=1.
// Splits are capped at 4 (the sweep range; larger splits were never faster
// on either tile).
inline int gemm_f8x8_split_k(int M, int N, int K, bool trans_b, int sm = 48) {
    if (M <= 0 || N <= 0 || K <= 0) return 1;
    if (N % 64 || K % 32) return 1;
    if (sm <= 0) sm = 48;
    const bool use64 = gemm_f8x8_use64(M, N, K);
    const int tile_m = use64 ? 64 : 128;
    const long tiles = (long)(N / 64) * (long)((M + tile_m - 1) / tile_m);
    const int ktiles = (K % 64 == 0) ? K / 64 : K / 32;
    if (tiles <= 0 || ktiles <= 0) return 1;
    long slots;
    double half_wave, fixed, ch0, ch1;
    if (!use64) {
        slots = 2L * sm;
        half_wave = 0.8;
        fixed = 6.0;
        ch0 = 0.0;
        ch1 = 16.0;
    } else if (!trans_b) {
        slots = 2L * sm;
        half_wave = 0.6;
        fixed = 0.0;
        ch0 = 0.0;
        ch1 = 4.0;
    } else {
        slots = 3L * sm;
        half_wave = 0.6;
        fixed = 0.0;
        ch0 = 4.0;
        ch1 = 8.0;
    }
    if (K % 64 != 0) fixed *= 2.0;
    const long half = slots / 2;
    const double rfrac = (double)(M < tile_m ? M : tile_m) / (double)tile_m;
    auto cost = [&](int ks) -> double {
        const long blocks = tiles * (long)ks;
        const long full = blocks / slots;
        const long rem = blocks % slots;
        const double f = rem == 0 ? 0.0 : (rem <= half ? half_wave : 1.0);
        return ((double)full + f) * ((double)ktiles / (double)ks + fixed) +
               (ch0 + ch1 * rfrac) * (double)(ks - 1);
    };
    int best = 1;
    double best_cost = cost(1);
    for (int ks = 2; ks <= 4; ks++) {
        if (K / 32 < 16 * ks) break; // too few K tiles per split
        const double c = cost(ks);
        if (c < best_cost) {
            best_cost = c;
            best = ks;
        }
    }
    return best;
}

// Bytes of split-K workspace `ws` for an M x N output at `ks` splits.
// Layout is always the per-tile counters first (ceil(M/tile_m)*(N/tile_n)
// uint32; `tile_n` 128 for every arm but fp8 x fp8's 64, and `tile_m` 128
// except fp8 x fp8's 64x64 geometry -- gemm_f8x8_use64), which is
// all the dense 16-bit arm needs. The QUANTIZED arms (byte weight,
// nibble / NVFP4, int8xint8) additionally keep one fp32 [M][N] accumulation
// plane right after the counters: their split partials can be O(100..1000)
// while the output is O(1), so accumulating in fp16 (the dense arm's
// cuBLAS-matching read-add) costs 2-10% relative error on the cancelled
// output; see splitk_plane_accumulate in gemm_f16_swz.cu. The plane needs no
// zeroing (split 0 initializes it).
inline size_t gemm_f16_ws_bytes(int M, int N, int ks, bool quantized,
                                int tile_n = 128, int tile_m = 128) {
    if (ks <= 1 || M <= 0 || N <= 0) return 0;
    const size_t tiles = (size_t)(N / tile_n) * (size_t)((M + tile_m - 1) / tile_m);
    // The kernel indexes Ws as float*: counters occupy the first `tiles`
    // floats, the plane starts at float index `tiles` (see Ws + gridDim.x*
    // gridDim.y in gemm_f16_swz.cu).
    size_t bytes = tiles * sizeof(uint32_t);
    if (quantized) bytes += (size_t)M * (size_t)N * sizeof(float);
    return bytes;
}

// ---- H3 fp8 (E4M3) self-attention route -----------------------------------
// Three ordered launches on the libcuda fallback context's stream (the only
// path that can run one launch after another in order: two CUDA launches in
// one Vulkan command buffer are not ordered by vkCmdPipelineBarrier):
//   1. row-wise E4M3 quantize of Q and K into byte scratch buffers (one
//      absmax/448 scale per (row, head));
//   2. tile-transposed E4M3 quantize of V into [H][D][S_stride] bytes (one
//      scale per (head, 64-row tile));
//   3. the m16n8k32 e4m3 flash attention over the byte buffers.
// Shapes: batch 1, MHA (Hq == Hkv), cache-less, mask-free, D == 128, bf16
// Q/K/V/Y in the seq-major [S, H, D] layout. `rot` enables the normalized
// Walsh-Hadamard rotation of Q/K rows before quantizing.
struct AttnH3F8 {
    // Operand buffers (bf16 [S][H][D]) and the bf16 output [S][H][D].
    std::shared_ptr<VulkanBuffer> q_buf, k_buf, v_buf, out_buf;
    // Scratch buffers (device-local):
    //   qb   [S][H][D] bytes       row-quantized Q
    //   kb   [S][H][D] bytes       row-quantized K
    //   vtb  [H][D][S_stride] bytes tile-transposed, tile-quantized V
    //   sq   [S][H] f32            Q row scales
    //   sk   [S][H] f32            K row scales
    //   svt  [ceil(S/64)][H] f32   V tile scales
    std::shared_ptr<VulkanBuffer> qb_buf, kb_buf, vtb_buf, sq_buf, sk_buf,
        svt_buf;
    int H = 0;              // heads (Hq == Hkv)
    int S = 0;              // query rows == KV rows
    int S_stride = 0;       // vtb row stride in bytes (S rounded up to 16)
    float scale = 0.f;      // 1/sqrt(head_dim)
    int rot = 0;            // Walsh-Hadamard rotation of Q/K rows
};

#if defined(VKOP_CUDA_BRIDGE)
// The bridge is usable: this build embedded the PTX and this device exposes
// one of the two extensions that load a CUDA module -- VK_NV_cuda_kernel_launch
// (Ada-class x86) or VK_NVX_binary_import (Tegra/Thor, which has only the
// older one). VKOP_CUDA=0 forces false.
bool supported(VulkanDevice *dev);

// Whether the tcgen05 (UMMA, Blackwell SM100/SM101) GEMM may run here.
//
// This is a HARDWARE question, not an extension one, and it is why this gate
// exists at all: `tcgen05.mma` does not exist on Ampere (sm_80/86), Ada
// (sm_89) or Hopper (sm_90) -- the assembler rejects the mnemonic, so there is
// no cubin to load and no fallback inside the kernel. The answer comes from
// libcuda's cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR/MINOR), because
// Vulkan does not expose an SM version: VkPhysicalDeviceProperties2 carries
// vendor/device IDs and a driver version, none of which is a compute
// capability. The comparison is an EXACT major.minor match against the arch the
// embedded cubin was built for (CMake turns VKOP_CUDA_ARCH_TCGEN05 into
// VKOP_CUDA_TCGEN05_CC[_MINOR]). Not "major == 10": the `a` suffix marks the
// SASS architecture-SPECIFIC, so sm_101a code does not run on an sm_100 part and
// a family test would offer the route to a device that cannot load the blob.
// Ampere (8.0/8.6), Ada (8.9) and Hopper (9.0) all fail this comparison.
//
// Two further conditions, both compile-time or opt-in:
//   * the build must have embedded an sm_100a/sm_101a CUBIN. Unlike every
//     other arm here this cannot be PTX: the driver's PTX JIT rejects tcgen05
//     (CUDA_ERROR_INVALID_PTX), so the SASS is fixed at build time and a
//     Blackwell cubin is required -- an Ampere cubin would not load at all.
//   * VKOP_CUDA_TCGEN05 must be set. It is off by default because the kernel
//     is new, the shape range is narrow (see gemm_tcgen05_eligible), and a
//     wrong-but-loadable cubin would be a silent correctness risk rather than
//     a clean failure.
bool tcgen05_available(VulkanDevice *dev);

// Runs the tcgen05 GEMM on the libcuda context. Not recordable into a Vulkan
// command buffer: the kernel needs 231424 B of dynamic smem and a 2-SM cluster,
// neither of which the CUDA-launch extensions can express.
//
// Ordering: inside graph mode the work rides VulkanCommandBuffer's
// foreign_queue_hook. When the device can export a timeline semaphore as an fd
// and libcuda supports timeline-semaphore interop (CU_DEVICE_ATTRIBUTE_
// TIMELINE_SEMAPHORE_INTEROP_SUPPORTED), the handoff is asynchronous: a
// dedicated non-blocking CUDA stream waits on the submitted segment's exported
// timeline (cuWaitExternalSemaphoresAsync), runs the kernel, then signals a
// bridge-owned exportable timeline (cuSignalExternalSemaphoresAsync) that the
// hook chains into the next Vulkan segment (done_sem/done_val). No host wait
// and no cuCtxSynchronize. Where that interop is unavailable the function
// keeps the conservative path: host-wait for the segment's timeline, run, and
// finish on the host before returning. Outside graph mode (no hook) the work
// runs and completes synchronously on the bridge stream.
//
// `g` must be dense fp16 with B as [N][K] (trans_b set): the kernel's B tensor
// map is [N][K] only, and a [K][N] operand would compute a different GEMM
// without error. Returns false (leaving the caller's route untouched) when the
// device is not Blackwell, the build has no sm_100a/101a cubin, the opt-in is
// off, or the shape does not tile.
bool gemm_tcgen05(VulkanDevice *dev, const GemmF16 &g);

// Whether the sm_90a (Hopper) TMA + wgmma GEMM may run here: the build must
// have embedded an sm_90a CUBIN (VKOP_CUDA_ARCH_WGMMA=sm_90a), libcuda must
// report exactly cc 9.0 (wgmma is architecture-specific: the 'a' suffix), the
// device must expose dmabuf-exportable allocations and the libcuda launch/
// tensor-map entry points, and VKOP_CUDA_WGMMA must be set (opt-in, like
// tcgen05).
bool wgmma_available(VulkanDevice *dev);
// Runs the dense 16-bit GEMM (fp16 or bf16, B [K][N] or [N][K]) on the
// libcuda context through the embedded wgmma cubin, with the same
// foreign_queue_hook / async timeline handoff as gemm_tcgen05. For shapes
// where gemm_wgmma_small is true the transposed small-M tile runs and g.ks
// (1..8, gemm_wgmma_small_ks) selects an atomic fp32-plane split-K: bridge
// context plane, reduce kernel on the same stream. Otherwise the main tiles
// (64x64 / 64x128 / 128x128, picked by gemm_wgmma_tile) run and ks must be 1.
// Returns false (leaving the caller's route untouched) on any decline.
bool gemm_wgmma(VulkanDevice *dev, const GemmF16 &g);


// Shapes the fp16 swizzled GEMM takes. Both tiles are 128x128 and the K stage
// is 32, so N % 128 == 0 and K % 32 == 0; M may leave a remainder (the kernel
// masks the tail). Split-K takes ks in [1, 8] and needs at least one K tile per
// split (K/32 >= ks); the cut need not divide K -- the first (K/32) % ks splits
// take one extra K tile, so ks=3 works at K=4096 (128 tiles -> 43/43/42), the
// same z=3 cuBLAS picks there. The M tail is allowed with any ks: the epilogue
// read-add and store both mask rows against rows_left. `tile_n` is the
// kernel's N tile (128 for every arm except fp8 x fp8's 128x64).
bool gemm_f16_eligible(int M, int N, int K, int ks, int tile_n = 128);
// Whether this build's embedded PTX carries the 4-bit SwiGLU epilogue entry
// for this dtype/activation width (optional, like the transB siblings).
bool gemm_swiglu_available(VulkanDevice *dev, GemmDType dt, bool act_bf16);
// Whether the fp8 x fp8 GEMM entries ([K][N] and [N][K], E4M3 and E5M2) are
// present in this build's embedded PTX on this device. Older blobs lack them.
bool gemm_fp8x8_available(VulkanDevice *dev);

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

// Whether the embedded kernel can serve this shape: it exists in this build,
// the device exposes one of the CUDA-launch extensions, D == 128, the GQA group
// size matches the compiled ATTN_REP, and the heads/lengths are positive.
bool attn_decode_eligible(VulkanDevice *dev, int Hq, int Hkv, int L, int D);
// Whether the fp8 (E4M3 cache or fp8 Q/K/V operands) entries are present in
// this build's embedded PTX (older blobs lack them, so the caller declines).
bool attn_decode_fp8_available(VulkanDevice *dev);
// Whether the tiled flash entry is present in this build's embedded PTX.
bool attn_flash_available(VulkanDevice *dev);
// Query rows per flash workgroup: ATTN_WARPS * ATTN_FLASH_M / ATTN_REP (64 at
// the shipped constants: ATTN_FLASH_M=16 at REP=2). Pure arithmetic so the
// caller's grid and the kernel agree.
int attn_flash_br();
// bf16 cache-less flash (compiled in its own PTX with REP=1, MHA): whether the
// device can launch it and whether this shape fits (Hq == Hkv == any positive
// head count, D == 128, positive L). Same Blob-optional pattern as the fp16
// gate; a build without the bf16 PTX declines and the op keeps its Vulkan
// bf16 flash route.
bool attn_bf16_eligible(VulkanDevice *dev, int Hq, int Hkv, int L, int D);
bool attn_flash_bf16_available(VulkanDevice *dev);
// Whether the bf16 cache-less flash has a libcuda fallback (the dbuf kernel:
// cp.async double-buffered K/V staging + 4/4 warp stagger, 69632 B dynamic smem
// -- over the 49152 B NVX cap). Requires VKOP_CUDA_FALLBACK, dmabuf-exportable
// allocations and a build that embedded the dbuf PTX/CUBIN. Works even when
// the NVX module is absent, so the fallback can serve bf16 attention on its
// own; splits > 1 stays on NVX.
bool attn_bf16_fallback_available(VulkanDevice *dev);
// Query rows per bf16 flash workgroup: ATTN_WARPS * ATTN_FLASH_M / 1 (128 at
// the shipped constants). Pure arithmetic.
int attn_flash_br_bf16();

// How many KV splits to cut `L` into so Hkv*splits workgroups actually fill the
// device. Pure arithmetic (no device state) so the plan can be tested, and the
// caller must use the same answer for the grid and the partials.
int attn_decode_splits(int Hkv, int L, int sms);
// Split count for the tiled flash entry, whose workgroup owns a whole
// `attn_flash_br()`-row tile: `units = Hkv * ceil(qrows / BR)` is already the
// unsplit grid. One flash workgroup does far more work per KV row than a
// decode workgroup and each output row writes its own partials, so splitting
// past ~one block per SM slows it down (measured on b3: S=256 kv=512 is
// 0.062 ms at 1 split vs 0.097 ms at 2, S=128 kv=2048 is 0.108 ms at 3).
// Target one block per SM and never cut a slice below 256 KV rows (four
// flash BC=64 tiles).
int attn_flash_splits(int units, int L, int sms);

// Records the single launch on `cmd` (splits > 1 folds the partials inside
// the same kernel, serialized by the per-row counters in `cnt`; there is no
// second combine launch because the driver does not order two CUDA launches in
// one command buffer). `part` must be a device-local buffer of at least
// splits*Hq*qrows*(D+2) fp32 and `cnt` splits*0+Hq*qrows uint32 zeroed at
// allocation (the kernel's last split resets each counter to 0 again). The
// caller brackets the launch with its own barrier, as for gemm_f16.
void attn_decode_f16(VulkanDevice *dev, const AttnDecodeF16 &a,
                     VkCommandBuffer cmd);
// The bf16 cache-less flash fallback on the libcuda context (dbuf kernel). Same
// 35 scalar parameters and grid as the NVX launch; only splits == 1, no cache,
// no fp8, D == 128, Hq == Hkv, with the operand buffers set above. Ordering is
// the same contract as gemm_f16_fallback: foreign_queue_hook + async timeline
// handoff when the op is recording in graph mode, synchronous completion
// (cuCtxSynchronize) when there is no hook (benchmarks/tests). Returns false
// and leaves the caller on the NVX route when the shape or environment does
// not qualify. `cmd` is unused (kept for signature symmetry).
bool attn_decode_f16_fallback(VulkanDevice *dev, const AttnDecodeF16 &a,
                              VkCommandBuffer cmd);

// Hardware/device gate: requires VKOP_CUDA_FALLBACK, exportable buffers and
// the embedded h3f8 blob.
bool attn_h3f8_available(VulkanDevice *dev);
// Runs the three launches in order on the fallback stream. Tile geometry the
// host must agree with: BR = 128 query rows per CTA, 8 warps, BC = 64 KV rows,
// D = 128. Returns false on unsupported device/env.
bool attn_h3f8_fallback(VulkanDevice *dev, const AttnH3F8 &a, VkCommandBuffer cmd);

// ---- fp8 x fp8 bf16 row-quant GEMM (--matmul-quant fp8row448) --------------
// Two ordered launches on the fallback stream: (1) row-wise E4M3 quantize of
// the bf16 activation A into g.a_fp8 / g.row_scale, (2) the m16n8k32 e4m3 MMA
// ([K][N] weight, 128x64 tile) writing bf16 C with acc * Sc[n] * RowSc[m]
// (silu(g)*u folded when g.swiglu). The multi-launch fallback path is the only
// one that orders two CUDA launches, mirroring attn_h3f8_fallback. Returns
// false on unsupported device/env.
bool gemm_f8x8_bf16_available(VulkanDevice *dev);
bool gemm_f8x8_bf16_fallback(VulkanDevice *dev, const GemmF16 &g,
                             VkCommandBuffer cmd);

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
// The handoff is asynchronous whenever the device exports timeline semaphores
// and libcuda reports timeline-semaphore interop (see gemm_tcgen05 above):
// cuWaitExternalSemaphoresAsync on the submitted segment's exported timeline,
// kernel, cuSignalExternalSemaphoresAsync on a bridge-owned timeline returned
// through done_sem/done_val. The CUDA completion event is polled on each new
// launch and the imported dmabuf mappings, external semaphore handles and
// retained buffer references are released only after it has fired. Without
// that interop the function falls back to a host wait for the segment and
// cuCtxSynchronize.
//
// Measured on Thor, warm (min of 20 launches), the imported operands cost
// nothing: 4096^3 runs 8.8 ms on dmabuf-imported memory against 9.3 ms on
// cudaMalloc (2048^3 and 1024^3 identical), bit-exact -- the same kernel at the
// same speed as the NVX route. It is NOT a speed win over NVX for cp.async, and
// STAGES=3 vs STAGES=4 measure the same, so the deeper pipeline is not the
// point here. What it uniquely buys is a real CUDA stream -- full
// sharedMemPerBlockOptin (228 KiB) and tcgen05 from a cubin -- which the
// in-command-buffer path cannot reach. Returns false (caller keeps the NVX
// route) when the fallback is not requested, not available, or the shape/dtype
// is unsupported. `stages` must be 2, the depth the embedded PTX carries (the
// LDG_STAGE two-buffer ring).
bool gemm_f16_fallback(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd,
                       int stages);
bool fallback_available(VulkanDevice *dev);
// Release any completed async handoff records (imported dmabuf mappings,
// external semaphore handles, retained buffer references) for `dev`. Safe to
// call every level and after a round's final wait; a no-op when idle. With
// `drain` (round end) remaining completion events are synchronized first so
// every retained buffer is back in the activation pool before trimming.
void reclaim_async(VulkanDevice *dev, bool drain = false);
#else
inline bool supported(VulkanDevice *) { return false; }
inline bool gemm_f16_eligible(int, int, int, int, int = 128) { return false; }
inline bool gemm_swiglu_available(VulkanDevice *, GemmDType, bool) {
    return false;
}
inline bool gemm_fp8x8_available(VulkanDevice *) { return false; }
inline void gemm_f16(VulkanDevice *, const GemmF16 &, VkCommandBuffer) {}
// The decode-attention kernel is likewise absent without the bridge. Its gates
// still answer, so a caller's plan code needs no #ifdef; they just decline.
inline bool attn_decode_eligible(VulkanDevice *, int, int, int, int) {
    return false;
}
inline bool attn_decode_fp8_available(VulkanDevice *) { return false; }
inline bool attn_flash_available(VulkanDevice *) { return false; }
inline int attn_flash_br() { return 1; }
inline bool attn_bf16_eligible(VulkanDevice *, int, int, int, int) {
    return false;
}
inline bool attn_flash_bf16_available(VulkanDevice *) { return false; }
inline bool attn_bf16_fallback_available(VulkanDevice *) { return false; }
inline int attn_flash_br_bf16() { return 1; }
inline int attn_decode_splits(int, int, int) { return 1; }
inline int attn_flash_splits(int, int, int) { return 1; }
inline void attn_decode_f16(VulkanDevice *, const AttnDecodeF16 &,
                            VkCommandBuffer) {}
inline bool attn_decode_f16_fallback(VulkanDevice *, const AttnDecodeF16 &,
                                     VkCommandBuffer) { return false; }
inline bool attn_h3f8_available(VulkanDevice *) { return false; }
inline bool attn_h3f8_fallback(VulkanDevice *, const AttnH3F8 &,
                               VkCommandBuffer) { return false; }
inline bool gemm_f8x8_bf16_available(VulkanDevice *) { return false; }
inline bool gemm_f8x8_bf16_fallback(VulkanDevice *, const GemmF16 &,
                                    VkCommandBuffer) { return false; }
inline bool gemm_f16_fallback(VulkanDevice *, const GemmF16 &, VkCommandBuffer,
                              int) { return false; }
inline bool fallback_available(VulkanDevice *) { return false; }
inline void reclaim_async(VulkanDevice *, bool = false) {}
// The tcgen05 arm is absent without the bridge (no cubin, no libcuda path), so
// its two non-pure entry points decline. gemm_tcgen05_eligible and
// tcgen05_l2_swizzle are NOT stubbed here: they are pure arithmetic, defined
// inline above for every build.
inline bool tcgen05_available(VulkanDevice *) { return false; }
inline bool gemm_tcgen05(VulkanDevice *, const GemmF16 &) { return false; }
inline bool wgmma_available(VulkanDevice *) { return false; }
inline bool gemm_wgmma(VulkanDevice *, const GemmF16 &) { return false; }
#endif

} // namespace cuda
} // namespace vkop

#endif // CORE_CUDABRIDGE_HPP_
