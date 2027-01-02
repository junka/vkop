// Copyright 2025 @junka
#ifndef OPS_MATMUL_HPP_
#define OPS_MATMUL_HPP_

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"
#include "core/CudaBridge.hpp"
#include "core/Metal3Bridge.hpp"
#include "core/MetalBridge.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
namespace vkop {
namespace ops {

// Dummy static reference target so build_coop_pipeline's out parameter can
// have a default argument for calls that don't need the key.
static const char *g_dummy_first_key = nullptr;

namespace matmul {

enum class Method {
    BASIC_ARITHMETIC = 0,
    VK_COOPERATE_MATRIX = 1,
    NV_TENSORCORE = 2,
};

struct alignas(16) GpuMatMulParam {
    int M;
    int N;
    int K;
    int C;        // image path: channel count; buffer path: batch count
    int fp32;     // 1 = fp32, 0 = fp16
    int transB;   // 1 = B is laid out as [batch, N, K] (transposed input); 0 =
                  // [batch, K, N]
    int tile = 0; // 1 = shared-memory tiled GEMM, 2 = its 128x128 form; buffer path only
    // 1 = B is a byte-packed int8 weight with a per-output-column fp32 scale
    // bound at binding 4 (buffer path only; the image shaders declare the slot
    // but never read it). Defaulted because MatMulImage never assigns it and an
    // indeterminate byte in the push range is a wrong answer waiting to happen.
    int weight_int8 = 0;
    // 1 = the int8 kernel owns four output columns per thread (N % 4 == 0 and B
    // is [batch, K, N], where that quad is exactly one 32-bit weight word). The
    // grid x extent counts column quads instead of column pairs, so the host
    // and the shader must agree on it; defaulting keeps MatMulImage out of it.
    int w8_quad = 0;
    // 1 = the buffer kernel splits K across the workgroup's lanes instead of
    // across output rows, because at decode time there is only one A row and
    // the column-parallel kernels then leave 15 of every 16 lanes idle. Buffer
    // path, fp16 build only; the image shaders never see it set.
    int ksplit = 0;
    // Column quads per block for the split-K GEMV (buffer path, fp16 build).
    // The block's 256 lanes are laid out flat as quad = lane % ksplit_q,
    // K slice = lane / ksplit_q, so this trades column coverage for K
    // parallelism: at 16 (the original layout) down_proj's N = 896 put only 14
    // blocks on the device and ran at 21 GB/s while lm_head's 2374 blocks
    // reached 25. Host picks it in execute(); 16 keeps the original layout.
    int ksplit_q = 16;
    // 1 = B is a 4-bit weight-only payload (two nibbles per byte, even element
    // in the low nibble) with a per-K-group fp32 scale at binding 4, laid out
    // [K/group, N]. Buffer path only, and the host gates it on transB == 0,
    // N % 8 == 0 and K % group == 0 (see MatMulBuffer::execute).
    int w4 = 0;
    // 1 = the nibble is an unsigned NF4 codebook index, not a signed int4
    // value.
    int nf4 = 0;
    // Values of K sharing one scale row (K / n_groups). Even, and a divisor of
    // K.
    int group = 0;
    // 1 = the weight bytes are fp8 (E4M3, or E5M2 when fp8_e5m2 below) rather
    // than two's-complement int8. Same per-column scale, same kernels -- only
    // the byte-to-float step differs -- so this flag rides on weight_int8 being
    // set as well. Buffer path only.
    int fp8 = 0;
    // 1 = the fp8 layout is E5M2 (5 exponent, 2 mantissa bits) instead of E4M3.
    int fp8_e5m2 = 0;
    // 1 = NVFP4: the w4 nibble is an E2M1 code, binding 4 holds one fp8 E4M3
    // block scale per (16-value K block, output column) instead of an fp32
    // table, and binding 5 holds the tensor's single fp32 factor that every
    // block scale is multiplied by. Buffer path only; the image shader declares
    // neither slot and never reads them.
    int nvfp4 = 0;
    // 1 = the 4-bit weight's nibble is an unsigned value in [0, 15] scaled by
    // the per-group fp32 scale table — the unsigned counterpart of int4's
    // signed [-8, 7] grid (zero point 0, the scale carrying the group absmax/15
    // rather than /7). Same packing, same kernels, same scale table shape as
    // int4; only the nibble-to-float step differs. Buffer path only, and only
    // meaningful with w4 set.
    int uint4 = 0;
    // 1 = fp16 split-K GEMV uses the 16-byte-load variant: each lane owns
    // eight contiguous columns (one uvec4 weight load per k, two accumulator
    // chains) and ksplit_q counts 8-column groups per block. Host requires
    // N % 8 == 0; see MatMulBuffer::execute. Buffer path only.
    int wide = 0;
    // Grouped leading batch axis (repeat_kv folded into this MatMul by the
    // converter): exactly one leading axis of A is `rep` consecutive copies of
    // B's axis (kv heads repeated into q heads), so B's flat batch is rep times
    // smaller than the dispatch's. The kernels map A's flat batch index onto
    // B's slices with bmap() instead of reading a B slice that does not exist.
    // rep <= 1 (the default) leaves every kernel's addressing untouched. Buffer
    // path only; the image shaders never read these.
    int rep = 1;
    // Product of A's leading dims after the grouped axis (1 when the grouped
    // axis is the last leading axis, which is the repeat_kv case).
    int rep_stride = 1;
    // A's dim on the grouped axis (= b_dim * rep). 0 when rep <= 1.
    int a_dim = 0;
    // B's dim on the grouped axis. 0 when rep <= 1.
    int b_dim = 0;
    // Attention QK^T epilogue: the converter folds `MatMul * epi_scale +
    // epi_bias[col]` (the per-layer 1/sqrt(head_dim) scale and the causal
    // attention_bias) into the MatMul so the FusedElemwise dispatch disappears.
    // epi_bias=1 means a bias tensor is bound at binding 6 (broadcast over the
    // M and head axes — shape [B,1,q,kv] or narrower); epi_scale multiplies
    // every output element before the bias add. Both default off so every
    // non-attention MatMul is untouched. Buffer path only.
    float epi_scale = 1.0f;
    int epi_bias = 0;
    // K as the converter delivered it. In the SwiGLU down fold the kernel's
    // two operands disagree on K: uPC.K counts the weight rows (the up width
    // N_up, the down GEMM's contraction), and K_act counts x's columns
    // (K_out). Unlike every other kernel, the generic paths of the DOWN_ACT
    // module need BOTH -- their output size is the down GEMM's (M x N), while
    // the x row they read is K_out wide -- so the host leaves K at K_out (the
    // converter's value) and the fold route alone overwrites it with N_up.
    // Buffer path only.
    //
    // K_act and mind_k live here, in the padding hole that follows epi_bias
    // (epi_scale's 4 bytes align the next int), rather than at the struct tail:
    // a 136-byte struct rounds to 144 under alignas(16) and the push_constant
    // block would collapse to a 4-byte range, zeroing every constant after it.
    int K_act = 0;
    // The SwiGLU down fold's deposit grid-x extent GX = ceil(K / 512): each
    // deposit block owns 512 up columns and parks fp32 partials for all N
    // output columns, and the fold pass sums GX of them. Also the fold's loop
    // bound, so the two passes cannot disagree about the partial count.
    // Buffer path only.
    int mind_k = 0;
    // The bias tensor's flat batch count (== total batch / head-broadcast
    // ratio). 0 when epi_bias is off.
    //
    // The SwiGLU down fold reuses this slot for `ks`: the padded group width
    // of its lane-major Wg/Wu, i.e. ceil(N_up/8)*8. The fold never raises
    // epi_bias (its converter pass deletes the scale/bias chain), so the two
    // meanings can never be live at once, and a separate field would push the
    // struct past the 136-byte boundary the comment above records.
    union {
        int epi_bias_batch;
        int ks;
    };
    // Plan B: fuse the trailing Softmax into this MatMul. When set, the kernel
    // reduces each output row across all N columns (online max→sum→normalize)
    // and stores exp(x-max)/sum, so the fp16 2-dispatch Softmax vanishes. Host
    // only raises this on attention QK^T (small M, even N, single-consumer).
    // Buffer path only; requires the softmax workgroup to cover a full row.
    int attn_softmax = 0;
    // 1 = B is broadcast over the batch axes: a [K, N] weight (or one whose
    // leading dims are all 1) shared by every output slice, so B's slice index
    // folds to 0 regardless of the flat batch. The buffer kernels fold it in
    // bmap()'s early-out and the coop shaders at their B base; without it they
    // would index b * K * N past the weight for every batch >= 1 workgroup.
    // Sits at the struct tail (offset 116): sizeof stays 128 after the
    // alignas(16) rounding, so the pushed range is unchanged for archives
    // whose shaders do not read it. Buffer path only.
    int b_shared = 0;
    // The plain split-K GEMV's fold pass, when the host routes through the
    // standalone fold module. Its lane math (quad = lane % ksplit_q) is
    // identical to a deposit lane's -- every lane publishes a partial at
    // slot (slice * q + quad) -- so the shaders tell the two passes apart only
    // because the host says so. Raising it for a deposit dispatch would make
    // every lane read slot 0..n_slice-1 of its own quad and write an
    // unsplit-K result.
    //
    // The SwiGLU down fold's three passes run on ONE module
    // (buffer_matmul_down_act_fp16), so this flag is also the entry-point
    // selector there: 0 = deposit (K-split up GEMV), 1 = down (Wd walk), 2 =
    // reduce (partial sum + fp16 pack). A shape that reaches the same module
    // with ksplit=1 and a stale ks_part would run a later pass in place of
    // the deposit; the host keeps them in step.
    //
    // Sits at the struct tail (offset 120): sizeof stays 128 after the
    // alignas(16) rounding, so the pushed range is unchanged.
    int ks_part = 0;
    // 1 = B is a bfloat16 weight: fp16's storage (two 16-bit values per word,
    // element 0 low) with bf16's encoding, so it rides every fp16-B kernel and
    // only the 16-bit -> float step changes (unpackB2 / stageB2 in
    // shaders/buffer/matmul.comp, the B stage of matmul_coop8.comp). No scale
    // tensor: a bf16 weight is a real float, not a quantized code. Offset 124,
    // the last int of the 128-byte block: sizeof is unchanged. Buffer path
    // only.
    int bf16 = 0;
};
static_assert(offsetof(GpuMatMulParam, ks_part) == 120,
              "GpuMatMulParam drift: matmul.comp's uPC reads ks_part at 120");
static_assert(offsetof(GpuMatMulParam, bf16) == 124,
              "GpuMatMulParam drift: matmul.comp's uPC reads bf16 at 124");
static_assert(sizeof(GpuMatMulParam) == 128,
              "GpuMatMulParam must stay inside the 128-byte push range");

// The coop int8 kernels' shared row strides, delivered as VULKAN
// SPECIALIZATION constants (matmul_coop_i8.comp's -DCOOP_STRIDE_RUNTIME:
// constant_id 0 = A_STRIDE, 1 = B_STRIDE). NOT push constants, even though
// coopMatLoad takes the stride as a runtime operand: a push value costs 21% on
// Ada (b3, 2048x1024 584 -> 716 us, 4096x4096 2774 -> 3224) because the
// per-padding builds' literal stride is what lets the driver fold the load's
// address math. Specializing one module per device keeps the literal and the
// single archive entry.
//
// (The push block is also exactly 128 bytes -- the device floor, and the PPU
// ICD's cap -- so there is no room for two more ints there anyway.)
//
// The spec map is positional: constant_id i holds the i-th int32 of the vector
// i8_stride_spec() returns, so entry 0 is A_STRIDE and entry 1 B_STRIDE, the
// order matmul_coop_i8.comp declares them in. Both the descriptor pipeline and
// its BDA twin are specialized with the SAME vector.

// Shared row stride, in BYTES, for a coopMatLoad tile whose row is `width`
// bytes wide, on a device whose profile requires `align`-byte rows.
//
// `align` 0 means the device accepts the tight row (the measured Thor/ARL
// case) -- the padding stays at the 4 bytes the pad-4 build used, because that
// is the number Thor measured 27% faster than pad 16. Any other requirement
// rounds UP to the next multiple of `align` that is STRICTLY wider than the
// row (Ada: 32 -> 48, 64 -> 80, the values its shipped _p16 build used).
// Strictly wider, not merely "aligned": a 32-byte row is already a 16-byte
// multiple, and returning 32 there would drop the padding that breaks the
// bank conflict -- the whole reason it exists. So the pad is at least `align`
// when the row is already aligned, never zero.
// Returns -1 when the padded stride would exceed the tile's allocation
// (A_PAD_MAX / B_PAD_MAX = 16 in the shader), so the probe drops the module
// rather than specializing a stride the tile cannot hold.
static inline int coop_stride_for(int width, int align) {
    const int pad = (align <= 0) ? 4 : align - (width % align);
    if (pad > 16) {
        return -1;
    }
    return width + pad;
}

// The specialization values a -DCOOP_STRIDE_RUNTIME int8 coop module is built
// with: {A_STRIDE, B_STRIDE} for this device's profile and the probed tile's
// B width (bn). A rows are K_BLOCK = 32 bytes for every SINT8/UINT8 tile.
// Returns false when the profile's alignment needs more padding than the
// module's tile can hold, so the caller drops the module instead of
// specializing a stride that would read past the shared array.
static inline bool i8_stride_spec(const core::DeviceTraits &traits, int bn,
                                  std::vector<int32_t> *out) {
    const int align =
        core::device_profile_for(traits).coop_shared_stride_align;
    const int a = coop_stride_for(/*width=*/32, align);
    const int b = coop_stride_for(bn, align);
    if (a < 0 || b < 0) {
        return false;
    }
    out->assign({a, b});
    return true;
}

// Address table for the -DBDA MatMul builds. The push constant is already
// 128 B, so the table is bound as ONE storage descriptor and holds every data
// buffer's VkDeviceAddress. Must match shaders/buffer/matmul.comp's Table
// block (ten 8-byte entries: out, inA, inB, inB4 alias, scratch, scale,
// global, epiBias, inB2, inAct).
struct alignas(8) MatMulBdaArgs {
    VkDeviceAddress out;
    VkDeviceAddress in_a;
    VkDeviceAddress in_b;
    VkDeviceAddress in_b4; // aliases in_b
    VkDeviceAddress scratch;
    VkDeviceAddress scale;
    VkDeviceAddress global;
    VkDeviceAddress epi_bias;
    VkDeviceAddress in_b2;
    VkDeviceAddress in_act;
};
static_assert(sizeof(MatMulBdaArgs) == 80, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, in_a) == 8, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, in_b) == 16, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, in_b4) == 24, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, scratch) == 32, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, scale) == 40, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, global) == 48, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, epi_bias) == 56, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, in_b2) == 64, "MatMulBdaArgs drift");
static_assert(offsetof(MatMulBdaArgs, in_act) == 72, "MatMulBdaArgs drift");

// Address table for the -DBDA coopmat builds. Must match
// shaders/common/matmul_coop_bda_table.comp.
struct alignas(8) MatMulCoopBdaArgs {
    VkDeviceAddress out;
    VkDeviceAddress in_a;
    VkDeviceAddress in_b;
    VkDeviceAddress scratch;
    VkDeviceAddress scale;
    VkDeviceAddress global;
};
static_assert(sizeof(MatMulCoopBdaArgs) == 48, "MatMulCoopBdaArgs drift");
static_assert(offsetof(MatMulCoopBdaArgs, in_a) == 8,
              "MatMulCoopBdaArgs drift");
static_assert(offsetof(MatMulCoopBdaArgs, in_b) == 16,
              "MatMulCoopBdaArgs drift");
static_assert(offsetof(MatMulCoopBdaArgs, scratch) == 24,
              "MatMulCoopBdaArgs drift");
static_assert(offsetof(MatMulCoopBdaArgs, scale) == 32,
              "MatMulCoopBdaArgs drift");
static_assert(offsetof(MatMulCoopBdaArgs, global) == 40,
              "MatMulCoopBdaArgs drift");

// Down-act fold table: 7 base addresses + 1 pad (to 16-align the Vec4
// aliases) + 6 typed aliases. Must match
// shaders/common/matmul_down_act_bda_table.comp.
struct alignas(8) MatMulDownActBdaArgs {
    VkDeviceAddress out;
    VkDeviceAddress in_a;
    VkDeviceAddress in_b;
    VkDeviceAddress scratch;
    VkDeviceAddress scale;
    VkDeviceAddress in_b2;
    VkDeviceAddress in_act;
    uint64_t _pad0 = 0;
    VkDeviceAddress wd4;
    VkDeviceAddress wd8;
    VkDeviceAddress wg4;
    VkDeviceAddress wg8;
    VkDeviceAddress wu4;
    VkDeviceAddress wu8;
};
static_assert(offsetof(MatMulDownActBdaArgs, wd4) == 64,
              "MatMulDownActBdaArgs drift");
static_assert(sizeof(MatMulDownActBdaArgs) == 112,
              "MatMulDownActBdaArgs drift");

} // namespace matmul

// Shape equality without allocating a std::vector for either side.
static inline bool dims_equal(const core::ITensor *a, const core::ITensor *b) {
    if (!a || !b) return a == b;
    const auto da = a->dims();
    const auto db = b->dims();
    if (da.size() != db.size()) return false;
    for (size_t i = 0; i < da.size(); ++i)
        if (da[i] != db[i]) return false;
    return true;
}

// The coopvec VMM tile ladder on the op side. MatmulPlan::coopvec_mblk carries
// the M_BLK the selector chose (core::coopvec_mblk_rung, from the device
// profile's thresholds); these map it to the op's three pipeline rungs. Keeping
// the mapping here, next to the array declarations, means the rung order used
// by the dispatcher and by coopvec_vmm_pipeline() cannot drift.
static inline int coopvec_mblk_index(int mblk) {
    if (mblk == core::kCoopvecMBlkMid) {
        return 1;
    }
    if (mblk == core::kCoopvecMBlkWide) {
        return 2;
    }
    if (mblk == core::kCoopvecMBlk) {
        return 0;
    }
    return -1;
}

static inline const char *coopvec_vmm_archive_key(int mblk) {
    switch (coopvec_mblk_index(mblk)) {
    case 1:
        return "coopvec_matmul_coopvec_vmm_m64";
    case 2:
        return "coopvec_matmul_coopvec_vmm_m128";
    default:
        return "coopvec_matmul_coopvec_vmm";
    }
}

// The SwiGLU-folded sibling's keys: same ladder, same suffix scheme, a
// different source module (it applies silu(gate)*up and reads the interleaved
// [2*N_up, K] weight).
static inline const char *coopvec_swiglu_archive_key(int mblk) {
    switch (coopvec_mblk_index(mblk)) {
    case 1:
        return "coopvec_matmul_coopvec_vmm_swiglu_m64";
    case 2:
        return "coopvec_matmul_coopvec_vmm_swiglu_m128";
    default:
        return "coopvec_matmul_coopvec_vmm_swiglu";
    }
}

// The int8 W8A8 module's keys. Same ladder; the module also differs in the
// weight LAYOUT, not just geometry: W_KN=2 builds the [K, N] column-major read
// the converter's byte weights need, W_KN=0 the [N, K] row-major one. Both are
// built, and coopvec_w8a8_archive_key() picks by the shape's transB so the
// dispatcher and the pipeline agree.
static inline const char *coopvec_w8a8_archive_key(int mblk, bool transB) {
    // transB=1 is the [N, K] row-major layout (W_KN=0, the un-suffixed key);
    // transB=0 is the converter's [K, N] column-major one (W_KN=2, _kn).
    switch (coopvec_mblk_index(mblk)) {
    case 1:
        return transB ? "coopvec_matmul_coopvec_vmm_w8a8_m64"
                      : "coopvec_matmul_coopvec_vmm_w8a8_kn_m64";
    case 2:
        return transB ? "coopvec_matmul_coopvec_vmm_w8a8_m128"
                      : "coopvec_matmul_coopvec_vmm_w8a8_kn_m128";
    default:
        return transB ? "coopvec_matmul_coopvec_vmm_w8a8"
                      : "coopvec_matmul_coopvec_vmm_w8a8_kn";
    }
}

// Image (image2DArray NCHW->RGBA) implementation. Uses cooperative matrix
// extensions on supported GPUs (KHR coop / NV tensorcore).
class MatMulImage : public Operator {
  public:
    MatMulImage(const MatMulImage &) = delete;
    MatMulImage &operator=(const MatMulImage &) = delete;
    MatMulImage(MatMulImage &&) = delete;
    MatMulImage &operator=(MatMulImage &&) = delete;

    // use_tensorcore is accepted for the factory's uniform signature and then
    // IGNORED. It used to pick a host-side schedule (method_), but the image
    // backend has resolved exactly one shader since the archive rework: with no
    // shader symbols linked in, the image MatMul looks up the folder-derived
    // "image_matmul" key like every other op, and the nv/coop image modules are
    // unreachable unless an archive names them (the buffer backend does).
    // Keeping the schedule while the kernel stopped varying with it was a real
    // bug: the coop branch dispatched UP_DIV(n,32) into a 16-wide shader and
    // silently left every column past the first 16 unwritten.
    explicit MatMulImage(int /*use_tensorcore*/ = 0)
        : Operator(OpType::MATMUL,
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
                   sizeof(matmul::GpuMatMulParam)) {}

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // This kernel reads both operands as float or half; a quantized operand
        // has to reach a kernel that dequantizes it first. Silent fallback to
        // the fp32 loader would read payload bytes as exponents.
        for (size_t i = 0; i < inputs.size(); ++i) {
            core::require_float_elem(inputs[i]->elem_kind(), "MatMul",
                                     ("input " + std::to_string(i)).c_str());
        }
        int chan = inputs[0]->get_channel();
        int m = inputs[0]->get_height();
        int n = inputs[1]->get_width();
        int k = inputs[0]->get_width();
        int rank = inputs[0]->num_dims();
        if (rank < 2) {
            // This path takes M and K straight off A's height/width, so a
            // rank-1 (or scalar) A has no M axis: shape[rank - 2] below would
            // write out of bounds. The buffer backend promotes rank-1 operands;
            // the image path does not, so say so loudly rather than corrupt the
            // shape vector.
            throw std::runtime_error(
                "MatMul (image backend) needs rank >= 2 for A, got rank " +
                std::to_string(rank));
        }
        auto shape = inputs[0]->getShape();
        shape[rank - 1] = n;
        shape[rank - 2] = m;
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto t) {
            using T = decltype(t);
            auto outputptr = core::as_tensor<T>(outputs[0]);
            if (outputptr->size() == 0) {
                outputptr->resize(shape);
            }
            auto output_image = outputptr->as_output_image(m_dev_, m_cmd_);
            objs_.emplace_back(output_image);
        });
        for (const auto &input : inputs) {
            dispatch_by_dtype(input->dtype(), [&](auto t) {
                using T = decltype(t);
                auto inputptr = core::as_tensor<T>(input);
                auto input_image = inputptr->as_input_image(m_dev_, m_cmd_);
                objs_.emplace_back(input_image);
                if (typeid(uint16_t) == typeid(T)) {
                    para_.fp32 = 0;
                } else if (typeid(float) == typeid(T)) {
                    para_.fp32 = 1;
                }
            });
        }
        para_.M = m;
        para_.N = n;
        para_.K = k;
        para_.C = chan;
        // Always the 16-wide grid: the image backend resolves exactly one
        // shader ("image_matmul", from shaders/image/matmul.comp), whose
        // local_size_x is 16. This used to branch on a tensorcore/coop schedule
        // and dispatch UP_DIV(n,32) for those, covering only half the columns
        // the workgroups could write — with N=32 the first 16 columns were
        // correct and the rest kept whatever the output buffer held. Shapes
        // with N<=16 were covered by accident, which is why that case alone
        // failed.
        submit(&para_, UP_DIV(n, 16), UP_DIV(m, 16), UP_DIV(chan, 4));
    }

    matmul::GpuMatMulParam para_;
};

// ---------------------------------------------------------------------------
// VKOP_MMPROF=1: split the HOST time of one MatMul execute() into named
// segments, one line per call plus a per-segment total at process exit.
//
// Why: VKOP_OPPROF puts ~3.0 s of the first prefill's record phase inside
// MatMul::execute (169 calls, ~18 ms each) while the same graph re-records in
// 15 ms total at decode. That is a per-op-instance, shape-dependent cost, and
// nothing above says which step pays it: the output/A/B tensor bind (resize,
// allocation, upload), the Metal/CUDA bridge probes, KernelSelect plus
// secondary-pipeline resolution, the push-constant/scratch setup, or the
// dispatch ladder itself. Marks sit only at those boundaries, so with the flag
// off each one is a single predictable branch on an already-cold path.
//
// A mark charges the time SINCE THE PREVIOUS MARK to its segment, so the first
// mark of a call absorbs everything before it. Routes that return early leave
// the remaining segments at zero and dump their tail into the mark the caller
// makes on return (kDispatch), which is why the per-call total is the number to
// compare against opprof, not any single segment.
namespace mmprof {

enum Seg {
    kBind = 0, // output resize + as_storage_buffer for output/A/B (alloc+upload)
    kBridge,   // Metal3 / Metal4 / CUDA bridge probes
    kSelect,   // KernelSelect plan + secondary-pipeline resolution
    kPrep,     // push constants, scratch sizing, SwiGLU/epilogue setup
    kDispatch, // route ladder: descriptor writes, bind, push, dispatch
    kSegCount
};

inline const char *seg_name(int s) {
    static const char *names[kSegCount] = {"bind", "bridge", "select", "prep",
                                          "disp"};
    return names[s];
}

inline bool enabled() {
    // Read once, and read the same way as every other VKOP_* switch: an
    // explicit 0 is off. With "non-empty means on", a VKOP_MMPROF=0 left in a
    // benchmark script would keep the per-call steady_clock::now() it was meant
    // to remove.
    static const bool on = [] {
        const char *e = std::getenv("VKOP_MMPROF");
        return e != nullptr && e[0] != '\0' &&
               !(e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

// Accumulated across calls, so the exit line answers "which segment owns the
// 3 s" without summing 169 lines by hand.
inline double *totals() {
    static double t[kSegCount] = {0};
    return t;
}
inline long &calls() {
    static long c = 0;
    return c;
}

struct Timer {
    double seg[kSegCount] = {0};
    std::chrono::steady_clock::time_point last =
        std::chrono::steady_clock::now();

    void mark(int s) {
        const auto now = std::chrono::steady_clock::now();
        seg[s] += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
    double total() const {
        double t = 0;
        for (int i = 0; i < kSegCount; ++i)
            t += seg[i];
        return t;
    }
};

struct Report {
    ~Report() {
        if (!enabled() || calls() == 0)
            return;
        fprintf(stderr, "[mmprof] TOTAL calls=%ld", calls());
        for (int i = 0; i < kSegCount; ++i)
            fprintf(stderr, " %s=%.1f", seg_name(i), totals()[i]);
        fprintf(stderr, " ms\n");
    }
};
inline void report() {
    static Report r;
    (void)r;
}

} // namespace mmprof

// Buffer (SSBO, compact row-major) implementation. fp32: one thread per
// output element. fp16 with even N: single pass — one thread per output
// half2 word (two adjacent columns, A load shared), packed straight into
// the output. fp16 with odd N: the half2 words straddle row boundaries, so
// fall back to 2-pass (reduce to fp32 scratch + pack pass) with the pack
// pass on a SEPARATE pipeline (buffer_matmul_pack) to avoid Intel ANV
// push-constant interference between dispatches of the same pipeline.
class MatMulBuffer : public BufferFactory {
  public:
    explicit MatMulBuffer(int fp16)
        : BufferFactory(OpType::MATMUL,
                        std::vector<VkDescriptorType>{
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE},
                        sizeof(matmul::GpuMatMulParam), fp16) {
        update_after_bind_ = true;
    }

    // ---- Per-round hot state --------------------------------------------
    // execute()/set_route() touch these on every recorded round, whereas the
    // probed pipeline/descriptor tables and geometry arrays at the tail are
    // reached only on a cold route build or a route change. Declared first
    // after the base so the per-round fields occupy one small contiguous span
    // instead of straddling the cold members (the base Operator is 520 bytes,
    // so this starts at the beginning of the second cache line).
    struct RouteSnap {
        int batch = 0, m = 0, n = 0, k = 0, rep = 0, mid = 0, q = 0;
        bool wide = false, transB = false, valid = false;
    };
    // Per-instance memo for core::select_matmul(). Every call walks the rule
    // table and coopmat_select_smart() allocates candidate vectors; on the
    // repeat-record path (a MatMul that re-records each round) the inputs are
    // identical round after round, including the optimistic-then-withdrawn
    // availability bits, so a tiny keyed cache skips the walk. A few entries
    // cover the optimistic and withdrawn-availability passes of one shape.
    struct PlanCacheEntry {
        core::MatmulShape shape;
        core::MatmulFeatures feat;
        core::MatmulAvailability av;
        core::MatmulKnobs knobs;
        core::MatmulPlan plan;
    };
    matmul::GpuMatMulParam para_;
    std::vector<PlanCacheEntry> plan_cache_;
    std::shared_ptr<VulkanBuffer> scratch_;
    size_t scratch_bytes_ = 0;
    bool scratch_is_level_lease_ = false;
    // SwiGLU-fold scratch: the split-K GEMV's fp32 partials. One 64x64-word
    // slot per (batch, output tile, K slice).
    std::shared_ptr<VulkanBuffer> scratch_da_;
    size_t scratch_da_bytes_ = 0;
    // The down fold's K cut: 2*da_ks_n_ (lo, hi) pairs tiling [0, K_out). The
    // deposit blocks find their own slice from gid.z and the fold pass reduces
    // exactly those slices, so both take the cut from one host-built table.
    // It is a pure function of K_out, which is what lets the record path
    // compare against da_words_hdr_ and skip the rewrite on every later round
    // (a replay round re-runs the recorded dispatches without re-entering this
    // path, so the header has to survive in the buffer).
    int da_ks_n_ = 0;
    std::vector<uint32_t> da_words_hdr_;
    // CUDA bridge split-K counters: one uint32 per 128x128 output tile
    // (ceil(M/128)*(N/128) words), zeroed once at allocation and reset by the
    // kernel's last split after each launch. A dedicated DEVICE-LOCAL buffer
    // (the kernel spins on acquire loads). Grow-only across rounds.
    std::shared_ptr<VulkanBuffer> cuda_ws_;
    size_t cuda_ws_bytes_ = 0;
    // fp8 x fp8 row-quant scratch (--matmul-quant fp8row448): the row-quantized
    // activation (E4M3 [M][K] bytes) and its per-row fp32 scales ([M]). Both
    // are produced by the bridge's vkop_gemm_f8_quant_rows kernel inside the
    // same fallback launch and are only read by the GEMM kernel, so they need
    // no zeroing; grow-only across rounds.
    std::shared_ptr<VulkanBuffer> cuda_a_fp8_;
    size_t cuda_a_fp8_bytes_ = 0;
    std::shared_ptr<VulkanBuffer> cuda_row_scale_;
    size_t cuda_row_scale_bytes_ = 0;
    // Tile-split-K's own K range for THIS dispatch, staged into the scratch
    // header (words 1..3) instead of a push constant: four more ints at the PC
    // tail push sizeof past 128 bytes and collapse the push range (see the
    // assignment site). ks_n <= 1 is the unsplit form.
    int ks_n_ = 0;
    int ks_k0_ = 0;
    int ks_kstop_ = 0;
    // The cut: 2*ks_n_ even-odd pairs (lo, hi) tiling [0, K), written to the
    // scratch header at ks_table_off_ so the deposit pass can find its slice
    // from gid.z. Shape-derived, so a replay round stages the same table an
    // execute round did.
    std::vector<int> ks_slices_;
    size_t ks_table_off_ = 4;
    // The scratch words 0..ks_table_off_ as last staged. A cached replay round
    // re-runs the recorded dispatches without re-entering the record path, so
    // the header must survive in the buffer; comparing against this shadow
    // keeps the rewrite off the steady-state path.
    std::vector<uint32_t> ks_words_;
    // SwiGLU gate/up fold state (see the swiglu attribute and execute()).
    int gelu_ = 0;
    float gelu_c0_ = 0.0f;
    float gelu_c1_ = 0.0f;
    int swiglu_rows_ = 0;
    int swiglu_nup_ = 0;
    int swiglu_gelu_ = 0;
    int hadamard_ = 0;
    // Split-K GEMV geometry, mirrored from the plan so set_route can report
    // the launch dimensions (q, wide, and the grid they produce).
    int route_q_ = 0;
    // Attention QK^T epilogue (folded from a FusedElemwise by the converter):
    // epi_scale_ multiplies every output element, epi_bias_ flags that a bias
    // tensor is appended as inputs[2] and bound at binding 6.
    float epi_scale_ = 1.0f;
    // Per-tensor activation scale of the int8 A tensor consumed by the DP4A
    // route (converter-set "a_scale"; 1.0 for every other route).
    float a_scale_ = 1.0f;
    bool swiglu_ = false;
    bool col_bias_ = false;
    bool swiglu_pack_ = false;
    bool swiglu_coop8_ = false;
    // The generic coopmat route applies silu(g)*u inside its own fp32->half2
    // pack pass (matmul_pack.comp's swiglu mode) instead of a follow-up
    // dispatch: it already writes [rows, 2*n_up] fp32 to the flat scratch.
    bool swiglu_in_pack_ = false;
    bool down_act_ = false;
    // Node attribute bf16_wide: the bf16 B holds |w| > 65504 (or inf/NaN).
    bool bf16_wide_ = false;
    bool transB_ = false; // B laid out as [batch, N, K] (folded Transpose)
    bool epi_bias_ = false;
    // Whether the attribute was present at all. The value alone cannot tell: a
    // graph whose activation absmax happens to be exactly 1.0 sets a_scale=1,
    // and that node is still an int8 A the fold produced.
    bool has_a_scale_ = false;
    // Quantization contract of the node (converter --matmul-quant): 0 = none,
    // 1 = fp8row448 (bf16 activation row-quantized to E4M3, fp8x8 mma with
    // per-row activation scales and bf16 output; swiglu folds in the epilogue).
    // When set, the op is fail-closed: a shape/dtype/attribute that does not
    // meet the contract throws instead of falling to another route.
    int matmul_quant_ = 0;
    // Plan B: fuse the trailing Softmax into this MatMul (online softmax in the
    // kernel). Set by the converter via the "attn_softmax" attribute.
    bool attn_softmax_ = false;
    bool route_wide_ = false;
    std::shared_ptr<VulkanBuffer> swiglu_scratch_;
    // col_bias: the fp32 [N] bias the pack pass adds (null: none).
    std::shared_ptr<VulkanBuffer> swiglu_bias_;
    VkDeviceSize swiglu_scratch_bytes_ = 0;
    std::shared_ptr<VulkanResource> swiglu_out_;
    // Which kernel route the last execute() actually dispatched, and the shape
    // contract it was picked from. Filled at every dispatch site below (the
    // ksplit sub-routes are decided mid-branch, so a top-level flag cannot name
    // them). Cached as a member, not printed, because execute() is skipped on a
    // CACHED replay round: Runtime reads these back per round behind
    // VKOP_MATMUL_ROUTE. See Operator::route_tag.
    // Most tags are static literals (a const char* pointing at one);
    // synthesised tags live in route_tag_buf_ (see set_route_tag()).
    const char *route_tag_ = "";
    char route_tag_buf_[64] = {};
    RouteSnap route_snap_;
    const char *route_snap_tag_ = "";
    std::string route_override_;  // coopmat route: full dispatch context
    // Descriptor writes rebuilt for each dispatch (pack / coop / fused routes).
    std::vector<VkWriteDescriptorSet> ds_writes_;
    // coop_pipeline_ runs the fp16 cooperative-matrix kernel (fp16-in, fp32
    // accumulate -> flat scratch). pack_pipeline_ runs the half2 pack pass.
    // ds_writes_/fillDescriptorWrites fill either pipeline's descriptor set
    // from the same objs_ vector.
    std::unique_ptr<VulkanPipeline> coop_pipeline_;
    VkDescriptorSet coop_ds_[vkop::kInflight] = {nullptr};
    // Workgroup output footprint of the probed coopmat tile (bm = 2*cm,
    // bn = 4*cn): 16x32 for ARL's 8x8x16, 32x64 for Ada's 16x16x16, 32x32 for
    // the 16x8 tiles. Set when coop_pipeline_ is built; the dispatch grid
    // divides M/N by these.
    int coop_bm_ = 16;
    int coop_bn_ = 32;
    // The probed coopmat kernel writes half2 directly to output (no scratch).
    // Matmul_coop.comp's DEFAULT and SPLITK_INWG builds do this; coop16.comp
    // and SPLITK_DEPOSIT/FOLD write fp32 to scratch and need a pack pass.
    bool coop_no_pack_pass_ = false;
    // The probed tile is 16x16x16, the only one with the wider ACC builds in
    // coop_geos_ (they are extra accumulators over one tile, not extra tiles).
    bool coop_acc_geo_ = false;
    // coop_i8_pipeline_ runs the W8A8 SINT8 cooperative-matrix kernel (int8
    // weight x runtime-quantized int8 activation -> flat fp32 scratch). Built
    // only for a tile the device lists; the grid divides M/N by its footprint.
    std::unique_ptr<VulkanPipeline> coop_i8_pipeline_;
    VkDescriptorSet coop_i8_ds_[vkop::kInflight] = {nullptr};
    int coop_i8_bm_ = 16;
    int coop_i8_bn_ = 32;
    // coop_fp8_pipeline_ runs the fp8a8 cooperative-matrix kernel (fp8 weight x
    // GRAPH-PROVIDED fp8 activation -> flat fp32 scratch). Same descriptor
    // layout and pack tail as the int8 sibling; what differs is the operand
    // element type and the fp32 accumulator.
    std::unique_ptr<VulkanPipeline> coop_fp8_pipeline_;
    VkDescriptorSet coop_fp8_ds_[vkop::kInflight] = {nullptr};
    int coop_fp8_bm_ = 32;
    int coop_fp8_bn_ = 64;
    std::unique_ptr<VulkanPipeline> pack_pipeline_;
    std::unique_ptr<VulkanPipeline> pack_bda_pipeline_;
#ifdef VK_EXT_device_generated_commands
    // Destroyed before pack_bda_pipeline_ (declared after it).
    std::unique_ptr<DgcSubmitter> pack_dgc_submitter_;
#endif
    VkDescriptorSet pack_ds_[vkop::kInflight] = {nullptr};

    void release_recorded_bindings(
        std::vector<std::shared_ptr<VulkanResource>> &keep_alive) override {
        BufferFactory::release_recorded_bindings(keep_alive);
        // The pool owns the lease, so dropping it here frees nothing.
        if (scratch_is_level_lease_) {
            scratch_.reset();
            scratch_bytes_ = 0;
            scratch_is_level_lease_ = false;
        }
    }

    // BDA variant: the push constant is already 128 B, so the addresses live
    // in a single table descriptor (see MatMulBdaArgs).
    bool supports_bda_variant() const override { return true; }
    size_t bda_pc_size() const override {
        return sizeof(matmul::GpuMatMulParam);
    }
    std::vector<VkDescriptorType> bda_descriptor_types() const override {
        return {DESCRIPTOR_TYPE_STORAGE};
    }

    // Kernel-route readout for VKOP_MATMUL_ROUTE. Set at each dispatch site in
    // execute(); the tags are the shader family, not the SPIR-V entry name.
    std::string route_tag() const override { return route_tag_; }
    std::string route_info() const override { return format_route_info(); }
    bool has_host_side_effects() const override { return true; }
    void set_runtime_device(const std::shared_ptr<VulkanDevice> &dev,
                            const std::shared_ptr<VulkanCommandPool> &cmdpool,
                            VkPipelineCache cache = VK_NULL_HANDLE) override {
        BufferFactory::set_runtime_device(dev, cmdpool, cache);
        // MoltenVK lists KHR_cooperative_matrix but its SPIR-V -> MSL backend
        // only lowers 8x8 coopmat dims, so the 8x16/16x8 A/B tiles here fail
        // pipeline creation ("MSL cooperative matrices only support 8x8
        // dimensions"). VKOP_NO_COOP=1 skips the coop paths entirely and keeps
        // the reduce fallback usable on such portability drivers.
        const bool coop_disabled = coop_env_off();
        // Two cooperative-matrix backends are compiled into separate shader
        // families: the modern KHR extension (default modules) and the legacy
        // NV extension (-DCOOP_NV). A driver that advertises only the NV
        // extension (NVIDIA L20 / 535.x) SEGFAULTs in vkCreateComputePipelines
        // on KHR-compiled coopmat SPIR-V, so the NV-only device must resolve
        // the _nv module keys and never the KHR ones. Prefer KHR when both
        // extensions are exposed (newer NVIDIA drivers).
        const bool nv_coop = !dev->is_support_cooperate_matrix() &&
                             dev->is_support_nv_coopmat();
        // A class whose NV fp16 coopmat tile measured behind the GEMV/CUDA
        // cascade (H20) keeps the route opt-in only: skip the eager build
        // unless VKOP_FORCE_COOP asks for it. The selector applies the same
        // policy through DeviceProfile::coop_fp16_auto.
        const bool fp16_coop_wanted =
            core::device_profile_for(dev->device_traits()).coop_fp16_auto ||
            core::matmul_knobs().force_coop;
        if (fp16_ != 0 && !coop_pipeline_ && !coop_disabled && fp16_coop_wanted &&
            // Skip the eager build on devices whose coopmat support is
            // nominal only: MoltenVK advertises the feature bool but reports
            // 0 supported stages (see VulkanDevice's feature gate), and its
            // MSL backend only lowers 8x8 coopmat dims, so pipeline creation
            // here would throw and take the whole MatMul down with it.
            (dev->is_support_cooperate_matrix() || nv_coop)) {
            // fp16 cooperative-matrix kernel: a single dispatch reads fp16 A/B
            // from SSBO, accumulates in fp32 via a subgroup MMA
            // (coopMatMulAdd), and writes FLAT fp32 results to the scratch
            // buffer (binding 3). A separate pack pass (pack_pipeline_ below)
            // then repacks adjacent flat element pairs into packed half2 words
            // — kept as a distinct flat pass because when N is odd one output
            // word straddles two rows (element 2w+1 of word w is the next row's
            // col 0), and in-shader (col, col+1) packing would zero-fill the
            // straddling half and clobber the next row's first element. The
            // pipeline's descriptor set declares 7 bindings to match the
            // quantized-weight layouts: only 0-3 are read, 4-5 are
            // bound-but-unused (filled from the same objs_ vector as every
            // other MatMul pipeline).
            //
            // Which tile the kernel declares is probed, not assumed: the KHR
            // property list is the only source of truth for whether an MMA
            // shape works, and a shape the device does not list is NOT a safe
            // fallback -- NVIDIA Ada validates the 8x8x16 pipeline and then
            // makes coopMatMulAdd return zeros (all-zero logits, no error).
            // build_coop_pipeline() walks kFp16Modules largest-tile first,
            // keeps only shapes the device lists, and skips a module whose
            // bytes this archive lacks or whose pipeline the driver rejects.
            // No listed shape -> no coopmat path, and the tiled/ksplit
            // kernels below take over.
            int bm = 0;
            int bn = 0;
            bool tile16 = false;
            bool writes_scratch = true;  // default: coop16 writes scratch
            std::vector<ProbedModule> extra;
            coop_fp16_alts_.clear();
            coop_fp16_alts_owner_.clear();
            auto build_fp16 = [&](const auto &mods, bool is_nv) {
                return build_coop_pipeline(mods, 0, cache, bm, bn, tile16,
                                           writes_scratch, &extra,
                                           primary_coop_key_, is_nv);
            };
            auto pipe = nv_coop ? build_fp16(kNvFp16Modules, true)
                                : build_fp16(kFp16Modules, false);
            if (pipe) {
                coop_pipeline_ = std::move(pipe);
                coop_bm_ = bm;
                coop_bn_ = bn;
                // The larger ACC geometries and SELF_PACK epilogue are
                // KHR-only modules (coop_geo_pipeline checks the KHR tile),
                // so an NV primary must not advertise tile16 to the dispatch.
                coop_acc_geo_ = tile16 && !nv_coop;
                coop_no_pack_pass_ = !writes_scratch;
                for (auto &ds : coop_ds_) {
                    ds = coop_pipeline_->allocDescriptorSets();
                }
                // Store every additional fp16 variant the probe found —
                // dispatch-time tile selection (MatmulPlan::bm/bn from
                // KernelSelect's smart selector) picks among them. Each
                // needs its own descriptor sets because VulkanPipeline owns
                // its pipeline layout, even though the layouts are byte-
                // compatible across variants.
                for (auto &e : extra) {
                    CoopAltVariant alt;
                    alt.pipe = e.pipe.release();
                    alt.bm = e.bm;
                    alt.bn = e.bn;
                    alt.writes_scratch = e.writes_scratch;
                    alt.key = e.key;
                    alt.bda_owner = std::move(e.bda_pipe);
                    alt.bda_pipe = alt.bda_owner.get();
                    alt.bda_ds = e.bda_ds;
                    for (auto &ds : alt.ds) {
                        ds = alt.pipe->allocDescriptorSets();
                    }
                    coop_fp16_alts_owner_.push_back(
                        std::unique_ptr<VulkanPipeline>(alt.pipe));
                    coop_fp16_alts_.push_back(std::move(alt));
                }
            }
        }
        // BDA counterpart of the PRIMARY coop pipeline (same module key + _bda,
        // same geometry). Alternative tile geometries get their own BDA pipes
        // in build_coop_pipeline; all of them share one table buffer.
        if (coop_pipeline_ && bda_ready() && primary_coop_key_ &&
            !coop_bda_pipeline_) {
            coop_bda_pipeline_ = make_coop_bda_pipe(
                std::string(primary_coop_key_) + "_bda", coop_bda_ds_);
        }
        if (fp16_ != 0 && !coop_i8_pipeline_ &&
            (dev->is_support_cooperate_matrix() || nv_coop)) {
            // W8A8 cooperative-matrix kernel: int8 weight bytes x an int8
            // activation the kernel quantizes itself (per output row, see the
            // shader header), accumulated in int32 by the SINT8 subgroup MMA.
            // Same probe as the fp16 side, against kI8Modules: only a tile the
            // device lists is built. That distinction is load-bearing -- Ada
            // lists 16x16x32 and not 8x8x32, and the ARL 8x8x32 kernel it
            // used to get compiles there and returns zeros.
            int bm = 0;
            int bn = 0;
            bool tile16 = false;
            bool writes_scratch = true;
            const char *i8_key = nullptr;
            auto build_i8 = [&](const auto &mods, bool is_nv) {
                return build_coop_pipeline(mods, 1, cache, bm, bn, tile16,
                                           writes_scratch, nullptr, i8_key,
                                           is_nv);
            };
            auto pipe = nv_coop ? build_i8(kNvI8Modules, true)
                                : build_i8(kI8Modules, false);
            if (pipe) {
                coop_i8_pipeline_ = std::move(pipe);
                coop_i8_bm_ = bm;
                coop_i8_bn_ = bn;
                for (auto &ds : coop_i8_ds_) {
                    ds = coop_i8_pipeline_->allocDescriptorSets();
                }
                if (bda_ready() && i8_key) {
                    // Same specialization as the descriptor module: the BDA
                    // twin must see the identical shared row strides.
                    std::vector<int32_t> i8_spec_vals;
                    const bool spec_ok = matmul::i8_stride_spec(
                        m_dev_->device_traits(), coop_i8_bn_, &i8_spec_vals);
                    coop_i8_bda_pipeline_ = make_coop_bda_pipe(
                        std::string(i8_key) + "_bda", coop_i8_bda_ds_,
                        spec_ok ? &i8_spec_vals : nullptr);
                }
            }
        }
        if (fp16_ != 0 && !coop_fp8_pipeline_ &&
            dev->is_support_cooperate_matrix() &&
            m_dev_->device_traits().shader_float8_coopmat) {
            // fp8a8 cooperative-matrix kernel: E4M3/E5M2 weight x E4M3/E5M2
            // activation, fp32 accumulator. One tile on every device measured
            // (16x16x32), so unlike the int8 probe there is no ladder -- but
            // the entry list still carries both formats and the probe resolves
            // which the device lists.
            //
            // The traits gate is the fp8 MMA half specifically: a device with
            // Float8EXT but no fp8 cooperative matrix would reject the module
            // at pipeline creation (OpCapability Float8CooperativeMatrixEXT is
            // module-wide), so building it there would be wasted work and a
            // confusing rejection log.
            int bm = 0;
            int bn = 0;
            bool tile16 = false;
            bool writes_scratch = true;
            const char *fp8_key = nullptr;
            // Both fp8 formats are separate MODULES (the kernel's FP8_T is
            // fixed at build time), and which one a node needs is a property of
            // its TENSORS, not of the device -- so both have to survive the
            // probe. `build_coop_pipeline` keeps only the first accepted entry
            // as `first` and pushes the rest into `extra`, and kFp8Modules
            // lists E4M3 first, so without collecting `extra` an E5M2 model
            // would find no pipeline and the dispatch would throw. Keep the
            // two side by side and pick per node.
            std::vector<ProbedModule> fp8_extra;
            auto fp8_pipe = build_coop_pipeline(kFp8Modules, 2, cache, bm, bn,
                                                tile16, writes_scratch,
                                                &fp8_extra, fp8_key);
            if (fp8_pipe) {
                // The primary module decides the geometry (both entries are
                // 16x16x32 today, so this is the same tile either way).
                coop_fp8_bm_ = bm;
                coop_fp8_bn_ = bn;
                const bool primary_e5m2 =
                    fp8_key != nullptr && std::strstr(fp8_key, "e5m2") != nullptr;
                // Take whichever format the primary module is; if it is E4M3,
                // look for a probed E5M2 sibling to serve those models.
                std::unique_ptr<VulkanPipeline> e5m2_pipe;
                std::unique_ptr<VulkanPipeline> e5m2_bda;
                VkDescriptorSet e5m2_bda_ds = VK_NULL_HANDLE;
                for (auto &e : fp8_extra) {
                    if (e.key && std::strstr(e.key, "e5m2")) {
                        e5m2_pipe = std::move(e.pipe);
                        e5m2_bda = std::move(e.bda_pipe);
                        e5m2_bda_ds = e.bda_ds;
                    }
                }
                if (primary_e5m2) {
                    coop_fp8_pipeline_ = std::move(fp8_pipe);
                    coop_fp8_e5m2_ = true;
                    coop_fp8_bda_pipeline_ = std::move(e5m2_bda);
                    coop_fp8_bda_ds_ = e5m2_bda_ds;
                    // An E4M3 sibling, if any, is unusable by the same logic;
                    // drop it (its destructor runs with `fp8_extra`).
                } else {
                    coop_fp8_pipeline_ = std::move(fp8_pipe);
                    coop_fp8_e5m2_ = false;
                    if (bda_ready() && fp8_key) {
                        std::vector<int32_t> fp8_spec_vals;
                        const bool spec_ok = matmul::i8_stride_spec(
                            m_dev_->device_traits(), coop_fp8_bn_,
                            &fp8_spec_vals);
                        coop_fp8_bda_pipeline_ = make_coop_bda_pipe(
                            std::string(fp8_key) + "_bda", coop_fp8_bda_ds_,
                            spec_ok ? &fp8_spec_vals : nullptr);
                    }
                    // The E5M2 sibling, kept for nodes whose tensors are E5M2.
                    if (e5m2_pipe) {
                        coop_fp8_e5m2_pipeline_ = std::move(e5m2_pipe);
                        coop_fp8_e5m2_bda_pipeline_owner_ = std::move(e5m2_bda);
                        coop_fp8_e5m2_bda_ds_ = e5m2_bda_ds;
                    }
                }
                for (auto &ds : coop_fp8_ds_) {
                    ds = coop_fp8_pipeline_->allocDescriptorSets();
                }
                if (coop_fp8_e5m2_pipeline_) {
                    for (auto &ds : coop_fp8_e5m2_ds_) {
                        ds = coop_fp8_e5m2_pipeline_->allocDescriptorSets();
                    }
                }
                if (const char *log = std::getenv("VKOP_COOP_DEBUG")) {
                    std::fprintf(stderr,
                                 "[coop_fp8] primary=%s e5m2_sibling=%s\n",
                                 fp8_key ? fp8_key : "(none)",
                                 coop_fp8_e5m2_pipeline_ ? "yes" : "no");
                    (void)log;
                }
            }
        }
        if (fp16_ != 0 && !pack_pipeline_) {
            // Pack pass: reads flat fp32 from scratch, packs half2 to output.
            // Separate pipeline to avoid Intel ANV push-constant interference
            // between the coopmat dispatch and the pack dispatch.
            bool use_uab = update_after_bind_ &&
                           dev->is_support_descriptor_update_after_bind();
            // Same binding count as the reduce pipeline: the pack set is filled
            // straight from objs_, so the two layouts must have the same slots
            // even though the pack shader only reads scratch and writes out.
            auto pack = resolve_spv("buffer_matmul_pack");
            pack_pipeline_ = std::make_unique<VulkanPipeline>(
                dev->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(MatMulPackPC), pack.first, static_cast<int>(pack.second),
                use_uab, 0, cache);
            for (auto &ds : pack_ds_) {
                ds = pack_pipeline_->allocDescriptorSets();
            }
        }
        if (fp16_ != 0 && bda_ready() && !pack_bda_pipeline_) {
            try {
                auto spv = resolve_spv("buffer_matmul_pack_bda");
                pack_bda_pipeline_ = std::make_unique<VulkanPipeline>(
                    dev->getLogicalDevice(), std::vector<VkDescriptorType>{},
                    sizeof(MatMulPackBdaPC), spv.first,
                    static_cast<int>(spv.second), /*update_after_bind=*/false,
                    0, cache, nullptr,
                    dev->is_support_device_generated_commands());
            } catch (const std::exception &) {
                pack_bda_pipeline_.reset();
            }
        }
        // SK_LASTBLOCK pipelines: per-cs precompiled variants (SK_CS baked in)
        // avoid glslc's register-allocator bug. Only probed on devices that
        // list a >= 16x16x16 MMA shape (Ada) — Intel ARL only lists 8x8x16 and
        // its ANV driver SIGSEGVs on every SkLast SPIR-V variant at pipeline
        // create time, inside the driver (not C++ exceptions try-catch can
        // recover from). SkLast dispatch also requires the coop16 pipeline
        // (matmul_coop16.comp) which ARL does not build, so ARL would never
        // reach this path anyway.
        if (fp16_ != 0 && !coop_disabled &&
            dev->is_support_cooperate_matrix() &&
            m_dev_->supports_coopmat_fp16_tile(16, 16, 16) &&
            sklast_fp32_pipes_.empty()) {
            bool use_uab = update_after_bind_ &&
                           dev->is_support_descriptor_update_after_bind();
            std::vector<VkDescriptorType> sklast_types{
                DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                DESCRIPTOR_TYPE_STORAGE};
            // List of (cs, fp32_key, half2_key) to try. cs=0 means default.
            // NOTE: cs=2/4/8 precompiled variants currently crash Intel ARL's
            // ANV driver at pipeline-create time (SIGSEGV inside the driver,
            // not a C++ exception try-catch can recover from). Keep cs=1
            // (the default, SK_CS baked in as 1 — full-K path) so SkLast
            // dispatches still run; the deeper splits are gated off at the
            // selector anyway (SplitK dispatch path not wired).
            struct SkLastKey { int cs; const char *fp32; const char *half2; };
            SkLastKey keys[] = {
                { 1, "buffer_matmul_coop16_sklast_fp32",
                    "buffer_matmul_coop16_sklast" },
            };
            for (auto &k : keys) {
                // Try fp32 first (always usable)
                try {
                    auto spv = resolve_spv(k.fp32);
                    sklast_fp32_pipes_[k.cs] = std::make_unique<VulkanPipeline>(
                        dev->getLogicalDevice(), sklast_types,
                        sizeof(matmul::GpuMatMulParam), spv.first,
                        static_cast<int>(spv.second), use_uab, 0, cache);
                    std::fprintf(stderr, "[vkop] sklast_fp32 cs=%d pipeline init OK\n", k.cs);
                } catch (const std::exception &e) {
                    // fp32 variant unavailable — that cs value won't be usable
                    std::fprintf(stderr, "[vkop] sklast_fp32 cs=%d not found (%s)\n",
                                 k.cs, e.what());
                    continue;
                }
                // BDA counterpart of this cs variant. Only the fp32 modules
                // ship BDA bytes (the half2 builds were dropped from CMake),
                // so a half2 dispatch always stays descriptor-backed.
                if (bda_ready()) {
                    auto &b = sklast_fp32_bda_[k.cs];
                    b.owner = make_coop_bda_pipe(
                        std::string(k.fp32) + "_bda", b.ds);
                }
                // Try half2 variant (bonus)
                try {
                    auto spv = resolve_spv(k.half2);
                    sklast_half2_pipes_[k.cs] = std::make_unique<VulkanPipeline>(
                        dev->getLogicalDevice(), sklast_types,
                        sizeof(matmul::GpuMatMulParam), spv.first,
                        static_cast<int>(spv.second), use_uab, 0, cache);
                    std::fprintf(stderr, "[vkop] sklast_half2 cs=%d pipeline init OK\n", k.cs);
                } catch (...) {
                    // half2 optional — only fp32 needed
                }
            }
            // Alloc descriptor sets from the first available fp32 pipeline
            // (all share the same 7-binding layout).
            for (auto &ds : sklast_fp32_ds_) ds = nullptr;
            for (auto &ds : sklast_half2_ds_) ds = nullptr;
            if (!sklast_fp32_pipes_.empty()) {
                auto &first_fp32 = sklast_fp32_pipes_.begin()->second;
                for (auto &ds : sklast_fp32_ds_) {
                    ds = first_fp32->allocDescriptorSets();
                }
            }
            if (!sklast_half2_pipes_.empty()) {
                auto &first_h2 = sklast_half2_pipes_.begin()->second;
                for (auto &ds : sklast_half2_ds_) {
                    ds = first_h2->allocDescriptorSets();
                }
            }
        }
        // Build the one-descriptor address table once; its binding is stable
        // across recordings.
        ensure_bda_table();
    }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("transB") != attributes.end()) {
            transB_ = std::stol(attributes.at("transB")) != 0;
        }
        if (attributes.find("epi_scale") != attributes.end()) {
            epi_scale_ = std::stof(attributes.at("epi_scale"));
        }
        // Activation scale for the int8 x int8 DP4A route. The kernel folds it
        // into the epilogue (acc * a_scale * weight_scale); this is the only
        // consumer of the attribute, so it never touches a float route.
        if (attributes.find("a_scale") != attributes.end()) {
            a_scale_ = std::stof(attributes.at("a_scale"));
            has_a_scale_ = true;
        }
        if (attributes.find("epi_bias") != attributes.end()) {
            epi_bias_ = std::stol(attributes.at("epi_bias")) != 0;
        }
        if (attributes.find("attn_softmax") != attributes.end()) {
            attn_softmax_ = std::stol(attributes.at("attn_softmax")) != 0;
        }
        // Per-output-column bias of a quantized weight (the converter's
        // MatMul -> Add(bias[N]) fold): inputs are [A, B, bias, scale], the
        // Gemm convention, so the scale sits at index 3. Added to the scaled
        // product before a SwiGLU epilogue. Not the attention epi_bias above.
        auto cb = attributes.find("col_bias");
        if (cb != attributes.end() && !cb->second.empty()) {
            auto list = parse_attr_list<int>(cb->second);
            col_bias_ = !list.empty() ? list[0] != 0 : std::stol(cb->second) != 0;
        }
        // MatMul quantization contract (converter --matmul-quant): only
        // "fp8row448" selects the fp8 x fp8 CUDA arm, "off"/"0" leaves the
        // node on the ordinary routes, anything else is rejected here.
        if (attributes.find("matmul_quant") != attributes.end()) {
            const std::string &v = attributes.at("matmul_quant");
            if (v == "fp8row448") {
                matmul_quant_ = 1;
            } else if (v == "off" || v == "0") {
                matmul_quant_ = 0;
            } else {
                throw std::runtime_error(
                    "MatMul: matmul_quant='" + v +
                    "' is not a known quantization contract (expected "
                    "fp8row448)");
            }
        }
        if (const char *e = getenv("VKOP_MATMUL_QUANT")) {
            // A/B escape hatch: 0 forces the ordinary routes off the fp8 one.
            if (e[0] == '0') matmul_quant_ = 0;
        }
        auto da = attributes.find("down_act");
        if (da != attributes.end() && !da->second.empty()) {
            // The converter writes this attribute as a bare integer rather
            // than the bracketed list parse_attr_list wants: a 1-element ints
            // list stores as the scalar "1", and a bare list parses to empty
            // instead of throwing. Accept both spellings so an exporter node
            // and a hand-built test node agree.
            const std::string &raw = da->second;
            auto list = parse_attr_list<int>(raw);
            down_act_ = !list.empty() ? list[0] != 0 : std::stol(raw) != 0;
        }
        // SwiGLU gate/up fold (fuse_swiglu_gate_up): B is Wg and Wu
        // interleaved four columns at a time, [K, 2*N_up] as
        // g0 g1 g2 g3 u0 u1 u2 u3 g4 ..., and the output is
        // silu(x . Wg) * (x . Wu), [.., N_up]. Same bare-int spelling as
        // down_act.
        auto sw = attributes.find("swiglu");
        if (sw != attributes.end() && !sw->second.empty()) {
            auto list = parse_attr_list<int>(sw->second);
            swiglu_ = !list.empty() ? list[0] != 0 : std::stol(sw->second) != 0;
        }
        // bf16 B with at least one element past fp16's range (the converter's
        // bit scan, or LoadModel's for a file written without it). Keeps the
        // fp16-staging tile routes away (core::MatmulFeatures::bf16_wide and
        // coop8_eligible). Same bare-int spelling as down_act; inert unless B
        // is actually bf16.
        // B is the normalized regular Hadamard of order 256 (the converter's
        // fuse_hadamard_matmul checks the values): run hadamard256.comp's fast
        // transform on A instead of the GEMM. A model without that key keeps
        // the GEMM, which computes the same product.
        auto hd = attributes.find("hadamard");
        if (hd != attributes.end() && !hd->second.empty()) {
            auto list = parse_attr_list<int>(hd->second);
            hadamard_ = !list.empty() ? list[0] : std::stoi(hd->second);
        }
        auto bw = attributes.find("bf16_wide");
        if (bw != attributes.end() && !bw->second.empty()) {
            auto list = parse_attr_list<int>(bw->second);
            bf16_wide_ =
                !list.empty() ? list[0] != 0 : std::stol(bw->second) != 0;
        }
        // GELU epilogue fold (fuse_gelu_into_matmul): the pack pass applies
        // 0.5*x*(1+tanh(c0*(x + c1*x^3))) (gelu=1) or 0.5*x*(1+erf(x/c0))
        // (gelu=2) after the column bias. Same bare-int spelling as swiglu;
        // the constants ride in gelu_c0 / gelu_c1 as the exact float strings
        // the converter took from the FusedElemwise program it replaced.
        auto ge = attributes.find("gelu");
        if (ge != attributes.end() && !ge->second.empty()) {
            auto list = parse_attr_list<int>(ge->second);
            gelu_ = !list.empty() ? list[0] : std::stoi(ge->second);
        }
        auto gc0 = attributes.find("gelu_c0");
        if (gc0 != attributes.end() && !gc0->second.empty()) {
            gelu_c0_ = std::stof(gc0->second);
        }
        auto gc1 = attributes.find("gelu_c1");
        if (gc1 != attributes.end() && !gc1->second.empty()) {
            gelu_c1_ = std::stof(gc1->second);
        }
    }

  private:
    struct alignas(16) MatMulPackPC {
        int total;
        // SwiGLU gate/up fold: when nonzero the scratch holds the plain
        // [rows, 2*n_up] product and this pass applies silu(g)*u. `rows` is
        // batch*m, `n_up` the folded output width (total == rows * n_up).
        int swiglu;
        int rows;
        int n_up;
    };

    // BDA pack: two direct addresses fit in the PC (16 B scalars + 16 B).
    struct alignas(16) MatMulPackBdaPC {
        MatMulPackPC base;
        VkDeviceAddress out_addr;
        VkDeviceAddress scratch_addr;
    };
    static_assert(sizeof(MatMulPackBdaPC) == 32, "MatMulPackBdaPC drift");

    // VKOP_MMPROF state. Null unless the flag is on, so every mark below is one
    // branch on a path that already touches m_cmd_/pipeline state.
    mmprof::Timer *mmprof_ = nullptr;
    int mmprof_shape_[3] = {0, 0, 0}; // m, n, k of the call being timed
    std::string mmprof_route_;

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // Constructed only when the flag is on: Timer's first act is a
        // steady_clock::now(), and this is the per-MatMul hot path -- with the
        // flag off it must stay one predictable branch on a null member.
        std::optional<mmprof::Timer> mmprof;
        if (mmprof::enabled()) {
            mmprof.emplace();
            mmprof_ = &*mmprof;
            mmprof_route_.clear();
            mmprof::report();
        }
        // Charges the route ladder (and any segment an early-returning route
        // skipped over) to kDispatch, then reports. Shared by the hadamard
        // short-circuit and the normal exit so neither route vanishes from the
        // totals.
        auto finish_prof = [&]() {
            if (!mmprof_) return;
            mmprof_->mark(mmprof::kDispatch);
            double *tot = mmprof::totals();
            for (int i = 0; i < mmprof::kSegCount; ++i)
                tot[i] += mmprof_->seg[i];
            mmprof::calls()++;
            fprintf(stderr,
                    "[mmprof] %-24s %-18s m=%-4d n=%-5d k=%-5d bind=%6.2f "
                    "bridge=%5.2f select=%6.2f prep=%6.2f disp=%6.2f "
                    "total=%6.2f ms\n",
                    get_name().c_str(), mmprof_route_.c_str(), mmprof_shape_[0],
                    mmprof_shape_[1], mmprof_shape_[2],
                    mmprof_->seg[mmprof::kBind], mmprof_->seg[mmprof::kBridge],
                    mmprof_->seg[mmprof::kSelect], mmprof_->seg[mmprof::kPrep],
                    mmprof_->seg[mmprof::kDispatch], mmprof_->total());
            mmprof_ = nullptr;
        };
        swiglu_pack_ = false;
        if (hadamard_ == 256 && try_hadamard(inputs, outputs)) {
            if (mmprof_) mmprof_route_ = "hadamard";
            finish_prof();
            return;
        }
        execute_core(inputs, outputs);
        // A swiglu op whose route has no swiglu epilogue wrote the plain
        // interleaved product to swiglu_scratch_; finish it here.
        if (swiglu_pack_) {
            objs_[0] = swiglu_out_;
            submit_swiglu_pack();
        }
        finish_prof();
    }

    void execute_core(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) {
        // Host work here is only the split-K / down-act control header upload
        // (a recorded vkCmdUpdateBuffer), and even that is suppressed unless
        // the cut actually changed. Default to "no host work" and flip it at
        // the two sites that really write; a segment holding a plain MatMul is
        // then replayable.
        set_did_host_work_last_round(false);
        // An EMPTY output (M == 0 or N == 0) has nothing to compute, and an
        // epilogue that owns a scratch buffer cannot be served here: the
        // col_bias pack pass sizes its scratch from batch*m*n, so it would ask
        // Vulkan for a 0-byte buffer and the allocation fails. A graph hands
        // this shape to a MatMul whenever an upstream tile-merging op rounds
        // to nothing -- the vision tower's deepstack merger at a 1-patch image
        // (a 2x2 merge over one token) is the one measured. The unfolded graph
        // never saw it because the trailing Add was a no-op on an empty
        // tensor; folding the Add onto the MatMul moved the shape here.
        //
        // Only the CONTRACTED-away axes count: a zero in K is not empty, it is
        // a zero product ([M, 0] x [0, N] = zeros [M, N]), so this tests the M
        // and N axes alone and leaves that case to the normal ladder.
        if (inputs.size() > 1 && inputs[0] && inputs[1]) {
            const auto a_dims = inputs[0]->dims();
            const auto b_dims = inputs[1]->dims();
            // M is A's CONTRACTED-adjacent axis (the last one before K), N is
            // B's last axis (or first under transB).
            const int a_m = a_dims.size() < 2 ? 0 : a_dims[a_dims.size() - 2];
            const int b_n = b_dims.empty() ? 0
                          : (transB_ ? b_dims.front() : b_dims.back());
            if (a_dims.size() >= 2 && b_dims.size() >= 2 &&
                (a_m == 0 || b_n == 0)) {
                // Size the output to the shape the graph declared before
                // returning: every downstream op reads getShape() to size
                // itself, so an empty [0, N] output must still BE [0, N] to
                // its consumer. Only the tensor's metadata changes -- there are
                // no elements to write.
                if (!outputs.empty() && outputs[0]) {
                    std::vector<int> shape(a_dims.begin(), a_dims.end() - 1);
                    shape.back() = transB_ ? b_dims.front() : b_dims.back();
                    if (swiglu_) shape.back() /= 2;
                    const auto o_dims = outputs[0]->dims();
                    const bool same_shape = o_dims.size() == shape.size() &&
                        std::equal(o_dims.begin(), o_dims.end(), shape.begin());
                    if (!same_shape) {
                        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
                            using T = decltype(dummy);
                            auto o = core::as_tensor<T>(outputs[0]);
                            if (o->size() == 0) {
                                o->resize(shape);
                            } else {
                                o->reshape_view(shape);
                            }
                        });
                    }
                }
                set_route("empty", 1, a_m, b_n, 0, 1);
                return;
            }
        }
        // Element formats. A and the output must be float or half; B may also
        // be a quantized weight, in which case the graph carries its dequant
        // scale as the last input — the same appended-scale convention the
        // optimizer and Conv2d use:
        //   fp32/fp16 : [A, B]
        //   int8/fp8  : [A, B_byte, scale(N)]             one scale per column
        //   int4 / nf4 : [A, B_4bit, scale(n_groups*N)]  one per (K group,
        //   column)
        //   nvfp4      : [A, B_4bit, block_scale, global_scale], block_scale
        //   being one fp8 E4M3 byte per (16-value K block, column) and
        //   global_scale one fp32 for the whole tensor — the format's two scale
        //   levels, both carried as tensors so neither has to be read back.
        // Everything else fails here instead of being handed to a float loader,
        // which would read a quantized payload's bytes as exponents and return
        // a plausible wrong answer.

        // Weight-residency hit-rate profiling (VKOP_WEIGHT_PROF). Signalled
        // here, at the top of the launcher, rather than at the bind site: under
        // graph submit (the default) Operator::onExecute runs this via its
        // graph_cmd_ branch, which clears objs_ and never repopulates it with a
        // weight we could read back. inputs[1] is the B operand on every path
        // (fp32/fp16 weights and quantized payloads alike; the dequant scales
        // follow it), so it is the one place a weight is visible to both modes.
        if (bind_prof_enabled_ && bind_prof_hook_ && inputs.size() > 1 &&
            inputs[1]) {
            bind_prof_hook_({nullptr, nullptr, inputs[1]->gpu_buffer()});
        }

        // K-major affine low-bit weights (kq2/kq3/kq4) have their own layout,
        // scale table and kernels; none of the gates below apply to them.
        if (inputs.size() > 1 && inputs[1] &&
            core::elem_kind_kmajor(inputs[1]->elem_kind())) {
            execute_lowbit(inputs, outputs);
            return;
        }
        const core::ElemKind bkind = inputs.size() > 1
                                         ? inputs[1]->elem_kind()
                                         : core::ElemKind::kInvalid;
        const bool weight_int8 = bkind == core::ElemKind::kInt8;
        const bool weight_fp8 = bkind == core::ElemKind::kFloat8E4M3FN ||
                                bkind == core::ElemKind::kFloat8E5M2;
        // A bf16 weight is a real 16-bit float with fp16's packing, so it takes
        // the fp16 [A, B] contract and the fp16 kernels; only the B unpack
        // differs (para_.bf16). It is not a quantized payload: no scale input.
        const bool weight_bf16 = bkind == core::ElemKind::kBFloat16;
        // int8 and fp8 are one byte per value and scale per column, so they
        // share every gate, every kernel and the scale-length check below.
        const bool weight_byte = weight_int8 || weight_fp8;
        const bool weight_nf4 = bkind == core::ElemKind::kNF4;
        const bool weight_int4 = bkind == core::ElemKind::kInt4;
        const bool weight_nvfp4 = bkind == core::ElemKind::kFloat4E2M1;
        // An unsigned 4-bit weight: the same packing, the same per-group fp32
        // scale table and the same kernels as int4, with the nibble read as
        // [0, 15] instead of [-8, 7]. Nothing about the geometry changes, so it
        // joins weight_4bit and rides every gate below unchanged.
        const bool weight_uint4 = bkind == core::ElemKind::kUint4;
        // NVFP4 packs its nibbles exactly like int4 and nf4 and walks K in
        // groups like both, so it shares those gates; what differs is the
        // nibble's meaning and a two-level, partly fp8 scale table — checked
        // separately below rather than folded into the shared ones.
        const bool weight_4bit =
            weight_nf4 || weight_int4 || weight_nvfp4 || weight_uint4;
        // The DP4A route (opt-in, VKOP_DP4A) is the ONLY MatMul shape whose A
        // operand is int8: the kernel consumes both sides as packed bytes and
        // accumulates in int32. Everything else still requires a float A, and
        // that guard is deliberately kept -- it is what stops a quantized
        // operand from reaching a kernel that would read its bytes as
        // exponents. The relaxation is therefore not "allow int8"; it is
        // "allow int8 when this node could be the W8A8 route", and the plan is
        // re-checked below: if selection did not choose kKsplitW8A8Dp4a (the
        // module is missing, the device lacks the feature, K is past the int32
        // ceiling, ...), the int8 A is rejected rather than handed to a float
        // kernel.
        const bool a_int8_raw =
            inputs[0]->elem_kind() == core::ElemKind::kInt8;
        // An fp8 ACTIVATION, the fp8a8 counterpart of a_int8_raw: the converter
        // folded a QuantizeLinear whose output is FLOAT8E4M3FN/E5M2 into this
        // node, so A is a byte tensor only the fp8 cooperative-matrix kernel can
        // read. There is NO float fallback for it -- unlike the int8 fold, the
        // converter does not keep the pre-quantization tensor as a trailing
        // input, because fp8's dynamic range makes the fp8 A the intended
        // operand on every round (decode and prefill alike), not a decode-only
        // special case. So a node with an fp8 A must reach kCoopmatFp8 or throw.
        const bool a_fp8_raw = inputs[0]->elem_kind() ==
                                   core::ElemKind::kFloat8E4M3FN ||
                               inputs[0]->elem_kind() ==
                                   core::ElemKind::kFloat8E5M2;
        // A --w8a8 node carries the fp16 tensor its QuantizeLinear consumed as
        // a TRAILING input, so a shape the DP4A gate cannot serve still has a
        // float A to run the ordinary kernels with. That gate (batch*m <= 8)
        // is the exact case this exists for: the DP4A GEMV reads the whole
        // weight once per output row, so a prefill chunk would multiply the
        // weight traffic by its row count -- prefill must stay on the float
        // kernels and only decode takes the int8 route. Require the same rank
        // and element count so the substitution cannot change m/k/n.
        const bool a_fallback_ok =
            a_int8_raw && inputs.size() == 4 && inputs[3] != nullptr &&
            core::is_float_elem(inputs[3]->elem_kind()) &&
            dims_equal(inputs[3].get(), inputs[0].get());
        // Which input the kernels bind as A this round. Stays 0 (the int8 one)
        // while DP4A is reachable; see the fallback switch after selection.
        int a_index = 0;
        // Switch to the float fallback only when NOTHING can consume an int8 A.
        // Two routes can: the DP4A pair, and the cm2 int8 kernel -- which was
        // keyed on VKOP_CM2 but could never be reached, because this test only
        // asked about dp4a. With VKOP_CM2 set and VKOP_DP4A unset the fallback
        // was taken unconditionally and every int8 gate downstream saw a float
        // activation: the route was unreachable however its own predicate was
        // written, and the symptom was a silent slide onto the fp32 tile.
        const bool any_int8_route = (core::matmul_knobs().dp4a_enabled ||
                                     core::cm2_i8_route_offered(
                                         m_dev_->device_profile(),
                                         core::matmul_knobs())) &&
                                    weight_int8;
        if (a_int8_raw && a_fallback_ok && !any_int8_route) {
            a_index = 3;
        }
        const bool a_int8 = a_int8_raw && a_index == 0;
        // "Some int8-A route may serve this node" -- the guard for the
        // require_float_elem check below, not a routing decision. It has to
        // name every route that can read an int8 A, or the check fires on a
        // node one of them was about to take: with VKOP_CM2 on and VKOP_DP4A
        // off this was false and the op threw before selection ever ran.
        const bool a_int8_candidate = a_int8 && weight_int8 && any_int8_route;
        // The fp8 counterpart of the guard above. An fp8 A is legal on exactly
        // one route, and only when it is paired with an fp8 weight -- so the
        // pair is what the guard asks, not the A alone (an fp8 A with an fp16
        // weight has no kernel at all and must fail here rather than reach a
        // loader that would read its bytes as halves).
        const bool a_fp8_candidate = a_fp8_raw && weight_fp8;
        // A bf16 ACTIVATION (--act bf16). Operator::onExecute has
        // already held every float operand of this node to bf16 (so B is a
        // bf16 weight or activation, the output is bf16, and nothing is
        // quantized); what is left here is keeping it on the routes whose
        // _bf16 build decodes A through the bf16 path -- see
        // core::MatmulFeatures::act_bf16.
        const bool act_bf16 =
            inputs[a_index]->elem_kind() == core::ElemKind::kBFloat16;
        if (!a_int8_candidate && !a_fp8_candidate && !act_bf16) {
            core::require_float_elem(inputs[a_index]->elem_kind(), "MatMul",
                                     "input 0");
        }
        if (!weight_byte && !weight_4bit && !weight_bf16) {
            core::require_float_elem(inputs[1]->elem_kind(), "MatMul",
                                     "input 1");
        }
        if (act_bf16 && down_act_) {
            // The SwiGLU down fold is its own module (matmul_down_act.comp)
            // with fp16-only reads of x, Wg, Wu and Wd, and no _bf16 build.
            // The gate/up fold (swiglu: coop8 / WIDE epilogues and the
            // swiglu_pack pass), the QK^T epi_bias epilogue (bf16 mask decode)
            // and the fused attn_softmax row kernel all read and write bf16
            // in the _bf16 module (Bf16ActivationTest covers each).
            throw std::runtime_error(
                "vkop: no bf16 activation kernel for MatMul '" + get_name() +
                "' (down_act SwiGLU fold); reconvert with --act fp16 or "
                "without the fold");
        }
        if (weight_bf16) {
            // v1 scope: bf16 is a constant weight. The SwiGLU down fold reads
            // Wd/Wg/Wu through its own module (matmul_down_act.comp), and the
            // fused-softmax QK^T kernel takes an activation as B; neither has a
            // bf16 read, so refuse them instead of decoding bf16 as half.
            if (down_act_) {
                throw std::runtime_error(
                    "vkop: no bf16 kernel for MatMul " + get_name() +
                    " (down_act SwiGLU fold); reconvert without "
                    "fuse_swiglu_down_proj or with fp16 weights");
            }
        }
        if (!act_bf16) {
            core::require_float_elem(outputs[0]->elem_kind(), "MatMul",
                                     "output");
        }
        const std::string weight_label = weight_int8    ? "int8"
                                         : weight_fp8   ? "fp8"
                                         : weight_nvfp4 ? "nvfp4"
                                         : weight_uint4 ? "uint4"
                                         : weight_4bit  ? "4-bit"
                                                        : "fp16";
        size_t scale_index = 0;
        size_t global_index = 0;
        // The SwiGLU fold carries THREE weights in one MatMul, so a quantized
        // fold is [x, Wd, Wg, Wu, scale] -- five inputs, with one fp32 table
        // holding all three per-column scales (the [Sd | Sg | Su] layout is
        // documented in the DOWN_ACT module header of shaders/buffer/matmul.comp
        // and built by the converter). That shape is accepted here so the
        // plain quantized gate below (exactly [A, B, scale]) stays strict; the
        // table's LENGTH is checked in the fold block, where n / n_up are known.
        const bool down_act_byte = down_act_ && weight_byte && inputs.size() == 5;
        // Column bias on a FLOAT weight (the converter's dense
        // MatMul -> Add(bias[N]) fold): inputs are [A, B, bias] -- no scale
        // table, so the bias is inputs[2] rather than the quantized form's
        // inputs[3]. It takes the SAME scratch + pack pass as the quantized
        // form, NOT the kernel's epi_bias epilogue, and that choice is
        // measured rather than stylistic: every route carrying epi_bias is
        // excluded from split-K and from the cooperative-matrix GEMM
        // (core/KernelSelect.cpp), so folding a dense bias onto it drops the
        // GEMM from kTiledKs/kKsplit to fused_fp16. On the Qwen3-VL vision
        // tower that is 105 biased projections at 102 ms against 49 ms for
        // the unfolded (separate Add) graph -- a 2x regression for one saved
        // dispatch. The pack pass costs exactly the dispatch the standalone
        // Add cost, and leaves every route available.
        const bool col_bias_dense =
            col_bias_ && !(weight_byte || weight_int4);
        const bool act_16bit = act_bf16 ||
                               inputs[a_index]->elem_kind() ==
                                   core::ElemKind::kFloat16;
        if (col_bias_dense &&
            (!act_16bit || inputs.size() != 3 || epi_bias_ || down_act_ ||
             swiglu_ || attn_softmax_ ||
             (gelu_ != 0 && gelu_ != 1 && gelu_ != 2))) {
            throw std::runtime_error(
                "vkop: MatMul col_bias on a float weight needs a 16-bit "
                "activation, [A, B, bias] and no other epilogue (got " +
                std::to_string(inputs.size()) + " inputs)");
        }
        if (gelu_ && !col_bias_) {
            throw std::runtime_error(
                "vkop: MatMul gelu is a column-bias-pipeline epilogue; it "
                "needs col_bias=1 (dense 16-bit [A, B, bias])");
        }
        if (gelu_ && (swiglu_ || down_act_ || epi_bias_ || attn_softmax_ ||
                      hadamard_)) {
            throw std::runtime_error(
                "vkop: MatMul gelu cannot combine with swiglu / down_act / "
                "epi_bias / attn_softmax / hadamard");
        }
        if (col_bias_ && !col_bias_dense &&
            (!(weight_byte || weight_int4) || !act_16bit || down_act_ ||
             inputs.size() != 4 || epi_bias_)) {
            throw std::runtime_error(
                "vkop: MatMul col_bias needs an int8/fp8/int4 weight as "
                "[A, B, bias, scale] with a 16-bit activation, got " +
                std::to_string(inputs.size()) + " inputs");
        }
        if (weight_byte || weight_4bit) {
            const size_t want = (weight_nvfp4 ? 4 : 3) + (col_bias_ ? 1 : 0);
            const size_t sidx = col_bias_ ? 3 : 2;
            if (down_act_byte) {
                if (inputs[4]->elem_kind() != core::ElemKind::kFloat32) {
                    throw std::runtime_error(
                        std::string("vkop: MatMul down_act ") + weight_label +
                        " scale must be float32, got " +
                        core::elem_name(inputs[4]->elem_kind()));
                }
                scale_index = 4;
            } else if (inputs.size() != want &&
                       !(inputs.size() == want + 1 && a_fallback_ok)) {
                throw std::runtime_error(
                    std::string("vkop: MatMul with a ") + weight_label +
                    " weight needs exactly " +
                    (weight_nvfp4 ? "[A, B, block_scale, global_scale]"
                                  : "[A, B, scale]") +
                    ", got " + std::to_string(inputs.size()) + " inputs");
            }
            if (down_act_byte) {
                // Validated above; nothing else to check until the shapes are.
            } else if (weight_nvfp4) {
                // A block scale that is not an e4m3 byte is not NVFP4: the
                // format's whole point is that 16-value groups cost one byte
                // instead of four.
                if (inputs[2]->elem_kind() != core::ElemKind::kFloat8E4M3FN) {
                    throw std::runtime_error(
                        std::string("vkop: MatMul nvfp4 block scale must be "
                                    "float8e4m3fn, got ") +
                        core::elem_name(inputs[2]->elem_kind()));
                }
                if (inputs[3]->elem_kind() != core::ElemKind::kFloat32) {
                    throw std::runtime_error(
                        std::string("vkop: MatMul nvfp4 global scale must be "
                                    "float32, got ") +
                        core::elem_name(inputs[3]->elem_kind()));
                }
                if (inputs[3]->size() !=
                    core::elem_bytes(core::ElemKind::kFloat32, 1)) {
                    throw std::runtime_error(
                        "vkop: MatMul nvfp4 global scale is " +
                        std::to_string(inputs[3]->size()) +
                        " bytes, not the single fp32 the format defines");
                }
                global_index = 3;
            } else if (inputs[sidx]->elem_kind() != core::ElemKind::kFloat32) {
                throw std::runtime_error(
                    std::string("vkop: MatMul ") + weight_label +
                    " dequant scale must be float32, got " +
                    core::elem_name(inputs[sidx]->elem_kind()));
            }
            if (!down_act_byte) {
                scale_index = sidx;
            }
            if (col_bias_ &&
                inputs[2]->elem_kind() != core::ElemKind::kFloat32) {
                throw std::runtime_error(
                    std::string("vkop: MatMul col_bias must be float32, got ") +
                    core::elem_name(inputs[2]->elem_kind()));
            }
        }
        const auto shape_a = inputs[a_index]->dims();
        const auto shape_b = inputs[1]->dims();
        const int rank_a = static_cast<int>(shape_a.size());
        const int rank_b = static_cast<int>(shape_b.size());

        // ONNX MatMul allows 1-D operands: a rank-1 A is a single row [K]
        // (promoted to [1, K]) and a rank-1 B is a single column [K] (promoted
        // to [K, 1]); the promoted dim is then dropped from the output shape
        // again. This used to `return` for rank < 2, silently leaving the
        // output buffer unwritten — a bias-vector or single-row matmul came out
        // as zeros. The kernels only ever see a flat [batch, M, K] x [batch, K,
        // N], so the promotion is pure metadata and M=1 / N=1 are already
        // first-class (the ksplit GEMV and the reduce path both handle them).
        // Promoted operands: stack arrays keep this allocation-free (rank
        // <= kMaxDims = 16). Every kernel sees [batch, M, K] x [batch, K, N].
        int a_eff_buf[core::ITensor::kMaxDims];
        int b_eff_buf[core::ITensor::kMaxDims];
        core::ITensor::DimsView a_eff = shape_a;
        core::ITensor::DimsView b_eff = shape_b;
        if (rank_a < 2) {
            a_eff_buf[0] = 1;
            a_eff_buf[1] = rank_a == 1 ? shape_a[0] : 1;
            a_eff = {a_eff_buf, 2};
        }
        if (rank_b < 2) {
            b_eff_buf[0] = rank_b == 1 ? shape_b[0] : 1;
            b_eff_buf[1] = 1;
            b_eff = {b_eff_buf, 2};
        }
        const int ra = static_cast<int>(a_eff.size());
        const int rb = static_cast<int>(b_eff.size());

        // ONNX MatMul: A is [..., M, K], B is [..., K, N]. The leading
        // ("batch") dims are broadcast (right-aligned). The reduce shader works
        // on a flat [batch, M, K] / [batch, K, N] layout where `batch` is the
        // product of the leading broadcast dims, so we still compute that
        // scalar product for the dispatch/total. BUT the output *shape* must
        // preserve the un-collapsed leading dims: collapsing to {batch, m, n}
        // loses the rank and breaks downstream shape-meta ops that carry a
        // multi-D view (e.g. a Transpose with a 4-D perm reading a 3-D MatMul
        // output does an OOB shape read -> 0 -> corrupts the whole
        // rotary/attention chain). The output SSBO is still a flat batch*m*n
        // buffer — only the reported logical shape (rank) carries the leading
        // dims. The runtime guarantees both operands share the same
        // leading-broadcast shape by the time MatMul runs (graph shape
        // inference / the preceding Expand materializes it), so the per-dim max
        // is exact and product(batch) is exact.
        int m = a_eff[ra - 2];
        int k = a_eff[ra - 1];
        // transB: B is laid out as [batch, N, K] (a Transpose(perm=[..,last2
        // swapped]) was folded into this MatMul). N comes from B's 2nd-to-last
        // dim instead of the last; K from B's last dim must equal A's K. A
        // promoted rank-1 B is [K, 1] and has no transposed interpretation —
        // the Transpose that sets transB necessarily had rank >= 2.
        if (transB_ && rank_b < 2) {
            throw std::runtime_error(
                "vkop: MatMul with a rank-" + std::to_string(rank_b) +
                " B cannot carry transB (the folded Transpose had rank >= 2)");
        }
        int n = transB_ ? b_eff[rb - 2] : b_eff[rb - 1];
        // The pack pass turns four product columns into one output word by
        // name, so the dense column-bias fold needs N % 8 == 0 just like the
        // quantized one. The converter only folds that shape; refuse one it
        // somehow missed rather than letting the pack pass clamp a tail.
        if (col_bias_ && !(weight_byte || weight_int4) && (n % 8) != 0) {
            throw std::runtime_error(
                "vkop: MatMul col_bias on a float weight needs N % 8 == 0, got " +
                std::to_string(n));
        }

        int batch = 1;
        int lead_a = ra - 2;
        int lead_b = rb - 2;
        int lead = std::max(lead_a, lead_b);
        // Leading broadcast dims in natural (left-to-right) order, taking the
        // per-axis max (ONNX broadcast: a dim of 1 matches the other's value).
        // Built left-to-right by indexing from the front of each operand's
        // leading dims.
        int lead_buf[core::ITensor::kMaxDims];
        core::ITensor::DimsView lead_shape{lead_buf, 0};
        // Grouped leading-axis detection (repeat_kv elimination): after the
        // converter folds the Expand(Unsqueeze(KV)) broadcast into this MatMul,
        // exactly one leading axis of A is `rep` consecutive copies of B's
        // axis. Detected per execute, so a growing kv dim re-fires every decode
        // round. Strict on purpose: one axis with db > 1 && da == db * rep and
        // every other axis exactly equal; anything else keeps the plain
        // broadcast behavior (the db > 1 guard also keeps a 2-D weight's
        // virtual leading axes — db reads as 1 past B's rank — from posing as
        // rep copies, and a quantized weight never qualifies at all). Every
        // buffer kernel that can take rep > 1 maps the flat batch through
        // bmap() -- matmul.comp and the three coop shaders; matmul_coop_i8
        // additionally requires transB == 0.
        int rep = 1;
        int rep_stride = 1;
        int a_dim = 0;
        int b_dim = 0;
        int b_shared = 0;
        int grouped_axis = -1;
        bool grouped_ok = !weight_byte && !weight_4bit;
        for (int i = 0; i < lead; ++i) {
            int da = (i < lead_a) ? a_eff[i] : 1;
            int db = (i < lead_b) ? b_eff[i] : 1;
            if (grouped_ok && da != db) {
                if (grouped_axis < 0 && db > 1 && da > db && da % db == 0) {
                    grouped_axis = i;
                    a_dim = da;
                    b_dim = db;
                } else {
                    grouped_ok = false;
                }
            }
            int dmax = std::max(da, db);
            batch *= dmax;
            lead_buf[lead_shape.n++] = dmax;
        }
        if (grouped_axis >= 0) {
            rep = a_dim / b_dim;
            for (int i = grouped_axis + 1; i < lead; ++i) {
                rep_stride *= lead_shape[i];
            }
        } else if (batch > 1) {
            // Broadcast B (every leading dim of B is 1, or B has no leading
            // dims at all -- the plain 2-D weight): all `batch` output slices
            // read the SAME weight, but the kernels map B's slice as
            // bmap(flat_batch) * K * N (buffer) / b * K * N (coop), which for
            // batch index >= 1 walks off the [K, N] weight into whatever
            // follows it (a fresh buffer reads zeros; in the unified weight
            // region it reads the next tensor's bytes) and every batch >= 1
            // output row comes out wrong. b_shared folds B's slice index to 0
            // in every kernel -- bmap()'s early-out on the buffer path, the B
            // base check in the coop shaders. Unlike the grouped axis above
            // it moves no addressing but B's slice base, so the rep fields
            // stay at their defaults and every kernel's bmap() early-out
            // handles it like a per-batch 3-D B would.
            long long b_flat_batch = 1;
            for (int i = 0; i < lead_b; ++i) {
                b_flat_batch *= b_eff[i];
            }
            if (b_flat_batch == 1) {
                b_shared = 1;
            }
        }

        // ONNX drops the output dim contributed by a rank-1 operand; when both
        // are rank-1 the result is a scalar (kept as a 1-element vector, the
        // form the converter materializes scalars in).
        // Output logical shape: leading dims + M + N (promoted operands drop
        // their 1-D axis), so leaves can be at most kMaxDims. Reshape/resize
        // below take a std::vector, so materialise it once here.
        std::vector<int> out_shape;
        out_shape.reserve(lead_shape.size() + 2);
        for (size_t li = 0; li < lead_shape.size(); ++li)
            out_shape.push_back(lead_shape[static_cast<size_t>(li)]);
        if (rank_a >= 2)
            out_shape.push_back(m);
        // The SwiGLU gate/up fold's B is the interleaved [K, 2*N_up] weight.
        // Two weight forms carry it:
        //   float  -- [x, W], the original shape;
        //   4-bit  -- [x, W_4bit, group_scale], decoded by the same nibble
        //             kernels every other 4-bit MatMul uses. The epilogue that
        //             applies silu(g) * u lives in the STORE (ks_store_wide for
        //             the WIDE GEMV), which the 4-bit WIDE kernel also reaches,
        //             so the activation is applied after the per-group scale --
        //             the same order a float kernel would apply it in.
        // int8: [x, W, column_scale] with W [K, 2N] (the converter's streamed
        // fold, flipped to [K, N] by KnWeightLayout). The int8 WIDE store
        // (ks_store_wide_w8) has its own swiglu arm under wide == 2; every
        // other byte route writes the scaled [M, 2*N] product into the
        // scratch+pack path below. fp8 is not folded by the converter and
        // stays refused.
        // A bf16 B beside a bf16 activation is the --act bf16 fold: every
        // epilogue that applies it (coop8, the WIDE GEMV, the swiglu_pack
        // pass) reads and writes bf16 in the _bf16 module.
        const bool swiglu_float =
            (core::is_float_elem(inputs[1]->elem_kind()) ||
             (act_bf16 &&
              inputs[1]->elem_kind() == core::ElemKind::kBFloat16)) &&
            inputs.size() == 2;
        const size_t nbias = col_bias_ ? 1u : 0u;
        const bool swiglu_4bit =
            weight_4bit && inputs.size() == (weight_nvfp4 ? 4u : 3u) + nbias;
        const bool swiglu_int8 = weight_int8 && inputs.size() == 3u + nbias;
        // fp8 swiglu: only for the --matmul-quant fp8row448 arm (the CUDA
        // bf16-output fp8x8 kernel folds silu(g)*u in its epilogue). Without
        // the attribute an fp8 swiglu stays refused below.
        const bool swiglu_fp8 =
            weight_fp8 && inputs.size() == 3u + nbias && matmul_quant_ != 0;
        // The --matmul-quant contract is fail-closed: the converter only
        // stamps it on nodes whose operands/attributes the CUDA fp8 x fp8
        // row-quant arm can run, so any deviation is a conversion bug and
        // must throw instead of falling to another route (which would read
        // the fp8 weight through a 16-bit loader or skip the row scales).
        if (matmul_quant_ != 0) {
            const bool q_ok =
                bkind == core::ElemKind::kFloat8E4M3FN && rank_b == 2 &&
                batch >= 1 && !transB_ && !col_bias_ && !epi_bias_ &&
                !down_act_ && !gelu_ && !attn_softmax_ && hadamard_ != 256 &&
                inputs.size() == 3u &&
                inputs[0] && inputs[2] &&
                inputs[0]->elem_kind() == core::ElemKind::kBFloat16 &&
                outputs[0] &&
                outputs[0]->elem_kind() == core::ElemKind::kBFloat16 &&
                inputs[2]->elem_kind() == core::ElemKind::kFloat32 &&
                (n % 64) == 0 && (k % 32) == 0;
            if (!q_ok) {
                throw std::runtime_error(
                    "vkop: MatMul " + get_name() +
                    " violates the --matmul-quant fp8row448 contract (needs "
                    "[bf16 A, fp8e4m3 [K,N] B, fp32 scale] -> bf16, N%64==0, "
                    "K%32==0, no col_bias/epi_bias/down_act/gelu/attn_softmax/"
                    "hadamard/transB; got shape m=" +
                    std::to_string(m) + " n=" + std::to_string(n) +
                    " k=" + std::to_string(k) + " b=" +
                    std::to_string(batch) + " inputs=" +
                    std::to_string(inputs.size()) + " transB=" +
                    std::to_string((int)transB_));
            }
            if (!cuda::gemm_f8x8_bf16_available(m_dev_.get())) {
                throw std::runtime_error(
                    "vkop: MatMul " + get_name() +
                    " needs the CUDA fp8row448 fallback (VKOP_CUDA_FALLBACK=1 "
                    "with dmabuf-exportable allocations and a build embedding "
                    "vkop_gemm_f8_quant_rows / vkop_gemm_e4m3x8_bf16_swz)");
            }
        }
        // transB: a float [2*N_up, K] B whose ROWS interleave four at a time
        // (the converter's fold of an --hf-checkpoint [out, in] pair) -- the
        // same output columns, so every epilogue below applies unchanged; the
        // 4-bit payloads are [K, N] only.
        if (swiglu_ && (fp16_ == 0 || (transB_ && !swiglu_float) ||
                        rank_b < 2 || (n % 8) != 0 ||
                        !(swiglu_float || swiglu_4bit || swiglu_int8 ||
                          swiglu_fp8))) {
            throw std::runtime_error(
                "vkop: MatMul swiglu needs fp16, a plain [K, 2*N_up] B "
                "(float, a 4-bit payload with its group scale, or int8 with "
                "its column scale; transB only for float) with N_up % 4 == 0 "
                "(got N = " +
                std::to_string(n) + ")");
        }
        // Both SwiGLU folds read their float weights as 16-bit words (fp16, or
        // bf16 through unpackB2). An fp32 weight here is a converter bug -- the
        // fold's weight entry once carried no dtype, so the half-domain pass
        // never downcast it -- and decoding its bytes as halves gave all-NaN
        // output on an fp32 export. Refuse it by name instead.
        {
            const auto is_f32 = [&](size_t i) {
                return i < inputs.size() &&
                       inputs[i]->elem_kind() == core::ElemKind::kFloat32;
            };
            const bool fold_f32 =
                (swiglu_ && is_f32(1)) ||
                (down_act_ && !down_act_byte &&
                 (is_f32(1) || is_f32(2) || is_f32(3)));
            if (fold_f32) {
                throw std::runtime_error(
                    "vkop: MatMul " + get_name() + " is a SwiGLU fold (" +
                    (swiglu_ ? "swiglu" : "down_act") +
                    ") with an fp32 weight; the fold kernels read fp16/bf16 "
                    "only. Reconvert with a current onnx2vkop, or without "
                    "fuse_swiglu_gate_up / fuse_swiglu_down_proj.");
            }
        }
        const int n_out = swiglu_ ? n / 2 : n;
        if (rank_b >= 2)
            out_shape.push_back(n_out);
        if (out_shape.empty())
            out_shape = {1};

        // Element count in 64-bit. The int push-constant `total` used by the
        // Vulkan pack/dispatch paths has an INT_MAX ceiling, but the CUDA
        // bridge route below addresses its output with size_t and has no such
        // limit (the H3 1080p 5 s fc1 output is [1,75902,28672] = 2.18e9
        // elements, 4.35 GB; the BDA Slice that reads it is handled by the
        // device-address path). Keep the wide count through route selection
        // and only narrow to `total` once the non-CUDA routes are reached,
        // refusing there with the shape instead of silently wrapping.
        const int64_t total_wide =
            static_cast<int64_t>(batch) * static_cast<int64_t>(m) *
            static_cast<int64_t>(n_out);

        if (weight_byte && !down_act_byte) {
            // The scale indexes output columns, so its length IS N. A mismatch
            // means the weight was quantized along the wrong axis (a [N, K]
            // weight treated as [K, N], which is what a folded Transpose
            // produces) and no kernel can recover the intended values. size()
            // is bytes and the scale was just proven float32, so 4 bytes per
            // entry.
            const size_t entries =
                inputs[scale_index]->size() /
                core::elem_bytes(core::ElemKind::kFloat32, 1);
            if (entries != static_cast<size_t>(n)) {
                throw std::runtime_error(
                    "vkop: MatMul " + weight_label + " scale has " +
                    std::to_string(entries) + " entries but the output has " +
                    std::to_string(n) +
                    " columns — the weight was quantized along the wrong axis");
            }
            // No batch check: the converter only quantizes a single 2-D weight,
            // so a batched B here is that matrix broadcast (identical slices),
            // and one scale per column stays correct for every batch index.
        }

        // With a 4-bit weight the scale table is [n_groups, N] fp32 — one
        // absmax per output column per slice of K — so its length has to be a
        // whole number of N-rows, and K a whole number of those slices. Both
        // derive the group length the kernels walk; anything else means the
        // weight was grouped along the wrong axis or with a group size that
        // does not divide K, which no kernel can undo.
        int group_size = k;
        if (weight_4bit) {
            // int4 and nf4 carry an fp32 scale per (group, column); NVFP4
            // carries one e4m3 BYTE per (block, column), so its table's byte
            // count is its entry count. Both are [rows, N] row-major, which is
            // what keeps a thread's four columns contiguous either way.
            const size_t entry_bytes =
                weight_nvfp4 ? 1u
                             : core::elem_bytes(core::ElemKind::kFloat32, 1);
            const size_t entries = inputs[scale_index]->size() / entry_bytes;
            const std::string what = weight_nvfp4   ? "nvfp4"
                                     : weight_nf4   ? "nf4"
                                     : weight_uint4 ? "uint4"
                                                    : "int4";
            if (n == 0 || entries % static_cast<size_t>(n) != 0) {
                throw std::runtime_error("vkop: MatMul " + what +
                                         " scale has " +
                                         std::to_string(entries) +
                                         " entries, not a whole number of rows "
                                         "of " +
                                         std::to_string(n) + " columns");
            }
            const int n_groups = static_cast<int>(entries / n);
            if (n_groups == 0 || k % n_groups != 0) {
                throw std::runtime_error(
                    "vkop: MatMul " + what + " scale has " +
                    std::to_string(n_groups) + " K groups but K is " +
                    std::to_string(k));
            }
            group_size = k / n_groups;
            // A 16-value block is part of what NVFP4 *is*: its scale byte is
            // the block's absmax over 6. Any other grouping is a different
            // format, and decoding it as this one would apply each scale to the
            // wrong span of values.
            if (weight_nvfp4 && group_size != 16) {
                throw std::runtime_error(
                    "vkop: MatMul nvfp4 blocks 16 values of K, but " +
                    std::to_string(n_groups) + " scale rows over K = " +
                    std::to_string(k) + " say " + std::to_string(group_size));
            }
            // transB: a [N, K] weight would put a column's nibbles side by side
            // along K instead of across columns, which is a different
            // addressing (and a different word-alignment story) than the
            // kernels below.
            if (transB_) {
                throw std::runtime_error(
                    "vkop: MatMul " + what +
                    " weight with transB is not supported "
                    "(only the [K, N] layout is unpacked)");
            }
            // N % 8: the packed row must start on a 32-bit word boundary, since
            // one word is the unit of addressable weight data. It also makes
            // the group scale rows contiguous for a thread's four columns.
            if ((n % 8) != 0) {
                throw std::runtime_error(
                    "vkop: MatMul " + what +
                    " needs N % 8 == 0, got N = " + std::to_string(n));
            }
            // Even group: the fp16 kernels read A two halves per word, so a
            // group's taps have to come in pairs.
            if ((group_size % 2) != 0) {
                throw std::runtime_error("vkop: MatMul " + what +
                                         " needs an even group size, got " +
                                         std::to_string(group_size));
            }
        }

        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->size() == 0) {
                // Fresh/empty output (recorded shape had 0 sentinels): allocate
                // at the concrete flat size.
                output->resize(out_shape);
            } else if (output->num_elements() == total_wide) {
                // Recycled buffer with the right element count but possibly the
                // wrong rank (e.g. collapsed to {batch,m,n} on a prior round):
                // metadata-only reshape — no GPU realloc. The reshape_view
                // element-count guard is a backstop that silently skips on any
                // mismatch.
                output->reshape_view(out_shape);
            } else {
                // Element count changed (growing kv_len across decode rounds,
                // etc.): reallocate.
                output->resize(out_shape);
            }
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        dispatch_by_dtype(inputs[a_index]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[a_index], /*is_output=*/false);
        });
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[1], /*is_output=*/false);
        });
        // VKOP_MMPROF: everything so far was tensor binding -- the output
        // resize/allocation and the three as_storage_buffer calls.
        if (mmprof_) {
            mmprof_shape_[0] = m;
            mmprof_shape_[1] = n;
            mmprof_shape_[2] = k;
            mmprof_->mark(mmprof::kBind);
        }

        // Metal 3 SIMT GEMV (core/Metal3Bridge): decode-sized M (<= 8) on any
        // Metal 3 device, including Intel/AMD Macs where Metal 4 tensor ops do
        // not exist. Bandwidth-bound shapes only; prefill keeps its Vulkan /
        // Metal 4 route. Placed before Metal 4 because the two row ranges are
        // disjoint (Metal 3 <= 8, Metal 4 >= 256).
        if (!matmul_quant_ && try_metal3(inputs, outputs, weight_int8, weight_fp8, scale_index,
                       rank_b, rep, batch, m, n, k, a_index)) {
            return;
        }

        // Metal 4 tensor-op route (core/MetalBridge): a bf16 or fp16
        // activation times a 4-bit (int4/uint4/nf4/nvfp4), byte (int8/fp8) or
        // dense 16-bit [K, N] weight, on the M5 GPU's neural
        // accelerators (~30-50 TFLOP/s against ~10 for coop8), run between two
        // Vulkan submits through the runtime's foreign_queue_hook (graph mode
        // only). Prefill-sized M only; VKOP_METAL4=0 turns it off and
        // VKOP_METAL4_MIN_ROWS (default 256) sets the row floor.
        if (!matmul_quant_ &&
            total_wide <= static_cast<int64_t>(std::numeric_limits<int>::max()) &&
            try_metal4(inputs, outputs, weight_int4, weight_int8, scale_index,
                       rank_b, rep, batch, m, n, k, group_size)) {
            return;
        }

        // CUDA bridge (VK_NV_cuda_kernel_launch): a dense fp16 GEMM through the
        // cp.async kernel, recorded into this op's own command buffer. Placed
        // after Metal (Apple-only, disjoint there) and before the bf16/coopmat
        // routes it replaces on an NVIDIA device. See try_cuda.
        if (try_cuda(inputs, outputs, weight_int4, weight_byte, act_bf16,
                     scale_index, rank_b, batch, m, n, k, group_size,
                     a_index)) {
            return;
        }
        // VKOP_MMPROF: the Metal/CUDA bridge probes above (each one may build a
        // foreign-queue pipeline or copy a tensor).
        if (mmprof_)
            mmprof_->mark(mmprof::kBridge);

        // Every Vulkan route below addresses its output through an int
        // push-constant / index. Refuse an output the CUDA bridge (the one
        // size_t-addressed route) did not take, rather than letting the
        // narrow count wrap and sign-extend the allocation.
        if (total_wide >
            static_cast<int64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(
                "vkop: MatMul " + get_name() + " output has " +
                std::to_string(total_wide) +
                " elements (> INT_MAX); shape " +
                vkop::core::shape_to_string(out_shape) +
                " needs a size_t-addressed route (CUDA bridge) or must be "
                "chunked by the caller");
        }
        int total = static_cast<int>(total_wide);

        // Native BF16 coopmat is independently gated from the software BF16
        // routes. The first implementation handles the common H3 W4 layout --
        // [M, K] bf16 A, signed int4 [K, N] B, one fp32 scale per 64 K and
        // column, bf16 out -- and leaves every other geometry and epilogue on
        // the route it already took. Both A and the output are read/written as
        // packed bf16 word pairs, so K must be even for A's row stride and N a
        // multiple of 8 for B's /8 word index and the output's /2 one. K also
        // fills whole scale groups, which is what the table indexes, and that
        // group being 64 makes the evenness check redundant -- it stays as the
        // one requirement the shader's A load leans on directly. The scale
        // table is read as fp32, so an fp16/bf16 one keeps the old route
        // rather than being reinterpreted.
        if (act_bf16 && weight_int4 && rank_b == 2 && batch == 1 &&
            m > 8 && n >= 8 && (n % 8) == 0 && k > 0 && (k % 2) == 0 &&
            (k % group_size) == 0 && group_size == 64 && !transB_ &&
            outputs[0]->elem_kind() == core::ElemKind::kBFloat16 &&
            inputs[scale_index]->elem_kind() == core::ElemKind::kFloat32 &&
            !swiglu_ && !col_bias_ && !epi_bias_ && !attn_softmax_ &&
            !down_act_ &&
            try_bf16_w4_coop(inputs[scale_index], m, n, k)) {
            return;
        }

        // fp16 needs a scratch fp32 buffer (binding 3) only for the odd-N
        // reduce->pack fallback; even N packs in the reduce shader itself.
        // int8 weights use that same even-N single pass: the fused path's word
        // alignment comes from the OUTPUT (N even), while byte packing only
        // changes how B is loaded. Sending int8 through reduce->pack anyway
        // cost a second dispatch per GEMM (~170 per decode token) and an fp32
        // scratch round trip for no benefit.
        const bool fused_fp16 = (fp16_ != 0) && ((n & 1) == 0);
        // ------------------------------------------------------------------
        // Kernel routing. core/KernelSelect owns the policy: one ordered rule
        // table keyed on (device class, shape, weight kind, epilogue flags),
        // first match wins. The predicates that used to live here are rows in
        // that table; everything below is dispatch.
        //
        // The fold's shape mapping is not the plain MatMul's: this node's k is
        // x's true width (K_out), while the down GEMM's contraction is Wd's row
        // count (N_up), read from B. The selector's down_act row wants both,
        // and the dispatch below reuses them.
        int down_k_out = 0;
        int down_n_up = -1;
        // Two weight flavours reach the fold: fp16 [x, Wd, Wg, Wu] (four inputs)
        // and a byte-quantized [x, Wd, Wg, Wu, scale] (five inputs, the single
        // concatenated per-column table at binding 4). Anything else is not a
        // folded node at all.
        const bool down_inputs_ok = down_act_ &&
                                    (inputs.size() == 4 || down_act_byte) &&
                                    rank_a >= 2 && rank_b >= 2;
        if (down_inputs_ok) {
            // Wg/Wu are [K_out, N_up] (plain row-major) or lane-major
            // [K_out, ceil(N_up/8), 8], which optimizer.py's
            // fold_swiglu_down_proj emits so a lane's eight columns are one
            // 16-byte word. K_out is the LEADING dim in both layouts: reading
            // shape[rank - 2] returns the band count (N_up/8, i.e. 768) for the
            // 3-D form and silently shrank the fold's contraction to the first
            // 768 K. Wd is [N_up, N] either way, so its row count is N_up.
            const auto &gated_shape = inputs[2]->dims();
            const auto &wd_shape = inputs[1]->dims();
            down_k_out = gated_shape.size() >= 2
                             ? static_cast<int>(gated_shape[0])
                             : 0;
            down_n_up = wd_shape.size() >= 2
                            ? static_cast<int>(wd_shape[0])
                            : -1;
            // x's last dim IS the fold's K_out (see the shape mapping above).
            // A gate/up weight that disagrees means the layout read here and
            // the operator's shape mapping have diverged, so refuse the fold
            // rather than emit a silently truncated down_proj.
            if (gated_shape.size() >= 2 && down_k_out != k) {
                throw std::runtime_error(
                    "vkop: MatMul down_act gate/up weight of rank " +
                    std::to_string(gated_shape.size()) + " reports K_out " +
                    std::to_string(down_k_out) + " but x contracts " +
                    std::to_string(k) + " (unexpected weight layout)");
            }
            // The fold kernels address Wg/Wu with the up width as their row
            // stride: uPC.K = n_up and matmul_down_act.comp's da_b2/da_ba read
            // (row * n_up + column). The converter's lane-major layout rounds
            // each 8-column group up to a whole 16-byte word, so with
            // n_up % 8 != 0 the declared row width is pad = ceil(n_up/8)*8, not
            // n_up -- host and shader would disagree about the stride and read
            // the wrong columns. No layout reconciles that today, so refuse the
            // fold instead of emitting a silently wrong down_proj.
            if (down_n_up >= 1 && (down_n_up % 8) != 0) {
                throw std::runtime_error(
                    "vkop: MatMul down_act fold needs N_up % 8 == 0, got N_up = " +
                    std::to_string(down_n_up) +
                    " (lane-major rows would be padded past n_up)");
            }
        }

        core::MatmulShape sel_shape;
        sel_shape.batch = batch;
        sel_shape.m = m;
        sel_shape.k = k;
        sel_shape.n = n;
        sel_shape.n_up = down_n_up;
        core::MatmulFeatures sel_feat;
        sel_feat.fp16 = fp16_ != 0;
        sel_feat.transB = transB_;
        sel_feat.weight = weight_int8    ? core::WeightKind::kInt8
                          : weight_fp8   ? core::WeightKind::kFp8
                          : weight_nvfp4 ? core::WeightKind::kNvfp4
                          : weight_4bit  ? core::WeightKind::kInt4
                          : weight_bf16  ? core::WeightKind::kBf16
                                         : core::WeightKind::kFp16;
        sel_feat.group_size = weight_4bit ? group_size : 0;
        sel_feat.epi_bias = epi_bias_;
        sel_feat.attn_softmax = attn_softmax_;
        // The DP4A route is the only one that accepts an int8 A; every other
        // row in the table requires a float activation. Selection is what
        // decides, and the throw below makes the pair (int8 A, non-DP4A
        // route) fail loudly instead of running a float kernel over bytes.
        sel_feat.a_int8 = a_int8;
        // The fp8 sibling of the DP4A contract: A is a byte tensor the graph
        // quantized (converter-folded Q/DQ), consumed only by kCoopmatFp8.
        // Set from the tensor, not from an attribute, so a node whose fold ran
        // but whose device cannot run the MMA falls to the throw below instead
        // of a float kernel reading fp8 bytes as halves.
        sel_feat.a_fp8 = a_fp8_raw;
        // The fold's structural half (the 4-input rewrite and the da_ok
        // geometry) is not expressible as a shape, so fold it into the flag.
        // No N cap: the fold used to cover N with one 512-lane block (4 columns
        // a lane, so N <= 2048), but the down and reduce passes now walk N in
        // 2048-column strides and the scratch is sized by N, so any N works.
        // The cap had outlived that, and since the converter folds every
        // SwiGLU regardless of N, a hidden > 2048 model (Qwen3-4B 2560, the
        // Qwen-Image text tower 4096) fell through to a plain GEMM over the
        // folded node: x . Wd[:K_out] with gate, up and SiLU dropped.
        sel_feat.down_act = down_inputs_ok && down_k_out >= 1 && (n % 4 == 0) &&
                            (down_n_up % 4 == 0);
        // SwiGLU gate/up fold: tells selection the node needs a route that can
        // apply silu(g)*u. The WIDE GEMV and the Apple coop8 module do it in
        // their epilogue; the scratch+pack family (including the generic
        // cooperative-matrix GEMM) does it in the pack pass. Only the
        // self-packing coop module cannot, so coop_n_ok() steers away from it.
        sel_feat.swiglu = swiglu_;
        sel_feat.bf16_wide = weight_bf16 && bf16_wide_;
        sel_feat.act_bf16 = act_bf16;
        // A byte A that only the fp8 cooperative-matrix row consumes. Set from
        // the tensor rather than the `a_scale` attribute so a node whose fold
        // ran on a device that cannot serve it fails at the throw below instead
        // of sliding onto a float kernel.
        sel_feat.a_fp8 = a_fp8_raw && weight_fp8;

        // Modules set_runtime_device() already built are facts. The ones built
        // on first use (WIDE GEMV, 512-lane split-K, tile-split-K, the down
        // fold) start optimistic and are probed only when the selected route
        // needs them; a refusal clears that entry and re-runs the table, which
        // is the fall-through the old cascade wrote by hand.
        core::MatmulAvailability sel_av;
        sel_av.coopmat = coop_pipeline_ != nullptr;
        sel_av.coop_bm = coop_bm_;
        sel_av.coop_bn = coop_bn_;
        // Primary module's epilogue family. The smart selector may still pick
        // an ALT geometry (all of which share this one's source), so the
        // primary's flag is the right one to publish: mixing families across
        // the primary/alt split would make odd N mean different things to
        // selection and dispatch.
        sel_av.coop_self_pack = coop_no_pack_pass_;
        sel_av.coopmat_i8 = coop_i8_pipeline_ != nullptr;
        // The fp8 MMA is a fact from set_runtime_device (it built only when the
        // device listed the tile and accepted the module), so publish what was
        // probed.
        sel_av.coopmat_fp8 = coop_fp8_pipeline_ != nullptr;
        sel_av.ksplit512 = true;
        sel_av.w8_wide = true;
        sel_av.w4_wide = true;
        sel_av.w8_wide512 = true;
        sel_av.tile_ks_split = true;
        sel_av.tile_ks_fold = true;
        sel_av.down_act = true;
        // Optimistic: built lazily on the first dispatch that selects it (see
        // coopvec_vmm_pipeline()), and cleared + retried if the archive key or
        // the device capability is missing. The device fp16 combo is folded in
        // here so the selector sees one boolean -- this is the "device
        // capability" half of the auto-selection; the shape gate lives in
        // coopvec_vmm_applies(). Probe the BASE rung (M_BLK): all three rungs
        // are one source under one VKOP_GLSLC_HAS_COOPVEC gate, so their keys
        // arrive together, and the selector's ladder then widens per shape. A
        // device that has the capability but a build missing a wider rung's key
        // would fail loud at dispatch, not silently -- see the kCoopvecVmm arm.
        sel_av.coopvec_vmm =
            !core::matmul_knobs().coopvec_disabled &&
            coopvec_vmm_pipeline(core::kCoopvecMBlk) != nullptr;
        // The SwiGLU sibling is a separate module; a build or driver that took
        // one and not the other must be visible to the selector separately.
        sel_av.coopvec_swiglu =
            !core::matmul_knobs().coopvec_disabled &&
            coopvec_swiglu_pipeline(core::kCoopvecMBlk) != nullptr;
        // The int8 W8A8 sibling: its own capability (the S8/S8 combo) and its
        // own module. Probe the base rung in the [N, K] layout; both layouts and
        // both wider rungs arrive under the same build gate, and a build missing
        // one fails loud at dispatch, not silently.
        sel_av.coopvec_w8a8 =
            !core::matmul_knobs().coopvec_disabled &&
            coopvec_w8a8_pipeline(core::kCoopvecMBlk, /*transB=*/true) !=
                nullptr;
        // Optimistic like the others: a driver refusal or an archive without
        // the key clears it below and re-runs the table, which drops the shape
        // onto the byte WIDE / 4-column GEMV instead. Probe lazily -- the
        // module is only worth resolving when VKOP_DP4A is on.
        sel_av.w8a8_dp4a = core::matmul_knobs().dp4a_enabled;
        // The tiled form is the same opt-in: VKOP_DP4A covers both the decode
        // GEMV and the prefill tile, and each probes its own module.
        sel_av.w8a8_dp4a_tiled = core::matmul_knobs().dp4a_enabled;
        // The 32-k stage of that tile is a separate module; the profile, not
        // this line, decides whether it is even offered.
        sel_av.w8a8_dp4a_tiled32 = core::matmul_knobs().dp4a_enabled;
        // The 128-row form is its own opt-in on top of VKOP_DP4A.
        sel_av.w8a8_dp4a_tiled2 = core::matmul_knobs().dp4a_enabled &&
                                  core::matmul_knobs().dp4a_tile2;
        // The cm2 int8 tile. Optimistic like the dp4a pair: the selector's gate
        // already requires DeviceTraits::coopmat2 (both cm2 features enabled on
        // the device), so all that is left to establish is that this model's
        // archive carries the module and the driver accepted it. A refusal
        // clears the bit and re-runs the table, which falls through to
        // tiled_w8a8_dp4a / the fp32 tile.
        // Offered by VKOP_CM2 or by the class's DeviceProfile, exactly as the
        // fp16 arm below -- this flag is what makes the module get probed and
        // built, so a selector-only gate would look for a missing pipeline.
        sel_av.coopmat2_i8 = core::cm2_i8_route_offered(
            m_dev_->device_profile(), core::matmul_knobs());
        // The fp16 route is also offered by a class's DeviceProfile, once that
        // class has measured it. It has to be asked HERE as well as in the
        // selector: this flag is what makes ops/MatMul probe and build the
        // module, so a selector-only gate would look for a pipeline that was
        // never created.
        sel_av.coopmat2_f16 = core::cm2_f16_route_offered(
            m_dev_->device_profile(), core::matmul_knobs());

        // Process-wide: the env knobs are resolved once, by core/KernelSelect.
        const core::MatmulKnobs &sel_knobs = core::matmul_knobs();
        VulkanPipeline *sel_wide = nullptr;   // W8 WIDE (either build)
        VulkanPipeline *sel_ks512 = nullptr;  // 512-lane split-K
        VulkanPipeline *sel_ks_split = nullptr;
        VulkanPipeline *sel_ks_fold = nullptr;
        VulkanPipeline *sel_down_act = nullptr;
        VulkanPipeline *sel_dp4a = nullptr;
        VulkanPipeline *sel_dp4a_tiled = nullptr;
        VulkanPipeline *sel_dp4a_tiled2 = nullptr;
        VulkanPipeline *sel_dp4a_tiled32 = nullptr;
        VulkanPipeline *sel_cm2_i8 = nullptr;
        VulkanPipeline *sel_cm2_f16 = nullptr;

        core::MatmulPlan plan = select_with_cache(sel_shape, sel_feat, sel_av,
                                                  sel_knobs);
        for (int attempt = 0; attempt < 8; ++attempt) {
            bool retry = false;
            switch (plan.route) {
            case core::MatmulRoute::kKsplitW4Wide:
                // Same module as the int8 WIDE GEMV; the shader's main()
                // dispatches on uPC.w4. Resolving it here (rather than at the
                // dispatch site) keeps the availability withdrawal in one
                // place: a missing key or a driver refusal drops w4_wide and
                // re-runs the table, which lands on the plain 4-column w4
                // kernel rather than this route's 8-column grid.
                sel_wide = w8_wide_pipeline();
                if (sel_wide == nullptr) {
                    sel_av.w4_wide = false;
                    sel_av.w8_wide = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kKsplitW4Wide512:
                // The 4-bit kernel in the -DKSPLIT512 build. It is the SAME
                // archive entry the int8 WIDE 512 route resolves
                // (buffer_matmul_ksplit512_w8_wide_fp16), because that
                // module's main() branches on uPC.w4 -- so one pipeline here
                // serves both weight kinds. A missing key or refusal withdraws
                // w8_wide512 and re-runs the table, landing on the 256-lane
                // W4 WIDE route rather than on a grid it cannot serve.
                sel_wide = w8_wide_pipeline();
                if (sel_wide == nullptr) {
                    sel_av.w4_wide = false;
                    sel_av.w8_wide = false;
                    retry = true;
                    break;
                }
                if (VulkanPipeline *p512 = secondary_pipeline(
                        1, "buffer_matmul_ksplit512_w8_wide_fp16",
                        w8_wide512_pipeline_, w8_wide512_ds_)) {
                    sel_wide = p512;
                } else {
                    sel_av.w8_wide512 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kKsplitW8Wide512:
                sel_wide = w8_wide_pipeline();
                if (sel_wide == nullptr) {
                    sel_av.w8_wide = false;
                    retry = true;
                    break;
                }
                if (VulkanPipeline *p = secondary_pipeline(
                        1, "buffer_matmul_ksplit512_w8_wide_fp16",
                        w8_wide512_pipeline_, w8_wide512_ds_)) {
                    // The 512-lane module is a separate archive entry from the
                    // 256-lane one, so it needs its own fp8 build as well;
                    // without it an fp8 weight on this opt-in route would fall
                    // back to the software decode while the 256-lane route got
                    // the hardware one.
                    if (weight_fp8 &&
                        m_dev_->device_traits().shader_float8) {
                        if (VulkanPipeline *f8 = w8_wide512_f8_pipeline()) {
                            p = f8;
                        }
                    }
                    sel_wide = p;
                } else {
                    sel_av.w8_wide512 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kKsplitW8Wide:
                sel_wide = weight_fp8 ? w8_wide_f8_pipeline()
                                      : w8_wide_pipeline();
                if (sel_wide == nullptr) {
                    // The fp8 hardware module can be absent for two harmless
                    // reasons (old glslc, or a device without
                    // VK_EXT_shader_float8) while the software one is fine.
                    // Fall back to the software module rather than dropping
                    // to the 4-column kernel: the fp8 payload decodes in
                    // both, only the instruction sequence differs.
                    if (weight_fp8) {
                        sel_wide = w8_wide_pipeline();
                    }
                    if (sel_wide == nullptr) {
                        sel_av.w8_wide = false;
                        retry = true;
                    }
                }
                break;
            case core::MatmulRoute::kKsplitWide512:
            case core::MatmulRoute::kKsplit512:
                // A bf16 activation runs the -DBF16 build of the same
                // 512-lane module (bf16 A/B decode, bf16 store).
                sel_ks512 = fp16_ == 2
                                ? secondary_pipeline(
                                      5, "buffer_matmul_ksplit512_bf16",
                                      ksplit512_pipeline_, ksplit512_ds_)
                                : secondary_pipeline(
                                      0, "buffer_matmul_ksplit512_fp16",
                                      ksplit512_pipeline_, ksplit512_ds_);
                if (sel_ks512 == nullptr) {
                    sel_av.ksplit512 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kTiledKs:
                sel_ks_split = ks_split_pipeline();
                if (sel_ks_split == nullptr) {
                    sel_av.tile_ks_split = false;
                    retry = true;
                    break;
                }
                sel_ks_fold = ks_fold_pipeline();
                if (sel_ks_fold == nullptr) {
                    sel_av.tile_ks_fold = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kDownActFold:
                sel_down_act = down_act_pipeline();
                if (sel_down_act == nullptr) {
                    sel_av.down_act = false;
                    retry = true;
                } else {
                    // Build the M>1 module now, while we are still outside a
                    // command buffer. A miss only costs the fallback walk.
                    down_act_pipeline(true);
                }
                break;
            case core::MatmulRoute::kKsplitW8A8Dp4a:
                // Missing key or driver refusal both land here as nullptr;
                // either way availability is withdrawn and the table re-runs.
                // It is NOT a silent correctness fallback when A really is
                // int8: no other module reads a byte A, so the re-run lands on
                // a float-activation route and the explicit check below turns
                // that into a loud error instead of a garbage result. For a
                // float-A graph (the ordinary case -- this route is only
                // reachable with VKOP_DP4A=1 and an int8 A) the re-run is the
                // existing GEMV, which is exactly right.
                sel_dp4a = dp4a_pipeline();
                if (sel_dp4a == nullptr) {
                    sel_av.w8a8_dp4a = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kTiledW8A8Dp4a:
                // The prefill twin: a missing key or a driver refusal withdraws
                // the tiled availability and the table re-runs, landing on the
                // fp32 tile with the graph's fp16 fallback A. Never silent for
                // an A that has no fallback -- the check after selection turns
                // that into the same loud error as the GEMV route.
                sel_dp4a_tiled = dp4a_tiled_pipeline();
                if (sel_dp4a_tiled == nullptr) {
                    sel_av.w8a8_dp4a_tiled = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kTiledW8A8Dp4a2:
                // 128-row double buffer. A missing module withdraws this form
                // only, so the same shape lands on the 64-row tile instead of
                // losing the whole DP4A route.
                sel_dp4a_tiled2 = dp4a_tiled2_pipeline();
                if (sel_dp4a_tiled2 == nullptr) {
                    sel_av.w8a8_dp4a_tiled2 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kTiledW8A8Dp4aK32:
                // 32-k stage of the 64-row tile; same withdrawal rule.
                sel_dp4a_tiled32 = dp4a_tiled32_pipeline();
                if (sel_dp4a_tiled32 == nullptr) {
                    sel_av.w8a8_dp4a_tiled32 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kCoopmatI8Cm2:
                // Probe the module here so a missing archive key or a driver
                // refusal withdraws the availability and the table re-runs onto
                // tiled_w8a8_dp4a (or the fp32 tile when VKOP_DP4A is off).
                sel_cm2_i8 = cm2_i8_pipeline();
                if (sel_cm2_i8 == nullptr) {
                    sel_av.coopmat2_i8 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kCoopmatF16Cm2:
                sel_cm2_f16 = cm2_f16_pipeline();
                if (sel_cm2_f16 == nullptr) {
                    sel_av.coopmat2_f16 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kCoopmatSkLast:
                if (sklast_fp32_pipes_.empty()) {
                    sel_av.coopmat = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kCoopmatFp8:
                // The module is probed in set_runtime_device (it can only be
                // there if the device listed the tile and the driver accepted
                // it), so a null here means this model's archive carried no fp8
                // key. Withdraw and re-run the table; an fp8 A then hits the
                // "no fp8 kernel can take it" throw after the loop, which is
                // the right failure.
                if (coop_fp8_pipeline_ == nullptr) {
                    sel_av.coopmat_fp8 = false;
                    retry = true;
                }
                break;
            case core::MatmulRoute::kCoopmatInwg:
                // INWG not yet dispatched on the host; treat like unavailable.
                sel_av.coopmat = false;
                retry = true;
                break;
            default:
                break;
            }
            if (!retry && a_int8_raw && a_index == 0 && a_fallback_ok &&
                plan.route != core::MatmulRoute::kKsplitW8A8Dp4a &&
                plan.route != core::MatmulRoute::kTiledW8A8Dp4a &&
                plan.route != core::MatmulRoute::kTiledW8A8Dp4a2 &&
                plan.route != core::MatmulRoute::kTiledW8A8Dp4aK32 &&
                plan.route != core::MatmulRoute::kCoopmatI8Cm2) {
                // DP4A did not fire for this round's shape (prefill's
                // batch*m > 8, K past the int32 bound, no module...). The fold
                // kept the fp16 A precisely for this, so switch to it and let
                // the table pick a float route. Clearing sel_feat.a_int8 makes
                // DP4A unreachable for the next pass, so this settles in one
                // extra iteration; the 8-attempt guard still bounds it.
                //
                // Binding 1 was already filled with inputs[0] (the int8 A)
                // above, before selection; swap that one entry to the fp16
                // tensor. Without this the chosen float kernel would read the
                // byte buffer as packed halves and walk off its end.
                a_index = 3;
                dispatch_by_dtype(inputs[3]->dtype(), [&](auto dummy) {
                    using T = decltype(dummy);
                    auto t = core::as_tensor<T>(inputs[3]);
                    objs_[1] = t->as_storage_buffer(m_dev_, nullptr);
                });
                sel_feat.a_int8 = false;
                retry = true;
            }
            if (!retry) {
                break;
            }
            plan = select_with_cache(sel_shape, sel_feat, sel_av, sel_knobs);
        }
        // VKOP_MMPROF: the plan walk plus every secondary-pipeline resolution
        // the attempt loop above performed (a cold module build lands here).
        if (mmprof_) {
            mmprof_route_ = plan.tag;
            mmprof_->mark(mmprof::kSelect);
        }
        // An fp8 A has exactly one route (kCoopmatFp8). If selection did not
        // pick it -- the device lacks the fp8 MMA, N is not a multiple of 8, the
        // module was refused -- there is no fallback: the graph's activation is
        // a byte tensor, and every other kernel would read it as packed halves.
        // Fail loudly with the reason rather than compute a plausible wrong
        // answer. (Unlike the int8 fold, the converter does not keep a float A
        // beside it; see a_fp8_raw.)
        if (a_fp8_raw && weight_fp8 &&
            plan.route != core::MatmulRoute::kCoopmatFp8) {
            throw std::runtime_error(
                "vkop: MatMul '" + get_name() +
                "' has an fp8 activation but no fp8 cooperative-matrix kernel "
                "can take it (route '" + plan.tag + "', m=" + std::to_string(m) +
                " n=" + std::to_string(n) + " k=" + std::to_string(k) +
                "). Needs VK_EXT_shader_float8's cooperative-matrix half, a "
                "listed E4M3/E5M2 16x16x32 fp32-accumulator tile, and n % 8 "
                "== 0; reconvert without the fp8a8 fold on this device.");
        }

        // A folded SwiGLU node carries [x, Wd, Wg, Wu]; only the fold kernel
        // knows what inputs 2/3 mean. Any other route runs a plain down GEMM
        // over x and silently drops gate, up and SiLU, so refuse it.
        if (down_inputs_ok && plan.route != core::MatmulRoute::kDownActFold) {
            throw std::runtime_error(
                "vkop: MatMul " + get_name() +
                " is a folded SwiGLU down_proj (down_act) but the fold kernel "
                "cannot take it (m=" + std::to_string(m) +
                " n=" + std::to_string(n) + " n_up=" +
                std::to_string(down_n_up) + " k_out=" +
                std::to_string(down_k_out) +
                "); any other route would compute x . Wd and drop gate/up. "
                "Reconvert without fuse_swiglu_down_proj.");
        }

        // bf16 activations: only the routes the selector keeps for act_bf16
        // dispatch this op's own (_bf16) module with A read through the bf16
        // decode. Anything else -- odd N lands on reduce_pack, whose pack pass
        // (buffer_matmul_pack) writes fp16 -- has no bf16 kernel.
        if (act_bf16 && !core::matmul_route_takes_bf16_act(plan.route)) {
            throw std::runtime_error(
                "vkop: no bf16 activation kernel for MatMul '" + get_name() +
                "' at m=" + std::to_string(m) + " n=" + std::to_string(n) +
                " k=" + std::to_string(k) + " (the only route left is '" +
                plan.tag + "', which has no bf16 read/write)");
        }

        // The dispatch below reads the plan through these aliases so the
        // kernels' own flags keep their names.
        const bool tiled = plan.route == core::MatmulRoute::kTiled ||
                           plan.route == core::MatmulRoute::kTiledKs;
        const bool ksplit =
            plan.route == core::MatmulRoute::kKsplit ||
            plan.route == core::MatmulRoute::kKsplit512 ||
            plan.route == core::MatmulRoute::kKsplitWide ||
            plan.route == core::MatmulRoute::kKsplitW4Wide ||
            plan.route == core::MatmulRoute::kKsplitW4Wide512 ||
            plan.route == core::MatmulRoute::kKsplitWide512 ||
            plan.route == core::MatmulRoute::kKsplitW8Wide ||
            plan.route == core::MatmulRoute::kKsplitW8Wide512;
        const bool dp4a = plan.route == core::MatmulRoute::kKsplitW8A8Dp4a;
        const bool dp4a_tiled =
            plan.route == core::MatmulRoute::kTiledW8A8Dp4a;
        const bool dp4a_tiled2 =
            plan.route == core::MatmulRoute::kTiledW8A8Dp4a2;
        const bool dp4a_tiled32 =
            plan.route == core::MatmulRoute::kTiledW8A8Dp4aK32;
        const bool cm2_i8 = plan.route == core::MatmulRoute::kCoopmatI8Cm2;
        const bool cm2_f16 = plan.route == core::MatmulRoute::kCoopmatF16Cm2;
        // The int8-A relaxation above is only an ADMISSION: selection still has
        // to pick the one route that reads bytes on both sides. Any other route
        // here would run a float kernel (or a byte-weight/float-activation
        // kernel) over int8 payload bytes and return plausible garbage, so this
        // stays a hard error -- it means the gate and the dispatch disagree,
        // which is a bug, not a slow path. The condition re-derives from
        // a_index: the in-loop fallback above may have switched to the fp16
        // input (a_index = 3), and the copy captured before the loop is stale.
        if (a_int8_raw && a_index == 0 && !dp4a && !dp4a_tiled &&
            !dp4a_tiled2 && !dp4a_tiled32 && !cm2_i8) {
            throw std::runtime_error(
                std::string("vkop: MatMul got an int8 activation but selected "
                            "route '") +
                plan.tag + "', which reads a float A (VKOP_DP4A=" +
                (sel_knobs.dp4a_enabled ? "1" : "0") + ", VKOP_CM2=" +
                (sel_knobs.cm2_enabled ? "1" : "0") + ", dot_product=" +
                (m_dev_->device_traits().integer_dot_product_packed ? "1" : "0") +
                ", cm2=" + (m_dev_->device_traits().coopmat2 ? "1" : "0") +
                ", cm2_module=" + (sel_av.coopmat2_i8 ? "1" : "0") +
                ", module=" + (sel_av.w8a8_dp4a ? "1" : "0") +
                ", tiled_module=" + (sel_av.w8a8_dp4a_tiled ? "1" : "0") +
                ") — no kernel can compute this");
        }
        const bool coopmat = plan.route == core::MatmulRoute::kCoopmat;
        const bool coopmat_i8 = plan.route == core::MatmulRoute::kCoopmatI8;
        const bool coopmat_fp8 = plan.route == core::MatmulRoute::kCoopmatFp8;
        const bool coopmat_sklast =
            plan.route == core::MatmulRoute::kCoopmatSkLast;
        const bool w8_quad =
            plan.route == core::MatmulRoute::kQuad4 && weight_byte;
        const bool w4_quad =
            plan.route == core::MatmulRoute::kQuad4 && weight_4bit;
        // The tile-split-K cut is made here, before the scratch sizing below:
        // the deposit blocks, the fold pass and this host staging must agree,
        // and the cut is a function of the shape alone. The selector returns it
        // only when both modules exist, so an archive without them keeps the
        // unsplit tile and allocates no partials.
        const int ks_n = plan.ks_n;
        // A grouped weight (rep > 1) reads bmap(b) from the shader's unscaled
        // b, and the tile-split-K kernel derives b = gid.z / ks_n -- so it
        // needs the unscaled batch. rep_stride is the product of the leading
        // dims AFTER the grouped axis, so folding it in rescales z's split
        // ring by exactly that stride. Without it, any grouped shape whose
        // grouped axis is not the last leading axis (kv-prefill attention)
        // maps every rep group past the first onto B's wrong slices.
        if (rep > 1)
            para_.rep_stride *= rep;
        // The tile-split-K cut: an even, ordered tiling of [0, K) into ks_n
        // slices. It is derived from the shape alone and lives in no
        // per-dispatch state, because THREE consumers must agree on it -- the
        // deposit blocks (which look their own slice up from gid.z), the fold
        // pass that reduces them, and this host staging that publishes the
        // table. A cut keyed on the replay lane would silently change between
        // an execute round and a cached replay round (m_id_ is not stable),
        // and the fold would then reduce a different partition than the
        // deposit wrote. Allocate the scratch size from the same numbers, so
        // the cut must be computed before the buffer sizing below.
        ks_n_ = ks_n;
        ks_k0_ = 0;
        ks_kstop_ = 0;
        ks_slices_.clear();
        if (ks_n > 1) {
            const int base = k / ks_n;
            const int rem = k - base * ks_n;
            int at = 0;
            for (int z = 0; z < ks_n; ++z) {
                const int lo = at;
                at += base + (z < rem ? 1 : 0);
                ks_slices_.push_back(lo);
                ks_slices_.push_back(at);
            }
            ks_k0_ = ks_slices_[0];
            ks_kstop_ = ks_slices_[1];
        }
        // The odd-N reduce->pack fallback needs scratch; the cooperative-matrix
        // path also needs it (it writes flat fp32 results that the pack pass
        // repacks to half2, regardless of N parity). Even-N fused/reduce paths
        // pack in-shader and bind the dummy for the 4th slot.
        // total may be 0 for a dynamic-shape output that resolved empty (a 0
        // dim). vkCreateBuffer rejects size 0 with
        // VK_ERROR_INITIALIZATION_FAILED on Intel, so clamp to a minimal
        // 16-byte dummy — the dispatch is 0 threads anyway.
        if (fp16_ != 0 &&
            (!fused_fp16 || coopmat || coopmat_i8 || coopmat_fp8 ||
             coopmat_sklast) &&
            ks_n <= 1) {
            // A SwiGLU-folded node's GEMM still computes and deposits the plain
            // [rows, n] product (n = 2*n_up); only the packed OUTPUT is
            // halved. Size the scratch for what the kernel writes, not for
            // `total` (which is the folded output count).
            const size_t scratch_elems =
                static_cast<size_t>(batch) * static_cast<size_t>(m) *
                static_cast<size_t>(n);
            size_t scratch_bytes = scratch_elems * sizeof(float);
            if (scratch_bytes == 0) {
                scratch_bytes = 16;
            }
            // Grow-only pool: recreating a GPU buffer on every execute churns
            // allocations when shapes are stable across rounds.
            //
            // Device-local, and host_visible=false: nothing on the host maps
            // this buffer. A GEMM route writes the fp32 product here and the
            // pack pass reads it back on the GPU, so a HOST_VISIBLE request
            // would only move the product to system memory and make every
            // dispatch pay for it over PCIe. On b3 at 2048^3 the cooperative
            // fp8 route measured 16.23 TF/s with the scratch in VRAM against
            // 1.02 TF/s with it in the host heap -- the same SPIR-V both times.
            // See acquire_scratch.
            if (auto *pool = core::ActivationBufferPool::active()) {
                scratch_ = pool->acquire_scratch(m_dev_, scratch_bytes,
                                                 /*host_visible=*/false);
                scratch_bytes_ = scratch_bytes;
                scratch_is_level_lease_ = true;
            } else if (!scratch_ || scratch_bytes_ < scratch_bytes) {
                scratch_ = std::make_shared<VulkanBuffer>(
                    m_dev_, scratch_bytes,
                    STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                scratch_bytes_ = scratch_bytes;
                scratch_is_level_lease_ = false;
            }
            // The product branch overwrites the same buffer's header words, so
            // a later tiled_ks use of this buffer must restage its control
            // header even if the shape matches the last ks round.
            ks_words_.clear();
            objs_.emplace_back(scratch_);
        } else if (ks_n > 1) {
            // Tile-split-K: the deposit pass writes one fp32 MxN plane per K
            // range, for every batch, and the fold pass walks them as ks_n
            // contiguous M*N planes per batch. Only valid rows/columns are
            // stored -- a padded 64x64 slot per output tile made the scratch
            // traffic equal the weight at M=4 and erased the parallelism win.
            // Words 0..3 are the per-op control header: the debug flag
            // register, then ks_n and the first slice's bounds (the fold pass's
            // own read). The slice table follows at KS_TABLE_OFF, then the
            // partials at KS_PART_OFF -- both word addresses, so the header,
            // the table and the tile data can never alias.
            const size_t ks_table_words = 2 * static_cast<size_t>(ks_n);
            const size_t ks_part_off = ks_table_off_ + ks_table_words;
            size_t ks_bytes =
                (ks_part_off +
                 static_cast<size_t>(batch) * static_cast<size_t>(ks_n) *
                     static_cast<size_t>(m) * static_cast<size_t>(n)) *
                sizeof(float);
            if (!scratch_ || scratch_bytes_ < ks_bytes ||
                scratch_is_level_lease_) {
                // Device-local, like every other scratch. The partials are
                // M*N*ks_n*4 bytes of GPU traffic; a HOST_VISIBLE request with
                // no DEVICE_LOCAL resolves to system memory on a discrete GPU,
                // which made this path pay the whole product over PCIe
                // (measured on L20: 44.7 ms vs ~0.1 ms at m=64, 2048x4096).
                // The control header is staged with a recorded
                // vkCmdUpdateBuffer instead of a mapped write (see below).
                scratch_ = std::make_shared<VulkanBuffer>(
                    m_dev_, ks_bytes,
                    STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                scratch_bytes_ = ks_bytes;
                scratch_is_level_lease_ = false;
                ks_words_.clear();
            }
            // Stage the control header. The header and the slice table are
            // staged HERE, at record time, not at the dispatch: vkCmdUpdateBuffer
            // is recorded into the command buffer, so a cached replay round
            // re-runs the upload together with the recorded dispatches even
            // though this function is skipped then. The cut is a function of
            // the shape, so the recording and replay rounds agree; writing only
            // on a real change keeps the steady state to one vector compare.
            {
                std::vector<uint32_t> hdr;
                hdr.reserve(ks_part_off);
                hdr.push_back(0);
                hdr.push_back(static_cast<uint32_t>(ks_n));
                hdr.push_back(static_cast<uint32_t>(ks_k0_));
                hdr.push_back(static_cast<uint32_t>(ks_kstop_));
                // The whole cut, so the deposit can find its slice from gid.z
                // and the fold can reject a set of K ranges that do not tile
                // [0, K) exactly. KS_HDR words precede it; the partials follow.
                for (int v : ks_slices_) {
                    hdr.push_back(static_cast<uint32_t>(v));
                }
                hdr.resize(ks_part_off, 0);
                if (hdr != ks_words_) {
                    ks_words_ = hdr;
                    set_did_host_work_last_round(true);
                }
                // Recorded unconditionally: this is a NEW command buffer each
                // recording round (round 1 is the one kept and replayed), and
                // vkCmdUpdateBuffer lives in the command buffer, not in a
                // persistent host mapping. A replayed recording already
                // carries the upload made when it was recorded.
                stage_scratch_header(*scratch_, hdr);
            }
            objs_.emplace_back(scratch_);
        } else {
            objs_.emplace_back(dummy_buffer_);
        }

        // binding 4: the quantized weight's dequant scale table (per column for
        // int8 and fp8, per [K group, column] for the 4-bit formats), or a
        // dummy to keep the descriptor set fully bound (same convention as
        // Conv2d).
        if (weight_byte || weight_4bit) {
            dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[scale_index], /*is_output=*/false);
            });
        } else {
            objs_.emplace_back(dummy_buffer_);
        }

        // binding 5: the fp32 factor that multiplies NVFP4's block scales, or a
        // dummy so the descriptor set stays fully bound for every other format.
        if (weight_nvfp4) {
            dispatch_by_dtype(inputs[global_index]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[global_index], /*is_output=*/false);
            });
        } else {
            objs_.emplace_back(dummy_buffer_);
        }

        // binding 6: the attention-bias tensor appended to a plain 2-input
        // MatMul by fuse_scale_bias_into_matmul (inputs[2]). The converter only
        // folds onto a plain [A,B] MatMul, so a quantized weight (which already
        // uses inputs[2..] for its scale table) never lands here. A dummy keeps
        // the descriptor set fully bound for every other MatMul.
        if (epi_bias_ && inputs.size() > 2 && inputs[2] != nullptr) {
            dispatch_by_dtype(inputs[2]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[2], /*is_output=*/false);
            });
        } else {
            objs_.emplace_back(dummy_buffer_);
        }

        para_.M = m;
        para_.N = n;
        para_.K = k;
        para_.C = batch;
        para_.fp32 = (fp16_ != 0) ? 0 : 1;
        para_.transB = transB_ ? 1 : 0;
        para_.tile = (tiled || dp4a_tiled || dp4a_tiled2) ? 1 : 0;
        para_.weight_int8 = weight_byte ? 1 : 0;
        para_.fp8 = weight_fp8 ? 1 : 0;
        para_.fp8_e5m2 = bkind == core::ElemKind::kFloat8E5M2 ? 1 : 0;
        // A BITFIELD, because the push constant is exactly 128 bytes and bf16
        // is the last int: bit 0 = B is bf16, bit 1 = the ACTIVATION is.
        // They are independent -- a quantized weight (int4/fp8) beside a bf16
        // activation sets only bit 1, and reading that as "B is fp16, A is
        // fp16" is what fed bf16 bits through unpackHalf2x16 (measured: a
        // MatMul emitting 1056 NaN from an all-1/8 softmax). act_bf16 is the
        // flag computed with the operand checks above.
        para_.bf16 = (weight_bf16 ? 1 : 0) | (act_bf16 ? 2 : 0);
        para_.w8_quad = (w8_quad && !ksplit && !tiled) ? 1 : 0;
        // main() tests uPC.ksplit before uPC.tile, so raising both flags makes
        // the host's tile dispatch (y = UP_DIV(m,64)) run the split-K GEMV,
        // which takes its output row from gl_WorkGroupID.y and so writes only
        // row 0 -- rows 1..m-1 keep whatever the buffer held. The two gates
        // overlap for 3 <= batch*m <= 8; there the tile is also the faster
        // kernel (m=8, K=2048 N=6144: 1.54 ms tiled vs ~3.0 ms of GEMV
        // re-reading the weight per row). The selector's tile row pre-empts the
        // split-K rows, so `ksplit` is already false whenever `tiled` is set;
        // the two flags cannot disagree.
        // SwiGLU down fold: x's true column count (see K_act above). Set for
        // every route of a down_act op; the non-fold routes read it with the
        // plain kernels' x stride, the fold route overwrites K with the up
        // width and reads it directly.
        para_.K_act = k;
        // The DP4A route is a split-K GEMV like the others, so the shader's
        // ksplit flag must be up for it too -- otherwise the module takes its
        // even-N fused branch and never reaches the dot-product loop.
        para_.ksplit = ((ksplit || dp4a) && !tiled) ? 1 : 0;
        // para_ persists across executes and the down fold raises ks_part for
        // its fold pass without lowering it again, so a later plain split-K
        // dispatch on this module would run the fold entry in place of its
        // deposit. Clear it with every other per-dispatch constant; the fold
        // block sets its own 0/1 pair just below.
        para_.ks_part = 0;
        para_.wide = plan.wide ? 1 : 0;
        para_.ksplit_q = plan.ksplit_q;
        // SwiGLU gate/up fold. The fp16 WIDE split-K GEMV and the Apple
        // coopmat GEMM (coop8) apply silu(g) * u in their own epilogue
        // (uPC.wide == 2). The generic cooperative-matrix GEMM has no such
        // epilogue but always deposits the plain [rows, 2*N_up] fp32 product
        // into the flat scratch and packs it, so its pack pass applies the
        // activation (swiglu_in_pack_). Every other route repoints objs_[0] at
        // a scratch buffer and finishes with submit_swiglu_pack().
        swiglu_pack_ = false;
        swiglu_coop8_ = false;
        swiglu_in_pack_ = false;
        swiglu_bias_ = nullptr;
        swiglu_gelu_ = gelu_;
        if (col_bias_) {
            // No Vulkan kernel adds a column bias on the routes reached here:
            // every one of them writes the plain [rows, N] product (scaled, for
            // a quantized weight) into the scratch and the pack pass adds the
            // bias (then silu(g) * u under swiglu). That includes a FLOAT
            // weight: the epi_bias epilogue would avoid the second dispatch,
            // but every route that carries it forbids split-K, and split-K is
            // what a dense decode MatMul depends on -- so the bias belongs on
            // the pack pass, which costs the dispatch the standalone Add cost.
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(batch) * m *
                                       n * sizeof(uint16_t);
            if (!swiglu_scratch_ || swiglu_scratch_bytes_ < bytes) {
                swiglu_scratch_ = std::make_shared<VulkanBuffer>(
                    m_dev_, bytes, STORAGE,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                swiglu_scratch_bytes_ = bytes;
            }
            if ((n % 8) != 0) {
                throw std::runtime_error(
                    "vkop: MatMul col_bias needs N % 8 == 0, got " +
                    std::to_string(n));
            }
            swiglu_out_ = objs_[0];
            objs_[0] = swiglu_scratch_;
            swiglu_pack_ = true;
            swiglu_rows_ = batch * m;
            swiglu_nup_ = swiglu_ ? n / 2 : n;
            swiglu_bias_ = core::as_tensor<float>(inputs[2])->as_storage_buffer(
                m_dev_, nullptr);
        } else if (swiglu_) {
            // The 4-bit WIDE GEMV stores through ks_store_wide -- the same
            // epilogue the fp16 WIDE route uses -- so it takes uPC.wide == 2
            // exactly like kKsplitWide. Without it here the 4-bit route would
            // fall into the scratch+pack branch below, which is correct but
            // costs a second dispatch (and the nibble kernels write the plain
            // [M, 2*N] product, which is what the pack pass expects).
            const bool gemv = plan.route == core::MatmulRoute::kKsplitWide ||
                              plan.route == core::MatmulRoute::kKsplitWide512 ||
                              plan.route == core::MatmulRoute::kKsplitW4Wide ||
                              plan.route == core::MatmulRoute::kKsplitW4Wide512 ||
                              plan.route == core::MatmulRoute::kKsplitW8Wide ||
                              plan.route ==
                                  core::MatmulRoute::kKsplitW8Wide512;
            // The 4-column split-K GEMV on a transB B (matmul16_ksplit_transb)
            // applies it in ks_store_flat_at, flagged by the same wide == 2:
            // a transB B never reaches the WIDE kernel the flag selects
            // otherwise (the shader keys that choice on transB too).
            const bool gemv_transb =
                transB_ && (plan.route == core::MatmulRoute::kKsplit ||
                            plan.route == core::MatmulRoute::kKsplit512);
            if (plan.route == core::MatmulRoute::kCoopvecSwiglu) {
                // The coopvec SwiGLU kernel applies silu(gate)*up ITSELF, in
                // the same dispatch as the two matmuls. Nothing to fold here:
                // falling through to the scratch+pack arm below would repoint
                // objs_[0] at a scratch buffer and run the pack pass, applying
                // the activation a second time to already-activated values.
                // (Its output tensor is the folded [batch, m, n/2] and the
                // kernel writes it directly.)
            } else if (gemv || gemv_transb) {
                para_.wide = 2;
            } else if (plan.route == core::MatmulRoute::kTiled &&
                       coop8_eligible(m, n, k) && coop8_pipeline() != nullptr) {
                swiglu_coop8_ = true;
            } else if (coopmat) {
                // Generic cooperative-matrix GEMM: its epilogue has no
                // activation, but it always deposits the plain [rows, 2*n_up]
                // fp32 product into the flat scratch buffer and then runs
                // matmul_pack.comp. Leave objs_[0] alone and let that pack pass
                // apply silu(g)*u while it converts to half2 (uPC.swiglu) --
                // no extra dispatch, and the scratch is already sized and
                // allocated by the coopmat block below.
                swiglu_in_pack_ = true;
                swiglu_rows_ = batch * m;
                swiglu_nup_ = n / 2;
            } else {
                // Scratch + pack for every other route: objs_[0] is repointed
                // at an interleaved half buffer so the kernel's normal output
                // is the plain [rows, 2*n_up] product, and execute() then runs
                // submit_swiglu_pack() to finish silu(g)*u.
                const VkDeviceSize bytes = static_cast<VkDeviceSize>(batch) *
                                           m * n * sizeof(uint16_t);
                if (!swiglu_scratch_ || swiglu_scratch_bytes_ < bytes) {
                    swiglu_scratch_ = std::make_shared<VulkanBuffer>(
                        m_dev_, bytes, STORAGE,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    swiglu_scratch_bytes_ = bytes;
                }
                swiglu_out_ = objs_[0];
                objs_[0] = swiglu_scratch_;
                swiglu_pack_ = true;
                swiglu_rows_ = batch * m;
                swiglu_nup_ = n / 2;
            }
        }
        // Mirrored for the route log. set_route runs later, at the dispatch
        // site, and the split-K launch geometry is exactly what a route line
        // needs in order to explain an occupancy shortfall.
        route_q_ = plan.ksplit_q;
        route_wide_ = plan.wide;
        para_.w4 = weight_4bit ? 1 : 0;
        para_.nf4 = weight_nf4 ? 1 : 0;
        para_.nvfp4 = weight_nvfp4 ? 1 : 0;
        para_.uint4 = weight_uint4 ? 1 : 0;
        para_.group = weight_4bit ? group_size : 0;
        para_.rep = rep;
        para_.rep_stride = rep_stride;
        para_.a_dim = a_dim;
        para_.b_dim = b_dim;
        para_.b_shared = b_shared;
        // Plan C: tile-split-K hands the block its own K range through the
        // SCRATCH buffer (word 1 = ks_n, words 2/3 = the first slice, then the
        // slice table). Push constants cannot carry it: four ints at the struct
        // tail push sizeof(GpuMatMulParam) past the 128-byte limit, which
        // collapses the push_constant block to a 4-byte range and zeroes EVERY
        // constant after it -- including K, on which the tiled K window
        // depends.
        // The DP4A kernel computes acc * a_scale * weight_scale: its epilogue
        // slot carries the activation scale, not the attention QK^T scale.
        // The DP4A kernel computes acc * a_scale * weight_scale: its epilogue
        // slot carries the activation scale, not the attention QK^T scale.
        // cm2 i8 has the identical operand contract (int8 A from the graph's
        // QuantizeLinear), so it reads the same slot. Leaving it out is exactly
        // the err 1.3e+02 the first bench run reported: the kernel would
        // multiply by epi_scale_ (1.0) and return the un-dequantized sum.
        // dp4a_tiled32 is the SAME module source (matmul16_dp4a_tiled) built
        // with -DDP4A_K32, so its epilogue reads uPC.epi_scale the same way and
        // must be listed too.
        // coopmat_fp8 is the fp8 sibling of that same contract -- an fp8 A the
        // graph quantized, dequantized by acc * a_scale * weight_scale -- so it
        // reads the same slot for the same reason.
        para_.epi_scale = (dp4a || dp4a_tiled || dp4a_tiled2 || dp4a_tiled32 ||
                           cm2_i8 || coopmat_fp8)
                              ? a_scale_
                              : epi_scale_;
        para_.epi_bias = epi_bias_ ? 1 : 0;
        // The bias is [B,1,q,kv] broadcast over the head axis, so its element
        // count is B*M*N while the output's is batch*M*N (batch = B*heads).
        // epi_bias_batch = B = bias_elems / (M*N); the shader divides the flat
        // batch by this to land each output row on its bias row.
        if (epi_bias_ && inputs.size() > 2 && inputs[2] != nullptr && m > 0 &&
            n > 0) {
            const size_t bias_elems =
                inputs[2]->size() / core::elem_bytes(inputs[2]->elem_kind(), 1);
            para_.epi_bias_batch =
                static_cast<int>(bias_elems / (static_cast<size_t>(m) * n));
        } else {
            para_.epi_bias_batch = 0;
        }
        // Plan B: when the host decides this MatMul is an attention QK^T whose
        // trailing Softmax can be fused, the kernel reduces each row over all N
        // columns in one workgroup and writes normalized values. The dispatch
        // is (batch*M, 1, 1) -- one workgroup per output row. The selector's
        // attn_softmax row owns the gate (fp16, even N, fp16 weight, N and K
        // bounds); this only publishes the flag the shader tests.
        para_.attn_softmax =
            plan.route == core::MatmulRoute::kAttnSoftmax ? 1 : 0;

        // VKOP_MMPROF: push constants, scratch sizing and the SwiGLU/epilogue
        // setup are all behind us; what follows is the dispatch ladder.
        if (mmprof_)
            mmprof_->mark(mmprof::kPrep);

        // Plan B: fused QK^T+scale+bias+Softmax. One workgroup per output row
        // (batch*M rows); the kernel does the K-dot, applies the epilogue, and
        // reduces each row to exp(x-max)/sum in-place, so the standalone
        // FusedElemwise + 2-dispatch Softmax all vanish. Must pre-empt coopmat
        // (which writes flat fp32 to scratch + a separate pack pass and cannot
        // do the row reduction). Gating on attn_softmax already excludes quant
        // and odd-N; this only fires on attention QK^T decode (small M).
        if (para_.attn_softmax) {
            // matmul.comp tests uPC.ksplit *before* uPC.attn_softmax, and the
            // split-K gate above is true for a wide-K attention head (K >= 256
            // with batch*M <= 8). Left raised, this grid (one workgroup per
            // output row) would run the split-K GEMV instead, which takes its
            // output row from WorkGroupID.y -- so only row 0 was written and
            // without the epilogue or the softmax. The fused path owns the
            // dispatch, so clear the flags it pre-empts.
            para_.ksplit = 0;
            set_route(plan.tag, batch, m, n, k, rep);
            if (try_submit_bda(batch * m, 1, 1)) {
                return;
            }
            submit(&para_, batch * m, 1, 1);
            return;
        }

        // coopvec shared-matrix VMM (fp16, transB=1, m>1). The kernel writes
        // fp16 straight to the output, so it needs no scratch or pack tail --
        // a single dispatch, like the plain coopmat but with one workgroup per
        // (M_BLK row band x 32 activation rows). The selector's gate enforces
        // batch == 1 (the kernel dispatches one z layer); an earlier version of
        // this comment claimed that without the gate actually checking it.
        if (plan.route == core::MatmulRoute::kCoopvecVmm) {
            // The selector's ladder picked the M_BLK rung for this shape; the
            // same value drives the pipeline choice and the grid, so the band
            // the workgroup covers is the one the kernel was built for.
            const int mblk =
                plan.coopvec_mblk > 0 ? plan.coopvec_mblk : core::kCoopvecMBlk;
            if (VulkanPipeline *pipe = coopvec_vmm_pipeline(mblk)) {
                const int rung = coopvec_mblk_index(mblk);
                set_route(plan.tag, batch, m, n, k, rep);
                fillDescriptorWrites(coopvec_vmm_ds_[rung][m_id_]);
                pipe->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*pipe, coopvec_vmm_ds_[rung][m_id_]);
                m_cmd_->push_constants(*pipe, sizeof(matmul::GpuMatMulParam),
                                       &para_);
                dispatch_and_record(UP_DIV(n, mblk), UP_DIV(m, 32), 1, &para_);
                return;
            }
            // Unreachable in practice: availability above probes the pipeline,
            // so a null here means the build failed between selection and
            // dispatch. Rather than run a route's fallback silently, fail loud
            // -- a silent fallback on a mis-gated route is how a wrong answer
            // ships (see the int8-A guard above).
            throw std::runtime_error(
                "vkop: MatMul " + get_name() +
                " selected coopvec_vmm but its pipeline is unavailable (no "
                "archive key or the driver refused the module)");
        }

        // coopvec shared-matrix VMM with the SwiGLU gate/up fold fused in
        // (kCoopvecSwiglu). Same geometry as the plain VMM arm above, but the
        // kernel also applies silu(gate)*up and reads the interleaved
        // [2*n_up, K] weight, so `n` here is the PRE-fold width 2*n_up and the
        // output has n/2 columns. The grid walks the weight rows (2*n_up) in
        // M_BLK bands; each band writes M_BLK/2 output columns.
        if (plan.route == core::MatmulRoute::kCoopvecSwiglu) {
            const int mblk =
                plan.coopvec_mblk > 0 ? plan.coopvec_mblk : core::kCoopvecMBlk;
            if (VulkanPipeline *pipe = coopvec_swiglu_pipeline(mblk)) {
                const int rung = coopvec_mblk_index(mblk);
                set_route(plan.tag, batch, m, n, k, rep);
                fillDescriptorWrites(coopvec_swiglu_ds_[rung][m_id_]);
                pipe->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*pipe, coopvec_swiglu_ds_[rung][m_id_]);
                // The kernel reads n as the weight row count (2*n_up) and
                // halves it for both the store stride and the column index.
                m_cmd_->push_constants(*pipe, sizeof(matmul::GpuMatMulParam),
                                       &para_);
                dispatch_and_record(UP_DIV(n, mblk), UP_DIV(m, 32), 1, &para_);
                return;
            }
            throw std::runtime_error(
                "vkop: MatMul " + get_name() +
                " selected coopvec_swiglu but its pipeline is unavailable (no "
                "archive key or the driver refused the module)");
        }

        // coopvec shared-matrix VMM at int8 precision with runtime activation
        // quantization (kCoopvecW8A8). Same geometry as the fp16 VMM arm above
        // (grid (n/M_BLK, m/32), one lane per activation row), but the kernel
        // also quantizes its own row and applies the int8 weight's per-column
        // scale, writing the finished fp16 output -- no scratch, no pack pass.
        // The layout comes from transB: 1 = [N, K] row-major, 0 = the
        // converter's [K, N] read column-major.
        if (plan.route == core::MatmulRoute::kCoopvecW8A8) {
            const int mblk =
                plan.coopvec_mblk > 0 ? plan.coopvec_mblk : core::kCoopvecMBlk;
            if (VulkanPipeline *pipe = coopvec_w8a8_pipeline(mblk, transB_)) {
                const int rung = coopvec_mblk_index(mblk);
                const int li = transB_ ? 0 : 1;
                set_route(plan.tag, batch, m, n, k, rep);
                fillDescriptorWrites(coopvec_w8a8_ds_[rung][li][m_id_]);
                pipe->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*pipe, coopvec_w8a8_ds_[rung][li][m_id_]);
                m_cmd_->push_constants(*pipe, sizeof(matmul::GpuMatMulParam),
                                       &para_);
                dispatch_and_record(UP_DIV(n, mblk), UP_DIV(m, 32), 1, &para_);
                return;
            }
            throw std::runtime_error(
                "vkop: MatMul " + get_name() +
                " selected coopvec_w8a8 but its pipeline is unavailable (no "
                "archive key or the driver refused the module)");
        }

        // Cooperative-matrix fp16 path (Intel ARL subgroup MMA): ONE dispatch
        // reads fp16 A/B, accumulates in fp32 via coopMatMulAdd, and writes
        // flat fp32 to the scratch buffer. Workgroup footprint is BM=16 (M) x
        // BN=32 (N); batch is the z dispatch dim (shader reads gl_WorkGroupID.z
        // as the batch index). The accumulator replaces the naive per-element
        // MAC loop; the scratch+pack structure is preserved for odd-N safety.
        // This is the highest-priority fp16 path — it pre-empts
        // tiled/ksplit/fused/reduce, which remain the fallback for quantized or
        // non-coopmat hardware.
        if (coopmat_i8) {
            // int8 weight x runtime-quantized int8 activation (SINT8 MMA).
            // Same scratch + pack tail as the fp16 coopmat path. The grid uses
            // the footprint of whichever SINT8 tile was probed (32x64 on Ada's
            // 16x16x32, 16x32 on ARL's 8x8x32).
            //
            // The shared row strides were baked into the pipeline as
            // specialization constants when the module was probed (see
            // coop_i8_pipeline(): one module per tile, specialized per device),
            // so this dispatch pushes no stride -- that is what keeps the load's
            // address math foldable. The values came from the same DeviceProfile
            // the probe's legality check used, so "accepted" and "legal stride"
            // cannot disagree.
            set_route(plan.tag, batch, m, n, k, rep);
            bool i8_bda_used = false;
            VkDescriptorSet *i8_bda_ds = nullptr;
            VulkanPipeline *i8_bda_pipe =
                coop_bda_for(coop_i8_pipeline_.get(), &i8_bda_ds);
            if (i8_bda_pipe && i8_bda_ds && fill_coop_table()) {
                m_cmd_->bind(*i8_bda_pipe, *i8_bda_ds);
                m_cmd_->push_constants(*i8_bda_pipe,
                                       sizeof(matmul::GpuMatMulParam), &para_);
                dispatch_and_record(UP_DIV(n, coop_i8_bn_),
                                    UP_DIV(m, coop_i8_bm_), batch, &para_,
                                    sizeof(para_));
                bda_dispatched_ = true;
                i8_bda_used = true;
            }
            if (!i8_bda_used) {
                fillDescriptorWrites(coop_i8_ds_[m_id_]);
                coop_i8_pipeline_->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*coop_i8_pipeline_, coop_i8_ds_[m_id_]);
                m_cmd_->push_constants(*coop_i8_pipeline_,
                                       sizeof(matmul::GpuMatMulParam), &para_);
                dispatch_and_record(UP_DIV(n, coop_i8_bn_),
                                    UP_DIV(m, coop_i8_bm_), batch, &para_);
            }

            scratch_->shaderWriteBarrier(m_cmd_->get());
            // The coopmat-i8 kernel always deposits the full [rows, n] product
            // into the fp32 scratch (n = 2*n_up for a SwiGLU fold), while
            // `total` counts the folded output elements (batch*m*n_out).
            // Packing only `total` would leave the second half of the scratch
            // untouched, and the SwiGLU pass then emits zeros for it.
            const int pack_total = swiglu_ ? total * 2 : total;
            if (submit_pack_bda(pack_total)) {
                return;
            }

            int nwords = (pack_total + 1) / 2;
            MatMulPackPC pack_pc{};
            pack_pc.total = pack_total;
            fillDescriptorWrites(pack_ds_[m_id_]);
            pack_pipeline_->updateDescriptorSets(ds_writes_);
            m_cmd_->bind(*pack_pipeline_, pack_ds_[m_id_]);
            m_cmd_->push_constants(*pack_pipeline_, sizeof(MatMulPackPC),
                                   &pack_pc);
            dispatch_and_record(UP_DIV(nwords, 256), 1, 1, &pack_pc);
            return;
        }

        if (coopmat_fp8) {
            // fp8 weight x GRAPH-PROVIDED fp8 activation (E4M3/E5M2 MMA).
            // Structurally the int8 arm above: stage bytes, accumulate, write
            // flat fp32 into the scratch, then the same pack pass narrows it.
            // What differs is the kernel's contract -- A is NOT quantized here,
            // it arrives as the converter's QuantizeLinear output -- so the only
            // host-side duties are the descriptor bind and the epilogue scale.
            //
            // The kernel's FP8_T is fixed at build time (E4M3 unless the key
            // says e5m2), so the module and the tensors' encoding must agree or
            // one format's bytes get read as the other. That is now a SELECTION
            // between the two probed modules rather than a hard error: a device
            // that listed both tiles has both pipelines, so an E5M2 model runs
            // on the E5M2 module. The throw is left for the case the archive
            // really does lack the format (a build without -DFP8_E5M2, or a
            // device that lists only the E4M3 tile).
            const bool want_e5m2 =
                inputs[0]->elem_kind() == core::ElemKind::kFloat8E5M2;
            VulkanPipeline *fp8_pipe = coop_fp8_pipeline_.get();
            VkDescriptorSet *fp8_ds = &coop_fp8_ds_[m_id_];
            if (want_e5m2 != coop_fp8_e5m2_) {
                if (!coop_fp8_e5m2_pipeline_) {
                    throw std::runtime_error(
                        "vkop: MatMul '" + get_name() +
                        "' selected the fp8 cooperative matrix but the "
                        "module's format (" +
                        (coop_fp8_e5m2_ ? "E5M2" : "E4M3") +
                        ") does not match the activation's (" +
                        (want_e5m2 ? "E5M2" : "E4M3") +
                        "), and no module of the needed format was accepted by "
                        "this device (archive built without it?)");
                }
                fp8_pipe = coop_fp8_e5m2_pipeline_.get();
                fp8_ds = &coop_fp8_e5m2_ds_[m_id_];
            }
            set_route(plan.tag, batch, m, n, k, rep);
            bool fp8_bda_used = false;
            VkDescriptorSet *fp8_bda_ds = nullptr;
            VulkanPipeline *fp8_bda_pipe = coop_bda_for(fp8_pipe, &fp8_bda_ds);
            if (fp8_bda_pipe && fp8_bda_ds && fill_coop_table()) {
                m_cmd_->bind(*fp8_bda_pipe, *fp8_bda_ds);
                m_cmd_->push_constants(*fp8_bda_pipe,
                                       sizeof(matmul::GpuMatMulParam), &para_);
                dispatch_and_record(UP_DIV(n, coop_fp8_bn_),
                                    UP_DIV(m, coop_fp8_bm_), batch, &para_,
                                    sizeof(para_));
                bda_dispatched_ = true;
                fp8_bda_used = true;
            }
            if (!fp8_bda_used) {
                fillDescriptorWrites(*fp8_ds);
                fp8_pipe->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*fp8_pipe, *fp8_ds);
                m_cmd_->push_constants(*fp8_pipe,
                                       sizeof(matmul::GpuMatMulParam), &para_);
                dispatch_and_record(UP_DIV(n, coop_fp8_bn_),
                                    UP_DIV(m, coop_fp8_bm_), batch, &para_);
            }

            scratch_->shaderWriteBarrier(m_cmd_->get());
            // Same folded-output accounting as the int8 arm: the kernel writes
            // the full [rows, n] product, while `total` counts the folded
            // elements. (The fp8 predicate rejects down_act, so swiglu_ is the
            // only way n could be doubled; kept identical to the int8 tail.)
            const int pack_total = swiglu_ ? total * 2 : total;
            if (submit_pack_bda(pack_total)) {
                return;
            }

            int nwords = (pack_total + 1) / 2;
            MatMulPackPC pack_pc{};
            pack_pc.total = pack_total;
            fillDescriptorWrites(pack_ds_[m_id_]);
            pack_pipeline_->updateDescriptorSets(ds_writes_);
            m_cmd_->bind(*pack_pipeline_, pack_ds_[m_id_]);
            m_cmd_->push_constants(*pack_pipeline_, sizeof(MatMulPackPC),
                                   &pack_pc);
            dispatch_and_record(UP_DIV(nwords, 256), 1, 1, &pack_pc);
            return;
        }
        if (coopmat) {
            // The tile this shape measures best on, or one of the larger builds
            // of the same 16x16x16 module when the shape calls for it. A bigger
            // block halves the traffic per FLOP but divides the grid by the
            // same factor, so pick_coop_geo gates each on the shape. Only the
            // 16x16x16 tile has ACC builds, hence the tile16 guard.
            CoopPick pick = pick_coop_tile(m, n);
            VulkanPipeline *pipe = pick.pipe;
            VkDescriptorSet *ds = pick.ds;
            int bm = pick.bm;
            int bn = pick.bn;
            // Dispatch-time variant selection: MatmulPlan::bm/bn (set by
            // KernelSelect's smart tile selector) overrides the default
            // pick when it names a specific workgroup tile that we probed
            // at set_runtime_device time. Falls back to the default if the
            // requested variant was not probed (archive lacks the key, or
            // the driver rejected it). Only applies to fp16 coopmat plain
            // path — coop16 ACC geometries and SkLast keep their own routes.
            // VKOP_FORCE_BM / VKOP_FORCE_BN override for isolated variant
            // validation — takes priority over both the default pick and
            // MatmulPlan::bm/bn.
            static const int force_bm = [] {
                const char *env = std::getenv("VKOP_FORCE_BM");
                return env ? std::atoi(env) : 0;
            }();
            static const int force_bn = [] {
                const char *env = std::getenv("VKOP_FORCE_BN");
                return env ? std::atoi(env) : 0;
            }();
            int want_bm = force_bm > 0 ? force_bm : plan.bm;
            int want_bn = force_bn > 0 ? force_bn : plan.bn;
            bool no_pack = coop_no_pack_pass_;
            // -----------------------------------------------------------
            // HIGHEST PRIORITY: force by archive key (VKOP_FORCE_SPVKEY).
            // Searches first the primary fp16 coopmat pipeline, then the
            // alt variants. When hit, bm/bn/tile16 cover paths all skip
            // so the chosen pipeline stays consistent with its geometry.
            // -----------------------------------------------------------
            bool force_key_hit = false;
            static const char *const force_key =
                std::getenv("VKOP_FORCE_SPVKEY");
            if (force_key && force_key[0] != 0) {
                // primary pipeline
                if (coop_pipeline_ &&
                    strcmp(force_key, primary_coop_key_) == 0) {
                    pipe = coop_pipeline_.get();
                    ds = coop_ds_;
                    bm = coop_bm_;
                    bn = coop_bn_;
                    force_key_hit = true;
                } else {
                    for (auto &alt : coop_fp16_alts_) {
                        if (alt.key && strcmp(alt.key, force_key) == 0 &&
                            alt.pipe) {
                            pipe = alt.pipe;
                            ds = alt.ds;
                            bm = alt.bm;
                            bn = alt.bn;
                            no_pack = !alt.writes_scratch;
                            force_key_hit = true;
                            break;
                        }
                    }
                }
                if (force_key_hit) {
                    std::fprintf(stderr,
                                 "[coopmat] FORCED key=%s pipe=%p bm=%d bn=%d\n",
                                 force_key, (void *)pipe, bm, bn);
                } else {
                    std::fprintf(stderr,
                                 "[coopmat] WARNING: VKOP_FORCE_SPVKEY=%s not "
                                 "found (probe/archive missing?); falling back\n",
                                 force_key);
                }
            }
            // BM/BN override — only applies when key-force did NOT already land
            // (key-force wins absolutely; BM/BN kept for backward compat but
            // warned when it would otherwise be superseded by pick.tile16).
            bool force_bm_bn_hit = false;
            if (!force_key_hit && want_bm > 0 && want_bn > 0 &&
                (want_bm != bm || want_bn != bn)) {
                for (auto &alt : coop_fp16_alts_) {
                    if (alt.bm == want_bm && alt.bn == want_bn && alt.pipe) {
                        pipe = alt.pipe;
                        ds = alt.ds;
                        bm = alt.bm;
                        bn = alt.bn;
                        no_pack = !alt.writes_scratch;
                        force_bm_bn_hit = true;
                        break;
                    }
                }
                if (!force_bm_bn_hit) {
                    std::fprintf(stderr,
                                 "[coopmat] WARNING: VKOP_FORCE_BM/BN=%d/%d "
                                 "not in probed fp16 alt variants; ignored\n",
                                 want_bm, want_bn);
                }
            }
            // pick.tile16 ACC geometry path — MUST NOT clobber any forced
            // (key or BM/BN) pipe. Covering it is what segfaulted on Ada
            // 16x8x16: user forced bm=32/bn=32, alt picked correctly, then
            // tile16 unconditionally overwrote to bm=64/bn=64 → pipe/bm/bn
            // mismatch → segfault. We only let this branch run on the
            // default pick (no force) and record a WARNING when a force
            // landed but tile16 would have otherwise overwritten it.
            if (pick.tile16) {
                const int acc_mode = coop_acc_mode();
                CoopGeo *geo = nullptr;
                if (acc_mode == 0) {
                    geo = pick_coop_geo(m, n, batch);
                } else if (acc_mode != 11) {
                    for (auto &g : coop_geos_) {
                        if (g.acc == acc_mode) {
                            geo = &g;
                        }
                    }
                }
                if (geo != nullptr && coop_geo_pipeline(*geo) != nullptr) {
                    if (force_key_hit || force_bm_bn_hit) {
                        std::fprintf(stderr,
                                     "[coopmat] WARNING: pick.tile16 ACC "
                                     "path would overwrite forced pipe; "
                                     "keeping forced pipe (bm=%d, bn=%d)\n",
                                     bm, bn);
                    } else {
                        pipe = geo->pipe;
                        ds = geo->ds;
                        bm = geo->bm;
                        bn = geo->bn;
                        // Prefer the SELF_PACK build of the same geometry when
                        // this node can use it: it writes the packed output
                        // itself, so the whole scratch + pack dispatch (36% of
                        // this route's time on PPU) disappears.
                        if (coop_selfpack_ok(n) &&
                            coop_geo_selfpack_pipeline(*geo) != nullptr) {
                            pipe = geo->pipe_sp;
                            ds = geo->ds_sp;
                            no_pack = true;
                        }
                    }
                }
            }
            // Defensive: pipe vs bm/bn consistency check before dispatch.
            // Without this a silent mismatch segfaults deep in Vulkan; now
            // we abort with a clear reason.
            if (pipe == nullptr) {
                std::fprintf(stderr,
                             "[coopmat] FATAL: no pipeline selected for "
                             "route=%s m=%d n=%d k=%d bm=%d bn=%d — abort\n",
                             plan.tag, m, n, k, bm, bn);
                std::abort();
            }
            set_route(plan.tag, batch, m, n, k, rep);
            // Override route_info with the full coopmat dispatch context:
            // which variant, workgroup tile, grid, and key push-constants.
            {
                char buf[256];
                snprintf(buf, sizeof(buf),
                    "%s bm=%d bn=%d grid=(%d,%d,%d) "
                    "batch=%d m=%d n=%d k=%d transB=%d rep=%d "
                    "ksplit=%d epi_bias=%d weight_int8=%d wide=%d",
                    plan.tag, bm, bn,
                    UP_DIV(n, bn), UP_DIV(m, bm), batch,
                    batch, m, n, k, transB_ ? 1 : 0, rep,
                    para_.ksplit, para_.epi_bias,
                    para_.weight_int8, para_.wide);
                route_override_ = buf;
            }
            bool coop_bda_used = false;
            VkDescriptorSet *bda_ds = nullptr;
            VulkanPipeline *bda_pipe = coop_bda_for(pipe, &bda_ds);
            if (bda_pipe && bda_ds && fill_coop_table()) {
                m_cmd_->bind(*bda_pipe, *bda_ds);
                m_cmd_->push_constants(*bda_pipe,
                                       sizeof(matmul::GpuMatMulParam), &para_);
                dispatch_and_record(UP_DIV(n, bn), UP_DIV(m, bm), batch, &para_,
                                    sizeof(para_));
                bda_dispatched_ = true;
                coop_bda_used = true;
            }
            if (!coop_bda_used) {
                fillDescriptorWrites(ds[m_id_]);
                pipe->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*pipe, ds[m_id_]);
                m_cmd_->push_constants(*pipe, sizeof(matmul::GpuMatMulParam),
                                       &para_);
                dispatch_and_record(UP_DIV(n, bn), UP_DIV(m, bm), batch, &para_);
            }

            if (!no_pack) {
                // Barrier: flush coopmat's scratch writes for pack's reads.
                scratch_->shaderWriteBarrier(m_cmd_->get());
                // The BDA pack PC carries only out/scratch addresses; it has
                // no SwiGLU fields, so a folded node takes the descriptor
                // pack below, whose shader understands uPC.swiglu.
                if (!swiglu_in_pack_ && submit_pack_bda(total)) {
                    return;
                }
                // Pack pass: separate pipeline (no PC interference). One
                // thread per output word; reads flat fp32 from scratch,
                // packs half2 to output. A SwiGLU-folded node also gets
                // silu(g)*u applied here (uPC.swiglu).
                int nwords = (total + 1) / 2;
                MatMulPackPC pack_pc{};
                pack_pc.total = total;
                pack_pc.swiglu = (swiglu_in_pack_ ? 1 : 0) |
                                 (fp16_ == 2 ? 2 : 0);
                pack_pc.rows = swiglu_rows_;
                pack_pc.n_up = swiglu_nup_;
                fillDescriptorWrites(pack_ds_[m_id_]);
                pack_pipeline_->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*pack_pipeline_, pack_ds_[m_id_]);
                m_cmd_->push_constants(*pack_pipeline_, sizeof(MatMulPackPC),
                                       &pack_pc);
                int groups = swiglu_in_pack_
                                 ? UP_DIV(swiglu_rows_ * (swiglu_nup_ >> 2), 256)
                                 : UP_DIV(nwords, 256);
                dispatch_and_record(groups, 1, 1, &pack_pc);
            }
            return;
        }

        // -------------------------------------------------------------------
        // SK_LASTBLOCK dispatch: coopmat + grid.z parallel split-K.
        // Select pipeline by cs value — per-cs variants are precompiled with
        // SK_CS baked in to avoid glslc's register-allocator bug.
        if (coopmat_sklast && !sklast_fp32_pipes_.empty()) {
            const int cs = plan.coop_split;
            const int bm = coop_bm_;
            const int bn = coop_bn_;
            // Select the pipeline for this cs — fall back to default (key 1).
            int cs_key = cs;
            if (sklast_fp32_pipes_.find(cs_key) == sklast_fp32_pipes_.end()) {
                cs_key = 1; // default / fallback
            }
            VkDescriptorSet *ds = sklast_fp32_ds_;
            VulkanPipeline *pipe = nullptr;
            // Try half2 first (faster, direct uOutput write, if N even and available)
            if ((n & 1) == 0) {
                auto it = sklast_half2_pipes_.find(cs_key);
                if (it != sklast_half2_pipes_.end() && it->second) {
                    pipe = it->second.get();
                    ds = sklast_half2_ds_;
                }
            }
            // Fall back to fp32
            if (!pipe) {
                auto it = sklast_fp32_pipes_.find(cs_key);
                if (it != sklast_fp32_pipes_.end()) pipe = it->second.get();
            }
            if (!pipe) {
                // No usable pipeline — skip sklast dispatch
                std::fprintf(stderr, "[sklast] no pipeline for cs=%d (cs_key=%d)\n", cs, cs_key);
                pipe = nullptr;
            } else {
            set_route(plan.tag, batch, m, n, k, rep);
            para_.ksplit = cs;
            // uPartial (objs_[4]) and uCounter (objs_[5]) are now UNUSED —
            // serial in-workgroup split-K (grid.z=batch) accumulates fully
            // inside each workgroup and writes directly to scratch.
            if (objs_.size() < 7) objs_.resize(7, nullptr);
            // BDA dispatch only for the fp32 module: the dropped half2 builds
            // have no _bda key, and the table addresses are the same either
            // way. fill_coop_table() falls back to the descriptor module when
            // an address is unavailable.
            bool sklast_bda_used = false;
            auto f32it = sklast_fp32_pipes_.find(cs_key);
            auto bda_it = sklast_fp32_bda_.find(cs_key);
            if (f32it != sklast_fp32_pipes_.end() && f32it->second &&
                pipe == f32it->second.get() &&
                bda_it != sklast_fp32_bda_.end() && bda_it->second.owner &&
                bda_it->second.ds != VK_NULL_HANDLE && fill_coop_table()) {
                m_cmd_->bind(*bda_it->second.owner, bda_it->second.ds);
                m_cmd_->push_constants(*bda_it->second.owner,
                                       sizeof(matmul::GpuMatMulParam), &para_);
                dispatch_and_record(UP_DIV(n, bn), UP_DIV(m, bm), batch,
                                    &para_);
                bda_dispatched_ = true;
                sklast_bda_used = true;
            }
            if (!sklast_bda_used) {
                fillDescriptorWrites(ds[m_id_]);
                pipe->updateDescriptorSets(ds_writes_);
                m_cmd_->bind(*pipe, ds[m_id_]);
                m_cmd_->push_constants(*pipe,
                                       sizeof(matmul::GpuMatMulParam), &para_);
                dispatch_and_record(UP_DIV(n, bn), UP_DIV(m, bm), batch,
                                    &para_);
            }
            scratch_->shaderWriteBarrier(m_cmd_->get());
            // Same unfold as the coopmat-i8 arm: the split-K kernel deposits the
            // full [rows, n] product, but `total` counts the folded output
            // elements, so a SwiGLU fold needs the unfolded count here.
            const int pack_total = swiglu_ ? total * 2 : total;
            if (submit_pack_bda(pack_total)) {
                return;
            }
            int nwords = (pack_total + 1) / 2;
            MatMulPackPC pack_pc{};
            pack_pc.total = pack_total;
            fillDescriptorWrites(pack_ds_[m_id_]);
            pack_pipeline_->updateDescriptorSets(ds_writes_);
            m_cmd_->bind(*pack_pipeline_, pack_ds_[m_id_]);
            m_cmd_->push_constants(*pack_pipeline_, sizeof(MatMulPackPC), &pack_pc);
            dispatch_and_record(UP_DIV(nwords, 256), 1, 1, &pack_pc);
            return;
            } // end else (pipe valid)
        } // end outer coopmat_sklast if

        // -------------------------------------------------------------------
        // SwiGLU down-projection fold (down_act). The converter matched
        //     down = MatMul(Mul(Mul(gate, Sigmoid(gate)), up), Wd)
        //     gate = MatMul(x, Wg),  up = MatMul(x, Wu)
        // and rewrote down's inputs to [x, Wd, Wg, Wu] (bound 1, 2, 7, 8
        // below), deleting the gate and up nodes -- so there is no "fall back
        // to the three plain GEMMs" here: by the time this op runs they no
        // longer exist. If the module cannot run, [x, Wd] is dispatched as the
        // plain down GEMM and the output is only right for the part of the
        // graph that the folded operator was not doing; the converter's only
        // job is to not emit this tag on an archive without the key.
        //
        // The four shapes:
        //   A  = inputs[0] = x        [batch, M, K_out]  fp16
        //   B  = inputs[1] = Wd       [N_up, N] = [K, N], transB == 0
        //   B2 = inputs[2] = Wg       [K_out, N_up]   = x's K, this K
        //   B3 = inputs[3] = Wu       [K_out, N_up]   likewise
        //   S  = inputs[4] = scale    [N + 2*N_up]    fp32, byte weights only:
        //        the three per-column tables concatenated (Sd | Sg | Su), see
        //        the DOWN_ACT module header in shaders/buffer/matmul_down_act.comp.
        // NOTE the shape mapping is NOT the plain MatMul's: this node's `k`
        // (computed above from x's contraction) is K_out, the UP GEMM's
        // contraction -- x is the up projection's A operand, not the down
        // GEMM's. The down GEMM's own contraction (the kernel's K) is Wd's
        // ROW count N_up, read from Wd's shape below. So of this MatMul's own
        // (m, n, k) only (m, n) carry over to the fold's (M, N); N_up comes
        // from B, and K_out rides in K_act while Wg/Wu are read with their
        // true [K_out, N_up] layout.
        // The selector's down_act row already proved the 4/5-input rewrite, the
        // da_ok geometry and that the module is available: a refused pipeline
        // re-ran the table, so this route implies a live module.
        if (plan.route == core::MatmulRoute::kDownActFold) {
            const bool da_byte = down_act_byte;
            const int k_out = down_k_out;
            // The kernel's K is Wd's row count (N_up), which is also its
            // contraction length; this node's k is x's K_out (see above), so
            // N_up cannot come from it.
            const int n_up = down_n_up;
            // The fold GEMV's geometry (-DKSPLIT512: 512-lane blocks). Each
            // deposit block owns a contiguous run of up columns (gx = grid.x)
            // for a 16-row tile (grid.y = batch * ceil(M / 16)); the deposit
            // parks its slice partials per (row, gx, slice) and the down pass
            // sums them. GX rides to the shader in mind_k. Decode (M == 1) does
            // not halve the grid: the wide deposit maps the ks_n K slices onto
            // the block's lanes (lane/64) and gives each lane an octet of up
            // columns, so the block still covers 512 columns.
            const int da_gx = UP_DIV(n_up, 512);
            // N % 4 == 0 lets the fold lane own four columns and pack fp16
            // pairs; N <= 2048 covers the output with the block's 512 lanes
            // (2048 = 512 * 4); N_up % 4 == 0 keeps Wg/Wu's RowAlign row
            // stride equal to N_up so the [K_out, N_up] indexing is dense.
            // The da_ok gate (N % 4, N <= 2048, N_up % 4, K_out >= 1) lives in
            // the selector's down_act row now; the byte flavour owes it one more
            // check the selector cannot make -- the concatenated [Sd | Sg | Su]
            // table's length, since the kernel indexes Sg/Su at [N, N + N_up).
            if (da_byte &&
                static_cast<size_t>(inputs[4]->size()) !=
                    static_cast<size_t>(n + 2 * n_up) * sizeof(float)) {
                // A conversion-time bug, not a user-data problem: the kernel
                // indexes Sd at [0, N), Sg at [N, N + N_up) and Su at
                // [N + N_up, N + 2*N_up), so a short table would read past it.
                throw std::runtime_error(
                    "vkop: MatMul down_act int8 scale is " +
                    std::to_string(inputs[4]->size()) + " bytes, expected " +
                    std::to_string(static_cast<size_t>(n + 2 * n_up) *
                                   sizeof(float)) +
                    " (N + 2*N_up fp32)");
            }
            {
                // bind_ssbo APPENDS to objs_, so binding Wg/Wu here would land
                // them at slots 3 and 4 and leave the pipeline's 9-slot set
                // half unbound. The block below assigns every slot by index.
                para_.M = m;
                para_.N = n;
                para_.K = n_up;  // the down GEMM's contraction = the up width
                // x's TRUE column count. The kernels read x with this row
                // stride and stop the gate/up loop at it; Wg/Wu's RowAlign
                // pad rows past it are zero and simply never loaded.
                para_.K_act = k_out;
                para_.ks = 0;      // the K-split module reads no group width
                para_.ksplit = 1;  // the DOWN_ACT module's route selector
                para_.ksplit_q = 0;
                para_.mind_k = da_gx; // the deposit grid's x extent = the
                                      // fold pass's partial count
                para_.tile = 0;
                para_.ks_part = 0; // the module's deposit entry
                // Byte vs half weights. Already derived from inputs[1] above,
                // restated here because it is what selects the module's
                // deposit entry (main() tests weight_int8 after ks_part).
                para_.weight_int8 = (da_byte && weight_int8) ? 1 : 0;
                para_.fp8 = (da_byte && weight_fp8) ? 1 : 0;
                para_.fp8_e5m2 =
                    (da_byte && bkind == core::ElemKind::kFloat8E5M2) ? 1 : 0;
                set_route(plan.tag, batch, m, n, n_up, rep);
                // The K cut. K-split is what makes Wg/Wu read once per layer:
                // a deposit block walks only its slice, so the grid covers K_out
                // exactly instead of having every block re-walk it. The cut is
                // a pure function of k_out -- a cut keyed on anything that moves
                // between a record round and a replay round would have the fold
                // reduce a different partition than the deposit wrote.
                const int da_ks_n = down_act_ks_n(k_out);
                da_ks_n_ = da_ks_n;
                // The down pass's j sub-split (grid z, uPC.tile) was first
                // measured monotonically WORSE at M=1 (ds=8: 224-250 ms/step)
                // -- but that was the old shader's 16-row walk burning 15/16
                // of its FMAs on dead rows. With da_down's mt==1 fast path a
                // same-run layer%2 A/B (both arms full nodes) still favors
                // ds=1: full-node medians 1.536 (ds=1) vs 1.654 ms (ds=8).
                // 12 blocks already keep enough Wd loads in flight; the
                // sub-split only adds h-assembly barriers and 8x dp slots.
                // A WIDE-2 retry (the j split on the lane axis, 8 accs, no
                // duplicate loads) measured dead even with the tile=1 WIDE
                // walk (1.159 vs 1.164 ms median) -- the walk is at the
                // memory system's limit for this shape. ds stays 1.
                const int da_ds = 1;
                const int da_hdr = 4 + 2 * da_ks_n; // KS_HDR + the slice table
                // Each partial slot group is 512 words: the deposit parks TWO
                // fp32 per (row, gx block, slice, block-local up column) --
                // the raw gate and up slice sums -- and the block-local axis
                // is 512 wide by construction (the grid-x block size) -- not
                // N, and not N_up. The silu is nonlinear in the gate, so the
                // slices must sum BEFORE it applies: the down pass reassembles
                // h = silu(sum g_s) * sum u_s and then appends its own
                // [row][gx][column] fp32 partials, keeping the fold's Wd walk
                // at a single float per (j, column) instead of re-summing ns
                // words for every output column.
                // SwiGLU fold scratch. The size is linear in the row count,
                // because both halves park one fp32 partial per (row, gx,
                // slice) / (row, gx, column). At prefill lengths that linear
                // term is enormous: 1250 rows, n_up=6144 (gx=12), ks_n=8 is
                // 614 MB for ONE layer, and all 28 layers hold theirs at once
                // -> 17 GB of a 20.8 GB UMA budget, on top of the weights.
                // The allocation then fails inside VulkanBuffer and the
                // failure used to be swallowed, leaving an unbound buffer and
                // silently zero logits (argmax 0, "!" output, no error).
                //
                // Rows are therefore processed in bounded chunks below. Each
                // chunk's A rows are bound as a view at the chunk's byte
                // offset and M is set to the chunk length, so the shader's row
                // addressing is unchanged; only the scratch shrinks to a
                // chunk's worth. Chunks run back to back in one command buffer
                // with an execution barrier between them (they share the
                // scratch), so a round still submits once.
                // Row chunk size. VKOP_DA_MAX_ROWS raises it for an A/B
                // against the unchunked path (the two must agree bit for bit,
                // since a chunk only changes which rows share one scratch
                // pass); a very large value restores the old single pass.
                //
                // Each chunk needs its own descriptor set (see
                // down_act_chunk_ds_), and the descriptor-buffer build has
                // only kInflight*16 slots per pipeline, so the chunk count is
                // capped: the size is grown until the count fits. Measured
                // exactly: 1250 rows at n_up=6144 needs 10 chunks of 128, and
                // 1250/32 = 40 chunks exhausted the pool.
                int da_rows = 128; // 128 rows -> ~63 MB at n_up=6144
                static const int da_rows_env = [] {
                    const char *e = std::getenv("VKOP_DA_MAX_ROWS");
                    return e ? std::atoi(e) : 0;
                }();
                if (da_rows_env > 0) da_rows = da_rows_env;
                const int total_rows = batch * m;
                constexpr int kDaMaxChunks = 16;
                while (da_rows < total_rows &&
                       (total_rows + da_rows - 1) / da_rows > kDaMaxChunks) {
                    da_rows *= 2;
                }
                const int m_chunk = std::min(total_rows, da_rows);
                const size_t da_up_words = 2 * static_cast<size_t>(m_chunk) *
                                           da_gx * da_ks_n * 512;
                const size_t da_dp_words = static_cast<size_t>(m_chunk) *
                                           da_gx * da_ds * n;
                const size_t da_words =
                    static_cast<size_t>(da_hdr) + da_up_words + da_dp_words;
                if (!scratch_da_ || scratch_da_bytes_ < da_words) {
                    // Device-local like the tiled_ks scratch: the gate/up/down
                    // partials are the bulk of the traffic and a HOST_VISIBLE
                    // request lands in system memory on a discrete GPU. The
                    // slice table is staged with a recorded vkCmdUpdateBuffer
                    // below at RECORD time (a cached replay round re-runs the
                    // recorded upload and dispatches without re-entering this
                    // function).
                    scratch_da_ = std::make_shared<VulkanBuffer>(
                        m_dev_, da_words * sizeof(float),
                        STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    scratch_da_bytes_ = da_words;
                    da_words_hdr_.clear();
                }
                // Stage the header + slice table. Byte-identical every round
                // for a given shape, so the compare against da_words_hdr_
                // keeps the steady state to one vector comparison.
                {
                    std::vector<uint32_t> hdr(da_hdr, 0);
                    const int base = k_out / da_ks_n;
                    const int rem = k_out - base * da_ks_n;
                    int at = 0;
                    for (int z = 0; z < da_ks_n; ++z) {
                        const int lo = at;
                        const int hi = lo + base + (z < rem ? 1 : 0);
                        hdr[4 + 2 * z] = static_cast<uint32_t>(lo);
                        hdr[5 + 2 * z] = static_cast<uint32_t>(hi);
                        at = hi;
                    }
                    hdr[1] = static_cast<uint32_t>(da_ks_n);
                    hdr[2] = 0;
                    hdr[3] = static_cast<uint32_t>(k_out);
                    if (hdr != da_words_hdr_) {
                        da_words_hdr_ = hdr;
                        set_did_host_work_last_round(true);
                    }
                    // Recorded every recording round (see tiled_ks above).
                    stage_scratch_header(*scratch_da_, hdr);
                }
                objs_.resize(9, nullptr);
                // Binding 0 is the reduce pass's output; binding 3 is the
                // scratch the three passes share. The passes share the module,
                // so both bindings are always live and neither may double as
                // the other. Bindings 1 (x) and 0 (output) are re-pointed per
                // row chunk inside the loop below.
                objs_[0] = std::static_pointer_cast<VulkanResource>(
                    outputs[0]->gpu_buffer());
                objs_[1] = std::static_pointer_cast<VulkanResource>(
                    inputs[0]->gpu_buffer());
                objs_[2] = std::static_pointer_cast<VulkanResource>(
                    inputs[1]->gpu_buffer());
                objs_[3] =
                    std::static_pointer_cast<VulkanResource>(scratch_da_);
                objs_[7] = std::static_pointer_cast<VulkanResource>(
                    inputs[2]->gpu_buffer());
                objs_[8] = std::static_pointer_cast<VulkanResource>(
                    inputs[3]->gpu_buffer());
                // Binding 4 already holds the byte weight's concatenated
                // [Sd | Sg | Su] table -- or the dummy the general binding
                // pass put there for fp16 -- so the fold leaves it untouched.
                // Bindings 5/6 keep their dummies too (this module reads
                // neither the NVFP4 global factor nor the attention bias).
                // (objs_ was sized by the general binding pass; resize(9)
                // only adds the Wg/Wu slots when they are not there yet.)
                // Deposit: grid-x over the up-axis blocks, grid-y over the
                // 16-row tiles of every batch slice, grid-z over the K
                // slices -- except when the shader will take the wide
                // deposit at M==1 (it maps the slices into the block's
                // lanes, lane/64, and needs grid-z = 1). The host mirrors
                // the shader's wide gate exactly (uPC.M == 1, K % 8 == 0,
                // ks_n <= 8, 512 % ks_n == 0, byte and half forms alike): a
                // shape that fails it must dispatch all ks_n slices, or the
                // scalar form writes only slice 0 and the down pass sums
                // stale slots into h.
                const bool da_wide_ok = (m == 1) && ((n_up % 8) == 0) &&
                                        da_ks_n <= 8 && (512 % da_ks_n) == 0;
                // M==1 runs the trimmed module; M>1 the one that keeps the
                // multi-row deposit. An archive without the _multi key leaves
                // da_pipe on the M==1 module, whose per-row walk covers M>1.
                VulkanPipeline *da_pipe = sel_down_act;
                VkDescriptorSet *da_dset = down_act_ds_;
                if (m > 1) {
                    if (VulkanPipeline *p = down_act_pipeline(true)) {
                        da_pipe = p;
                        da_dset = down_act_multi_ds_;
                    }
                }
                // BDA counterpart of whichever descriptor module was chosen.
                // The table carries all nine buffers' addresses (including the
                // typed uvec4/uvec2 aliases of Wd/Wg/Wu), so a BDA dispatch
                // skips the descriptor fill entirely. fill_down_act_table()
                // stages the table with vkCmdUpdateBuffer before the first
                // dispatch; the three passes share it, exactly like they share
                // the descriptor set.
                //
                // The BDA table stores whole-buffer device addresses, which
                // cannot express a row-chunk offset. Chunking therefore runs on
                // the descriptor path only; a shape that needs chunks keeps
                // descriptors (VKOP_BDA is opt-in, and a chunked prefill pays
                // one descriptor fill per chunk either way).
                const bool da_chunked = total_rows > m_chunk;
                // Element size of the activation and of the output: the fold
                // runs fp16 only (the selector's down_act row requires it),
                // so a chunk's byte offset is elems * 2.
                const size_t da_elem = sizeof(uint16_t);
                // Roots for the per-chunk sub-range views. Both are flat
                // [batch*M, cols] buffers; a chunk's view starts at row0.
                auto as_root = [](const std::shared_ptr<VulkanResource> &r)
                    -> std::shared_ptr<VulkanBuffer> {
                    if (!r) return nullptr;
                    if (auto v = std::dynamic_pointer_cast<VulkanBufferView>(r))
                        return v->getBuffer();
                    return as_vk_buffer(r);
                };
                auto a_root = as_root(objs_[1]);
                auto o_root = as_root(objs_[0]);
                // Restored after the loop: objs_ holds the op's bound buffers
                // for lifetime/fingerprint purposes, and leaving a chunk's
                // sub-range view there would outlive the dispatch it was made
                // for.
                const std::shared_ptr<VulkanResource> a_orig = objs_[1];
                const std::shared_ptr<VulkanResource> o_orig = objs_[0];
                VkDescriptorSet *da_bda_dset = nullptr;
                VulkanPipeline *da_bda_pipe =
                    da_chunked ? nullptr : down_act_bda_for(da_pipe, &da_bda_dset);
                const bool da_bda =
                    da_bda_pipe && da_bda_dset && fill_down_act_table();
                if (da_bda) {
                    bda_dispatched_ = true;
                }
                auto da_dispatch = [&](VkDescriptorSet chunk_set, int gx,
                                       int gy, int gz) {
                    if (!da_bda) {
                        ks_submit(da_pipe, chunk_set, gx, gy, gz);
                        return;
                    }
                    m_cmd_->bind(*da_bda_pipe, *da_bda_dset);
                    m_cmd_->push_constants(*da_bda_pipe,
                                           sizeof(matmul::GpuMatMulParam),
                                           &para_);
                    dispatch_and_record(gx, gy, gz, &para_);
                };
                // Rows are processed in chunks so the three passes' scratch
                // stays bounded (see the sizing comment above). A chunk is a
                // contiguous run of the flattened [batch*M, K_out] activation
                // and of the flattened [batch*M, N] output, so binding each as
                // a sub-range view at the chunk's byte offset and dispatching
                // with batch=1 leaves every index expression in the shader
                // correct: with batch==1 b_n is always 0, and the in-view row
                // is the global row's offset from the chunk start.
                const int real_batch = batch;
                int chunk_idx = 0;
                for (int row0 = 0; row0 < total_rows; row0 += da_rows, ++chunk_idx) {
                    const int chunk_m = std::min(da_rows, total_rows - row0);
                    para_.C = 1;
                    para_.M = chunk_m;
                    const bool chunk_wide = (chunk_m == 1) && da_wide_ok;
                    // The set this chunk dispatches through. Unchunked runs
                    // keep the op's per-inflight set, which is what the replay
                    // fingerprint expects; chunked runs give every chunk its
                    // own set so the recorded dispatches do not all end up
                    // reading the last chunk's bindings.
                    VkDescriptorSet chunk_set = da_dset[m_id_];
                    if (da_chunked && !da_bda) {
                        // Borrowed sub-range views of the root buffers: the
                        // descriptor binds the parent's VkBuffer at this byte
                        // offset, so the shader's element 0 is the chunk's
                        // first row with no push-constant change.
                        const VkDeviceSize k_bytes =
                            static_cast<VkDeviceSize>(chunk_m) *
                            static_cast<VkDeviceSize>(k_out) * da_elem;
                        const VkDeviceSize k_off =
                            static_cast<VkDeviceSize>(row0) *
                            static_cast<VkDeviceSize>(k_out) * da_elem;
                        const VkDeviceSize o_bytes =
                            static_cast<VkDeviceSize>(chunk_m) *
                            static_cast<VkDeviceSize>(n) * da_elem;
                        const VkDeviceSize o_off =
                            static_cast<VkDeviceSize>(row0) *
                            static_cast<VkDeviceSize>(n) * da_elem;
                        objs_[1] = std::make_shared<VulkanBuffer>(
                            a_root, k_off, k_bytes);
                        objs_[0] = std::make_shared<VulkanBuffer>(
                            o_root, o_off, o_bytes);
                        // Keep both views alive: the descriptors must stay
                        // valid until the command buffer is submitted.
                        if (down_act_chunk_views_.size() <=
                            static_cast<size_t>(2 * chunk_idx + 1)) {
                            down_act_chunk_views_.resize(2 * chunk_idx + 2);
                        }
                        down_act_chunk_views_[2 * chunk_idx] = objs_[1];
                        down_act_chunk_views_[2 * chunk_idx + 1] = objs_[0];
                        // One set per chunk, allocated once and then reused
                        // across rounds (the shapes and therefore the chunk
                        // count are stable within a phase). Chunking only
                        // happens for total_rows > 128, i.e. m > 1, so this is
                        // always the multi-row module; re-allocate if the pool
                        // was built for a different pipeline (a phase change
                        // between the M==1 and M>1 modules).
                        if (down_act_chunk_ds_pipe_ != da_pipe) {
                            down_act_chunk_ds_.clear();
                            down_act_chunk_ds_pipe_ = da_pipe;
                        }
                        while (down_act_chunk_ds_.size() <=
                               static_cast<size_t>(chunk_idx)) {
                            down_act_chunk_ds_.push_back(
                                da_pipe->allocDescriptorSets());
                        }
                        chunk_set = down_act_chunk_ds_[chunk_idx];
                    }
                    const int chunk_tiles = (chunk_m + 15) / 16;
                    // Deposit: grid-x over the up-axis blocks, grid-y over the
                    // 16-row tiles, grid-z over the K slices -- except when
                    // the shader takes the wide deposit at M==1 (it maps the
                    // slices into the block's lanes, lane/64, and needs
                    // grid-z = 1). The host mirrors the shader's wide gate
                    // exactly (uPC.M == 1, K % 8 == 0, ks_n <= 8,
                    // 512 % ks_n == 0, byte and half forms alike): a shape
                    // that fails it must dispatch all ks_n slices, or the
                    // scalar form writes only slice 0 and the down pass sums
                    // stale slots into h.
                    para_.ks_part = 0;
                    para_.tile = 0;
                    da_dispatch(chunk_set, da_gx, chunk_tiles,
                                chunk_wide ? 1 : da_ks_n);
                    // Down: sums the deposit's slice partials per (row, j)
                    // into shared, walks the sub-block's Wd j-slice for every
                    // output column, parks fp32 down partials keyed
                    // (row, gx*ds+z, c). Grid z splits the j contraction into
                    // da_ds sub-blocks. Reading another dispatch's SSBO stores
                    // needs an execution dependency between the two.
                    scratch_da_->shaderWriteBarrier(m_cmd_->get());
                    para_.ks_part = 1; // the module's down entry
                    para_.tile = da_ds;
                    da_dispatch(chunk_set, da_gx, chunk_tiles, da_ds);
                    // Reduce: sums the GX * da_ds down partials and packs fp16.
                    // tile still carries da_ds for the dp stride. Reading what
                    // the down pass wrote needs another dependency.
                    scratch_da_->shaderWriteBarrier(m_cmd_->get());
                    para_.ks_part = 2; // the module's reduce entry
                    da_dispatch(chunk_set, UP_DIV(n, 2048), chunk_m, 1);
                    if (row0 + chunk_m < total_rows) {
                        // The next chunk reuses the same scratch, so its first
                        // pass must not start before this chunk's reads of it
                        // finished.
                        scratch_da_->shaderWriteBarrier(m_cmd_->get());
                    }
                }
                // Restore the real shape and the op's own bindings for
                // anything recorded after this node (the replay fingerprint,
                // and the next execute of this op).
                objs_[0] = o_orig;
                objs_[1] = a_orig;
                para_.M = m;
                para_.C = real_batch;
                return;
            }
        }

        if (dp4a_tiled2) {
            // 128x64 double-buffered tile: grid (n/64, m/128, batch). Same
            // bindings and scales as the 64-row form; only the pipeline and
            // the y extent differ, and the selector guarantees the two agree.
            if (sel_dp4a_tiled2 == nullptr) {
                throw std::runtime_error(
                    "vkop: MatMul selected tiled_w8a8_dp4a2 without a built "
                    "pipeline");
            }
            set_route(plan.tag, batch, m, n, k, rep);
            ks_submit(sel_dp4a_tiled2, dp4a_tiled2_ds_[m_id_], UP_DIV(n, 64),
                      UP_DIV(m, 128), batch);
            return;
        }

        if (dp4a_tiled32) {
            // The 32-k stage of the 64-row tile: identical launch and bindings
            // to dp4a_tiled, different module (the stage size is build-time).
            if (sel_dp4a_tiled32 == nullptr) {
                throw std::runtime_error(
                    "vkop: MatMul selected tiled_w8a8_dp4a_k32 without a built "
                    "pipeline");
            }
            set_route(plan.tag, batch, m, n, k, rep);
            ks_submit(sel_dp4a_tiled32, dp4a_tiled32_ds_[m_id_], UP_DIV(n, 64),
                      UP_DIV(m, 64), batch);
            return;
        }

        if (cm2_i8 || cm2_f16) {
            // cm2 GEMM: grid (n/WG_N, m/WG_M, batch), one workgroup-scope
            // cooperative matrix per tile. The two dtypes differ only in the
            // module (and in whether the int8 activation scale is applied):
            //   int8 -- A is the graph's QuantizeLinear output, B the byte
            //           weight, binding 4 the per-column weight scale, the
            //           per-tensor activation scale in uPC.epi_scale. Same
            //           operand contract as tiled_w8a8_dp4a, so that is the A/B.
            //   fp16 -- operands carry real values; uPC.epi_scale is ignored by
            //           the kernel. Competes with coopmat_sklast.
            VulkanPipeline *pipe = cm2_f16 ? sel_cm2_f16 : sel_cm2_i8;
            VkDescriptorSet *dset = cm2_f16 ? cm2_f16_ds_ : cm2_i8_ds_;
            if (pipe == nullptr) {
                throw std::runtime_error(
                    std::string("vkop: MatMul selected ") + plan.tag +
                    " without a built pipeline");
            }
            set_route(plan.tag, batch, m, n, k, rep);
            // The pipeline declares 7 bindings (the shared buffer layout every
            // module here uses), so objs_ must have that many entries before
            // fillDescriptorWrites walks it. The fp16 weight path only supplies
            // [C, A, W], and the fp32 path can carry a scale at 3; resizing to
            // 7 with nullptrs is what the sklast arm does for the same reason.
            // The kernels read 0..2 and (int8 only) 4, so a null tail is
            // unbound-but-unread -- int8 always passes a scale, fp16 never
            // reads one.
            if (objs_.size() < 7) objs_.resize(7, nullptr);
            // The kernel packs half2 straight into the output and has no pack
            // pass, so the descriptor set is filled directly (no scratch
            // repoint, no pack dispatch). Even N is guaranteed by the gate.
            fillDescriptorWrites(dset[m_id_]);
            pipe->updateDescriptorSets(ds_writes_);
            m_cmd_->bind(*pipe, dset[m_id_]);
            m_cmd_->push_constants(*pipe, sizeof(para_), &para_);
            // x = M, y = N: matches the kernel's grid mapping, which puts the
            // M tiles of one N column adjacent in dispatch order so the weight
            // block they share stays in L2 (see the shader's GRID ORDER note).
            dispatch_and_record(UP_DIV(m, core::kCoopmatI8Cm2TileM),
                                UP_DIV(n, core::kCoopmatI8Cm2TileN), batch,
                                &para_);
            return;
        }

        if (dp4a_tiled) {
            // int8 x int8 packed-dot-product GEMM on the 64x64x16 tile: grid
            // (n/64, m/64, batch), the same launch as the fp32 tile. A is the
            // graph's QuantizeLinear output bound through the ordinary path,
            // B the byte weight, binding 4 the per-column weight scale. The
            // per-tensor activation scale rides in uPC.epi_scale (set above).
            if (sel_dp4a_tiled == nullptr) {
                throw std::runtime_error(
                    "vkop: MatMul selected tiled_w8a8_dp4a without a built "
                    "pipeline");
            }
            set_route(plan.tag, batch, m, n, k, rep);
            ks_submit(sel_dp4a_tiled, dp4a_tiled_ds_[m_id_], UP_DIV(n, 64),
                      UP_DIV(m, 64), batch);
            return;
        }

        if (plan.route == core::MatmulRoute::kTiledKs) {
            // x = 64-column tiles, y = 64-row tiles, z = batch*ks_n: a block
            // never straddles a batch boundary, and each block accumulates only
            // its K slice into the scratch partials. The fold pass over
            // (n/64, m/64, batch) sums them through the shared epilogue. The
            // two halves are separate modules (-DTILED_KS_SPLIT /
            // -DTILED_KS_FOLD) because a pipeline binds one entry point, and a
            // barrier() that ordered storage across workgroups measured 1-in-8
            // wrong at ks_n=2. Both read the same slice table from the scratch
            // header, so they cannot disagree about the split.
            set_route(plan.tag, batch, m, n, k, rep);
            if (ensure_bda_variant(
                    ks_split_bda_,
                    "buffer_matmul_tiled_ks_split_bda_fp16") &&
                ensure_bda_variant(
                    ks_fold_bda_,
                    "buffer_matmul_tiled_ks_fold_bda_fp16") &&
                fill_bda_table()) {
                m_cmd_->bind(*ks_split_bda_.pipe, ks_split_bda_.ds);
                m_cmd_->push_constants(*ks_split_bda_.pipe,
                                       sizeof(para_), &para_);
                dispatch_and_record(UP_DIV(n, 64), UP_DIV(m, 64),
                                    batch * ks_n, &para_, sizeof(para_));
                scratch_->shaderWriteBarrier(m_cmd_->get());
                m_cmd_->bind(*ks_fold_bda_.pipe, ks_fold_bda_.ds);
                m_cmd_->push_constants(*ks_fold_bda_.pipe,
                                       sizeof(para_), &para_);
                dispatch_and_record(UP_DIV(n, 64), UP_DIV(m, 64), batch,
                                    &para_, sizeof(para_));
                bda_dispatched_ = true;
                return;
            }
            ks_submit(sel_ks_split, ks_split_ds_[m_id_], UP_DIV(n, 64),
                      UP_DIV(m, 64), batch * ks_n);
            // The fold reads the deposit's SSBO stores, so the pair needs an
            // explicit memory dependency between the two dispatches.
            scratch_->shaderWriteBarrier(m_cmd_->get());
            ks_submit(sel_ks_fold, ks_fold_ds_[m_id_], UP_DIV(n, 64),
                      UP_DIV(m, 64), batch);
            return;
        }
        if (plan.route == core::MatmulRoute::kTiled) {
            // x = 64-column tiles, y = 64-row tiles, z = batch: a block never
            // straddles a batch boundary, so no per-row batch fixups in the
            // shader.
            set_route(plan.tag, batch, m, n, k, rep);
            // A/B switch for the 128x128 kernel below.
            static const bool t128_on = [] {
                const char *e = std::getenv("VKOP_TILE128");
                return e == nullptr || std::atoi(e) != 0;
            }();
            // Apple: the same plain fp16 shape on 8x8x8 simdgroup matrices
            // (64x64 workgroup tile, 16-deep K step). A bf16 activation
            // (para_.bf16 bit 1) takes it too: the module stages bf16 A/B
            // into the fp16 fragments under per-row/per-column power-of-two
            // scales (exact, undone in the fp32 epilogue; see the header of
            // matmul_coop8.comp) and stores bf16.
            if (coop8_eligible(m, n, k)) {
                if (VulkanPipeline *c8 = coop8_pipeline()) {
                    set_route(swiglu_coop8_ ? "coop8_swiglu" : "coop8", batch,
                              m, n, k, rep);
                    para_.tile = 2;
                    para_.wide = swiglu_coop8_ ? 2 : 0;
                    ks_submit(c8, coop8_ds_[m_id_], n / 64, UP_DIV(m, 64),
                              batch);
                    return;
                }
            }
            // The 128x128 / 8x8-per-thread kernel (uPC.tile == 2) covers the
            // plain fp16 [batch, K, N] shape: no byte weight, no epilogue, and
            // N % 8 == 0 for its uvec4 B loads. The row floor falls as N grows
            // (see core::KernelSelect's make_ctx, which mirrors this to keep
            // coopmat off the same shapes): a 128-wide block needs enough
            // columns to spread its fixed 64-row staging over. Measured first m
            // where it beat coopmat on Ada -- N<=1536 never, N=2048 m~256,
            // N=3072 m~192, N>=4096 m~128. VKOP_TILE128=0 keeps the 64x64
            // kernel (A/B switch).
            const int t128_min_m = (n >= 4096)   ? 128
                                   : (n >= 3072) ? 192
                                   : (n >= 2048) ? 256
                                                 : (1 << 30);
            // The _bf16 module's 128x128 tile stages raw bf16 words and
            // decodes them to fp32 in the FMA (TILE_UA2/UB2 in matmul.comp).
            if (t128_on && fp16_ != 0 &&
                para_.weight_int8 == 0 && para_.w4 == 0 &&
                para_.epi_bias == 0 && n % 8 == 0 && k % 16 == 0 &&
                n >= 128 && m >= t128_min_m) {
                set_route("tiled128", batch, m, n, k, rep);
                para_.tile = 2;
                if (try_submit_bda(UP_DIV(n, 128), UP_DIV(m, 128), batch)) {
                    return;
                }
                submit(&para_, UP_DIV(n, 128), UP_DIV(m, 128), batch);
                return;
            }
            if (try_submit_bda(UP_DIV(n, 64), UP_DIV(m, 64), batch)) {
                return;
            }
            submit(&para_, UP_DIV(n, 64), UP_DIV(m, 64), batch);
            return;
        }
        if (ksplit) {
            // x = column-quad groups, y = one output row per block: the block's
            // own lanes are the K slices, so y carries the row index the shader
            // reads as gl_WorkGroupID.y. ksplit_q is the occupancy knob -- the
            // selector picks the largest column coverage whose block count
            // still clears the device profile's floor -- and the WIDE variants
            // are chosen per N by the same table.
            const int q = plan.ksplit_q;
            switch (plan.route) {
            case core::MatmulRoute::kKsplitW8Wide512:
                // Byte WIDE (16 columns/lane) in the 512-lane build.
                set_route(plan.tag, batch, m, n, k, rep);
                if (ensure_bda_variant(
                        ks512_w8_bda_,
                        "buffer_matmul_ksplit512_w8_wide_bda_fp16") &&
                    bda_b4_aligned() &&
                    submit_bda_variant(ks512_w8_bda_, UP_DIV(n / 16, q),
                                       batch * m, 1)) {
                    return;
                }
                dispatch_on(sel_wide,
                            sel_wide != nullptr &&
                                    sel_wide == w8_wide512_f8_pipeline_.get()
                                ? w8_wide512_f8_ds_[m_id_]
                                : w8_wide512_ds_[m_id_],
                            UP_DIV(n / 16, q), batch * m);
                return;
            case core::MatmulRoute::kKsplitW8Wide:
                set_route(plan.tag, batch, m, n, k, rep);
                if (weight_fp8 && m_dev_->device_traits().shader_float8 &&
                    ensure_bda_variant(
                        w8_wide_bda_f8_,
                        "buffer_matmul_w8_wide_bda_fp8_hw_fp16") &&
                    bda_b4_aligned() &&
                    submit_bda_variant(w8_wide_bda_f8_, UP_DIV(n / 16, q),
                                       batch * m, 1)) {
                    return;
                }
                if (ensure_bda_variant(
                        w8_wide_bda_,
                        "buffer_matmul_w8_wide_bda_fp16") &&
                    bda_b4_aligned() &&
                    submit_bda_variant(w8_wide_bda_, UP_DIV(n / 16, q),
                                       batch * m, 1)) {
                    return;
                }
                // sel_wide may be the fp8 hardware module (a different
                // pipeline object with its own descriptor sets), so the set
                // array has to follow it, not be assumed. Compare against the
                // member, not a fresh w8_wide_f8_pipeline() call: that call
                // builds the pipeline.
                dispatch_on(sel_wide,
                            sel_wide != nullptr &&
                                    sel_wide == w8_wide_f8_pipeline_.get()
                                ? w8_wide_f8_ds_[m_id_]
                                : w8_wide_ds_[m_id_],
                            UP_DIV(n / 16, q), batch * m);
                return;
            case core::MatmulRoute::kKsplitWide512:
                // fp16 WIDE (8 columns/lane) in the 512-lane build.
                set_route(plan.tag, batch, m, n, k, rep);
                if (ensure_bda_variant(ks512_bda_,
                                       "buffer_matmul_ksplit512_bda_fp16") &&
                    bda_b4_aligned() &&
                    submit_bda_variant(ks512_bda_, UP_DIV(n / 8, q),
                                       batch * m, 1)) {
                    return;
                }
                dispatch_on(sel_ks512, ksplit512_ds_[m_id_],
                            UP_DIV(n / 8, q), batch * m);
                return;
            case core::MatmulRoute::kKsplit512:
                set_route(plan.tag, batch, m, n, k, rep);
                if (ensure_bda_variant(ks512_bda_,
                                       "buffer_matmul_ksplit512_bda_fp16") &&
                    submit_bda_variant(ks512_bda_, UP_DIV(n / 4, q),
                                       batch * m, 1)) {
                    return;
                }
                dispatch_on(sel_ks512, ksplit512_ds_[m_id_],
                            UP_DIV(n / 4, q), batch * m);
                return;
            case core::MatmulRoute::kKsplitW4Wide: {
                // 4-bit weight, eight columns per lane. The kernel lives in the
                // same -DW8_WIDE module as the int8 WIDE GEMV (its main()
                // dispatches on uPC.w4), so the pipeline and descriptor set are
                // sel_wide / w8_wide_ds_, resolved in the selection phase
                // above. What differs is the grid: UP_DIV(n/8, q) with the same
                // q the fp16 WIDE route computed, because both put eight
                // columns in a lane -- not the int8 byte form's sixteen.
                //
                // Deliberately no BDA arm and no submit() fallback: the wide
                // module has no _bda entry, and submit() binds the PRIMARY
                // (general) module, which carries no 4-bit wide kernel. That
                // fallback is exactly what once ran matmul16_w4_ksplit -- a
                // 64-column block -- under this route's 8-column grid, leaving
                // three quarters of the output columns unwritten.
                set_route(plan.tag, batch, m, n, k, rep);
                dispatch_on(sel_wide, w8_wide_ds_[m_id_], UP_DIV(n / 8, q),
                            batch * m);
                return;
            }
            case core::MatmulRoute::kKsplitW4Wide512: {
                // Same kernel and grid as the 256-lane 4-bit WIDE route; only
                // the module (and therefore the descriptor set) is the 512-lane
                // build, whose KS_LANES doubles what q and n_slice can be. No
                // BDA arm for the same reason as above.
                set_route(plan.tag, batch, m, n, k, rep);
                dispatch_on(sel_wide, w8_wide512_ds_[m_id_], UP_DIV(n / 8, q),
                            batch * m);
                return;
            }
            case core::MatmulRoute::kKsplitWide:
                set_route(plan.tag, batch, m, n, k, rep);
                if (bda_b4_aligned() &&
                    try_submit_bda(UP_DIV(n / 8, q), batch * m, 1)) {
                    return;
                }
                submit(&para_, UP_DIV(n / 8, q), batch * m, 1);
                return;
            default:
                set_route(plan.tag, batch, m, n, k, rep);
                if (try_submit_bda(UP_DIV(n / 4, q), batch * m, 1)) {
                    return;
                }
                submit(&para_, UP_DIV(n / 4, q), batch * m, 1);
                return;
            }
        }
        if (dp4a) {
            // int8 x int8 packed-dot-product GEMV. Same launch geometry as the
            // 4-column byte kernel (grid.x = column quads per block, grid.y =
            // output rows), because the route is a drop-in replacement for the
            // inner loop, not a different tiling: q counts 4-column groups and
            // each lane's dot word produces four output columns.
            //
            // Descriptor contract, identical to the byte WIDE kernel's 7-slot
            // layout (out, A, B, scratch, scale, global, epi bias; unused slots
            // bound to a dummy). A is bound through the ordinary
            // dispatch_by_dtype path, which lands an int8_t storage tensor
            // here; the kernel must read it as signed bytes, NOT dequantize it
            // with the per-column weight table. There is no dedicated
            // activation-scale binding and this route adds none -- see the
            // module header the shader agent writes for how the activation
            // scale is applied.
            if (sel_dp4a == nullptr) {
                // Unreachable: selection only emits this route after the probe
                // returned a pipeline. Fail loudly rather than dispatch a null
                // handle.
                throw std::runtime_error(
                    "vkop: MatMul selected ksplit_w8a8_dp4a without a built "
                    "pipeline");
            }
            set_route(plan.tag, batch, m, n, k, rep);
            const int q = plan.ksplit_q;
            dispatch_on(sel_dp4a, dp4a_ds_[m_id_], UP_DIV(n / 4, q), batch * m);
            return;
        }
        if (fused_fp16) {
            // Single pass: x covers output WORDS (column pairs), or DWORDs for
            // the four-column quantized kernels.
            set_route(plan.tag, batch, m, n, k, rep);
            const int gx = UP_DIV(n / ((w8_quad || w4_quad) ? 4 : 2), 16);
            const int gy = UP_DIV(batch * m, 16);
            if (try_submit_bda(gx, gy, 1)) {
                return;
            }
            submit(&para_, gx, gy, 1);
            return;
        }
        // Reduce pass: one thread per output element. Uses the main pipeline.
        // For fp16 inputs without coopmat this is the fp16-in reduce shader;
        // for fp32 inputs this is the naive fp32 reduce (batch*m collapsed into
        // y).
        set_route(plan.tag, batch, m, n, k, rep);
        const bool reduce_bda =
            try_submit_bda(UP_DIV(n, 16), UP_DIV(batch * m, 16), 1);
        if (!reduce_bda) {
            submit(&para_, UP_DIV(n, 16), UP_DIV(batch * m, 16), 1);
        }

        if (fp16_ != 0) {
            // Reaching here with fp16_ means odd N (even N returned above) and
            // not coopmat (it dispatches its own pack and returns), so the
            // reduce wrote flat fp32 scratch that nothing has repacked.
            scratch_->shaderWriteBarrier(m_cmd_->get());
            // The reduce wrote the full [rows, n] product; `total` counts the
            // folded output elements, so unfold it for a SwiGLU fold the same
            // way the coopmat-i8 arm does.
            const int pack_total = swiglu_ ? total * 2 : total;
            if (submit_pack_bda(pack_total)) {
                return;
            }

            int nwords = (pack_total + 1) / 2;
            MatMulPackPC pack_pc{};
            pack_pc.total = pack_total;
            // bit 1: a bf16 activation's output is bf16 (odd N lands here).
            pack_pc.swiglu = fp16_ == 2 ? 2 : 0;
            fillDescriptorWrites(pack_ds_[m_id_]);
            pack_pipeline_->updateDescriptorSets(ds_writes_);
            m_cmd_->bind(*pack_pipeline_, pack_ds_[m_id_]);
            m_cmd_->push_constants(*pack_pipeline_, sizeof(MatMulPackPC),
                                   &pack_pc);
            dispatch_and_record(UP_DIV(nwords, 256), 1, 1, &pack_pc);
        }
    }

    // One build of a coopmat kernel source: the tile it declares with
    // coopmat<...>, and the workgroup M/N footprint that tile produces with
    // the 2x4 subgroup grid every module here uses (bm = 2*cm, bn = 4*cn).
    // The 16x16x16 module also has the wider ACC builds in coop_geos_; those
    // are geometry variants of one listed tile, not extra tiles.
    struct CoopModule {
        uint32_t cm, cn, ck;
        const char *key;
        int bm, bn;
        // If true, the kernel writes FLAT fp32 to binding 3 (scratch) and
        // a separate pack pass must convert to half2 output. If false, the
        // kernel packs half2 into binding 0 (output) itself — no pack pass.
        // matmul_coop.comp's DEFAULT and SPLITK_INWG builds are self-pack;
        // coop16.comp and SPLITK_DEPOSIT/FOLD are scratch+pack.
        bool writes_scratch;
        // For int8-family modules: true = UINT8→UINT32 path, false = SINT8→SINT32.
        // Matmul_coop_i8.comp is templated with IS_SIGNED on this flag.
        bool uint8;
        // Shared-row stride in bytes this build's A_STRIDE/B_STRIDE produce.
        // Ada's coopMatLoad silently computes wrong values unless the shared
        // row stride is a multiple of 16 bytes; nothing in the Vulkan API
        // reports that requirement (see DeviceProfile::coop_shared_stride_align),
        // so the host carries the number per build and skips builds the
        // device's profile rejects. 0 = unknown, never filtered. Spelled
        // explicitly in every initializer because the tables are constexpr and
        // a default member initializer would make them non-aggregate.
        int shared_stride_bytes;
        // True for the -DCOOP_STRIDE_RUNTIME builds of matmul_coop_i8.comp:
        // the shared row strides are SPECIALIZATION constants, set per device
        // from DeviceProfile::coop_shared_stride_align, and the tile is
        // allocated for the widest padding, so ONE module serves every device.
        // shared_stride_bytes then describes only the stride this build would
        // use with its own spec defaults; the alignment filter is skipped
        // because the stride the device will see is the specialized one.
        bool stride_runtime;
    };
    // fp16 -> fp32 modules, largest output tile first. Which ones a device can
    // run is a property-list query, not something to infer from the vendor:
    // Intel ARL lists 8x8x16 only, Ada lists 16x16x16 / 16x8x16 / 16x8x8 and
    // NOT 8x8x16. The 8x8x16 tile keeps matmul_coop.comp, the single-buffered
    // dedicated source: the pipelined matmul_coop16.comp build of the same
    // tile is 10-36% slower on ARL (m=16..63, k=2048), because one 8x8 MMA
    // per K tile leaves nothing for the prefetch to hide behind.
    // The stride column: A rows are K_BLOCK fp16 = 32 B and B rows are BN
    // fp16 = 2*BN >= 32 B, so every fp16 build is a 16-byte multiple already
    // (BK=16 halves). Kept explicit so the probe's alignment rule reads the
    // same field for both families rather than silently exempting fp16.
    static constexpr CoopModule kFp16Modules[] = {
        {16, 16, 16, "buffer_matmul_coop16", 32, 64, true, false, 32, false},
        {16, 8, 16, "buffer_matmul_coop16_16x8x16", 32, 32, true, false, 32,
         false},
        // NOTE: {16, 8, 8, ...} intentionally absent. Its CK=8 collides with
        // 16x8x16's BM=32/BN=32, the host's alt-geo/find-coop path keys only
        // on bm/bn, so 16x8x16 always wins on Ada. Measured there, CK=8 also
        // never outperformed CK=16 — drop instead of leaving a ghost entry.
        {8, 8, 16, "buffer_matmul_coop", 16, 32, false, false, 32, false},
        {8, 8, 16, "buffer_matmul_coop_fp16_8x8x16_bm8bn64", 8, 64, false, false,
         32, false},
        {8, 8, 16, "buffer_matmul_coop_fp16_8x8x16_bm32bn16", 32, 16, false,
         false, 32, false},
        {8, 8, 16, "buffer_matmul_coop_fp16_8x8x16_bm64bn8", 64, 8, false, false,
         32, false},
    };
    // Legacy GL_NV_cooperative_matrix (-DCOOP_NV) fp16 modules. Same two
    // workgroup footprints as the KHR 16x16x16/16x8x16 entries, but separate
    // archive keys because OpCapability CooperativeMatrixNV is module-wide
    // (the KHR modules cannot be created on an NV-only driver such as L20,
    // and vice versa). Selected only when DeviceTraits::coopmat_nv is set.
    static constexpr CoopModule kNvFp16Modules[] = {
        {16, 16, 16, "buffer_matmul_coop16_nv", 32, 64, true, false, 32, false},
        {16, 8, 16, "buffer_matmul_coop16_16x8x16_nv", 32, 32, true, false, 32,
         false},
    };
    // fp8 x fp8 builds of shaders/buffer/matmul_coop_fp8.comp. Both fp8
    // formats share one MMA shape (16x16x32 on every device measured), so each
    // is a single entry -- there is no tile ladder like the int8 table's.
    //
    // uint8 is false and writes_scratch is true: the fp8 path writes flat fp32
    // to scratch and the pack pass narrows it, exactly like the int8 kernels.
    // stride_runtime is true for the -DCOOP_STRIDE_RUNTIME builds; the shared
    // row rule is a BYTE count, so it does not depend on the element width and
    // the same i8_stride_spec() call specializes these. shared_stride_bytes is
    // the pad-4 value (44 / 84 -> rounded to the 16-byte multiple the shader
    // defaults to), used only by the compile-time control builds.
    static constexpr CoopModule kFp8Modules[] = {
        // E4M3: the default. `key` selects the 16x16x32 tile.
        {16, 16, 32, "buffer_matmul_coop_fp8", 32, 64, true, false, 48, true},
        // E5M2: the same kernel built with -DFP8_E5M2. Chosen by the weight
        // tensor's elem_kind (E5M2) so a model that imported E5M2 weights does
        // not silently get E4M3 staging.
        {16, 16, 32, "buffer_matmul_coop_fp8_e5m2", 32, 64, true, false, 48, true},
    };
    // SINT8 -> SINT32 builds of shaders/buffer/matmul_coop_i8.comp. ARL
    // lists 8x8x32, Ada 16x16x32, and each device rejects the other's tile at
    // the hardware level (validates, computes zeros), so both are needed.
    //
    // Every RUNNING int8 entry is a -DCOOP_STRIDE_RUNTIME build (stride_runtime
    // = true): the cooperative-matrix load takes its shared row stride as a
    // RUNTIME operand, so one module per tile serves every padding regime and
    // the host passes the number the device measured. That retired the second
    // (`_p16`) copy of every module from the live path. The `_p16` entries stay
    // in the table (stride_runtime = false) purely so VKOP_COOP_FORCE_P16 can
    // A/B the two-variant scheme against the runtime form on one binary;
    // shared_stride_bytes is the value each build computes, and for the runtime
    // builds it is the pad-4 value the host pushes when the profile states no
    // requirement.
    static constexpr CoopModule kI8Modules[] = {
        // SINT8 → SINT32: default 8x8x32 (ARL), plus Ada's 16x16x32 and 16x8x32.
        {16, 16, 32, "buffer_matmul_coop_i8_16x16x32", 32, 64, true, false, 36,
         true},
        {16, 16, 32, "buffer_matmul_coop_i8_16x16x32_p16", 32, 64, true,
         false, 48, false},
        {16, 8, 32, "buffer_matmul_coop_i8_16x8x32", 32, 32, true, false, 36,
         true},
        {16, 8, 32, "buffer_matmul_coop_i8_16x8x32_p16", 32, 32, true, false, 48,
         false},
        {8, 8, 32, "buffer_matmul_coop_i8", 16, 32, true, false, 36, true},
        {8, 8, 32, "buffer_matmul_coop_i8_p16", 16, 32, true, false, 48, false},
        // UINT8 → UINT32: ARL lists 8x8x32 alongside SINT8. Ada's coopmatProps
        // enumerate UINT8 at 16x16x32 / 16x8x32 — those probe as listed on Ada
        // and the 8x8x32 entry stays filtered out there.
        {8, 8, 32, "buffer_matmul_coop_u8", 16, 32, true, true, 36, true},
        {8, 8, 32, "buffer_matmul_coop_u8_p16", 16, 32, true, true, 48, false},
        {16, 16, 32, "buffer_matmul_coop_u8_16x16x32", 32, 64, true, true, 36,
         true},
        {16, 16, 32, "buffer_matmul_coop_u8_16x16x32_p16", 32, 64, true,
         true, 48, false},
        {16, 8, 32, "buffer_matmul_coop_u8_16x8x32", 32, 32, true, true, 36,
         true},
        {16, 8, 32, "buffer_matmul_coop_u8_16x8x32_p16", 32, 32, true, true, 48,
         false},
    };
    // Legacy GL_NV_integer_cooperative_matrix variants of the SINT8/UINT8
    // tiles. L20's NV property table lists 16x16x32 / 16x8x32 / 8x8x32, same
    // shapes and workgroup footprints as the KHR rows above; the -DCOOP_NV
    // modules are the only ones creatable on an NV-only driver.
    static constexpr CoopModule kNvI8Modules[] = {
        {16, 16, 32, "buffer_matmul_coop_i8_16x16x32_nv", 32, 64, true, false,
         36, true},
        {16, 8, 32, "buffer_matmul_coop_i8_16x8x32_nv", 32, 32, true, false, 36,
         true},
        {8, 8, 32, "buffer_matmul_coop_i8_nv", 16, 32, true, false, 36, true},
        {16, 16, 32, "buffer_matmul_coop_u8_16x16x32_nv", 32, 64, true, true,
         36, true},
        {16, 8, 32, "buffer_matmul_coop_u8_16x8x32_nv", 32, 32, true, true, 36,
         true},
        {8, 8, 32, "buffer_matmul_coop_u8_nv", 16, 32, true, true, 36, true},
    };

    // First module whose tile the device lists and whose SPIR-V this op's
    // archive resolves and the driver accepts. A missing key (older archive)
    // or a rejected pipeline moves on to the next LISTED tile, never to an
    // unlisted one. nullptr means no coopmat kernel is available at all.
    // Probe every module the device lists, SPIR-V this archive carries, and
    // the driver accepts. Keeps the FIRST probed pipeline as the return value
    // (callers that only want one keep working), and stores every other
    // success in `extra` when non-null so dispatch-time variant selection
    // (MatmulPlan::bm/bn) can pick among them without re-querying the driver.
    struct ProbedModule {
        std::unique_ptr<VulkanPipeline> pipe;
        int bm, bn;
        bool tile16;
        bool writes_scratch;
        const char *key;
        std::unique_ptr<VulkanPipeline> bda_pipe;
        VkDescriptorSet bda_ds = VK_NULL_HANDLE;
    };
    template <size_t N>
    std::unique_ptr<VulkanPipeline>
    build_coop_pipeline(const CoopModule (&mods)[N], int kind,
                        VkPipelineCache cache, int &bm, int &bn, bool &tile16,
                        bool &writes_scratch_out,
                        std::vector<ProbedModule> *extra = nullptr,
                        const char *&first_key_out = g_dummy_first_key,
                        bool nv_backend = false) {
        // `kind`: 0 = fp16 tile, 1 = SINT8/UINT8 tile (the `uint8` flag picks
        // which), 2 = fp8 tile (E4M3 or E5M2, picked by the entry's key). It
        // used to be a bool `sint8`; the fp8 sibling made that a lie -- an fp8
        // module is neither the int8 nor the fp16 operand contract, and reading
        // it as either probes the wrong tile list and dispatches a kernel whose
        // A/B element width the device never listed.
        const bool sint8 = kind == 1;
        const bool fp8 = kind == 2;
        first_key_out = nullptr;
        std::unique_ptr<VulkanPipeline> first;
        const core::DeviceProfile &prof = m_dev_->device_profile();
        // A coop int8 module specialized for this device's shared row strides.
        // The values are the profile's, rounded up as coop_stride_for says; both
        // come out of the tile geometry the module entry already carries (A rows
        // are always K_BLOCK = 32 bytes, B rows the entry's bn). Returns false
        // when the tile cannot hold the required padding. This is the ONLY
        // place a stride is decided: the probe's legality check and the
        // pipeline's specialization both call it, so they cannot disagree.
        auto i8_spec = [&](const CoopModule &m, std::vector<int32_t> *out) {
            return matmul::i8_stride_spec(m_dev_->device_traits(), m.bn, out);
        };
        for (const CoopModule &m : mods) {
            // When forcing UINT8 (VKOP_FORCE_I8_UINT8=1) skip SINT8 modules;
            // when forcing SINT8 skip UINT8 modules. Only relevant inside the
            // SINT8→SINT32/UINT8→UINT32 probe loop — the fp16 loop below has
            // its own shape gating and should not see this env var at all.
            static const char *const force_i8_env =
                std::getenv("VKOP_FORCE_I8_UINT8");
            const char *force_i8 = sint8 ? force_i8_env : nullptr;
            if (force_i8 && force_i8[0] == '1' && !m.uint8) continue;
            if (force_i8 && force_i8[0] != '1' && m.uint8) continue;
            bool listed = false;
            if (sint8) {
                if (nv_backend) {
                    listed = m.uint8
                        ? m_dev_->supports_nv_coopmat_uint8_tile(m.cm, m.cn, m.ck)
                        : m_dev_->supports_nv_coopmat_sint8_tile(m.cm, m.cn, m.ck);
                } else {
                    listed = m.uint8
                        ? m_dev_->supports_coopmat_uint8_tile(m.cm, m.cn, m.ck)
                        : m_dev_->supports_coopmat_sint8_tile(m.cm, m.cn, m.ck);
                }
            } else if (fp8) {
                // The fp8 cooperative-matrix extension has no legacy NV
                // property-table counterpart (L20 lists no fp8 rows), so an
                // NV-backend probe must never admit one.
                if (nv_backend) {
                    listed = false;
                } else {
                    // The entry's key names the format (-DFP8_E5M2 build vs the
                    // default E4M3 one), so the probe asks about the matching
                    // component types. Both report the same 16x16x32 tile on
                    // b3, but they are independent property rows and a device
                    // may list one and not the other.
                    listed = (std::strstr(m.key, "e5m2") != nullptr)
                        ? m_dev_->supports_coopmat_fp8_e5m2_tile(m.cm, m.cn, m.ck)
                        : m_dev_->supports_coopmat_fp8_e4m3_tile(m.cm, m.cn, m.ck);
                }
            } else {
                listed = nv_backend
                    ? m_dev_->supports_nv_coopmat_fp16_tile(m.cm, m.cn, m.ck)
                    : m_dev_->supports_coopmat_fp16_tile(m.cm, m.cn, m.ck);
            }
            // Shared-row stride rule for the COMPILE-TIME builds: the int8 and
            // fp16 kernels stage through the same coopMatLoad, and the rule is
            // a BYTE count, so it does not depend on the element width.
            // Some drivers compute wrong values unless the shared row stride is
            // a multiple of the device's alignment (Ada needs 16 bytes; Thor
            // and ARL accept 36). The requirement is not reportable through the
            // Vulkan API -- VkCooperativeMatrixPropertiesKHR carries no
            // stride/alignment member -- so it is a measured number in
            // DeviceProfile, and a build whose stride violates it is skipped
            // like an unlisted tile rather than dispatched and believed.
            //
            // A -DCOOP_STRIDE_RUNTIME build is exempt: its stride is a
            // SPECIALIZATION constant, so what the device sees is the value
            // i8_spec() derives for this profile, not the build's own padding.
            // It is skipped instead only when the profile's alignment needs a
            // pad this build's tile cannot hold (> A_PAD_MAX/B_PAD_MAX).
            const int need = prof.coop_shared_stride_align;
            static const bool stride_log =
                std::getenv("VKOP_COOP_STRIDE_LOG") != nullptr;
            std::vector<int32_t> spec_vals;
            if (listed && m.stride_runtime) {
                if (!i8_spec(m, &spec_vals)) {
                    // An alignment wider than the over-allocated tile: this
                    // build cannot serve it. Not observed (0 and 16 are the
                    // measured values); fail closed to the next module.
                    if (stride_log) {
                        std::fprintf(stderr,
                                     "[coopmat] %s: device needs a %d B row "
                                     "stride, beyond this build's padding\n",
                                     m.key, need);
                    }
                    listed = false;
                }
            } else if (listed && need > 0 && m.shared_stride_bytes > 0 &&
                       (m.shared_stride_bytes % need) != 0) {
                if (stride_log) {
                    std::fprintf(stderr,
                                 "[coopmat] %s: shared stride %d B is not a "
                                 "multiple of this device's %d B, skipping "
                                 "the build\n",
                                 m.key, m.shared_stride_bytes, need);
                }
                listed = false;
            }
            // Diagnostic A/B: the retired `_p16` builds stay in the archive
            // and in this table behind VKOP_COOP_FORCE_P16, so the runtime
            // form can be measured against the exact two-variant scheme on one
            // binary. Without the env, only the runtime builds are reachable.
            // Only the SINT8/UINT8 family has `_p16` controls to switch between.
            // Scoping here matters: stride_runtime is false for every fp16 and
            // p16 entry alike, and for the fp8 entries it is always true with no
            // control build at all, so an unscoped keep-if-equal test would drop
            // whole families rather than pick between two forms of one module.
            if (listed && sint8) {
                static const bool want_p16 =
                    std::getenv("VKOP_COOP_FORCE_P16") != nullptr;
                // Keep the entry whose stride family matches the request:
                // want_p16 keeps `_p16` (stride_runtime false), and the default
                // keeps the runtime-stride build (true). This was inverted --
                // `want_p16 != m.stride_runtime` left `_p16` reachable by default
                // and made the env var of that name select the runtime build --
                // which is why every live int8 module resolved to its retired
                // control here.
                if (want_p16 == m.stride_runtime) {
                    listed = false;
                }
            }
            // Force-selected module whose tile driver does NOT advertise —
            // warn explicitly so future readers don't mistake a coerced path
            // for a verified one. Without force env we just fall through.
            const bool forcing = force_i8 != nullptr;
            if (!listed) {
                if (forcing) {
                    std::fprintf(
                        stderr,
                        "[coopmat] WARNING: VKOP_FORCE_I8_UINT8=%s coerces "
                        "dtype/shape NOT advertised by driver: %s (%d x %d x %d "
                        "%s)\n",
                        force_i8, m.key, m.cm, m.cn, m.ck,
                        m.uint8 ? "UINT8→UINT32" : "SINT8→SINT32");
                }
                continue;
            }
            std::pair<const uint32_t *, uint32_t> spv;
            try {
                spv = resolve_spv(m.key);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "[vkop] %s\n", e.what());
                continue;
            }
            try {
                bool use_uab =
                    update_after_bind_ &&
                    m_dev_->is_support_descriptor_update_after_bind();
                // Specialization info for the runtime-stride build. The map
                // entries must outlive the VulkanPipeline constructor, and it
                // reads them synchronously inside vkCreateComputePipelines, so
                // a local is enough -- Vulkan copies the values at create time.
                std::vector<VkSpecializationMapEntry> spec_entries;
                std::vector<int32_t> spec_data;
                VkSpecializationInfo spec_info{};
                const VkSpecializationInfo *spec_ptr = nullptr;
                if (m.stride_runtime && spec_vals.size() >= 2) {
                    spec_entries.resize(2);
                    for (size_t i = 0; i < 2; ++i) {
                        spec_entries[i].constantID = static_cast<uint32_t>(i);
                        spec_entries[i].offset =
                            static_cast<uint32_t>(i * sizeof(int32_t));
                        spec_entries[i].size = sizeof(int32_t);
                    }
                    spec_data = spec_vals;
                    spec_info.mapEntryCount = 2;
                    spec_info.pMapEntries = spec_entries.data();
                    spec_info.dataSize = 2 * sizeof(int32_t);
                    spec_info.pData = spec_data.data();
                    spec_ptr = &spec_info;
                }
                auto pipe = std::make_unique<VulkanPipeline>(
                    m_dev_->getLogicalDevice(),
                    std::vector<VkDescriptorType>{
                        DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                        DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                        DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                        DESCRIPTOR_TYPE_STORAGE},
                    sizeof(matmul::GpuMatMulParam), spv.first,
                    static_cast<int>(spv.second), use_uab, 0, cache,
                    spec_ptr);
                if (!first) {
                    first = std::move(pipe);
                    first_key_out = m.key;
                    bm = m.bm;
                    bn = m.bn;
                    tile16 = m.cm == 16 && m.cn == 16 && m.ck == 16;
                    writes_scratch_out = m.writes_scratch;
                } else if (extra) {
                    std::unique_ptr<VulkanPipeline> bda_pipe;
                    VkDescriptorSet bda_ds = VK_NULL_HANDLE;
                    if (bda_ready()) {
                        bda_pipe = make_coop_bda_pipe(
                            std::string(m.key) + "_bda", bda_ds,
                            m.stride_runtime ? &spec_vals : nullptr);
                    }
                    extra->push_back({std::move(pipe), m.bm, m.bn,
                                      m.cm == 16 && m.cn == 16 && m.ck == 16,
                                      m.writes_scratch, m.key,
                                      std::move(bda_pipe), bda_ds});
                }
            } catch (const std::exception &e) {
                std::fprintf(stderr,
                             "[vkop] coopmat %ux%ux%u MatMul module %s "
                             "rejected (%s); trying the next listed shape\n",
                             m.cm, m.cn, m.ck, m.key, e.what());
            }
        }
        return first;
    }

    // VKOP_NO_COOP=1 drops every coopmat path (MoltenVK cannot lower the A/B
    // tile dims; see set_runtime_device). The flag is one of the selector's
    // knobs, so read it from there: the module builder and the router must not
    // reach different verdicts on the same environment.
    static bool coop_env_off() {
        return core::matmul_knobs().coop_disabled;
    }

    // VKOP_COOP_ACC=1x1|2x1|2x2|8x2 pins the coopmat geometry for an A/B;
    // unset (0) picks it from the shape. Diagnostic only, like VKOP_NO_COOP:
    // every geometry computes the same output.
    static int coop_acc_mode() {
        static const int mode = [] {
            const char *v = std::getenv("VKOP_COOP_ACC");
            if (v == nullptr) {
                return 0;
            }
            const std::string s(v);
            if (s == "1x1") {
                return 11;
            }
            if (s == "2x1") {
                return 21;
            }
            if (s == "2x2") {
                return 22;
            }
            if (s == "8x2") {
                return 23;
            }
            if (s == "4x2") {
                return 24;
            }
            if (s == "4x4") {
                return 25;
            }
            if (s == "4x4c") {
                return 26;
            }
            if (s == "8x2i") {
                return 27;
            }
            if (s == "4x4n") {
                return 28;
            }
            if (s == "8x2n") {
                return 29;
            }
            return 0;
        }();
        return mode;
    }

    // Large-footprint builds of the 16x16x16 module (-DACC_M/-DACC_N over
    // shaders/buffer/matmul_coop16.comp): one workgroup covers more of the
    // output with the same 256 threads, which cuts the traffic per FLOP
    // (1/BM + 1/BN) and gives each subgroup more MMAs per K tile to hide the
    // next tile's loads behind -- at the cost of a proportionally coarser
    // dispatch grid. The default 1x1 geometry is the coop_pipeline_ built in
    // set_runtime_device; these are probed on first use because only archives
    // built after a key was added carry its bytes, and an older model must keep
    // running (on the 32x64 tile) rather than fail to load.
    struct CoopGeo {
        const char *key;
        int bm;
        int bn;
        int acc; // VKOP_COOP_ACC value that pins this geometry
        VulkanPipeline *pipe = nullptr;
        VkDescriptorSet ds[vkop::kInflight] = {nullptr};
        std::unique_ptr<VulkanPipeline> bda_owner{};
        VulkanPipeline *bda_pipe = nullptr;
        VkDescriptorSet bda_ds = VK_NULL_HANDLE;
        bool no_bytes = false; // this op's archive lacks the key
        bool refused = false;  // driver rejected the module
        // -DSELF_PACK build of the same geometry: the epilogue packs half2 into
        // the output itself, so no scratch write and no pack dispatch. Uses
        // the same descriptor layout and push constants; only the epilogue
        // differs. Probed on first use like the geometry itself.
        VulkanPipeline *pipe_sp = nullptr;
        VkDescriptorSet ds_sp[vkop::kInflight] = {nullptr};
        bool sp_no_bytes = false;
        bool sp_refused = false;
    };
    static constexpr int kNumCoopGeos = 9;
    CoopGeo coop_geos_[kNumCoopGeos] = {
        {"buffer_matmul_coop16_8x2", 256, 128, 23},
        {"buffer_matmul_coop16_4x2", 128, 128, 24},
        {"buffer_matmul_coop16_2x2", 64, 128, 22},
        {"buffer_matmul_coop16_2x1", 64, 64, 21},
        // 128x256, and 256x128 with the same staging variant. Measured on an
        // idle PPU, m=2048 K=N=4096, fp16, spread 0.1%:
        //
        //   key       staging       us      TFLOPS
        //   8x2       contiguous    1490.8  46.1
        //   8x2i      interleaved   1604.6  42.8   <- WORSE, do not use
        //   4x4i      interleaved   1490.6  46.1
        //   4x4c      contiguous    3369    20.4   <- 2.26x worse
        //
        // So interleaved staging is not a general win: it HURTS 8x2 by 7.6%
        // and is the only thing that makes 4x4 usable. The difference is the
        // per-thread run length -- 8x2 stages A=8/B=4 words, so contiguous
        // already leaves only a 16-byte stride within a warp, while 4x4's
        // B=8 words leave 32 bytes and need the interleave to coalesce.
        //
        // Interleaved 4x4 exactly ties 8x2 and never beats it, despite
        // double the A-fragment reuse, so A reuse is not the binding
        // constraint here. All are correct (err 3.7e-04). Experiment only:
        // pick_coop_geo returns none of them; pin with
        // VKOP_COOP_ACC=4x4i | 4x4c | 8x2i.
        {"buffer_matmul_coop16_4x4i", 128, 256, 25},
        {"buffer_matmul_coop16_4x4c", 128, 256, 26},
        {"buffer_matmul_coop16_8x2i", 256, 128, 27},
    };
    std::vector<std::unique_ptr<VulkanPipeline>> coop_geo_pipes_;
    std::vector<std::unique_ptr<VulkanPipeline>> coop_geo_sp_pipes_;

    // Whether the SELF_PACK epilogue can stand in for the scratch + pack pass
    // for this node: it writes packed half2 OUTPUT itself, so the scratch must
    // not be carrying anything else (the SwiGLU fold and the bf16 activation
    // output both need the flat fp32 pass) and N must be even so no output
    // word straddles a row boundary. `n` is the OUTPUT width here.
    bool coop_selfpack_ok(int n) const {
        return (n & 1) == 0 && !swiglu_in_pack_ && !down_act_ && fp16_ == 1 &&
               !swiglu_ && swiglu_gelu_ == 0;
    }

    VulkanPipeline *coop_geo_selfpack_pipeline(CoopGeo &g) {
        if (g.pipe_sp != nullptr) {
            return g.pipe_sp;
        }
        if (g.sp_no_bytes || g.sp_refused) {
            return nullptr;
        }
        if (coop_geo_pipeline(g) == nullptr) {
            return nullptr;
        }
        const std::string key = std::string(coop_geo_key(g)) + "_selfpack";
        if (std::getenv("VKOP_COOP_SWIZ_DIAG") != nullptr) {
            std::fprintf(stderr, "[coopmat] selfpack module = %s\n",
                         key.c_str());
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(key);
        } catch (const std::exception &) {
            g.sp_no_bytes = true;
            return nullptr;
        }
        try {
            bool use_uab = update_after_bind_ &&
                           m_dev_->is_support_descriptor_update_after_bind();
            auto pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (auto &d : g.ds_sp) {
                d = pipe->allocDescriptorSets();
            }
            g.pipe_sp = pipe.get();
            coop_geo_sp_pipes_.push_back(std::move(pipe));
        } catch (const std::exception &e) {
            g.sp_refused = true;
            std::fprintf(stderr,
                         "[vkop] coopmat %dx%d SELF_PACK MatMul pipeline "
                         "rejected (%s); the scratch+pack route stays\n",
                         g.bm, g.bn, e.what());
            return nullptr;
        }
        return g.pipe_sp;
    }

    // The key this geometry's module is looked up under. Normally g.key; with
    // VKOP_COOP_SWIZ=<band> it names the L2-scheduled twin instead
    // (buffer_matmul_coop16_<geo>_s<band>, built from the same source with
    // -DSWIZ; see shaders/common/swizzle.comp). The twins differ from their
    // base module ONLY in the tile->workgroup map, so this is an A/B of the
    // scheduler alone.
    //
    // Deliberately an env var and not a profile field yet: the schedule has
    // not been measured on enough classes to be policy. VKOP_COOP_SWIZ=0 is
    // the shipped identity schedule.
    const char *coop_geo_key(CoopGeo &g) {
        static const int band = [] {
            const char *v = std::getenv("VKOP_COOP_SWIZ");
            return v ? std::atoi(v) : 0;
        }();
        if (band != 16) {
            return g.key;
        }
        // Only the geometries that have a _s16 twin built (CMakeLists).
        if (std::strcmp(g.key, "buffer_matmul_coop16_4x4i") == 0) {
            return "buffer_matmul_coop16_4x4i_s16";
        }
        if (std::strcmp(g.key, "buffer_matmul_coop16_8x2") == 0) {
            return "buffer_matmul_coop16_8x2_s16";
        }
        return g.key;
    }

    VulkanPipeline *coop_geo_pipeline(CoopGeo &g) {
        if (g.pipe != nullptr) {
            return g.pipe;
        }
        if (m_dev_ == nullptr || g.no_bytes || g.refused ||
            !m_dev_->supports_coopmat_fp16_tile(16, 16, 16)) {
            return nullptr;
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(coop_geo_key(g));
        } catch (const std::exception &e) {
            g.no_bytes = true;
            std::fprintf(stderr,
                         "[vkop] %s\n[vkop] coopmat MatMul stays on the "
                         "geometries this archive carries\n",
                         e.what());
            return nullptr;
        }
        try {
            bool use_uab = update_after_bind_ &&
                           m_dev_->is_support_descriptor_update_after_bind();
            auto pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (auto &ds : g.ds) {
                ds = pipe->allocDescriptorSets();
            }
            g.pipe = pipe.get();
            coop_geo_pipes_.push_back(std::move(pipe));
        } catch (const std::exception &e) {
            g.refused = true;
            std::fprintf(stderr,
                         "[vkop] coopmat %dx%d MatMul pipeline rejected "
                         "(%s); smaller geometries stay\n",
                         g.bm, g.bn, e.what());
            return nullptr;
        }
        // BDA counterpart of this ACC geometry (same 6-entry table as the
        // base coop modules). Missing bytes or a driver refusal leave bda_pipe
        // null and the descriptor module stays in charge.
        if (bda_ready()) {
            g.bda_owner = make_coop_bda_pipe(std::string(g.key) + "_bda",
                                             g.bda_ds);
            g.bda_pipe = g.bda_owner.get();
        }
        return g.pipe;
    }

    // The half-width fp16 tile (16x8x16 -> 32x32 workgroup footprint): the same
    // MMA depth as the 32x64 default but half the N, so a short prompt keeps
    // twice as many workgroups busy. Measured on RTX 4000 Ada, k=2048,
    // interleaved min-of-N against 32x64: 1.27-1.31x faster for m <= 128 and
    // n <= 2048 (.083 vs .109 ms at m=8, .096 vs .122 at m=32, .145 vs .158 at
    // m=128), and slower outside that band (.208 vs .173 at m=64/n=6144, .346
    // vs .260 at m=128/n=6144, .462 vs .385 at n=8192); with k=6144 it still
    // wins 1.10-1.34x at m <= 128/n=2048. The win is occupancy, not the MMA
    // shape -- the same 256 threads cover half the output, and 16x8x16 is the
    // only half-N tile the device lists. The 16x8x8 build was measured too and
    // never won, so it is not routed.
    struct CoopAlt {
        VulkanPipeline *pipe = nullptr;
        VkDescriptorSet ds[vkop::kInflight] = {nullptr};
        int bm = 32;
        int bn = 32;
        bool no_bytes = false; // this op's archive lacks the key
        bool refused = false;  // driver rejected the module
        std::unique_ptr<VulkanPipeline> bda_owner;
        VulkanPipeline *bda_pipe = nullptr;
        VkDescriptorSet bda_ds = VK_NULL_HANDLE;
    };
    CoopAlt coop_alt_;
    std::unique_ptr<VulkanPipeline> coop_alt_owner_;

    // Built on first use: a graph whose shapes all stay outside the band must
    // never pay to compile it. nullptr means the shape keeps the 32x64 tile --
    // the device does not list 16x8x16, this archive lacks its bytes, or the
    // driver refused it.
    CoopAlt *coop_alt_pipeline() {
        if (coop_alt_.pipe != nullptr) {
            return &coop_alt_;
        }
        if (coop_alt_.no_bytes || coop_alt_.refused || m_dev_ == nullptr ||
            // Only an alternative to the 16x16x16 module: a device whose probed
            // tile already is 16x8x16 has nothing narrower to switch to.
            !coop_acc_geo_ || !m_dev_->supports_coopmat_fp16_tile(16, 8, 16)) {
            return nullptr;
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv("buffer_matmul_coop16_16x8x16");
        } catch (const std::exception &e) {
            coop_alt_.no_bytes = true;
            // Once per process: a model converted before the key shipped has a
            // dozen-plus MatMul nodes, all with the same answer.
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(
                    stderr,
                    "[vkop] %s\n[vkop] MatMul keeps the 32x64 coopmat tile "
                    "for short prompts\n",
                    e.what());
            }
            return nullptr;
        }
        try {
            bool use_uab = update_after_bind_ &&
                           m_dev_->is_support_descriptor_update_after_bind();
            auto pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (auto &ds : coop_alt_.ds) {
                ds = pipe->allocDescriptorSets();
            }
            coop_alt_.pipe = pipe.get();
            coop_alt_owner_ = std::move(pipe);
            if (bda_ready()) {
                coop_alt_.bda_owner = make_coop_bda_pipe(
                    "buffer_matmul_coop16_16x8x16_bda", coop_alt_.bda_ds);
                coop_alt_.bda_pipe = coop_alt_.bda_owner.get();
            }
        } catch (const std::exception &e) {
            coop_alt_.refused = true;
            std::fprintf(stderr,
                         "[vkop] coopmat 16x8x16 MatMul module rejected (%s); "
                         "the 32x64 tile keeps every shape\n",
                         e.what());
            return nullptr;
        }
        return &coop_alt_;
    }

    // The one place the fp16 tile is chosen. Everything else in the coopmat
    // path (gate, scratch, pack pass) is tile-agnostic.
    struct CoopPick {
        VulkanPipeline *pipe;
        VkDescriptorSet *ds;
        int bm;
        int bn;
        bool tile16;
    };
    CoopPick pick_coop_tile(int m, int n) {
        CoopPick pick{coop_pipeline_.get(), coop_ds_, coop_bm_, coop_bn_,
                      coop_acc_geo_};
        if (m <= kCoopAltMaxM && n <= kCoopAltMaxN) {
            if (CoopAlt *alt = coop_alt_pipeline()) {
                pick = {alt->pipe, alt->ds, alt->bm, alt->bn, false};
            }
        }
        return pick;
    }

    // Geometry for a shape. Both larger tiles are 64 rows tall, so a shape
    // that does not fill one row block keeps the 32x64 geometry rather than
    // masking most of the workgroup. 64x64 is the default above that because
    // it halves the traffic per FLOP of 32x64. 64x128 only widens N: it needs
    // 48 N-tiles of work to amortize the A reads and 128 workgroups to keep
    // both dimensions busy, and outside that it loses to 64x64 -- RTX 4000 Ada,
    // k=2048, m=128: .288 vs .259 ms at n=6144 (96 waves), .378 vs .400 at
    // n=8192, 6.22 vs 6.68 at n=151936; m=701: .946 vs .896 at n=4096 (352
    // waves, N too narrow), 1.363 vs 1.407 at n=6144, 33.1 vs 35.5 at n=151936.
    // 64x64 is in turn gated on two workgroups per SM: at 32 waves (m=64,
    // n=2048) it loses .148 to .141 and wins from 128 up (m=64, n=8192:
    // .210 vs .239).
    CoopGeo *pick_coop_geo(int m, int n, int batch) {
        if (m < 64) {
            return nullptr;
        }
        auto waves = [&](const CoopGeo &g) {
            return UP_DIV(m, g.bm) * UP_DIV(n, g.bn) * batch;
        };
        CoopGeo &big = coop_geos_[0];
        CoopGeo &mid = coop_geos_[1];
        CoopGeo &wide = coop_geos_[2];
        CoopGeo &square = coop_geos_[3];
        // 256x128 (8x2 accumulator tiles per subgroup) is the best geometry
        // for a hand-written PPU kernel (41.6 TFLOPS at 2048 cubed against
        // 25-26 for 64x128). The emitter reproduces its MMA schedule, and the
        // staging loop's runtime signed `/ K_BLOCK` + `% K_BLOCK` is gone (see
        // matmul_coop16.comp's fetch macros), so what is left is a 100-byte
        // spill on 202 vector registers -- not the 210/196 the first attempt
        // had. Measured on a real PPU dispatch, 4096 cubed, min of 20:
        //   m=1024: 8x2 1740 us vs 4x2 2061  (1.18x)
        //   m=2048: 8x2 3125 us vs 4x2 3722  (1.19x)
        // VKOP_COOP_BIG=0 disables it again, VKOP_COOP_ACC=4x2 pins the other.
        static const bool big_off = [] {
            const char *v = std::getenv("VKOP_COOP_BIG");
            return v != nullptr && v[0] == '0';
        }();
        // Whether this device class wants the 256x128 tile FIRST. Per class,
        // not global: Ada measures 8x2 behind 128x128 on every shape
        // (1.34-1.47x, see DeviceProfile::coop_big_geo for the table) while
        // PPU measured it ahead (1.18-1.19x, the numbers below). The ladder
        // itself is unchanged -- a shape the preferred tile does not fit still
        // falls through to the narrower ones.
        const bool prefer_big =
            !big_off && m_dev_->device_profile().coop_big_geo != 0;
        // 128x256 (4x4i): the widest footprint, and on Ada the fastest by
        // 1.36-1.55x. Tried first when the class asks for it. It needs the
        // same two-workgroup occupancy floor as 4x2 -- its 256-wide output
        // footprint halves the N grid -- so the ladder below still applies.
        CoopGeo &wide4 = coop_geos_[4];
        static const bool wide4_off = [] {
            const char *v = std::getenv("VKOP_COOP_WIDE4");
            return v != nullptr && v[0] == '0';
        }();
        const bool prefer_wide4 =
            !wide4_off && m_dev_->device_profile().coop_wide_geo != 0;
        if (prefer_wide4 && m >= wide4.bm &&
            waves(wide4) >= kBigMinWaves &&
            coop_geo_pipeline(wide4) != nullptr) {
            return &wide4;
        }
        if (prefer_big && m >= big.bm && n >= big.bn &&
            waves(big) >= kBigMinWaves256 &&
            coop_geo_pipeline(big) != nullptr) {
            return &big;
        }
        // 128x128 (4x2): the fallback when the 256-wide tile's grid is too
        // narrow or its extra accumulator pressure costs more than its halved
        // traffic. Correct on every shape probed (bad=0 via coop_probe and
        // bench_route's per-route err).
        if (m >= mid.bm && waves(mid) >= kBigMinWaves &&
            coop_geo_pipeline(mid) != nullptr) {
            return &mid;
        }
        if (m >= 128 && n >= kWideN && waves(wide) >= kWideMinWaves &&
            coop_geo_pipeline(wide) != nullptr) {
            return &wide;
        }
        if (waves(square) >= kCoopMinWaves &&
            coop_geo_pipeline(square) != nullptr) {
            return &square;
        }
        return nullptr;
    }

    // The int8/fp8 weight-only WIDE GEMV, which lives in a module of its own
    // (matmul16_w8_ksplit_wide is not in the general fp16 module -- MoltenVK
    // cannot compile it there, and as part of that module its failed pipeline
    // creation took every buffer MatMul down; see the W8_WIDE entry in
    // shaders/buffer/matmul.comp). nullptr means this weight has no wide path,
    // so byte weights stay on the 4-column split-K GEMV: correct, but without
    // the 16-columns-per-lane load that measured -15.9% on the big-N decode
    // layers above the threshold.
    //
    // Built on first use, not in set_runtime_device: a graph with no quantized
    // weight must never pay to compile a kernel it will not dispatch.
    //
    // Two verdicts reach nullptr and they are not the same width of state.
    // A driver that cannot compile the kernel is the DEVICE's answer, recorded
    // once for the process. A model whose archive has no bytes for the key is
    // that MODEL's answer -- the SPIR-V comes from the .vkopbin's own archive,
    // and Operator::resolve_spv throws by name when neither it nor the dev
    // archive carries the key -- so a graph converted before shader_map listed
    // buffer_matmul_w8_wide_fp16 loses the path while a reconverted one keeps
    // it, in the same process.
    VulkanPipeline *w8_wide_pipeline() {
        return w8_wide_pipeline_impl("buffer_matmul_w8_wide_fp16", false);
    }

    // 512-lane sibling of the fp8 hardware WIDE GEMV. Opt-in route
    // (VKOP_KSPLIT512=1) with its own archive key; nullptr leaves the caller
    // on the 256-lane fp8 module.
    VulkanPipeline *w8_wide512_f8_pipeline() {
        return secondary_pipeline(4, "buffer_matmul_ksplit512_w8_wide_fp8_hw_fp16",
                                  w8_wide512_f8_pipeline_,
                                  w8_wide512_f8_ds_);
    }

    // The fp8 hardware-decode sibling of the WIDE GEMV: same kernel, same
    // push constants, same descriptors -- the only difference is -DFP8_HW in
    // the module, which replaces the byte-to-float field reassembly with the
    // VK_EXT_shader_float8 conversion. Measured on Ada at 896x4864, the
    // software decode runs 38 GB/s against int8's 87 GB/s and this one
    // reaches 111 (E4M3) / 128 (E5M2); see benchmark/README.md and
    // docs/vulkan-1.4-side-by-side.md.
    //
    // Two gates, and both must hold:
    //   - the device enabled shader_float8 (a build against headers that carry
    //     VkPhysicalDeviceShaderFloat8FeaturesEXT -- the extension itself also
    //     enables under a 1.3 loader, see VulkanDevice::createFeatureDescriptors), and
    //   - the archive carries the key, which CMake emits only when the build's
    //     glslc understood GL_EXT_float_e4m3.
    // Either missing returns nullptr and fp8 weights keep the software decode
    // in the general module. That is a slowdown, never a wrong answer.
    VulkanPipeline *w8_wide_f8_pipeline() {
        if (!m_dev_->device_traits().shader_float8) {
            return nullptr;
        }
        return w8_wide_pipeline_impl("buffer_matmul_w8_wide_fp8_hw_fp16", true);
    }

    // int8 x int8 packed-dot-product GEMV (VKOP_DP4A). Three independent
    // failure modes and all of them fall back to the byte GEMV:
    //   - the device never enabled shaderIntegerDotProduct (module rejected at
    //     pipeline creation),
    //   - the archive has no bytes for the key (a model converted before the
    //     shader landed),
    //   - the driver refuses the module at vkCreateComputePipelines.
    // `refused` is device-scoped and lives for the process (the driver's
    // answer cannot change); `no_bytes` is MODEL-scoped and must not be, or a
    // graph converted before the shader landed would blacklist the route for
    // every later model in the same process. Same split as the WIDE GEMV.
    VulkanPipeline *dp4a_pipeline() {
        static bool refused = false;
        if (dp4a_pipeline_) {
            return dp4a_pipeline_.get();
        }
        // The property query answers "accelerated", the feature bit answers
        // "usable". Both are required; the module is pointless with either.
        if (!m_dev_->device_traits().integer_dot_product_packed) {
            return nullptr;
        }
        if (refused || dp4a_no_bytes_) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv("buffer_matmul_ksplit_w8a8_dp4a");
        } catch (const std::exception &e) {
            dp4a_no_bytes_ = true;
            if (!dp4a_warned_missing_) {
                dp4a_warned_missing_ = true;
                std::fprintf(stderr,
                             "[vkop] %s\n[vkop] VKOP_DP4A is on but %s is not "
                             "in this model's archive; int8 activations fall "
                             "back to the byte GEMV\n",
                             e.what(), "buffer_matmul_ksplit_w8a8_dp4a");
            }
            return nullptr;
        }
        try {
            dp4a_pipeline_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                dp4a_ds_[i] = dp4a_pipeline_->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            refused = true;
            dp4a_pipeline_.reset();
            std::fprintf(stderr,
                         "[vkop] buffer_matmul_ksplit_w8a8_dp4a pipeline "
                         "rejected (%s); VKOP_DP4A shapes use the byte GEMV\n",
                         e.what());
            return nullptr;
        }
        return dp4a_pipeline_.get();
    }

    // The prefill twin of dp4a_pipeline(): same probe, same descriptor layout,
    // same module-level capability gate, different archive key and launch. Its
    // latches are its own so a model whose archive predates this key does not
    // blacklist the decode GEMV (and vice versa).
    VulkanPipeline *dp4a_tiled_pipeline() {
        static bool refused = false;
        if (dp4a_tiled_pipeline_) {
            return dp4a_tiled_pipeline_.get();
        }
        if (!m_dev_->device_traits().integer_dot_product_packed) {
            return nullptr;
        }
        if (refused || dp4a_tiled_no_bytes_) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv("buffer_matmul_dp4a_tiled_fp16");
        } catch (const std::exception &e) {
            dp4a_tiled_no_bytes_ = true;
            if (!dp4a_tiled_warned_missing_) {
                dp4a_tiled_warned_missing_ = true;
                std::fprintf(stderr,
                             "[vkop] %s\n[vkop] VKOP_DP4A is on but %s is not "
                             "in this model's archive; prefill keeps the fp32 "
                             "tile\n",
                             e.what(), "buffer_matmul_dp4a_tiled_fp16");
            }
            return nullptr;
        }
        try {
            dp4a_tiled_pipeline_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                dp4a_tiled_ds_[i] =
                    dp4a_tiled_pipeline_->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            refused = true;
            dp4a_tiled_pipeline_.reset();
            std::fprintf(stderr,
                         "[vkop] buffer_matmul_dp4a_tiled_fp16 pipeline "
                         "rejected (%s); prefill keeps the fp32 tile\n",
                         e.what());
            return nullptr;
        }
        return dp4a_tiled_pipeline_.get();
    }

    // The 32-k stage of the 64-row tile: same probe, layout and latches split
    // out so a missing key costs only this form (the 16-k tile stays).
    VulkanPipeline *dp4a_tiled32_pipeline() {
        static bool refused = false;
        if (dp4a_tiled32_pipeline_) {
            return dp4a_tiled32_pipeline_.get();
        }
        if (!m_dev_->device_traits().integer_dot_product_packed) {
            return nullptr;
        }
        if (refused || dp4a_tiled32_no_bytes_) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv("buffer_matmul_dp4a_tiled32_fp16");
        } catch (const std::exception &e) {
            dp4a_tiled32_no_bytes_ = true;
            if (!dp4a_tiled32_warned_missing_) {
                dp4a_tiled32_warned_missing_ = true;
                std::fprintf(stderr,
                             "[vkop] %s\n[vkop] VKOP_DP4A is on but %s is not "
                             "in this model's archive; prefill keeps the fp16 "
                             "tile\n",
                             e.what(), "buffer_matmul_dp4a_tiled32_fp16");
            }
            return nullptr;
        }
        try {
            dp4a_tiled32_pipeline_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                dp4a_tiled32_ds_[i] =
                    dp4a_tiled32_pipeline_->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            refused = true;
            dp4a_tiled32_pipeline_.reset();
            std::fprintf(stderr,
                         "[vkop] buffer_matmul_dp4a_tiled32_fp16 pipeline "
                         "rejected (%s); prefill keeps the fp16 tile\n",
                         e.what());
            return nullptr;
        }
        return dp4a_tiled32_pipeline_.get();
    }

    // The 128-row double-buffered twin: same probe, layout and latches split
    // out so a missing key costs only this form (the 64-row tile stays).
    VulkanPipeline *dp4a_tiled2_pipeline() {
        static bool refused = false;
        if (dp4a_tiled2_pipeline_) {
            return dp4a_tiled2_pipeline_.get();
        }
        if (!m_dev_->device_traits().integer_dot_product_packed) {
            return nullptr;
        }
        if (refused || dp4a_tiled2_no_bytes_) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv("buffer_matmul_dp4a_tiled2_fp16");
        } catch (const std::exception &e) {
            dp4a_tiled2_no_bytes_ = true;
            if (!dp4a_tiled2_warned_missing_) {
                dp4a_tiled2_warned_missing_ = true;
                std::fprintf(stderr,
                             "[vkop] %s\n[vkop] VKOP_DP4A_TILE2 is on but %s is "
                             "not in this model's archive; falling back to the "
                             "64-row dp4a tile\n",
                             e.what(), "buffer_matmul_dp4a_tiled2_fp16");
            }
            return nullptr;
        }
        try {
            dp4a_tiled2_pipeline_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                dp4a_tiled2_ds_[i] =
                    dp4a_tiled2_pipeline_->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            refused = true;
            dp4a_tiled2_pipeline_.reset();
            std::fprintf(stderr,
                         "[vkop] buffer_matmul_dp4a_tiled2_fp16 pipeline "
                         "rejected (%s); falling back to the 64-row dp4a tile\n",
                         e.what());
            return nullptr;
        }
        return dp4a_tiled2_pipeline_.get();
    }

    // The cm2 int8 prefill tile (shaders/buffer/matmul_coop_i8_cm2.comp).
    //
    // Refuses without BOTH cm2 features enabled on the logical device: the
    // module carries OpCapability CooperativeMatrixTensorAddressingNV, which is
    // module-wide, so a device that did not enable it rejects the whole pipeline
    // -- the same shape as the DotProduct / float8 gates. The selector's gate
    // already requires DeviceTraits::coopmat2, so this check is the belt to that
    // brace, not the admission rule.
    //
    // Seven bindings like every other buffer module (the op's descriptor set
    // layout is shared by all of them); the kernel reads 0, 1, 2 and 4 only.
    VulkanPipeline *cm2_i8_pipeline() {
        return cm2_pipeline_impl(/*f16=*/false);
    }
    VulkanPipeline *cm2_f16_pipeline() {
        return cm2_pipeline_impl(/*f16=*/true);
    }

    // Shared body for the two cm2 modules. They differ only in the archive key
    // and the element type baked into the .spv, so one function keeps the
    // descriptor layout, the push range and the refusal latch from drifting --
    // the same reason w8_wide_pipeline_impl takes an `f8` flag.
    VulkanPipeline *cm2_pipeline_impl(bool f16) {
        static bool refused_i8 = false;
        static bool refused_f16 = false;
        bool &refused = f16 ? refused_f16 : refused_i8;
        std::unique_ptr<VulkanPipeline> &slot =
            f16 ? cm2_f16_pipeline_ : cm2_i8_pipeline_;
        VkDescriptorSet *ds = f16 ? cm2_f16_ds_ : cm2_i8_ds_;
        bool &no_bytes = f16 ? cm2_f16_no_bytes_ : cm2_i8_no_bytes_;
        bool &warned = f16 ? cm2_f16_warned_missing_ : cm2_i8_warned_missing_;
        const char *key =
            f16 ? "buffer_matmul_coop_f16_cm2" : "buffer_matmul_coop_i8_cm2";
        if (slot) {
            return slot.get();
        }
        const core::DeviceTraits &tr = m_dev_->device_traits();
        if (!tr.coopmat2) {
            return nullptr;
        }
        // A workgroup-scope cooperative matrix requires local size <= the
        // reported ceiling; both tiles are kCoopmatCm2WorkgroupSize threads.
        // The same constant is the flexible-dimensions table key the selector
        // reads, so this cannot disagree with the geometry gate.
        if (tr.coopmat2_max_workgroup < core::kCoopmatCm2WorkgroupSize) {
            return nullptr;
        }
        if (refused || no_bytes) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(key);
        } catch (const std::exception &e) {
            no_bytes = true;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                             "[vkop] %s\n[vkop] VKOP_CM2 is on but %s is not "
                             "in this model's archive; prefill stays on the "
                             "shipped route\n",
                             e.what(), key);
            }
            return nullptr;
        }
        try {
            slot = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>(7, DESCRIPTOR_TYPE_STORAGE),
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                ds[i] = slot->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            refused = true;
            slot.reset();
            std::fprintf(stderr,
                         "[vkop] %s pipeline rejected (%s); prefill stays on "
                         "the shipped route\n",
                         key, e.what());
            return nullptr;
        }
        return slot.get();
    }

    // Shared body. `f8` selects which module slot and which "no bytes" flag to
    // use; everything else -- descriptor layout, push constants, the driver
    // refusal latch -- is identical, and keeping it one function is what stops
    // the two modules from drifting apart.
    VulkanPipeline *w8_wide_pipeline_impl(const char *key, bool f8) {
        // Per-module latches: a driver that refuses the fp8 module must not
        // also drop the software one, which is the whole fallback.
        static bool refused_soft = false;
        static bool refused_f8 = false;
        static bool warned_missing_bytes = false;
        bool &refused_by_driver = f8 ? refused_f8 : refused_soft;
        std::unique_ptr<VulkanPipeline> &slot =
            f8 ? w8_wide_f8_pipeline_ : w8_wide_pipeline_;
        VkDescriptorSet *ds = f8 ? w8_wide_f8_ds_ : w8_wide_ds_;
        bool &no_bytes = f8 ? w8_wide_f8_no_bytes_ : w8_wide_no_bytes_;
        if (slot) {
            return slot.get();
        }
        if (refused_by_driver || no_bytes) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> wide;
        try {
            wide = resolve_spv(key);
        } catch (const std::exception &e) {
            // Thrown, not returned: resolve_spv treats a secondary it cannot
            // name as a broken model. Stay per-op and say it once -- the
            // fallback is still the right answer, and a silent 15% is the
            // failure mode this whole probe exists to avoid. For the fp8 key
            // "not in the archive" is the ordinary case on any build whose
            // glslc predates GL_EXT_float_e4m3, so it must not be loud.
            no_bytes = true;
            if (!warned_missing_bytes && !f8) {
                warned_missing_bytes = true;
                std::fprintf(stderr,
                             "[vkop] %s\n[vkop] byte-weight decode GEMVs use "
                             "the 4-column kernel until that key is shipped\n",
                             e.what());
            }
            return nullptr;
        }
        try {
            slot = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), wide.first,
                static_cast<int>(wide.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; i++) {
                ds[i] = slot->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            // Loud: the fallback computes the right answer more slowly, so
            // nothing else would ever report that this device lost the path.
            refused_by_driver = true;
            slot.reset();
            std::fprintf(stderr,
                         "[vkop] %s pipeline rejected (%s); byte-weight decode "
                         "GEMVs use the 4-column kernel\n",
                         key, e.what());
            return nullptr;
        }
        return slot.get();
    }

    // The SwiGLU down-projection fold (buffer_matmul_down_act_fp16). Nine
    // descriptors, because this module is the only MatMul build that reads the
    // gate and up weights: 7/8 are beyond every other module's count, so a
    // pipeline that declares them cannot be shared. Probed per process like the
    // 512-lane pair, and for a stronger reason -- the whole point of the fold
    // is an allocation the host has already skipped, so a refusal must be
    // visible and must fall back to routing the plain GEMMs.
    // Builds one of the two fold modules. The M==1 key is compiled with
    // DA_M1_ONLY: the multi-row tile walk is gone from it, which is what made
    // the decode fold regress 4.2 ms/step when both walks shared one module
    // (2026-11-05: same executed code, bigger SPIR-V, slower). M>1 dispatches
    // use _multi, which keeps the unrolled walk. An archive converted before
    // the split has only the M==1 key; M>1 then falls back to it, whose
    // per-row walk is still correct -- just the pre-split speed -- so an old
    // model keeps folding instead of silently writing one row per tile.
    VulkanPipeline *down_act_pipeline(bool multi = false) {
        const int id = multi ? 1 : 0;
        static bool refused_by_driver[2] = {false, false};
        static bool warned_missing_bytes[2] = {false, false};
        std::unique_ptr<VulkanPipeline> &cached =
            multi ? down_act_multi_pipeline_ : down_act_pipeline_;
        bool &no_bytes = multi ? down_act_multi_no_bytes_ : down_act_no_bytes_;
        VkDescriptorSet *ds = multi ? down_act_multi_ds_ : down_act_ds_;
        if (cached) {
            return cached.get();
        }
        if (refused_by_driver[id] || no_bytes) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(multi ? "buffer_matmul_down_act_multi_fp16"
                                    : "buffer_matmul_down_act_fp16");
        } catch (const std::exception &e) {
            no_bytes = true;
            if (!warned_missing_bytes[id]) {
                warned_missing_bytes[id] = true;
                std::fprintf(
                    stderr,
                    "[vkop] %s\n[vkop] %s\n", e.what(),
                    multi ? "M>1 keeps the M==1 module's per-row deposit walk"
                          : "SwiGLU down_proj folds stay off until that key "
                            "is shipped");
            }
            return nullptr;
        }
        try {
            cached = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                ds[i] = cached->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            refused_by_driver[id] = true;
            cached.reset();
            std::fprintf(stderr,
                         "[vkop] SwiGLU down fold %s pipeline rejected (%s); "
                         "%s\n",
                         multi ? "M>1" : "M==1", e.what(),
                         multi ? "M>1 uses the M==1 module's per-row walk"
                               : "down_proj runs as three standalone GEMMs");
            return nullptr;
        }
        if (bda_ready()) {
            auto &bda = multi ? down_act_multi_bda_pipeline_
                              : down_act_bda_pipeline_;
            auto &bda_ds = multi ? down_act_multi_bda_ds_ : down_act_bda_ds_;
            if (!bda) {
                bda = make_down_act_bda_pipe(
                    multi ? "buffer_matmul_down_act_multi_bda_fp16"
                          : "buffer_matmul_down_act_bda_fp16",
                    bda_ds);
            }
        }
        return cached.get();
    }

    // Build a coopvec shared-matrix VMM pipeline rung on first use. mblk is one
    // of kCoopvecMBlk / Mid / Wide; the archive key and the array slot follow
    // from it. Returns null when the archive has no key for that rung (built
    // without VKOP_ENABLE_COOPVEC, an old glslc, or a CMake series that does not
    // ship the wider rung) or the driver refuses the module -- either latches -1
    // on that rung so later rounds skip the attempt. The device capability is
    // checked by the caller's availability flag, but re-checked here so a device
    // without it cannot even reach a build attempt.
    VulkanPipeline *coopvec_vmm_pipeline(int mblk) {
        return coopvec_ladder_pipeline(mblk, /*swiglu=*/false);
    }

    VulkanPipeline *coopvec_swiglu_pipeline(int mblk) {
        return coopvec_ladder_pipeline(mblk, /*swiglu=*/true);
    }

    // The int8 W8A8 module: same ladder geometry as the fp16 VMM, but an int8
    // weight, a runtime-quantized fp16 activation, an fp16 output and a
    // per-output-column weight scale. It needs the int8 coopvec combo, not the
    // fp16 one, and its archive key depends on the weight LAYOUT (transB)
    // because the two layouts are separate builds (W_KN=0 / W_KN=2). Kept
    // separate from coopvec_ladder_pipeline() rather than folded into it: the
    // capability flag, the [rung][layout] array shape and the key function all
    // differ.
    VulkanPipeline *coopvec_w8a8_pipeline(int mblk, bool transB) {
        const int rung = coopvec_mblk_index(mblk);
        if (rung < 0) {
            return nullptr;
        }
        const int li = transB ? 0 : 1; // 0 = [N,K] row-major, 1 = [K,N] col-major
        if (coopvec_w8a8_state_[rung][li] == -1) {
            return nullptr;
        }
        if (coopvec_w8a8_pipeline_[rung][li]) {
            return coopvec_w8a8_pipeline_[rung][li].get();
        }
        if (fp16_ == 0 || !m_dev_->device_traits().coopvec_int8) {
            coopvec_w8a8_state_[rung][li] = -1;
            return nullptr;
        }
        const char *key = coopvec_w8a8_archive_key(mblk, transB);
        if (!archive_has_spv(key)) {
            coopvec_w8a8_state_[rung][li] = -1;
            std::fprintf(stderr,
                         "[vkop] coopvec_w8a8: archive has no %s key (built "
                         "without VKOP_ENABLE_COOPVEC or an old glslc); route "
                         "disabled\n",
                         key);
            return nullptr;
        }
        try {
            const auto spv = resolve_spv(key);
            const bool uab =
                update_after_bind_ &&
                m_dev_->is_support_descriptor_update_after_bind();
            // The kernel declares bindings 0, 1, 2 and 4 of the op's 7-slot
            // set; slot 3 (the fp32 scratch coopmat_i8 uses) is bound but
            // unread, so the descriptor layout must still be the full 7.
            coopvec_w8a8_pipeline_[rung][li] = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>(7, DESCRIPTOR_TYPE_STORAGE),
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                coopvec_w8a8_ds_[rung][li][i] =
                    coopvec_w8a8_pipeline_[rung][li]->allocDescriptorSets();
            }
            coopvec_w8a8_state_[rung][li] = 1;
        } catch (const std::exception &e) {
            coopvec_w8a8_pipeline_[rung][li].reset();
            coopvec_w8a8_state_[rung][li] = -1;
            std::fprintf(stderr,
                         "[vkop] coopvec_w8a8 pipeline (%s) rejected (%s); "
                         "route disabled\n",
                         key, e.what());
            return nullptr;
        }
        return coopvec_w8a8_pipeline_[rung][li].get();
    }

    // Shared builder for the two coopvec shared-matrix rungs ladders (plain VMM
    // and its SwiGLU-folded sibling). Same geometry, same descriptor contract
    // (7 storage bindings, GpuMatMulParam), same lazy-build + latch pattern;
    // only the archive key family differs, and that follows from `swiglu`.
    VulkanPipeline *coopvec_ladder_pipeline(int mblk, bool swiglu) {
        const int rung = coopvec_mblk_index(mblk);
        if (rung < 0) {
            return nullptr;
        }
        std::unique_ptr<VulkanPipeline> *slot =
            swiglu ? &coopvec_swiglu_pipeline_[rung] : &coopvec_vmm_pipeline_[rung];
        int *state = swiglu ? &coopvec_swiglu_state_[rung]
                            : &coopvec_vmm_state_[rung];
        VkDescriptorSet(*ds)[vkop::kInflight] =
            swiglu ? coopvec_swiglu_ds_ : coopvec_vmm_ds_;
        if (*state == -1) {
            return nullptr;
        }
        if (*slot) {
            return slot->get();
        }
        if (fp16_ == 0 || !m_dev_->device_traits().coopvec_fp16) {
            *state = -1;
            return nullptr;
        }
        const char *key = swiglu ? coopvec_swiglu_archive_key(mblk)
                                 : coopvec_vmm_archive_key(mblk);
        if (!archive_has_spv(key)) {
            *state = -1;
            std::fprintf(stderr,
                         "[vkop] %s: archive has no %s key (built "
                         "without VKOP_ENABLE_COOPVEC or an old glslc); route "
                         "disabled\n",
                         swiglu ? "coopvec_swiglu" : "coopvec_vmm", key);
            return nullptr;
        }
        try {
            const auto spv = resolve_spv(key);
            const bool uab =
                update_after_bind_ &&
                m_dev_->is_support_descriptor_update_after_bind();
            // Seven storage bindings, the op's own layout: the kernel reads
            // 0=out, 1=A, 2=W and leaves the rest unread, but the descriptor
            // set is filled from objs_ (7 slots), so the layout must match.
            *slot = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>(7, DESCRIPTOR_TYPE_STORAGE),
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                ds[rung][i] = slot->get()->allocDescriptorSets();
            }
            *state = 1;
        } catch (const std::exception &e) {
            slot->reset();
            *state = -1;
            std::fprintf(stderr,
                         "[vkop] %s pipeline (%s) rejected (%s); route "
                         "disabled\n",
                         swiglu ? "coopvec_swiglu" : "coopvec_vmm", key,
                         e.what());
            return nullptr;
        }
        return slot->get();
    }

    bool try_bf16_w4_coop(const std::shared_ptr<core::ITensor> &scale,
                          int m, int n, int k) {
        const auto &caps = m_dev_->shader_caps();
        if (coop_env_off() || !m_dev_->is_support_cooperate_matrix() ||
            !caps.shader_bfloat16.enabled ||
            !caps.shader_bfloat16_coopmat.enabled ||
            !caps.vulkan_memory_model.enabled ||
            m_dev_->device_traits().subgroup_size != 32 ||
            !m_dev_->supports_coopmat_bf16_tile(16, 16, 16) ||
            bf16_w4_coop_state_ < 0) {
            return false;
        }
        if (!bf16_w4_coop_pipeline_) {
            try {
                const auto spv = resolve_spv("buffer_matmul_bf16_w4_coop");
                const bool uab = update_after_bind_ &&
                                 m_dev_->is_support_descriptor_update_after_bind();
                bf16_w4_coop_pipeline_ = std::make_unique<VulkanPipeline>(
                    m_dev_->getLogicalDevice(),
                    std::vector<VkDescriptorType>(7, DESCRIPTOR_TYPE_STORAGE),
                    sizeof(matmul::GpuMatMulParam), spv.first,
                    static_cast<int>(spv.second), uab, 0, pipeline_cache_);
                for (int i = 0; i < vkop::kInflight; ++i)
                    bf16_w4_coop_ds_[i] =
                        bf16_w4_coop_pipeline_->allocDescriptorSets();
            } catch (const std::exception &) {
                bf16_w4_coop_pipeline_.reset();
                bf16_w4_coop_state_ = -1;
                return false;
            }
        }
        objs_.emplace_back(dummy_buffer_);
        dispatch_by_dtype(scale->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(scale, /*is_output=*/false);
        });
        objs_.emplace_back(dummy_buffer_);
        objs_.emplace_back(dummy_buffer_);
        para_.M = m;
        para_.N = n;
        para_.K = k;
        para_.C = 1;
        set_route("bf16_w4_coop", 1, m, n, k, 1);
        VkDescriptorSet ds = bf16_w4_coop_ds_[m_id_];
        fillDescriptorWrites(ds);
        bf16_w4_coop_pipeline_->updateDescriptorSets(ds_writes_);
        m_cmd_->bind(*bf16_w4_coop_pipeline_, ds);
        m_cmd_->push_constants(*bf16_w4_coop_pipeline_,
                               sizeof(matmul::GpuMatMulParam), &para_);
        dispatch_and_record(UP_DIV(n, 32), UP_DIV(m, 32), 1, &para_);
        return true;
    }

    // Shared probe/build for the two 512-lane keys. id pins the process-wide
    // verdict (0 = ksplit-only module, 1 = int8 WIDE module) so a device
    // refusal or a missing-archive-bytes answer is reached once per process,
    // not once per MatMul instance.
    VulkanPipeline *secondary_pipeline(int id, const char *key,
                                       std::unique_ptr<VulkanPipeline> &slot,
                                       VkDescriptorSet *ds_slot) {
        // Slots: 0 ksplit512, 1 ksplit512+W8_WIDE, 2 tiled_ks_split,
        // 3 tiled_ks_fold, 4 ksplit512+W8_WIDE+FP8_HW, and the bf16-activation
        // builds 5 ksplit512_bf16, 6 tiled_ks_split_bf16, 7 tiled_ks_fold_bf16
        // (their own slots: the static flags below remember a key's absence,
        // and one module's absence says nothing about its twin's).
        static bool no_bytes[8] = {};
        static bool refused[8] = {};
        static bool warned_missing[8] = {};
        if (slot) {
            return slot.get();
        }
        if (no_bytes[id] || refused[id]) {
            return nullptr;
        }
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(key);
        } catch (const std::exception &e) {
            no_bytes[id] = true;
            if (!warned_missing[id]) {
                warned_missing[id] = true;
                std::fprintf(stderr,
                             "[vkop] %s\n[vkop] %s is unavailable until that "
                             "key is shipped; using its fallback\n",
                             e.what(), key);
            }
            return nullptr;
        }
        try {
            slot = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, pipeline_cache_);
            for (int i = 0; i < vkop::kInflight; ++i) {
                ds_slot[i] = slot->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            refused[id] = true;
            slot.reset();
            std::fprintf(stderr,
                         "[vkop] %s pipeline rejected (%s); using its "
                         "fallback\n",
                         key, e.what());
            return nullptr;
        }
        return slot.get();
    }

    core::MatmulPlan select_with_cache(const core::MatmulShape &shape,
                                       const core::MatmulFeatures &feat,
                                       const core::MatmulAvailability &av,
                                       const core::MatmulKnobs &knobs) {
        for (const auto &e : plan_cache_) {
            if (e.shape == shape && e.feat == feat && e.av == av &&
                e.knobs == knobs) {
                return e.plan;
            }
        }
        core::MatmulPlan p =
            core::select_matmul(m_dev_->device_traits(), shape, feat, av, knobs);
        if (plan_cache_.size() >= 4) plan_cache_.erase(plan_cache_.begin());
        plan_cache_.push_back({shape, feat, av, knobs, p});
        return p;
    }

    // Record which kernel route the current execute() took. The tag is the
    // plan's, never a literal: core/KernelSelect decided the route and the
    // dispatch below only executes it, so the readout cannot drift from the
    // table. Stored in a fixed buffer: the tag is short and a per-call
    // std::string copy showed up on the per-round record path.
    void set_route_tag(const char *tag) {
        if (!tag) tag = "";
        // Long tags (lowbit_coop64_m32_ks_swiglu, ksplit_w8wide512) can be
        // synthesised into a caller's stack buffer, so copy them into the
        // member buffer instead of keeping the pointer. Short literal tags
        // are copied too: 16-byte memcpy is cheaper than deciding lifetime.
        std::strncpy(route_tag_buf_, tag, sizeof(route_tag_buf_) - 1);
        route_tag_buf_[sizeof(route_tag_buf_) - 1] = '\0';
        route_tag_ = route_tag_buf_;
        route_snap_tag_ = route_tag_buf_;
    }
    void set_route(const char *tag, int batch, int m, int n, int k, int rep) {
        // Snapshot only; route_info() formats on demand (this runs on every
        // record of every MatMul, the string is read only by
        // VKOP_MATMUL_ROUTE and tests).
        route_snap_ = {batch, m, n, k, rep, m_id_, route_q_, route_wide_,
                       transB_, true};
        set_route_tag(tag);
        route_override_.clear();
    }

    std::string format_route_info() const {
        if (!route_override_.empty()) return route_override_;
        if (!route_snap_.valid) return std::string();
        const auto &r = route_snap_;
        const int batch = r.batch, m = r.m, n = r.n, k = r.k, rep = r.rep;
        char buf[224];
        // q and wide are what the split-K GEMV's occupancy actually turns on
        // (grid.x = UP_DIV(n/4|8|16, q)), so a route log without them cannot
        // answer "did this shape launch enough blocks?". The grid is spelled
        // out too: it is the number a 48-SM device is judged against, and
        // recomputing it by hand from q is how a 21%-occupancy launch looked
        // busy for weeks.
        // Columns per lane differ by route: the byte WIDE build packs 16 per
        // lane (grid.x = UP_DIV(n/16, q)), while the fp16/4-bit WIDE builds
        // and the byte 512-lane non-WIDE build pack 8/8/4 per block column
        // (see the dispatch switch: kKsplitWide* is UP_DIV(n/8, q), the plain
        // GEMV is UP_DIV(n/4, q)).
        const bool byte_wide =
            std::strcmp(route_snap_tag_, "ksplit_w8wide") == 0 ||
            std::strcmp(route_snap_tag_, "ksplit_w8wide512") == 0;
        const int per_block_cols = byte_wide ? 16 : (r.wide ? 8 : 4);
        const int gx =
            r.q > 0
                ? UP_DIV((n / per_block_cols) + (n % per_block_cols != 0),
                         r.q)
                : 0;
        snprintf(buf, sizeof(buf),
                 "%s batch=%d m=%d n=%d k=%d transB=%d rep=%d mid=%d q=%d "
                 "wide=%d gx=%d gy=%d",
                 route_snap_tag_, batch, m, n, k, r.transB ? 1 : 0,
                 rep, r.mid, r.q, r.wide ? 1 : 0, gx, batch * m);
        return buf;
    }

    // The two tile-split-K modules (buffer_matmul_tiled_ks_split_fp16,
    // buffer_matmul_tiled_ks_fold_fp16: the same source as the general fp16
    // module, built with a different define so each carries exactly one entry
    // point). A pipeline holds one entry point, and the split form is
    // barrier-free by construction -- each block returns after depositing its
    // partial -- so the deposit and the fold cannot share a dispatch. Probed
    // through secondary_pipeline() like the 512-lane pair: a driver refusal or
    // a model archive without the keys leaves ks_n_ at 1, i.e. the unsplit
    // tiled kernel, which is the same kernel without the K cut.
    // The _bf16 op (a bf16 activation) takes the -DBF16 builds of the pair:
    // the _fp16 deposit stages A as fp16 and the fold packs half2.
    VulkanPipeline *ks_split_pipeline() {
        return fp16_ == 2
                   ? secondary_pipeline(6, "buffer_matmul_tiled_ks_split_bf16",
                                        ks_split_pipeline_, ks_split_ds_)
                   : secondary_pipeline(2, "buffer_matmul_tiled_ks_split_fp16",
                                        ks_split_pipeline_, ks_split_ds_);
    }
    VulkanPipeline *ks_fold_pipeline() {
        return fp16_ == 2
                   ? secondary_pipeline(7, "buffer_matmul_tiled_ks_fold_bf16",
                                        ks_fold_pipeline_, ks_fold_ds_)
                   : secondary_pipeline(3, "buffer_matmul_tiled_ks_fold_fp16",
                                        ks_fold_pipeline_, ks_fold_ds_);
    }

    // The SwiGLU down fold's K-split factor. A deposit block walks only its
    // slice, so the M=1 grid is GX*ks_n workgroups instead of the GX=12 the
    // column-partitioned form had -- the fold's decode problem was never
    // weight traffic (the column slices are disjoint, every byte was already
    // read once) but occupancy: 12 blocks cannot fill the device. The cost is
    // one fp32 partial per (row, gx block, slice, block-local column):
    // batch*m*GX*ks_n*512 words, ~196 KiB at M=1/ks_n=8.
    //
    // Shape-derived on purpose. Both the deposit (which looks its slice up from
    // gid.z) and the fold (which reduces all ks_n of them) read the table the
    // host stages, so a cut that moved between a record round and a replay
    // round would have the fold reduce a partition the deposit never wrote.
    static int down_act_ks_n(int k_out) {
        // Aim for ~256 K per slice: deep enough that the partial traffic stays
        // rounding error, shallow enough to keep the grid wide at M=1.
        const int want = 256;
        const int n = (k_out + want - 1) / want;
        return n < 1 ? 1 : n;
    }

    // Stage a small control header into a DEVICE_LOCAL scratch with a
    // recorded vkCmdUpdateBuffer. The update is baked into the command buffer,
    // so a replayed recording re-runs it with the dispatches that read it.
    // readBarrier pre-sets SHADER_READ so updateBuffer's restore barrier is a
    // real TRANSFER_WRITE -> SHADER_READ visibility edge for the compute
    // dispatch (the BDA tables use the same pattern). Chunked at the
    // vkCmdUpdateBuffer limit (64 KiB) so an env-pinned split depth cannot
    // trip the assert.
    void stage_scratch_header(VulkanBuffer &buf,
                              const std::vector<uint32_t> &hdr) {
        constexpr VkDeviceSize kMaxUpdate = 65536;
        const VkDeviceSize bytes = hdr.size() * sizeof(uint32_t);
        buf.readBarrier(m_cmd_->get(), bytes, 0);
        for (VkDeviceSize off = 0; off < bytes; off += kMaxUpdate) {
            const VkDeviceSize n = std::min(kMaxUpdate, bytes - off);
            buf.updateBuffer(m_cmd_->get(),
                             reinterpret_cast<const char *>(hdr.data()) + off,
                             n, off);
        }
    }

    // Bind, push and dispatch one half of the tile-split-K pair. Same body as
    // dispatch_on above; separate only because the two dispatches in that pair
    // each need their own descriptor set (a set is written once per dispatch
    // through fillDescriptorWrites, so the deposit and the fold cannot share
    // one). The writes live in this call's own vector: the base dispatch's
    // writes_ is still waiting behind a not-yet-existing replay entry, and
    // refilling the shared vector would leave that entry describing the fold's
    // set.
    void ks_submit(VulkanPipeline *pipe, VkDescriptorSet ds, int gx, int gy,
                   int gz) {
        fillDescriptorWrites(ds);
        pipe->updateDescriptorSets(ds_writes_);
        m_cmd_->bind(*pipe, ds);
        m_cmd_->push_constants(*pipe, sizeof(matmul::GpuMatMulParam), &para_);
        dispatch_and_record(gx, gy, gz, &para_);
    }

    // The 8x8x8 cooperative-matrix GEMM for Apple GPUs. MoltenVK does not
    // list VK_KHR_cooperative_matrix (so the KHR probe in
    // set_runtime_device never builds coop_pipeline_ there), yet SPIRV-Cross
    // lowers an 8x8 coopmat to Metal simdgroup_matrix and the module runs.
    // That is off-spec, so it is enabled by device, not by feature query:
    // only on the Apple GPU (MoltenVK + vendor 0x106B, see
    // core::device_supports_apple_coop8; the AMD/Intel MoltenVK builds reject
    // the pipeline), and a pipeline the driver refuses just leaves the SIMT
    // tile in charge. VKOP_COOP8=0 turns it off.
    // The plain fp16 shape matmul_coop8.comp serves (see the tile route).
    bool coop8_eligible(int m, int n, int k) const {
        // A bf16_wide B would be clamped by the half staging (see
        // core::MatmulFeatures::bf16_wide); the selector already keeps the
        // tile route away, this keeps the swiglu probe honest too. Only with
        // an fp16 activation (bf16 == 1): under a bf16 one (bit 1) the module
        // scales B exactly instead of clamping.
        // An int8 weight-only B (codes staged as exact halves, fp32
        // per-column scale in the epilogue) only under a bf16 activation for
        // now: the fp16 int8 routes are the LLM prefill's and keep their
        // measured SIMT tile. Bf16ActivationTest.MatMulInt8WeightMatchesFp32.
        const bool int8_ok = para_.weight_int8 == 0 ||
                             (fp16_ == 2 && para_.fp8 == 0 && para_.ksplit == 0);
        // Plain signed int4 ([K, N], fp32 [K/group, N] scales): dequantized to
        // halves in the B stage, same bf16-only scope as int8.
        // Bf16ActivationTest.MatMulInt4WeightMatchesFp32.
        const bool w4_ok = para_.w4 == 0 ||
                           (fp16_ == 2 && para_.transB == 0 && para_.nf4 == 0 &&
                            para_.uint4 == 0 && para_.nvfp4 == 0 &&
                            para_.group > 0 && para_.ksplit == 0);
        return fp16_ != 0 && int8_ok && w4_ok &&
               para_.epi_bias == 0 && para_.attn_softmax == 0 &&
               !(para_.bf16 == 1 && bf16_wide_) &&
               n % 64 == 0 && k % 16 == 0 && m >= 64;
    }

    // The SwiGLU fold's pack pass (matmul_swiglu_pack.comp) for routes whose
    // kernel has no swiglu epilogue: reads the [rows, 2*N_up] interleaved
    // product from swiglu_scratch_, writes silu(g) * u to the real output.
    struct alignas(16) SwigluPackPC {
        int rows;
        int n_up;
        int pad0;
        int pad1;
        // GELU constants as float bits (0 = not a GELU node).
        int gelu_c0_bits;
        int gelu_c1_bits;
    };
    struct HadamardPC {
        int rows;
        int bf16;
        int pad0;
        int pad1;
    };

    // y = A . H256 by the fast transform (hadamard256.comp). False when the
    // shapes or dtypes are not its form, or the key is missing: the caller
    // then runs the ordinary GEMM.
    bool try_hadamard(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) {
        if (hadamard_unavailable_ || inputs.empty() || outputs.empty()) {
            return false;
        }
        const auto ak = inputs[0]->elem_kind();
        const bool a_bf16 = ak == core::ElemKind::kBFloat16;
        if (!(a_bf16 || ak == core::ElemKind::kFloat16) ||
            outputs[0]->elem_kind() != ak) {
            return false;
        }
        const auto ashape = inputs[0]->getShape();
        if (ashape.empty() || ashape.back() != 256) {
            return false;
        }
        int64_t total = 1;
        for (int d : ashape) total *= d;
        if (!hadamard_pipe_) {
            if (!archive_has_spv("buffer_hadamard256")) {
                hadamard_unavailable_ = true;
                return false;
            }
            auto spv = resolve_spv("buffer_hadamard256");
            hadamard_pipe_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{DESCRIPTOR_TYPE_STORAGE,
                                              DESCRIPTOR_TYPE_STORAGE},
                sizeof(HadamardPC), spv.first, static_cast<int>(spv.second),
                false, 0, nullptr);
            for (auto &ds : hadamard_ds_) {
                ds = hadamard_pipe_->allocDescriptorSets();
            }
        }
        auto out = core::as_tensor<uint16_t>(outputs[0]);
        if (out->num_elements() == total) {
            out->reshape_view(ashape);
        } else {
            out->resize(ashape);
        }
        auto in = core::as_tensor<uint16_t>(inputs[0]);
        auto out_buf = out->as_storage_buffer(m_dev_, m_cmd_);
        auto in_buf = in->as_storage_buffer(m_dev_, m_cmd_);
        objs_.clear();
        objs_.emplace_back(out_buf);
        objs_.emplace_back(in_buf);
        VkDescriptorSet ds = hadamard_ds_[m_id_];
        VkWriteDescriptorSet w[2] = {};
        for (int i = 0; i < 2; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = static_cast<uint32_t>(i);
            w[i].descriptorCount = 1;
            w[i].descriptorType = DESCRIPTOR_TYPE_STORAGE;
            w[i].pBufferInfo = std::get<VkDescriptorBufferInfo *>(
                objs_[i]->getDescriptorInfo());
        }
        hadamard_pipe_->updateDescriptorSets(w, 2);
        m_cmd_->bind(*hadamard_pipe_, ds);
        hadamard_pc_ = {static_cast<int>(total / 256), a_bf16 ? 1 : 0, 0, 0};
        m_cmd_->push_constants(*hadamard_pipe_, sizeof(HadamardPC),
                               &hadamard_pc_);
        dispatch_and_record(UP_DIV(hadamard_pc_.rows, 4), 1, 1, &hadamard_pc_,
                            sizeof(HadamardPC));
        set_route_tag("hadamard");
        return true;
    }

    // ---- CUDA bridge (VK_NV_cuda_kernel_launch / VK_NVX_binary_import) ---
    // A dense fp16 [M,K] x [K,N] GEMM through the cp.async kernel in
    // core/CudaBridge: the Vulkan coopmat path's coopMatLoad is a synchronous
    // gather that stalls on its own weight loads, while an async pipeline
    // hides them under the MMA (measured ~40 vs ~67 TF/s fp16 on Ada; see
    // tools/probes/cuda_launch/README.md). Elevates to the dense route only --
    // quantized / bf16 weights keep their own kernels. Records into whatever
    // buffer the op is recording into (m_cmd_, which onExecute sets up in both
    // the per-op and the graph-submit mode), so unlike the Metal bridge it
    // needs no foreign queue and works outside graph mode. The kernel is a
    // prefill shape: VKOP_CUDA_MIN_ROWS (default 128) keeps it off decode,
    // VKOP_CUDA=0 turns it off; VKOP_NO_CUDA_LAUNCH keeps the device from
    // exposing either extension at all.
    bool try_cuda(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
                  const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                  bool weight_4bit, bool weight_byte, bool act_bf16,
                  size_t scale_index, int rank_b, int batch, int m, int n,
                  int k, int group_size, int a_index) {
        static const int env_min_rows = [] {
            const char *e = std::getenv("VKOP_CUDA_MIN_ROWS");
            return e ? std::atoi(e) : -1;
        }();
        const core::DeviceProfile &prof = m_dev_->device_profile();
        int min_rows = env_min_rows;
        if (min_rows < 0) {
            min_rows = prof.cuda_min_rows > 0 ? prof.cuda_min_rows : 128;
        }
        const int rows = batch * m;
        // Dense 16-bit (fp16/bf16) wide-N early entry: on a device whose
        // non-coopmat GEMV and tile are both slower than the cp.async bridge
        // from a handful of rows across wide projections (L20 m>=6, N>=4096),
        // the bridge takes those shapes before the tile/GEMV fill-in. Gated
        // on the profile and on the dense16 arm so the byte/4-bit arms (which
        // the GEMV still wins there) keep min_rows.
        const bool dense_wide_entry =
            env_min_rows < 0 && prof.cuda_min_rows_wide > 0 &&
            prof.cuda_wide_n > 0 && rows >= prof.cuda_min_rows_wide &&
            n >= prof.cuda_wide_n;
        static const bool cuda_diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
        const bool supported = cuda::supported(m_dev_.get());
        // A is whichever slot the op resolved this round (see a_index in
        // onExecute). It is 3 -- the fp16 tensor the converter's w8a8 fold kept
        // as a TRAILING input -- exactly when no int8 route is OFFERED on this
        // device (neither DP4A nor cm2 auto). Reading inputs[0] here made such
        // a node invisible to the bridge: every arm below tests the A kind, and
        // int8 is not a kind any of them reads.
        //
        // On that population the node does NOT fall to the fp32 tile: the
        // selector reads the fp16 fallback too and picks coopvec_w8a8. Measured
        // on b3 with cm2 and dp4a withdrawn (m=128, min of 3), sel -> cuda_s8:
        //     2048x12288  1158.3 -> 113.2 us   10.2x
        //     2048x1024    151.6 -> 107.4 us    1.4x
        //     2048x2048    227.3 ->  73.0 us    3.1x
        //     6144x2048    640.7 -> 118.0 us    5.4x
        // and the error goes DOWN (4.0e-04 vs 2.6e-03): coopvec quantizes the
        // fp16 A itself, while this path feeds the graph's own fp16 A.
        //
        // Opt-in (VKOP_CUDA_W8A8), like every other W8A8 arm here. The reason is
        // the one device this cannot be measured on today: Thor's profile has
        // coop_i8_cm2_auto off, so a_index is ALREADY 3 there and this would
        // silently move its w8a8 prefill off coopvec_w8a8 -- which is the
        // winner on exactly the "cm2/dp4a withdrawn" configuration measured
        // above. Enabling it from a DeviceProfile row once Thor is measured is
        // the follow-up, not a default.
        static const bool w8a8_enabled = [] {
            const char *e = std::getenv("VKOP_CUDA_W8A8");
            return e && std::atoi(e) != 0;
        }();
        if (a_index == 3 && !w8a8_enabled) return false;
        const bool has_fallback_slot = a_index == 3 && inputs.size() == 4;
        // The trailing fallback is not a GEMM operand: [int8 A, W, scale, fp16
        // A] must satisfy the same arity checks as [A, W, scale].
        const size_t n_ops = inputs.size() - (has_fallback_slot ? 1 : 0);
        // W8A8ActivationFold appends that fp16 A unconditionally, so a node
        // whose int8 route IS offered (a_index == 0 on Ada) still arrives with
        // 4 inputs. That arm needs its own count: everything else keeps the
        // strictly-measured n_ops == 3, while int8 x int8 admits the trailing
        // tensor (its kernel reads the int8 A at inputs[0], and skipping the
        // operand count is what lets the arm see the node at all).
        const bool s8x8_trailing_a =
            inputs.size() == 4 && inputs[3] != nullptr &&
            core::is_float_elem(inputs[3]->elem_kind()) &&
            dims_equal(inputs[3].get(), inputs[0].get());
        const bool s8x8_arity_ok = n_ops == 3 || s8x8_trailing_a;
        // The dtype the bridge will run, from the operand kinds:
        //   * 16-bit dense: A, B and the output are the SAME 16-bit type
        //     (fp16 or bf16), no scale. The two are byte-identical tiles.
        //   * byte weight: A is fp16, B is one byte (int8 / fp8-e4m3 /
        //     fp8-e5m2) with a per-output-column dequant scale (the op's
        //     quantized-weight contract). The kernel dequantizes B to fp16 in
        //     shared and folds the scale into the epilogue, so the MMA is
        //     still fp16 -- this is NOT the 8-bit m16n8k32 mma.
        const core::ElemKind ak = inputs[a_index]->elem_kind();
        const core::ElemKind bk = inputs[1]->elem_kind();
        const core::ElemKind ck = outputs[0]->elem_kind();
        cuda::GemmDType dt = cuda::GemmDType::kF16;
        bool dense16 = false, byte = false, nvfp4 = false, nib_grp = false;
        bool s8x8 = false, f8x8 = false;
        // --matmul-quant fp8row448: bf16 activation row-quantized on the fly
        // to fp8, per-column-scaled fp8 weight, fp8 x fp8 mma, bf16 output.
        // It reuses the kE4M3xE4M3 dtype tag for route reporting, but takes
        // its own dedicated launch (vkop_gemm_f8_quant_rows + the bf16-output
        // row body) instead of the fp16-output fp8 x fp8 arm.
        const bool fp8_row = matmul_quant_ != 0 && ak == core::ElemKind::kBFloat16 &&
                             bk == core::ElemKind::kFloat8E4M3FN &&
                             ck == core::ElemKind::kBFloat16;
        if (fp8_row) {
            dt = cuda::GemmDType::kE4M3xE4M3;
            byte = true;
        } else if (ak == core::ElemKind::kFloat16 && bk == core::ElemKind::kFloat16 &&
            ck == core::ElemKind::kFloat16) {
            dt = cuda::GemmDType::kF16;
            dense16 = true;
        } else if (ak == core::ElemKind::kBFloat16 &&
                   bk == core::ElemKind::kBFloat16 &&
                   ck == core::ElemKind::kBFloat16) {
            dt = cuda::GemmDType::kBF16;
            dense16 = true;
        } else if (ak == core::ElemKind::kInt8 &&
                   bk == core::ElemKind::kInt8 &&
                   ck == core::ElemKind::kFloat16) {
            // int8 x int8: the converter's w8a8 fold (a_scale set) repoints A
            // at the graph's own QuantizeLinear, so both operands are int8 and
            // the int8 mma applies. The scale is linear, so the per-tensor
            // a_scale and the per-column weight scale both ride the epilogue.
            dt = cuda::GemmDType::kS8xS8;
            s8x8 = true;
        } else if (ak == core::ElemKind::kFloat8E4M3FN &&
                   bk == core::ElemKind::kFloat8E4M3FN &&
                   ck == core::ElemKind::kFloat16) {
            // fp8 x fp8 (fp8a8): the converter's Fp8A8ActivationFold leaves
            // both operands one-byte E4M3 and the per-tensor activation scale
            // in the node's `a_scale` attribute. The mma is the 8-bit
            // m16n8k32 fp32 form; both B layouts are staged ([K][N] is the
            // exported weight, [N][K] the raw checkpoint one).
            dt = cuda::GemmDType::kE4M3xE4M3;
            f8x8 = true;
        } else if (ak == core::ElemKind::kFloat8E5M2 &&
                   bk == core::ElemKind::kFloat8E5M2 &&
                   ck == core::ElemKind::kFloat16) {
            dt = cuda::GemmDType::kE5M2xE5M2;
            f8x8 = true;
        } else if ((ak == core::ElemKind::kFloat16 ||
                    ak == core::ElemKind::kBFloat16) &&
                   (ck == core::ElemKind::kFloat16 ||
                    ck == core::ElemKind::kBFloat16) &&
                   ak == ck) {
            // Quantized weight only: an A and output of the SAME 16-bit type
            // (fp16 or bf16), the weight a code to dequantize. A byte weight
            // carries a per-column scale; a 4-bit weight carries either the
            // NVFP4 two-level table or one fp32 scale per (K group, column).
            // The bf16 build of every arm exists (the kernel templates the
            // activation/output element type); `act_bf16` selects it below.
            switch (bk) {
            case core::ElemKind::kInt8: dt = cuda::GemmDType::kS8; byte = true; break;
            case core::ElemKind::kFloat8E4M3FN: dt = cuda::GemmDType::kE4M3; byte = true; break;
            case core::ElemKind::kFloat8E5M2: dt = cuda::GemmDType::kE5M2; byte = true; break;
            case core::ElemKind::kFloat4E2M1: dt = cuda::GemmDType::kNvfp4; nvfp4 = true; break;
            case core::ElemKind::kInt4: dt = cuda::GemmDType::kInt4; nib_grp = true; break;
            case core::ElemKind::kUint4: dt = cuda::GemmDType::kUint4; nib_grp = true; break;
            case core::ElemKind::kNF4: dt = cuda::GemmDType::kNf4; nib_grp = true; break;
            default: break;
            }
        }
        // The byte contract needs exactly [A, B, scale] (scale_index names the
        // scale slot, 2 with no column bias); the 16-bit dense pair is exactly
        // [A, B]. Neither takes a folded epilogue. B is row-major [K, N] except
        // for the dense 16-bit transB=1 arm below, which reads the checkpoint's
        // [N, K] weight in place. Counts are against n_ops, so a --w8a8 node's
        // trailing fp16 A does not read as a fourth operand.
        const bool fp8row_scale_ok =
            fp8_row && scale_index < inputs.size() && inputs[scale_index] != nullptr &&
            inputs[scale_index]->elem_kind() == core::ElemKind::kFloat32;
        const bool byte_ok =
            byte && !col_bias_ && n_ops == 3 && fp8row_scale_ok &&
            (!fp8_row || ((n % 64) == 0 && (k % 32) == 0 &&
                cuda::gemm_f8x8_bf16_available(m_dev_.get())));
        const bool dense_ok = dense16 && n_ops == 2;
        // A Transpose folded into this MatMul leaves B as the checkpoint's
        // [N, K], which the dense 16-bit kernel also reads -- its shared tile
        // becomes [BN][BK] and the B fragment drops ldmatrix's .trans. The
        // quantized arms have no such staging, so transB stays a decline there.
        const bool tb_ok = transB_ && dense_ok;
        // NVFP4 needs all four operands: [A, B_nibble, block_scale, global_scale]
        // with the block table an e4m3 byte per (16-K block, column) and the
        // global scale a single fp32. The kernel dequantizes nibbles with both
        // scales in the B stage, so it never reaches the epilogue.
        const bool nvfp4_ok =
            nvfp4 && !col_bias_ && n_ops == 4 && group_size == 16 &&
            inputs[2] != nullptr && inputs[3] != nullptr &&
            inputs[2]->elem_kind() == core::ElemKind::kFloat8E4M3FN &&
            inputs[3]->elem_kind() == core::ElemKind::kFloat32;
        // int4/uint4/nf4 are the byte contract at half the bits: [A, B_nibble,
        // scale(n_groups*N)] -- an fp32 table, one per (K group, column). The
        // kernel folds the group scale into the dequant, so a group must divide
        // one BK=32 stage (group % 32 == 0); the op already derived group_size
        // from the table, and the Vulkan path takes the same table.
        const bool nib_ok =
            nib_grp && !col_bias_ && n_ops == 3 && group_size > 0 &&
            (group_size % 32) == 0 && (k % group_size) == 0 &&
            scale_index < inputs.size() && inputs[scale_index] != nullptr &&
            inputs[scale_index]->elem_kind() == core::ElemKind::kFloat32;
        // int8 x int8 needs the same [A_int8, B_int8, scale(N)] shape as the
        // byte arm plus the fold's a_scale attribute (an attribute that is
        // absent means no fold ran, which would leave the activation
        // un-dequantized -- decline). B must be the checkpoint's [N, K]:
        // transB is not optional here, it is the operand contract. A 16-byte
        // chunk of an [N][K] int8 weight is exactly one (n, k-half) slot of
        // the shared B plane, so staging is a cp.async with no transpose; the
        // [K][N] form would need a shared->shared byte transpose (measured 2x
        // the cost), so it is refused rather than silently misread -- the
        // kernel addresses B as B[n*K + k], and a [K][N] weight would return
        // a wrong answer with no error. Its measured win is the small-grid
        // band: the byte arm needs split-K below ~96 blocks and pays for it,
        // while this kernel's int8 mma wins 2-2.9x there; at a full grid the
        // two tie or the byte arm is slightly ahead.
        //
        // Opt-in on VKOP_CUDA_W8A8, the same flag the a_index == 3 population
        // needs. This arm takes the prefill rounds of an int8 node on devices
        // where cm2/dp4a are offered (Ada), and those rounds already have a
        // measured winner -- the shipped tile or coopvec_w8a8. Enabling this by
        // default would move them unmeasured, so the flag gates it until each
        // configuration is compared on-device.
        // SM count for the split-K occupancy budgets: the driver-reported
        // shaderSMCount (VK_NV_shader_sm_builtins -- 48 on b3, 92 on L20),
        // falling back to b3's 48 when the property is absent.
        const int cuda_sm = [](const VulkanDevice *dev) {
            if (dev != nullptr) {
                const uint32_t n = dev->device_traits().sm_count;
                if (n > 0) return static_cast<int>(n);
            }
            return 48;
        }(m_dev_.get());
        const long s8x8_blocks = (long)(n / 128) * (long)((rows + 127) / 128);
        const bool s8x8_ok =
            s8x8 && transB_ && !col_bias_ && s8x8_arity_ok && has_a_scale_ &&
            s8x8_blocks < 2L * cuda_sm && w8a8_enabled &&
            scale_index < inputs.size() && inputs[scale_index] != nullptr &&
            inputs[scale_index]->elem_kind() == core::ElemKind::kFloat32;
        // fp8 x fp8: the same [A, B, scale] operand set as the byte arm, with
        // the activation scale from the converter's `a_scale` attribute
        // (absent means no fold ran, which would leave A un-dequantized --
        // decline). Both B layouts are served; there is no block-count cap and
        // no W8A8 opt-in because an fp8 A has no other CUDA consumer, and the
        // Vulkan kCoopmatFp8 route remains the fallback when this declines.
        // VKOP_CUDA_FP8X8=0 keeps the Vulkan kCoopmatFp8 route for A/B runs
        // (default on; the arm is the same mma class as the Vulkan sea of
        // 16x16x32 tiles with a 128x128 cp.async pipeline and split-K).
        static const bool f8x8_enabled = [] {
            const char *e = std::getenv("VKOP_CUDA_FP8X8");
            return !(e && std::atoi(e) == 0);
        }();
        const bool f8x8_ok =
            f8x8 && f8x8_enabled && !col_bias_ && n_ops == 3 && has_a_scale_ &&
            scale_index < inputs.size() && inputs[scale_index] != nullptr &&
            inputs[scale_index]->elem_kind() == core::ElemKind::kFloat32;
        // Ada (native-mma16) small-shape floors. The profile row opens the
        // CUDA bridge from 9 rows (core/KernelSelect.cpp) because dense bf16
        // and most quantized arms win 1.2-8x there, but a few Vulkan routes
        // keep a measured band at small M on Ada:
        //   * dense fp16 (transB=0) loses to cm2 on small K*N: cm2's fixed
        //     cost is ~2x lower than cp.async's launch + epilogue. b3 sweep
        //     2026-12-24 (bench_matmul, gpu-med, 239 points at M=9..127):
        //     forced CUDA wins 161 / loses 78; the clauses below block 70
        //     losses and 2 wins (1024x4096 m32/m64, 0.90-0.96x), keeping 159
        //     wins and only 8 ties/1-3% losses.
        //   * dense fp16 transB=1 loses to coopvec_vmm in its m%32==0 band
        //     (the shared-matrix VMM beats cp.async up to ~1.8x on small
        //     squares and up to 1.7x on N=7168-8192 at K>=4096; 105 points:
        //     79 wins / 26 losses; blocked 22 losses / 2 wins); the floor is
        //     gated on the coopvec module actually being live, so a device or
        //     VKOP_NO_COOPVEC run without it keeps the CUDA bridge.
        //   * int4 bf16 (act_bf16) loses to bf16_w4_coop while K < 1024 on
        //     narrow N (the KHR bf16 W4 kernel skips CUDA's staging cost; 182
        //     points: 134 wins / 48 losses; blocked 46 losses / 2 wins, every
        //     K>=1024 shape measured wins). Gated on bf16_w4_coop being live
        //     so a build without that module still takes CUDA.
        //   * nf4 bf16 (act_bf16): the CUDA bf16 nibble arm packs each NF4
        //     codebook value through bf16 in the dequant stage, and bf16's
        //     7-bit fraction cannot hold most codebook entries exactly
        //     (-0.28444138 -> -0.28515625), so the K=5376 sum drifts 0.25% on
        //     that code (-1536 vs -1528). That is accepted by the 8e-3
        //     tolerance of Bf16ActivationTest and is already what the M>=128
        //     band does, but the exact bench_matmul probe flags it; keep the
        //     newly opened 9..127 band on the shipped tiled route so the band
        //     stays probe-clean. int4/uint4/byte integer codes are exact.
        // Only the newly opened rows 9..127 band is gated, only on the
        // native-mma16 class (ppu-mma16 shares the class but keeps
        // cuda_min_rows 0, so rows >= min_rows is false for it), and never
        // when VKOP_CUDA_MIN_ROWS overrides the floor or for the m=6..8
        // wide-N entry (rows < min_rows).
        const bool small_rows_band =
            env_min_rows < 0 && rows >= min_rows && rows < 128 &&
            prof.device_class == core::DeviceClass::kNativeMma16;
        const bool dense_fp16_floor =
            small_rows_band && dense16 && dt == cuda::GemmDType::kF16 &&
            !transB_ &&
            ((k <= 896 && n <= 2048) ||
             (k <= 1024 && (n <= 1024 || (rows < 127 && n < 10240))) ||
             (k <= 1280 && n <= 1280) ||
             (k == 1536 && n >= 8960 && rows <= 32) ||
             (k <= 1536 && n <= 1280 && rows >= 96));
        const bool transb_fp16_floor =
            small_rows_band && dense16 && dt == cuda::GemmDType::kF16 &&
            transB_ && batch == 1 && rows >= core::kCoopvecLXSize &&
            rows <= 16384 && (rows % core::kCoopvecLXSize) == 0 &&
            (n % core::kCoopvecMBlk) == 0 && k >= 2 * core::kCoopvecKBlk &&
            (k % core::kCoopvecKBlk) == 0 &&
            ((k <= 1024 &&
              (rows <= 32 || (rows <= 64 && n <= 2048) ||
               (rows <= 64 && k <= 768 && n <= 4096) || n <= 1024)) ||
             (k <= 1536 && rows <= 32 && n <= 1024) ||
             (k >= 4096 && rows <= 64 && n >= 7168 && n <= 8192)) &&
            m_dev_ != nullptr && !core::matmul_knobs().coopvec_disabled &&
            m_dev_->device_traits().coopvec_fp16 &&
            coopvec_vmm_pipeline(core::kCoopvecMBlk) != nullptr;
        const bool bf16_w4_coop_ready = [&] {
            if (m_dev_ == nullptr || coop_env_off() ||
                !m_dev_->is_support_cooperate_matrix()) {
                return false;
            }
            const auto &caps = m_dev_->shader_caps();
            if (!caps.shader_bfloat16.enabled ||
                !caps.shader_bfloat16_coopmat.enabled ||
                !caps.vulkan_memory_model.enabled ||
                m_dev_->device_traits().subgroup_size != 32 ||
                !m_dev_->supports_coopmat_bf16_tile(16, 16, 16) ||
                bf16_w4_coop_state_ < 0) {
                return false;
            }
            return bf16_w4_coop_pipeline_ != nullptr ||
                   archive_has_spv("buffer_matmul_bf16_w4_coop");
        }();
        const bool i4_bf16_floor =
            small_rows_band && act_bf16 && dt == cuda::GemmDType::kInt4 &&
            !transB_ && batch == 1 && group_size == 64 && n >= 8 &&
            (n % 8) == 0 && (k % 64) == 0 && k < 1024 &&
            (n <= 1024 || (rows <= 64 && n <= 2048) ||
             (rows <= 16 && n <= 4096)) &&
            bf16_w4_coop_ready;
        // nf4 + bf16 activation: the CUDA arm's dequant packs each codebook
        // entry through bf16 before the MMA, a one-ulp drift the exact
        // bench probe rejects (int4/uint4/byte codes are integers and stay
        // exact). Keep only the newly opened band on the tiled route.
        const bool nf4_bf16_floor =
            small_rows_band && act_bf16 && dt == cuda::GemmDType::kNf4 &&
            !transB_ && batch == 1;
        // A SwiGLU-folded 4-bit MatMul ([A_bf16, W_int4, group_scale] with the
        // gate/up octets in B) has its own nibble entry whose epilogue applies
        // silu(g)*u and writes the folded [M, N/2] output; every other swiglu
        // node still has no CUDA epilogue and declines to the Vulkan route.
        // VKOP_CUDA_SWIGLU=0 keeps the Vulkan swiglu route for A/B runs.
        static const bool swiglu_cuda_enabled = [] {
            const char *e = std::getenv("VKOP_CUDA_SWIGLU");
            return !(e && std::atoi(e) == 0);
        }();
        const bool swiglu_ok =
            (swiglu_ && swiglu_cuda_enabled && nib_ok &&
             dt == cuda::GemmDType::kInt4 && act_bf16 && !transB_ &&
             cuda::gemm_swiglu_available(m_dev_.get(), dt, act_bf16)) ||
            (swiglu_ && swiglu_cuda_enabled && fp8_row && byte_ok &&
             cuda::gemm_f8x8_bf16_available(m_dev_.get()));
        if ((!byte_ok && !dense_ok && !nvfp4_ok && !nib_ok && !s8x8_ok &&
             !f8x8_ok) ||
            (weight_4bit && !nvfp4 && !nib_grp) ||
            (transB_ && !tb_ok && !s8x8_ok && !f8x8_ok) || rank_b != 2 ||
            epi_bias_ || down_act_ || attn_softmax_ || col_bias_ ||
            (swiglu_ && !swiglu_ok) || gelu_ || batch < 1 ||
            (rows < min_rows && !f8x8_ok && !fp8_row &&
             !(dense_wide_entry && dense16)) ||
            dense_fp16_floor || transb_fp16_floor || i4_bf16_floor ||
            nf4_bf16_floor || !supported) {
            // VKOP_CUDA_DIAG=1 names the gate that declined -- a decline is
            // otherwise silent and looks identical to the route never being
            // reached (the shape/feature gates above are numerous).
            if (cuda_diag)
                fprintf(stderr,
                        "[cuda] decline w4=%d wb=%d bf16=%d tB=%d rb=%d epi=%d "
                        "da=%d sm=%d cb=%d sw=%d nin=%zu b=%d rows=%d/%d "
                        "fn=%d,%d,%d g=%d sup=%d ai=%d\n",
                        (int)weight_4bit, (int)weight_byte, (int)act_bf16,
                        (int)transB_, rank_b, (int)epi_bias_, (int)down_act_,
                        (int)attn_softmax_, (int)col_bias_, (int)swiglu_,
                        inputs.size(), batch, rows, min_rows,
                        (int)ck, (int)ak, (int)bk, group_size, (int)supported,
                        a_index);
            return false;
        }
        // Split-K choice: the wave-cost model in CudaBridge.hpp
        // (gemm_f16_split_k / gemm_f8x8_split_k), fitted on b3 against a full
        // ks sweep (see its comment for the model and the measured table) and
        // budgeted by the device's SM count (2 CTAs/SM -> 96 slots on b3, 184
        // on L20; the fp8 64x64 [N][K] walk uses 3 CTAs/SM). It replaces the
        // old "fill the grid to 96 blocks" loop, which picked ks=8 for
        // 256x4096x4096 and left 512/640-row shapes (blocks1=128/160, just
        // over the floor) on ks=1 at ~1.2-1.5x cuBLAS.
        // VKOP_CUDA_FULL_GRID overrides the dense arm's slots for A/B runs
        // (kept under the old name).
        static const int sk_slots_env = [] {
            const char *e = std::getenv("VKOP_CUDA_FULL_GRID");
            return e ? std::atoi(e) : 0;
        }();
        const long blocks1 = (long)(n / 128) *
                             (long)((rows + 127) / 128);
        int ks = 1;
        // int8 x int8 almost never splits K: measured on b3, ks=2/4/8 lose to
        // ks=1 at every shape but 128x2048 (0.030 vs 0.034), and its whole win
        // is the small-grid band -- the byte arm already uses split-K there.
        // Keep the one shape that gained (an M tail stays ks=1 for this arm:
        // unmeasured, and the one-shape rule was fitted without one).
        // The sm_90a wgmma route (dense 16-bit) accepts shapes the cp.async
        // tile cannot (any M, N%8, K%8) and is chosen before the split-K plan;
        // when it will run the cp.async eligibility check is irrelevant. Small
        // M shapes take the transposed small-M tile, which has its own split-K
        // schedule (gemm_wgmma_small_ks: 1/4/8) accumulating into a bridge-
        // owned CUDA fp32 plane; larger shapes use the main tiles (ks == 1).
        const bool wgmma_ok =
            dense16 && !col_bias_ && !swiglu_ && n_ops == 2 &&
            cuda::gemm_wgmma_eligible(rows, n, k) &&
            cuda::wgmma_available(m_dev_.get());
        const bool wgmma_small_ok =
            wgmma_ok && cuda::gemm_wgmma_small(rows, n, k);
        const bool m_tail = (rows % 128) != 0;
        if (wgmma_small_ok) {
            ks = cuda::gemm_wgmma_small_ks(rows, n, k);
        } else if (wgmma_ok) {
            // ks stays 1: the main wgmma tiles have no split-K.
        } else if (s8x8_ok && !m_tail && blocks1 == 2 && (k / 128) % 2 == 0) ks = 2;
        // fp8 x fp8 runs the 4-warp 128x64 kernel at 2 CTAs/SM and has its own
        // wave-cost fit (T uses N/64 tiles and both arms' BK=64 K tile);
        // the f16 model is fitted for the 128x128 dense bytes.
        else if (f8x8_ok || fp8_row)
            ks = cuda::gemm_f8x8_split_k(rows, n, k, fp8_row ? false : transB_,
                                         cuda_sm);
        else if (!s8x8_ok)
            ks = cuda::gemm_f16_split_k(rows, n, k, sk_slots_env, cuda_sm);
        if (!wgmma_ok &&
            !cuda::gemm_f16_eligible(rows, n, k, ks,
                                     (f8x8_ok || fp8_row) ? 64 : 128))
            return false;

        cuda::GemmF16 g;
        g.M = rows;
        g.N = n;
        g.K = k;
        g.ks = ks;
        g.dtype = dt;
        // A bf16 activation on a QUANTIZED-WEIGHT arm picks that arm's bf16
        // build (its A and output are bf16, the weight a code). The dense
        // 16-bit pair already carries the type in `dtype` (kBF16), so the flag
        // is meaningless there and stays false.
        g.act_bf16 = act_bf16 && !dense16 && !s8x8 && !f8x8 && !fp8_row;
        g.swiglu = swiglu_ok;
        g.fp8_row = fp8_row;
        // B is the checkpoint's [N, K]. The dense 16-bit pair reads it through
        // the kernel's [N][K] staging walk (trans_b); int8 x int8 needs the
        // same layout and always takes it, so its handle is picked by the dtype
        // and trans_b stays false (gemm_handle diverts kS8xS8 first). fp8 x
        // fp8 has both walks and passes transB_ through.
        g.trans_b = fp8_row ? false : (tb_ok || (f8x8_ok && transB_));
        // int8 x int8's and fp8 x fp8's per-tensor activation scale (the
        // fold's a_scale). It rides the launch by value; the other dtypes
        // leave it at 1.0.
        if (s8x8 || f8x8) g.a_scale = a_scale_;
        // fp8row448: a_scale stays 1.0; the row scales ride in row_scale.
        // The scale table's K group: 16 for NVFP4's e4m3 blocks, the weight's
        // group for int4/uint4/nf4 (the kernel walks [K/group][N]).
        if (nvfp4) g.group = 16;
        else if (nib_grp) g.group = group_size;
        // L2-aware workgroup swizzle. The kernel's default row-major launch
        // makes one wavefront of CTAs span many N tiles over few M rows, so a
        // given B column block is touched by every M row and evicted long
        // before the next row arrives -- B is then re-read once per M tile, a
        // factor of the grid's M extent. Remapping a concurrent band onto a
        // compact rectangle keeps that B block hot across the M rows.
        //
        // On by default for the weight-bearing dtypes (dense 16-bit and the
        // byte weights). Measured on b3 / RTX 4000 Ada (cp.async GEMM, warm,
        // interleaved, GPU lock held), ms at band 0 vs band 16:
        //     fp16  K2048 N151936 M1024   15.83 -> 12.37   1.28x  lm_head-like
        //     fp16  K4096 N16384  M1024    3.50 ->  2.61   1.34x
        //     fp16  K4096 N12288  M512     1.29 ->  0.96   1.35x
        //     fp16  K4096 N4096   M4096    2.51 ->  2.51   1.00x  B resident
        //     fp16  K4096 N2048   M32768   9.70 ->  9.69   1.00x  A-heavy
        //     fp16  K2048 N4096   M128     0.115 -> 0.118  0.97x
        //     bf16  (same three as above)         1.28-1.34x / 1.00x
        //     int8  K2048 N151936 M1024   15.15 -> 14.33   1.06x  (3 runs each)
        //     int8  K4096 N16384  M1024    3.18 ->  3.09   1.03x
        //     int8  K4096 N4096   M4096    2.96 ->  2.99   0.99x
        //     nvfp4 K4096 N16384  M1024    3.99 ->  3.89   1.03x
        // No shape measured worse than ~3%, so this is not gated on the working
        // set. An earlier version keyed it on B not fitting L2, but that made
        // the loss come from the narrow band it picked: band 2 is the only
        // width that loses on square grids, 4 and up tie there.
        //
        // 16 matches vk_cooperative_matrix_perf's default (--swizzle=16).
        // VKOP_CUDA_L2SWIZ overrides (0 = off, for A/B runs).
        {
            static const int swiz_env = [] {
                const char *e = std::getenv("VKOP_CUDA_L2SWIZ");
                return e ? std::atoi(e) : -1;
            }();
            if (swiz_env >= 0) {
                g.l2swiz = swiz_env;
            } else {
                // Every kernel this bridge dispatches has the swizzle compiled
                // in, and every dtype measured neutral-or-better.
                g.l2swiz = 16;
            }
        }
        // objs_[0..2] = output, A, B, bound at the call site (same as the
        // Metal route reads them). objs_[1] holds inputs[a_index], which is
        // the operand this route declined or accepted on, so the two agree.
        auto a = as_vk_buffer(objs_[1]);
        auto b = as_vk_buffer(objs_[2]);
        auto c = as_vk_buffer(objs_[0]);
        if (!a || !b || !c) return false;
        // The kernel takes device addresses, so both operands and the output
        // must be BDA-capable (vkop makes device buffers addressable whenever
        // the device enabled BDA, which is the same condition these routes
        // already lean on). A missing address throws, so probe support first.
        if (!m_dev_->is_support_buffer_device_address()) return false;
        g.a = a->getDeviceAddress();
        g.b = b->getDeviceAddress();
        g.c = c->getDeviceAddress();
        if (!g.a || !g.b || !g.c) return false;

        if (byte || s8x8 || f8x8) {
            // The per-output-column dequant scale (fp32[N]), which int8 x int8
            // also takes (it multiplies the rest in the epilogue). objs_ holds
            // [output, A, B] at this point and the scale is not yet bound, so
            // bind it exactly as try_metal4 does (append to objs_, take the
            // buffer just added) -- same convention, same slot order.
            dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[scale_index], /*is_output=*/false);
            });
            auto sc = as_vk_buffer(objs_.back());
            if (!sc) return false;
            g.scale = sc->getDeviceAddress();
            if (!g.scale) return false;
            if (fp8_row) g.scale_buf = sc;
        } else if (nvfp4) {
            // NVFP4's two scale levels: the [K/16][N] e4m3 block table in the
            // B-scale slot and the one fp32 global factor. Same binds as
            // try_metal4's nvfp4 arm (inputs[2] and inputs[3]).
            const auto bind = [&](size_t i) {
                dispatch_by_dtype(inputs[i]->dtype(), [&](auto dummy) {
                    using T = decltype(dummy);
                    bind_ssbo<T>(inputs[i], /*is_output=*/false);
                });
                return as_vk_buffer(objs_.back());
            };
            auto blk = bind(2);
            if (!blk) return false;
            g.scale = blk->getDeviceAddress();
            if (!g.scale) return false;
            auto gsc = bind(3);
            if (!gsc) return false;
            g.gscale = gsc->getDeviceAddress();
            if (!g.gscale) return false;
        } else if (nib_grp) {
            // int4/uint4/nf4: one fp32 scale per (K group, column) at the
            // appended-scale slot. g.group (the K group) was set above so the
            // kernel walks [K/group][N]; gscale stays 0 (no per-tensor factor).
            dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[scale_index], /*is_output=*/false);
            });
            auto sc = as_vk_buffer(objs_.back());
            if (!sc) return false;
            g.scale = sc->getDeviceAddress();
            if (!g.scale) return false;
        }

        if (ks > 1 && !wgmma_small_ok) {
            // Fused split-K (single launch): `ws` starts with one uint32
            // counter per output tile, ceil(M/128)*(N/128) words, which each
            // split's epilogue bumps and its last split resets to 0, so a
            // buffer zeroed once at allocation stays valid across every later
            // launch and replay. The quantized arms (byte weight, nibble /
            // NVFP4, int8xint8) append a fp32 [M][N] accumulation plane after
            // the counters, because their split partials are large and cancel
            // (fp16 read-add lost 2-10% relative error there); the dense
            // 16-bit arm accumulates in fp16 like cuBLAS's own split-K SASS.
            // See gemm_f16_ws_bytes in CudaBridge.hpp. Must be DEVICE-LOCAL
            // (the kernel spins on acquire loads of the counters). Grow-only
            // across rounds; only a new allocation needs a synchronous zero.
            // (The small-M wgmma split-K keeps its accumulation plane on the
            // CUDA side, so it needs no Vulkan workspace.)
            const bool quantized = !dense16;
            // fp8row448's kernel is always the 128x64 tile (static_assert in
            // gemm_f8x8_row_body), so its workspace uses tile_m=128 even on
            // shapes where the fp16-output fp8 arm picks 64x64.
            const size_t ws_bytes = cuda::gemm_f16_ws_bytes(
                rows, n, ks, quantized, (f8x8_ok || fp8_row) ? 64 : 128,
                fp8_row ? 128
                        : (f8x8_ok && cuda::gemm_f8x8_use64(rows, n, k) ? 64
                                                                        : 128));
            if (!cuda_ws_ || cuda_ws_bytes_ < ws_bytes) {
                cuda_ws_ = std::make_shared<VulkanBuffer>(
                    m_dev_, ws_bytes, STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (!cuda_ws_) return false;
                // Zero the whole workspace once: every counter of any later
                // shape that fits this buffer is inside the filled prefix, and
                // the plane is overwritten by split 0 anyway. `m_cmd_` is still
                // being recorded and cannot be submitted here, so borrow the
                // pool and wait.
                VulkanCommandBuffer zero_cmd(m_cmd_->getCommandPool());
                zero_cmd.begin();
                cuda_ws_->fillBuffer(zero_cmd.get(), 0, ws_bytes);
                zero_cmd.end();
                zero_cmd.submit(m_dev_->getComputeQueue());
                zero_cmd.wait();
                cuda_ws_bytes_ = ws_bytes;
                set_did_host_work_last_round(true);
            }
            if (!cuda_ws_) return false;
            g.ws = cuda_ws_->getDeviceAddress();
            if (!g.ws) return false;
        }

        VulkanDevice *dev = m_dev_.get();
        VkCommandBuffer cmd = m_cmd_->get();
        // Last-resort fallback: run the same kernel on a real libcuda context.
        // Bit-exact and the same speed as NVX (warm 4096^3: 8.8 vs 9.3 ms over
        // cudaMalloc; the dmabuf import is free). It exists for a real CUDA
        // stream -- full smem and tcgen05 reachable -- so it is off unless
        // VKOP_CUDA_FALLBACK is set. Only the dense 16-bit, ks==1 shape it
        // supports.
        // tcgen05 (Blackwell SM100/101) first: same libcuda context as the
        // fallback but a 4x tile and ~3.4x the throughput, and only for dense
        // fp16 with a [N][K] B and exact 256/256/64 tiles. cuda::gemm_tcgen05
        // does the hardware check itself (compute capability from libcuda, the
        // SASS blob, the opt-in) and declines cleanly to the arms below.
        // Ordering matters: the two share a context and both would claim a
        // dense16 transB=1 shape, so the faster one has to be asked first --
        // otherwise setting both opt-ins silently runs the cp.async kernel.
        // Both ride the foreign-queue hook: async via external timeline
        // semaphores when interop is available, host-waits otherwise. Either
        // way the op records nothing into the Vulkan segment (the work is
        // entirely on the CUDA stream), so the segment is not replayable.
        bool via_tcgen05 = false;
        if (ks == 1 && dense16 && g.trans_b &&
            cuda::gemm_tcgen05_eligible(rows, n, k)) {
            g.a_buf = a;
            g.b_buf = b;
            g.c_buf = c;
            via_tcgen05 = cuda::gemm_tcgen05(dev, g);
            g.a_buf = g.b_buf = g.c_buf = nullptr;
        }
        // sm_90a TMA+wgmma (Hopper) next: dense 16-bit, either B layout, any M,
        // N/K multiples of 8. Main tiles are ks==1; the small-M transposed tile
        // takes its own split-K (ks 1..8, accumulated in the bridge's CUDA
        // fp32 plane). It runs on the same libcuda context and handoff as
        // tcgen05 and covers the small-M and large-M shapes at cuBLAS-level
        // throughput (the cp.async kernel is ~2x slower on H20).
        bool via_wgmma = false;
        if (!via_tcgen05 && wgmma_ok) {
            g.a_buf = a;
            g.b_buf = b;
            g.c_buf = c;
            via_wgmma = cuda::gemm_wgmma(dev, g);
            g.a_buf = g.b_buf = g.c_buf = nullptr;
            // The shape passed gemm_wgmma_eligible but not necessarily the
            // cp.async tile's stricter N%128/K%32: if the wgmma launch declined
            // (e.g. module load or map encode failure) do not fall through to
            // a kernel that cannot address it -- let the caller pick Vulkan.
            if (!via_wgmma && !cuda::gemm_f16_eligible(rows, n, k, 1, 128))
                return false;
            if (!via_wgmma && wgmma_small_ok) {
                // Small-M split-K had no Vulkan workspace; drop to ks == 1
                // for the cp.async route (which also has no small-M tile).
                ks = 1;
                g.ks = 1;
            }
        }
        bool via_fallback = false;
        bool via_fp8row = false;
        if (!via_tcgen05 && !via_wgmma && fp8_row) {
            // --matmul-quant fp8row448: row-quantize the bf16 activation to
            // E4M3 on the bridge stream, then run the fp8 x fp8 bf16-output
            // kernel (with the swiglu epilogue when folded). Grow-only shared
            // scratch: every MatMul op runs inside the same foreign-queue
            // segment ordering, so one pair of buffers covers all of them
            // (52 blocks x 4 projections would otherwise waste GBs).
            struct Shared {
                std::weak_ptr<VulkanBuffer> afp8, rsc;
                size_t a_cap = 0, r_cap = 0;
            };
            static Shared shared;
            const size_t a_bytes = (size_t)rows * (size_t)k;
            const size_t r_bytes = (size_t)rows * sizeof(float);
            auto alloc = [&](size_t n) {
                return std::make_shared<VulkanBuffer>(
                    m_dev_, n, STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            };
            if (shared.a_cap < a_bytes || shared.afp8.expired()) {
                cuda_a_fp8_ = alloc(a_bytes);
                shared.afp8 = cuda_a_fp8_;
                shared.a_cap = a_bytes;
                cuda_a_fp8_bytes_ = a_bytes;
            } else {
                cuda_a_fp8_ = shared.afp8.lock();
            }
            if (shared.r_cap < r_bytes || shared.rsc.expired()) {
                cuda_row_scale_ = alloc(r_bytes);
                shared.rsc = cuda_row_scale_;
                shared.r_cap = r_bytes;
                cuda_row_scale_bytes_ = r_bytes;
            } else {
                cuda_row_scale_ = shared.rsc.lock();
            }
            if (!cuda_a_fp8_ || !cuda_row_scale_) {
                throw std::runtime_error(
                    "vkop: MatMul fp8row448 scratch allocation failed");
            }
            g.a_fp8 = cuda_a_fp8_->getDeviceAddress();
            g.row_scale = cuda_row_scale_->getDeviceAddress();
            if (!g.a_fp8 || !g.row_scale) {
                throw std::runtime_error(
                    "vkop: MatMul fp8row448 scratch is not BDA-addressable");
            }
            g.a_buf = a;
            g.b_buf = b;
            g.c_buf = c;
            g.a_fp8_buf = cuda_a_fp8_;
            g.row_scale_buf = cuda_row_scale_;
            if (ks > 1) g.ws_buf = cuda_ws_;
            via_fp8row = cuda::gemm_f8x8_bf16_fallback(dev, g, cmd);
            g.a_buf = g.b_buf = g.c_buf = nullptr;
            g.scale_buf = nullptr;
            g.a_fp8_buf = nullptr;
            g.row_scale_buf = nullptr;
            g.ws_buf = nullptr;
            if (!via_fp8row) {
                throw std::runtime_error(
                    "vkop: MatMul " + get_name() +
                    " fp8row448 fallback launch failed");
            }
        }
        if (!via_tcgen05 && !via_wgmma && !fp8_row && ks == 1 && dense16 &&
            cuda::fallback_available(dev)) {
            g.a_buf = a;
            g.b_buf = b;
            g.c_buf = c;
            via_fallback = cuda::gemm_f16_fallback(dev, g, cmd, /*stages=*/2);
            g.a_buf = g.b_buf = g.c_buf = nullptr;
        }
        if (!via_fallback && !via_tcgen05 && !via_wgmma && !via_fp8row) {
            cuda::gemm_f16(dev, g, cmd);
            // The kernel reads A/B and writes C through raw BDA inside the op's
            // own recording, so the surrounding dispatches see it as one more
            // pass.
            m_cmd_->fullMemoryBarrier();
        } else {
            set_did_host_work_last_round(true);
        }
        const char *base =
            dt == cuda::GemmDType::kBF16    ? "cuda_bf16"
            : dt == cuda::GemmDType::kS8    ? "cuda_s8"
            : dt == cuda::GemmDType::kE4M3  ? "cuda_e4m3"
            : dt == cuda::GemmDType::kE5M2  ? "cuda_e5m2"
            : dt == cuda::GemmDType::kNvfp4 ? "cuda_nvfp4"
            : dt == cuda::GemmDType::kInt4  ? "cuda_int4"
            : dt == cuda::GemmDType::kUint4 ? "cuda_uint4"
            : dt == cuda::GemmDType::kNf4   ? "cuda_nf4"
            : dt == cuda::GemmDType::kS8xS8 ? "cuda_s8x8"
            : dt == cuda::GemmDType::kE4M3xE4M3 ? "cuda_e4m3x8"
            : dt == cuda::GemmDType::kE5M2xE5M2 ? "cuda_e5m2x8"
                                            : "cuda_f16";
        // The [N][K] arm is named, not folded into cuda_f16: it is the same
        // arithmetic down a different staging walk, so a benchmark or a diag
        // run has to be able to tell which one a node took. It composes with
        // the split-K suffix (`cuda_f16_tb_sk`), which it does take: the
        // [N][K] walk and the small-grid K split are independent knobs.
        char tag[32];
        if (via_tcgen05)
            snprintf(tag, sizeof(tag), "%s_tc", base);
        else if (via_wgmma)
            snprintf(tag, sizeof(tag), wgmma_small_ok ? "%s_wgs" : "%s_wg",
                     base);
        else if (via_fp8row)
            snprintf(tag, sizeof(tag), "%s_bf16_sw%s", base,
                     ks > 1 ? "_sk" : "");
        else if (via_fallback)
            snprintf(tag, sizeof(tag), "%s_fb", base);
        else if (g.swiglu)
            snprintf(tag, sizeof(tag), "%s_sw%s", base,
                     ks > 1 ? "_sk" : "");
        else if (tb_ok || (f8x8 && transB_))
            snprintf(tag, sizeof(tag), ks > 1 ? "%s_tb_sk" : "%s_tb", base);
        else
            snprintf(tag, sizeof(tag), ks > 1 ? "%s_sk" : "%s", base);
        set_route(tag, batch, m, n, k, 1);
        return true;
    }

    // ---- Metal 3 SIMT GEMV (core/Metal3Bridge) ----------------------------
    // Decode-sized MatMul on any Metal 3 Mac. Capability tiers:
    //   * Metal 4 bridge supported (Apple Silicon + macOS 26 SDK/runtime):
    //     prefill (rows >= 256) takes try_metal4; decode stays on Vulkan
    //     unless VKOP_METAL3=1 opts in (not yet measured on that class).
    //   * Metal 3 only (Intel Macs with AMD / Intel GPUs, older macOS):
    //     decode (rows <= 8) takes this route; prefill keeps Vulkan (same
    //     SIMT ALU ceiling, measured ahead of Metal's GEMM there).
    //   * No Metal support: Vulkan everywhere.
    bool try_metal3(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
                    const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                    bool weight_int8, bool weight_fp8, size_t scale_index,
                    int rank_b, int rep, int batch, int m, int n, int k,
                    int a_index) {
        static const int mode = [] {
            const char *e = std::getenv("VKOP_METAL3");
            return e ? std::atoi(e) : -1;
        }();
        if (mode == 0 || !VulkanCommandBuffer::foreign_queue_hook) return false;
        const int rows = batch * m;
        if (!metal3::gemv_shape_ok(rows, n, k, swiglu_)) return false;
        if (transB_ || rank_b != 2 || rep != 1 || col_bias_ || epi_bias_ ||
            attn_softmax_ || down_act_ || gelu_ || hadamard_) {
            return false;
        }
        const core::ElemKind ak = inputs[a_index]->elem_kind();
        const core::ElemKind bk = inputs[1]->elem_kind();
        const core::ElemKind ck = outputs[0]->elem_kind();
        const bool a_half = ak == core::ElemKind::kFloat16 &&
                            ck == core::ElemKind::kFloat16 && fp16_ == 1;
        const bool a_bf16 = ak == core::ElemKind::kBFloat16 &&
                            ck == core::ElemKind::kBFloat16 && fp16_ == 2;
        if (!(a_half || a_bf16)) return false;
        int fmt = -1; // 0 dense 16-bit, 1 int8, 2 fp8 e4m3fn, 3 fp8 e5m2
        if ((a_half && bk == core::ElemKind::kFloat16) ||
            (a_bf16 && bk == core::ElemKind::kBFloat16)) {
            fmt = 0;
        } else if (weight_int8) {
            fmt = 1;
        } else if (weight_fp8) {
            fmt = bk == core::ElemKind::kFloat8E4M3FN ? 2
                  : bk == core::ElemKind::kFloat8E5M2   ? 3
                                                        : -1;
        }
        if (fmt < 0) return false;
        if (fmt == 0) {
            if (inputs.size() != 2) return false;
        } else if (inputs.size() != 3 || scale_index != 2 ||
                   inputs[scale_index]->elem_kind() !=
                       core::ElemKind::kFloat32) {
            return false;
        }
        // Auto policy: on Metal 4-capable devices keep decode on Vulkan unless
        // explicitly opted in.
        if (mode < 0 && metal4::supported(m_dev_.get())) return false;
        if (!metal3::supported(m_dev_.get())) return false;
        // The kernels do 8-byte (dense) / 4-byte (byte) vector loads on B and
        // 2-byte scalar A/C access: refuse a view whose base offsets break
        // those alignments rather than faulting in the kernel.
        // objs_[0..2] = output, A, B (bound above, same order try_metal4 uses).
        auto vc_buf = as_vk_buffer(objs_[0]);
        auto va_buf = as_vk_buffer(objs_[1]);
        auto vb_buf = as_vk_buffer(objs_[2]);
        if (!va_buf || !vb_buf || !vc_buf) return false;
        if ((va_buf->abs_offset() % 8) != 0 ||
            (vb_buf->abs_offset() % 8) != 0 ||
            (vc_buf->abs_offset() % 8) != 0) {
            return false;
        }
        metal3::Gemv g;
        g.a = va_buf;
        g.b = vb_buf;
        g.c = vc_buf;
        g.M = rows;
        g.N = n;
        g.K = k;
        g.fmt = fmt;
        g.bf16 = a_bf16;
        g.swiglu = swiglu_;
        if (fmt != 0) {
            dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[scale_index], /*is_output=*/false);
            });
            g.s = as_vk_buffer(objs_.back());
            if (!g.s || (g.s->abs_offset() % 4) != 0) return false;
        }
        VulkanDevice *dev = m_dev_.get();
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done,
                uint64_t *done_val) {
                metal3::gemv(dev, g, after, after_val, done, done_val);
            });
        // Encoded on the host every round: never replay a segment that assumes
        // it is in the Vulkan recording (same contract as try_metal4).
        set_did_host_work_last_round(true);
        set_route("metal3", batch, m, n, k, 1);
        return true;
    }

    bool try_metal4(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
                    const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                    bool /*weight_int4*/, bool /*weight_int8*/, size_t scale_index,
                    int rank_b, int rep, int batch, int m, int n, int k,
                    int group_size) {
        static const int min_rows = [] {
            const char *e = std::getenv("VKOP_METAL4_MIN_ROWS");
            return e ? std::atoi(e) : 256;
        }();
        const int rows = batch * m;
        // Activation / output: bf16 (fp16_ 2) or fp16 (fp16_ 1), A and C the
        // same 16-bit type.
        const core::ElemKind out_kind = outputs[0]->elem_kind();
        const bool half16 = out_kind == core::ElemKind::kFloat16;
        if (!(half16 || out_kind == core::ElemKind::kBFloat16) ||
            fp16_ != (half16 ? 1 : 2) || inputs[0]->elem_kind() != out_kind) {
            return false;
        }
        // Weight formats: 4-bit (int4 / uint4 / nf4 / nvfp4) with a group
        // table, one byte (int8 / fp8) with a column scale, or a dense [K, N]
        // of the activation's own type.
        const core::ElemKind bk = inputs[1]->elem_kind();
        int fmt = -1;
        bool w4 = false, w8 = false;
        switch (bk) {
        case core::ElemKind::kInt4: w4 = true; fmt = 0; break;
        case core::ElemKind::kUint4: w4 = true; fmt = 1; break;
        case core::ElemKind::kNF4: w4 = true; fmt = 2; break;
        case core::ElemKind::kFloat4E2M1: w4 = true; fmt = 3; break;
        case core::ElemKind::kInt8: w8 = true; fmt = 0; break;
        case core::ElemKind::kFloat8E4M3FN: w8 = true; fmt = 1; break;
        case core::ElemKind::kFloat8E5M2: w8 = true; fmt = 2; break;
        default: break;
        }
        const bool nvfp4 = w4 && fmt == 3;
        const size_t want_scale = col_bias_ ? 3u : 2u;
        const size_t want_inputs = nvfp4 ? 4u : want_scale + 1;
        const bool dense = !w4 && !w8 && !col_bias_ && inputs.size() == 2 &&
                           bk == out_kind;
        if (!VulkanCommandBuffer::foreign_queue_hook || !(w4 || w8 || dense) ||
            transB_ || rank_b != 2 || rep != 1 || epi_bias_ || down_act_ ||
            attn_softmax_ || gelu_ || rows < min_rows ||
            (!dense && (scale_index != want_scale ||
                        inputs.size() != want_inputs ||
                        (nvfp4 && col_bias_))) ||
            (w4 && !metal4::gemm_w4_eligible(rows, n, k, group_size)) ||
            (w8 && !metal4::gemm_w8_eligible(rows, n, k)) ||
            (dense && !metal4::gemm_dense_eligible(rows, n, k)) ||
            !metal4::supported(m_dev_.get())) {
            return false;
        }
        metal4::GemmW4 g;
        g.M = rows;
        g.N = n;
        g.K = k;
        g.swiglu = swiglu_;
        g.half = half16;
        if (dense) {
            g.dense = true;
        } else {
            // objs_[0..2] = output, A, B (bound above); then the scale, the
            // column bias, NVFP4's global factor.
            const auto bind = [&](size_t i) {
                dispatch_by_dtype(inputs[i]->dtype(), [&](auto dummy) {
                    using T = decltype(dummy);
                    bind_ssbo<T>(inputs[i], /*is_output=*/false);
                });
                return as_vk_buffer(objs_.back());
            };
            g.s = bind(scale_index);
            if (col_bias_) {
                g.bias = bind(2);
                if (!g.bias) return false;
            }
            if (nvfp4) {
                g.gscale = bind(3);
                if (!g.gscale) return false;
            }
            if (!g.s) return false;
            g.w8 = w8;
            g.fmt = fmt;
            g.group = group_size;
        }
        g.c = as_vk_buffer(objs_[0]);
        g.a = as_vk_buffer(objs_[1]);
        g.b = as_vk_buffer(objs_[2]);
        if (!g.a || !g.b || !g.c) return false;
        VulkanDevice *dev = m_dev_.get();
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done,
                uint64_t *done_val) {
                metal4::gemm_w4(dev, g, after, after_val, done, done_val);
            });
        // The GEMM is encoded on the host every round: never replay a segment
        // that assumes it is in the Vulkan recording.
        set_did_host_work_last_round(true);
        set_route("metal4", batch, m, n, k, 1);
        return true;
    }

    // ---- K-major affine low-bit weights (kq2 / kq3 / kq4) ----------------
    // Inputs [A, W, scale_min] or, under col_bias, [A, W, bias, scale_min]:
    // W the K-major payload (logical dims [K, N], see core::ElemKind::kKq2),
    // scale_min fp16 [N, K / group, 2]. shaders/buffer/matmul_lowbit.comp is
    // the kernel; the Metal 4 tensor-op GEMM takes prefill-sized row counts.
    // SwiGLU is the kernel's own epilogue (silu(g) * u over the fold's
    // g0..g3 u0..u3 octets); the column bias (and swiglu under it) runs
    // through the shared scratch + pack pass.
    struct alignas(16) LowbitPC {
        int rows;
        int N;
        int K;
        int group;
        int act;    // 0 fp32, 1 fp16, 2 bf16 (A and C)
        int swiglu; // 1: write silu(g) * u, [rows, N / 2]
    };

    void execute_lowbit(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) {
        const core::ElemKind bk = inputs[1]->elem_kind();
        const int bits = bk == core::ElemKind::kKq2   ? 2
                         : bk == core::ElemKind::kKq3 ? 3
                                                      : 4;
        const std::string what =
            "vkop: MatMul " + name_ + " (kq" + std::to_string(bits) + " weight)";
        const size_t scale_index = col_bias_ ? 3u : 2u;
        if (inputs.size() != scale_index + 1 || !inputs[scale_index]) {
            throw std::runtime_error(what + ": expected [A, W, " +
                                     (col_bias_ ? "bias, " : "") +
                                     "scale_min] inputs, got " +
                                     std::to_string(inputs.size()));
        }
        if (transB_ || down_act_ || epi_bias_ || attn_softmax_ ||
            hadamard_ != 0) {
            throw std::runtime_error(
                what + ": transB / down_act / epi_bias / attn_softmax / "
                       "hadamard are not supported on this format");
        }
        const core::ElemKind ak = inputs[0]->elem_kind();
        const int act = ak == core::ElemKind::kFloat32    ? 0
                        : ak == core::ElemKind::kFloat16  ? 1
                        : ak == core::ElemKind::kBFloat16 ? 2
                                                          : -1;
        if (act < 0 || outputs[0]->elem_kind() != ak) {
            throw std::runtime_error(what + ": A and the output must share one "
                                            "of fp32 / fp16 / bf16");
        }
        if ((swiglu_ || col_bias_) && act == 0) {
            throw std::runtime_error(what + ": swiglu / col_bias need a 16-bit "
                                            "activation");
        }
        const auto shape_a = inputs[0]->dims();
        const auto shape_b = inputs[1]->dims();
        if (shape_b.size() != 2 || shape_a.empty()) {
            throw std::runtime_error(what + ": W must be a 2-D [K, N] weight");
        }
        const int k = static_cast<int>(shape_b[0]);
        const int n = static_cast<int>(shape_b[1]);
        if (static_cast<int>(shape_a.back()) != k) {
            throw std::runtime_error(what + ": A's last dim " +
                                     std::to_string(shape_a.back()) +
                                     " is not K = " + std::to_string(k));
        }
        if (k % 32 != 0 || n % 8 != 0) {
            throw std::runtime_error(what + ": needs K % 32 == 0 and N % 8 == 0, "
                                            "got K=" + std::to_string(k) +
                                     " N=" + std::to_string(n));
        }
        int rows = 1;
        for (size_t i = 0; i + 1 < shape_a.size(); ++i) {
            rows *= static_cast<int>(shape_a[i]);
        }
        const size_t entries =
            inputs[scale_index]->size() / (2 * sizeof(uint16_t));
        if (inputs[scale_index]->elem_kind() != core::ElemKind::kFloat16 ||
            entries == 0 || entries % static_cast<size_t>(n) != 0) {
            throw std::runtime_error(what + ": scale_min must be fp16 [N, K/group, 2]");
        }
        const int n_groups = static_cast<int>(entries / n);
        if (k % n_groups != 0 || (k / n_groups) % 32 != 0) {
            throw std::runtime_error(what + ": group " +
                                     std::to_string(k / std::max(n_groups, 1)) +
                                     " must divide K and be a multiple of 32");
        }
        const int group = k / n_groups;

        std::vector<int> out_shape(shape_a.begin(), shape_a.end());
        out_shape.back() = swiglu_ ? n / 2 : n;
        size_t total = 1;
        for (int d : out_shape) total *= static_cast<size_t>(d);
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->size() == 0) {
                output->resize(out_shape);
            } else if (static_cast<size_t>(output->num_elements()) == total) {
                output->reshape_view(out_shape);
            } else {
                output->resize(out_shape);
            }
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[0], /*is_output=*/false);
        });
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[1], /*is_output=*/false);
        });
        dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[scale_index], /*is_output=*/false);
        });

        if (try_metal4_lowbit(inputs, outputs, bits, rows, n, k, group)) {
            return;
        }

        swiglu_pack_ = false;
        swiglu_bias_ = nullptr;
        swiglu_gelu_ = gelu_;
        // SwiGLU alone is applied in the kernel's store; only a column bias
        // (which must be added before the activation) takes the pack pass.
        const bool kernel_swiglu = swiglu_ && !col_bias_;
        if (col_bias_) {
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(rows) * n * sizeof(uint16_t);
            if (!swiglu_scratch_ || swiglu_scratch_bytes_ < bytes) {
                swiglu_scratch_ = std::make_shared<VulkanBuffer>(
                    m_dev_, bytes, STORAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                swiglu_scratch_bytes_ = bytes;
            }
            swiglu_out_ = objs_[0];
            objs_[0] = swiglu_scratch_;
            swiglu_pack_ = true;
            swiglu_rows_ = rows;
            swiglu_nup_ = swiglu_ ? n / 2 : n;
            if (col_bias_) {
                swiglu_bias_ = core::as_tensor<float>(inputs[2])
                                   ->as_storage_buffer(m_dev_, nullptr);
            }
        }

        // Prefill-sized row counts on Vulkan (any device: no Metal 4, or
        // VKOP_METAL4=0): a tiled GEMM. Cooperative-matrix first (KHR 16x16
        // or Apple's 8x8 via MoltenVK), then the SIMT tile. Each returns
        // false when the device / shape / build cannot take it, leaving the
        // GEMV below. objs_ is [C (or the col_bias scratch), A, W, scale].
        if (try_lowbit_coop(bits, rows, n, k, group, act, kernel_swiglu) ||
            try_lowbit_tiled(bits, rows, n, k, group, act, kernel_swiglu)) {
            return;
        }

        // One row per workgroup for decode (and short verify batches: the
        // weight then comes from cache), four for anything longer -- except
        // on Apple GPUs through MoltenVK, where the RM = 4 build runs ~2x
        // slower than RM = 1 at EVERY row count, weight streamed or cached
        // (Qwen3-4B kq3 shapes, benchmark/lowbit_tile_probe incl. FLUSH;
        // e2e prefill with Metal 4 / coop / tile off: 12 rows 41 vs 73 ms,
        // 31 rows 90 vs 165, 68 rows 172 vs 332). Other devices keep the
        // unmeasured 5-row switch. VKOP_LOWBIT_GEMV_R4_MIN_ROWS overrides.
        static const int env_r4 = [] {
            const char *e = std::getenv("VKOP_LOWBIT_GEMV_R4_MIN_ROWS");
            return (e != nullptr && *e) ? std::atoi(e) : 0;
        }();
        const int r4_min_rows =
            env_r4 > 0 ? env_r4
                       : (core::device_supports_apple_coop8(m_dev_->device_traits())
                              ? INT32_MAX
                              : 5);
        const int rm = rows < r4_min_rows ? 1 : 4;
        VulkanPipeline *pipe = lowbit_pipeline(bits, rm);
        lowbit_pc_ = {rows, n, k, group, act, kernel_swiglu ? 1 : 0};
        set_route(rm == 1 ? (kernel_swiglu ? "lowbit_swiglu" : "lowbit")
                          : (kernel_swiglu ? "lowbit_r4_swiglu" : "lowbit_r4"),
                  1, rows, n, k, 1);
        VkDescriptorSet ds = lowbit_ds_[bits - 2][rm == 1 ? 0 : 1][m_id_];
        fillDescriptorWrites(ds);
        pipe->updateDescriptorSets(ds_writes_);
        m_cmd_->bind(*pipe, ds);
        m_cmd_->push_constants(*pipe, sizeof(LowbitPC), &lowbit_pc_);
        dispatch_and_record(UP_DIV(n, 32), UP_DIV(rows, rm), 1, &lowbit_pc_,
                            sizeof(LowbitPC));
    }

    // Cooperative-matrix kq GEMM (shaders/buffer/matmul_lowbit_coop.comp):
    // the B stage decodes whole 32-k blocks per column into fp16 shared
    // memory (w = s * (q - z)), 64x64 tiles, fp32 accumulators, SwiGLU and
    // fp16 / bf16 stores in its epilogue. Two builds of the one source:
    //   coop16: KHR 16x16x16 fp16 -> fp32, only on a device that LISTS that
    //           shape (VKOP_NO_COOP=1 skips it) with a 32-wide subgroup (or
    //           one it can pin to 32);
    //   coop8:  Apple's 8x8x8 simdgroup matrix through MoltenVK (off-spec,
    //           gated like coop8_pipeline on core::device_supports_apple_coop8).
    // VKOP_LOWBIT_COOP=0 disables both; VKOP_LOWBIT_COOP_MIN_ROWS is the row
    // floor (below it the GEMV wins). fp16 / bf16 activations only. A
    // rejected pipeline marks that build unavailable and falls through.
    // objs_ = [C (or the col_bias scratch), A, W, scale].
    int lowbit_coop_flavor() {
        if (lowbit_coop_flavor_ >= 0) return lowbit_coop_flavor_;
        lowbit_coop_flavor_ = 0;
        const core::DeviceTraits &tr = m_dev_->device_traits();
        if (!coop_env_off() && m_dev_->supports_coopmat_fp16_tile(16, 16, 16)) {
            if (tr.subgroup_size == 32) {
                lowbit_coop_flavor_ = 16;
                lowbit_coop_sgsize_ = 0;
            } else if (m_dev_->getMinSubgroupSize() != 0 &&
                       m_dev_->getMinSubgroupSize() <= 32 &&
                       m_dev_->getMaxSubgroupSize() >= 32) {
                lowbit_coop_flavor_ = 16;
                lowbit_coop_sgsize_ = 32;
            }
        }
        if (lowbit_coop_flavor_ == 0 && core::device_supports_apple_coop8(tr)) {
            lowbit_coop_flavor_ = 8;
            lowbit_coop_sgsize_ = 0;
        }
        return lowbit_coop_flavor_;
    }

    // Split-K slice count S for the kq GEMMs (matmul_lowbit_coop.comp /
    // matmul_lowbit_tile.comp headers, pc.mode 1 / 2): S = target / grid
    // (grid = the BM x 64 tiles of the output) rounded DOWN, clamped to
    // [1, 8] and to >= 8 K blocks (256 k) per slice, then rounded so every
    // slice is non-empty. `target` is the workgroup count the route wants
    // in flight (measured per tile on M5 Max, see the callers); Vulkan has
    // no portable core count, so other devices take it unmeasured.
    // env_s > 0 pins S (VKOP_LOWBIT_*_KSPLIT). Returns S; *kspan = 32-k
    // blocks per slice.
    static int lowbit_ksplit(int rows, int n, int k, int bm, int target,
                             int env_s, int *kspan) {
        const int nk = k / 32;
        const int grid = UP_DIV(n, 64) * UP_DIV(rows, bm);
        int s = env_s > 0 ? env_s : std::min({target / grid, 8, nk / 8});
        s = std::max(1, std::min(s, nk));
        *kspan = UP_DIV(nk, s);
        return UP_DIV(nk, *kspan);
    }

    // Policy (M5 Max / MoltenVK, coop8, Qwen3-4B kq3 shapes K x N = 2560 x
    // 6144, 2560 x 19456 swiglu, 4096 x 2560, 9728 x 2560;
    // benchmark/lowbit_tile_probe, us per GEMM at M = 8 / 32 / 64 / 128):
    //   - rows <= 32: the 32 x 64 tile (_m32 build, SG_M = 1), target 1024
    //     workgroups: S = 8 / 8 / 3 / 8 / 8 by shape. 32 rows: 126 / 358 /
    //     89 / 184 us vs the 64 x 64 unsplit 229 / 651 / 271 / 629 (1.8-3.4x);
    //   - rows > 32: 64 x 64, target 320: S = 8 for N = 2560 (64 rows:
    //     148 / 327 vs 274 / 634 unsplit), 3 for N = 6144, 1 from N =
    //     19456 or 128 rows on (within 3% of the best S there);
    //   - row floor 12 (VKOP_LOWBIT_COOP_MIN_ROWS): flat ~90-330 us per GEMM
    //     below 32 rows, the RM = 1 GEMV is linear in rows and crosses it
    //     between 10 and 13 rows on all four shapes (8 rows: GEMV 65-284 us
    //     vs 89-321; 16 rows: 109-554 vs 89-327).
    // VKOP_LOWBIT_COOP_KSPLIT=S pins S (1 = never split),
    // VKOP_LOWBIT_COOP_M32=0 keeps the 64-row tile.
    // A kq GEMM knob, read on every record (not latched in a static): the
    // tests flip them per case, and this runs at record time only.
    static int lowbit_env(const char *name, int def) {
        const char *e = std::getenv(name);
        return (e != nullptr && *e) ? std::atoi(e) : def;
    }

    bool try_lowbit_coop(int bits, int rows, int n, int k, int group, int act,
                         bool swiglu) {
        // Shape gates first, then the row floor, then the tuning knobs: a
        // decode GEMV (rows below the floor) reads two env vars, not four.
        if ((act != 1 && act != 2) || k % 32 != 0 || n % 8 != 0 ||
            group % 32 != 0) {
            return false;
        }
        const bool env_on = lowbit_env("VKOP_LOWBIT_COOP", 1) != 0;
        const int min_rows = lowbit_env("VKOP_LOWBIT_COOP_MIN_ROWS", 12);
        if (!env_on || rows < min_rows) {
            return false;
        }
        const int env_s = lowbit_env("VKOP_LOWBIT_COOP_KSPLIT", 0);
        const bool env_m32 = lowbit_env("VKOP_LOWBIT_COOP_M32", 1) != 0;
        const int flavor = lowbit_coop_flavor();
        if (flavor == 0) return false;
        const int bf = act == 2 ? 1 : 0;
        // Build variants: 0 = the unsuffixed key (original 24-byte push
        // constants, direct dispatch only), 1 = _ks (64 x 64, split-K
        // ABI), 2 = _m32 (32 x 64, split-K ABI). A model converted before
        // the split keys lacks 1 / 2: fall back to 0 with S = 1, so the
        // host never sends mode 1 / 2 to a shader that cannot read it.
        const std::string base = std::string("buffer_matmul_lowbit_coop") +
                                 (flavor == 16 ? "16" : "8") + "_kq" +
                                 std::to_string(bits) + (bf ? "_bf16" : "");
        static const char *const kSuffix[3] = {"", "_ks", "_m32"};
        VulkanPipeline *pipe = nullptr;
        int var = env_m32 && rows <= 32 ? 2 : 1;
        for (; var >= 0 && pipe == nullptr; --var) {
            if (var == 2 && !(env_m32 && rows <= 32)) continue;
            pipe = lowbit_variant_pipeline(
                lowbit_coop_pipe_[bits - 2][bf][var],
                lowbit_coop_state_[bits - 2][bf][var],
                lowbit_coop_ds_[bits - 2][bf][var],
                lowbit_coop_red_ds_[bits - 2][bf][var], base + kSuffix[var],
                lowbit_coop_sgsize_, var == 0);
            if (pipe != nullptr) break;
        }
        if (pipe == nullptr) return false;
        const int m32 = var == 2 ? 1 : 0;
        const int bm = m32 ? 32 : 64;
        const int nt = m32 ? 64 : 128; // SG_M x SG_N subgroups of 32
        int kspan = 0;
        const int nsplit =
            var == 0 ? 1
                     : lowbit_ksplit(rows, n, k, bm, m32 ? 1024 : 320, env_s,
                                     &kspan);
        char tag[48];
        std::snprintf(tag, sizeof(tag), "lowbit_coop%d%s%s%s", flavor,
                      m32 ? "_m32" : "", nsplit > 1 ? "_ks" : "",
                      swiglu ? "_swiglu" : "");
        set_route(tag, 1, rows, n, k, nsplit);
        VkDescriptorSet ds = lowbit_coop_ds_[bits - 2][bf][var][m_id_];
        if (nsplit == 1) {
            lowbit_coop_pc_ = {rows, n, k, group, act, swiglu ? 1 : 0, 0, 0, 1, 0};
            fillDescriptorWrites(ds);
            pipe->updateDescriptorSets(ds_writes_);
            m_cmd_->bind(*pipe, ds);
            m_cmd_->push_constants(*pipe, sizeof(LowbitSplitPC), &lowbit_coop_pc_);
            dispatch_and_record(UP_DIV(n, 64), UP_DIV(rows, bm), 1,
                                &lowbit_coop_pc_, sizeof(LowbitSplitPC));
            return true;
        }
        lowbit_coop_pc_ = {rows, n, k, group, act, swiglu ? 1 : 0, 1, kspan,
                           nsplit, 0};
        lowbit_coop_red_pc_ = lowbit_coop_pc_;
        lowbit_coop_red_pc_.mode = 2;
        record_lowbit_split(
            *pipe, ds, lowbit_coop_red_ds_[bits - 2][bf][var][m_id_],
            &lowbit_coop_pc_, &lowbit_coop_red_pc_, sizeof(LowbitSplitPC),
            UP_DIV(n, 64), UP_DIV(rows, bm), nsplit, UP_DIV(n / 8, nt), rows);
        return true;
    }

    // Build (once) the pipeline of one kq GEMM key: nullptr when the key is
    // missing from the archive or the driver rejects it (state -1, not
    // retried). `loud`: say so on stderr (the last-resort build of a route).
    VulkanPipeline *lowbit_variant_pipeline(
        std::unique_ptr<VulkanPipeline> &pipe, int &state,
        VkDescriptorSet (&ds)[vkop::kInflight],
        VkDescriptorSet (&rds)[vkop::kInflight], const std::string &key,
        uint32_t sgsize, bool loud) {
        if (state < 0) return nullptr;
        if (pipe) return pipe.get();
        try {
            // VKOP_LOWBIT_SPLIT_KEYS=0 makes the split-K keys look absent
            // (read per build, so a test can flip it): the path a model
            // converted before them takes.
            const char *sk = std::getenv("VKOP_LOWBIT_SPLIT_KEYS");
            const bool split_key = key.size() > 3 &&
                                   (key.compare(key.size() - 3, 3, "_ks") == 0 ||
                                    key.compare(key.size() - 4, 4, "_m32") == 0);
            if (split_key && sk != nullptr && std::atoi(sk) == 0) {
                throw std::runtime_error("hidden by VKOP_LOWBIT_SPLIT_KEYS=0");
            }
            auto spv = resolve_spv(key.c_str());
            const bool use_uab =
                update_after_bind_ &&
                m_dev_->is_support_descriptor_update_after_bind();
            pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>(4, DESCRIPTOR_TYPE_STORAGE),
                sizeof(LowbitSplitPC), spv.first, static_cast<int>(spv.second),
                use_uab, sgsize, nullptr);
            for (auto &d : ds) d = pipe->allocDescriptorSets();
            for (auto &d : rds) d = pipe->allocDescriptorSets();
        } catch (const std::exception &e) {
            if (loud) {
                std::fprintf(stderr,
                             "[vkop] %s unavailable (%s); keeping the kq GEMV\n",
                             key.c_str(), e.what());
            }
            pipe.reset();
            state = -1;
            return nullptr;
        }
        state = 1;
        return pipe.get();
    }

    // Split-K pair of the kq GEMMs: pass 1 (pc1, descriptor set `ds`) writes
    // S fp32 [rows, N] planes to the shared scratch, bound at binding 0
    // instead of C; pass 2 (the same pipeline, pc2 = mode 2, set `rds`:
    // binding 0 = C, binding 1 = the scratch) sums them in slice order and
    // stores. objs_ = [C, A, W, scale] on entry and on return.
    void record_lowbit_split(VulkanPipeline &pipe, VkDescriptorSet ds,
                             VkDescriptorSet rds, const void *pc1,
                             const void *pc2, size_t pc_bytes, int gx, int gy,
                             int nsplit, int rgx, int rows) {
        const int n = static_cast<const int *>(pc1)[1];
        const VkDeviceSize part_bytes = static_cast<VkDeviceSize>(nsplit) *
                                        static_cast<VkDeviceSize>(rows) *
                                        static_cast<VkDeviceSize>(n) * sizeof(float);
        lowbit_part_ = lowbit_split_scratch(m_dev_, part_bytes);
        const std::shared_ptr<VulkanResource> c_obj = objs_[0];
        const std::shared_ptr<VulkanResource> a_obj = objs_[1];
        // The scratch is shared by every kq MatMul on the device, and ops of
        // one graph level run without barriers between them: order this
        // split pass after everything recorded before it (the previous
        // user's reduce reads included).
        lowbit_part_->shaderWriteBarrier(m_cmd_->get());
        objs_[0] = lowbit_part_;
        fillDescriptorWrites(ds);
        pipe.updateDescriptorSets(ds_writes_);
        m_cmd_->bind(pipe, ds);
        m_cmd_->push_constants(pipe, pc_bytes, pc1);
        dispatch_and_record(gx, gy, nsplit, pc1, pc_bytes);
        lowbit_part_->shaderWriteBarrier(m_cmd_->get());
        objs_[0] = c_obj;
        objs_[1] = lowbit_part_;
        fillDescriptorWrites(rds);
        pipe.updateDescriptorSets(ds_writes_);
        m_cmd_->bind(pipe, rds);
        m_cmd_->push_constants(pipe, pc_bytes, pc2);
        dispatch_and_record(rgx, rows, 1, pc2, pc_bytes);
        objs_[1] = a_obj;
    }

    // One grow-only fp32 split-K scratch per device, shared by every kq
    // MatMul (try_lowbit_coop orders its use with a barrier). An op keeps
    // the buffer it recorded against alive (lowbit_part_), so growing
    // never frees a buffer a recorded command still names.
    static std::shared_ptr<VulkanBuffer> lowbit_split_scratch(
        std::shared_ptr<VulkanDevice> &dev, VkDeviceSize bytes) {
        static std::mutex mu;
        static std::unordered_map<VulkanDevice *, std::shared_ptr<VulkanBuffer>> bufs;
        std::lock_guard<std::mutex> lock(mu);
        auto &b = bufs[dev.get()];
        if (!b || b->getSize() < bytes) {
            b = std::make_shared<VulkanBuffer>(
                dev, std::max<VkDeviceSize>(bytes, 1u << 20), STORAGE,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        return b;
    }

    // Portable SIMT tiled kq GEMM (shaders/buffer/matmul_lowbit_tile.comp):
    // no cooperative matrix, no subgroup ops, <= 27 KB shared -- any Vulkan
    // device, any activation (fp32 / fp16 / bf16), the swiglu epilogue in
    // registers. Two builds per code width:
    //   _kq<b>      64x64 tile, 128 threads;
    //   _kq<b>_m32s 32x64 tile, two K slices (128 threads, 64 per slice);
    // both take the grid split-K pair (lowbit_ksplit, target 640
    // workgroups; record_lowbit_split).
    // Policy, measured on M5 Max / MoltenVK with Metal 4 and coopmat off
    // (benchmark/lowbit_tile_probe, Qwen3-4B kq3 shapes K x N = 2560 x 6144,
    // 2560 x 19456 swiglu, 4096 x 2560, 9728 x 2560):
    //   - rows <= 32: 32x64 two-slice tile; rows > 32: 64x64 (with split-K
    //     the 64x64 wins from 48 rows on every shape: 64 rows N = 2560
    //     235 / 539 us vs 279 / 622 for the 32x64);
    //   - split-K pays on N = 2560 (S = 8): 32 rows 155 / 308 us vs 246 /
    //     582 unsplit, 64 rows 235 / 539 vs 326 / 780 (the old 32x64
    //     pick); N >= 6144 stays within +-5% (S 1-6);
    //   - row floor 20 (both widths): the RM = 1 GEMV ties or wins up to
    //     16 rows on every shape (16 rows: 189 / 584 / 121 / 250 us vs
    //     198 / 584 / 151 / 298), the tile wins from 24 rows.
    // Other devices (NVIDIA / AMD / Intel natively, Apple without Metal 4)
    // take the same thresholds UNMEASURED: the kernel is portable, but the
    // 640-workgroup split target is ~16 per core of this 40-core GPU and a
    // device with more / wider cores may want another
    // (VKOP_LOWBIT_TILED_WG); VKOP_LOWBIT_TILED_MIN_ROWS overrides the row
    // floor, VKOP_LOWBIT_TILED=0 disables the route,
    // VKOP_LOWBIT_TILED_CFG=64|32 pins the tile, VKOP_LOWBIT_TILED_KSPLIT=S
    // pins the split (1 = never).
    bool try_lowbit_tiled(int bits, int rows, int n, int k, int group, int act,
                          bool swiglu) {
        if (act < 0 || act > 2 || k % 32 != 0 || n % 8 != 0 ||
            group % 32 != 0) {
            return false;
        }
        const bool env_on = lowbit_env("VKOP_LOWBIT_TILED", 1) != 0;
        const int env_min_rows = lowbit_env("VKOP_LOWBIT_TILED_MIN_ROWS", 0);
        const int min_rows = env_min_rows > 0 ? env_min_rows : 20;
        if (!env_on || rows < min_rows) {
            return false;
        }
        const int env_cfg = lowbit_env("VKOP_LOWBIT_TILED_CFG", 0);
        const int env_s = lowbit_env("VKOP_LOWBIT_TILED_KSPLIT", 0);
        const int target = std::max(1, lowbit_env("VKOP_LOWBIT_TILED_WG", 640));
        int cfg = rows > 32 ? 0 : 1;  // 0: 64x64, 1: m32s
        if (env_cfg == 64) cfg = 0;
        if (env_cfg == 32) cfg = 1;
        // ABI 1 = the _ks key (split-K push constants), 0 = the unsuffixed
        // key (original 24-byte block, direct dispatch only): a model
        // converted before the _ks keys falls back to 0 with S = 1.
        const std::string base = "buffer_matmul_lowbit_tile_kq" +
                                 std::to_string(bits) +
                                 (cfg == 0 ? "" : "_m32s");
        VulkanPipeline *pipe = nullptr;
        int abi = 1;
        for (; abi >= 0; --abi) {
            pipe = lowbit_variant_pipeline(
                lowbit_tile_pipe_[bits - 2][cfg][abi],
                lowbit_tile_state_[bits - 2][cfg][abi],
                lowbit_tile_ds_[bits - 2][cfg][abi],
                lowbit_tile_red_ds_[bits - 2][cfg][abi],
                base + (abi ? "_ks" : ""), 0, abi == 0);
            if (pipe != nullptr) break;
        }
        if (pipe == nullptr) return false;
        const int bm = cfg == 0 ? 64 : 32;
        int kspan = 0;
        const int nsplit =
            abi == 0 ? 1 : lowbit_ksplit(rows, n, k, bm, target, env_s, &kspan);
        char tag[48];
        std::snprintf(tag, sizeof(tag), "lowbit_tile%s%s%s",
                      cfg == 0 ? "" : "_m32s", nsplit > 1 ? "_ks" : "",
                      swiglu ? "_swiglu" : "");
        set_route(tag, 1, rows, n, k, nsplit);
        VkDescriptorSet ds = lowbit_tile_ds_[bits - 2][cfg][abi][m_id_];
        if (nsplit == 1) {
            lowbit_tile_pc_ = {rows, n, k, group, act, swiglu ? 1 : 0, 0, 0, 1, 0};
            fillDescriptorWrites(ds);
            pipe->updateDescriptorSets(ds_writes_);
            m_cmd_->bind(*pipe, ds);
            m_cmd_->push_constants(*pipe, sizeof(LowbitSplitPC), &lowbit_tile_pc_);
            dispatch_and_record(UP_DIV(n, 64), UP_DIV(rows, bm), 1,
                                &lowbit_tile_pc_, sizeof(LowbitSplitPC));
            return true;
        }
        lowbit_tile_pc_ = {rows, n, k, group, act, swiglu ? 1 : 0, 1, kspan,
                           nsplit, 0};
        lowbit_tile_red_pc_ = lowbit_tile_pc_;
        lowbit_tile_red_pc_.mode = 2;
        // Both builds are 128 threads: one per 8-column octet in the reduce.
        record_lowbit_split(
            *pipe, ds, lowbit_tile_red_ds_[bits - 2][cfg][abi][m_id_],
            &lowbit_tile_pc_, &lowbit_tile_red_pc_, sizeof(LowbitSplitPC),
            UP_DIV(n, 64), UP_DIV(rows, bm), nsplit, UP_DIV(n / 8, 128), rows);
        return true;
    }

    VulkanPipeline *lowbit_pipeline(int bits, int rm) {
        auto &pipe = lowbit_pipe_[bits - 2][rm == 1 ? 0 : 1];
        if (!pipe) {
            const std::string key = "buffer_matmul_lowbit_kq" +
                                    std::to_string(bits) +
                                    (rm == 1 ? "" : "_r4");
            auto spv = resolve_spv(key.c_str());
            const bool use_uab = update_after_bind_ &&
                                 m_dev_->is_support_descriptor_update_after_bind();
            pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>(4, DESCRIPTOR_TYPE_STORAGE),
                sizeof(LowbitPC), spv.first, static_cast<int>(spv.second),
                use_uab, 0, nullptr);
            for (auto &ds : lowbit_ds_[bits - 2][rm == 1 ? 0 : 1]) {
                ds = pipe->allocDescriptorSets();
            }
        }
        return pipe.get();
    }

    // Metal 4 tensor-op GEMM for a prefill-sized kq MatMul (see try_metal4):
    // the weight's K-major blocks are dequantized into the threadgroup B tile
    // (core/MetalBridge.mm, WMODE 3), SwiGLU and the column bias in its
    // epilogue, so no scratch + pack pass. objs_ = [C, A, W, scale_min] here.
    // Row floor VKOP_METAL4_KQ_MIN_ROWS (default 48): with split-K / short
    // tiles the tensor-op GEMM costs ~0.3 ms per Qwen3-4B kq3 layer up to 16
    // rows (benchmark/metal4_kq_probe.cpp), but each call splits the Vulkan
    // submit (~0.3 ms per hop, ~45 ms per prefill), so below ~48 rows the
    // split-K coop8 route wins on M5 Max (Qwen3-4B kq3 turns, Metal 4 vs
    // coop8: 12 rows 57 vs 40 ms, 31 rows 63 vs 46, 48 rows 62 vs 62,
    // 68 rows 76-90 vs 103). Every Metal 4 device is Apple, where coop8 runs.
    bool try_metal4_lowbit(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs, int bits,
        int rows, int n, int k, int group) {
        static const int min_rows = [] {
            const char *e = std::getenv("VKOP_METAL4_KQ_MIN_ROWS");
            return e ? std::atoi(e) : 48;
        }();
        const core::ElemKind ak = outputs[0]->elem_kind();
        const bool half16 = ak == core::ElemKind::kFloat16;
        if (!(half16 || ak == core::ElemKind::kBFloat16) ||
            inputs[0]->elem_kind() != ak || rows < min_rows || gelu_ ||
            !VulkanCommandBuffer::foreign_queue_hook || objs_.size() != 4 ||
            !metal4::gemm_kq_eligible(rows, n, k, group) ||
            !metal4::supported(m_dev_.get())) {
            return false;
        }
        metal4::GemmW4 g;
        g.M = rows;
        g.N = n;
        g.K = k;
        g.group = group;
        g.kq = bits;
        g.swiglu = swiglu_;
        g.half = half16;
        g.c = as_vk_buffer(objs_[0]);
        g.a = as_vk_buffer(objs_[1]);
        g.b = as_vk_buffer(objs_[2]);
        g.s = as_vk_buffer(objs_[3]);
        if (!g.a || !g.b || !g.c || !g.s) return false;
        if (col_bias_) {
            g.bias = core::as_tensor<float>(inputs[2])->as_storage_buffer(
                m_dev_, nullptr);
            if (!g.bias) return false;
        }
        VulkanDevice *dev = m_dev_.get();
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done,
                uint64_t *done_val) {
                metal4::gemm_w4(dev, g, after, after_val, done, done_val);
            });
        // Encoded on the host every round (see try_metal4).
        set_did_host_work_last_round(true);
        set_route("metal4_kq", 1, rows, n, k, 1);
        return true;
    }

    void submit_swiglu_pack() {
        if (!swiglu_pack_pipe_) {
            auto spv = resolve_spv("buffer_matmul_swiglu_pack");
            swiglu_pack_pipe_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{DESCRIPTOR_TYPE_STORAGE,
                                              DESCRIPTOR_TYPE_STORAGE,
                                              DESCRIPTOR_TYPE_STORAGE},
                sizeof(SwigluPackPC), spv.first,
                static_cast<int>(spv.second), false, 0, nullptr);
            for (auto &ds : swiglu_pack_ds_) {
                ds = swiglu_pack_pipe_->allocDescriptorSets();
            }
        }
        swiglu_scratch_->shaderWriteBarrier(m_cmd_->get());
        VkDescriptorSet ds = swiglu_pack_ds_[m_id_];
        VkWriteDescriptorSet w[3] = {};
        // binding 2: the column bias, or the scratch again (unread).
        const std::shared_ptr<VulkanResource> res[3] = {
            swiglu_out_, swiglu_scratch_,
            swiglu_bias_ ? std::static_pointer_cast<VulkanResource>(swiglu_bias_)
                         : std::static_pointer_cast<VulkanResource>(
                               swiglu_scratch_)};
        for (int i = 0; i < 3; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = static_cast<uint32_t>(i);
            w[i].descriptorCount = 1;
            w[i].descriptorType = DESCRIPTOR_TYPE_STORAGE;
            w[i].pBufferInfo = std::get<VkDescriptorBufferInfo *>(
                res[i]->getDescriptorInfo());
        }
        swiglu_pack_pipe_->updateDescriptorSets(w, 3);
        m_cmd_->bind(*swiglu_pack_pipe_, ds);
        // pad0 is the shader's bf16 flag: a bf16 activation's product (and
        // so the folded output) is bf16.
        // pad1: bit 0 = add the column bias, bit 1 = no SwiGLU (bias only),
        //       bit 2 = tanh GELU, bit 3 = erf GELU.
        uint32_t c0 = 0, c1 = 0;
        if (swiglu_gelu_ == 1) {
            c0 = float_bits(gelu_c0_ != 0.0f ? gelu_c0_ : 0.7978515625f);
            c1 = float_bits(gelu_c1_ != 0.0f ? gelu_c1_ : 0.044708251953125f);
        } else if (swiglu_gelu_ == 2) {
            c0 = float_bits(gelu_c0_ != 0.0f ? gelu_c0_ : 1.4140625f);
        }
        swiglu_pc_ = {swiglu_rows_, swiglu_nup_, fp16_ == 2 ? 1 : 0,
                      (swiglu_bias_ ? 1 : 0) | (swiglu_ ? 0 : 2) |
                          (swiglu_gelu_ == 1 ? 4 : 0) |
                          (swiglu_gelu_ == 2 ? 8 : 0),
                      static_cast<int>(c0), static_cast<int>(c1)};
        m_cmd_->push_constants(*swiglu_pack_pipe_, sizeof(SwigluPackPC),
                               &swiglu_pc_);
        const int groups = swiglu_rows_ * (swiglu_nup_ / 4);
        dispatch_and_record(UP_DIV(groups, 256), 1, 1, &swiglu_pc_,
                            sizeof(SwigluPackPC));
    }

    VulkanPipeline *coop8_pipeline() {
        if (coop8_state_ != 0 && coop8_nbind_ == objs_.size()) {
            return coop8_state_ > 0 ? coop8_pipeline_.get() : nullptr;
        }
        if (coop8_state_ < 0) {
            return nullptr;
        }
        static const bool env_on = [] {
            const char *e = std::getenv("VKOP_COOP8");
            return e == nullptr || std::atoi(e) != 0;
        }();
        coop8_state_ = -1;
        if (!env_on ||
            !core::device_supports_apple_coop8(m_dev_->device_traits())) {
            return nullptr;
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            // A bf16 activation (fp16_ == 2) runs the -DACT_BF16 build.
            spv = resolve_spv(fp16_ == 2 ? "buffer_matmul_coop8_bf16"
                                         : "buffer_matmul_coop8");
        } catch (const std::exception &) {
            return nullptr;
        }
        try {
            bool use_uab = update_after_bind_ &&
                           m_dev_->is_support_descriptor_update_after_bind();
            coop8_pipeline_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>(objs_.size(),
                                              DESCRIPTOR_TYPE_STORAGE),
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), use_uab, 0, nullptr);
            for (auto &ds : coop8_ds_) {
                ds = coop8_pipeline_->allocDescriptorSets();
            }
        } catch (const std::exception &e) {
            std::fprintf(stderr,
                         "[vkop] coop8 MatMul module rejected (%s); keeping "
                         "the SIMT tile\n",
                         e.what());
            coop8_pipeline_.reset();
            return nullptr;
        }
        coop8_nbind_ = objs_.size();
        coop8_state_ = 1;
        return coop8_pipeline_.get();
    }

    // layout and push constants as the wide path above).
    void dispatch_on(VulkanPipeline *pipe, VkDescriptorSet ds, int gx, int gy) {
        fillDescriptorWrites(ds);
        pipe->updateDescriptorSets(ds_writes_);
        m_cmd_->bind(*pipe, ds);
        m_cmd_->push_constants(*pipe, sizeof(matmul::GpuMatMulParam), &para_);
        // Recorded like every other dispatch. Dropping the recording here was
        // tried and is the wrong direction: the fingerprint is the only
        // host-side evidence of which kernel ran, so an unrecorded dispatch
        // makes a 512-lane recording compare equal to a 256-lane one and lets
        // the replay cache hand back the wrong command buffer.
        dispatch_and_record(gx, gy, 1, &para_);
    }

    // Fill descriptor-set writes from the current objs_ vector (one SSBO per
    // binding). Used by the fp16 cooperative-matrix dispatch path, which binds
    // its own pipeline (coop_pipeline_) instead of the base Operator::submit().
    void fillDescriptorWrites(VkDescriptorSet ds) {
        ds_writes_.resize(objs_.size());
        for (size_t i = 0; i < objs_.size(); ++i) {
            ds_writes_[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ds_writes_[i].dstSet = ds;
            ds_writes_[i].dstBinding = static_cast<uint32_t>(i);
            ds_writes_[i].dstArrayElement = 0;
            ds_writes_[i].descriptorCount = 1;
            ds_writes_[i].descriptorType = DESCRIPTOR_TYPE_STORAGE;
            switch (objs_[i]->getResourceType()) {
            case ResourceType::VK_BUFFER:
                ds_writes_[i].pBufferInfo = std::get<VkDescriptorBufferInfo *>(
                    objs_[i]->getDescriptorInfo());
                break;
            default:
                break;
            }
        }
    }

    std::unique_ptr<VulkanPipeline> bf16_w4_coop_pipeline_;
    VkDescriptorSet bf16_w4_coop_ds_[vkop::kInflight] = {};
    int bf16_w4_coop_state_ = 0;
    // Apple 8x8x8 coopmat GEMM (matmul_coop8.comp), built on first use. 0 =
    // not tried, 1 = built, -1 = unavailable (not MoltenVK, disabled, no
    // archive bytes, or the driver refused the pipeline).
    std::unique_ptr<VulkanPipeline> coop8_pipeline_;
    static uint32_t float_bits(float x) {
        uint32_t u;
        std::memcpy(&u, &x, sizeof(u));
        return u;
    }
    std::unique_ptr<VulkanPipeline> swiglu_pack_pipe_;
    // K-major low-bit route: [bits - 2][rm == 1 ? 0 : 1].
    std::unique_ptr<VulkanPipeline> lowbit_pipe_[3][2];
    VkDescriptorSet lowbit_ds_[3][2][vkop::kInflight] = {};
    LowbitPC lowbit_pc_{};
    // Cooperative-matrix kq GEMM (try_lowbit_coop): [bits - 2][bf16 act].
    // state 0 = not built yet, 1 = ready, -1 = rejected. flavor -1 = not
    // probed, 0 = none, 8 = Apple 8x8x8, 16 = KHR 16x16x16.
    // [bits - 2][bf16 act][variant: 0 base (24-byte PC), 1 _ks, 2 _m32].
    std::unique_ptr<VulkanPipeline> lowbit_coop_pipe_[3][2][3];
    VkDescriptorSet lowbit_coop_ds_[3][2][3][vkop::kInflight] = {};
    int lowbit_coop_state_[3][2][3] = {};
    int lowbit_coop_flavor_ = -1;
    uint32_t lowbit_coop_sgsize_ = 0;
    // LowbitPC + the split-K fields (matmul_lowbit_coop.comp's and
    // matmul_lowbit_tile.comp's pc; kspan counts 32-k blocks, which is the
    // coop build's K step while it is built with KB = 1).
    struct alignas(16) LowbitSplitPC {
        int rows, N, K, group, act, swiglu;
        int mode;   // 0 direct, 1 split-K partials, 2 split-K reduce
        int kspan;  // mode 1: K steps per slice
        int nsplit; // mode 2: slices to sum
        int pad0;
    };
    LowbitSplitPC lowbit_coop_pc_{};
    LowbitSplitPC lowbit_coop_red_pc_{};
    VkDescriptorSet lowbit_coop_red_ds_[3][2][3][vkop::kInflight] = {};
    // The split-K scratch this op last recorded against (kept alive).
    std::shared_ptr<VulkanBuffer> lowbit_part_;
    // SIMT tiled kq GEMM (try_lowbit_tiled): [bits - 2][0 = 64x64, 1 = m32s];
    // state 0 = not built yet, 1 = ready, -1 = unavailable.
    // [bits - 2][cfg][abi: 0 base (24-byte PC), 1 _ks].
    std::unique_ptr<VulkanPipeline> lowbit_tile_pipe_[3][2][2];
    VkDescriptorSet lowbit_tile_ds_[3][2][2][vkop::kInflight] = {};
    int lowbit_tile_state_[3][2][2] = {};
    LowbitSplitPC lowbit_tile_pc_{};
    LowbitSplitPC lowbit_tile_red_pc_{};
    VkDescriptorSet lowbit_tile_red_ds_[3][2][2][vkop::kInflight] = {};
    bool hadamard_unavailable_ = false;
    std::unique_ptr<VulkanPipeline> hadamard_pipe_;
    VkDescriptorSet hadamard_ds_[vkop::kInflight] = {nullptr};
    HadamardPC hadamard_pc_{};
    VkDescriptorSet swiglu_pack_ds_[vkop::kInflight] = {nullptr};
    SwigluPackPC swiglu_pc_{};
    VkDescriptorSet coop8_ds_[vkop::kInflight] = {nullptr};
    int coop8_state_ = 0;
    size_t coop8_nbind_ = 0;
    // Archive key of the primary fp16 coopmat pipeline (e.g.
    // "buffer_matmul_coop" or "buffer_matmul_coop16"). Populated by
    // build_coop_pipeline so VKOP_FORCE_SPVKEY can match it.
    const char *primary_coop_key_ = nullptr;
    // Additional fp16 coopmat probed variants beyond the default held by
    // coop_pipeline_. Each entry maps a (bm, bn) workgroup tile to a pipeline
    // + its descriptor sets; dispatch-time tile selection (from
    // MatmulPlan::bm/bn, set by KernelSelect's smart selector) picks among
    // them. ARL ships three: bm8bn64, bm32bn16, bm64bn8. Empty if the archive
    // lacks those keys or the driver rejected any of them.
    struct CoopAltVariant {
        VulkanPipeline *pipe = nullptr;
        VkDescriptorSet ds[vkop::kInflight] = {nullptr};
        int bm = 0;
        int bn = 0;
        bool writes_scratch = true;
        const char *key = nullptr;  // archive key (e.g. "buffer_matmul_coop16_16x8x16")
        std::unique_ptr<VulkanPipeline> bda_owner;
        VulkanPipeline *bda_pipe = nullptr;
        VkDescriptorSet bda_ds = VK_NULL_HANDLE;
    };
    std::vector<CoopAltVariant> coop_fp16_alts_;
    std::vector<std::unique_ptr<VulkanPipeline>> coop_fp16_alts_owner_;
    // Large 16x16x16 geometries, see coop_geo_pipeline. kCoopMinWaves and
    // kWideMinWaves are the workgroup counts below which a bigger footprint
    // loses more to the idle tail than it gains in traffic; kWideN is the
    // width below which 64x128 has too few N-tiles to amortize its A reads.
    static constexpr int kCoopMinWaves = 96;
    static constexpr int kWideMinWaves = 128;
    static constexpr int kWideN = 6144;
    // 256x128 is only 8 N-tiles wide, so it needs enough rows to keep both
    // grid dimensions busy: at m=512/n=4096 it is 2 x 32 = 64 workgroups and
    // still measures 34.6 TFLOPS, so 48 is the floor (m=256/n=4096: 32
    // workgroups, where 64x128 has more parallelism to trade).
    static constexpr int kBigMinWaves = 48;
    // The 256x128 tile needs a coarser grid than 48 workgroups before its
    // halved traffic pays for the 100-byte spill it still carries; below that
    // there are not enough blocks to hide the staging, and 4x2 wins.
    static constexpr int kBigMinWaves256 = 96;
    // Shape band where the half-width 16x8x16 tile beats the 32x64 one, see
    // coop_alt_pipeline. Above either bound the 32x64 tile's lower traffic per
    // FLOP takes over.
    static constexpr int kCoopAltMaxM = 128;
    static constexpr int kCoopAltMaxN = 2048;
    // coop_fp8_e5m2_ records which format the probed key stages so the
    // dispatch can refuse a mismatched node instead of re-encoding bytes.
    bool coop_fp8_e5m2_ = false;
    // The OTHER format's module, when the device listed both tiles. The kernel
    // fixes its operand type at build time, so E4M3 and E5M2 are separate
    // modules and a node's format comes from its tensors. Keeping the sibling
    // (with its own descriptor sets and BDA twin) is what lets one archive
    // serve a model whose weights imported as E5M2 -- without it the dispatch
    // can only throw. coop_fp8_pipeline_ is the PRIMARY (E4M3 unless the device
    // listed E4M3 nowhere); on_dispatch picks between the two by the node.
    std::unique_ptr<VulkanPipeline> coop_fp8_e5m2_pipeline_;
    VkDescriptorSet coop_fp8_e5m2_ds_[vkop::kInflight] = {nullptr};
    // coopvec_vmm_pipeline_* runs the fp16 shared-matrix vector-MMA kernel
    // (VK_NV_cooperative_vector; its own module because OpCapability
    // CooperativeVectorNV is module-wide). Three rungs of the same source
    // compiled at M_BLK = 32 / 64 / 128 (kCoopvecMBlk / Mid / Wide, archive keys
    // coopvec_matmul_coopvec_vmm[_m64|_m128]); the selector picks one per shape
    // via coopvec_mblk_rung() and carries it on MatmulPlan::coopvec_mblk. Built
    // lazily on the first dispatch that selects that rung; a missing archive key
    // or a driver refusal latches -1 on that rung so every later round falls
    // back without re-attempting.
    std::unique_ptr<VulkanPipeline> coopvec_vmm_pipeline_[3];
    VkDescriptorSet coopvec_vmm_ds_[3][vkop::kInflight] = {{nullptr}};
    int coopvec_vmm_state_[3] = {0, 0, 0}; // 0 = untried, 1 = built, -1 = gone
    // The SwiGLU-folded sibling of the VMM ladder (kCoopvecSwiglu): same three
    // rungs and geometry, but it fuses the silu(gate)*up epilogue and reads the
    // converter's interleaved [2*N_up, K] weight. Members kept parallel to the
    // VMM's so coopvec_ladder_pipeline() can drive either by a bool.
    std::unique_ptr<VulkanPipeline> coopvec_swiglu_pipeline_[3];
    VkDescriptorSet coopvec_swiglu_ds_[3][vkop::kInflight] = {{nullptr}};
    int coopvec_swiglu_state_[3] = {0, 0, 0};
    // The int8 W8A8 sibling (kCoopvecW8A8): the shared-matrix VMM at int8
    // precision with runtime activation quantization. Two layouts share each
    // rung -- [N, K] row-major (transB=1) and the converter's [K, N]
    // column-major (transB=0) -- so the array is [rung][layout] and
    // coopvec_w8a8_archive_key() picks by transB. Built lazily; a missing key
    // or a driver refusal latches -1 per (rung, layout).
    std::unique_ptr<VulkanPipeline> coopvec_w8a8_pipeline_[3][2];
    VkDescriptorSet coopvec_w8a8_ds_[3][2][vkop::kInflight] = {{{nullptr}}};
    int coopvec_w8a8_state_[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    // The int8/fp8 weight-only WIDE GEMV module (buffer_matmul_w8_wide_fp16,
    // a second build of buffer/matmul.comp whose entry reaches only that
    // kernel) and its descriptor sets. Built on first use, see
    // w8_wide_pipeline.
    std::unique_ptr<VulkanPipeline> w8_wide_pipeline_;
    VkDescriptorSet w8_wide_ds_[vkop::kInflight] = {nullptr};
    // The fp8 hardware-decode WIDE GEMV (-DFP8_HW + VK_EXT_shader_float8).
    // Separate module, separate descriptors, separate "no bytes" latch: a
    // model converted before the key existed keeps the software decode while a
    // reconverted one gets the hardware path, in the same process.
    std::unique_ptr<VulkanPipeline> w8_wide_f8_pipeline_;
    VkDescriptorSet w8_wide_f8_ds_[vkop::kInflight] = {nullptr};
    // 512-lane fp8 hardware WIDE GEMV (opt-in VKOP_KSPLIT512 route).
    std::unique_ptr<VulkanPipeline> w8_wide512_f8_pipeline_;
    VkDescriptorSet w8_wide512_f8_ds_[vkop::kInflight] = {nullptr};
    // int8 x int8 packed-dot-product GEMV (opt-in VKOP_DP4A). Its own module,
    // its own descriptor sets, its own process-wide refusal latch -- a device
    // that will not create it must keep the byte GEMV, not drop the op.
    std::unique_ptr<VulkanPipeline> dp4a_pipeline_;
    VkDescriptorSet dp4a_ds_[vkop::kInflight] = {nullptr};
    // Model-scoped "this archive has no dp4a key" latch (a reconverted model
    // in the same process must get the route back) and its one-shot warning.
    bool dp4a_no_bytes_ = false;
    bool dp4a_warned_missing_ = false;
    // The tiled prefill twin (buffer_matmul_dp4a_tiled_fp16). Separate module,
    // descriptor sets and latches for the same reasons.
    std::unique_ptr<VulkanPipeline> dp4a_tiled_pipeline_;
    VkDescriptorSet dp4a_tiled_ds_[vkop::kInflight] = {nullptr};
    bool dp4a_tiled_no_bytes_ = false;
    // The cm2 int8 tile (buffer/matmul_coop_i8_cm2). Built on first use and
    // latched like every other route's: a missing archive key, a driver refusal
    // or a device without both cm2 features leaves this null, and the selector
    // then keeps tiled_w8a8_dp4a / the fp32 tile.
    std::unique_ptr<VulkanPipeline> cm2_i8_pipeline_;
    VkDescriptorSet cm2_i8_ds_[vkop::kInflight] = {nullptr};
    bool cm2_i8_no_bytes_ = false;
    bool cm2_i8_warned_missing_ = false;
    // The fp16 build of the same kernel. Separate slot, descriptor sets and
    // latches for the same reason every other dual module has them.
    std::unique_ptr<VulkanPipeline> cm2_f16_pipeline_;
    VkDescriptorSet cm2_f16_ds_[vkop::kInflight] = {nullptr};
    bool cm2_f16_no_bytes_ = false;
    bool cm2_f16_warned_missing_ = false;
    bool dp4a_tiled_warned_missing_ = false;
    // The 128-row double-buffered twin (buffer_matmul_dp4a_tiled2_fp16).
    std::unique_ptr<VulkanPipeline> dp4a_tiled2_pipeline_;
    VkDescriptorSet dp4a_tiled2_ds_[vkop::kInflight] = {nullptr};
    bool dp4a_tiled2_no_bytes_ = false;
    bool dp4a_tiled2_warned_missing_ = false;
    // The 32-k stage of the 64-row tile (buffer_matmul_dp4a_tiled32_fp16).
    std::unique_ptr<VulkanPipeline> dp4a_tiled32_pipeline_;
    VkDescriptorSet dp4a_tiled32_ds_[vkop::kInflight] = {nullptr};
    bool dp4a_tiled32_no_bytes_ = false;
    bool dp4a_tiled32_warned_missing_ = false;
    // The 512-lane split-K modules (VKOP_KSPLIT512=1), probed through
    // secondary_pipeline(): the ksplit-only general module and the int8 WIDE
    // module, both -DKSPLIT512 builds of shaders/buffer/matmul.comp.
    std::unique_ptr<VulkanPipeline> ksplit512_pipeline_;
    VkDescriptorSet ksplit512_ds_[vkop::kInflight] = {nullptr};
    std::unique_ptr<VulkanPipeline> w8_wide512_pipeline_;
    VkDescriptorSet w8_wide512_ds_[vkop::kInflight] = {nullptr};
    // The tile-split-K pair (ks_split_pipeline / ks_fold_pipeline above).
    std::unique_ptr<VulkanPipeline> ks_split_pipeline_;
    VkDescriptorSet ks_split_ds_[vkop::kInflight] = {nullptr};
    std::unique_ptr<VulkanPipeline> ks_fold_pipeline_;
    VkDescriptorSet ks_fold_ds_[vkop::kInflight] = {nullptr};
    // SK_LASTBLOCK: coopmat + parallel grid.z split-K. Per-cs precompiled
    // variants (SK_CS baked in) avoid glslc's register-allocator bug with
    // runtime ints near coopMat accumulators. Map key = coop_split value.
    std::unordered_map<int, std::unique_ptr<VulkanPipeline>> sklast_fp32_pipes_;
    std::unordered_map<int, std::unique_ptr<VulkanPipeline>> sklast_half2_pipes_;
    // BDA counterparts of the fp32 cs variants, keyed by cs_key. Each keeps
    // its own table descriptor (the table buffer itself is shared).
    struct SkLastBda {
        std::unique_ptr<VulkanPipeline> owner;
        VkDescriptorSet ds = VK_NULL_HANDLE;
    };
    std::unordered_map<int, SkLastBda> sklast_fp32_bda_;
    VkDescriptorSet sklast_fp32_ds_[vkop::kInflight] = {nullptr};
    VkDescriptorSet sklast_half2_ds_[vkop::kInflight] = {nullptr};
    // This op's archive supplies no bytes for the WIDE key, so it stays on the
    // 4-column kernel; another MatMul from a reconverted model still tries.
    bool w8_wide_no_bytes_ = false;
    // Same latch for the fp8 hardware WIDE key. Absent is the expected state
    // on any build whose glslc predates GL_EXT_float_e4m3, so it never warns.
    bool w8_wide_f8_no_bytes_ = false;
    // The SwiGLU down-projection fold module (see down_act_pipeline). The
    // converter's "down_act" attribute (an ints list, [1]) marks a MatMul whose
    // inputs are [x, Wd, Wg, Wu] and whose result is
    // silu(x . Wg) * (x . Wu) . Wd; down_act_ holds that flag.
    std::unique_ptr<VulkanPipeline> down_act_pipeline_;
    VkDescriptorSet down_act_ds_[vkop::kInflight] = {nullptr};
    bool down_act_no_bytes_ = false;
    // M>1 fold module (keeps the multi-row tile walk; see down_act_pipeline).
    std::unique_ptr<VulkanPipeline> down_act_multi_pipeline_;
    VkDescriptorSet down_act_multi_ds_[vkop::kInflight] = {nullptr};
    bool down_act_multi_no_bytes_ = false;
    // One descriptor set per row chunk of the M>1 fold. A chunk binds a
    // DIFFERENT sub-range view of x and of the output, and a descriptor set is
    // read by the GPU at submit time, not at record time — updating one set
    // between chunks would make every recorded dispatch read the LAST chunk's
    // bindings. (Measured: results changed with the chunk size, which is the
    // signature of exactly that.) Grow-only, indexed by chunk number.
    std::vector<VkDescriptorSet> down_act_chunk_ds_;
    // Keeps each chunk's borrowed views alive until the command buffer that
    // references them is submitted.
    std::vector<std::shared_ptr<VulkanResource>> down_act_chunk_views_;
    // The pipeline the chunk sets were allocated from (see above).
    VulkanPipeline *down_act_chunk_ds_pipe_ = nullptr;

    // BDA address table (one storage descriptor). Stable across rounds; its
    // 80 bytes are rewritten per recording with the data buffers' addresses.
    // The base ksplit/tiled/fused routes use Operator's bda_pipeline_/bda_ds_;
    // the secondary routes below get their own pipeline + set sharing the same
    // table buffer.
    std::shared_ptr<VulkanBuffer> bda_table_buf_;
    // Coop primary table (out/inA/inB/scratch/scale/global).
    std::shared_ptr<VulkanBuffer> coop_bda_table_buf_;
    std::unique_ptr<VulkanPipeline> coop_bda_pipeline_;
    VkDescriptorSet coop_bda_ds_ = VK_NULL_HANDLE;
    std::unique_ptr<VulkanPipeline> coop_i8_bda_pipeline_;
    VkDescriptorSet coop_i8_bda_ds_ = VK_NULL_HANDLE;
    std::unique_ptr<VulkanPipeline> coop_fp8_bda_pipeline_;
    VkDescriptorSet coop_fp8_bda_ds_ = VK_NULL_HANDLE;
    // BDA twin of the sibling-format module (see the E5M2 members above).
    std::unique_ptr<VulkanPipeline> coop_fp8_e5m2_bda_pipeline_owner_;
    VkDescriptorSet coop_fp8_e5m2_bda_ds_ = VK_NULL_HANDLE;
    // Down-act fold: 3-pass module, 7 addresses + 6 typed aliases.
    std::shared_ptr<VulkanBuffer> down_act_bda_table_buf_;
    std::unique_ptr<VulkanPipeline> down_act_bda_pipeline_;
    std::unique_ptr<VulkanPipeline> down_act_multi_bda_pipeline_;
    VkDescriptorSet down_act_bda_ds_ = VK_NULL_HANDLE;
    VkDescriptorSet down_act_multi_bda_ds_ = VK_NULL_HANDLE;

    struct BdaVariant {
        std::unique_ptr<VulkanPipeline> pipe;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        bool tried = false;
    };
    BdaVariant w8_wide_bda_;
    // BDA + hardware fp8 decode. Separate variant because the pipeline is a
    // distinct module; without it the BDA path would silently run the software
    // decode while the descriptor path used the hardware conversion.
    BdaVariant w8_wide_bda_f8_;
    BdaVariant ks512_bda_;
    BdaVariant ks512_w8_bda_;
    BdaVariant ks_split_bda_;
    BdaVariant ks_fold_bda_;

    void ensure_bda_table_buf() {
        if (bda_table_buf_) {
            return;
        }
        bda_table_buf_ = std::make_shared<VulkanBuffer>(
            m_dev_, sizeof(matmul::MatMulBdaArgs),
            STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    void bind_table_descriptor(VulkanPipeline *pipe, VkDescriptorSet ds) {
        auto *info = std::get<VkDescriptorBufferInfo *>(
            bda_table_buf_->getDescriptorInfo());
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = ds;
        write.dstBinding = 0;
        write.dstArrayElement = 0;
        write.descriptorCount = 1;
        write.descriptorType = DESCRIPTOR_TYPE_STORAGE;
        write.pBufferInfo = info;
        pipe->updateDescriptorSets({write});
    }

    void ensure_bda_table() {
        if (!bda_ready() || bda_ds_ == VK_NULL_HANDLE) {
            return;
        }
        ensure_bda_table_buf();
        bind_table_descriptor(bda_pipeline_.get(), bda_ds_);
    }

    // Collect the seven bound data buffers (objs_ order 0..6) into the shared
    // table. Bindings 7/8 belong to the down_act route and are dummied here.
    VkDeviceAddress bda_addr(size_t i) const {
        if (i >= objs_.size() || !objs_[i]) {
            return 0;
        }
        auto b = as_vk_buffer(objs_[i]);
        if (!b || !b->hasDeviceAddress()) {
            return 0;
        }
        return b->getDeviceAddress();
    }

    // The WIDE kernels alias B as uvec4 (buffer_reference_align=16). A
    // sub-range view may be only 4/8-aligned; those routes fall back to the
    // descriptor pipeline when the B address is not 16-aligned.
    bool bda_b4_aligned() const {
        const VkDeviceAddress a = bda_addr(2);
        return a != 0 && (a % 16) == 0;
    }

    bool fill_bda_table() override {
        matmul::MatMulBdaArgs args{};
        args.out = bda_addr(0);
        args.in_a = bda_addr(1);
        args.in_b = bda_addr(2);
        args.in_b4 = args.in_b; // aliased uvec4 view of the same buffer
        args.scratch = bda_addr(3);
        args.scale = bda_addr(4);
        args.global = bda_addr(5);
        args.epi_bias = bda_addr(6);
        if (args.out == 0 || args.in_a == 0 || args.in_b == 0 ||
            args.scratch == 0 || args.scale == 0 || args.global == 0 ||
            args.epi_bias == 0) {
            return false;
        }
        const VkDeviceAddress dummy = dummy_buffer_->getDeviceAddress();
        args.in_b2 = dummy;
        args.in_act = dummy;
        ensure_bda_table_buf();
        // Pre-set SHADER_READ so updateBuffer's restore barrier makes the
        // transfer write visible to the dispatch (a fresh table starts at 0).
        bda_table_buf_->readBarrier(m_cmd_->get(), sizeof(args), 0);
        bda_table_buf_->updateBuffer(m_cmd_->get(), &args, sizeof(args));
        return true;
    }

    bool ensure_bda_variant(BdaVariant &v, const char *key) {
        // VKOP_BDA / base-key gate: bda_pipeline_ is null when the shader
        // variants are disabled or the archive lacks the base BDA key.
        if (!bda_ready()) {
            return false;
        }
        if (v.tried) {
            return v.pipe != nullptr;
        }
        v.tried = true;
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(key);
        } catch (const std::exception &) {
            return false;
        }
        try {
            v.pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam),
                reinterpret_cast<const uint32_t *>(spv.first),
                static_cast<int>(spv.second), /*update_after_bind=*/false,
                required_subgroup_size_, pipeline_cache_);
            v.ds = v.pipe->allocDescriptorSets();
            ensure_bda_table_buf();
            bind_table_descriptor(v.pipe.get(), v.ds);
            return true;
        } catch (const std::exception &) {
            v.pipe.reset();
            v.ds = VK_NULL_HANDLE;
            return false;
        }
    }

    bool submit_bda_variant(BdaVariant &v, int gx, int gy, int gz) {
        if (!bda_ready() || !v.pipe || !fill_bda_table()) {
            return false;
        }
        m_cmd_->bind(*v.pipe, v.ds);
        m_cmd_->push_constants(*v.pipe, sizeof(para_), &para_);
        dispatch_and_record(gx, gy, gz, &para_, sizeof(para_));
        bda_dispatched_ = true;
        return true;
    }

    bool try_submit_bda(int gx, int gy, int gz) {
        if (!bda_ready() || !bda_table_buf_ || bda_ds_ == VK_NULL_HANDLE) {
            return false;
        }
        if (!fill_bda_table()) {
            return false;
        }
        submit_bda(&para_, sizeof(para_), gx, gy, gz);
        return true;
    }

    // Pack pass through direct push-constant addresses (no table needed).
    bool submit_pack_bda(int total) {
        if (!pack_bda_pipeline_ || !bda_ready() || fp16_ == 2) {
            return false;
        }
        const VkDeviceAddress out = bda_addr(0);
        const VkDeviceAddress scratch = bda_addr(3);
        if (out == 0 || scratch == 0) {
            return false;
        }
        MatMulPackBdaPC pc{};
        pc.base.total = total;
        pc.out_addr = out;
        pc.scratch_addr = scratch;
#ifdef VK_EXT_device_generated_commands
        if (m_cmd_ && m_dev_) {
            if (!pack_dgc_submitter_) {
                pack_dgc_submitter_ = std::make_unique<DgcSubmitter>();
            }
            if (pack_dgc_submitter_->submit(
                    *m_cmd_, m_dev_, pack_bda_pipeline_.get(), sizeof(pc), &pc,
                    UP_DIV((total + 1) / 2, 256), 1, 1)) {
                bda_dispatched_ = true;
                if (replay_enabled_) {
                    record_fingerprint(&pc, UP_DIV((total + 1) / 2, 256), 1, 1,
                                       sizeof(pc));
                }
                return true;
            }
        }
#endif
        m_cmd_->bind_pipeline(*pack_bda_pipeline_);
        m_cmd_->push_constants(*pack_bda_pipeline_, sizeof(pc), &pc);
        dispatch_and_record(UP_DIV((total + 1) / 2, 256), 1, 1, &pc,
                            sizeof(pc));
        bda_dispatched_ = true;
        return true;
    }

    void retire_dgc() override {
        Operator::retire_dgc();
#ifdef VK_EXT_device_generated_commands
        if (pack_dgc_submitter_) {
            pack_dgc_submitter_->retire();
        }
#endif
    }

    bool fill_coop_table() {
        if (!coop_bda_table_buf_) {
            return false;
        }
        matmul::MatMulCoopBdaArgs args{};
        args.out = bda_addr(0);
        args.in_a = bda_addr(1);
        args.in_b = bda_addr(2);
        args.scratch = bda_addr(3);
        // i8/sklast kernels have fewer bindings; the unused slots stay valid
        // via the dummy (they are never dereferenced when the flag is off).
        auto or_dummy = [&](size_t i) -> VkDeviceAddress {
            const VkDeviceAddress a = bda_addr(i);
            return a != 0 ? a : dummy_buffer_->getDeviceAddress();
        };
        args.scale = or_dummy(4);
        args.global = or_dummy(5);
        if (args.out == 0 || args.in_a == 0 || args.in_b == 0 ||
            args.scratch == 0 || args.scale == 0 || args.global == 0) {
            return false;
        }
        coop_bda_table_buf_->readBarrier(m_cmd_->get(), sizeof(args), 0);
        coop_bda_table_buf_->updateBuffer(m_cmd_->get(), &args, sizeof(args));
        return true;
    }

    void ensure_coop_bda_table_buf() {
        if (coop_bda_table_buf_) {
            return;
        }
        coop_bda_table_buf_ = std::make_shared<VulkanBuffer>(
            m_dev_, sizeof(matmul::MatMulCoopBdaArgs),
            STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    void bind_coop_table_descriptor(VulkanPipeline *pipe, VkDescriptorSet ds) {
        auto *info = std::get<VkDescriptorBufferInfo *>(
            coop_bda_table_buf_->getDescriptorInfo());
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = ds;
        write.dstBinding = 0;
        write.dstArrayElement = 0;
        write.descriptorCount = 1;
        write.descriptorType = DESCRIPTOR_TYPE_STORAGE;
        write.pBufferInfo = info;
        pipe->updateDescriptorSets({write});
    }

    // Build the BDA counterpart of one coop module. Missing key / rejected
    // pipeline yields nullptr and the descriptor module stays in charge.
    std::unique_ptr<VulkanPipeline>
    make_coop_bda_pipe(const std::string &key, VkDescriptorSet &ds_out,
                       const std::vector<int32_t> *spec_vals = nullptr) {
        ds_out = VK_NULL_HANDLE;
        if (!bda_ready()) {
            return nullptr;
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(key);
        } catch (const std::exception &) {
            return nullptr;
        }
        std::vector<VkSpecializationMapEntry> spec_entries;
        VkSpecializationInfo spec_info{};
        if (spec_vals != nullptr && spec_vals->size() >= 2) {
            spec_entries.resize(2);
            for (size_t i = 0; i < 2; ++i) {
                spec_entries[i].constantID = static_cast<uint32_t>(i);
                spec_entries[i].offset =
                    static_cast<uint32_t>(i * sizeof(int32_t));
                spec_entries[i].size = sizeof(int32_t);
            }
            spec_info.mapEntryCount = 2;
            spec_info.pMapEntries = spec_entries.data();
            spec_info.dataSize = 2 * sizeof(int32_t);
            spec_info.pData = spec_vals->data();
        }
        try {
            auto pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), /*update_after_bind=*/false,
                required_subgroup_size_, pipeline_cache_,
                spec_info.mapEntryCount ? &spec_info : nullptr);
            ds_out = pipe->allocDescriptorSets();
            ensure_coop_bda_table_buf();
            bind_coop_table_descriptor(pipe.get(), ds_out);
            return pipe;
        } catch (const std::exception &) {
            ds_out = VK_NULL_HANDLE;
            return nullptr;
        }
    }

    // Map a selected coop descriptor pipeline to its BDA counterpart.
    VulkanPipeline *coop_bda_for(VulkanPipeline *pipe, VkDescriptorSet **ds) {
        *ds = nullptr;
        if (!pipe || !bda_ready()) {
            return nullptr;
        }
        if (pipe == coop_pipeline_.get()) {
            if (coop_bda_pipeline_ && coop_bda_ds_ != VK_NULL_HANDLE) {
                *ds = &coop_bda_ds_;
                return coop_bda_pipeline_.get();
            }
            return nullptr;
        }
        if (pipe == coop_i8_pipeline_.get()) {
            if (coop_i8_bda_pipeline_ && coop_i8_bda_ds_ != VK_NULL_HANDLE) {
                *ds = &coop_i8_bda_ds_;
                return coop_i8_bda_pipeline_.get();
            }
            return nullptr;
        }
        if (pipe == coop_fp8_pipeline_.get()) {
            if (coop_fp8_bda_pipeline_ &&
                coop_fp8_bda_ds_ != VK_NULL_HANDLE) {
                *ds = &coop_fp8_bda_ds_;
                return coop_fp8_bda_pipeline_.get();
            }
            return nullptr;
        }
        if (coop_fp8_e5m2_pipeline_ && pipe == coop_fp8_e5m2_pipeline_.get()) {
            if (coop_fp8_e5m2_bda_pipeline_owner_ &&
                coop_fp8_e5m2_bda_ds_ != VK_NULL_HANDLE) {
                *ds = &coop_fp8_e5m2_bda_ds_;
                return coop_fp8_e5m2_bda_pipeline_owner_.get();
            }
            return nullptr;
        }
        if (coop_alt_.pipe == pipe) {
            if (coop_alt_.bda_pipe && coop_alt_.bda_ds != VK_NULL_HANDLE) {
                *ds = &coop_alt_.bda_ds;
                return coop_alt_.bda_pipe;
            }
            return nullptr;
        }
        for (auto &alt : coop_fp16_alts_) {
            if (alt.pipe == pipe && alt.bda_pipe &&
                alt.bda_ds != VK_NULL_HANDLE) {
                *ds = &alt.bda_ds;
                return alt.bda_pipe;
            }
        }
        // The 16x16x16 ACC geometries (64x64 / 64x128) are separate pipelines
        // of matmul_coop16.comp with their own BDA counterparts.
        for (auto &g : coop_geos_) {
            if (g.pipe == pipe && g.bda_pipe &&
                g.bda_ds != VK_NULL_HANDLE) {
                *ds = &g.bda_ds;
                return g.bda_pipe;
            }
        }
        return nullptr;
    }

    std::unique_ptr<VulkanPipeline>
    make_down_act_bda_pipe(const char *key, VkDescriptorSet &ds_out) {
        ds_out = VK_NULL_HANDLE;
        if (!bda_ready()) {
            return nullptr;
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(key);
        } catch (const std::exception &) {
            return nullptr;
        }
        try {
            auto pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{DESCRIPTOR_TYPE_STORAGE},
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), /*update_after_bind=*/false, 0,
                pipeline_cache_);
            ds_out = pipe->allocDescriptorSets();
            if (!down_act_bda_table_buf_) {
                down_act_bda_table_buf_ = std::make_shared<VulkanBuffer>(
                    m_dev_, sizeof(matmul::MatMulDownActBdaArgs),
                    STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            }
            auto *info = std::get<VkDescriptorBufferInfo *>(
                down_act_bda_table_buf_->getDescriptorInfo());
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = ds_out;
            write.dstBinding = 0;
            write.dstArrayElement = 0;
            write.descriptorCount = 1;
            write.descriptorType = DESCRIPTOR_TYPE_STORAGE;
            write.pBufferInfo = info;
            pipe->updateDescriptorSets({write});
            return pipe;
        } catch (const std::exception &) {
            ds_out = VK_NULL_HANDLE;
            return nullptr;
        }
    }

    bool fill_down_act_table() {
        if (!down_act_bda_table_buf_) {
            return false;
        }
        matmul::MatMulDownActBdaArgs args{};
        args.out = bda_addr(0);
        args.in_a = bda_addr(1);
        args.in_b = bda_addr(2);
        args.scratch = bda_addr(3);
        args.scale = bda_addr(4);
        if (args.scale == 0) {
            args.scale = dummy_buffer_->getDeviceAddress();
        }
        args.in_b2 = bda_addr(7);
        args.in_act = bda_addr(8);
        if (args.out == 0 || args.in_a == 0 || args.in_b == 0 ||
            args.scratch == 0 || args.in_b2 == 0 || args.in_act == 0) {
            return false;
        }
        args.wd4 = args.in_b;
        args.wd8 = args.in_b;
        args.wg4 = args.in_b2;
        args.wg8 = args.in_b2;
        args.wu4 = args.in_act;
        args.wu8 = args.in_act;
        down_act_bda_table_buf_->readBarrier(m_cmd_->get(), sizeof(args), 0);
        down_act_bda_table_buf_->updateBuffer(m_cmd_->get(), &args,
                                              sizeof(args));
        return true;
    }

    VulkanPipeline *down_act_bda_for(VulkanPipeline *pipe,
                                     VkDescriptorSet **ds) {
        *ds = nullptr;
        if (!pipe || !bda_ready()) {
            return nullptr;
        }
        if (pipe == down_act_pipeline_.get()) {
            if (down_act_bda_pipeline_ && down_act_bda_ds_ != VK_NULL_HANDLE) {
                *ds = &down_act_bda_ds_;
                return down_act_bda_pipeline_.get();
            }
            return nullptr;
        }
        if (pipe == down_act_multi_pipeline_.get()) {
            if (down_act_multi_bda_pipeline_ &&
                down_act_multi_bda_ds_ != VK_NULL_HANDLE) {
                *ds = &down_act_multi_bda_ds_;
                return down_act_multi_bda_pipeline_.get();
            }
            return nullptr;
        }
        return nullptr;
    }
};

// PIMPL façade: buffer SSBO impl when backend_buffer is set, else image.
class MatMul : public PimplFacade {
  public:
    MatMul(int use_tensorcore, int fp16, bool backend_buffer)
        : PimplFacade(OpType::MATMUL) {
        if (backend_buffer) {
            impl_ = std::make_unique<MatMulBuffer>(fp16);
        } else {
            impl_ = std::make_unique<MatMulImage>(use_tensorcore);
        }
    }
    std::string route_tag() const override { return impl_->route_tag(); }
    std::string route_info() const override { return impl_->route_info(); }
};

} // namespace ops
} // namespace vkop
#endif // OPS_MATMUL_HPP_
