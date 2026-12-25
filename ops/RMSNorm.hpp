// Copyright 2026 @junka
#ifndef OPS_RMSNORM_HPP_
#define OPS_RMSNORM_HPP_

#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"
#include <memory>
#include <string_view>

namespace vkop {
namespace ops {

// Push constant for shaders/buffer/rmsnorm.comp.
struct alignas(16) RMSNormPC {
    float eps;
    int inner_size; // elements normalized together (head_dim, trailing dims)
    int outer_size; // independent normalization slices = total / inner_size
    // 0 = plain, 1 = fused residual (normalize s = x + r and store s),
    // 2 = residual with gate (r = gate * sub, gate from the AdaLN table).
    int residual;
    // AdaLN modulation (attribute adaln=1, converter pass
    // fuse_adaln_rmsnorm): out = y * (1 + scale) + shift, where scale and
    // shift are row idx[row] of the modulation table at column offsets
    // scale_off / shift_off. residual=2 additionally makes the residual input
    // a sublayer output multiplied by the gate row (r = gate * sub).
    int adaln;
    int shift_off;   // element column offset of shift in a table row
    int scale_off;   // element column offset of scale in a table row
    int gate_off;    // element column offset of gate in a table row
    int mod_stride;  // elements per row of the modulation table
    int mod_rows;    // rows of the modulation table
    int gate_stride; // elements per row of the gate table
    int gate_rows;   // rows of the gate table
    int mod_idx_n;   // elements in mod_idx (row = slice % mod_idx_n)
    int gate_idx_n;  // elements in gate_idx
};
static_assert(sizeof(RMSNormPC) == 64, "RMSNormPC size/layout drift");

// Device-address variant (buffer/rmsnorm.comp built with -DBDA). The 16-byte
// scalar prefix and the five original addresses keep their old offsets, so a
// pre-AdaLN _bda module still reads the same fields; the AdaLN scalars and
// four addresses follow. The GLSL block is exactly 128 bytes.
struct alignas(16) RMSNormBdaPC {
    float eps;
    int inner_size;
    int outer_size;
    int residual;
    VkDeviceAddress out_addr;
    VkDeviceAddress in_addr;
    VkDeviceAddress weight_addr;
    VkDeviceAddress res_addr;
    VkDeviceAddress sum_addr;
    int adaln;
    int shift_off;
    int scale_off;
    int gate_off;
    int mod_stride;
    int mod_rows;
    int gate_stride;
    int gate_rows;
    int mod_idx_n;
    int gate_idx_n;
    VkDeviceAddress table_mod_addr;
    VkDeviceAddress mod_idx_addr;
    VkDeviceAddress table_gate_addr;
    VkDeviceAddress gate_idx_addr;
};
static_assert(offsetof(RMSNormBdaPC, out_addr) == 16, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, in_addr) == 24, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, weight_addr) == 32, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, res_addr) == 40, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, sum_addr) == 48, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, adaln) == 56, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, table_mod_addr) == 96,
              "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, mod_idx_addr) == 104,
              "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, table_gate_addr) == 112,
              "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, gate_idx_addr) == 120,
              "RMSNormBdaPC drift");
static_assert(sizeof(RMSNormBdaPC) == 128, "RMSNormBdaPC size drift");

// Buffer-backend (SSBO) RMSNorm. Replaces the 9-op ONNX decomposition
//   Cast(fp16->fp32) -> Pow(2) -> ReduceMean -> Add(eps) -> Sqrt -> Div(1,.)
//   -> Mul(x,.) -> Cast(->fp16) -> Mul(weight)
// with one dispatch computing  rms = mean(x^2);  out = x * rsqrt(rms+eps) * w.
//
// One workgroup per outer slice; the shader does a shared-memory tree reduce
// of sum(x^2) over inner_size elements, then normalizes. fp16 build reads
// packed half2 words and computes in fp32 registers (no host readback — the
// old LayerNorm fp16 path did copyToCPU every call, which would reintroduce
// the readback bottleneck RMSNorm runs 113×/decode round).
//
// Bindings: 0=out, 1=in(x), 2=weight, 3=residual r, 4=sum s, 5=table_mod,
// 6=mod_idx, 7=table_gate, 8=gate_idx. x and weight share the same dtype
// (fp16 for the LLM decode path; fp32 for tests). Bindings 5..8 are only
// bound when adaln=1.
//
// Fused residual (attribute residual=1, converter pass fuse_residual_rmsnorm):
// inputs [x, weight, r], outputs [y, s] with s = x + r and y = RMSNorm(s).
// It replaces a decoder's `h = residual + sublayer_out; n = RMSNorm(h)` pair
// (the Add was its own dispatch and graph level, twice per layer), and s is
// still written because the NEXT residual add reads it. s is rounded to the
// activation dtype before the reduce, exactly as the separate Add stored it,
// so y and s are bit-identical to the unfused pair.
//
// Fused AdaLN modulation (attributes adaln=1[, gate=1, shift_off, scale_off,
// gate_off], converter pass fuse_adaln_rmsnorm):
//   inputs [x, weight, (r | sub), table_mod, mod_idx (, table_gate, gate_idx)]
//   out = round(round(x*inv_rms*w) * (1 + table_mod[idx[row], scale_off + c])
//               + table_mod[idx[row], shift_off + c])
// with gate=1 making the residual input a sublayer output: r = round(gate * sub)
// where gate = table_gate[idx_gate[row], gate_off + c]. This replaces the
// RMSNorm -> Gather(scale), Gather(shift) -> FusedElemwise chain and the
// Gather(gate) -> Mul -> residual Add pair with one dispatch and no [S, H]
// intermediates: only the table rows (tiny, L2-resident) are read. The
// rounding steps match the unfused chain's stored tensors, so the result is
// bit-identical.
class RMSNormBuffer : public BufferFactory {
  public:
    explicit RMSNormBuffer(int fp16)
        : BufferFactory(OpType::RMSNORM,
                        std::vector<VkDescriptorType>(9,
                                                      DESCRIPTOR_TYPE_STORAGE),
                        sizeof(RMSNormPC), fp16),
          fp16_(fp16) {
        update_after_bind_ = true;
    }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("eps") != attributes.end()) {
            eps_ = std::stof(attributes.at("eps"));
        }
        if (attributes.find("axis") != attributes.end()) {
            axis_ = std::stol(attributes.at("axis"));
        }
        if (attributes.find("residual") != attributes.end()) {
            residual_ = std::stol(attributes.at("residual")) != 0;
        }
        if (attributes.find("adaln") != attributes.end()) {
            adaln_ = std::stol(attributes.at("adaln")) != 0;
        }
        if (attributes.find("gate") != attributes.end()) {
            gate_ = std::stol(attributes.at("gate")) != 0;
        }
        if (attributes.find("shift_off") != attributes.end()) {
            shift_off_ = std::stol(attributes.at("shift_off"));
        }
        if (attributes.find("scale_off") != attributes.end()) {
            scale_off_ = std::stol(attributes.at("scale_off"));
        }
        if (attributes.find("gate_off") != attributes.end()) {
            gate_off_ = std::stol(attributes.at("gate_off"));
        }
    }

  private:
    bool supports_bda_variant() const override { return true; }
    size_t bda_pc_size() const override { return sizeof(RMSNormBdaPC); }

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        const auto shape = inputs[0]->dims();
        int total = total_elems(shape);
        int rank = static_cast<int>(shape.size());
        int ax = axis_;
        if (ax < 0)
            ax += rank;
        // The range check has to precede the loop below: a still-negative ax
        // (an axis more negative than -rank) would index shape[] out of bounds
        // there, before any later check could fire.
        if (ax < 0 || ax >= rank) {
            throw std::runtime_error(std::string("RMSNorm: axis ") +
                                     std::to_string(axis_) +
                                     " is out of range for a rank-" +
                                     std::to_string(rank) + " input");
        }
        // Normalize over dims [axis, rank). inner_size = product of those.
        int inner_size = 1;
        for (int d = ax; d < rank; ++d) {
            inner_size *= shape[d];
        }
        // A zero/negative product would divide by zero in outer_size and
        // submit a nonsense grid; a -1 sentinel reaching here is the same class
        // of bug, not a shape RMSNorm can serve.
        if (inner_size <= 0) {
            throw std::runtime_error(
                std::string("RMSNorm: axis ") + std::to_string(axis_) +
                " over a rank-" + std::to_string(rank) +
                " input gives an empty normalization slice");
        }
        // Same packed-half2 contract as LayerNorm (rmsnorm.comp states it only
        // in a comment): an odd slice starts mid-word, so its last half would
        // share a word with the neighbouring slice. bf16 (fp16_ == 2) packs
        // two per word too, so it is held to the same contract.
        if (fp16_ != 0 && (inner_size % 2) != 0) {
            throw std::runtime_error(
                "RMSNorm fp16: odd inner_size straddles packed half2 words");
        }
        int outer_size = total / inner_size;
        if (residual_) {
            // Fail closed: a missing operand or output would bind a stand-in
            // and silently normalize x alone.
            if (inputs.size() < 3 || !inputs[2] || outputs.size() < 2 ||
                !outputs[1]) {
                throw std::runtime_error(
                    "RMSNorm residual=1 needs inputs [x, weight, r] and "
                    "outputs [y, x + r]");
            }
            if (inputs[2]->dtype() != inputs[0]->dtype() ||
                outputs[1]->dtype() != inputs[0]->dtype() ||
                total_elems(inputs[2]->getShape()) != total) {
                throw std::runtime_error(
                    "RMSNorm residual=1: r and x + r must have x's shape and "
                    "element type (no broadcast)");
            }
        }
        // AdaLN operand contract. Fail closed on every mismatch: binding a
        // stand-in here would silently normalize x alone. Input order:
        //   residual=0: [x, weight, table_mod, mod_idx]
        //   residual=1: [x, weight, r | sub, table_mod, mod_idx
        //                (, table_gate, gate_idx)]
        // gate=1 means the residual slot holds the sublayer output `sub` and
        // r = gate * sub is formed in the kernel.
        int mod_i = residual_ ? 3 : 2;
        int gate_mod_i = mod_i + 2;
        std::shared_ptr<VulkanBuffer> tmod_buf;
        std::shared_ptr<VulkanBuffer> midx_buf;
        std::shared_ptr<VulkanBuffer> tgate_buf;
        std::shared_ptr<VulkanBuffer> gidx_buf;
        int mod_rows = 0, mod_stride = 0, gate_rows = 0, gate_stride = 0;
        int mod_idx_n = 0, gate_idx_n = 0;
        if (adaln_) {
            const size_t need = gate_ ? static_cast<size_t>(gate_mod_i + 2)
                                      : static_cast<size_t>(mod_i + 2);
            if (inner_size <= 256) {
                throw std::runtime_error(
                    "RMSNorm adaln=1 is not supported for inner_size <= 256 "
                    "(short-row kernel)");
            }
            if (gate_ && !residual_) {
                throw std::runtime_error(
                    "RMSNorm gate=1 requires residual=1");
            }
            if (inputs.size() < need || !inputs[mod_i] || !inputs[mod_i + 1] ||
                (gate_ && (!inputs[gate_mod_i] || !inputs[gate_mod_i + 1]))) {
                throw std::runtime_error(
                    "RMSNorm adaln=1 needs inputs [x, weight, (r|sub), "
                    "table_mod, mod_idx] and, with gate=1, [table_gate, "
                    "gate_idx]");
            }
            if (inputs[mod_i]->dtype() != inputs[0]->dtype() ||
                inputs[mod_i]->elem_kind() != inputs[0]->elem_kind()) {
                throw std::runtime_error(
                    "RMSNorm adaln=1: table_mod must have x's element type");
            }
            if (inputs[mod_i + 1]->dtype() != typeid(int64_t)) {
                throw std::runtime_error(
                    "RMSNorm adaln=1: mod_idx must be int64");
            }
            auto tshape = inputs[mod_i]->getShape();
            if (tshape.empty() || tshape[0] <= 0) {
                throw std::runtime_error(
                    "RMSNorm adaln=1: table_mod must be [rows, stride] with a "
                    "concrete row count");
            }
            mod_rows = tshape[0];
            int ttotal = total_elems(tshape);
            if (ttotal <= 0 || (ttotal % mod_rows) != 0) {
                throw std::runtime_error(
                    "RMSNorm adaln=1: table_mod shape is not rows x stride");
            }
            mod_stride = ttotal / mod_rows;
            if (shift_off_ < 0 || scale_off_ < 0 ||
                shift_off_ + inner_size > mod_stride ||
                scale_off_ + inner_size > mod_stride) {
                throw std::runtime_error(
                    "RMSNorm adaln=1: scale/shift window exceeds table_mod "
                    "row stride");
            }
            if (fp16_ != 0 &&
                ((mod_stride % 2) != 0 || (shift_off_ % 2) != 0 ||
                 (scale_off_ % 2) != 0)) {
                throw std::runtime_error(
                    "RMSNorm adaln=1 fp16: packed table rows need even stride "
                    "and offsets");
            }
            mod_idx_n = total_elems(inputs[mod_i + 1]->getShape());
            if (mod_idx_n <= 0 || (outer_size % mod_idx_n) != 0) {
                throw std::runtime_error(
                    "RMSNorm adaln=1: mod_idx count must divide the "
                    "normalization slice count (got " +
                    std::to_string(mod_idx_n) + " for " +
                    std::to_string(outer_size) + " slices)");
            }
            if (gate_) {
                if (inputs[gate_mod_i]->dtype() != inputs[0]->dtype() ||
                    inputs[gate_mod_i]->elem_kind() !=
                        inputs[0]->elem_kind()) {
                    throw std::runtime_error(
                        "RMSNorm gate=1: table_gate must have x's element "
                        "type");
                }
                if (inputs[gate_mod_i + 1]->dtype() != typeid(int64_t)) {
                    throw std::runtime_error(
                        "RMSNorm gate=1: gate_idx must be int64");
                }
                auto gshape = inputs[gate_mod_i]->getShape();
                if (gshape.empty() || gshape[0] <= 0) {
                    throw std::runtime_error(
                        "RMSNorm gate=1: table_gate must be [rows, stride] "
                        "with a concrete row count");
                }
                gate_rows = gshape[0];
                int gtotal = total_elems(gshape);
                if (gtotal <= 0 || (gtotal % gate_rows) != 0) {
                    throw std::runtime_error(
                        "RMSNorm gate=1: table_gate shape is not rows x "
                        "stride");
                }
                gate_stride = gtotal / gate_rows;
                if (gate_off_ < 0 || gate_off_ + inner_size > gate_stride) {
                    throw std::runtime_error(
                        "RMSNorm gate=1: gate window exceeds table_gate row "
                        "stride");
                }
                if (fp16_ != 0 &&
                    ((gate_stride % 2) != 0 || (gate_off_ % 2) != 0)) {
                    throw std::runtime_error(
                        "RMSNorm gate=1 fp16: packed table rows need even "
                        "stride and offset");
                }
                gate_idx_n =
                    total_elems(inputs[gate_mod_i + 1]->getShape());
                if (gate_idx_n <= 0 || (outer_size % gate_idx_n) != 0) {
                    throw std::runtime_error(
                        "RMSNorm gate=1: gate_idx count must divide the "
                        "normalization slice count");
                }
            }
        }

        // Output has the same shape as x; resize if the runtime created it
        // with a placeholder (dynamic -1 -> 1 at load).
        std::shared_ptr<VulkanBuffer> out_buf;
        std::shared_ptr<VulkanBuffer> in_buf;
        std::shared_ptr<VulkanBuffer> weight_buf;
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total) {
                output->resize(std::vector<int>(shape.begin(), shape.end()));
            }
            out_buf = bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        // x
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            in_buf = bind_ssbo<T>(inputs[0], /*is_output=*/false);
        });
        // weight (1-D over inner_size, same dtype as x)
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            weight_buf = bind_ssbo<T>(inputs[1], /*is_output=*/false);
        });
        // residual r and sum s; without residual=1 the shader never touches
        // bindings 3/4, which then repeat x and y to keep the set complete.
        std::shared_ptr<VulkanBuffer> res_buf = in_buf;
        std::shared_ptr<VulkanBuffer> sum_buf = out_buf;
        if (residual_) {
            dispatch_by_dtype(inputs[2]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                res_buf = bind_ssbo<T>(inputs[2], /*is_output=*/false);
            });
            dispatch_by_dtype(outputs[1]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                auto sum = core::as_tensor<T>(outputs[1]);
                if (sum->num_elements() != total) {
                    sum->resize(std::vector<int>(shape.begin(), shape.end()));
                }
                sum_buf = bind_ssbo<T>(outputs[1], /*is_output=*/true);
            });
        } else {
            objs_.emplace_back(in_buf);
            objs_.emplace_back(out_buf);
        }
        if (adaln_) {
            dispatch_by_dtype(inputs[mod_i]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                tmod_buf = bind_ssbo<T>(inputs[mod_i], /*is_output=*/false);
            });
            dispatch_by_dtype(inputs[mod_i + 1]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                midx_buf =
                    bind_ssbo<T>(inputs[mod_i + 1], /*is_output=*/false);
            });
            if (gate_) {
                dispatch_by_dtype(inputs[gate_mod_i]->dtype(),
                                  [&](auto type_tag) {
                                      using T = decltype(type_tag);
                                      tgate_buf = bind_ssbo<T>(
                                          inputs[gate_mod_i],
                                          /*is_output=*/false);
                                  });
                dispatch_by_dtype(inputs[gate_mod_i + 1]->dtype(),
                                  [&](auto type_tag) {
                                      using T = decltype(type_tag);
                                      gidx_buf = bind_ssbo<T>(
                                          inputs[gate_mod_i + 1],
                                          /*is_output=*/false);
                                  });
            } else {
                tgate_buf = in_buf;
                gidx_buf = in_buf;
                objs_.emplace_back(in_buf);
                objs_.emplace_back(in_buf);
            }
        } else {
            tmod_buf = in_buf;
            midx_buf = in_buf;
            tgate_buf = in_buf;
            gidx_buf = in_buf;
            objs_.emplace_back(in_buf);
            objs_.emplace_back(in_buf);
            objs_.emplace_back(in_buf);
            objs_.emplace_back(in_buf);
        }

        RMSNormPC pc{};
        pc.eps = eps_;
        pc.inner_size = inner_size;
        pc.outer_size = outer_size;
        pc.residual = residual_ ? (gate_ ? 2 : 1) : 0;
        pc.adaln = adaln_ ? 1 : 0;
        pc.shift_off = static_cast<int>(shift_off_);
        pc.scale_off = static_cast<int>(scale_off_);
        pc.gate_off = static_cast<int>(gate_off_);
        pc.mod_stride = mod_stride;
        pc.mod_rows = mod_rows;
        pc.gate_stride = gate_stride;
        pc.gate_rows = gate_rows;
        pc.mod_idx_n = mod_idx_n;
        pc.gate_idx_n = gate_idx_n;
        // One workgroup per outer slice (the reduce is intra-slice shared mem),
        // or for short slices (inner_size <= 256, rmsnorm.comp RMSN_SHORT)
        // eight slices per workgroup, 32 lanes each.
        // Only when the model's embedded module has that path (its shared
        // array is named s_sumsq_rows8): an older module does one slice per
        // workgroup and would leave 7 of every 8 rows unwritten.
        if (short_rows_spv_ != spv_) {
            short_rows_spv_ = spv_;
            const std::string_view hay(reinterpret_cast<const char *>(spv_),
                                       spv_ ? spv_len_ : 0);
            short_rows_ok_ = hay.find("s_sumsq_rows8") != std::string_view::npos;
        }
        const int groups = (short_rows_ok_ && inner_size <= 256)
                               ? (outer_size + 7) / 8
                               : outer_size;
        bool bda_ok = bda_ready() && out_buf && in_buf && weight_buf &&
                      res_buf && sum_buf && out_buf->hasDeviceAddress() &&
                      in_buf->hasDeviceAddress() &&
                      weight_buf->hasDeviceAddress() &&
                      res_buf->hasDeviceAddress() &&
                      sum_buf->hasDeviceAddress();
        if (bda_ok && adaln_) {
            bda_ok = tmod_buf && midx_buf && tmod_buf->hasDeviceAddress() &&
                     midx_buf->hasDeviceAddress() &&
                     (tmod_buf->getDeviceAddress() % 4) == 0 &&
                     (midx_buf->getDeviceAddress() % 8) == 0;
            if (bda_ok && gate_) {
                bda_ok = tgate_buf && gidx_buf &&
                         tgate_buf->hasDeviceAddress() &&
                         gidx_buf->hasDeviceAddress() &&
                         (tgate_buf->getDeviceAddress() % 4) == 0 &&
                         (gidx_buf->getDeviceAddress() % 8) == 0;
            }
        }
        if (bda_ok) {
            const VkDeviceAddress out_addr = out_buf->getDeviceAddress();
            const VkDeviceAddress in_addr = in_buf->getDeviceAddress();
            const VkDeviceAddress weight_addr = weight_buf->getDeviceAddress();
            const VkDeviceAddress res_addr = res_buf->getDeviceAddress();
            const VkDeviceAddress sum_addr = sum_buf->getDeviceAddress();
            if ((out_addr % 4) == 0 && (in_addr % 4) == 0 &&
                (weight_addr % 4) == 0 && (res_addr % 4) == 0 &&
                (sum_addr % 4) == 0) {
                RMSNormBdaPC bpc{};
                bpc.eps = pc.eps;
                bpc.inner_size = pc.inner_size;
                bpc.outer_size = pc.outer_size;
                bpc.residual = pc.residual;
                bpc.adaln = pc.adaln;
                bpc.shift_off = pc.shift_off;
                bpc.scale_off = pc.scale_off;
                bpc.gate_off = pc.gate_off;
                bpc.mod_stride = pc.mod_stride;
                bpc.mod_rows = pc.mod_rows;
                bpc.gate_stride = pc.gate_stride;
                bpc.gate_rows = pc.gate_rows;
                bpc.mod_idx_n = pc.mod_idx_n;
                bpc.gate_idx_n = pc.gate_idx_n;
                bpc.out_addr = out_addr;
                bpc.in_addr = in_addr;
                bpc.weight_addr = weight_addr;
                bpc.res_addr = res_addr;
                bpc.sum_addr = sum_addr;
                bpc.table_mod_addr =
                    adaln_ ? tmod_buf->getDeviceAddress() : in_addr;
                bpc.mod_idx_addr = adaln_ ? midx_buf->getDeviceAddress() : in_addr;
                bpc.table_gate_addr =
                    gate_ ? tgate_buf->getDeviceAddress() : in_addr;
                bpc.gate_idx_addr = gate_ ? gidx_buf->getDeviceAddress() : in_addr;
                submit_bda(&bpc, sizeof(bpc), groups, 1, 1);
                return;
            }
        }
        submit(&pc, groups, 1, 1);
    }

    int fp16_;
    const uint8_t *short_rows_spv_ = nullptr;
    bool short_rows_ok_ = false;
    float eps_ = 1e-6f;
    long axis_ = -1;
    bool residual_ = false;
    bool adaln_ = false;
    bool gate_ = false;
    long shift_off_ = 0;
    long scale_off_ = 0;
    long gate_off_ = 0;
};

// PIMPL façade. Buffer-only (per the runtime-op authorization); the image
// backend is not implemented.
class RMSNorm : public PimplFacade {
  public:
    RMSNorm(int fp16, bool backend_buffer) : PimplFacade(OpType::RMSNORM) {
        if (!backend_buffer) {
            throw std::runtime_error(
                "RMSNorm is buffer-backend only (no image impl).");
        }
        impl_ =
            std::unique_ptr<Operator>(std::make_unique<RMSNormBuffer>(fp16));
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_RMSNORM_HPP_
