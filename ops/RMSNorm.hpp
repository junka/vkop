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
    // 1 = fused residual: normalize s = x + r and also store s (see the
    // class comment). 0 = plain RMSNorm; bindings 3/4 then hold stand-ins.
    int residual;
};
static_assert(sizeof(RMSNormPC) <= 128, "RMSNormPC PC overflow");

// Device-address variant (buffer/rmsnorm.comp built with -DBDA). Same scalar
// prefix, then out/x/weight/residual/sum addresses. The GLSL block is 56
// bytes; this struct is 64 because alignas(16) pads the tail, which is legal
// as a push constant range as long as the shader's block is fully covered.
struct alignas(16) RMSNormBdaPC {
    RMSNormPC base;
    VkDeviceAddress out_addr;
    VkDeviceAddress in_addr;
    VkDeviceAddress weight_addr;
    VkDeviceAddress res_addr;
    VkDeviceAddress sum_addr;
};
static_assert(offsetof(RMSNormBdaPC, out_addr) == 16, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, in_addr) == 24, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, weight_addr) == 32, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, res_addr) == 40, "RMSNormBdaPC drift");
static_assert(offsetof(RMSNormBdaPC, sum_addr) == 48, "RMSNormBdaPC drift");
static_assert(sizeof(RMSNormBdaPC) <= 128, "RMSNormBdaPC PC overflow");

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
// Bindings: 0=out, 1=in(x), 2=weight, 3=residual r, 4=sum s. x and weight
// share the same dtype (fp16 for the LLM decode path; fp32 for tests).
//
// Fused residual (attribute residual=1, converter pass fuse_residual_rmsnorm):
// inputs [x, weight, r], outputs [y, s] with s = x + r and y = RMSNorm(s).
// It replaces a decoder's `h = residual + sublayer_out; n = RMSNorm(h)` pair
// (the Add was its own dispatch and graph level, twice per layer), and s is
// still written because the NEXT residual add reads it. s is rounded to the
// activation dtype before the reduce, exactly as the separate Add stored it,
// so y and s are bit-identical to the unfused pair.
class RMSNormBuffer : public BufferFactory {
  public:
    explicit RMSNormBuffer(int fp16)
        : BufferFactory(OpType::RMSNORM,
                        std::vector<VkDescriptorType>{DESCRIPTOR_TYPE_STORAGE,
                                                      DESCRIPTOR_TYPE_STORAGE,
                                                      DESCRIPTOR_TYPE_STORAGE,
                                                      DESCRIPTOR_TYPE_STORAGE,
                                                      DESCRIPTOR_TYPE_STORAGE},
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

        RMSNormPC pc{};
        pc.eps = eps_;
        pc.inner_size = inner_size;
        pc.outer_size = outer_size;
        pc.residual = residual_ ? 1 : 0;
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
        if (bda_ready() && out_buf && in_buf && weight_buf && res_buf &&
            sum_buf && out_buf->hasDeviceAddress() &&
            in_buf->hasDeviceAddress() && weight_buf->hasDeviceAddress() &&
            res_buf->hasDeviceAddress() && sum_buf->hasDeviceAddress()) {
            const VkDeviceAddress out_addr = out_buf->getDeviceAddress();
            const VkDeviceAddress in_addr = in_buf->getDeviceAddress();
            const VkDeviceAddress weight_addr = weight_buf->getDeviceAddress();
            const VkDeviceAddress res_addr = res_buf->getDeviceAddress();
            const VkDeviceAddress sum_addr = sum_buf->getDeviceAddress();
            if ((out_addr % 4) == 0 && (in_addr % 4) == 0 &&
                (weight_addr % 4) == 0 && (res_addr % 4) == 0 &&
                (sum_addr % 4) == 0) {
                RMSNormBdaPC bpc{};
                bpc.base = pc;
                bpc.out_addr = out_addr;
                bpc.in_addr = in_addr;
                bpc.weight_addr = weight_addr;
                bpc.res_addr = res_addr;
                bpc.sum_addr = sum_addr;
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
