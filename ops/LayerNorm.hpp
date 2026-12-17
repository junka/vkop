// Copyright 2025 @junka
#ifndef OPS_LAYERNORM_HPP_
#define OPS_LAYERNORM_HPP_

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"

#include <memory>
#include <stdexcept>
namespace vkop {
namespace ops {
namespace layernorm {

// torch.nn.functional.layer_norm(input, normalized_shape, weight=None,
// bias=None, eps=1e-05)

struct alignas(16) GpuLayerNormParam {
    ivec4 outShape;
    ivec4 normalizedShape;
    float eps; // default 1e-5
    int normalizedDim;
    int innerSize;
};
} // namespace layernorm

class LayerNormImage : public Operator {
  public:
    LayerNormImage()
        : Operator(OpType::LAYERNORM,
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                   sizeof(layernorm::GpuLayerNormParam)) {}

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("eps") != attributes.end()) {
            eps_ = std::stof(attributes.at("eps"));
        }
        if (attributes.find("normalized_shape") != attributes.end()) {
            std::string norm_shape_str = attributes.at("normalized_shape");
            normalized_shape_ = parse_attr_list<int>(norm_shape_str);
        }
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        auto input_shape = inputs[0]->getShape();
        // Unknown rank (empty shape from the converter): fall back to the
        // output tensor's live shape, which the producer already set correctly.
        // This avoids OOB reads on input_shape[0..3] below.
        if (input_shape.empty()) {
            dispatch_by_dtype(outputs[0]->dtype(), [&](auto t) {
                using T = decltype(t);
                input_shape = core::as_tensor<T>(outputs[0])->getShape();
            });
        }
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto t) {
            using T = decltype(t);
            auto outputptr = core::as_tensor<T>(outputs[0]);
            if (outputptr->num_elements() != total_elems(input_shape)) {
                outputptr->resize(input_shape);
            }
            auto output_image = outputptr->as_output_image(m_dev_, m_cmd_);
            objs_.emplace_back(output_image);
        });

        dispatch_by_dtype(inputs[0]->dtype(), [&](auto t) {
            using T = decltype(t);
            auto inputptr = core::as_tensor<T>(inputs[0]);
            auto input_image = inputptr->as_input_image(m_dev_, m_cmd_);
            objs_.emplace_back(input_image);
        });
        for (size_t i = 1; i <= 2; ++i) {
            dispatch_by_dtype(inputs[i]->dtype(), [&](auto t) {
                using T = decltype(t);
                auto tensor = core::as_tensor<T>(inputs[i]);
                auto buffer = tensor->as_storage_buffer(m_dev_);
                objs_.emplace_back(buffer);
            });
        }
        int batch = input_shape[0];
        int depth = input_shape[1];
        int out_height = input_shape[2];
        int out_width = input_shape[3];

        layernorm::GpuLayerNormParam para;
        para.eps = eps_;
        para.outShape[0] = batch;
        para.outShape[1] = depth;
        para.outShape[2] = out_height;
        para.outShape[3] = out_width;
        para.normalizedDim = static_cast<int>(normalized_shape_.size());
        para.innerSize = 1;
        for (size_t i = 0; i < normalized_shape_.size(); i++) {
            para.normalizedShape[i] = normalized_shape_[i];
            para.innerSize *= normalized_shape_[i];
        }

        if (normalized_shape_.size() == 1) {
            submit(&para, batch, out_height, UP_DIV(depth, 4));
        } else if (normalized_shape_.size() == 2) {
            submit(&para, batch, 1, UP_DIV(depth, 4));
        } else {
            submit(&para, batch, 1, 1);
        }
    }

    float eps_ = 1e-5;
    std::vector<int> normalized_shape_;
};

// Buffer (SSBO) LayerNorm. Normalizes over the trailing normalized_shape
// (inner_size elements); weight & bias are SSBOs. fp32 and fp16 are separate
// shader builds — the fp16 one reads/writes packed half2 words in place. The
// previous fp16 route upcast on the host, which read back every activation:
// 65 LayerNorms per DiT decode step, 7.1 s of a 22 s step.
//
// A 4th input (skip) makes it LayerNorm(x + skip): the converter's
// fuse_skip_layernorm folds `Add(x, skip) -> LayerNormalization(X, scale,
// bias)` into that form. Two shapes occur. Post-norm (BERT-style) has the Add
// single-consumer and the fused node has ONE output. Pre-norm transformer
// blocks are the common case in a ViT and have the sum live on as the residual
// stream; there the fold keeps the Add's tensor as a SECOND output [y, x+skip]
// (residual_out=1) instead of declining, so no Add node or dispatch remains.
// Keeping it inside this op rather than adding a SkipLayerNormalization op
// means the fused node still resolves to LAYERNORM and no new kernel/shaders
// exist to keep in sync — the added cost to the no-skip path is one uniform
// scalar test per element.
class LayerNormBuffer : public BufferFactory {
  public:
    explicit LayerNormBuffer(int fp16)
        : BufferFactory(OpType::LAYERNORM,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                         DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                         DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(LayerNormPC), fp16),
          fp16_(fp16) {}

    // BDA variant: same kernel with the five data buffers addressed by
    // VkDeviceAddress instead of descriptor bindings.
    bool supports_bda_variant() const override { return true; }
    size_t bda_pc_size() const override { return sizeof(LayerNormBdaPC); }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("eps") != attributes.end()) {
            eps_ = std::stof(attributes.at("eps"));
        }
        if (attributes.find("epsilon") != attributes.end()) {
            eps_ = std::stof(attributes.at("epsilon"));
        }
        if (attributes.find("normalized_shape") != attributes.end()) {
            normalized_shape_ =
                parse_attr_list<int>(attributes.at("normalized_shape"));
        }
        if (attributes.find("axis") != attributes.end()) {
            axis_ = std::stol(attributes.at("axis"));
        }
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        auto shape = inputs[0]->getShape();
        int total = total_elems(shape);
        int inner_size = 1;
        if (!normalized_shape_.empty()) {
            // Explicit normalized_shape (ONNX opset<17 style): product of the
            // trailing dims to normalize over.
            for (int d : normalized_shape_) {
                inner_size *= d;
            }
        } else {
            // ONNX LayerNormalization (opset 17+) with axis instead of
            // normalized_shape: normalize over dims [axis, rank). The scale
            // (inputs[1]) carries the normalized shape, so its element count
            // is the inner size. This is the form Qwen3-VL's visual encoder
            // uses (axis=-1, scale [1024]).
            int rank = static_cast<int>(shape.size());
            int ax = axis_;
            if (ax < 0)
                ax += rank;
            inner_size = 1;
            for (int d = ax; d < rank; ++d) {
                inner_size *= shape[d];
            }
        }
        int outer_size = total / inner_size;

        // The shader build is fixed at construction, so the live dtype has to
        // match it: packed half2 read as float bits (or the reverse) is silent
        // garbage.
        if ((inputs[0]->dtype() == typeid(uint16_t)) != (fp16_ != 0)) {
            throw std::runtime_error(
                "LayerNorm: input dtype disagrees with the built fp16 variant");
        }
        if (fp16_) {
            // inner_size odd would start a slice mid-word, so the slice's two
            // end halves would live in a neighbour's word.
            if (inner_size % 2 != 0) {
                throw std::runtime_error(
                    "LayerNorm fp16: odd inner_size straddles packed half2 "
                    "words");
            }
        }
        // Both builds read weight/bias as words of x's own dtype.
        if (inputs[1]->dtype() != inputs[0]->dtype() ||
            inputs[2]->dtype() != inputs[0]->dtype()) {
            throw std::runtime_error(
                "LayerNorm: weight/bias dtype differs from the input");
        }
        // Optional skip (fused residual, see the class comment). Absent for a
        // plain LayerNormalization.
        const bool has_skip =
            inputs.size() > 3 && inputs[3] != nullptr && inputs[3]->size() > 0;
        if (has_skip && inputs[3]->dtype() != inputs[0]->dtype()) {
            throw std::runtime_error(
                "LayerNorm: skip dtype differs from the input");
        }

        // Optional residual-SUM output (residual_out=1): outputs [y, x+skip].
        // That tensor is a pre-norm block's residual stream, read by the next
        // residual Add -- emitting it here is what lets the converter fold
        // that Add away. Binding 5 in the shader.
        //
        // Gated on has_skip: the sum the residual stream needs is x + skip, and
        // without a skip input `skip_buf` aliases x, so the shader would write
        // 2x under the Add's name and every reader of it would see the wrong
        // tensor. A second output with no skip is a malformed node.
        const bool residual_out = has_skip && outputs.size() > 1 &&
                                  outputs[1] != nullptr &&
                                  outputs[1]->size() > 0;
        if (residual_out && outputs[1]->dtype() != outputs[0]->dtype()) {
            throw std::runtime_error(
                "LayerNorm: residual output dtype differs from the normalized "
                "output");
        }
        if (outputs.size() > 1 && outputs[1] != nullptr &&
            outputs[1]->size() > 0 && !has_skip) {
            throw std::runtime_error(
                "LayerNorm: a second output (x + skip) needs a skip input; the "
                "node has no 4th input");
        }

        std::shared_ptr<VulkanBuffer> out_buf;
        std::shared_ptr<VulkanBuffer> in_buf;
        std::shared_ptr<VulkanBuffer> weight_buf;
        std::shared_ptr<VulkanBuffer> bias_buf;
        std::shared_ptr<VulkanBuffer> skip_buf;
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total_elems(shape)) {
                output->resize(shape);
            }
            out_buf = bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            in_buf = bind_ssbo<T>(inputs[0], /*is_output=*/false);
        });
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            weight_buf = bind_ssbo<T>(inputs[1], /*is_output=*/false);
        });
        dispatch_by_dtype(inputs[2]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bias_buf = bind_ssbo<T>(inputs[2], /*is_output=*/false);
        });
        // Binding 4 is declared unconditionally; without a skip, bind x itself
        // so the descriptor is valid and the shader's has_skip==0 branch never
        // reads it.
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            skip_buf = bind_ssbo<T>(has_skip ? inputs[3] : inputs[0],
                                    /*is_output=*/false);
        });
        // Binding 5 likewise: without a residual output, alias the normalized
        // output so the descriptor is valid and the branch never stores.
        std::shared_ptr<VulkanBuffer> residual_buf;
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            residual_buf = bind_ssbo<T>(residual_out ? outputs[1] : outputs[0],
                                        /*is_output=*/residual_out);
        });

        LayerNormPC pc{};
        pc.eps = eps_;
        pc.inner_size = inner_size;
        pc.outer_size = outer_size;
        pc.has_skip = has_skip ? 1 : 0;
        pc.residual_out = residual_out ? 1 : 0;
        if (bda_ready() && out_buf && in_buf && weight_buf && bias_buf &&
            skip_buf && residual_buf && out_buf->hasDeviceAddress() &&
            in_buf->hasDeviceAddress() && weight_buf->hasDeviceAddress() &&
            bias_buf->hasDeviceAddress() && skip_buf->hasDeviceAddress() &&
            residual_buf->hasDeviceAddress()) {
            const VkDeviceAddress out_addr = out_buf->getDeviceAddress();
            const VkDeviceAddress in_addr = in_buf->getDeviceAddress();
            const VkDeviceAddress weight_addr = weight_buf->getDeviceAddress();
            const VkDeviceAddress bias_addr = bias_buf->getDeviceAddress();
            const VkDeviceAddress skip_addr = skip_buf->getDeviceAddress();
            const VkDeviceAddress residual_addr =
                residual_buf->getDeviceAddress();
            if ((out_addr % 4) == 0 && (in_addr % 4) == 0 &&
                (weight_addr % 4) == 0 && (bias_addr % 4) == 0 &&
                (skip_addr % 4) == 0 && (residual_addr % 4) == 0) {
                LayerNormBdaPC bpc{};
                // Assigned field by field, not `bpc.base = pc`: the BDA struct
                // repeats the scalars instead of embedding LayerNormPC, whose
                // alignas(16) tail padding std430 does not have.
                bpc.eps = pc.eps;
                bpc.inner_size = pc.inner_size;
                bpc.outer_size = pc.outer_size;
                bpc.has_skip = pc.has_skip;
                bpc.residual_out = pc.residual_out;
                bpc.out_addr = out_addr;
                bpc.in_addr = in_addr;
                bpc.weight_addr = weight_addr;
                bpc.bias_addr = bias_addr;
                bpc.skip_addr = skip_addr;
                bpc.residual_addr = residual_addr;
                submit_bda(&bpc, sizeof(bpc), outer_size, 1, 1);
                return;
            }
        }
        submit(&pc, outer_size, 1, 1);
    }

    float eps_ = 1e-5f;
    std::vector<int> normalized_shape_;
    int axis_ = -1;
    int fp16_ = 0;
};

// PIMPL façade: buffer SSBO impl when backend_buffer is set, else image.
class LayerNorm : public PimplFacade {
  public:
    LayerNorm(int fp16, bool backend_buffer) : PimplFacade(OpType::LAYERNORM) {
        impl_ = backend_buffer ? std::unique_ptr<Operator>(
                                     std::make_unique<LayerNormBuffer>(fp16))
                               : std::make_unique<LayerNormImage>();
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_LAYERNORM_HPP_
