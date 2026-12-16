// Copyright 2025 @junka
#ifndef OPS_SOFTMAX_HPP_
#define OPS_SOFTMAX_HPP_

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"
namespace vkop {
namespace ops {
namespace softmax {

struct GpuSoftMaxParam {
    ivec4 outShape;
    int axis; // 0: N, 1: C, 2: H, 3: W
    int fp16;
    int nanwhere;
    float nanvalue;
};

} // namespace softmax

// Image (image2DArray NCHW->RGBA) implementation. The old softmax2 shader
// (2-D SSBO auto-path) was folded into the buffer backend's BufferSoftmax
// façade; the image path is image-only now.
class SoftmaxImage : public Operator {
  public:
    SoftmaxImage(const SoftmaxImage &) = delete;
    SoftmaxImage &operator=(const SoftmaxImage &) = delete;
    SoftmaxImage(SoftmaxImage &&) = delete;
    SoftmaxImage &operator=(SoftmaxImage &&) = delete;
    explicit SoftmaxImage(int fp16)
        : Operator(OpType::SOFTMAX,
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
                   sizeof(softmax::GpuSoftMaxParam), fp16) {
        // should be safe to fail to set subgroup size
        required_subgroup_size_ = 32;
    }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("axis") != attributes.end()) {
            para_.axis = std::stol(attributes.at("axis"));
        } else if (attributes.find("dim") != attributes.end()) {
            para_.axis = std::stol(attributes.at("dim"));
        }
        if (attributes.find("nan_optimization") != attributes.end()) {
            para_.nanwhere = 1;
        }
        if (attributes.find("nan_replacement_value") != attributes.end()) {
            para_.nanvalue = std::stof(attributes.at("nan_replacement_value"));
        }
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {

        auto input_shape = inputs[0]->getShape();
        int rank = inputs[0]->num_dims();

        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total_elems(inputs[0]->getShape())) {
                output->resize(inputs[0]->getShape());
            }
            auto output_image = output->as_output_image(m_dev_, m_cmd_);
            objs_.emplace_back(output_image);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto input = core::as_tensor<T>(inputs[0]);
            auto input_image = input->as_input_image(m_dev_, m_cmd_);
            objs_.emplace_back(input_image);
            if (typeid(T) == typeid(float)) {
                para_.fp16 = 0;
            } else if (typeid(T) == typeid(uint16_t)) {
                para_.fp16 = 1;
            }
        });

        int batch = input_shape[0];
        int depth = input_shape[1];
        int out_height = input_shape.size() > 2 ? input_shape[2] : 1;
        int out_width = input_shape.size() > 3 ? input_shape[3] : 1;

        int realheight = out_height * batch;

        // vkimage params
        para_.outShape[0] = batch;
        para_.outShape[1] = depth;
        para_.outShape[2] = out_height;
        para_.outShape[3] = out_width;
        if (para_.axis < 0) {
            para_.axis = rank + para_.axis;
        }

        if (para_.axis == 0) {
            submit(&para_, UP_DIV(out_width, 16), UP_DIV(out_height, 16),
                   UP_DIV(depth, 4));
        } else if (para_.axis == 1) {
            submit(&para_, UP_DIV(out_width, 16), UP_DIV(realheight, 16),
                   batch);
        } else if (para_.axis == 2) {
            submit(&para_, UP_DIV(out_width, 16), UP_DIV(batch, 16),
                   UP_DIV(depth, 4));
        } else if (para_.axis == 3) {
            submit(&para_, UP_DIV(out_height, 16), UP_DIV(batch, 16),
                   UP_DIV(depth, 4));
        }
    }

    softmax::GpuSoftMaxParam para_;
};

// Buffer (SSBO) softmax. Reduces over an arbitrary axis (one workgroup per
// non-axis slice, shared-mem tree reduce). Ships an fp16 dual build.
//
// fp32: single dispatch writes results directly to the output SSBO.
// fp16: two dispatches — (1) reduce + write fp32 results to a scratch SSBO,
// (2) a pack pass (axis_size==0 marker) packs fp32->packed-half2 into the
// output, one thread per output word (no cross-workgroup word race, which
// would otherwise occur when inner_size>1 scatters axis elements across
// words shared between workgroups).
class SoftmaxBuffer : public BufferFactory {
  public:
    explicit SoftmaxBuffer(int fp16)
        : BufferFactory(OpType::SOFTMAX,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                         DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(SoftmaxPC), fp16) {}

    // BDA variant: same two-pass kernel with addresses instead of bindings.
    bool supports_bda_variant() const override { return true; }
    size_t bda_pc_size() const override { return sizeof(SoftmaxBdaPC); }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("axis") != attributes.end()) {
            axis_ = std::stol(attributes.at("axis"));
        } else if (attributes.find("dim") != attributes.end()) {
            axis_ = std::stol(attributes.at("dim"));
        }
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        auto shape = inputs[0]->getShape();
        int rank = static_cast<int>(shape.size());
        int ax = axis_;
        if (ax < 0) {
            ax += rank;
        }
        int axis_size = shape[ax];
        int total = total_elems(shape);
        // inner_size: product of dims after the axis (stride between
        // consecutive axis elements of the same slice).
        int inner_size = 1;
        for (int i = ax + 1; i < rank; ++i) {
            inner_size *= shape[i];
        }
        // outer_size: number of independent slices = total / axis_size
        // (one per (outer, inner) position). The shader maps workgroup id
        // back to (outer, inner) via outer = wg / inner_size,
        // inner = wg % inner_size.
        int outer_size = total / axis_size;

        std::shared_ptr<VulkanBuffer> out_buf;
        std::shared_ptr<VulkanBuffer> in_buf;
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

        // fp16 over the innermost axis with an even length: every row owns
        // whole words, so the shader's row pass writes packed half2 directly
        // in one dispatch -- no fp32 scratch (it was total*4 bytes, allocated
        // per execute) and no pack pass. Must match the shader's condition.
        const bool fp16_rows =
            fp16_ != 0 && inner_size == 1 && (axis_size % 2) == 0;
        // Otherwise fp16 needs a scratch fp32 buffer (binding 2) for the
        // decoupled reduce->pack write; binding 3 is unused by the shader but the
        // descriptor set declares 4 storage bindings, so bind the dummy
        // buffer there. fp32 leaves both binding 2/3 unused; bind dummy for
        // each so the descriptor set is valid.
        if (fp16_ != 0 && !fp16_rows) {
            // total may be 0 for a dynamic-shape output that resolved empty
            // (a 0 dim). vkCreateBuffer rejects size 0; clamp to 16 bytes
            // (the dispatch is 0 threads anyway). See Matmul.hpp.
            size_t scratch_bytes = static_cast<size_t>(total) * sizeof(float);
            if (scratch_bytes == 0) {
                scratch_bytes = 16;
            }
            // Through the activation pool when one is active, exactly as
            // Matmul's scratch does. This buffer is as large as the whole
            // tensor in fp32, and a graph can hold many softmaxes whose
            // scratch never coexists: a 1x32x4037x4037 attention scores
            // tensor is 1.94 GiB, and the MiniMax-H3 VAE runs 31 of them.
            // Allocating one per execute put 31 x 1.94 GiB through the
            // driver, which sits at the 20 GiB ceiling until
            // vkAllocateMemory fails -- and NVIDIA's EGL layer SEGVECTS on
            // that failure rather than returning VK_ERROR_OUT_OF_DEVICE_MEMORY,
            // so it presented as a crash inside libnvidia-eglcore.
            // acquire_scratch hands back a free buffer of at least this size
            // and finish_level() clears the busy flag between levels, so the
            // 31 sites share one allocation.
            //
            // The fallback below stays for a graph without a pool (the
            // image backend, or a unit test driving the op directly).
            if (auto *pool = core::ActivationBufferPool::active()) {
                scratch_ = pool->acquire_scratch(m_dev_, scratch_bytes,
                                                 /*host_visible=*/false);
                scratch_is_level_lease_ = true;
            } else if (!scratch_ || scratch_->getSize() < scratch_bytes) {
                // Reuse our own previous buffer when it is still big enough:
                // a shape that recurs every round (a VAE decode) then pays
                // one allocation for the life of the op, not one per execute.
                scratch_ = std::make_shared<VulkanBuffer>(
                    m_dev_, scratch_bytes,
                    STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                scratch_is_level_lease_ = false;
            }
            objs_.emplace_back(scratch_);
            objs_.emplace_back(dummy_buffer_);
        } else {
            objs_.emplace_back(dummy_buffer_);
            objs_.emplace_back(dummy_buffer_);
        }

        SoftmaxPC pc{};
        pc.axis = ax;
        pc.axis_size = axis_size;
        pc.outer_size = outer_size;
        pc.inner_size = inner_size;

        bool bda_ok = bda_ready() && out_buf && in_buf &&
                      out_buf->hasDeviceAddress() && in_buf->hasDeviceAddress();
        if (bda_ok && fp16_ != 0 && !fp16_rows) {
            bda_ok = scratch_ && scratch_->hasDeviceAddress();
        }
        if (bda_ok) {
            const VkDeviceAddress out_addr = out_buf->getDeviceAddress();
            const VkDeviceAddress in_addr = in_buf->getDeviceAddress();
            const VkDeviceAddress scratch_addr =
                (fp16_ != 0 && !fp16_rows) ? scratch_->getDeviceAddress() : 0;
            bda_ok = (out_addr % 4) == 0 && (in_addr % 4) == 0 &&
                     (fp16_ == 0 || fp16_rows || (scratch_addr % 4) == 0);
        }
        if (bda_ok) {
            const VkDeviceAddress out_addr = out_buf->getDeviceAddress();
            const VkDeviceAddress in_addr = in_buf->getDeviceAddress();
            const VkDeviceAddress scratch_addr =
                (fp16_ != 0 && !fp16_rows) ? scratch_->getDeviceAddress() : 0;
            if (fp16_ != 0 && !fp16_rows) {
                // Reduce writes fp32 to scratch; pack reads scratch and
                // writes packed half2 to output. Same pipeline, two PCs.
                SoftmaxBdaPC rpc{};
                rpc.base = pc;
                rpc.out_addr = out_addr; // unused by the fp16 reduce
                rpc.in_addr = in_addr;
                rpc.scratch_addr = scratch_addr;
                submit_bda(&rpc, sizeof(rpc), outer_size, 1, 1);

                scratch_->shaderWriteBarrier(m_cmd_->get());
                SoftmaxBdaPC ppc{};
                ppc.base.axis = 0;
                ppc.base.axis_size = 0; // pack-only marker
                ppc.base.outer_size = total;
                ppc.base.inner_size = 0;
                ppc.out_addr = out_addr;
                ppc.in_addr = in_addr; // unused by the pack pass
                ppc.scratch_addr = scratch_addr;
                submit_bda(&ppc, sizeof(ppc), UP_DIV(total, 512), 1, 1);
            } else {
                SoftmaxBdaPC bpc{};
                bpc.base = pc;
                bpc.out_addr = out_addr;
                bpc.in_addr = in_addr;
                bpc.scratch_addr = 0;
                submit_bda(&bpc, sizeof(bpc), outer_size, 1, 1);
            }
            return;
        }

        if (fp16_ != 0 && !fp16_rows) {
            // fp16 2-pass: use separate descriptor sets to avoid Intel ANV's
            // immediate-descriptor-update interference between passes.
            VkDescriptorSet reduce_ds = passDescriptorSet(0);
            submit_per_ds(reduce_ds, &pc, outer_size, 1, 1);

            // Barrier: flush reduce's scratch writes for pack's reads.

            // Pack pass: axis_size==0 marks pack-only; outer_size carries
            // the total element count; one thread per output WORD.
            scratch_->shaderWriteBarrier(m_cmd_->get());
            SoftmaxPC pack_pc{};
            pack_pc.axis = 0;
            pack_pc.axis_size = 0;
            pack_pc.outer_size = total;
            pack_pc.inner_size = 0;
            VkDescriptorSet pack_ds = passDescriptorSet(1);
            submit_per_ds(pack_ds, &pack_pc, UP_DIV(total, 512), 1, 1);
        } else {
            submit(&pc, outer_size, 1, 1);
        }
    }

    void release_recorded_bindings(
        std::vector<std::shared_ptr<VulkanResource>> &keep_alive) override {
        BufferFactory::release_recorded_bindings(keep_alive);
        // The pool owns the lease, so dropping it here frees nothing; it only
        // stops this op pinning the buffer, which is what lets the next level
        // lease it again instead of growing the pool.
        if (scratch_is_level_lease_) {
            scratch_.reset();
            scratch_is_level_lease_ = false;
        }
    }

    int axis_ = 1;
    std::shared_ptr<VulkanBuffer> scratch_;
    // True when `scratch_` is a lease from ActivationBufferPool rather than a
    // buffer this op owns. The pool decides when it is free again
    // (finish_level), so this op must drop its reference at the end of a round
    // so the next round's level can lease it; see Matmul's twin.
    bool scratch_is_level_lease_ = false;
};

// PIMPL façade: buffer SSBO impl (SoftmaxBuffer) when backend_buffer is set,
// else the image impl. The old use_ssbo 2-D auto-path is gone — buffer mode
// is selected solely by backend_buffer.
class Softmax : public PimplFacade {
  public:
    Softmax(int fp16, bool backend_buffer) : PimplFacade(OpType::SOFTMAX) {
        impl_ = backend_buffer ? std::unique_ptr<Operator>(
                                     std::make_unique<SoftmaxBuffer>(fp16))
                               : std::make_unique<SoftmaxImage>(fp16);
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_SOFTMAX_HPP_
