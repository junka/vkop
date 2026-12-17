// Copyright 2025 @junka
#ifndef OPS_CONCAT_HPP_
#define OPS_CONCAT_HPP_

#include "ops/BufferBase.hpp"
#include "ops/Operator.hpp"
#include "ops/PimplFacade.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
namespace vkop {
namespace ops {

namespace concat {

struct ConcatParam {
    ivec4 inShape;
    ivec4 outShape;
    ivec4 offset;
    int axis;
};

} // namespace concat

class ConcatImage : public Operator {
  public:
    explicit ConcatImage()
        : Operator(OpType::CONCAT,
                   {
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                   },
                   sizeof(concat::ConcatParam)) {
        update_after_bind_ = true;
    }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("axis") != attributes.end()) {
            axis_ = std::stol(attributes.at("axis"));
        }
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        int rank = inputs[0]->num_dims();
        if (axis_ < 0) {
            axis_ = rank + axis_;
        }
        assert(rank >= 3);
        std::vector<int> out_shape = inputs[0]->getShape();
        for (size_t i = 1; i < inputs.size(); i++) {
            auto shape = inputs[i]->getShape();
            out_shape[axis_] += shape[axis_];
        }
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total_elems(out_shape)) {
                output->resize(out_shape);
            }
            auto output_image = output->as_output_image(m_dev_, m_cmd_);
            objs_.emplace_back(output_image);
        });
        auto output_image = std::dynamic_pointer_cast<VulkanImage>(objs_[0]);
        int offset = 0;
        int submit_count = 0;
        // Count how many submit() calls we'll make to pre-allocate descriptor
        // sets
        for (const auto &in : inputs) {
            auto gpu_axis = axis_ + 4 - rank;
            if (gpu_axis == 2 || (gpu_axis == 1 && offset % 4 != 0)) {
                submit_count++;
            }
            // For other axes we use copyImageToImage, no submit
            offset += in->get_channel(); // approximate, just for counting
        }
        std::vector<VkDescriptorSet> pass_ds(submit_count > 0 ? submit_count
                                                              : 1);
        for (int i = 0; i < static_cast<int>(pass_ds.size()); i++) {
            pass_ds[i] = passDescriptorSet(i);
        }
        offset = 0;
        int ds_idx = 0;
        for (const auto &in : inputs) {
            dispatch_by_dtype(in->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                auto input = core::as_tensor<T>(in);
                auto input_image = input->as_input_image(m_dev_, m_cmd_);
                auto in_gpu_shape = input->getGPUShape();
                if (axis_ + 4 - rank == 1 && (offset % 4 == 0)) {
                    // assume they can be divided by 4
                    input_image->transferReadBarrier(m_cmd_->get());
                    output_image->copyImageToImage(m_cmd_->get(), input_image,
                                                   {0, 0, 0}, offset / 4);
                    input_image->readBarrier(m_cmd_->get());
                    offset += in->get_channel();
                } else if (axis_ + 4 - rank == 0) {
                    input_image->transferReadBarrier(m_cmd_->get());
                    output_image->copyImageToImage(m_cmd_->get(), input_image,
                                                   {0, offset, 0}, 0);
                    input_image->readBarrier(m_cmd_->get());
                    offset += in_gpu_shape[1];
                } else if (axis_ + 4 - rank == 3) {
                    input_image->transferReadBarrier(m_cmd_->get());
                    output_image->copyImageToImage(m_cmd_->get(), input_image,
                                                   {offset, 0, 0}, 0);
                    input_image->readBarrier(m_cmd_->get());
                    offset += in_gpu_shape[0];
                } else if (axis_ + 4 - rank == 2) {
                    if (objs_.size() == 2) {
                        objs_.pop_back();
                    }
                    objs_.emplace_back(input_image);
                    concat::ConcatParam para = {};
                    auto input_shape = in->getShape();
                    in->get_shape(para.inShape);
                    outputs[0]->get_shape(para.outShape);
                    para.offset[0] = 0;
                    para.offset[1] = 0;
                    para.offset[2] = offset;
                    para.offset[3] = 0;
                    para.axis = 2;
                    offset += in->get_height();
                    submit_per_ds(pass_ds[ds_idx++], &para,
                                  UP_DIV(in_gpu_shape[0], 16),
                                  UP_DIV(in_gpu_shape[1], 16), in_gpu_shape[2]);
                } else if (axis_ + 4 - rank == 1) {
                    if (objs_.size() == 2) {
                        objs_.pop_back();
                    }
                    objs_.emplace_back(input_image);
                    auto input_shape = in->getShape();
                    concat::ConcatParam para = {};
                    in->get_shape(para.inShape);
                    outputs[0]->get_shape(para.outShape);
                    para.offset[0] = 0;
                    para.offset[1] = offset;
                    para.offset[2] = 0;
                    para.offset[3] = 0;
                    para.axis = 1;
                    offset += in->get_channel();
                    submit_per_ds(pass_ds[ds_idx++], &para,
                                  UP_DIV(in_gpu_shape[0], 16),
                                  UP_DIV(in_gpu_shape[1], 16), in_gpu_shape[2]);
                }
            });
        }
    }

    int axis_ = 1;
};
// Concat buffer op (fp32). Per-input submit: bind this input + the shared
// output, dispatch UP_DIV(in_total, 256).
class ConcatBuffer : public BufferFactory {
  public:
    explicit ConcatBuffer(int fp16)
        : BufferFactory(OpType::CONCAT,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(ConcatPC), fp16) {
        update_after_bind_ = true;
    }

    // out + the current pass's input.
    size_t bda_address_table_slots() const override { return 2; }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("axis") != attributes.end()) {
            axis_ = std::stol(attributes.at("axis"));
        }
    }
    bool has_host_side_effects() const override { return true; }

  private:
    // Build the int64-data pipeline lazily on first int64 execute. The int64
    // shader (concat_int64.comp) has the same descriptor layout (2x STORAGE)
    // and PC layout (ConcatPC) as the fp32 concat, so it builds from the same
    // types_/pc_size_; only the spv differs.
    void ensure_int64_pipeline() {
        if (pipeline_int64_)
            return;
        bool use_uab = update_after_bind_ &&
                       m_dev_->is_support_descriptor_update_after_bind();
        auto i64 = resolve_spv("buffer_concat_int64");
        pipeline_int64_ = std::make_unique<VulkanPipeline>(
            m_dev_->getLogicalDevice(), types_, pc_size_, i64.first, i64.second,
            use_uab, required_subgroup_size_);
        build_bda_table_module("buffer_concat_int64_bda", pc_size_, 2,
                               bda_i64_);
    }

    // Route the int64 path through the int64 GPU shader (concat_int64.comp).
    // Same per-input submit pattern as the fp32 path (bind output + one input,
    // dispatch that input's element count), but data/output are int64 SSBOs
    // (bound as ivec2[] in-shader). Eliminates the N x copyToCPU + copyToGPU
    // sync stalls (~1940ms/round, the #1 decode bottleneck). The output is
    // GPU-resident only (data_ NOT populated); downstream int64 CPU readers
    // (Reshape/Slice/Range/Split) call copyToCPU themselves to read it back,
    // the same way they consume the int64 Gather shader's GPU output.
    void
    gpuConcatInt64(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
                   const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                   const std::vector<int> &out_shape) {
        ensure_int64_pipeline();
        int rank = static_cast<int>(out_shape.size());

        auto output = core::as_tensor<int64_t>(outputs[0]);
        if (output->num_elements() != total_elems(out_shape)) {
            output->resize(out_shape);
        }
        auto out_buf = output->as_storage_buffer(m_dev_, m_cmd_);

        int n_inputs = static_cast<int>(inputs.size());

        // Duplicate-input fast path: all inputs are the same tensor object.
        // One descriptor set, one bind, one dispatch with pc.repeat = n_inputs.
        bool all_same = n_inputs >= 2;
        for (int i = 1; i < n_inputs && all_same; ++i) {
            if (inputs[i].get() != inputs[0].get()) {
                all_same = false;
            }
        }
        if (all_same) {
            auto in_shape = inputs[0]->getShape();
            int in_total = total_elems(in_shape);
            auto input = core::as_tensor<int64_t>(inputs[0]);
            auto in_buf = input->as_storage_buffer(m_dev_, nullptr);
            objs_.clear();
            objs_.emplace_back(out_buf);
            objs_.emplace_back(in_buf);

            ConcatPC pc{};
            pc.axis = axis_;
            pc.rank = rank;
            fill_dims(pc.inDims, in_shape);
            fill_dims(pc.outDims, out_shape);
            pc.offset = 0;
            pc.repeat = n_inputs;

            VkDescriptorSet ds = pipeline_int64_->allocDescriptorSets();
            if (!submit_bda_table_module(bda_i64_, &pc, UP_DIV(in_total, 256),
                                         1, 1)) {
                fillWriteDescriptorSets(ds);
                pipeline_int64_->updateDescriptorSets(writes_);
                m_cmd_->bind(*pipeline_int64_, ds);
                m_cmd_->push_constants(*pipeline_int64_,
                                       static_cast<uint32_t>(pc_size_), &pc);
                m_cmd_->dispatch(UP_DIV(in_total, 256), 1, 1);
                if (replay_enabled_) {
                    record_fingerprint(&pc, UP_DIV(in_total, 256), 1, 1);
                }
            }
            pipeline_int64_->freeDescriptorSets(ds);
        } else {
            std::vector<VkDescriptorSet> pass_ds(n_inputs);
            for (int i = 0; i < n_inputs; ++i) {
                pass_ds[i] = pipeline_int64_->allocDescriptorSets();
            }

            int offset = 0;
            for (int i = 0; i < n_inputs; ++i) {
                auto in_shape = inputs[i]->getShape();
                int in_total = total_elems(in_shape);
                auto input = core::as_tensor<int64_t>(inputs[i]);
                auto in_buf = input->as_storage_buffer(m_dev_, nullptr);

                objs_.clear();
                objs_.emplace_back(out_buf);
                objs_.emplace_back(in_buf);

                ConcatPC pc{};
                pc.axis = axis_;
                pc.rank = rank;
                fill_dims(pc.inDims, in_shape);
                fill_dims(pc.outDims, out_shape);
                pc.offset = offset;
                pc.repeat = 1;

                if (!submit_bda_table_module(bda_i64_, &pc,
                                             UP_DIV(in_total, 256), 1, 1)) {
                    fillWriteDescriptorSets(pass_ds[i]);
                    pipeline_int64_->updateDescriptorSets(writes_);
                    m_cmd_->bind(*pipeline_int64_, pass_ds[i]);
                    m_cmd_->push_constants(*pipeline_int64_,
                                           static_cast<uint32_t>(pc_size_),
                                           &pc);
                    m_cmd_->dispatch(UP_DIV(in_total, 256), 1, 1);
                    if (replay_enabled_) {
                        record_fingerprint(&pc, UP_DIV(in_total, 256), 1, 1);
                    }
                }
                offset += in_shape[axis_];
            }
            for (int i = 0; i < n_inputs; ++i) {
                pipeline_int64_->freeDescriptorSets(pass_ds[i]);
            }
        }
        // Flush the per-input shader writes to the output buffer so the next
        // level's GPU reader (e.g. Where's int64 path) sees them. The output's
        // readBarrier (from as_storage_buffer) tracked m_access_ as
        // SHADER_READ, which would make the next reader's barrier a no-op
        // READ->READ and skip the SHADER_WRITE visibility. (When the downstream
        // consumer read Y on CPU via copyToCPU, the sync submit+wait masked
        // this; a GPU consumer reads directly and needs the explicit flush.)
        if (out_buf) {
            out_buf->shaderWriteBarrier(m_cmd_->get());
        }
        // Phase 2: propagate the shape-meta side-channel. When any input
        // carries a shape_ssbo_ (it IS shape values), the concatenated output
        // is also shape values → tag the output's own SSBO as its shape_ssbo_.
        // Conservative: only propagates along the shape-meta chain. rank =
        // out_shape.size() (CPU-known from the concat-axis accumulation above).
        bool any_shape_meta = false;
        for (const auto &in : inputs) {
            if (in->has_shape_ssbo()) {
                any_shape_meta = true;
                break;
            }
        }
        if (any_shape_meta) {
            output->set_shape_ssbo(
                std::dynamic_pointer_cast<VulkanBuffer>(out_buf),
                static_cast<int>(out_shape.size()));
        }
    }

    // Host-shape mode: concatenate the int64 inputs on the host. In the
    // shape-meta chain the inputs are host-resident (Gather/Shape outputs,
    // int64 constants), so their copyToCPU is a free host-authoritative
    // early-return; a genuinely GPU-only input still reads back correctly.
    // The output carries authoritative host bytes and is mirrored to the GPU
    // (copyToGPUDeferred) for any GPU consumer.
    void
    cpuConcatInt64(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
                   const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                   const std::vector<int> &out_shape) {
        int rank = static_cast<int>(out_shape.size());
        int axis = axis_;
        if (axis < 0) {
            axis += rank;
        }
        int outer = 1, inner = 1;
        for (int i = 0; i < axis; ++i) {
            outer *= out_shape[i];
        }
        for (int i = axis + 1; i < rank; ++i) {
            inner *= out_shape[i];
        }
        int out_axis = out_shape[axis];

        auto output = core::as_tensor<int64_t>(outputs[0]);
        if (output->num_elements() != total_elems(out_shape)) {
            output->resize(out_shape);
        }
        std::vector<int64_t> out(static_cast<size_t>(outer) * out_axis * inner,
                                 0);
        int axis_off = 0;
        for (const auto &in : inputs) {
            auto in_shape = in->getShape();
            int in_axis = in_shape[axis];
            auto t = core::as_tensor<int64_t>(in);
            t->copyToCPU(m_cmdpool_);
            for (int o = 0; o < outer; ++o) {
                for (int a = 0; a < in_axis; ++a) {
                    size_t dst =
                        (static_cast<size_t>(o) * out_axis + (axis_off + a)) *
                        inner;
                    size_t src = (static_cast<size_t>(o) * in_axis + a) * inner;
                    for (int i = 0; i < inner; ++i) {
                        out[dst + i] = (*t)[src + i];
                    }
                }
            }
            axis_off += in_axis;
        }
        output->fillToCPU(out);
        objs_.emplace_back(output->as_storage_buffer(m_dev_, m_cmd_));
        output->copyToGPUDeferred(m_cmd_);
        output->set_host_authoritative();
        // Preserve the Phase 2 shape-meta side-channel propagation (only along
        // the shape-value chain).
        for (const auto &in : inputs) {
            if (in->has_shape_ssbo()) {
                output->set_shape_ssbo(
                    std::dynamic_pointer_cast<VulkanBuffer>(
                        output->as_storage_buffer(m_dev_, m_cmd_)),
                    rank);
                break;
            }
        }
    }

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // The float paths record a dispatch only: no host work to skip, so a
        // segment may replay them. The int64 branch below states its own
        // answer (its CPU form does a host strided copy). Leaving this at the
        // conservative type answer made every float Concat — including the
        // per-round mrope_static one — force its level to re-record.
        set_did_host_work_last_round(false);
        int rank = static_cast<int>(inputs[0]->num_dims());
        if (axis_ < 0) {
            axis_ += rank;
        }
        std::vector<int> out_shape = inputs[0]->getShape();
        for (size_t i = 1; i < inputs.size(); ++i) {
            auto s = inputs[i]->getShape();
            out_shape[axis_] += s[axis_];
        }

        // Fail closed on a <= 1-byte payload on any input or the output: the
        // word-mover concat has no byte build (see
        // core::require_word_movable_elem), so an fp8/int8/bool concat would
        // mis-slice silently. int64 is fine — it has its own concat_int64 path
        // below.
        for (const auto &in : inputs) {
            core::require_word_movable_elem(in->elem_kind(), "Concat");
        }
        core::require_word_movable_elem(outputs[0]->elem_kind(), "Concat");

        // int64 concat: GPU shader path (concat_int64.comp). Previously this
        // was a synchronous CPU path (copyToCPU per input + host strided-copy
        // loop + copyToGPU = N+1 sync stalls, ~1940ms/round — the #1 decode
        // bottleneck after Shape/Gather were GPU-ified). The GPU dispatch
        // records into the level command buffer with no stall.
        //
        // host_shape mode routes small int64 concats to the CPU path because
        // for host-authoritative inputs (shape vectors filled at load time)
        // copyToCPU is a no-op and a host strided copy beats a GPU dispatch.
        // But that only holds when EVERY input is host-authoritative: a
        // non-authoritative input (e.g. a GPU-resident Expand output feeding
        // the rotary position_ids Concat) forces a real GPU->CPU readback per
        // input (~1.3ms submit+wait each), so a 3-input Concat costs ~3.9ms
        // vs ~0.3ms on the GPU shader. Gate the CPU path to all-inputs-
        // authoritative; otherwise fall through to the GPU shader which needs
        // no readback. ( rotary_emb/Concat_1 and /Concat_3 — the MRoPE
        // position_ids assembly — are the case that motivated this: their
        // Unsqueeze inputs alias GPU Expand outputs, so they are NOT
        // host-authoritative and must take the GPU path. )
        if (inputs[0]->dtype() == typeid(int64_t)) {
            bool all_host_auth = true;
            for (const auto &in : inputs) {
                if (!in->get_host_authoritative()) {
                    all_host_auth = false;
                    break;
                }
            }
            // The CPU concat path re-reads and re-concatenates on the host
            // every round (its inputs are host-authoritative, so the copyToCPU
            // is free, but the strided copy itself is host work a replay
            // skips). The GPU shader path records a dispatch only.
            set_did_host_work_last_round(host_shape_enabled() &&
                                         all_host_auth);
            if (host_shape_enabled() && all_host_auth) {
                cpuConcatInt64(inputs, outputs, out_shape);
                return;
            }
            gpuConcatInt64(inputs, outputs, out_shape);
            return;
        }

        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total_elems(out_shape)) {
                output->resize(out_shape);
            }
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        // keep the output obj at objs_[0]; each input submit replaces objs_[1]
        auto out_buf = std::dynamic_pointer_cast<VulkanBuffer>(objs_[0]);

        int n_inputs = static_cast<int>(inputs.size());

        // Duplicate-input fast path: Concat(x, x, ...) where every input is the
        // SAME tensor object. One bind + one dispatch writes all `n_inputs`
        // copies via the shader's `repeat` loop (one shader dispatch instead of
        // N). out_shape already accumulated shape[axis] per input, so it is
        // N*in_axis as required.
        bool all_same = n_inputs >= 2;
        for (int i = 1; i < n_inputs && all_same; ++i) {
            if (inputs[i].get() != inputs[0].get()) {
                all_same = false;
            }
        }
        if (all_same) {
            int in_total = total_elems(inputs[0]->getShape());
            dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                // objs_ is [out_buf]; bind_ssbo appends the single input ->
                // [out_buf, in_buf].
                bind_ssbo<T>(inputs[0], /*is_output=*/false);
            });
            ConcatPC pc{};
            pc.axis = axis_;
            pc.rank = rank;
            fill_dims(pc.inDims, inputs[0]->getShape());
            fill_dims(pc.outDims, out_shape);
            pc.offset = 0;
            pc.repeat = n_inputs;
            int nthreads = (fp16_ != 0) ? (in_total + 1) / 2 : in_total;
            submit_per_ds(passDescriptorSet(0), &pc, UP_DIV(nthreads, 256), 1,
                          1);
            return;
        }

        std::vector<VkDescriptorSet> pass_ds(n_inputs);
        for (int i = 0; i < n_inputs; ++i) {
            pass_ds[i] = passDescriptorSet(i);
        }

        int offset = 0;
        for (int i = 0; i < n_inputs; ++i) {
            int in_total = total_elems(inputs[i]->getShape());
            dispatch_by_dtype(inputs[i]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                // replace objs_[1] with this input's buffer
                if (objs_.size() > 1) {
                    objs_[1] = nullptr;
                }
                auto in_buf = bind_ssbo<T>(inputs[i], /*is_output=*/false);
                // re-seat objs_[1] (bind_ssbo appends; pop the output slot)
                (void)in_buf;
            });
            // bind_ssbo appended the input at objs_.back(); we want the
            // layout [output, input]. Trim back to exactly 2 in the right
            // order.
            std::vector<std::shared_ptr<VulkanResource>> ordered = {
                out_buf, objs_.back()};
            objs_ = ordered;

            ConcatPC pc{};
            pc.axis = axis_;
            pc.rank = rank;
            fill_dims(pc.inDims, inputs[i]->getShape());
            fill_dims(pc.outDims, out_shape);
            pc.offset = offset;
            pc.repeat = 1;
            // fp16 packs two elements per uint word; dispatch one thread per
            // input word (the fp16 shader writes each output word once).
            int nthreads = (fp16_ != 0) ? (in_total + 1) / 2 : in_total;
            submit_per_ds(pass_ds[i], &pc, UP_DIV(nthreads, 256), 1, 1);
            offset += static_cast<int>(inputs[i]->getShape()[axis_]);
        }
    }

    int axis_ = 1;

    // int64-data GPU path state. Lazily built on first int64 execute.
    std::unique_ptr<VulkanPipeline> pipeline_int64_;
    BdaTableModule bda_i64_;
};

// PIMPL façade: buffer SSBO impl when backend_buffer is set, else image.
class Concat : public PimplFacade {
  public:
    Concat(int fp16, bool backend_buffer) : PimplFacade(OpType::CONCAT) {
        impl_ = backend_buffer ? std::unique_ptr<Operator>(
                                     std::make_unique<ConcatBuffer>(fp16))
                               : std::make_unique<ConcatImage>();
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_CONCAT_HPP_
