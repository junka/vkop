// Copyright 2025 @junka
#ifndef OPS_SPLIT_HPP_
#define OPS_SPLIT_HPP_

#include <array>
#include <cstdlib>
#include <cstring>

#include "ops/BufferBase.hpp"
#include "ops/Operator.hpp"
#include "ops/PimplFacade.hpp"
namespace vkop {
namespace ops {
namespace split {

struct GpuSplitParam {
    ivec4 inShape;
    ivec4 outShape;
    int split; // offset
    int axis;
};
} // namespace split

class SplitImage : public Operator {
  public:
    explicit SplitImage()
        : Operator(OpType::SPLIT,
                   {
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                   },
                   sizeof(split::GpuSplitParam)) {
        update_after_bind_ = true;
        para_.split = 0;
    }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("axis") != attributes.end()) {
            para_.axis = std::stoi(attributes.at("axis"));
        }
        if (attributes.find("num_outputs") != attributes.end()) {
            num_outputs_ = std::stoi(attributes.at("num_outputs"));
        }
        // ONNX's `split` attribute; see SplitBuffer::setAttribute for why
        // ignoring it is a silent wrong answer (the even-division fallback).
        if (attributes.find("split") != attributes.end()) {
            split_attr_ = parse_attr_list<int>(attributes.at("split"));
        }
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        int rank = inputs[0]->num_dims();
        if (para_.axis < 0) {
            para_.axis += rank;
        }
        if (num_outputs_ == 0) {
            num_outputs_ = static_cast<int>(outputs.size());
        }
        int tosplit = inputs[0]->getShape()[para_.axis];
        std::vector<std::shared_ptr<VulkanResource>> output_images;
        std::vector<int64_t> split_vec;
        if (inputs.size() > 1) {
            auto split = core::as_tensor<int64_t>(inputs[1]);
            // The split input may be GPU-resident only (produced by the int64
            // Concat/Gather GPU shader in a prior level); read back before the
            // direct (*split)[i] access. No-op if host-only.
            split->copyToCPU(m_cmdpool_);
            split_vec.resize(split->num_elements());
            for (size_t i = 0; i < split_vec.size(); i++) {
                split_vec[i] = (*split)[i];
            }
        } else if (!split_attr_.empty()) {
            int64_t sum = 0;
            for (int v : split_attr_) sum += v;
            if (sum != tosplit) {
                throw std::runtime_error(
                    "Split: the `split` attribute sums to " +
                    std::to_string(sum) + " but axis " +
                    std::to_string(para_.axis) + " is " +
                    std::to_string(tosplit));
            }
            split_vec.assign(split_attr_.begin(), split_attr_.end());
        } else {
            split_vec.resize(num_outputs_);
            int base = tosplit / num_outputs_;
            int rem  = tosplit % num_outputs_;
            for (int i = 0; i < num_outputs_; i++) {
                split_vec[i] = base + (i < rem ? 1 : 0);
            }
        }
        for (int i = 0; i < num_outputs_; i++) {
            dispatch_by_dtype(outputs[i]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                auto output = core::as_tensor<T>(outputs[i]);
                auto shape = inputs[0]->getShape();
                shape[para_.axis] = static_cast<int>(split_vec[i]);
                if (output->num_elements() != total_elems(shape)) {
                    output->resize(shape);
                }
                auto output_image = output->as_output_image(m_dev_, m_cmd_);
                if (i == 0) {
                    objs_.emplace_back(output_image);
                }
                output_images.emplace_back(output_image);
            });
        }
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto input = core::as_tensor<T>(inputs[0]);
            auto input_image = input->as_input_image(m_dev_, m_cmd_);
            objs_.emplace_back(input_image);
        });

        para_.axis = para_.axis + 4 - rank;
        if (rank == 4 || rank == 3) {
            inputs[0]->get_shape(para_.inShape);
            outputs[0]->get_shape(para_.outShape);
        }
        // Each submit needs its own descriptor set to avoid cross-pass
        // binding interference on drivers like Intel ANV.
        std::vector<VkDescriptorSet> pass_ds(num_outputs_);
        for (int i = 0; i < num_outputs_; i++) {
            pass_ds[i] = allocPassDescriptorSet();
        }
        para_.split = 0;
        for (int i = 0; i < num_outputs_; i++) {
            para_.outShape[para_.axis] =
                outputs[i]->getShape()[para_.axis - 4 + rank];

            auto gpushape = outputs[i]->getGPUShape();
            objs_[0] = output_images[i];
            submit_per_ds(pass_ds[i], &para_, UP_DIV(gpushape[0], 16),
                          UP_DIV(gpushape[1], 16), gpushape[2]);
            para_.split += outputs[i]->getShape()[para_.axis - 4 + rank];
        }
        for (int i = 0; i < num_outputs_; i++) {
            freePassDescriptorSet(pass_ds[i]);
        }
    }

    int num_outputs_ = 0;
    // ONNX's `split` attribute (empty when the extents arrive as inputs[1]).
    std::vector<int> split_attr_;
    split::GpuSplitParam para_;
};
// Split buffer op (fp32). Per-output submit: bind the shared input + this
// output, dispatch UP_DIV(out_total, 256).
class SplitBuffer : public BufferFactory {
  public:
    explicit SplitBuffer(int fp16)
        : BufferFactory(OpType::SPLIT,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(SplitPC)) {
        update_after_bind_ = true;
        fp16_ = fp16;
    }

    // output + input (one pass per output).
    size_t bda_address_table_slots() const override { return 2; }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("axis") != attributes.end()) {
            axis_ = std::stoi(attributes.at("axis"));
        }
        if (attributes.find("num_outputs") != attributes.end()) {
            num_outputs_ = std::stoi(attributes.at("num_outputs"));
        }
        // ONNX's `split` attribute: the per-output extents along `axis`, as a
        // constant. Dropping it did not fail -- the else branch below divides
        // the axis evenly -- so an uneven split (q/k/v at 2048/2048/6144 out of
        // 10240) silently became 44374/44373/44373. Measured on Qwen3.5-27B,
        // whose 48 Split nodes are ALL attribute-form with a single input:
        // LinearAttention then read q/k/v from the wrong offsets and its output
        // came back exactly zero.
        if (attributes.find("split") != attributes.end()) {
            split_attr_ = parse_attr_list<int>(attributes.at("split"));
        }
    }
    bool has_host_side_effects() const override { return true; }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // Host work here is the split-size vector readback (inputs[1] is a
        // tiny int64 tensor read through copyToCPU every round); the piece
        // copies themselves are GPU dispatches (zero-copy alias or split.comp).
        set_did_host_work_last_round(inputs.size() > 1);
        int rank = static_cast<int>(inputs[0]->num_dims());
        if (axis_ < 0) {
            axis_ += rank;
        }
        if (num_outputs_ == 0) {
            num_outputs_ = static_cast<int>(outputs.size());
        }
        int tosplit = inputs[0]->getShape()[axis_];
        std::vector<int64_t> split_vec;
        if (inputs.size() > 1) {
            auto split = core::as_tensor<int64_t>(inputs[1]);
            split->copyToCPU(m_cmdpool_);
            split_vec.resize(split->num_elements());
            for (size_t i = 0; i < split_vec.size(); ++i) {
                split_vec[i] = (*split)[i];
            }
        } else if (!split_attr_.empty()) {
            // The attribute form carries the same numbers as the input form;
            // only one of the three sources is ever populated. Its extents must
            // still add up to the axis, or the pieces would address past the
            // input.
            int64_t sum = 0;
            for (int v : split_attr_) sum += v;
            if (sum != tosplit) {
                throw std::runtime_error(
                    "Split: the `split` attribute sums to " +
                    std::to_string(sum) + " but axis " +
                    std::to_string(axis_) + " is " + std::to_string(tosplit));
            }
            split_vec.assign(split_attr_.begin(), split_attr_.end());
        } else {
            split_vec.resize(num_outputs_);
            int base = tosplit / num_outputs_;
            int rem  = tosplit % num_outputs_;
            for (int i = 0; i < num_outputs_; ++i) {
                split_vec[i] = base + (i < rem ? 1 : 0);
            }
        }

        auto in_shape = inputs[0]->getShape();
        // Fail closed on a <= 1-byte payload: no byte build in this mover.
        core::require_word_movable_elem(inputs[0]->elem_kind(), "Split");
        for (const auto &o : outputs) {
            core::require_word_movable_elem(o->elem_kind(), "Split");
        }

        // Zero-copy fast path: a Split carves the input into contiguous blocks
        // whenever every dimension BEFORE the split axis is 1 (there is no
        // outer stride walked between pieces, so the input is effectively a 2-D
        // [axis_size, inner] matrix split along its rows). axis 0 always
        // qualifies (empty prefix); so does e.g. [1,1,4,8] split on axis 2.
        // Each output then binds the input's VkBuffer at its block's byte
        // offset instead of dispatching split.comp. Any real outer dim
        // interleaves the pieces -> a real gather, and falls through to the
        // dispatch below. Requires a GPU input and every block offset to
        // satisfy the device alignment + fp16 word parity.
        int prefix = 1;
        for (int d = 0; d < axis_; ++d) {
            prefix *= in_shape[d];
        }
        if (prefix == 1 && static_cast<int>(in_shape.size()) == rank) {
            size_t esz = (inputs[0]->dtype() == typeid(uint16_t))
                             ? sizeof(uint16_t)
                             : sizeof(float);
            VkDeviceSize inner = 1;
            for (int d = axis_ + 1; d < rank; ++d) {
                inner *= static_cast<VkDeviceSize>(in_shape[d]);
            }
            VkDeviceSize align = m_dev_->minStorageBufferOffsetAlignment();
            bool offs_ok = true;
            VkDeviceSize off_elems = 0;
            for (int i = 0; i < num_outputs_; ++i) {
                if (!offset_view_aligned(off_elems * esz, align)) {
                    offs_ok = false;
                    break;
                }
                off_elems += static_cast<VkDeviceSize>(split_vec[i]) * inner;
            }
            if (offs_ok) {
                std::shared_ptr<VulkanBuffer> src_buff;
                dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
                    using T = decltype(dummy);
                    auto src = core::as_tensor<T>(inputs[0]);
                    if (!src->has_gpu_buffer()) {
                        return;
                    }
                    src_buff = std::dynamic_pointer_cast<VulkanBuffer>(
                        src->as_storage_buffer(m_dev_, m_cmd_));
                });
                if (src_buff) {
                    VkDeviceSize block_elems = 0;
                    for (int i = 0; i < num_outputs_; ++i) {
                        auto out_shape = in_shape;
                        out_shape[axis_] = static_cast<int>(split_vec[i]);
                        int out_total = total_elems(out_shape);
                        dispatch_by_dtype(outputs[i]->dtype(), [&](auto d2) {
                            using T = decltype(d2);
                            auto output = core::as_tensor<T>(outputs[i]);
                            if (output->num_elements() != out_total) {
                                output->resize(out_shape);
                            }
                            output->alias_storage_buffer_range(
                                src_buff, block_elems * esz,
                                static_cast<VkDeviceSize>(out_total) * esz,
                                m_cmd_);
                        });
                        block_elems +=
                            static_cast<VkDeviceSize>(split_vec[i]) * inner;
                    }
                    return;
                }
            }
        }

        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[0], /*is_output=*/false);
        });
        auto in_buf = std::dynamic_pointer_cast<VulkanBuffer>(objs_[0]);

        // Bind every output up front; both paths below address them by index.
        std::vector<std::shared_ptr<VulkanResource>> out_bufs;
        out_bufs.reserve(num_outputs_);
        for (int i = 0; i < num_outputs_; ++i) {
            auto out_shape = in_shape;
            out_shape[axis_] = static_cast<int>(split_vec[i]);
            dispatch_by_dtype(outputs[i]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                auto output = core::as_tensor<T>(outputs[i]);
                if (output->num_elements() != total_elems(out_shape)) {
                    output->resize(out_shape);
                }
                bind_ssbo<T>(outputs[i], /*is_output=*/true);
            });
            out_bufs.push_back(objs_.back());
        }

        if (try_multi_dispatch(inputs[0], in_buf, out_bufs, in_shape,
                               split_vec)) {
            return;
        }

        std::vector<VkDescriptorSet> pass_ds(num_outputs_);
        for (int i = 0; i < num_outputs_; ++i) {
            pass_ds[i] = allocPassDescriptorSet();
        }

        int split_offset = 0;
        for (int i = 0; i < num_outputs_; ++i) {
            auto out_shape = in_shape;
            out_shape[axis_] = static_cast<int>(split_vec[i]);
            int out_total = total_elems(out_shape);
            // layout [output, input] — matches split.comp (binding 0 =
            // uOutput writeonly, binding 1 = uInput readonly). The previous
            // {input, output} order bound the input as the write target,
            // clobbering the producer's output (e.g. the qkv Transpose).
            std::vector<std::shared_ptr<VulkanResource>> ordered = {
                out_bufs[i], in_buf};
            objs_ = ordered;

            SplitPC pc{};
            pc.axis = axis_;
            pc.rank = rank;
            fill_dims(pc.inDims, in_shape);
            fill_dims(pc.outDims, out_shape);
            pc.split = split_offset;
            // fp16 packs 2 half/uint word: one thread per output word.
            int nthreads = (fp16_ != 0) ? (out_total + 1) / 2 : out_total;
            submit_per_ds(pass_ds[i], &pc, UP_DIV(nthreads, 256), 1, 1);
            split_offset += static_cast<int>(split_vec[i]);
        }
        for (int i = 0; i < num_outputs_; ++i) {
            freePassDescriptorSet(pass_ds[i]);
        }
    }

    // One dispatch for up to four pieces (buffer/split_multi.comp). Returns
    // false -- and records nothing -- when the module is absent from the
    // model's archive (an older .vkopbin), VKOP_SPLIT_MULTI=0, the split has
    // > 4 pieces, or the element is not 2 or 4 bytes; the caller then runs the
    // per-output passes.
    struct SplitMultiPC {
        int outer, axis_len, inner, nout, half_, pad0, pad1, pad2;
        int offs[8];
    };
    bool try_multi_dispatch(
        const std::shared_ptr<core::ITensor> &input,
        const std::shared_ptr<VulkanResource> &in_buf,
        const std::vector<std::shared_ptr<VulkanResource>> &out_bufs,
        const std::vector<int> &in_shape,
        const std::vector<int64_t> &split_vec) {
        const int n = static_cast<int>(out_bufs.size());
        if (n < 1 || n > 4) return false;
        if (!multi_tried_) {
            multi_tried_ = true;
            const char *e = std::getenv("VKOP_SPLIT_MULTI");
            if (!(e && std::strcmp(e, "0") == 0)) {
                try {
                    auto spv = resolve_spv("buffer_split_multi");
                    const bool uab =
                        update_after_bind_ &&
                        m_dev_->is_support_descriptor_update_after_bind();
                    multi_pipeline_ = std::make_unique<VulkanPipeline>(
                        m_dev_->getLogicalDevice(),
                        std::vector<VkDescriptorType>(
                            5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                        sizeof(SplitMultiPC), spv.first, spv.second, uab,
                        required_subgroup_size_, pipeline_cache_);
                } catch (const std::exception &) {
                    multi_pipeline_.reset();  // older archive: per-output path
                }
            }
        }
        if (!multi_pipeline_) return false;
        size_t esz = 0;
        if (input->dtype() == typeid(uint16_t)) esz = 2;
        else if (input->dtype() == typeid(float) ||
                 input->dtype() == typeid(int)) esz = 4;
        if (esz == 0) return false;
        for (const auto &b : out_bufs)
            if (!b || b->getResourceType() != ResourceType::VK_BUFFER)
                return false;
        if (!in_buf || in_buf->getResourceType() != ResourceType::VK_BUFFER)
            return false;

        SplitMultiPC pc{};
        pc.outer = 1;
        for (int d = 0; d < axis_; ++d) pc.outer *= in_shape[d];
        pc.axis_len = in_shape[axis_];
        pc.inner = 1;
        for (size_t d = axis_ + 1; d < in_shape.size(); ++d)
            pc.inner *= in_shape[d];
        pc.nout = n;
        pc.half_ = esz == 2 ? 1 : 0;
        int64_t words = 0;
        int off = 0;
        for (int i = 0; i < n; ++i) {
            pc.offs[i] = off;
            off += static_cast<int>(split_vec[i]);
            const int64_t total = static_cast<int64_t>(pc.outer) *
                                  split_vec[i] * pc.inner;
            words += esz == 2 ? (total + 1) / 2 : total;
        }
        pc.offs[n] = off;
        if (words == 0) return false;

        // Binding order matches split_multi.comp; unused slots repeat out0.
        objs_ = {out_bufs[0], in_buf, n > 1 ? out_bufs[1] : out_bufs[0],
                 n > 2 ? out_bufs[2] : out_bufs[0],
                 n > 3 ? out_bufs[3] : out_bufs[0]};
        if (!multi_ds_[m_id_])
            multi_ds_[m_id_] = multi_pipeline_->allocDescriptorSets();
        std::vector<VkWriteDescriptorSet> writes(objs_.size());
        for (size_t i = 0; i < objs_.size(); ++i) {
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = multi_ds_[m_id_];
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = std::get<VkDescriptorBufferInfo *>(
                objs_[i]->getDescriptorInfo());
        }
        multi_pipeline_->updateDescriptorSets(writes);
        m_cmd_->bind(*multi_pipeline_, multi_ds_[m_id_]);
        m_cmd_->push_constants(*multi_pipeline_,
                               static_cast<uint32_t>(sizeof(pc)), &pc);
        // objs_ above is also what the replay fingerprint hashes.
        dispatch_and_record(
            static_cast<int>(UP_DIV(words, static_cast<int64_t>(256))), 1, 1,
            &pc, sizeof(pc));
        return true;
    }

    int axis_ = 1;
    int num_outputs_ = 0;
    // The ONNX `split` attribute, empty when the graph passes the extents as a
    // second input instead. Checked before the even-division fallback, which is
    // only correct for an equal split.
    std::vector<int> split_attr_;
    std::unique_ptr<VulkanPipeline> multi_pipeline_;
    std::array<VkDescriptorSet, vkop::kInflight> multi_ds_{};
    bool multi_tried_ = false;
};

// PIMPL façade: buffer SSBO impl when backend_buffer is set, else image.
class Split : public PimplFacade {
  public:
    Split(int fp16, bool backend_buffer) : PimplFacade(OpType::SPLIT) {
        impl_ =
            backend_buffer
                ? std::unique_ptr<Operator>(std::make_unique<SplitBuffer>(fp16))
                : std::make_unique<SplitImage>();
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_SPLIT_HPP_
