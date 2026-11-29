// Copyright 2025 @junka
#ifndef OPS_TOPK_HPP_
#define OPS_TOPK_HPP_

#include "core/Tensor.hpp"
#include "ops/Operator.hpp"
#include <cassert>
#include <memory>
#include <vector>

namespace vkop {
namespace ops {

namespace topk {
struct alignas(16) GpuTopkParam {
    ivec4 inShape;
    int k;
    int axis;
    int largest;
    int sorted;
    int init;
    int fp16;
    // 1 = write softmax(row) at the top-k positions instead of the raw
    // values (an MoE router's Softmax -> TopK, fused by the converter's
    // fuse_softmax_topk). Single pass only; see execute().
    int softmax;
};
} // namespace topk

// SSBO-only op: multi-pass bitonic TopK. Uses per-pass descriptor sets to
// avoid Intel ANV descriptor-update interference.
class Topk : public Operator {
  public:
    // Single-impl op: always the SSBO path (no image twin).
    bool uses_buffer_backend() const override { return true; }

    explicit Topk(int fp16 = 0)
        : Operator(OpType::TOPK,
                   {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                   sizeof(topk::GpuTopkParam), fp16) {
        update_after_bind_ = true;

        para_.k = 1;
        para_.axis = -1;
        para_.largest = 1;
        para_.sorted = 1;
        para_.fp16 = fp16_;
        para_.softmax = 0;

        if (fp16_ == 1) {
            tempvalue1_ = std::make_shared<core::Tensor<uint16_t>>();
            tempvalue2_ = std::make_shared<core::Tensor<uint16_t>>();
        } else {
            tempvalue1_ = std::make_shared<core::Tensor<float>>();
            tempvalue2_ = std::make_shared<core::Tensor<float>>();
        }
        tempindex1_ = std::make_unique<core::Tensor<int>>();
        tempindex2_ = std::make_unique<core::Tensor<int>>(true);
    }

    // indices, values, index operand, input.
    size_t bda_address_table_slots() const override { return 4; }

    ~Topk() override {
        tempvalue1_.reset();
        tempvalue2_.reset();
    };

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("K") != attributes.end()) {
            para_.k = std::stol(attributes.at("K"));
        } else if (attributes.find("k") != attributes.end()) {
            para_.k = std::stol(attributes.at("k"));
        }
        attr_k_ = para_.k;

        if (attributes.find("largest") != attributes.end()) {
            para_.largest = std::stol(attributes.at("largest"));
        }
        if (attributes.find("sorted") != attributes.end()) {
            para_.sorted = std::stol(attributes.at("sorted"));
        }
        if (attributes.find("axis") != attributes.end()) {
            para_.axis = std::stol(attributes.at("axis"));
        }
        attr_axis_ = para_.axis;
        if (attributes.find("softmax") != attributes.end()) {
            para_.softmax = std::stol(attributes.at("softmax")) != 0 ? 1 : 0;
        }
    }

  private:
    static int compute_passes(int data_size, int K) {
        if (data_size <= 256) {
            return 1;
        }
        int passes = 1;

        while (data_size > 256) {
            data_size = K * UP_DIV(data_size, 256);
            passes++;
        }
        return passes;
    }

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {

        // execute() rewrites para_.k (rounded up to even for fp16) and
        // para_.axis (renumbered for the flattened 2-D view) for the kernel.
        // Restore the ONNX attribute values first: a registered post-process
        // runs every Run(), and carrying the rewritten values into the next
        // round made a rank-3 logits input throw ("rank 3, axis 1") and turned
        // k=1 into k=2 with no row pad, so the last index read back was the
        // runner-up of the last row instead of its argmax.
        para_.k = attr_k_;
        para_.axis = attr_axis_;
        auto inshape = inputs[0]->getShape();
        int rank = inputs[0]->num_dims();
        // RegisterPostProcess callers hand the op a rank-N tensor whose
        // semantic axis is the last one (the LLM's terminal (1, q, vocab)
        // logits). Flatten the leading dims into rows so the rank-2 kernel
        // contract holds; reshape_view preserves the element count, and a
        // terminal output has no other consumer that would observe the
        // flattened view.
        //
        // The flattening is only equivalent when the top-k runs along the LAST
        // axis: {..., rows, last} -> {rows, last} keeps "the last axis"
        // meaning the same thing, but any other axis is renumbered by it (a
        // rank-3 axis 1 becomes axis 1 of a 2-D view, i.e. the last axis).
        // The old code flattened unconditionally, so such an input was
        // silently reduced along the wrong axis instead of being refused.
        const int rank_axis = para_.axis < 0 ? para_.axis + rank : para_.axis;
        if (rank > 2) {
            if (rank_axis != rank - 1) {
                throw std::runtime_error(
                    "TopK: only a rank-2 input, or a rank-N input whose axis "
                    "is the last one, is implemented (got rank " +
                    std::to_string(rank) + ", axis " +
                    std::to_string(para_.axis) + ")");
            }
            int64_t rows = 1;
            for (int i = 0; i < rank - 1; ++i) {
                rows *= inshape[i];
            }
            std::vector<int> flat = {static_cast<int>(rows),
                                     inshape[rank - 1]};
            inputs[0]->reshape_view(flat);
            inshape = inputs[0]->getShape();
            rank = inputs[0]->num_dims();
        }
        int axis = para_.axis < 0 ? para_.axis + rank : para_.axis;
        // The indices output is written as int32 (tempindex*_ are
        // core::Tensor<int>) and the runtime's output-dtype inference has no
        // TOPK branch, so an indices tensor of any other width would reach
        // as_tensor<int> below as a null pointer and be dereferenced. ONNX's
        // default is int64 indices, which this kernel cannot write at all.
        if (outputs.size() < 2) {
            throw std::runtime_error(
                "TopK: expected a values and an indices output");
        }
        if (outputs[1]->dtype() != typeid(int)) {
            throw std::runtime_error(
                std::string("TopK: the indices output must be int32, got ") +
                core::elem_name(outputs[1]->elem_kind()) +
                " (ONNX's default int64 indices cannot be written by this "
                "kernel)");
        }
        // topk.comp only branches on axis==0 and axis==1 of a 2-D view
        // (uParam.inShape.x/.y); any other axis silently writes nothing.
        // (This used to be an assert, i.e. a no-op in a release build.)
        if (rank != 2 || axis < 0 || axis > 1) {
            throw std::runtime_error(
                std::string("TopK: only a rank-2 input with axis 0 or 1 is "
                            "implemented (got rank ") +
                std::to_string(rank) + ", axis " + std::to_string(axis) + ")");
        }
        assert(para_.k < 256);
        int original_k = para_.k;
        if (fp16_ == 1 && para_.k % 2 != 0) {
            para_.k = UP_DIV(para_.k, 2) * 2;
        }
        int row_pad = para_.k - original_k;

        auto outshape = inshape;
        outshape[axis] = para_.k;

        size_t want_elems = 1;
        for (int d : outshape) {
            want_elems *= static_cast<size_t>(d);
        }
        // A pre-allocated graph output (the MoE router's top-k ids/values
        // are declared graph outputs for the M1 readback) arrives with the
        // file's sanitized placeholder dims ([1, K]) — size 4, not 0. The
        // old size()==0 check skipped the resize and the kernel wrote the
        // real [rows, K] over a K-element buffer: heap corruption, and every
        // token after the first read garbage routing weights.
        //
        // Compare ELEMENT counts, not size(): size() is in BYTES. fp16 k=1
        // collides for EVERY row count, not by coincidence: k is rounded up
        // to 2, so the required output is {rows,2} = 2*rows elements, while
        // the caller's placeholder {rows,1} fp16 tensor is 2*rows BYTES. The
        // two numbers are always equal, the resize never ran, and the buffer
        // stayed sized for the placeholder -- the kernel then wrote 2 halves
        // per row past it, so the last row read back as zeros (and more rows
        // would have been overrun outright). fp32 never collides because
        // sizeof(float) != 1.
        std::shared_ptr<VulkanBuffer> output_value = nullptr;
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto t) {
            using T = decltype(t);
            auto outputvalue = core::as_tensor<T>(outputs[0]);
            if (static_cast<size_t>(outputvalue->num_elements()) !=
                want_elems) {
                outputvalue->resize(outshape);
            }
            output_value = outputvalue->as_storage_buffer(m_dev_);
        });

        auto outputindex = core::as_tensor<int>(outputs[1]);
        if (static_cast<size_t>(outputindex->num_elements()) != want_elems) {
            outputindex->resize(outshape);
        }
        auto output_index = outputindex->as_storage_buffer(m_dev_);

        int data_size = inshape[axis];
        int round = compute_passes(data_size, para_.k);
        // softmax=1 normalizes over the row the kernel holds in shared
        // memory, so the whole row must be one workgroup's: a later pass
        // would see only the survivors of the first and divide by their sum.
        // `largest` too -- the probabilities of the SMALLEST logits are not
        // what a router's Softmax -> TopK selects.
        if (para_.softmax != 0 && (round != 1 || para_.largest == 0 ||
                                   axis != rank - 1)) {
            throw std::runtime_error(
                "TopK softmax=1 needs largest=1 over the last axis of at "
                "most 256 values (got " + std::to_string(data_size) +
                " values, largest=" + std::to_string(para_.largest) + ")");
        }
        for (int i = 0; i < rank; i++) {
            para_.inShape[i] = inshape[i];
        }
        para_.axis = axis;

        outshape[axis] = para_.k * UP_DIV(data_size, 256);

        std::shared_ptr<VulkanBuffer> tmpvalue1 = nullptr;
        std::shared_ptr<VulkanBuffer> tmpvalue2 = nullptr;
        dispatch_by_dtype(tempvalue1_->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto temp1 = core::as_tensor<T>(tempvalue1_);
            auto temp2 = core::as_tensor<T>(tempvalue2_);
            // Size the scratch to THIS round's rows. Sizing it once on the
            // first call let a later, taller input (a longer multi-turn
            // prefill after a decode) write past the first round's buffers.
            if (temp1->getShape() != outshape) {
                temp1->resize(outshape);
                temp2->resize(outshape);
                tempindex1_->resize(outshape);
            }
            if (tempindex2_->getShape() != inshape) {
                tempindex2_->resize(inshape);
            }
            tmpvalue1 = temp1->as_storage_buffer(m_dev_);
            tmpvalue2 = temp2->as_storage_buffer(m_dev_);
        });
        auto tmpindex1 = tempindex1_->as_storage_buffer(m_dev_);
        auto tmpindex2 = tempindex2_->as_storage_buffer(m_dev_, m_cmd_);

        std::shared_ptr<VulkanBuffer> input_buffer = nullptr;
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto t) {
            using T = decltype(t);
            auto input = core::as_tensor<T>(inputs[0]);
            input_buffer = input->as_storage_buffer(m_dev_, m_cmd_);
        });

        std::shared_ptr<VulkanResource> output_index_cur;
        std::shared_ptr<VulkanResource> output_value_cur;
        std::shared_ptr<VulkanResource> input_index_cur;
        std::shared_ptr<VulkanResource> input_value_cur;

        assert(tmpvalue1 != nullptr);
        assert(tmpvalue2 != nullptr);

        input_index_cur = tmpindex2;
        input_value_cur = input_buffer;
        output_index_cur = tmpindex1;
        output_value_cur = tmpvalue1;

        int width = inshape[axis];
        objs_.emplace_back(output_index_cur);
        objs_.emplace_back(output_value_cur);
        objs_.emplace_back(input_index_cur);
        objs_.emplace_back(input_value_cur);

        if (round > 16) {
            std::cerr << "too many rounds" << std::endl;
            assert(0);
        }
        std::vector<VkDescriptorSet> pass_ds(round);
        for (int i = 0; i < round; i++) {
            pass_ds[i] = passDescriptorSet(i);
        }

        for (int i = 0; i < round; i++) {
            if (i == round - 1) {
                objs_[0] = (output_index);
                objs_[1] = (output_value);
            } else {
                objs_[0] = (output_index_cur);
                objs_[1] = (output_value_cur);
            }
            objs_[2] = (input_index_cur);
            objs_[3] = (input_value_cur);
            para_.inShape[axis] = width;
            if (i > 0) {
                para_.init = 1;
            } else {
                para_.init = 0;
            }
            int dispatch_width =
                fp16_ ? UP_DIV(width, 512) : UP_DIV(width, 256);
            if (axis == 0) {
                submit_per_ds(pass_ds[i], &para_, dispatch_width, 1, 1);
            } else {
                submit_per_ds(pass_ds[i], &para_, dispatch_width, inshape[0],
                              1);
            }

            if (i == 0) {
                input_value_cur = tmpvalue2;
            }
            if (i < round - 1) {
                std::swap(input_index_cur, output_index_cur);
                std::swap(input_value_cur, output_value_cur);

                width = para_.k * dispatch_width;
                auto o1 = std::dynamic_pointer_cast<VulkanBuffer>(objs_[0]);
                auto o2 = std::dynamic_pointer_cast<VulkanBuffer>(objs_[1]);
                // The next pass reads what this one just wrote. readBarrier's
                // source access is the tracked m_access_ (usually SHADER_READ,
                // since shader writes are not tracked), which gives the pass
                // no write visibility on a strict driver.
                o1->shaderWriteBarrier(m_cmd_->get());
                o2->shaderWriteBarrier(m_cmd_->get());
            }
        }


        if (row_pad > 0 && axis == 1) {
            // The kernel wrote rows of para_.k (k rounded up to even) so the
            // last half2 store lands inside the row. copyBufferToCPU's contract
            // is the opposite: dims_[1] is the LOGICAL column count and the
            // device stride is dims_[1] + gpu_row_pad. Leaving the tensor at
            // the padded shape made it copy rows * (k+1+pad) elements (one past
            // the buffer on the last row) and kept the padding column as a
            // k+1th output value. Shrink the dims back to the ONNX k; the
            // allocation stays padded and the readback now copies k+pad and
            // drops the pad.
            auto logical = inshape;
            logical[axis] = original_k;
            dispatch_by_dtype(outputs[0]->dtype(), [&](auto t) {
                using T = decltype(t);
                core::as_tensor<T>(outputs[0])->resize(logical);
            });
            core::as_tensor<int>(outputs[1])->resize(logical);
            outputs[0]->set_gpu_row_pad(row_pad);
            outputs[1]->set_gpu_row_pad(row_pad);
        }
    }

    topk::GpuTopkParam para_;
    int attr_k_ = 1;
    int attr_axis_ = -1;
    std::shared_ptr<core::ITensor> tempvalue1_;
    std::shared_ptr<core::ITensor> tempvalue2_;
    std::unique_ptr<core::Tensor<int>> tempindex1_;
    std::unique_ptr<core::Tensor<int>> tempindex2_;
};

} // namespace ops
} // namespace vkop
#endif // OPS_TOPK_HPP_
