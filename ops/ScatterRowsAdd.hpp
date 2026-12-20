// Copyright 2026 @junka
#ifndef OPS_SCATTER_ROWS_ADD_HPP_
#define OPS_SCATTER_ROWS_ADD_HPP_

#include "ops/BufferBase.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vkop {
namespace ops {

namespace rows_add {
// Mirrors shaders/buffer/scatter_rows_add.comp's PC block: eight ints.
struct alignas(16) ScatterRowsAddPC {
    int n_threads;  // count * inner
    int inner;      // row width (last dim of data[0], second dim of updates)
    int rows;       // data_total / inner
    int reduction;  // 0=none 1=add 2=mul 3=max 4=min
    int data_total; // elements in data/output; bounds-checks the target
    int _pad0;
    int _pad1;
    int _pad2;
};
} // namespace rows_add

// ScatterRowsAdd, SSBO/GPU only.
//
// The row-scatter shape of ONNX ScatterElements(axis=0, reduction=...):
//   data    [..., inner]   flattened to [rows, inner] (rank preserved)
//   index   [count] int64  one row target per update row
//   updates [count, inner]
// For every (r, c):
//   row = index[r]
//   if (0 <= row < rows) data[row * inner + c] = combine(data[...], updates[r * inner + c])
//
// Unlike ScatterElements, the index is 1-D: the expanded [count, inner] int64
// index tensor (built by Expand over Unsqueeze) is not needed, and the
// pre/post Reshapes that flatten/restore `data` are folded into this op.
//
// `in_place` (a converter hint, exec-time only): when true the output aliases
// the data input's VkBuffer instead of allocating and seeding a fresh one.
// The fold only sets it when `data` has no other data consumer. When false the
// output is a distinct buffer seeded by a device->device vkCmdCopyBuffer of
// data before the scatter dispatch (same pattern as ScatterElements).
class ScatterRowsAdd : public BufferFactory {
  public:
    explicit ScatterRowsAdd(int fp16 = 0)
        : BufferFactory(OpType::SCATTER_ROWS_ADD,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                         DESCRIPTOR_TYPE_STORAGE},
                        sizeof(rows_add::ScatterRowsAddPC), fp16) {
        update_after_bind_ = true;
    }

    // data/output, int64 indices, updates.
    size_t bda_address_table_slots() const override { return 3; }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        auto it = attributes.find("inner");
        if (it != attributes.end()) {
            inner_ = std::stol(it->second);
        }
        it = attributes.find("reduction");
        if (it != attributes.end()) {
            const std::string &r = it->second;
            if (r == "none")
                reduction_ = 0;
            else if (r == "add")
                reduction_ = 1;
            else if (r == "mul")
                reduction_ = 2;
            else if (r == "max")
                reduction_ = 3;
            else if (r == "min")
                reduction_ = 4;
            else
                throw std::runtime_error(
                    "ScatterRowsAdd: unsupported reduction '" + r +
                    "' (want none|add|mul|max|min)");
        }
        it = attributes.find("in_place");
        if (it != attributes.end()) {
            const std::string &v = it->second;
            in_place_ = (v == "1" || v == "true" || v == "True" || v == "yes");
        }
    }

    // Shape-dependent host metadata (output->resize) must force a re-record
    // when the data shape moves (prefill -> decode), like Transpose.
    bool recording_changes_per_round() const override {
        return shape_changed_;
    }
    bool did_host_work_last_round() const override {
        return host_work_last_round_;
    }
    void invalidate_shape_cache() override {
        last_data_shape_.clear();
        last_n_threads_ = -1;
        last_inner_ = -1;
        last_rows_ = -1;
        shape_changed_ = true;
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // No host data work: everything is a GPU copy + dispatch. Only the
        // output's logical shape is published on the host (reported through
        // recording_changes_per_round).
        set_did_host_work_last_round(false);
        if (inputs.size() != 3 || outputs.size() != 1) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() +
                ": expects 3 inputs (data, indices, updates) and 1 output");
        }
        if (inner_ <= 0) {
            throw std::runtime_error("ScatterRowsAdd " + get_name() +
                                     ": attribute 'inner' must be > 0 (got " +
                                     std::to_string(inner_) + ")");
        }
        const auto &data_dtype = inputs[0]->dtype();
        if (data_dtype != typeid(float) && data_dtype != typeid(uint16_t)) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() +
                ": data must be float or 16-bit (uint16_t storage)");
        }
        if (inputs[2]->dtype() != data_dtype ||
            outputs[0]->dtype() != data_dtype) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() +
                ": data, updates and output must share a dtype");
        }
        if (inputs[1]->dtype() != typeid(int64_t)) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() +
                ": indices must be int64 (1-D row targets)");
        }

        auto data_shape = inputs[0]->getShape();
        auto idx_shape = inputs[1]->getShape();
        auto upd_shape = inputs[2]->getShape();
        if (idx_shape.size() != 1) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() + ": indices rank " +
                std::to_string(idx_shape.size()) +
                " != 1 (want a 1-D index vector)");
        }
        if (upd_shape.size() != 2) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() + ": updates rank " +
                std::to_string(upd_shape.size()) + " != 2 (want [count, " +
                std::to_string(inner_) + "])");
        }
        if (data_shape.empty()) {
            throw std::runtime_error("ScatterRowsAdd " + get_name() +
                                     ": data must have rank >= 1");
        }
        if (data_shape.back() != inner_) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() + ": data last dim " +
                std::to_string(data_shape.back()) +
                " != inner " + std::to_string(inner_) +
                " (the flattened row width must match)");
        }
        int64_t data_total64 = 1;
        for (int d : data_shape) {
            if (d < 0) {
                throw std::runtime_error(
                    "ScatterRowsAdd " + get_name() +
                    ": data shape has a dynamic dim at execute time");
            }
            data_total64 *= static_cast<int64_t>(d);
            if (data_total64 >
                static_cast<int64_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(
                    "ScatterRowsAdd " + get_name() +
                    ": data element count exceeds 32-bit shader indexing");
            }
        }
        if (data_total64 % inner_ != 0) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() + ": data element count " +
                std::to_string(data_total64) + " is not a multiple of inner " +
                std::to_string(inner_));
        }
        auto idx = core::as_tensor<int64_t>(inputs[1]);
        const int64_t count64 = idx->num_elements();
        if (count64 < 0 || idx_shape[0] != count64) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() +
                ": indices shape does not match its element count");
        }
        if (upd_shape[1] != inner_ ||
            (count64 > 0 && upd_shape[0] != count64)) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() + ": updates shape [" +
                std::to_string(upd_shape[0]) + "," +
                std::to_string(upd_shape[1]) + "] != [" +
                std::to_string(count64) + "," + std::to_string(inner_) + "]");
        }
        const int64_t elem_bytes =
            (data_dtype == typeid(float)) ? 4 : 2;
        const int64_t upd_elems64 =
            static_cast<int64_t>(inputs[2]->size()) / elem_bytes;
        if (count64 > 0 && upd_elems64 != count64 * inner_) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() + ": updates element count " +
                std::to_string(upd_elems64) + " != count*inner (" +
                std::to_string(count64) + "*" + std::to_string(inner_) + ")");
        }
        const int64_t n_threads64 = count64 * inner_;
        if (n_threads64 >
            static_cast<int64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(
                "ScatterRowsAdd " + get_name() +
                ": dispatch element count exceeds 32-bit shader indexing");
        }
        const int n_threads = static_cast<int>(n_threads64);
        const int data_total = static_cast<int>(data_total64);
        const int rows = data_total / inner_;

        // Replayable-shape bookkeeping: a changed data shape or dispatch
        // extent invalidates the recorded dispatch / output view.
        shape_changed_ = (data_shape != last_data_shape_) ||
                         (n_threads != last_n_threads_) ||
                         (inner_ != last_inner_) || (rows != last_rows_);
        last_data_shape_ = data_shape;
        last_n_threads_ = n_threads;
        last_inner_ = inner_;
        last_rows_ = rows;

        // Output shape === data shape (rank preserved; the folded Reshape
        // used to restore it).
        const bool alias_path =
            in_place_ || (outputs[0].get() == inputs[0].get());
        auto output_shape_fix = [&](auto &output) {
            if (output->num_elements() != data_total64 ||
                output->getShape() != data_shape) {
                output->resize(data_shape);
            }
        };

        std::shared_ptr<VulkanBuffer> out_buf;
        std::shared_ptr<VulkanBuffer> data_buf;
        VkDeviceSize data_bytes = 0;
        if (alias_path) {
            dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                auto output = core::as_tensor<T>(outputs[0]);
                output_shape_fix(output);
                if (outputs[0].get() == inputs[0].get()) {
                    data_buf = core::as_tensor<T>(inputs[0])
                                   ->as_storage_buffer(m_dev_, m_cmd_);
                    out_buf = data_buf;
                } else {
                    // Convert a plain view into the data buffer: no copy, no
                    // fresh allocation. alias_storage_buffer emits the
                    // readBarrier on the shared buffer.
                    auto data = core::as_tensor<T>(inputs[0]);
                    data_buf = data->as_storage_buffer(m_dev_, nullptr);
                    out_buf = output->alias_storage_buffer(data_buf, m_cmd_);
                }
                data_bytes = static_cast<VkDeviceSize>(data_total) * sizeof(T);
            });
            set_did_alias_output_last_round(true);
        } else {
            dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                auto output = core::as_tensor<T>(outputs[0]);
                output_shape_fix(output);
                out_buf = output->as_storage_buffer(m_dev_, m_cmd_);
                auto data = core::as_tensor<T>(inputs[0]);
                auto src_buf = data->as_storage_buffer(m_dev_, m_cmd_);
                data_bytes = static_cast<VkDeviceSize>(data_total) * sizeof(T);
                // Seed the fresh output with the current data, then scatter
                // reads-modifies-writes it. Same barrier sequence as
                // ScatterElements (transfer -> compute).
                VkBufferCopy region{};
                region.size = data_bytes;
                if (region.size > 0 && src_buf && out_buf) {
                    region.srcOffset = src_buf->abs_offset();
                    region.dstOffset = out_buf->abs_offset();
                    src_buf->transferReadBarrier(m_cmd_->get(), region.size);
                    out_buf->transferWriteBarrier(m_cmd_->get(), region.size);
                    barrier_track_work(m_cmd_->get());
                    vkCmdCopyBuffer(m_cmd_->get(), src_buf->getBuffer(),
                                    out_buf->getBuffer(), 1, &region);
                    out_buf->transferBarrier(
                        m_cmd_->get(),
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        region.size);
                    src_buf->transferBarrier(m_cmd_->get(),
                                             VK_ACCESS_SHADER_READ_BIT,
                                             region.size);
                }
            });
            set_did_alias_output_last_round(false);
        }

        // Binding order must match the shader: 0=data/output, 1=indices,
        // 2=updates (and the BDA table slots use the same order).
        objs_.emplace_back(out_buf);
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[1], false);
        });
        dispatch_by_dtype(inputs[2]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[2], false);
        });

        rows_add::ScatterRowsAddPC pc{};
        pc.n_threads = n_threads;
        pc.inner = inner_;
        pc.rows = rows;
        pc.reduction = reduction_;
        pc.data_total = data_total;
        const bool dispatched = (n_threads > 0 && data_total > 0);
        if (dispatched) {
            submit(&pc, UP_DIV(n_threads, 256), 1, 1);
            // The shader writes (and for reduction != none, reads) binding 0
            // via atomics. Flush those writes to shader-read for the next
            // level's consumer; as_storage_buffer/alias only tracked
            // SHADER_READ, which cannot make shader writes visible.
            if (out_buf && data_bytes > 0) {
                out_buf->shaderWriteBarrier(m_cmd_->get(), data_bytes);
            }
        }
    }

    int inner_ = 0;
    int reduction_ = 1; // 0=none 1=add 2=mul 3=max 4=min; default add
    bool in_place_ = false;

    std::vector<int> last_data_shape_;
    int last_n_threads_ = -1;
    int last_inner_ = -1;
    int last_rows_ = -1;
    bool shape_changed_ = true;
};

} // namespace ops
} // namespace vkop
#endif // OPS_SCATTER_ROWS_ADD_HPP_
