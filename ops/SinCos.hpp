// Copyright 2026 @junka
#ifndef OPS_SINCOS_HPP_
#define OPS_SINCOS_HPP_

#include "ops/BufferBase.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vkop {
namespace ops {

namespace sincos {
// Mirrors shaders/buffer/sincos.comp's PC block: eight ints.
struct alignas(16) SinCosPC {
    int mode;      // 0 = phase (in, repeat), 1 = table (pos, M)
    int total_out; // output element count (per output)
    int in_last;   // mode 0: input last dim; mode 1: half (M columns)
    int repeat;    // output column repeats (>=1)
    int bs;        // mode 1: positions row count per section (B*S)
    int m_cols;    // mode 1: M columns
    int sections;  // mode 1: M rows / position sections
    int _pad;
};
} // namespace sincos

// SinCos, SSBO/GPU only, dual output [cos, sin].
//
// Two input shapes, both absorbing the duplicate axis=-1 Concat before a
// Cos/Sin pair in RoPE exports:
//
//   Phase mode (1 input): in [..., L] -> cos, sin [..., L * repeat].
//     Output column c reads phase column c % L. The input/output dtype is the
//     same (fp32 or packed 16-bit fp16/bf16).
//
//   Table mode (2 inputs): pos int64 [sections, B, S] x M fp32
//     [sections, half] -> cos, sin [B, S, half * repeat], with
//       phase[b, s, f] = sum_k float(pos[k, b, s]) * M[k, f]
//     (low 32 bits of the int64 position words). The outputs are fp32 or
//     16-bit (fp16/bf16) per the graph's target width; M stays fp32.
class SinCos : public BufferFactory {
  public:
    explicit SinCos(int fp16 = 0)
        : BufferFactory(OpType::SINCOS,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                         DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(sincos::SinCosPC), fp16) {
        update_after_bind_ = true;
    }

    size_t bda_address_table_slots() const override { return 4; }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        auto it = attributes.find("repeat");
        if (it != attributes.end()) {
            try {
                repeat_ = std::stoi(it->second);
            } catch (const std::exception &) {
                throw std::runtime_error("SinCos: attribute 'repeat' '" +
                                         it->second + "' is not an integer");
            }
        }
        if (repeat_ <= 0) {
            throw std::runtime_error(
                "SinCos: attribute 'repeat' must be > 0 (got " +
                std::to_string(repeat_) + ")");
        }
    }

    // Shape-dependent host metadata (output->resize) must force a re-record
    // when the input shape moves (prefill -> decode), like Transpose.
    bool recording_changes_per_round() const override {
        return shape_changed_;
    }
    bool did_host_work_last_round() const override {
        return host_work_last_round_;
    }
    void invalidate_shape_cache() override {
        last_out_shape0_.clear();
        last_out_shape1_.clear();
        last_total_ = -1;
        last_mode_ = -1;
        last_in_last_ = -1;
        last_repeat_ = -1;
        shape_changed_ = true;
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // No host data work: everything is a GPU dispatch. Only the outputs'
        // logical shapes are published on the host (reported through
        // recording_changes_per_round).
        set_did_host_work_last_round(false);
        if (outputs.size() != 2) {
            throw std::runtime_error(
                "SinCos " + get_name() +
                ": expects 2 outputs ([cos, sin])");
        }
        if (inputs.empty() || inputs.size() > 2) {
            throw std::runtime_error(
                "SinCos " + get_name() +
                ": expects 1 input (phase mode) or 2 inputs (table mode: "
                "int64 positions, fp32 M)");
        }
        if (repeat_ <= 0) {
            throw std::runtime_error("SinCos " + get_name() +
                                     ": attribute 'repeat' must be > 0 (got " +
                                     std::to_string(repeat_) + ")");
        }
        const auto &out_dtype = outputs[0]->dtype();
        if (out_dtype != typeid(float) && out_dtype != typeid(uint16_t)) {
            throw std::runtime_error(
                "SinCos " + get_name() +
                ": outputs must be float or 16-bit (uint16_t storage)");
        }
        if (outputs[1]->dtype() != out_dtype) {
            throw std::runtime_error(
                "SinCos " + get_name() +
                ": cos and sin outputs must share a dtype");
        }

        std::vector<int> out_shape;
        int64_t total_out64 = 1;
        int mode = 0;
        int in_last = 0;
        int bs = 0;
        int half = 0;
        int sections = 0;

        if (inputs.size() == 1) {
            // Phase mode: in [..., L] -> out [..., L * repeat].
            const auto &in_dtype = inputs[0]->dtype();
            if (in_dtype != out_dtype) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": phase mode requires input and output to share a dtype");
            }
            auto in_shape = inputs[0]->getShape();
            if (in_shape.empty()) {
                throw std::runtime_error("SinCos " + get_name() +
                                         ": phase input must have rank >= 1");
            }
            for (int d : in_shape) {
                if (d < 0) {
                    throw std::runtime_error(
                        "SinCos " + get_name() +
                        ": phase input shape has a dynamic dim at execute "
                        "time");
                }
            }
            in_last = in_shape.back();
            if (in_last <= 0) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": phase input last dim must be > 0 (got " +
                    std::to_string(in_last) + ")");
            }
            out_shape = in_shape;
            if (static_cast<int64_t>(in_last) * repeat_ >
                static_cast<int64_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": output last dim exceeds 32-bit shader indexing");
            }
            out_shape.back() = static_cast<int>(in_last * repeat_);
            total_out64 = 1;
            for (int d : out_shape) {
                total_out64 *= static_cast<int64_t>(d);
                if (total_out64 >
                    static_cast<int64_t>(std::numeric_limits<int>::max())) {
                    throw std::runtime_error(
                        "SinCos " + get_name() +
                        ": output element count exceeds 32-bit shader "
                        "indexing");
                }
            }
            mode = 0;
        } else {
            // Table mode: pos int64 [sections, B, S] x M fp32 [sections, half]
            // -> [B, S, half * repeat].
            if (inputs[0]->dtype() != typeid(int64_t)) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": table mode input 0 (positions) must be int64");
            }
            if (inputs[1]->dtype() != typeid(float)) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": table mode input 1 (M) must be float32");
            }
            auto pos_shape = inputs[0]->getShape();
            auto m_shape = inputs[1]->getShape();
            if (pos_shape.size() != 3) {
                throw std::runtime_error(
                    "SinCos " + get_name() + ": positions rank " +
                    std::to_string(pos_shape.size()) +
                    " != 3 (want [sections, B, S])");
            }
            if (m_shape.size() != 2) {
                throw std::runtime_error(
                    "SinCos " + get_name() + ": M rank " +
                    std::to_string(m_shape.size()) + " != 2 (want [sections, "
                    "half])");
            }
            for (int d : pos_shape) {
                if (d <= 0) {
                    throw std::runtime_error(
                        "SinCos " + get_name() +
                        ": positions dims must be > 0 at execute time");
                }
            }
            for (int d : m_shape) {
                if (d <= 0) {
                    throw std::runtime_error(
                        "SinCos " + get_name() +
                        ": M dims must be > 0 at execute time");
                }
            }
            sections = pos_shape[0];
            if (m_shape[0] != sections) {
                throw std::runtime_error(
                    "SinCos " + get_name() + ": M rows " +
                    std::to_string(m_shape[0]) +
                    " != positions sections " + std::to_string(sections));
            }
            half = m_shape[1];
            in_last = half;
            if (static_cast<int64_t>(half) * repeat_ >
                static_cast<int64_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": output last dim exceeds 32-bit shader indexing");
            }
            const int64_t bs64 =
                static_cast<int64_t>(pos_shape[1]) * pos_shape[2];
            if (bs64 > static_cast<int64_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": positions row count exceeds 32-bit shader indexing");
            }
            bs = static_cast<int>(bs64);
            out_shape = {pos_shape[1], pos_shape[2],
                         static_cast<int>(half * repeat_)};
            total_out64 = bs64 * half * repeat_;
            if (total_out64 >
                static_cast<int64_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(
                    "SinCos " + get_name() +
                    ": output element count exceeds 32-bit shader indexing");
            }
            mode = 1;
        }
        const int total_out = static_cast<int>(total_out64);

        // Replayable-shape bookkeeping: a changed output shape or dispatch
        // extent invalidates the recorded dispatch / output views.
        shape_changed_ = (out_shape != last_out_shape0_) ||
                         (out_shape != last_out_shape1_) ||
                         (total_out != last_total_) || (mode != last_mode_) ||
                         (in_last != last_in_last_) ||
                         (repeat_ != last_repeat_);
        last_out_shape0_ = out_shape;
        last_out_shape1_ = out_shape;
        last_total_ = total_out;
        last_mode_ = mode;
        last_in_last_ = in_last;
        last_repeat_ = repeat_;

        // Both outputs get the same concrete shape.
        dispatch_by_dtype(out_dtype, [&](auto dummy) {
            using T = decltype(dummy);
            auto o0 = core::as_tensor<T>(outputs[0]);
            auto o1 = core::as_tensor<T>(outputs[1]);
            if (o0->getShape() != out_shape ||
                o0->num_elements() != total_out64) {
                o0->resize(out_shape);
            }
            if (o1->getShape() != out_shape ||
                o1->num_elements() != total_out64) {
                o1->resize(out_shape);
            }
        });

        // Binding order must match the shader: 0=cos output, 1=sin output,
        // 2=phase input / int64 positions, 3=phase input alias / fp32 M.
        std::shared_ptr<VulkanBuffer> cos_buf;
        std::shared_ptr<VulkanBuffer> sin_buf;
        dispatch_by_dtype(out_dtype, [&](auto dummy) {
            using T = decltype(dummy);
            cos_buf = bind_ssbo<T>(outputs[0], true);
            sin_buf = bind_ssbo<T>(outputs[1], true);
        });
        if (mode == 0) {
            dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[0], false);
                bind_ssbo<T>(inputs[0], false); // slot 3 alias (unused)
            });
        } else {
            dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[0], false);
            });
            dispatch_by_dtype(inputs[1]->dtype(), [&](auto dummy) {
                using T = decltype(dummy);
                bind_ssbo<T>(inputs[1], false);
            });
        }

        sincos::SinCosPC pc{};
        pc.mode = mode;
        pc.total_out = total_out;
        pc.in_last = in_last;
        pc.repeat = repeat_;
        pc.bs = bs;
        pc.m_cols = half;
        pc.sections = sections;
        const bool dispatched = (total_out > 0);
        if (dispatched) {
            const int threads_per_word = (out_dtype == typeid(float)) ? 1 : 2;
            submit(&pc, UP_DIV(total_out, threads_per_word), 1, 1);
            const VkDeviceSize out_bytes =
                static_cast<VkDeviceSize>(total_out) *
                (out_dtype == typeid(float) ? 4 : 2);
            if (cos_buf && out_bytes > 0) {
                cos_buf->shaderWriteBarrier(m_cmd_->get(), out_bytes);
            }
            if (sin_buf && out_bytes > 0) {
                sin_buf->shaderWriteBarrier(m_cmd_->get(), out_bytes);
            }
        }
    }

    int repeat_ = 1;

    std::vector<int> last_out_shape0_;
    std::vector<int> last_out_shape1_;
    int last_total_ = -1;
    int last_mode_ = -1;
    int last_in_last_ = -1;
    int last_repeat_ = -1;
    bool shape_changed_ = true;
};

} // namespace ops
} // namespace vkop
#endif // OPS_SINCOS_HPP_
