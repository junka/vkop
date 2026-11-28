// Copyright 2025 @junka
//
// Routed MoE experts (hf_builders/qwen2_moe.py emits them):
//
//   MoeGateUp(x [T,H], ids [T,K] int32, W_gu [E,2I,H])           -> h [T,K,I]
//       h[t,s,n] = silu(x[t] . W_gu[e,n]) * (x[t] . W_gu[e,I+n]),  e = ids[t,s]
//   MoeDown(h [T,K,I], ids [T,K] int32, w [T,K], W_d [E,H,I])     -> y [T,H]
//       y[t,m]   = sum_s w[t,s] * (h[t,s] . W_d[e,m])
//
// Every expert of a layer is resident (W_* is the whole [E,...] pool) and the
// expert is picked on the GPU from the router's ids, so a token's experts cost
// no host round trip and no copy. Weights are stored (out, in) -- HF's layout
// -- so each output is a dot product over contiguous memory.
//
// The kernels are row-per-subgroup GEMVs: one workgroup per (token, slot) or
// token and a band of output rows. That is the decode shape; a prefill reads
// each selected expert once per token, which is correct but not the grouped
// GEMM a long prefill wants (see shaders/buffer/moe_gate_up.comp).
//
// Two builds each, chosen by the data dtype: fp32 and native fp16 (float16_t
// storage, fp32 accumulation). x, h, y and w share that dtype; ids are int32
// (vkop's TopK writes int32); bf16 is refused. The expert pool is either the
// same width, or int8 codes (onnx2vkop --expert-quant int8) with an fp32
// scale per pool row as one more input: [E, 2I] for MoeGateUp, [E, H] for
// MoeDown.
#ifndef OPS_MOE_FFN_HPP_
#define OPS_MOE_FFN_HPP_

#include <functional>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"

namespace vkop {
namespace ops {

namespace moe_detail {

// Rows per workgroup; must match ROWS in the shaders (4 rows x 32 lanes).
constexpr int kRows = 4;

inline void require_float_like(const std::shared_ptr<core::ITensor> &t,
                               const std::type_info &want, const char *op,
                               const char *what) {
    if (!t) {
        throw std::runtime_error(std::string(op) + ": " + what + " is unbound");
    }
    if (t->dtype() != want || t->elem_kind() == core::ElemKind::kBFloat16) {
        throw std::runtime_error(
            std::string(op) + ": " + what + " must be " +
            (want == typeid(uint16_t) ? "float16" : "float32") +
            " like the activations (got " + t->dtype().name() +
            (t->elem_kind() == core::ElemKind::kBFloat16 ? ", bfloat16" : "") +
            "); the expert pools, activations and routing weights share one "
            "width");
    }
}

inline int elements(const std::shared_ptr<core::ITensor> &t) {
    int n = 1;
    for (int d : t->getShape()) n *= d;
    return n;
}

inline void require_ids(const std::shared_ptr<core::ITensor> &t, int tokens,
                        int top_k, const char *op) {
    if (!t || t->dtype() != typeid(int)) {
        throw std::runtime_error(std::string(op) +
                                 ": ids must be int32 (the router TopK's "
                                 "indices)");
    }
    if (elements(t) != tokens * top_k) {
        throw std::runtime_error(
            std::string(op) + ": ids hold " +
            std::to_string(elements(t)) + " element(s), want T x K = " +
            std::to_string(tokens) + " x " + std::to_string(top_k));
    }
}

template <typename T>
void shape_output(const std::shared_ptr<core::ITensor> &out,
                  const std::vector<int> &shape) {
    auto o = core::as_tensor<T>(out);
    int n = 1;
    for (int d : shape) n *= d;
    if (o->num_elements() != n) {
        o->resize(shape);
    } else if (o->getShape() != shape) {
        o->reshape_view(shape);
    }
}

// Bind the pool (raw words, decoded in the shader) and its scales; returns
// whether the pool is int8. A same-width pool binds itself again in the scale
// slot: the binding has to exist, and the shader never reads it then.
inline int bind_pool(const std::shared_ptr<core::ITensor> &pool,
                     const std::shared_ptr<core::ITensor> &scale,
                     const std::type_info &act, int experts, int rows,
                     const char *name,
                     const std::function<void(const std::shared_ptr<core::ITensor> &,
                                              bool)> &bind_as_act,
                     const std::function<void(const std::shared_ptr<core::ITensor> &)>
                         &bind_i8,
                     const std::function<void(const std::shared_ptr<core::ITensor> &)>
                         &bind_f32) {
    if (pool->dtype() == typeid(int8_t)) {
        if (!scale || scale->dtype() != typeid(float) ||
            elements(scale) != experts * rows) {
            throw std::runtime_error(
                std::string(name) + ": an int8 expert pool needs an fp32 "
                "scale per pool row (" + std::to_string(experts) + " x " +
                std::to_string(rows) + ")");
        }
        bind_i8(pool);
        bind_f32(scale);
        return 1;
    }
    require_float_like(pool, act, name, "the expert pool");
    if (scale) {
        throw std::runtime_error(std::string(name) +
                                 ": a scale input with a float expert pool");
    }
    bind_as_act(pool, false);
    bind_as_act(pool, false); // scale slot, unread
    return 0;
}

} // namespace moe_detail

class MoeGateUpBuffer : public BufferFactory {
  public:
    explicit MoeGateUpBuffer(int fp16)
        : BufferFactory(OpType::MOE_GATE_UP,
                        std::vector<VkDescriptorType>{
                            DESCRIPTOR_TYPE_STORAGE, // h (out)
                            DESCRIPTOR_TYPE_STORAGE, // x
                            DESCRIPTOR_TYPE_STORAGE, // ids
                            DESCRIPTOR_TYPE_STORAGE, // W_gu
                            DESCRIPTOR_TYPE_STORAGE, // row scales (int8 pool)
                        },
                        sizeof(MoePC), fp16) {}

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        static const char *kOp = "MoeGateUp";
        if (inputs.size() < 3 || outputs.empty()) {
            throw std::runtime_error("MoeGateUp: needs x, ids, W_gu -> h");
        }
        const auto &x = inputs[0];
        const auto &w = inputs[2];
        if (!x || !w) throw std::runtime_error("MoeGateUp: x / W_gu unbound");
        const auto xs = x->getShape();
        const auto ws = w->getShape();
        if (xs.size() != 2 || ws.size() != 3 || ws[1] % 2 != 0 ||
            ws[2] != xs[1]) {
            throw std::runtime_error(
                "MoeGateUp: want x [T,H] and W_gu [E,2I,H]");
        }
        const int tokens = xs[0], hidden = xs[1];
        const int experts = ws[0], inter = ws[1] / 2;
        const auto is = inputs[1] ? inputs[1]->getShape() : std::vector<int>{};
        const int top_k = is.empty() ? 0 : is.back();
        if (tokens <= 0 || top_k <= 0 || top_k > experts) {
            throw std::runtime_error("MoeGateUp: empty or bad extent (T=" +
                                     std::to_string(tokens) + ", K=" +
                                     std::to_string(top_k) + ")");
        }
        moe_detail::require_ids(inputs[1], tokens, top_k, kOp);
        const auto &want = x->dtype();
        moe_detail::require_float_like(x, want, kOp, "x");
        moe_detail::require_float_like(outputs[0], want, kOp, "h");
        const auto scale = inputs.size() > 3 ? inputs[3] : nullptr;

        int w_int8 = 0;
        dispatch_by_dtype(want, [&](auto tag) {
            using T = decltype(tag);
            moe_detail::shape_output<T>(outputs[0], {tokens, top_k, inter});
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
            bind_ssbo<T>(x, false);
            bind_ssbo<int>(inputs[1], false);
            w_int8 = moe_detail::bind_pool(
                w, scale, want, experts, 2 * inter, kOp,
                [&](const auto &t, bool o) { bind_ssbo<T>(t, o); },
                [&](const auto &t) { bind_ssbo<int8_t>(t, false); },
                [&](const auto &t) { bind_ssbo<float>(t, false); });
        });
        MoePC pc{};
        pc.w_int8 = w_int8;
        pc.tokens = tokens;
        pc.top_k = top_k;
        pc.hidden = hidden;
        pc.inter = inter;
        pc.num_experts = experts;
        submit(&pc, tokens * top_k,
               (inter + moe_detail::kRows - 1) / moe_detail::kRows, 1);
    }
};

class MoeDownBuffer : public BufferFactory {
  public:
    explicit MoeDownBuffer(int fp16)
        : BufferFactory(OpType::MOE_DOWN,
                        std::vector<VkDescriptorType>{
                            DESCRIPTOR_TYPE_STORAGE, // y (out)
                            DESCRIPTOR_TYPE_STORAGE, // h
                            DESCRIPTOR_TYPE_STORAGE, // ids
                            DESCRIPTOR_TYPE_STORAGE, // routing weights
                            DESCRIPTOR_TYPE_STORAGE, // W_d
                            DESCRIPTOR_TYPE_STORAGE, // row scales (int8 pool)
                        },
                        sizeof(MoePC), fp16) {}

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        static const char *kOp = "MoeDown";
        if (inputs.size() < 4 || outputs.empty()) {
            throw std::runtime_error("MoeDown: needs h, ids, w, W_d -> y");
        }
        const auto &h = inputs[0];
        const auto &rw = inputs[2];
        const auto &w = inputs[3];
        if (!h || !rw || !w) {
            throw std::runtime_error("MoeDown: h / w / W_d unbound");
        }
        const auto hs = h->getShape();
        const auto ws = w->getShape();
        if (hs.size() != 3 || ws.size() != 3 || ws[2] != hs[2]) {
            throw std::runtime_error(
                "MoeDown: want h [T,K,I] and W_d [E,H,I]");
        }
        const int tokens = hs[0], top_k = hs[1], inter = hs[2];
        const int experts = ws[0], hidden = ws[1];
        if (tokens <= 0 || top_k <= 0 || top_k > experts) {
            throw std::runtime_error("MoeDown: empty or bad extent");
        }
        moe_detail::require_ids(inputs[1], tokens, top_k, kOp);
        if (moe_detail::elements(rw) != tokens * top_k) {
            throw std::runtime_error("MoeDown: routing weights are not T x K");
        }
        const auto &want = h->dtype();
        moe_detail::require_float_like(h, want, kOp, "h");
        moe_detail::require_float_like(rw, want, kOp, "routing weights");
        moe_detail::require_float_like(outputs[0], want, kOp, "y");
        const auto scale = inputs.size() > 4 ? inputs[4] : nullptr;

        int w_int8 = 0;
        dispatch_by_dtype(want, [&](auto tag) {
            using T = decltype(tag);
            moe_detail::shape_output<T>(outputs[0], {tokens, hidden});
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
            bind_ssbo<T>(h, false);
            bind_ssbo<int>(inputs[1], false);
            bind_ssbo<T>(rw, false);
            w_int8 = moe_detail::bind_pool(
                w, scale, want, experts, hidden, kOp,
                [&](const auto &t, bool o) { bind_ssbo<T>(t, o); },
                [&](const auto &t) { bind_ssbo<int8_t>(t, false); },
                [&](const auto &t) { bind_ssbo<float>(t, false); });
        });
        MoePC pc{};
        pc.w_int8 = w_int8;
        pc.tokens = tokens;
        pc.top_k = top_k;
        pc.hidden = hidden;
        pc.inter = inter;
        pc.num_experts = experts;
        submit(&pc, tokens,
               (hidden + moe_detail::kRows - 1) / moe_detail::kRows, 1);
    }
};

class MoeGateUp : public PimplFacade {
  public:
    MoeGateUp(int fp16, bool /*backend_buffer*/)
        : PimplFacade(OpType::MOE_GATE_UP) {
        impl_ = std::make_unique<MoeGateUpBuffer>(fp16);
    }
};

class MoeDown : public PimplFacade {
  public:
    MoeDown(int fp16, bool /*backend_buffer*/)
        : PimplFacade(OpType::MOE_DOWN) {
        impl_ = std::make_unique<MoeDownBuffer>(fp16);
    }
};

} // namespace ops
} // namespace vkop

#endif // OPS_MOE_FFN_HPP_
