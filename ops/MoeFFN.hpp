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
// Two paths, picked by the token count T (VKOP_MOE_GROUPED_MIN_T, default 8):
//   decode (T small): row GEMVs, one workgroup per (token[, slot], band of 8
//     outputs), each reading its expert's rows directly;
//   prefill: a routing pass sorts the T*K rows by expert into op-owned
//     scratch, then a grouped GEMM tiles each expert's rows 32 at a time so a
//     weight tile is read once per 32 rows; MoeDown writes unweighted per-slot
//     products to fp32 scratch and folds the slots in a fixed order (a third
//     pass), which keeps the sum deterministic.
// See shaders/common/moe_common.comp for the route table layout.
//
// Two builds each, chosen by the data dtype: fp32 and native fp16 (float16_t
// storage, fp32 accumulation). x, h, y and w share that dtype; ids are int32
// (vkop's TopK writes int32); bf16 is refused. The expert pool is either the
// same width, or int8 codes (onnx2vkop --expert-quant int8) with an fp32
// scale per pool row as one more input: [E, 2I] for MoeGateUp, [E, H] for
// MoeDown.
#ifndef OPS_MOE_FFN_HPP_
#define OPS_MOE_FFN_HPP_

#include <algorithm>
#include <cstdlib>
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

// GEMV: outputs per workgroup (BAND in the shaders: 8 rows x 32 lanes).
constexpr int kBand = 8;
// Grouped GEMM tile (MOE_TM x MOE_TN in moe_common.comp) and route limits.
constexpr int kTileRows = 32;
constexpr int kTileCols = 32;
constexpr int kMaxExperts = 256;

// Below this many tokens the GEMV path wins: each (token, slot) then reads
// its expert's rows once anyway, and the route pass is pure overhead.
// Read per execute, not cached: a test switches paths within one process.
inline int grouped_min_tokens() {
    const char *e = std::getenv("VKOP_MOE_GROUPED_MIN_T");
    return e ? std::max(1, std::atoi(e)) : 8;
}

// Route table words for T*K rows over E experts (moe_common.comp layout).
inline int max_tiles(int rows, int experts) {
    return (rows + kTileRows - 1) / kTileRows + experts;
}

// Grow-only op scratch: shapes repeat across rounds, so reallocating per
// execute would only churn.
inline void ensure_scratch(std::shared_ptr<VulkanBuffer> &buf, size_t &have,
                           size_t bytes,
                           std::shared_ptr<VulkanDevice> &dev) {
    bytes = std::max<size_t>(bytes, 16);
    if (buf && have >= bytes) return;
    buf = std::make_shared<VulkanBuffer>(
        dev, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    have = bytes;
}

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
                            DESCRIPTOR_TYPE_STORAGE, // route table (scratch)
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

        if (experts > moe_detail::kMaxExperts) {
            throw std::runtime_error("MoeGateUp: more than 256 experts");
        }
        const bool grouped = tokens >= moe_detail::grouped_min_tokens();
        const int tiles = moe_detail::max_tiles(tokens * top_k, experts);
        moe_detail::ensure_scratch(
            route_, route_bytes_,
            grouped ? sizeof(int) * static_cast<size_t>(tiles) *
                          (1 + moe_detail::kTileRows)
                    : 0,
            m_dev_);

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
        objs_.emplace_back(route_);
        MoePC pc{};
        pc.w_int8 = w_int8;
        pc.tokens = tokens;
        pc.top_k = top_k;
        pc.hidden = hidden;
        pc.inter = inter;
        pc.num_experts = experts;
        pc.max_tiles = tiles;
        if (!grouped) {
            pc.mode = 0;
            submit(&pc, tokens * top_k, UP_DIV(inter, moe_detail::kBand), 1);
            return;
        }
        pc.mode = 1;
        submit(&pc, 1, 1, 1);
        route_->shaderWriteBarrier(m_cmd_->get());
        pc.mode = 2;
        submit(&pc, tiles, UP_DIV(inter, moe_detail::kTileCols), 1);
    }

    std::shared_ptr<VulkanBuffer> route_;
    size_t route_bytes_ = 0;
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
                            DESCRIPTOR_TYPE_STORAGE, // route table (scratch)
                            DESCRIPTOR_TYPE_STORAGE, // per-slot ys (scratch)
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

        if (experts > moe_detail::kMaxExperts) {
            throw std::runtime_error("MoeDown: more than 256 experts");
        }
        const bool grouped = tokens >= moe_detail::grouped_min_tokens();
        const int tiles = moe_detail::max_tiles(tokens * top_k, experts);
        moe_detail::ensure_scratch(
            route_, route_bytes_,
            grouped ? sizeof(int) * static_cast<size_t>(tiles) *
                          (1 + moe_detail::kTileRows)
                    : 0,
            m_dev_);
        moe_detail::ensure_scratch(
            ys_, ys_bytes_,
            grouped ? sizeof(float) * static_cast<size_t>(tokens) * top_k *
                          hidden
                    : 0,
            m_dev_);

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
        objs_.emplace_back(route_);
        objs_.emplace_back(ys_);
        MoePC pc{};
        pc.w_int8 = w_int8;
        pc.tokens = tokens;
        pc.top_k = top_k;
        pc.hidden = hidden;
        pc.inter = inter;
        pc.num_experts = experts;
        pc.max_tiles = tiles;
        if (!grouped) {
            pc.mode = 0;
            submit(&pc, tokens, UP_DIV(hidden, moe_detail::kBand), 1);
            return;
        }
        pc.mode = 1;
        submit(&pc, 1, 1, 1);
        route_->shaderWriteBarrier(m_cmd_->get());
        pc.mode = 2;
        submit(&pc, tiles, UP_DIV(hidden, moe_detail::kTileCols), 1);
        ys_->shaderWriteBarrier(m_cmd_->get());
        pc.mode = 3;
        submit(&pc, UP_DIV(tokens * hidden, 256), 1, 1);
    }

    std::shared_ptr<VulkanBuffer> route_;
    size_t route_bytes_ = 0;
    std::shared_ptr<VulkanBuffer> ys_;
    size_t ys_bytes_ = 0;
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
