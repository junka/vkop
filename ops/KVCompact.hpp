// Copyright 2026 @junka
#ifndef OPS_KV_COMPACT_HPP_
#define OPS_KV_COMPACT_HPP_

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"

namespace vkop {
namespace ops {

// KVCompact (custom op, hf_builders/qwen3_5.py VKOP_MTP_DEPTH=2):
//   inputs[0]  present [1, 2, Hkv, L, D] fp16, possibly stored at a larger
//              row pitch (the cache-form Attention's preallocated buffer)
//   outputs[0]         [1, 2, Hkv, L, D] fp16, contiguous
// The pitch is the bound buffer's row capacity, worked out exactly as
// Attention does (buffer bytes / (2 * Hkv * D * 2)), so an exact-size buffer
// is a plain copy. See shaders/buffer/kv_compact.comp.
struct alignas(16) KVCompactPC {
    int words;
    int len;
    int cap;
    int dw;
};

class KVCompactBuffer : public BufferFactory {
  public:
    explicit KVCompactBuffer(int fp16)
        : BufferFactory(OpType::KV_COMPACT,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(KVCompactPC), fp16) {}

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        if (inputs.empty() || !inputs[0] || outputs.empty() || !outputs[0]) {
            throw std::runtime_error("KVCompact: needs a cache and an output");
        }
        if (inputs[0]->dtype() != typeid(uint16_t)) {
            throw std::runtime_error("KVCompact: 16-bit cache only");
        }
        const auto shape = inputs[0]->getShape();
        if (shape.size() != 5 || shape[0] != 1 || shape[1] != 2) {
            throw std::runtime_error("KVCompact: cache must be [1,2,Hkv,L,D]");
        }
        const int hkv = shape[2], len = shape[3], hd = shape[4];
        if (hkv <= 0 || len <= 0 || hd <= 0 || (hd & 1) != 0) {
            throw std::runtime_error("KVCompact: bad cache dims (D even)");
        }
        auto out = core::as_tensor<uint16_t>(outputs[0]);
        if (!out) throw std::runtime_error("KVCompact: output must be fp16");
        if (out->num_elements() != total_elems(shape)) {
            out->resize(shape);
        } else if (out->getShape() != shape) {
            out->reshape_view(shape);
        }
        bind_ssbo<uint16_t>(outputs[0], /*is_output=*/true);
        auto cbuf = bind_ssbo<uint16_t>(inputs[0], /*is_output=*/false);
        const int64_t row_elems = 2LL * hkv * hd;
        int cap = len;
        if (cbuf) {
            const int64_t rows =
                static_cast<int64_t>(cbuf->getSize()) / (2 * row_elems);
            if (rows > 0) cap = static_cast<int>(rows);
        }
        if (cap < len) {
            throw std::runtime_error("KVCompact: cache pitch " +
                                     std::to_string(cap) + " < live rows " +
                                     std::to_string(len));
        }
        KVCompactPC pc{};
        pc.dw = hd / 2;
        pc.len = len;
        pc.cap = cap;
        pc.words = 2 * hkv * len * pc.dw;
        submit(&pc, UP_DIV(pc.words, 256), 1, 1);
    }
};

class KVCompact : public PimplFacade {
  public:
    KVCompact(int fp16, bool /*backend_buffer*/)
        : PimplFacade(OpType::KV_COMPACT) {
        impl_ = std::make_unique<KVCompactBuffer>(fp16);
    }
};

}  // namespace ops
}  // namespace vkop
#endif  // OPS_KV_COMPACT_HPP_
