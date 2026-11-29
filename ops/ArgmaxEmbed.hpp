// Copyright 2026 @junka
#ifndef OPS_ARGMAX_EMBED_HPP_
#define OPS_ARGMAX_EMBED_HPP_

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"

namespace vkop {
namespace ops {

// ArgmaxEmbed (custom op, hf_builders/qwen3_5.py MTP head):
//   inputs[0] logits [..., q, V] fp16
//   inputs[1] ids    [..., q]    int64; >= 0 picks that token, < 0 picks the
//                                row's argmax (the target's top-1)
//   inputs[2] table  [V, H]      fp16, the token embedding (the tied lm_head)
//   outputs[0]       [..., q, H] fp16 -- table[tok[r]]
// One dispatch, no readback: the MTP head inside the main graph needs the
// token after each row, which in a verify round is the row's own argmax.
// See shaders/buffer/argmax_embed.comp.
struct alignas(16) ArgmaxEmbedPC {
    int rows;
    int vocab;
    int hidden;
    int _pad0;
};

class ArgmaxEmbedBuffer : public BufferFactory {
  public:
    explicit ArgmaxEmbedBuffer(int fp16)
        : BufferFactory(OpType::ARGMAX_EMBED,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                         DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(ArgmaxEmbedPC), fp16) {}

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        if (inputs.size() < 3 || !inputs[0] || !inputs[1] || !inputs[2] ||
            outputs.empty() || !outputs[0]) {
            throw std::runtime_error("ArgmaxEmbed: needs logits, ids, table");
        }
        if (inputs[0]->dtype() != typeid(uint16_t) ||
            inputs[2]->dtype() != typeid(uint16_t) ||
            inputs[0]->elem_kind() == core::ElemKind::kBFloat16) {
            throw std::runtime_error(
                "ArgmaxEmbed: logits and table must be fp16");
        }
        if (inputs[1]->dtype() != typeid(int64_t)) {
            throw std::runtime_error("ArgmaxEmbed: ids must be int64");
        }
        const auto lshape = inputs[0]->getShape();
        const auto tshape = inputs[2]->getShape();
        if (lshape.empty() || tshape.size() != 2) {
            throw std::runtime_error("ArgmaxEmbed: logits [...,q,V], table "
                                     "[V,H]");
        }
        const int vocab = lshape.back();
        const int hidden = tshape[1];
        if (tshape[0] != vocab || hidden <= 0 || (hidden & 1) != 0) {
            throw std::runtime_error(
                "ArgmaxEmbed: table rows must equal the logits width and H "
                "must be even");
        }
        int rows = 1;
        for (size_t i = 0; i + 1 < lshape.size(); ++i) rows *= lshape[i];
        if (static_cast<int>(total_elems(inputs[1]->getShape())) != rows) {
            throw std::runtime_error("ArgmaxEmbed: ids must have one entry "
                                     "per logits row");
        }
        std::vector<int> oshape(lshape.begin(), lshape.end());
        oshape.back() = hidden;

        auto out = core::as_tensor<uint16_t>(outputs[0]);
        if (!out) {
            throw std::runtime_error("ArgmaxEmbed: output must be fp16");
        }
        if (out->num_elements() != total_elems(oshape)) {
            out->resize(oshape);
        } else if (out->getShape() != oshape) {
            out->reshape_view(oshape);
        }
        bind_ssbo<uint16_t>(outputs[0], /*is_output=*/true);
        bind_ssbo<uint16_t>(inputs[0], /*is_output=*/false);
        bind_ssbo<int64_t>(inputs[1], /*is_output=*/false);
        bind_ssbo<uint16_t>(inputs[2], /*is_output=*/false);

        ArgmaxEmbedPC pc{};
        pc.rows = rows;
        pc.vocab = vocab;
        pc.hidden = hidden;
        submit(&pc, rows, 1, 1);
    }
};

class ArgmaxEmbed : public PimplFacade {
  public:
    ArgmaxEmbed(int fp16, bool /*backend_buffer*/)
        : PimplFacade(OpType::ARGMAX_EMBED) {
        impl_ = std::make_unique<ArgmaxEmbedBuffer>(fp16);
    }
};

}  // namespace ops
}  // namespace vkop
#endif  // OPS_ARGMAX_EMBED_HPP_
