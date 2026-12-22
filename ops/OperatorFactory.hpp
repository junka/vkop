// Copyright 2025 @junka
#ifndef OPS_OPERATOR_FACTORY_HPP_
#define OPS_OPERATOR_FACTORY_HPP_

#include "Atan.hpp"
#include "BatchNorm.hpp"
#include "Clip.hpp"
#include "Erf.hpp"
#include "Floor.hpp"
#include "LayerNorm.hpp"
#include "LinearAttention.hpp"
#include "ArgmaxEmbed.hpp"
#include "KVCompact.hpp"
#include "MoeFFN.hpp"
#include "Relu.hpp"
#include "Sigmoid.hpp"
#include "Softplus.hpp"
#include "ops/Operator.hpp"

#include "Add.hpp"
#include "Div.hpp"
#include "Mul.hpp"
#include "PRelu.hpp"
#include "Pow.hpp"
#include "Sub.hpp"

#include "Conv1d.hpp"
#include "Conv2d.hpp"
#include "ConvTranspose.hpp"
#include "Cumsum.hpp"
#include "Gemm.hpp"
#include "GridSample.hpp"
#include "Matmul.hpp"
#include "Maxpool2d.hpp"
#include "Reduce.hpp"
#include "Resize.hpp"
#include "Softmax.hpp"

#include "AveragePool.hpp"
#include "Concat.hpp"
#include "GlobalAveragePool.hpp"
#include "InstanceNorm.hpp"
#include "Nms.hpp"
#include "Pad.hpp"
#include "Reshape.hpp"
#include "Slice.hpp"
#include "Split.hpp"
#include "Topk.hpp"
#include "Transpose.hpp"

#include "Expand.hpp"
#include "Gather.hpp"
#include "Range.hpp"

#include "Cos.hpp"
#include "EmbeddingForward.hpp"
#include "Neg.hpp"
#include "Sin.hpp"
#include "Sqrt.hpp"
#include "Tanh.hpp"
#include "Where.hpp"
#include "ops/Attention.hpp"
#include "ops/Cast.hpp"
#include "ops/Equal.hpp"
#include "ops/FusedElemwise.hpp"
#include "ops/NonZero.hpp"
#include "ops/QuantizeLinear.hpp"
#include "ops/RMSNorm.hpp"
#include "ops/RotaryEmbedding.hpp"
#include "ops/ScatterElements.hpp"
#include "ops/ScatterRowsAdd.hpp"
#include "ops/SinCos.hpp"
#include "ops/VisualGridEmbed.hpp"
#include "ops/ScatterND.hpp"
#include "ops/Shape.hpp"
#include "ops/SqueezeUnsqueeze.hpp"

#include "Max.hpp"
#include "Min.hpp"
#include "Mod.hpp"
#include "ReduceMean.hpp"

namespace vkop {

namespace ops {

static inline std::unique_ptr<Operator>
create_from_type(OpType type, int fp16 = 0, int use_tensorcore = 0,
                 bool backend_buffer = false) {
    // The image/buffer choice now lives inside each op's PIMPL façade ctor
    // (it picks the BufferImpl when backend_buffer is set and a buffer port
    // exists, else the ImageImpl). This factory just constructs the façade
    // with (fp16, backend_buffer) — or (use_tensorcore, backend_buffer) for
    // MatMul.
    switch (type) {
    case OpType::ADD:
        return std::make_unique<Add>(fp16, backend_buffer);
    case OpType::ATAN:
        return std::make_unique<Atan>(fp16, backend_buffer);
    case OpType::AVERAGEPOOL:
        return std::make_unique<AveragePool>(fp16, backend_buffer);
    case OpType::BATCHNORM:
        return std::make_unique<BatchNorm>(fp16, backend_buffer);
    case OpType::CLIP:
        return std::make_unique<Clip>(fp16, backend_buffer);
    case OpType::CONCAT:
        return std::make_unique<Concat>(fp16, backend_buffer);
    case OpType::CONV2D:
        return std::make_unique<Conv2d>(fp16, backend_buffer);
    case OpType::CONVTRANSPOSE:
        return std::make_unique<ConvTranspose>(fp16, backend_buffer);
    case OpType::CONV1D:
        return std::make_unique<Conv1d>(fp16, backend_buffer);
    case OpType::CUMSUM:
        return std::make_unique<Cumsum>(fp16, backend_buffer);
    case OpType::LINEAR_ATTENTION:
        return std::make_unique<LinearAttention>(fp16, backend_buffer);
    case OpType::ARGMAX_EMBED:
        return std::make_unique<ArgmaxEmbed>(fp16, backend_buffer);
    case OpType::KV_COMPACT:
        return std::make_unique<KVCompact>(fp16, backend_buffer);
    case OpType::MOE_GATE_UP:
        return std::make_unique<MoeGateUp>(fp16, backend_buffer);
    case OpType::MOE_DOWN:
        return std::make_unique<MoeDown>(fp16, backend_buffer);
    case OpType::DIV:
        return std::make_unique<Div>(fp16, backend_buffer);
    case OpType::EMBEDDING_FORWARD:
        return std::make_unique<EmbeddingForward>(fp16, backend_buffer);
    case OpType::ERF:
        return std::make_unique<Erf>(fp16, backend_buffer);
    case OpType::FLOOR:
        return std::make_unique<Floor>(fp16, backend_buffer);
    case OpType::GEMM:
        return std::make_unique<Gemm>();
    case OpType::GLOBALAVERAGEPOOL:
        return std::make_unique<GlobalAveragePool>(fp16, backend_buffer);
    case OpType::GRIDSAMPLE:
        return std::make_unique<GridSample>(fp16, backend_buffer);
    case OpType::INSTANCENORM:
        return std::make_unique<InstanceNorm>(fp16, backend_buffer);
    case OpType::LAYERNORM:
        return std::make_unique<LayerNorm>(fp16, backend_buffer);
    case OpType::MATMUL:
        return std::make_unique<MatMul>(use_tensorcore, fp16, backend_buffer);
    case OpType::MAXPOOL2D:
        return std::make_unique<Maxpool2d>(fp16, backend_buffer);
    case OpType::MUL:
        return std::make_unique<Mul>(fp16, backend_buffer);
    case OpType::POW:
        return std::make_unique<Pow>(fp16, backend_buffer);
    case OpType::PRELU:
        return std::make_unique<PRelu>(fp16, backend_buffer);
    case OpType::REDUCE:
        return std::make_unique<Reduce>(fp16, backend_buffer);
    case OpType::RELU:
        return std::make_unique<Relu>(fp16, backend_buffer);
    case OpType::RESHAPE:
        return std::make_unique<Reshape>(fp16, backend_buffer);
    case OpType::RESIZE:
        return std::make_unique<Resize>(fp16, backend_buffer);
    case OpType::SIGMOID:
        return std::make_unique<Sigmoid>(fp16, backend_buffer);
    case OpType::SLICE:
        return std::make_unique<Slice>(fp16, backend_buffer);
    case OpType::SOFTPLUS:
        return std::make_unique<Softplus>(fp16, backend_buffer);
    case OpType::SPLIT:
        return std::make_unique<Split>(fp16, backend_buffer);
    case OpType::SUB:
        return std::make_unique<Sub>(fp16, backend_buffer);
    case OpType::TOPK:
        return std::make_unique<Topk>(fp16);
    case OpType::TRANSPOSE:
        return std::make_unique<Transpose>(fp16, backend_buffer);
    case OpType::SOFTMAX:
        return std::make_unique<Softmax>(fp16, backend_buffer);
    case OpType::NMS:
        return std::make_unique<Nms>(fp16, backend_buffer);
    case OpType::PAD:
        return std::make_unique<Pad>(fp16);
    case OpType::GATHER:
        return std::make_unique<Gather>(fp16);
    case OpType::RANGE:
        return std::make_unique<Range>();
    case OpType::EXPAND:
        return std::make_unique<Expand>(fp16);
    case OpType::SIN:
        return std::make_unique<Sin>(fp16, backend_buffer);
    case OpType::COS:
        return std::make_unique<Cos>(fp16, backend_buffer);
    case OpType::NEG:
        return std::make_unique<Neg>(fp16, backend_buffer);
    case OpType::SQRT:
        return std::make_unique<Sqrt>(fp16, backend_buffer);
    case OpType::WHERE:
        return std::make_unique<Where>();
    case OpType::TANH:
        return std::make_unique<Tanh>(fp16, backend_buffer);
    case OpType::EQUAL:
        return std::make_unique<Equal>();
    case OpType::NONZERO:
        return std::make_unique<NonZero>();
    case OpType::SCATTER_ELEMENTS:
        return std::make_unique<ScatterElements>(fp16);
    case OpType::SCATTER_ROWS_ADD:
        return std::make_unique<ScatterRowsAdd>(fp16);
    case OpType::SINCOS:
        return std::make_unique<SinCos>(fp16);
    case OpType::VISUAL_GRID_EMBED:
        return std::make_unique<VisualGridEmbed>();
    case OpType::SHAPE:
        return std::make_unique<Shape>();
    case OpType::CAST:
        return std::make_unique<Cast>();
    case OpType::SCATTER_ND:
        return std::make_unique<ScatterND>();
    case OpType::SQUEEZE:
        return std::make_unique<SqueezeUnsqueeze>(/*unsqueeze=*/false);
    case OpType::UNSQUEEZE:
        return std::make_unique<SqueezeUnsqueeze>(/*unsqueeze=*/true);
    case OpType::ROTARY_EMBEDDING:
        return std::make_unique<RotaryEmbedding>(fp16, backend_buffer);
    case OpType::FUSED_ELEMWISE:
        return std::make_unique<FusedElemwise>(fp16);
    case OpType::RMSNORM:
        return std::make_unique<RMSNorm>(fp16, backend_buffer);
    case OpType::ATTENTION:
        return std::make_unique<Attention>(fp16, backend_buffer);
    case OpType::REDUCEMEAN:
        return std::make_unique<ReduceMean>(fp16, backend_buffer);
    case OpType::MIN:
        return std::make_unique<Min>(fp16, backend_buffer);
    case OpType::MAX:
        return std::make_unique<Max>(fp16, backend_buffer);
    case OpType::MOD:
        return std::make_unique<Mod>(fp16, backend_buffer);
    case OpType::QUANTIZE_LINEAR:
    case OpType::DEQUANTIZE_LINEAR:
        // One class handles both directions; the input dtype decides at
        // execute() time (fp16->fp8 vs fp8->fp16).
        return std::make_unique<QuantizeLinear>();
    default:
        return nullptr;
    }
}

} // namespace ops
} // namespace vkop

#endif /* OPS_OPERATOR_FACTORY_HPP_ */
