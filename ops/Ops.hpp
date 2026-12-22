// Copyright 2025 @junka
#ifndef OPS_OPS_HPP_
#define OPS_OPS_HPP_

#include <string>
#include <vector>

namespace vkop {
namespace ops {

enum class OpType {
    UNKNOWN,
    ADD,
    ATAN,
    AVERAGEPOOL,
    BATCHNORM,
    CONCAT,
    CONV2D,
    CONVTRANSPOSE,
    DIV,
    ERF,
    FLOOR,
    GEMM,
    INSTANCENORM,
    GLOBALAVERAGEPOOL,
    GRIDSAMPLE,
    LAYERNORM,
    MATMUL,
    MAXPOOL2D,
    MUL,
    POW,
    PRELU,
    REDUCE,
    RELU,
    RESHAPE,
    RESIZE,
    SIGMOID,
    SLICE,
    SOFTMAX,
    SOFTPLUS,
    SPLIT,
    SUB,
    TOPK,
    TRANSPOSE,
    NMS,
    GATHER,
    RANGE,
    EXPAND,
    SQRT,
    SIN,
    COS,
    NEG,
    WHERE,
    TANH,
    EMBEDDING_FORWARD,
    EQUAL,
    NONZERO,
    PAD,
    SCATTER_ELEMENTS,
    SHAPE,
    CAST,
    CLIP,
    SCATTER_ND,
    SQUEEZE,
    UNSQUEEZE,
    ROTARY_EMBEDDING,
    FUSED_ELEMWISE,
    RMSNORM,
    REDUCEMEAN,
    MIN,
    MAX,
    MOD,
    QUANTIZE_LINEAR,
    DEQUANTIZE_LINEAR,
    ATTENTION,
    CUMSUM,
    CONV1D,
    LINEAR_ATTENTION,
    MOE_GATE_UP,
    MOE_DOWN,
    ARGMAX_EMBED,
    KV_COMPACT,
    SCATTER_ROWS_ADD,
    SINCOS = 72,
    VISUAL_GRID_EMBED = 73,
    TOTAL_NUM
};

// Built once: this used to construct ~90 std::strings on every call, and
// Operator::onExecute calls it once per op per round.
inline const std::string &optype_name(const OpType &type) {
    static const std::vector<std::string> names = {
        "Unknown",           // UNKNOWN = 0
        "Add",               // ADD = 1
        "Atan",              // ATAN = 2
        "AveragePool",       // AVERAGEPOOL = 3
        "BatchNorm",         // BATCHNORM = 4
        "Concat",            // CONCAT = 5
        "Conv2d",            // CONV2D = 6
        "ConvTranspose",     // CONVTRANSPOSE = 7
        "Div",               // DIV = 8
        "Erf",               // ERF = 9
        "Floor",             // FLOOR = 10
        "Gemm",              // GEMM = 11
        "InstanceNorm",      // INSTANCENORM = 12
        "GlobalAveragePool", // GLOBALAVERAGEPOOL = 13
        "GridSample",        // GRIDSAMPLE = 14
        "LayerNorm",         // LAYERNORM = 15
        "MatMul",            // MATMUL = 16
        "MaxPool2d",         // MAXPOOL2D = 17
        "Mul",               // MUL = 18
        "Pow",               // POW = 19
        "PRelu",             // PRELU = 20
        "Reduce",            // REDUCE = 21
        "Relu",              // RELU = 22
        "Reshape",           // RESHAPE = 23
        "Resize",            // RESIZE = 24
        "Sigmoid",           // SIGMOID = 25
        "Slice",             // SLICE = 26
        "Softmax",           // SOFTMAX = 27
        "Softplus",          // SOFTPLUS = 28
        "Split",             // SPLIT = 29
        "Sub",               // SUB = 30
        "TopK",              // TOPK = 31
        "Transpose",         // TRANSPOSE = 32
        "Nms",               // NMS = 33
        "Gather",            // GATHER = 34
        "Range",             // RANGE = 35
        "Expand",            // EXPAND = 36
        "Sqrt",              // SQRT = 37
        "Sin",               // SIN = 38
        "Cos",               // COS = 39
        "Neg",               // NEG = 40
        "Where",             // WHERE = 41
        "Tanh",              // TANH = 42
        "EmbeddingForward",  // EMBEDDING_FORWARD = 43
        "Equal",             // EQUAL = 44
        "NonZero",           // NONZERO = 45
        "Pad",               // PAD = 46
        "ScatterElements",   // SCATTER_ELEMENTS = 47
        "Shape",             // SHAPE = 48
        "Cast",              // CAST = 49
        "Clip",              // CLIP = 50
        "ScatterND",         // SCATTER_ND = 51
        "Squeeze",           // SQUEEZE = 52
        "Unsqueeze",         // UNSQUEEZE = 53
        "RotaryEmbedding",   // ROTARY_EMBEDDING = 54
        "FusedElemwise",     // FUSED_ELEMWISE = 55
        "RMSNorm",           // RMSNORM = 56
        "ReduceMean",        // REDUCEMEAN = 57
        "Min",               // MIN = 58
        "Max",               // MAX = 59
        "Mod",               // MOD = 60
        "QuantizeLinear",    // QUANTIZE_LINEAR = 61
        "DequantizeLinear",  // DEQUANTIZE_LINEAR = 62
        "Attention",         // ATTENTION = 63
        "CumSum",            // CUMSUM = 64
        "Conv1d",            // CONV1D = 65
        "LinearAttention",   // LINEAR_ATTENTION = 66
        "MoeGateUp",         // MOE_GATE_UP = 67
        "MoeDown",           // MOE_DOWN = 68
        "ArgmaxEmbed",       // ARGMAX_EMBED = 69
        "KVCompact",         // KV_COMPACT = 70
        "ScatterRowsAdd",    // SCATTER_ROWS_ADD = 71
        "SinCos",            // SINCOS = 72
        "VisualGridEmbed",      // VISUAL_GRID_EMBED = 73
        ""};                 // TOTAL_NUM (should not be accessed)
    if (type >= OpType::TOTAL_NUM)
        return names[0];
    return names[static_cast<int>(type)];
}

inline std::string convert_optype_to_string(const OpType &type) {
    return optype_name(type);
}

inline OpType convert_opstring_to_enum(const std::string &name) {    // Alphabetical order for better readability and maintenance
    if (name == "Add")
        return vkop::ops::OpType::ADD;
    if (name == "Atan")
        return vkop::ops::OpType::ATAN;
    if (name == "Attention")
        return vkop::ops::OpType::ATTENTION;
    if (name == "AveragePool")
        return vkop::ops::OpType::AVERAGEPOOL;
    if (name == "BatchNormalization" || name == "BatchNorm")
        return vkop::ops::OpType::BATCHNORM;
    if (name == "Cast")
        return vkop::ops::OpType::CAST;
    if (name == "Clip")
        return vkop::ops::OpType::CLIP;
    if (name == "Concat")
        return vkop::ops::OpType::CONCAT;
    if (name == "Conv1d" || name == "Conv1D")
        return vkop::ops::OpType::CONV1D;
    if (name == "Conv2d" || name == "Conv")
        return vkop::ops::OpType::CONV2D;
    if (name == "ConvTranspose")
        return vkop::ops::OpType::CONVTRANSPOSE;
    if (name == "Cos")
        return vkop::ops::OpType::COS;
    if (name == "CumSum" || name == "Cumsum")
        return vkop::ops::OpType::CUMSUM;
    if (name == "DequantizeLinear")
        return vkop::ops::OpType::DEQUANTIZE_LINEAR;
    if (name == "Div")
        return vkop::ops::OpType::DIV;
    if (name == "EmbeddingForward")
        return vkop::ops::OpType::EMBEDDING_FORWARD;
    if (name == "Equal")
        return vkop::ops::OpType::EQUAL;
    if (name == "Erf")
        return vkop::ops::OpType::ERF;
    if (name == "Expand")
        return vkop::ops::OpType::EXPAND;
    if (name == "Floor")
        return vkop::ops::OpType::FLOOR;
    if (name == "FusedElemwise")
        return vkop::ops::OpType::FUSED_ELEMWISE;
    if (name == "Gather")
        return vkop::ops::OpType::GATHER;
    if (name == "Gemm")
        return vkop::ops::OpType::GEMM;
    if (name == "GlobalAveragePool")
        return vkop::ops::OpType::GLOBALAVERAGEPOOL;
    if (name == "GridSample")
        return vkop::ops::OpType::GRIDSAMPLE;
    if (name == "InstanceNormalization" || name == "InstanceNorm")
        return vkop::ops::OpType::INSTANCENORM;
    if (name == "LayerNormalization" || name == "LayerNorm")
        return vkop::ops::OpType::LAYERNORM;
    if (name == "LinearAttention" || name == "GatedDeltaNet")
        return vkop::ops::OpType::LINEAR_ATTENTION;
    if (name == "ArgmaxEmbed")
        return vkop::ops::OpType::ARGMAX_EMBED;
    if (name == "KVCompact")
        return vkop::ops::OpType::KV_COMPACT;
    if (name == "MatMul")
        return vkop::ops::OpType::MATMUL;
    if (name == "MoeGateUp")
        return vkop::ops::OpType::MOE_GATE_UP;
    if (name == "MoeDown")
        return vkop::ops::OpType::MOE_DOWN;
    if (name == "Max")
        return vkop::ops::OpType::MAX;
    if (name == "MaxPool2d" || name == "MaxPool")
        return vkop::ops::OpType::MAXPOOL2D;
    if (name == "Min")
        return vkop::ops::OpType::MIN;
    if (name == "Mod")
        return vkop::ops::OpType::MOD;
    if (name == "Mul")
        return vkop::ops::OpType::MUL;
    if (name == "Neg")
        return vkop::ops::OpType::NEG;
    if (name == "Nms")
        return vkop::ops::OpType::NMS;
    if (name == "NonZero")
        return vkop::ops::OpType::NONZERO;
    if (name == "PRelu")
        return vkop::ops::OpType::PRELU;
    if (name == "Pad")
        return vkop::ops::OpType::PAD;
    if (name == "Pow")
        return vkop::ops::OpType::POW;
    if (name == "QuantizeLinear")
        return vkop::ops::OpType::QUANTIZE_LINEAR;
    if (name == "RMSNorm")
        return vkop::ops::OpType::RMSNORM;
    if (name == "Range")
        return vkop::ops::OpType::RANGE;
    if (name == "Reduce")
        return vkop::ops::OpType::REDUCE;
    if (name == "ReduceMean")
        return vkop::ops::OpType::REDUCEMEAN;
    if (name == "Relu")
        return vkop::ops::OpType::RELU;
    if (name == "Reshape")
        return vkop::ops::OpType::RESHAPE;
    if (name == "Resize")
        return vkop::ops::OpType::RESIZE;
    if (name == "RotaryEmbedding")
        return vkop::ops::OpType::ROTARY_EMBEDDING;
    if (name == "ScatterElements")
        return vkop::ops::OpType::SCATTER_ELEMENTS;
    if (name == "ScatterRowsAdd")
        return vkop::ops::OpType::SCATTER_ROWS_ADD;
    if (name == "SinCos")
        return vkop::ops::OpType::SINCOS;
    if (name == "VisualGridEmbed")
        return vkop::ops::OpType::VISUAL_GRID_EMBED;
    if (name == "ScatterND")
        return vkop::ops::OpType::SCATTER_ND;
    if (name == "Shape")
        return vkop::ops::OpType::SHAPE;
    if (name == "Sigmoid")
        return vkop::ops::OpType::SIGMOID;
    if (name == "Sin")
        return vkop::ops::OpType::SIN;
    if (name == "Slice")
        return vkop::ops::OpType::SLICE;
    if (name == "Softmax")
        return vkop::ops::OpType::SOFTMAX;
    if (name == "Softplus")
        return vkop::ops::OpType::SOFTPLUS;
    if (name == "Split")
        return vkop::ops::OpType::SPLIT;
    if (name == "Sqrt")
        return vkop::ops::OpType::SQRT;
    if (name == "Squeeze")
        return vkop::ops::OpType::SQUEEZE;
    if (name == "Sub")
        return vkop::ops::OpType::SUB;
    if (name == "Tanh")
        return vkop::ops::OpType::TANH;
    if (name == "TopK")
        return vkop::ops::OpType::TOPK;
    if (name == "Transpose")
        return vkop::ops::OpType::TRANSPOSE;
    if (name == "Unsqueeze")
        return vkop::ops::OpType::UNSQUEEZE;
    if (name == "Where")
        return vkop::ops::OpType::WHERE;
    printf("Unknown op type: %s\n", name.c_str());
    return vkop::ops::OpType::UNKNOWN;
}

} // namespace ops
} // namespace vkop

#endif /* OPS_OPS_HPP_ */