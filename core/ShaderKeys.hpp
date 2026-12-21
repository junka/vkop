// Copyright 2025 @junka
#ifndef CORE_SHADER_KEYS_HPP_
#define CORE_SHADER_KEYS_HPP_

#include <string>

#include "ops/Ops.hpp"

namespace vkop {
namespace core {

// Map (OpType, backend, fp16) to the shader's name inside vkop_shaders.bin.
// Names match the folder-derived key the archive is built under
// (shaders/buffer/add.comp -> archive key "buffer_add"), and this is the one
// place an op's primary shader is decided: Runtime asks it for each node's
// plan, and an op that was handed nothing resolves its own key through it. An
// empty return means "this op has no GPU shader to resolve" -- either because
// it runs on the host (Shape, SqueezeUnsqueeze), or because its fp16 variant
// is not in DUAL_FP16_SHADERS and we do not want to feed the driver the wrong
// shader.
//
// The fp16 flag only affects names: an op whose buffer variant is not in the
// DUAL_FP16_SHADERS list falls back to the non-fp16 key even when fp16 is
// requested.
//
// `bf16` selects the bf16 module instead of the fp16 one. It is a separate
// argument rather than a third value of `fp16` because `fp16` is threaded
// through every op's constructor as the "is this graph half-width" flag
// (Operator::fp16_), and bf16 IS half-width for all of those decisions: the
// storage width, the two-per-word packing, the dispatch geometry and the
// 32-bit arithmetic are all fp16's. Only the archive key differs.
inline std::string shader_key_for(vkop::ops::OpType type, bool backend_buffer,
                                  int fp16, bool bf16 = false) {
    using T = vkop::ops::OpType;
    struct Spec {
        const char *image;
        const char *buffer;
        bool image_fp16;
        bool buffer_fp16;
    };
    // Entries mirror the keys vkop_shaders.bin carries. Ops not listed here
    // (Shape, SqueezeUnsqueeze) run on the host and have no shader to resolve.
    auto lookup_spec = [](T t) -> Spec {
        switch (t) {
        case T::ADD:
            return {"add", "add", true, true};
        case T::ATAN:
            return {"atan", "atan", false, true};
        case T::AVERAGEPOOL:
            return {"averagepool", "averagepool", false, false};
        case T::BATCHNORM:
            return {"batchnorm", "batchnorm", false, false};
        case T::CONCAT:
            return {"concat", "concat", false, true};
        case T::CONV2D:
            return {"conv2d", "conv2d", true, true};
        case T::CONVTRANSPOSE:
            // Buffer-only (there is no image transposed-convolution kernel);
            // buffer/convtranspose.comp ships a -DFP16 build that stores
            // float16_t directly, so the fp16 flag is real.
            return {nullptr, "convtranspose", false, true};
        case T::COS:
            return {"cos", "cos", false, true};
        case T::DIV:
            return {"div", "div", false, true};
        case T::EMBEDDING_FORWARD:
            return {nullptr, "embedding_forward", false, false};
        case T::ERF:
            return {"erf", "erf", false, true};
        case T::EQUAL:
            return {nullptr, "equal", false, false};
        case T::EXPAND:
            return {nullptr, "expand", false, true};
        case T::FLOOR:
            return {"floor", "floor", false, true};
        case T::FUSED_ELEMWISE:
            return {nullptr, "fused_elemwise", false, true};
        case T::GATHER:
            return {nullptr, "gather", false, true};
        case T::GEMM:
            return {nullptr, "gemm", false, false};
        case T::GLOBALAVERAGEPOOL:
            return {"globalaveragepool", "globalaveragepool", false, true};
        case T::GRIDSAMPLE:
            return {"gridsample", "gridsample", false, false};
        case T::INSTANCENORM:
            // Buffer-only (no image twin). The buffer kernel reads x through
            // BUF_LOAD and writes one packed half2 word per thread, so it
            // ships a dual build and an fp16 tensor gets buffer_instance_norm_fp16
            // rather than the fp32 module over half bytes.
            return {nullptr, "instance_norm", false, true};
        case T::LAYERNORM:
            return {"layernorm", "layernorm", false, true};
        case T::MATMUL:
            return {"matmul", "matmul", false, true};
        case T::MAXPOOL2D:
            return {"maxpool2d", "maxpool2d", true, true};
        case T::MAX:
            return {nullptr, "max", false, true};
        case T::MIN:
            return {nullptr, "min", false, true};
        case T::MOD:
            return {nullptr, "mod", false, true};
        case T::MUL:
            return {"mul", "mul", false, true};
        case T::NEG:
            return {"neg", "neg", false, true};
        case T::NMS:
            // The buffer kernel reads through BUF_LOAD, so it ships a packed
            // half2 build; the image kernel carries fp16 in the image format
            // and has no separate _fp16 module.
            return {"nms", "nms", false, true};
        case T::NONZERO:
            return {nullptr, "nonzero", false, false};
        case T::PAD:
            // Buffer-only (no image twin). The buffer kernel reads through
            // BUF_LOAD and ships a packed half2 build, so an fp16 tensor gets
            // buffer_pad_fp16 rather than the fp32 module over half bytes.
            return {nullptr, "pad", false, true};
        case T::POW:
            return {"pow", "pow", false, true};
        case T::PRELU:
            return {"prelu", "prelu", false, true};
        case T::QUANTIZE_LINEAR:
        case T::DEQUANTIZE_LINEAR:
            return {nullptr, "quantize_linear", false, false};
        case T::RANGE:
            return {nullptr, "range", false, false};
        case T::REDUCE:
        case T::REDUCEMEAN:
            return {"reduce", "reduce", false, true};
        case T::RELU:
            return {"relu", "relu", false, true};
        case T::RESHAPE:
            return {"reshape", "reshape", false, true};
        case T::RESIZE:
            return {"resize", "resize", false, true};
        case T::RMSNORM:
            return {nullptr, "rmsnorm", false, true};
        case T::ROTARY_EMBEDDING:
            return {nullptr, "rotary", false, true};
        case T::SCATTER_ELEMENTS:
            return {nullptr, "scatter_elements", false, true};
        case T::SCATTER_ROWS_ADD:
            return {nullptr, "scatter_rows_add", false, true};
        case T::SINCOS:
            return {nullptr, "sincos", false, true};
        case T::SCATTER_ND:
            return {nullptr, "scatternd", false, false};
        case T::SIGMOID:
            return {"sigmoid", "sigmoid", false, true};
        case T::SIN:
            return {"sin", "sin", false, true};
        case T::SLICE:
            return {"slice", "slice", false, true};
        case T::SOFTMAX:
            return {"softmax", "softmax", true, true};
        case T::SOFTPLUS:
            return {"softplus", "softplus", false, true};
        case T::SPLIT:
            return {"split", "split", false, true};
        case T::SQRT:
            return {"sqrt", "sqrt", false, true};
        case T::SUB:
            return {"sub", "sub", false, true};
        case T::TANH:
            return {"tanh", "tanh", false, true};
        case T::TOPK:
            return {nullptr, "topk", false, false};
        case T::TRANSPOSE:
            return {"transpose", "transpose", false, true};
        case T::ATTENTION:
            return {nullptr, "attention", false, true};
        // Three builds each: fp32, native fp16 (float16_t storage) and the
        // packed-half2 variant reachable as <key>_fp16_packed.
        case T::CUMSUM:
            return {nullptr, "cumsum", false, true};
        case T::CONV1D:
            return {nullptr, "conv1d", false, true};
        case T::LINEAR_ATTENTION:
            return {nullptr, "linear_attention", false, true};
        // MTP token pick + embedding row copy: 16-bit data only, one build.
        case T::ARGMAX_EMBED:
            return {nullptr, "argmax_embed", false, false};
        // Strided KV cache window -> contiguous copy: 16-bit, one build.
        case T::KV_COMPACT:
            return {nullptr, "kv_compact", false, false};
        // Routed MoE experts: fp32 and native-fp16 builds.
        case T::MOE_GATE_UP:
            return {nullptr, "moe_gate_up", false, true};
        case T::MOE_DOWN:
            return {nullptr, "moe_down", false, true};
        case T::CAST:
            return {nullptr, "cast", false, false};
        case T::CLIP:
            // Packed-half2 twin (buffer/clip is in DUAL_FP16_SHADERS), so the
            // fp16 flag really resolves a different module.
            return {nullptr, "clip", false, true};
        case T::WHERE:
            return {nullptr, "where", false, false};
        // Host-only ops with no shader to swap.
        case T::SHAPE:
        case T::SQUEEZE:
        case T::UNSQUEEZE:
        case T::UNKNOWN:
        case T::TOTAL_NUM:
        default:
            return {nullptr, nullptr, false, false};
        }
    };

    Spec s = lookup_spec(type);
    const char *base = backend_buffer ? s.buffer : s.image;
    bool dual = backend_buffer ? s.buffer_fp16 : s.image_fp16;
    // Image fallback: if the requested backend has no variant but the other
    // one does (e.g. Attention is buffer-only), still emit the correct key.
    // This is only used when the runtime's backend_buffer_ and the op's
    // actual backend disagree; that mismatch is rare but keeps the archive
    // lookup aligned with what the leaf ctor already bound.
    if (!base) {
        base = backend_buffer ? s.image : s.buffer;
        dual = backend_buffer ? s.image_fp16 : s.buffer_fp16;
        // The prefix has to follow the base we actually took, not the backend
        // that was asked for. Emitting "image_" + the buffer basename produced
        // a key no archive can contain ("image_gemm"), and with no linked-in
        // SPIR-V to mask the miss it now fails hard. shader_map.py's
        // _primary_keys already picks the prefix from the chosen basename;
        // this mirrors it.
        backend_buffer = !backend_buffer;
        if (!base) {
            return std::string();
        }
    }
    std::string key = backend_buffer ? "buffer_" : "image_";
    key += base;
    if (bf16 && dual) {
        // The bf16 build is compiled from the identical source with -DFP16
        // -DBF16 (shaders/common/buffer_common.comp shadows the pack/unpack
        // built-ins), so it exists exactly where the fp16 one does.
        key += "_bf16";
    } else if (fp16 && dual) {
        key += "_fp16";
    }
    return key;
}

} // namespace core
} // namespace vkop

#endif // CORE_SHADER_KEYS_HPP_
