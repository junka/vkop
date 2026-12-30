"""Whole-graph FP16: what makes -q fp16 produce an FP16 artifact.

`quantize_to_fp16_selective` is a WEIGHT pass. It asks, per initializer,
whether the op that reads it already runs FP16, and downcasts the weight only
then -- which is the right question for a graph an exporter delivered in FP16,
and the reason an FP32-exported convnet converted with -q fp16 stayed FP32
end to end: every Conv's data input is declared FLOAT, so every weight is
refused, and the artifact is the FP32 model under a different name.

Refusing was correct. The runtime takes an op's shader build from the dtype of
the TENSORS it is handed (core/runtime.cpp `op_shader_fp16`, and the
output-allocation marker at `node_inputs[0]->dtype()`), so a lone FP16 weight
behind an FP32 Conv makes that Conv walk a 384-byte table as a 768-byte
operand. Precision is a property of the whole node, not of one input slot, and
one node's dtype is decided by what flows through it.

So this module does not ask "may this weight go FP16". It computes the FP16
DOMAIN of the graph:

  * start assuming every tensor the file declares FLOAT goes FP16;
  * a node that cannot follow the declared dtype (no dual FP16 buffer build,
    or a build the runtime only picks from the --precision flag) has to stay
    FP32, and then every FLOAT tensor it touches has to stay FP32 too;
  * "has to stay FP32" propagates through every node except Cast, in both
    directions, to a fixed point -- the node beside a forced node would run
    FP32 storage under an FP16 build, which is the same garbage in the other
    direction;
  * a sinusoid FusedElemwise is forced FP32 as an island, and when the
    export left no Cast on its output the pass inserts one (Cast to half)
    before propagating, so the island does not drag its consumers wide;
  * Cast is the only node allowed to sit between the two domains, because its
    output dtype is the `to` attribute and `buffer_cast` is dtype-generic. An
    FP32 island with no Cast around it is therefore not a boundary, it is a
    contradiction, and the audit at the end refuses the rewrite rather than
    shipping half a graph.

What is left is the domain: every name in it is declared FLOAT16 in all four
places the file spells a dtype (node inputs, node outputs, graph inputs,
graph outputs -- rewriting by NAME means a tensor two nodes declare
inconsistently comes out consistent), and its FP32 initializers get payload
bytes that match the declaration.

Two deliberate limits:

  * The buffer backend only. The legacy image backend builds every graph input
    as `Tensor<uint16_t>` regardless of the declaration, so there the file's
    dtype says nothing about the run and rewriting it changes nothing.
  * A weight whose magnitude exceeds FP16's largest finite half is reported,
    not blocked: saturating it is what an FP16 export does, and deciding
    between saturating and keeping the tensor wide is the scale-for-kernel
    gate's job, not this pass's.
"""
from typing import Dict, List, Set

import numpy as np
import onnx
from onnx import numpy_helper

try:
    from . import shader_map
    from . import numeric_audit
    from . import bf16_weights
    from . import weight_stream
    from .dag import Node
except ImportError:  # run as a flat script from inside onnx2vkop/, as converter.py supports
    import shader_map
    import numeric_audit
    import bf16_weights
    import weight_stream
    from dag import Node

_FLOAT = onnx.TensorProto.FLOAT
_FLOAT16 = onnx.TensorProto.FLOAT16
# The other half-width float. Same 16-bit storage and 32-bit arithmetic as
# fp16, but 8 exponent bits instead of 5: fp32's range, ~3 significant decimal
# digits. MiniMax-H3 needs it because its activations legitimately exceed
# fp16's 65504 (hidden states reach ~4200 and a 14336-wide FFN accumulation
# crosses the ceiling).
_BFLOAT16 = onnx.TensorProto.BFLOAT16
_DOUBLE = onnx.TensorProto.DOUBLE
# BFLOAT16 is a float like the others: leaving it out made a bf16 declaration
# invisible to _decls/_audit, so an fp16 tensor beside a bf16 one (or a bf16
# one beside an FP32 one) was never reported.
_FLOAT_FAMILY = (_FLOAT, _FLOAT16, _BFLOAT16, _DOUBLE)
_INT32 = onnx.TensorProto.INT32
_INT64 = onnx.TensorProto.INT64
_INT8 = onnx.TensorProto.INT8
_INT4 = onnx.TensorProto.INT4
_UINT4 = onnx.TensorProto.UINT4
_FLOAT4E2M1 = onnx.TensorProto.FLOAT4E2M1
_FLOAT8E4M3FN = onnx.TensorProto.FLOAT8E4M3FN
_FLOAT8E5M2 = onnx.TensorProto.FLOAT8E5M2
# -q formats whose plain weight-only MatMul has a bf16-activation kernel
# (matmul.comp's _bf16 module decodes the payload to fp32 itself):
# Bf16ActivationTest.MatMul{Int8,Int4,Uint4,Nf4}WeightMatchesFp32.
_BF16_QUANT_FORMATS = {"int8": _INT8, "int4": _INT4}
# The fp8 weight formats admitted into the bf16 domain ONLY when the node
# carries the --matmul-quant fp8row448 contract (the CUDA fp8 x fp8 bf16-output
# kernel reads a bf16 activation beside the fp8 weight). A plain fp8 MatMul
# under --act bf16 stays an island (no verified bf16 decode for it).
_BF16_FP8_FORMATS = ("fp8e4m3", "fp8e5m2")
_BF16_FP8_ELEMS = (_FLOAT8E4M3FN, _FLOAT8E5M2)
# The 4-bit payloads the bf16 domain admits beside an activation: int4 and
# uint4 (and nf4, declared NF4 as a UINT4 payload with a vkop_dtype tag, or
# UINT4 storage straight from a streamed entry). Bf16Gate::bf16_int8_weight_slot
# accepts kInt8/kInt4/kUint4/kNF4, and the matmul.comp _bf16 module decodes
# all of them to fp32 (Bf16ActivationTest.MatMul{Int4,Uint4,Nf4}WeightMatchesFp32).
_BF16_4BIT_ELEMS = (_INT4, _UINT4)

# Element-type SPELLINGS a tensor entry may carry where the parser recorded a
# string instead of an ONNX elem_type integer: a graph I/O dtype is always a
# name, and a node value_info with `vkop_dtype` metadata (nf4, above all) now
# records one too. `_decls` reads node entries and must resolve these without
# `int()` raising on the name. Only the float family is mapped -- the pass
# only rewrites floats and treats every other kind as opaque.
_ELEM_BY_NAME = {
    "float32": _FLOAT, "float16": _FLOAT16, "bfloat16": _BFLOAT16,
    "float64": _DOUBLE,
}


def _elem_of(dtype):
    """An entry's dtype as an ONNX elem_type int, or None if unrecognised.

    Accepts what the writer accepts: an int, a float-family name, or a
    low-bit spelling (nf4/uint4/int4/float4e2m1fn/fp8) that _decls has no use
    for. None means "not a float this pass can retype", which is exactly how
    _decls already treats an unknown element type."""
    if isinstance(dtype, (int, np.integer)):
        return int(dtype)
    if isinstance(dtype, str):
        return _ELEM_BY_NAME.get(dtype)
    return None

# MatMul attributes whose epilogue has not been verified with an int8 weight
# beside a bf16 activation (Bf16ActivationTest covers the plain product only).
_BF16_INT8_UNVERIFIED_ATTRS = ("swiglu", "gelu", "epi_bias",
                               "attn_softmax", "down_act")
# The 4-bit (int4/uint4/nf4) sibling of the list above: swiglu IS verified
# (Bf16ActivationTest.MatMul{Int4,Uint4,Nf4}SwiGLUMatchesFp32) on the Vulkan
# routes and in the CUDA bridge's bf16 nibble arm, and the swiglu MatMuls are
# plain [A, W, scale] nodes (no col_bias). The epilogues that have no bf16
# path stay out.
_BF16_4BIT_UNVERIFIED_ATTRS = ("gelu", "epi_bias", "attn_softmax", "down_act")


def _set(v):
    return v not in (None, 0, "0", [0], [])


def _int8_folded(node):
    """An unverified epilogue on an int8 MatMul under --act bf16. swiglu with
    col_bias=1 is not one: every Vulkan route writes the plain int8 product
    (the verified bf16 path) and the pack pass (bf16 mode) adds the bias and
    applies silu(g) * u; the Metal 4 route reads bf16 natively."""
    cb = _set(node.attributes.get("col_bias"))
    return any(_set(node.attributes.get(a))
               and not (a in ("swiglu", "gelu") and cb)
               for a in _BF16_INT8_UNVERIFIED_ATTRS)


def _attr_str(v):
    """An attribute value as a string, unwrapping the single-element list
    spelling and decoding bytes (bytes attributes come from the ONNX parser)."""
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return v


def _attr_int(v, default=0):
    """An attribute value as an int, or None when it is not an integer."""
    v = _attr_str(v)
    if v in (None, ""):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _positive_dim(v):
    """`v` as a positive int dim, or None for a dynamic/unknown/non-positive
    dim (the parser's -1 sentinel and missing entries included)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v) if int(v) > 0 else None
    return None


def _positive_last_dim(entry):
    shape = entry.get("shape") if isinstance(entry, dict) else None
    if not shape:
        return None
    return _positive_dim(shape[-1])


def _fp8_row_fmt(fmt, w_elem):
    """The -q format to gate an fp8 weight by: the recorded format when it is
    an fp8 one, otherwise inferred from the weight's element type. None for a
    weight that is not fp8 at all."""
    if fmt in _BF16_FP8_FORMATS:
        return fmt
    if w_elem == _FLOAT8E4M3FN:
        return "fp8e4m3"
    if w_elem == _FLOAT8E5M2:
        return "fp8e5m2"
    return None


def _fp8_row_matmul(node, fmt):
    """Is this MatMul the --matmul-quant fp8row448 arm under --act bf16?

    Mirrors the runtime's fail-closed contract (ops/Matmul.hpp's
    matmul_quant_ block): an E4M3 weight, B rank 2, [A bf16, W, fp32 scale]
    (or the 2-input [A, W] form before the quantizer appends its scale), a
    bf16 output, N % 64 == 0 and K % 32 == 0, and no
    col_bias/epi_bias/down_act/gelu/attn_softmax/hadamard epilogue. Swiglu is
    allowed (the CUDA fp8 x fp8 bf16-output kernel folds silu(g)*u). transB=1
    is still allowed at this pass time: KnWeightLayout folds it into the
    weight before the runtime sees the node. The converter stamps
    `matmul_quant` AFTER the domain pass, so a missing attribute is fine; one
    that is present must name fp8row448. Every other fp8 MatMul stays an
    island (no other bf16 kernel decodes an fp8 payload) except the col_bias
    form, gated by _fp8_col_bias_matmul."""
    if fmt != "fp8e4m3":
        return False
    # col_bias has its own bf16 path (pack pass + fp8 weight decode); handled
    # by _fp8_col_bias_matmul, not the CUDA fp8row arm.
    if _set(node.attributes.get("col_bias")):
        return False
    if any(_set(node.attributes.get(a))
           for a in _BF16_4BIT_UNVERIFIED_ATTRS):
        return False
    # hadamard=256 runs hadamard256.comp instead of the GEMM.
    if _set(node.attributes.get("hadamard")):
        return False
    if "matmul_quant" in node.attributes:
        if _attr_str(node.attributes.get("matmul_quant")) != "fp8row448":
            return False
    if len(node.inputs) not in (2, 3) or not node.outputs:
        return False
    # The runtime contract needs a rank-2 weight.
    wshape = node.inputs[1].get("shape") or []
    if len(wshape) != 2:
        return False
    trans_b = _attr_int(node.attributes.get("transB", 0), 0)
    if trans_b is None:
        return False
    # transB=1: B is [N, K]; otherwise [K, N].
    if trans_b == 1:
        wn, wk = _positive_dim(wshape[0]), _positive_dim(wshape[1])
    else:
        wk, wn = _positive_dim(wshape[0]), _positive_dim(wshape[1])
    n = _positive_last_dim(node.outputs[0])
    if _set(node.attributes.get("swiglu")):
        # A swiglu fold halves the OUTPUT width; the runtime's n is still the
        # weight's full column count (the output shape is the folded n/2).
        if wn is not None:
            n = wn
        elif n is not None:
            n = 2 * n
    elif n is None:
        n = wn
    k = _positive_last_dim(node.inputs[0])
    if k is None:
        k = wk
    if n is None or k is None:
        return False
    return n % 64 == 0 and k % 32 == 0


def _fp8_col_bias_matmul(node, fmt, decls=None):
    """Is this MatMul an fp8-weight col_bias node the bf16 pack pass can run?

    col_bias fp8 nodes are NOT stamped with `matmul_quant` (the CUDA fp8row
    arm refuses col_bias; ops/Matmul.hpp's matmul_quant_ contract rejects it).
    They run the ordinary Vulkan bf16 route: matmul.comp's _bf16 module
    decodes the fp8 weight (unpack_w8), scales in fp32, writes the bf16
    product into the scratch, and matmul_swiglu_pack adds the fp32 bias (and
    scales). That path takes [A bf16, W fp8, bias fp32(, scale fp32)] with
    N % 8 == 0 (four product columns per output word), and no swiglu/gelu/
    epi_bias/attn_softmax/down_act/hadamard fold (fp8 swiglu has no bf16
    epilogue, and the other folds have no verified bf16 kernel). The byte
    kernels require even K (and transB=1 needs K % 4 == 0 for the transB
    byte decoder; transB is flipped by KnWeightLayout before the runtime)."""
    if fmt != "fp8e4m3" or decls is None:
        # decls gates the fp32 bias/scale slots; they must be FLOAT.
        return False
    if not _set(node.attributes.get("col_bias")):
        return False
    if any(_set(node.attributes.get(a))
           for a in _BF16_INT8_UNVERIFIED_ATTRS):
        return False
    if _set(node.attributes.get("hadamard")):
        return False
    # col_bias fp8 nodes are never fp8row448-stamped; a stamped node would
    # fail the runtime's matmul_quant_ contract (it rejects col_bias).
    if "matmul_quant" in node.attributes:
        return False
    if len(node.inputs) not in (3, 4) or not node.outputs:
        return False
    # The bias (2) and the optional trailing per-column scale (3) are fp32
    # tables read by the pack pass (core/Bf16Gate.cpp bf16_int8_weight_slot).
    bd = decls.get(node.inputs[2].get("name")) or {}
    if bd.get("elem") != _FLOAT:
        return False
    if len(node.inputs) == 4:
        sd = decls.get(node.inputs[3].get("name")) or {}
        if sd.get("elem") != _FLOAT:
            return False
    wshape = node.inputs[1].get("shape") or []
    if len(wshape) != 2:
        return False
    trans_b = _attr_int(node.attributes.get("transB", 0), 0)
    if trans_b not in (0, 1):
        return False
    if trans_b == 1:
        wn, wk = _positive_dim(wshape[0]), _positive_dim(wshape[1])
    else:
        wk, wn = _positive_dim(wshape[0]), _positive_dim(wshape[1])
    n = _positive_last_dim(node.outputs[0])
    if n is None:
        n = wn
    k = _positive_last_dim(node.inputs[0])
    if k is None:
        k = wk
    if n is None or k is None:
        return False
    return n % 8 == 0 and k % 2 == 0 and (trans_b == 0 or k % 4 == 0)


def _bf16_weight_scale_slot(node, index, decls):
    """Is input `index` of `node` a weight-only dequant scale the runtime reads
    at fp32 beside a bf16 activation (core/Bf16Gate.cpp
    bf16_int8_weight_slot)? That is MatMul's fp32 scale at 2 for a byte/4-bit/fp8
    weight (int8, int4, uint4, nf4, fp8e4m3/e5m2) and NVFP4's fp32 global
    scale at 3. The scale must stay fp32: `_bf16_int8_matmul_slots` and
    `bf16_kind_conflicts` rely on it, and the MatMul kernels cast it with
    uintBitsToFloat / as_tensor<float>."""
    if node.op_type != "MatMul" or len(node.inputs) < 2:
        return False
    w_elem = (decls.get(node.inputs[1].get("name")) or {}).get("elem")
    if (index == 2 and len(node.inputs) == 3
            and w_elem in (tuple(_BF16_QUANT_FORMATS.values())
                           + _BF16_4BIT_ELEMS + _BF16_FP8_ELEMS)):
        return True
    if index == 3 and len(node.inputs) == 4:
        if w_elem == _FLOAT4E2M1:
            return True
        if _set(node.attributes.get("col_bias")):
            # col_bias with a quantized byte weight: [A, W, bias fp32, scale fp32].
            return w_elem in (tuple(_BF16_QUANT_FORMATS.values())
                              + _BF16_4BIT_ELEMS + _BF16_FP8_ELEMS)
    return False


# The ops whose `_bf16` build decodes AND encodes bf16 end to end -- the
# converter mirror of core/Bf16Gate.cpp's bf16_activation_op, which the
# runtime enforces at LoadModel. Under --act bf16 these run their _bf16
# module; every other op is an ISLAND that keeps the width the export gave its
# tensors, bounded by boundary Casts (bf16_partition). Spellings are the
# runtime's (ops/Ops.hpp convert_opstring_to_optype), aliases included. Ops
# with a `_bf16` archive key but no verified kernel (Conv, AveragePool, TopK,
# Where, ...) stay off the list.
BF16_ACT_OPS = frozenset({
    # shaders/common/binary_elementwise_body.comp (bdec2/benc2)
    "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max", "Mod",
    # BUF_LOAD / BUF_PACK2 under -DBF16
    "Split", "LayerNormalization", "LayerNorm", "RMSNorm", "Softmax",
    # route-gated inside the op (KernelSelect matmul_route_takes_bf16_act,
    # Attention's half_q routing)
    "MatMul", "Attention",
    # Byte movers: they copy or alias 16-bit words and never decode one
    # (Reshape aliases the input buffer, Slice's _bf16 module is the fp16
    # word mover, Squeeze/Unsqueeze are host aliases).
    # Bf16ActivationTest.LoadModelMovesBf16BitsThroughByteMovers.
    "Reshape", "Slice", "Squeeze", "Unsqueeze",
    # shaders/common/unary_elementwise_body.comp (UDEC2/UENC2) + clip.comp
    "Sin", "Cos", "Sigmoid", "Tanh", "Erf", "Sqrt", "Relu", "Neg", "Floor",
    "Atan", "Softplus", "Clip",
    # movers: expand.comp (BUF_LOAD/BUF_PACK2), concat.comp (16-bit words),
    # transpose.comp (BUF_BITS16), pad.comp (+ a host-encoded bf16 constant)
    "Expand", "Concat", "Transpose", "Pad",
    # Per-operand formats (_BF16_OTHER_FLOAT_SLOTS): FusedElemwise's per-input
    # dtype codes, Gather's -DBF16_OUT from a bf16/fp16/fp32 table. Cast is
    # the boundary itself (cast.comp modes 3-6 convert fp32/fp16/bf16); it is
    # listed so the two tables stay one-for-one with Bf16Gate.
    "FusedElemwise", "Gather", "Cast",
    # BUF_LOAD / BUF_UNPACK2 / BUF_PACK2 under -DBF16 (tests/Bf16DataMoveTest)
    "RotaryEmbedding", "Resize", "MaxPool", "MaxPool2d", "GlobalAveragePool",
    "Reduce", "ReduceMean", "InstanceNormalization", "InstanceNorm", "PRelu",
    # own bf16 codec (cumsum.comp uint16_t storage, scatter_elements.comp CAS)
    "CumSum", "Cumsum", "ScatterElements",
    # own bf16 codec (scatter_rows_add.comp word CAS, same as scatter_elements)
    "ScatterRowsAdd",
    # own bf16 codec (sincos.comp: packed output words, fp32/16-bit phase)
    "SinCos",
    # Host-only: builds its outputs from decoded fp32 tables at the declared
    # output widths (ops/VisualGridEmbed.hpp).
    "VisualGridEmbed",
})

# The ops that carry 16-bit words through unchanged. Under --act bf16 they
# take the width of their DATA input (input 0) instead of having one of their
# own: a Reshape between two fp16 islands stays fp16 (no Cast pair around
# it), one between two bf16 ops is bf16. Each has fp32, fp16 and bf16 builds,
# so whichever width arrives runs. Flatten and Identity never reach the
# runtime (the optimizer lowers/removes them) but are movers all the same.
_BF16_MOVERS = frozenset({"Reshape", "Slice", "Squeeze", "Unsqueeze", "Split",
                          "Transpose", "Flatten", "Identity"})

# Operand slots of a bf16 node that may hold ANOTHER float width, because the
# kernel (or the host) reads that operand at its own format -- the converter
# mirror of core/Bf16Gate.cpp's bf16_other_float_ok. One table serves both the
# partition (no Cast where the reader takes the width as it is) and the
# finished-graph refusal (bf16_kind_conflicts):
#   "any"   fp32, fp16 or bf16: every FusedElemwise input (per-input dtype
#           code), Gather's table (-DBF16_OUT), Clip's min/max and Pad's
#           constant_value (scalars the host reads by their own kind);
#   "fp32"  fp32 or bf16 only: RotaryEmbedding's cos/sin. rotary.comp reads
#           an fp32 table at fp32 stride (RotaryPC::cs_fp32) and a 16-bit one
#           in X's own format, so an fp16 table beside bf16 X is NOT legal.
# Cast is not listed: every operand of a Cast is any width (its kind "cast").
# op -> {input slot: rule}; slot None means every input.
_BF16_OTHER_FLOAT_SLOTS = {
    "FusedElemwise": {None: "any"},
    "Gather": {0: "any"},
    "Clip": {1: "any", 2: "any"},
    "Pad": {2: "any"},
    "RotaryEmbedding": {1: "fp32", 2: "fp32"},
    "SinCos": {1: "fp32"},
    # Host-only: the inv tables are fp32 by contract, the lin_dh/pos_embed
    # tables are decoded per kind, and output 1 (phase) is always fp32.
    "VisualGridEmbed": {None: "any", 4: "fp32", 5: "fp32"},
}


# The same idea for the fp16 pass: operand slots its shader reads at a width
# OTHER than the node's data width, so a forced/kept-FP32 slot must not drag
# the node wide through the propagation.
#
# RotaryEmbedding is the one op that needs it, and it is what makes a RoPE
# block's attention affordable at all. rotary.comp reads cos/sin at their own
# stride, chosen on the host from the table's REAL dtype
# (ops/RotaryEmbedding.hpp: `pc.cs_fp32 = inputs[1]->dtype() != uint16_t`), and
# the fp32 build's internal arithmetic is then bit-identical to an
# fp32-table/fp32-X run -- the header states that property as the reason the
# Cast pair around RE can be folded away. So an fp16 X beside an fp32 cos/sin
# is a SUPPORTED combination, not a mixed-width corruption.
#
# Without this, _hold_phase_chains correctly keeps the phase (and therefore
# cos/sin) in FP32, the propagation reaches RotaryEmbedding through that table,
# forces X wide too, and the whole attention block collapses. Measured on the
# MiniMax-H3 VAE decoder, where it left `domain` at 255 of 2340 tensors.
_FP16_OTHER_WIDTH_SLOTS = {
    "RotaryEmbedding": {1, 2},  # cos, sin
    "SinCos": {1},              # table-mode M is fp32 by contract
}


def _bf16_slot_rule(op_type, index):
    """None (bf16 only), "any" or "fp32" -- see _BF16_OTHER_FLOAT_SLOTS."""
    rules = _BF16_OTHER_FLOAT_SLOTS.get(op_type)
    if not rules:
        return None
    return rules.get(index, rules.get(None))

# Graph outputs that keep the export's width under --act bf16 even when a bf16
# op produces them: the LLM drivers read `logits` through the GPU TopK
# post-process (llm_common.hpp register_gpu_argmax) and TopK has no bf16
# kernel, so a Cast bf16 -> export width is put in front of them instead.
_BF16_KEEP_OUTPUTS = frozenset({"logits"})

# Slots in which a bf16 tensor is a WEIGHT, read beside activations of any
# width (core/Bf16Gate.hpp bf16_weight_slot).
_BF16_WEIGHT_SLOTS = {"MatMul": (1,), "Gemm": (1,), "Gather": (0,)}

# MatMul attributes whose kernel has no bf16 read: the SwiGLU down fold
# (matmul_down_act.comp, fp16-only). The runtime refuses a bf16 A on it. The
# gate/up fold (swiglu), the QK^T epilogue (epi_bias, bf16 mask decode) and the
# fused attn_softmax row kernel all run in the _bf16 module, as does odd N
# (reduce + a bf16-encoding pack pass) -- Bf16ActivationTest covers each.
_BF16_MATMUL_FOLDS = ("down_act",)

# Q/DQ operands that are quantisation METADATA, not activation data: the scale
# (input 1) and the zero point (input 2). They are read through the op's push
# constant by ops/QuantizeLinear.hpp, so their width is the op's own contract,
# not the graph's activation width -- and every consumer of a scale wants fp32:
#   * the scalar readback widens/decodes it (it already handles fp32 and fp16);
#   * the weight fold (PreQuantizedWeights) demands a FLOAT scale table, and a
#     folded Q/DQ pair's scale becomes MatMul's `a_scale` attribute;
#   * a scale near its format's smallest grid (an activation absmax under
#     ~1e-4 on an int8 grid) is in fp16's subnormal range, where the relative
#     error of the whole quantization is the subnormal's.
# Leaving them in the domain retyped `a_s` to fp16 on every external QDQ graph.
_QDQ_METADATA_SLOTS = {
    "QuantizeLinear": (1, 2),
    "DequantizeLinear": (1, 2),
}

# The qwen3_5 linear-attention ops take mixed widths by design: their DATA
# tensors follow the artifact's dtype while their recurrent state is fp32
# (HF runs the whole gated-delta recurrence in fp32, and a half state drifts
# over a long decode). Their kernels bind each tensor at its own dtype, so a
# mixed operand set is the intended form rather than the corruption the dtype
# guard exists for -- hence the exemption in _audit below.
#
# op_type -> (state input indices, state output indices)
_STATE_SLOTS = {
    "Conv1d": ((2,), (1,)),
    "Conv1D": ((2,), (1,)),
    "LinearAttention": ((5,), (1,)),
    "GatedDeltaNet": ((5,), (1,)),
    # The per-row scales of an int8 MoE expert pool (onnx2vkop/moe_quant.py):
    # the kernels read them as fp32 whatever the activation width, and a row
    # whose absmax is under 0.0078 would put its scale in fp16's subnormals.
    "MoeGateUp": ((3,), ()),
    "MoeDown": ((4,), ()),
}

# Name prefixes of the state tensors those ops carry. Matching by NAME as well
# as by slot is what covers the view nodes the exporter puts around a state (a
# batch-dim Unsqueeze, a Reshape): the op-level slots stop at the custom node,
# but the view's output is still a state and must stay FP32.
_STATE_NAME_PREFIXES = ("conv_state", "recurrent_state")

# Ops whose SHADER reads each operand at that operand's own width, so a mixed
# operand set is supported rather than a corruption. FusedElemwise exists
# precisely to straddle a Cast: its program carries a per-input fp16 flag
# (shaders/buffer/fused_elemwise.comp's load helpers) and the build dtype
# follows the terminal OUTPUT, not input[0] (core/runtime.cpp's op_shader_fp16).
_MIXED_WIDTH_OPS = {"FusedElemwise", "VisualGridEmbed"}

# The RMSNorm variance chain, whose square has to run in FP32:
#
#     Pow(x, 2) -> Reduce -> FusedElemwise      (Add(eps)+Sqrt, fused)
#
# `x**2` on a hidden state of magnitude ~890 is ~7.9e5, past fp16's 65504, so
# the packed store saturates to +Inf and everything downstream is NaN.
# Measured on MiniMax-H3's denoiser at seq=160 with VKOP_NAN_SCAN=1:
#   FIRST NaN/Inf at Pow_5416, in[0] min=-889.5 max=462.5, out=7c00
#
# The shape is the LOWERED spelling, not the exported one: the optimizer turns
# ReduceMean into Reduce and folds Add(eps)+Sqrt into one FusedElemwise.
# Matching the export's Pow -> ReduceMean -> Add -> Sqrt found zero chains.
_VARIANCE_CHAIN = ("Pow", "Reduce", "FusedElemwise")

# What a Sin/Cos phase is computed from (see GraphFp16._hold_phase_chains).
# FusedElemwise is here for the two reasons its result may need to stay wide:
# the exported phase (t*1000*freq) and -- since Sin/Cos became chainable
# opcodes -- the pointwise program that computes it (see
# GraphFp16._hold_fused_narrow_phase).
_PHASE_OPS = {"FusedElemwise", "Mul", "Add", "Sub", "Div", "Neg", "Unsqueeze",
              "Squeeze", "Reshape", "Expand", "Concat", "Transpose", "MatMul",
              "Gather", "Slice", "Cast", "Where"}
_PHASE_CONE_MAX = 32

# FusedElemwise op codes OP_SIN / OP_COS (shaders/buffer/fused_elemwise.comp,
# mirrored by optimizer.FusionOptimizer._FUSED_OP_CODES). Duplicated as plain
# ints because fp16_graph must not import the optimizer (the optimizer imports
# this module); model/pypi/tests/test_fused_op_codes.py holds them to the
# shader's #defines.
_FUSED_SIN = 24
_FUSED_COS = 25

# Largest finite half. Past this a value rounds to Inf, and the fp16 kernels
# have no saturation path -- the reference exporter does the same and calls it
# a lossy conversion.
_FP16_MAX = 65504.0


class GraphFp16:
    """Compute and apply the FP16 domain of a DAG."""

    @staticmethod
    def _decls(dag_model) -> Dict[str, dict]:
        """{tensor name: {"elem", "float", "slots"}} over the whole file.

        Reads the same four places the writer does. Node input/output entries
        carry the ONNX elem_type int the parser recorded from shape inference;
        graph inputs/outputs carry the dtype NAME `_io_dtype_name` resolved.
        An entry with no dtype at all -- a tensor reference the parser could
        not resolve -- is left out: nothing here may invent a declaration, and
        the runtime takes such a tensor from its producer anyway.

        `elem` keeps the widest declaration seen for the name, because two
        nodes disagreeing about one tensor is a bug in the graph and the
        conservative reading (FLOAT beats DOUBLE beats FLOAT16) is the one that
        can still be rewritten into something coherent.
    """
        decls: Dict[str, dict] = {}
        rank = {_FLOAT: 4, _DOUBLE: 3, _BFLOAT16: 2, _FLOAT16: 1}

        def note(name, elem, slot=None):
            d = decls.get(name)
            if d is None:
                decls[name] = d = {"elem": elem, "float": False, "slots": []}
            if slot is not None:
                d["slots"].append(slot)
            if elem in _FLOAT_FAMILY:
                d["float"] = True
                if rank[elem] > rank.get(d["elem"], 0):
                    d["elem"] = elem
            elif not d["float"]:
                d["elem"] = elem

        for node in dag_model.nodes.values():
            for entry in list(node.inputs) + list(node.outputs):
                name = entry.get("name")
                if name is None or "dtype" not in entry:
                    continue
                elem = _elem_of(entry["dtype"])
                if elem is None:
                    continue
                note(name, elem,
                     (entry, "dtype") if elem in _FLOAT_FAMILY else None)

        for entry in list(dag_model.inputs) + list(dag_model.outputs):
            name = entry.get("name")
            dtype = entry.get("dtype")
            if name is None or dtype is None:
                continue
            elem = {"float32": _FLOAT, "float16": _FLOAT16,
                    "bfloat16": _BFLOAT16}.get(dtype)
            if elem is None and isinstance(dtype, int):
                elem = dtype
            note(name, elem if elem is not None else 0,
                 (entry, "dtype") if elem in _FLOAT_FAMILY else None)

        for name, init in dag_model.initializers.items():
            if name in decls:
                # Merge the payload's own type into the widest view. An
                # initializer NO node references is not in the domain either:
                # it has no declaration to be consistent with and no consumer
                # to satisfy, and rewriting the bytes of a tensor the graph
                # does not read is not what a precision pass is for -- the
                # weight pass below reaches the same verdict ("no consumers").
                note(name, int(init.data_type))
        return decls

    @staticmethod
    def _bf16_int8_matmul_slots(node, decls, quantized):
        """Input slots of a plain int8/4-bit weight-only MatMul that may hold
        a non-bf16 operand under --act bf16: the weight B (1) and, once the
        quantizer has added it, its fp32 dequant scale (2) or col_bias slots
        (bias at 2, scale at 3). Empty for any other node. The weight is
        recognised either by the -q format the caller recorded or, after
        quantization, by its payload declaration."""
        if node.op_type != "MatMul" or len(node.inputs) < 2:
            return ()
        wname = node.inputs[1].get("name")
        fmt = quantized.get(wname) if isinstance(quantized, dict) else None
        wd = decls.get(wname) or {}
        w_elem = wd.get("elem")
        # fp8 + bf16 activation (--matmul-quant fp8row448): [A bf16, W e4m3,
        # scale fp32] (or the 2-input [A, W] form before the quantizer appends
        # the scale), or the col_bias form [A, W e4m3, bias fp32(, scale fp32)]
        # which runs the Vulkan bf16 byte route + pack pass. The CUDA fp8 x
        # fp8 bf16-output arm reads the bytes and the fp32 scale; swiglu is its
        # only allowed fold (the kernel's epilogue applies silu(g)*u) and
        # _fp8_row_matmul gates the rest of the contract (E4M3 only, N % 64,
        # K % 32, no epilogue). Without matmul_quant the weight is only marked
        # by its format here (the attribute is stamped after this pass). An
        # E5M2 weight is still fp8 (so it is gated here, not by the int8/4-bit
        # path below) and both gates refuse it: there is no fp8row kernel for
        # E5M2.
        if fmt in _BF16_FP8_FORMATS or w_elem in _BF16_FP8_ELEMS:
            f8 = _fp8_row_fmt(fmt, w_elem)
            if _set(node.attributes.get("col_bias")):
                if f8 != "fp8e4m3" or not _fp8_col_bias_matmul(
                        node, f8, decls):
                    return ()
                if len(node.inputs) == 3:
                    sd = decls.get(node.inputs[2].get("name")) or {}
                    if sd.get("elem") == _FLOAT:
                        return (1, 2)
                elif len(node.inputs) == 4:
                    bd = decls.get(node.inputs[2].get("name")) or {}
                    td = decls.get(node.inputs[3].get("name")) or {}
                    if bd.get("elem") == _FLOAT and td.get("elem") == _FLOAT:
                        return (1, 2, 3)
                return ()
            if not _fp8_row_matmul(node, f8):
                return ()
            if len(node.inputs) == 2:
                return (1,)
            if len(node.inputs) == 3:
                sd = decls.get(node.inputs[2].get("name")) or {}
                if sd.get("elem") == _FLOAT:
                    return (1, 2)
            return ()
        # A 4-bit weight (int4/uint4/nf4): the plain product and the swiglu
        # fold stay in the bf16 domain ([A, W, scale]; the swiglu=1 MatMuls
        # carry no col_bias). The col_bias form ([A, W, bias fp32, scale])
        # is shared with int8 and is handled by the common path below; the
        # other folds still have no bf16 4-bit path.
        four_bit = (w_elem in _BF16_4BIT_ELEMS or fmt in ("int4", "nf4"))
        if (w_elem != _FLOAT4E2M1 and four_bit
                and not _set(node.attributes.get("col_bias"))):
            if any(_set(node.attributes.get(a))
                   for a in _BF16_4BIT_UNVERIFIED_ATTRS):
                return ()
            if len(node.inputs) == 2:
                return (1,)
            if len(node.inputs) == 3:
                sd = decls.get(node.inputs[2].get("name")) or {}
                if sd.get("elem") == _FLOAT:
                    return (1, 2)
            return ()
        if _int8_folded(node):
            return ()
        # An imported NVFP4 weight (PreQuantizedWeights' fold of the two-level
        # DequantizeLinear chain): [A, W e2m1, block scale e4m3, global fp32].
        # Bf16ActivationTest.MatMulNvfp4WeightMatchesFp32.
        if w_elem == _FLOAT4E2M1:
            if len(node.inputs) != 4:
                return ()
            sd = decls.get(node.inputs[2].get("name")) or {}
            gd = decls.get(node.inputs[3].get("name")) or {}
            if sd.get("elem") == _FLOAT8E4M3FN and gd.get("elem") == _FLOAT:
                return (1, 2, 3)
            return ()
        if (fmt not in _BF16_QUANT_FORMATS and
                w_elem not in tuple(_BF16_QUANT_FORMATS.values())
                + _BF16_4BIT_ELEMS):
            return ()
        if len(node.inputs) == 2:
            return (1,)
        sd = decls.get(node.inputs[2].get("name")) or {}
        if _set(node.attributes.get("col_bias")):
            # [A, W, bias fp32(, scale fp32)]
            if len(node.inputs) == 3 and sd.get("elem") == _FLOAT:
                return (1, 2)
            td = decls.get(node.inputs[3].get("name")) or {} \
                if len(node.inputs) == 4 else {}
            if sd.get("elem") == _FLOAT and td.get("elem") == _FLOAT:
                return (1, 2, 3)
            return ()
        if len(node.inputs) == 3 and sd.get("elem") == _FLOAT:
            return (1, 2)
        return ()

    @staticmethod
    def _bf16_node_blocker(node, decls, quantized):
        """Why an allow-listed op still cannot run this NODE in bf16."""
        if node.op_type == "MatMul":
            for a in _BF16_MATMUL_FOLDS:
                v = node.attributes.get(a)
                if v not in (None, 0, "0", [0], []):
                    return f"MatMul {a}: no bf16 kernel for the fold"
            wname = node.inputs[1].get("name") if len(node.inputs) > 1 \
                else None
            if wname in quantized:
                # `quantized` maps a weight to its -q format when the caller
                # knows it. A plain int8 weight-only MatMul runs in matmul.comp's
                # _bf16 module (byte B decoded to fp32, fp32 per-column scale;
                # Bf16ActivationTest.MatMulInt8WeightMatchesFp32); every other
                # quantized format has no bf16-activation kernel.
                fmt = quantized.get(wname) if isinstance(quantized, dict) \
                    else None
                wd = decls.get(wname) or {}
                # fp8 weight (--matmul-quant fp8row448): the CUDA fp8 x fp8
                # bf16-output kernel reads bf16 A beside the fp8 bytes; swiglu
                # is its only allowed fold. _fp8_row_matmul gates the rest
                # (E4M3 only, N % 64, K % 32, no epilogue). The col_bias form
                # takes the Vulkan bf16 byte route + pack pass instead
                # (_fp8_col_bias_matmul).
                if (fmt in _BF16_FP8_FORMATS
                        or wd.get("elem") in _BF16_FP8_ELEMS):
                    f8 = _fp8_row_fmt(fmt, wd.get("elem"))
                    if _set(node.attributes.get("col_bias")):
                        ok = (f8 == "fp8e4m3"
                              and _fp8_col_bias_matmul(node, f8, decls))
                    else:
                        ok = _fp8_row_matmul(node, f8)
                    if not ok:
                        return ("MatMul: a quantized weight has no bf16-"
                                "activation kernel")
                else:
                    # A 4-bit weight (int4/nf4/uint4): the plain product and the
                    # swiglu fold have a bf16 kernel (matmul.comp's _bf16 module
                    # and the CUDA bridge's bf16 nibble arm;
                    # Bf16ActivationTest.MatMul{Int4,Uint4,Nf4}{,SwiGLU}MatchesFp32).
                    # Other epilogues stay islands.
                    four_bit = (fmt in ("int4", "nf4")
                                or wd.get("elem") in _BF16_4BIT_ELEMS)
                    if four_bit:
                        if any(_set(node.attributes.get(a))
                               for a in _BF16_4BIT_UNVERIFIED_ATTRS):
                            return ("MatMul: a quantized weight has no bf16-"
                                    "activation kernel")
                    else:
                        folded = _int8_folded(node)
                        if fmt not in _BF16_QUANT_FORMATS or folded:
                            return ("MatMul: a quantized weight has no bf16-"
                                    "activation kernel")
        int8_slots = GraphFp16._bf16_int8_matmul_slots(node, decls, quantized)
        for i, entry in enumerate(list(node.inputs) + list(node.outputs)):
            if i in int8_slots:
                continue
            d = decls.get(entry.get("name"))
            if d is None or d["float"] or d["elem"] in (0, _INT32,
                                                        _INT64):
                continue
            return (f"{node.op_type}: operand '{entry.get('name')}' is "
                    f"elem type {d['elem']}, which no bf16 kernel binds "
                    "beside bf16")
        return None

    @staticmethod
    def _candidates(dag_model, decls, half: str) -> Set[str]:
        """The names the domain pass may retype.

        FLOAT always. Under bf16 also FLOAT16: every LLM export in the repo
        declares its activations FLOAT16, and bf16 is a different 16-bit
        format, not "the half that is already there" -- leaving them out made
        `-q bf16 --act bf16` on GLM-Edge retype 0 tensors.
        """
        kinds = (_FLOAT, _FLOAT16) if half == "bf16" else (_FLOAT,)
        candidates = {n for n, d in decls.items() if d["elem"] in kinds}
        # The qwen3_5 linear-attention ops follow the dtype for their DATA
        # tensors but keep their recurrent STATE in fp32: HF runs the whole
        # gated-delta recurrence in fp32, and a half state drifts over a long
        # decode (see ops/LinearAttention.hpp and ops/Conv1d.hpp). Their state
        # slots are therefore never candidates, so the propagation below cannot
        # pull them into the domain -- and because a group is one shader over
        # all its tensors, dropping the state from the group is what lets the
        # rest of the node be fp16.
        for n in [n for n in candidates if n.startswith(_STATE_NAME_PREFIXES)]:
            candidates.discard(n)
        for node in dag_model.nodes.values():
            slots = _STATE_SLOTS.get(node.op_type)
            if slots is None:
                continue
            in_idx, out_idx = slots
            for i in in_idx:
                if i < len(node.inputs):
                    candidates.discard(node.inputs[i].get("name"))
            for i in out_idx:
                if i < len(node.outputs):
                    candidates.discard(node.outputs[i].get("name"))
        # A Q/DQ scale and zero point are quantisation metadata read by the
        # op's push constant, not activation data; see _QDQ_METADATA_SLOTS.
        for node in dag_model.nodes.values():
            for i in _QDQ_METADATA_SLOTS.get(node.op_type, ()):
                if i < len(node.inputs):
                    candidates.discard(node.inputs[i].get("name"))
        # A `col_bias` MatMul's bias (and the per-column scale after it) is an
        # fp32 table the pack pass reads with `as_tensor<float>`, never
        # activation data: dropping it from the candidates is what keeps the
        # payload fp32 when the graph around it goes half. (The bf16 pass has
        # the same rule -- _BF16_OTHER_FLOAT_SLOTS + the cb_w exemption in
        # _apply_bf16_casts.)
        for node in dag_model.nodes.values():
            if node.op_type != "MatMul" or not _set(
                    node.attributes.get("col_bias")):
                continue
            for i in (2, 3):
                if i < len(node.inputs):
                    candidates.discard(node.inputs[i].get("name"))
        # SinCos table mode's M table is fp32 by contract (the shader reads
        # it as float words, never at the activation width).
        for node in dag_model.nodes.values():
            if node.op_type == "SinCos" and len(node.inputs) > 1:
                candidates.discard(node.inputs[1].get("name"))
        # VisualGridEmbed's RoPE inv tables are fp32 by contract (the phase
        # output is always fp32 and the op reads them as float words).
        for node in dag_model.nodes.values():
            if node.op_type == "VisualGridEmbed":
                for i in (4, 5):
                    if i < len(node.inputs):
                        candidates.discard(node.inputs[i].get("name"))
        return candidates

    @staticmethod
    def plan(dag_model, half: str = "fp16", quantized=None) -> dict:
        """{domain, forced, reasons, blockers, conflicts} for this DAG.

        Computes the plan; the only thing it can write is a boundary Cast
        inserted around an FP32 sinusoid FusedElemwise whose export left the
        Cast out (see _bound_sinusoid_islands), plus the RMSNorm variance
        Casts (_widen_variance_chains). `blockers` maps a node name to why it
        cannot enter the domain, which is what makes a partially-rewritten
        graph explainable: the FP32 island is always reachable from a named
        op.

        half="bf16" is not a propagation: an op with no bf16 kernel is an
        island behind boundary Casts (cast.comp converts fp32/fp16/bf16), so
        the answer is bf16_partition's, reported in this method's shape.
        """
        if half == "bf16":
            part = GraphFp16.bf16_partition(dag_model, quantized=quantized)
            return {"decls": part["decls"], "domain": part["domain"],
                    "forced": part["forced"], "reasons": {},
                    "blockers": part["blockers"], "conflicts": [],
                    "partition": part}
        # A sinusoid FusedElemwise is an FP32 island (see
        # _hold_fused_narrow_phase). Give its output a Cast-to-half boundary
        # first, when the export did not spell one out: without it the
        # propagation below drags the island's consumers -- and through them
        # the whole graph -- back to FP32 (the audio VAE decoder collapsed to
        # 259 of 1861 tensors). Runs before _decls so the new tensor is read
        # at its half width by every pass below.
        decls0 = GraphFp16._decls(dag_model)
        boundary_casts = GraphFp16._bound_sinusoid_islands(dag_model, decls0)
        decls = GraphFp16._decls(dag_model)
        candidates = GraphFp16._candidates(dag_model, decls, half)

        # Propagation unit: the FLOAT-declared names of one node. An op runs a
        # single shader over all of them, so one that must stay FP32 keeps them
        # all FP32.
        group_of = {
            node.name: {e["name"] for e in list(node.inputs) + list(node.outputs)
                        if e.get("name") in candidates}
            for node in dag_model.nodes.values()}
        # A linear-attention op's state tensors are fp32 by design, so they must
        # not be in any propagation group: a group is "one shader over all of
        # these", and a state in it would drag the data tensors to FP32 (or the
        # state to FP16) whichever way the queue went.
        for node in dag_model.nodes.values():
            slots = _STATE_SLOTS.get(node.op_type)
            if slots is None:
                continue
            in_idx, out_idx = slots
            names = {node.inputs[i].get("name") for i in in_idx
                     if i < len(node.inputs)}
            names |= {node.outputs[i].get("name") for i in out_idx
                      if i < len(node.outputs)}
            group_of[node.name] -= names
        # Same shape of rule, different reason: these slots are read at their
        # OWN width by the shader (RotaryEmbedding's cos/sin -- see
        # _FP16_OTHER_WIDTH_SLOTS), so they must not be part of the node's
        # "one shader over all of these" unit. The propagation then cannot
        # carry a forced table into X, nor a half X into the table; each side
        # is decided by its own producers.
        for node in dag_model.nodes.values():
            slots = _FP16_OTHER_WIDTH_SLOTS.get(node.op_type)
            if slots is None:
                continue
            group_of[node.name] -= {node.inputs[i].get("name") for i in slots
                                    if i < len(node.inputs)}
        # The column bias of a `col_bias` MatMul is read by the pack pass as an
        # fp32 table (`core::as_tensor<float>(inputs[2])` in ops/Matmul.hpp's
        # execute_core scratch branch, consumed by matmul_swiglu_pack.comp),
        # whatever width the product around it runs at. It is
        # therefore NOT part of the node's "one shader over all of these" unit:
        # leaving it in would downcast the [N] table to fp16 with the
        # activation and the runtime would read a half tensor as floats. The
        # bf16 pass already exempts the same two slots for the same reason
        # (_BF16_OTHER_FLOAT_SLOTS + the cb_w rule in _apply_bf16_casts); this
        # is the fp16 half of that contract. Slots: 2 is the bias, 3 the
        # per-column scale a quantized fold puts after it.
        for node in dag_model.nodes.values():
            if node.op_type != "MatMul" or not _set(
                    node.attributes.get("col_bias")):
                continue
            group_of[node.name] -= {node.inputs[i].get("name")
                                    for i in (2, 3)
                                    if i < len(node.inputs)}
        touched: Dict[str, List[str]] = {}
        for node_name, group in group_of.items():
            for name in group:
                touched.setdefault(name, []).append(node_name)

        forced: Set[str] = set()
        reasons: Dict[str, str] = {}
        blockers: Dict[str, str] = {}
        queue: List[str] = []

        def force(names, why):
            for name in names:
                if name in candidates and name not in forced:
                    forced.add(name)
                    reasons.setdefault(name, why)
                    queue.append(name)

        def classify(op):
            if op == "Cast":
                return "boundary"
            if op == "Constant":
                # A Constant's output IS the literal, so it has no width of
                # its own: it reads nothing and a shader never picks a build
                # from it. Its buffer must simply match what its consumers'
                # shader reads, which the group already encodes -- every
                # consumer's group holds this name, so a consumer forced FP32
                # forces the literal too, and one left in the domain takes it
                # along. Forcing the group HERE (what "blocked" does) instead
                # seeds the propagation queue with the literal and drags every
                # consumer wide (471 of 3849 blockers, on the un-folded VAE
                # decoder graph).
                #
                # The conversion pipeline rarely reaches this: ConstantFolder
                # runs BEFORE this pass and materializes most Constants into
                # initializers, which are decided by the payload loop in
                # apply() instead. Where a Constant node survives -- a graph
                # converted without that folder, or one whose literal was not
                # foldable -- this is the only thing standing between it and a
                # whole-graph FP32 collapse.
                return "literal"
            if op in shader_map.HOST_ONLY_OPS:
                # No shader at all: a host-side copy whose output dtype is its
                # input's by construction. It can live in either domain.
                return "transparent"
            if op not in shader_map._PRIMARY:
                return "blocked"
            if not shader_map.fp16_dtype_driven(op):
                return "blocked"
            return "domain"

        for node in dag_model.nodes.values():
            kind = classify(node.op_type)
            group = group_of[node.name]
            if kind == "boundary":
                # Only the OUTPUT side of a Cast is decided by the attribute.
                # Forcing its input too would drag the whole graph back to
                # FP32 at the first Cast(to=1), which is exactly the boundary
                # this node exists to provide.
                to = node.attributes.get("to")
                if to is not None and int(to) != _FLOAT16:
                    force({e["name"] for e in node.outputs
                           if e.get("name") in candidates},
                          f"Cast(to={int(to)}) emits that dtype")
                continue
            if kind == "blocked" and group:
                blockers[node.name] = (
                    f"{node.op_type}: its build does not follow the tensor "
                    "dtype" if node.op_type in shader_map._FP16_DTYPE_DRIVEN
                    else f"{node.op_type}: no dual FP16 buffer build")
                force(group, blockers[node.name])

        # A Sin/Cos PHASE (t*freq) does not fit fp16 -- it grows with the
        # position and saturates at 65504, after which the rotation is wrong.
        # bf16 has fp32's exponent range, so the same argument does not apply
        # and holding the cone wide would drag the whole attention block (and,
        # through the propagation, most of the graph) back to FP32: measured on
        # the VAE, where this single rule left 1835 of 2417 tensors at FP32.
        if half != "bf16":
            GraphFp16._hold_phase_chains(dag_model, candidates, force,
                                         blockers)
            GraphFp16._hold_fused_narrow_phase(dag_model, candidates, force,
                                               blockers)

        # Ops whose operands are independent widths: a forced input says
        # nothing about the others, so it must not propagate.
        #   FusedElemwise  -- exists to straddle a Cast; the shader reads each
        #                     operand at that operand's own width and the build
        #                     follows the terminal output.
        #   the two qwen3_5 ops -- data follows the dtype, state is always fp32.
        # Without this, one fp32 Cast anywhere upstream swept the whole
        # downstream chain to FP32 and the fp16 domain collapsed (measured:
        # 10 of 66 tensors, 0 Cast-to-fp16 in the graph).
        independent = _MIXED_WIDTH_OPS | set(_STATE_SLOTS)
        while queue:
            name = queue.pop()
            for node_name in touched.get(name, ()):
                node = dag_model.nodes[node_name]
                if node.op_type == "Cast":
                    # The boundary node: it may read either domain, and its
                    # output was already decided by `to` above.
                    continue
                if node.op_type == "Constant":
                    # A literal has no operands to propagate through; reaching
                    # it here only means a consumer forced its own output
                    # name (already recorded under that consumer's reason).
                    continue
                if node.op_type in independent:
                    blockers.setdefault(
                        node_name,
                        f"{node.op_type}: operands are independent widths")
                    # ...but the state slots of the qwen3_5 ops are fp32 by
                    # contract, so they are held there explicitly rather than
                    # left to the (now stopped) propagation.
                    slots = _STATE_SLOTS.get(node.op_type)
                    if slots is not None:
                        in_idx, out_idx = slots
                        force({node.inputs[i].get("name") for i in in_idx
                               if i < len(node.inputs)},
                              f"{node.op_type}: state is fp32 by design")
                        force({node.outputs[i].get("name") for i in out_idx
                               if i < len(node.outputs)},
                              f"{node.op_type}: state is fp32 by design")
                    continue
                blockers.setdefault(
                    node_name, f"{node.op_type} runs FP32: it touches '{name}'")
                force(group_of[node_name], blockers[node_name])

        domain = candidates - forced
        # Same argument as the rope phase above: x**2 overflows fp16's 65504
        # and needs the chain held wide. bf16's exponent range holds it with no
        # special handling -- 890**2 = 7.9e5 is an ordinary bf16 -- so leaving
        # this rule on under bf16 costs a Cast per norm AND, through the
        # propagation, drags each block's consumers back to FP32.
        if half != "bf16":
            GraphFp16._widen_variance_chains(dag_model, candidates, forced,
                                             reasons, blockers, half)
        domain = candidates - forced
        return {"decls": decls, "domain": domain, "forced": forced,
                "reasons": reasons, "blockers": blockers,
                "casts": boundary_casts,
                "conflicts": GraphFp16._audit(dag_model, decls, domain, half)}

    @staticmethod
    def _hold_phase_chains(dag_model, candidates, force, blockers) -> int:
        """Keep the phase a Sin/Cos reads -- and everything it is computed
        from -- in FP32.

        A sinusoidal embedding's phase is `t * 1000 * freq` (DiT timestep) or
        `position * inv_freq` (RoPE): magnitudes in the hundreds to thousands,
        where fp16's spacing is 0.25..1 rad, so the cos/sin of an fp16 phase is
        mostly rounding. Measured on the tiny Qwen-Image DiT decode with
        `vkop_vs_ort.py --node-dump`: /Cos at cos 0.9996 with 20% of elements
        outside the band, carried through the whole timestep MLP.

        Nothing else holds it wide. The export's own `Cast(timestep, to=fp32)`
        is folded away as redundant once the input is fp32, and the phase is
        usually one FusedElemwise, whose operands are independent widths, so no
        forced tensor upstream or downstream reaches its inputs. So the
        backward cone of each Sin/Cos input is forced here, through the
        elementwise/view/MatMul ops a phase is built from, stopping at a Cast
        (its output is forced, nothing behind it), a graph input or an
        initializer. The propagation below then carries the Sin/Cos node itself
        to the next Cast; the exports put a Cast(to=fp16) one or two nodes after
        it. A cone that grows past _PHASE_CONE_MAX nodes is not a phase
        computation (a Sin activation on a hidden state) and is left alone.
        """
        producer_of = {}
        for node in dag_model.nodes.values():
            for out in node.outputs:
                producer_of[out.get("name")] = node
        held = 0
        for node in dag_model.nodes.values():
            if node.op_type not in ("Sin", "Cos", "SinCos") or not node.inputs:
                continue
            cone, seen_nodes = set(), set()
            stack = [node.inputs[0].get("name")]
            ok = True
            while stack:
                name = stack.pop()
                if name in cone or name not in candidates:
                    continue
                cone.add(name)
                src = producer_of.get(name)
                if src is None or src.name in seen_nodes:
                    continue
                if src.op_type == "VisualGridEmbed":
                    # Host op: its phase output is fp32 by construction; the
                    # other outputs / tables are not part of the cone.
                    if name == src.outputs[1].get("name"):
                        break
                    ok = False
                    break
                seen_nodes.add(src.name)
                if len(seen_nodes) > _PHASE_CONE_MAX or \
                        src.op_type not in _PHASE_OPS:
                    ok = False
                    break
                if src.op_type == "Cast":
                    continue
                stack.extend(i.get("name") for i in src.inputs)
            if not ok or not cone:
                continue
            # (Not reached under --act bf16: the caller skips this
            # rule there, because bf16's 8 exponent bits hold any phase.)
            force(cone, f"phase of {node.op_type} '{node.name}': fp16 cannot "
                        "hold t*freq")
            blockers.setdefault(node.name, f"{node.op_type}: phase held in FP32")
            held += 1
        return held

    @staticmethod
    def _bound_sinusoid_islands(dag_model, decls: Dict[str, dict]) -> int:
        """Give every FP32 sinusoid FusedElemwise a Cast-to-half boundary.

        `_hold_fused_narrow_phase` forces a FusedElemwise whose program
        contains Sin/Cos to write FP32. The propagation rule in `plan` then
        holds every other node touching that output FP32 too -- and in Snake
        (`x + sin^2(ax)/a`) that output feeds the next Conv, whose weights and
        output get forced as well, so the whole decoder collapses back to
        FP32: measured on the audio VAE decoder, 259 of 1861 tensors stayed
        half and only the one FusedElemwise without a sinusoid ran in the
        domain.

        A FusedElemwise reads each leaf at its own width, so the island is ONE
        node; what it lacks is a Cast(to=half) on its output. Some exports
        spell that Cast out (test_a_fused_snake_chain_is_declared_fp32), most
        do not. Where it is missing the pass inserts one, right after the
        producer, so the propagation stops at a real boundary instead of
        collapsing the graph. Consumers that are already a Cast are left
        alone: a Cast(to=half) the export emitted is a boundary of its own,
        and a Cast(to=float) is already reading the wide output.

        Runs before `_decls`/`_candidates` so the new tensor and the rewired
        inputs are read as FLOAT16 by the rest of `plan` (and by `apply`).
        Returns the number of Casts inserted.
        """
        half_elem = _FLOAT16
        used_nodes = set(dag_model.nodes)
        used_names = set(dag_model.initializers)
        used_names.update(e.get("name") for e in dag_model.inputs)
        used_names.update(e.get("name") for e in dag_model.outputs)
        for node in dag_model.nodes.values():
            for e in list(node.inputs) + list(node.outputs):
                used_names.add(e.get("name"))

        after: Dict[str, list] = {}
        inserted = 0
        for node in list(dag_model.nodes.values()):
            if node.op_type != "FusedElemwise" or not node.outputs:
                continue
            ops = node.attributes.get("ops") or []
            # 4 ints per program word: (op_code, dst, a, b).
            codes = {int(ops[i]) for i in range(0, len(ops) - 3, 4)}
            if not (codes & {_FUSED_SIN, _FUSED_COS}):
                continue
            out_entry = node.outputs[0]
            out = out_entry.get("name")
            # Only a FLOAT output is forced by _hold_fused_narrow_phase; an
            # export that already declared it half needs no boundary.
            if not out or (decls.get(out) or {}).get("elem") != _FLOAT:
                continue
            readers = []
            for other in dag_model.nodes.values():
                if other.name == node.name or other.op_type == "Cast":
                    continue
                # Only a reader that CAN follow the dtype gets the half side
                # of the boundary. A blocked op (no dual FP16 build) still
                # needs the wide operand; rewiring it to half would turn the
                # collapse this helper avoids into an audit refusal. Such a
                # reader keeps reading the wide output and the propagation
                # holds its own group wide, as it did before.
                if other.op_type not in shader_map.HOST_ONLY_OPS and not (
                        other.op_type in shader_map._PRIMARY and
                        shader_map.fp16_dtype_driven(other.op_type)):
                    continue
                for entry in other.inputs:
                    if entry.get("name") == out:
                        readers.append(entry)
            if not readers:
                continue
            dst = f"{out}__fp16"
            k = 1
            while dst in used_names:
                dst = f"{out}__fp16_{k}"
                k += 1
            used_names.add(dst)
            base = f"vkop_cast_{out}_to_fp16"
            cast_name, k = base, 1
            while cast_name in used_nodes:
                cast_name, k = f"{base}_{k}", k + 1
            used_nodes.add(cast_name)
            shape = out_entry.get("shape", [])
            dyn = bool(out_entry.get("value_dynamic", False))
            cast = type(node)(
                "Cast", cast_name, {"to": half_elem},
                [{"name": out, "shape": shape, "dtype": _FLOAT,
                  "value_dynamic": dyn}],
                [{"name": dst, "shape": shape, "dtype": half_elem,
                  "value_dynamic": dyn}])
            after.setdefault(node.name, []).append(cast)
            for entry in readers:
                entry["name"] = dst
                entry["dtype"] = half_elem
                entry["value_dynamic"] = dyn
            inserted += 1
        if after:
            ordered = {}
            for nm, node in dag_model.nodes.items():
                ordered[nm] = node
                for c in after.get(nm, ()):
                    ordered[c.name] = c
            dag_model.nodes.clear()
            dag_model.nodes.update(ordered)
            dag_model.build_dependencies()
        return inserted

    @staticmethod
    def _hold_fused_narrow_phase(dag_model, candidates, force, blockers) -> int:
        """Keep a FusedElemwise whose program contains a Sin/Cos in FP32.

        Sin and Cos became chainable opcodes (fused_elemwise.comp OP_SIN=24 /
        OP_COS=25) so Snake (`x + sin^2(ax)/a`) and every written-out
        sinusoidal table stop paying one dispatch per triangle function. But a
        fused chain hides the sinusoid from _hold_phase_chains, which is the
        rule that keeps a phase out of fp16 -- it looks for a node whose
        op_type is Sin/Cos, and after fusion there is no such node.

        Half is fine for a bare sin. It is NOT fine for the two shapes this
        pattern always appears in:

          * sin^2: the identity Snake evaluates, `0.5 - 0.5*cos(2x)`, is
            6.3e-5 at x = 0.01, and fp16's spacing near 1 is 2.4e-4 -- the
            square is not representable at all, so the result is a rounding
            random walk over [0, 1] rather than a small angle;
          * a React/Snake style `x + sin(ax)^2 / a` divides by a, so even the
            half-typed sin's 5e-4 relative error lands in the output at full
            weight instead of being band-limited.

        So: a FusedElemwise program containing OP_SIN/OP_COS is declared FP32
        at its OUTPUT. That is enough and is cheap -- a FusedElemwise reads
        every leaf at its own width (per-input dtype codes) and computes in
        fp32 registers, so the phase chain itself stays half as it was, the
        program runs wide, and the graph's own Cast back to the graph width
        follows a node later (or _bound_sinusoid_islands inserts one when the
        export left it out). Before the fold, the same protection came from
        _hold_phase_chains seeing the standalone Sin/Cos.

        Deliberately wider than "only when squared": telling `sin(x)` from
        `sin^2(x)` inside a register program means tracking self-multiplies
        through the whole chain, and the cost of being wide here is one node's
        width, not the graph's (a FusedElemwise is a leaf-input kernel, so the
        declaration stops at it).
        """
        held = 0
        for node in dag_model.nodes.values():
            if node.op_type != "FusedElemwise":
                continue
            ops = node.attributes.get("ops") or []
            # 4 ints per program word: (op_code, dst, a, b).
            codes = {int(ops[i]) for i in range(0, len(ops) - 3, 4)}
            if not (codes & {_FUSED_SIN, _FUSED_COS}):
                continue
            out = node.outputs[0].get("name") if node.outputs else None
            if out not in candidates:
                continue
            force({out}, f"Sin/Cos in FusedElemwise '{node.name}': a squared "
                         "sinusoid is below fp16's resolution")
            blockers.setdefault(node.name, "sin/cos: sinusoid held in FP32")
            held += 1
        return held

    @staticmethod
    def _widen_variance_chains(dag_model, candidates, forced, reasons,
                               blockers, half: str = "fp16") -> int:
        """Run each RMSNorm variance chain in FP32 behind a Cast, in place.

            x(fp16) -> Cast(to=fp32) -> Pow -> Reduce -> FusedElemwise -> ...

        `Pow(x, 2)` overflows fp16 on its own and BOTH ends of it are decided
        by its input's dtype (core/runtime.cpp's op_shader_fp16 reads
        node_inputs[0], and the shader's fp16 build is a compile-time `#ifdef`
        with no mixed form), so the only way to have the square computed wide
        is to hand Pow a wide input.

        Forcing that input wide directly is not an option -- it IS the hidden
        state, shared by half the graph, so one forced activation collapses the
        whole domain back to FP32 (measured: 110 conflicts, REFUSED). A Cast is
        the boundary the pass is allowed to create, and after it the chain's
        consumers are free to be half again because Sqrt has already brought
        the value back into range.

        Returns the number of chains widened.
        """
        half_elem = _BFLOAT16 if half == "bf16" else _FLOAT16
        consumers_of: Dict[str, List[str]] = {}
        producer_of: Dict[str, str] = {}
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                consumers_of.setdefault(inp.get("name"), []).append(node.name)
            for out in node.outputs:
                producer_of[out.get("name")] = node.name

        widened = 0
        for node in list(dag_model.nodes.values()):
            if node.op_type != "Pow":
                continue
            chain = [node]
            while len(chain) < len(_VARIANCE_CHAIN):
                outs = [o.get("name") for o in chain[-1].outputs]
                nxt = [dag_model.nodes[nm]
                       for nm in consumers_of.get(outs[0] if outs else "", [])]
                if len(nxt) != 1:
                    break
                chain.append(nxt[0])
            if tuple(n.op_type for n in chain) != _VARIANCE_CHAIN:
                continue
            src = node.inputs[0].get("name")
            if src not in candidates or src in forced:
                # Already wide (untyped, or held FP32 by the propagation -- an
                # export's own Cast(to=fp32) feeding the norm): nothing to
                # insert. Inserting anyway declared the fp32 tensor half, and
                # the new Cast read its fp32 bytes as halves (tiny Qwen-Image
                # DiT prefill: /Pow at cos 0.68, present_kv at 0.91).
                continue
            wide = src + "__fp32"
            producer = dag_model.nodes.get(producer_of.get(src, ""))
            cast = type(node)(
                "Cast", src + "__to_fp32",
                {"to": _FLOAT},
                [dict(node.inputs[0], dtype=half_elem)],
                [{"name": wide, "shape": node.inputs[0].get("shape"),
                  "dtype": _FLOAT}])
            dag_model.nodes[cast.name] = cast
            node.inputs[0]["name"] = wide
            node.inputs[0]["dtype"] = _FLOAT
            # The Cast's input must be declared at the graph's own half width
            # so the boundary is real -- bf16 under --act bf16.
            # Writing FLOAT16 here unconditionally gave one tensor two
            # declarations (the producer said bfloat16, this Cast said
            # float16), and the loader took the Cast's side: measured as an Add
            # whose inputs were bf16 and whose declared output was float16,
            # resolved to buffer_add_fp16 while its bytes were bfloat16.
            if producer is not None:
                for out in producer.outputs:
                    if out.get("name") == src:
                        out["dtype"] = half_elem
            # Everything Pow and Reduce write is wide: they are the two ops
            # that carry the squared magnitude, and a node cannot straddle the
            # two widths. The chain's last node (the fused Add+Sqrt) writes the
            # normalised result, which Sqrt has already brought back into the
            # hidden state's range -- leaving IT half is what keeps the fp32
            # boundary from spreading to every consumer downstream.
            for n in chain[:-1]:
                for out in n.outputs:
                    reasons.setdefault(
                        out.get("name"),
                        "RMSNorm variance chain: x**2 overflows fp16")
                    if out.get("name") in candidates:
                        forced.add(out.get("name"))
            # Pow's exponent operand rides the same node, so it must be wide
            # too (a one-element constant, so it costs nothing).
            for extra in node.inputs[1:]:
                nm = extra.get("name")
                if nm in candidates:
                    forced.add(nm)
                    reasons.setdefault(nm, "operand of the fp32 x**2")
            blockers.setdefault(
                node.name,
                "RMSNorm variance chain: x**2 overflows fp16 (Cast to FP32)")
            widened += 1
        return widened

    @staticmethod
    def _audit(dag_model, decls: Dict[str, dict], domain: Set[str],
               half: str = "fp16") -> List[str]:
        """Nodes that would end up with a mixed operand set, described.

        The rewrite only downgrades FLOAT, so a tensor the file already
        declares FLOAT16 is in the domain by definition. If such a name shares
        a non-Cast node with a tensor that has to stay FP32, the graph mixes
        the two widths inside one op -- the corruption the dtype guard exists
        for, and not something rewriting can fix, since the fix is a Cast the
        exporter did not emit. Refusing is the honest answer.
        """
        out = []
        for node in dag_model.nodes.values():
            if node.op_type == "Cast" or node.op_type in _MIXED_WIDTH_OPS:
                continue
            # The state slots of the qwen3_5 linear-attention ops are SUPPOSED
            # to be the other width from their data tensors; see _STATE_SLOTS.
            slots = _STATE_SLOTS.get(node.op_type)
            exempt = set()
            if slots is not None:
                in_idx, out_idx = slots
                for i in in_idx:
                    if i < len(node.inputs):
                        exempt.add(node.inputs[i].get("name"))
                for i in out_idx:
                    if i < len(node.outputs):
                        exempt.add(node.outputs[i].get("name"))
            # A Q/DQ's scale and zero point stay fp32 by contract while its
            # data flows at the activation width: a mixed operand set is what
            # the op is FOR, not the corruption this audit refuses.
            for i in _QDQ_METADATA_SLOTS.get(node.op_type, ()):
                if i < len(node.inputs):
                    exempt.add(node.inputs[i].get("name"))
            # A slot the shader reads at its own width (RE's cos/sin, see
            # _FP16_OTHER_WIDTH_SLOTS) is not a mixed-width corruption either:
            # the kernel picks each side's stride independently.
            for i in _FP16_OTHER_WIDTH_SLOTS.get(node.op_type, ()):
                if i < len(node.inputs):
                    exempt.add(node.inputs[i].get("name"))
            # Same argument for a `col_bias` MatMul's fp32 bias (and the
            # per-column scale a quantized fold puts after it): the pack pass
            # reads both as float whatever width the product runs at.
            if node.op_type == "MatMul" and _set(
                    node.attributes.get("col_bias")):
                for i in (2, 3):
                    if i < len(node.inputs):
                        exempt.add(node.inputs[i].get("name"))
            wide, narrow = [], []
            halves16, halvesbf = [], []
            for entry in list(node.inputs) + list(node.outputs):
                name = entry.get("name")
                if name in exempt or (name or "").startswith(
                        _STATE_NAME_PREFIXES):
                    continue
                d = decls.get(entry.get("name"))
                if d is None or not d["float"]:
                    continue
                # A domain member is about to be declared at `half`.
                kind = (_BFLOAT16 if half == "bf16" else _FLOAT16) \
                    if entry["name"] in domain else d["elem"]
                if kind == _FLOAT16:
                    halves16.append(entry["name"])
                elif kind == _BFLOAT16:
                    halvesbf.append(entry["name"])
                if d["elem"] in (_FLOAT16, _BFLOAT16) or \
                        entry["name"] in domain:
                    narrow.append(entry["name"])
                elif slots is not None:
                    # A linear-attention op's DATA slots have no usable
                    # declaration: the exporter emits the custom node with the
                    # graph's declared (FLOAT) output type, while the runtime
                    # decides the width from the data INPUT at execute time. So
                    # for these nodes the declaration says nothing about the
                    # data path -- count it as following the domain instead of
                    # dragging the node back to FP32.
                    narrow.append(entry["name"])
                else:
                    wide.append(entry["name"])
            if wide and narrow:
                out.append(f"{node.op_type} {node.name}: FP32 "
                           f"{sorted(set(wide))[:3]} beside FP16 "
                           f"{sorted(set(narrow))[:3]}")
            elif halves16 and halvesbf:
                out.append(f"{node.op_type} {node.name}: FP16 "
                           f"{sorted(set(halves16))[:3]} beside BF16 "
                           f"{sorted(set(halvesbf))[:3]}")
        return out

    @staticmethod
    def mixed_half_kinds(dag_model) -> List[str]:
        """Nodes that bind bf16 beside another float width, or [] if none.

        cast.comp converts fp32, fp16 and bf16 among themselves, so an fp16
        island behind a Cast is a legal graph; what the runtime refuses is ONE
        node binding bf16 beside another width outside the slots that read
        their own format (bf16_kind_conflicts, core/Bf16Gate.cpp). A bf16
        WEIGHT in its weight slot (MatMul/Gemm B, Gather table) beside fp16 or
        fp32 activations is the --keep-bf16 / -q bf16 contract, not a mix.
        """
        return GraphFp16.bf16_kind_conflicts(dag_model)

    @staticmethod
    def mixed_width_conflicts(dag_model) -> List[str]:
        """The _audit verdict for the graph AS DECLARED (an empty domain).

        Under -q fp32 the domain pass does not run, so nothing would reconcile
        a node that already mixes FP16 and FP32 operands in the export -- e.g.
        ModelOpt's NVFP4 exporter casts a GEMM's activation to fp16 while the
        GEMM's output stays FLOAT. The runtime builds one shader per node from
        its data input, so such a node converts fine and computes garbage (the
        ModelOpt case: all-NaN output). Same exemptions as _audit: Cast,
        the mixed-width-by-design ops and the linear-attention state slots."""
        return GraphFp16._audit(dag_model, GraphFp16._decls(dag_model), set())

    # ------------------------------------------------------------------
    # --act bf16: per-op partition with boundary Casts
    # ------------------------------------------------------------------

    @staticmethod
    def _bf16_payload(name, arr):
        """`arr` (fp32, or fp16 widened exactly) as a BFLOAT16 initializer.

        REAL bf16 payload bits, not float16 bytes under a bf16 declaration:
        the loader keys on the initializer's own dtype, and bf16-declared fp16
        bytes decode as noise. Round to nearest even from the source VALUE --
        for an fp16 source that is fp16 -> fp32 (exact) -> bf16, which is NOT
        exact (bf16 keeps 8 significant bits to fp16's 11), so the caller
        records the round trip in the numeric audit.
        """
        bits = np.ascontiguousarray(
            bf16_weights.fp32_to_bf16_bits(
                np.asarray(arr, dtype=np.float32)).astype(np.uint16,
                                                          copy=False))
        packed = numpy_helper.from_array(bits, name)
        packed.data_type = _BFLOAT16
        return packed

    @staticmethod
    def _bf16_kind(node, decls, quantized) -> tuple:
        """(kind, why) of one node under --act bf16 with Cast boundaries.

          "bf16"   runs its _bf16 module: every float operand is bf16;
          "mover"  copies words: its float tensors take its data input's width;
          "cast"   an export Cast: reads any width, writes its `to`;
          "any"    reads metadata only (Shape), never the bytes;
          "island" no bf16 kernel: keeps the export's widths, `why` says why.
        """
        op = node.op_type
        if op == "Cast":
            return "cast", None
        if op == "Shape":
            return "any", None
        if op in _BF16_MOVERS:
            return "mover", None
        if op not in BF16_ACT_OPS:
            return "island", f"{op}: no bf16 activation kernel (core/Bf16Gate.hpp)"
        if op not in shader_map.HOST_ONLY_OPS and (
                op not in shader_map._PRIMARY
                or not shader_map.fp16_dtype_driven(op)):
            return "island", f"{op}: its build does not follow the tensor dtype"
        why = GraphFp16._bf16_node_blocker(node, decls, quantized)
        if why is not None:
            return "island", why
        return "bf16", None

    @staticmethod
    def _bf16_phase_nodes(dag_model, cand) -> Dict[str, str]:
        """{node: why} for the Sin/Cos nodes and the backward cone of their
        phase, which keep the export's width under --act bf16.

        Range is not the problem there -- precision is: bf16 keeps 8
        significant bits, so `position * inv_freq` at position 300 has a
        spacing of 2 rad and a bf16 position id is not even an integer past
        256. HF computes RoPE in fp32 and the exports declare that stretch
        FLOAT; holding it keeps the cos/sin tables FP32, which RotaryEmbedding
        reads at their own width (_BF16_OTHER_FLOAT_SLOTS) -- no Cast at all.
        The walk is _hold_phase_chains': elementwise/view/MatMul producers,
        stopping at a Cast (it keeps its kind and converts to what its
        readers need), a graph input or an initializer; a cone past
        _PHASE_CONE_MAX nodes is not a phase and is left alone.
        """
        producer_of = {}
        for node in dag_model.nodes.values():
            for out in node.outputs:
                producer_of[out.get("name")] = node
        held: Dict[str, str] = {}
        for node in dag_model.nodes.values():
            if node.op_type not in ("Sin", "Cos", "SinCos") or not node.inputs:
                continue
            seen_nodes, cone = {}, set()
            stack = [node.inputs[0].get("name")]
            ok = True
            while stack:
                name = stack.pop()
                if name in cone or name not in cand:
                    continue
                cone.add(name)
                src = producer_of.get(name)
                if src is None or src.name in seen_nodes:
                    continue
                if src.op_type == "VisualGridEmbed":
                    if name == src.outputs[1].get("name"):
                        break
                    ok = False
                    break
                seen_nodes[src.name] = src
                if len(seen_nodes) > _PHASE_CONE_MAX or \
                        src.op_type not in _PHASE_OPS:
                    ok = False
                    break
                if src.op_type == "Cast":
                    continue
                stack.extend(i.get("name") for i in src.inputs)
            if not ok:
                continue
            # A table-mode SinCos (int64 positions + fp32 M) has no float phase
            # cone to hold: it runs its _bf16 module and writes bf16 tables,
            # which RotaryEmbedding reads in X's own format.
            if not cone and node.op_type == "SinCos":
                continue
            why = (f"{node.op_type} '{node.name}': RoPE phase held at the "
                   "export width (bf16 has 8 significant bits)")
            held[node.name] = why
            for nm, src in seen_nodes.items():
                if src.op_type != "Cast":
                    held.setdefault(nm, why)
        return held

    @staticmethod
    def bf16_partition(dag_model, quantized=None, keep_outputs=None) -> dict:
        """Who runs bf16, who keeps the export's width, and where the Casts go.

        Computes, writes nothing. Every FLOAT/FLOAT16 tensor (the candidates)
        gets a WIDTH, decided by its producer:

          * a graph input:                bf16 (the host contract of a
                                          --act bf16 artifact: every float
                                          input, KV cache included, is bf16);
          * a "bf16" node's output:       bf16;
          * an island node's output:      the width the export declared it;
          * a mover's output:             its data input's width (a Reshape
                                          between two fp16 islands stays fp16);
          * an export Cast's output:      bf16 if a bf16 node reads it (its
                                          `to` is rewritten), else `to`;
          * an initializer:               per consumer (below).

        Then every consumer edge whose reader needs another width gets a Cast
        (one per tensor and target width, shared by all such readers): a bf16
        node needs bf16; an island needs the width the export declared for
        that tensor -- fp16 for an fp16 export, fp32 for an fp32 one -- so an
        island runs exactly the kernel it ran before; movers, Casts and Shape
        read whatever arrives. A graph output is bf16 too, except the names in
        `keep_outputs` (logits: TopK has no bf16 kernel), and gets a Cast in
        front of it when its producer leaves it at another width.

        An initializer read only by bf16 nodes becomes a bf16 payload; one read
        only by islands/movers keeps its bytes; one read by both is split into
        a bf16 copy (`<name>__bf16`) for the bf16 readers.
        """
        # A dict ({weight: -q format}) is kept as is: _bf16_node_blocker reads
        # the format from it.
        if not isinstance(quantized, dict):
            quantized = set(quantized or ())
        if keep_outputs is None:
            keep_outputs = _BF16_KEEP_OUTPUTS if "TopK" not in BF16_ACT_OPS \
                else frozenset()
        decls = GraphFp16._decls(dag_model)
        cand = GraphFp16._candidates(dag_model, decls, "bf16")

        def orig(name):
            return decls[name]["elem"]

        kinds, blockers = {}, {}
        producer, consumers = {}, {}
        held = GraphFp16._bf16_phase_nodes(dag_model, cand)
        for node in dag_model.nodes.values():
            kind, why = GraphFp16._bf16_kind(node, decls, quantized)
            if node.name in held and kind != "island":
                kind, why = "island", held[node.name]
            kinds[node.name] = kind
            touches = any(e.get("name") in cand
                          for e in list(node.inputs) + list(node.outputs))
            if kind == "island" and touches:
                blockers[node.name] = why
            for i, e in enumerate(node.inputs):
                if e.get("name"):
                    consumers.setdefault(e["name"], []).append((node, i))
            for e in node.outputs:
                if e.get("name"):
                    producer[e["name"]] = node

        graph_inputs = {e.get("name") for e in dag_model.inputs}
        inits = set(dag_model.initializers)
        width: Dict[str, int] = {}

        def width_of(name):
            """The width `name` is produced at (iterative over mover chains)."""
            chain = []
            cur = name
            while True:
                if cur in width:
                    w = width[cur]
                    break
                if cur not in cand:
                    w = None
                    break
                if cur in graph_inputs:
                    w = _BFLOAT16
                    break
                if cur in inits:
                    w = orig(cur)      # a mover/island reading a constant
                    break
                node = producer.get(cur)
                if node is None:
                    w = orig(cur)
                    break
                kind = kinds[node.name]
                if kind == "bf16":
                    # VisualGridEmbed's phase output (output 1) is fp32 by
                    # construction; only output 0 follows the graph width.
                    if (node.op_type == "VisualGridEmbed" and
                            cur == node.outputs[1].get("name")):
                        w = orig(cur)
                    else:
                        w = _BFLOAT16
                    break
                if kind == "cast":
                    # bf16 only when some reader NEEDS bf16; a reader in a
                    # slot that takes its own format (a FusedElemwise leaf)
                    # keeps the export's `to`, and with it the precision the
                    # export asked for.
                    readers = consumers.get(cur, ())
                    w = _BFLOAT16 if any(
                        kinds[c.name] == "bf16" and
                        _bf16_slot_rule(c.op_type, i) is None
                        for c, i in readers) else orig(cur)
                    break
                if kind == "mover" and node.inputs and \
                        node.inputs[0].get("name") in cand:
                    chain.append(cur)
                    cur = node.inputs[0]["name"]
                    continue
                w = orig(cur)
                break
            for n in chain + [cur]:
                if n in cand and n not in width:
                    width[n] = w if w is not None else orig(n)
            return width.get(name, w)

        for name in sorted(cand):
            width_of(name)

        # Initializer uses, and the casts consumer edges need.
        init_uses: Dict[str, Set[int]] = {}
        # Constants read only in a slot that takes their own format: they
        # keep their bytes unless another reader already needs a bf16 copy
        # (then that copy serves this reader too -- no second payload).
        init_any: Set[str] = set()
        casts: Dict[tuple, list] = {}      # (tensor, target) -> [(node, i)]
        for node in dag_model.nodes.values():
            kind = kinds[node.name]
            for i, e in enumerate(node.inputs):
                name = e.get("name")
                if name not in cand:
                    continue
                rule = _bf16_slot_rule(node.op_type, i) \
                    if kind == "bf16" else None
                if (kind == "bf16" and node.op_type == "MatMul" and i in (2, 3)
                        and _set(node.attributes.get("col_bias"))
                        and name in inits and orig(name) == _FLOAT):
                    # col_bias's fp32 bias and scale (core/Bf16Gate.cpp)
                    init_any.add(name)
                    continue
                if (kind == "bf16" and node.op_type == "MatMul"
                        and _bf16_weight_scale_slot(node, i, decls)):
                    # A weight-only MatMul's fp32 dequant scale: the kernels
                    # read it as float32 whatever the activation width
                    # (core/Bf16Gate.cpp bf16_int8_weight_slot), so it keeps
                    # its fp32 payload and declaration.
                    if name in inits and orig(name) == _FLOAT:
                        init_any.add(name)
                        continue
                    if name not in inits and width[name] != _FLOAT:
                        casts.setdefault((name, _FLOAT), []).append((node, i))
                        continue
                if rule is not None:
                    # A slot that reads its operand at its own format
                    # (_BF16_OTHER_FLOAT_SLOTS): "any" takes every width,
                    # "fp32" takes fp32 or bf16 -- an fp16 tensor there is
                    # widened (exactly) to fp32, an fp16 constant rounded to
                    # a bf16 payload.
                    if name in inits and name not in graph_inputs:
                        if rule == "any" or orig(name) == _FLOAT:
                            init_any.add(name)
                        else:
                            init_uses.setdefault(name, set()).add(_BFLOAT16)
                        continue
                    if rule == "fp32" and width[name] == _FLOAT16:
                        casts.setdefault((name, _FLOAT), []).append((node, i))
                    continue
                if kind == "bf16":
                    need = _BFLOAT16
                elif kind == "island":
                    need = orig(name)
                else:
                    # mover / cast / any: read whatever arrives. A mover over
                    # a constant keeps the constant's bytes.
                    if name in inits:
                        init_uses.setdefault(name, set()).add(orig(name))
                    continue
                if name in inits and name not in graph_inputs:
                    init_uses.setdefault(name, set()).add(need)
                    continue
                if width[name] != need:
                    casts.setdefault((name, need), []).append((node, i))
        for name in init_any - set(init_uses):
            init_uses[name] = {orig(name)}

        out_casts = {}
        for e in dag_model.outputs:
            name = e.get("name")
            if name not in cand:
                continue
            want = orig(name) if name in keep_outputs else _BFLOAT16
            if width[name] != want:
                out_casts[name] = want

        domain = {n for n, w in width.items() if w == _BFLOAT16}
        for name, uses in init_uses.items():
            if _BFLOAT16 in uses:
                domain.add(name)
        return {"decls": decls, "cand": cand, "width": width, "kinds": kinds,
                "blockers": blockers, "casts": casts, "out_casts": out_casts,
                "init_uses": init_uses, "domain": domain,
                "forced": cand - domain, "keep_outputs": set(keep_outputs)}

    @staticmethod
    def bf16_kind_conflicts(dag_model) -> List[str]:
        """Nodes of the FINISHED graph that bind bf16 beside fp16/fp32.

        The runtime's _bf16 module decodes every 16-bit operand as bf16 and
        reads no other float width (core/Bf16Gate.cpp check_bf16_activation),
        so such a node computes on noise. Exempt: Cast (converting is its
        job), the ops whose operands are independent widths by design, a
        bf16 WEIGHT in its weight slot (MatMul/Gemm B, Gather table) beside
        fp16/fp32 activations, and the slots _BF16_OTHER_FLOAT_SLOTS lets
        read their own format (the same table the runtime gate applies).
        """
        decls = GraphFp16._decls(dag_model)
        out = []
        for node in dag_model.nodes.values():
            if node.op_type == "Cast" or node.op_type in _MIXED_WIDTH_OPS \
                    or node.op_type in _STATE_SLOTS:
                continue
            wslots = _BF16_WEIGHT_SLOTS.get(node.op_type, ())
            # An int8 weight-only MatMul [A, W_int8, s_fp32]: the scale is read
            # at fp32 (core/Bf16Gate.cpp bf16_int8_weight_slot).
            w_elem = ((decls.get(node.inputs[1].get("name")) or {}).get("elem")
                      if node.op_type == "MatMul" and len(node.inputs) > 1
                      else None)
            int8_w = (len(node.inputs) == 3
                      and w_elem in tuple(_BF16_QUANT_FORMATS.values())
                      + _BF16_4BIT_ELEMS + _BF16_FP8_ELEMS)
            # `col_bias` marks a MatMul whose bias (input 2, plus the optional
            # per-column scale at input 3) the kernel adds in its epilogue, and
            # core/Bf16Gate.cpp always reads those two at fp32 -- the exemption
            # is about the SLOTS, not about what the weight holds. Requiring the
            # weight to be a quantized format here was wrong for the one case
            # the fold actually produces on a bf16 graph: fuse_col_bias creates
            # an fp32 bias beside a weight that is streamed and quantized later,
            # so at this point w_elem is still the SOURCE float. The conflict
            # check then saw a bf16 activation beside that bias and refused the
            # whole conversion ("mixes fp16 and bf16 ... beside
            # MatMul_5280_col_bias" on the H3 DiT, whose context_embedder bias
            # is bf16 in the checkpoint).
            cb_w = (len(node.inputs) >= 3 and node.op_type == "MatMul"
                    and _set(node.attributes.get("col_bias")))
            # NVFP4's fp32 global (input 3) is read at fp32 the same way.
            nvfp4_w = len(node.inputs) == 4 and w_elem == _FLOAT4E2M1
            bf, other = [], []
            for i, e in enumerate(node.inputs):
                d = decls.get(e.get("name"))
                if d is None or not d["float"]:
                    continue
                if i in wslots and e["name"] in dag_model.initializers:
                    continue
                if int8_w and i == 2 and d["elem"] == _FLOAT:
                    continue
                if cb_w and i in (2, 3) and d["elem"] == _FLOAT:
                    continue
                if nvfp4_w and i == 3 and d["elem"] == _FLOAT:
                    continue
                rule = _bf16_slot_rule(node.op_type, i)
                if rule == "any" or (rule == "fp32" and
                                     d["elem"] in (_FLOAT, _BFLOAT16)):
                    continue
                (bf if d["elem"] == _BFLOAT16 else other).append(e["name"])
            for e in node.outputs:
                d = decls.get(e.get("name"))
                if d is None or not d["float"]:
                    continue
                (bf if d["elem"] == _BFLOAT16 else other).append(e["name"])
            if bf and other:
                out.append(f"{node.op_type} {node.name}: bfloat16 "
                           f"{sorted(set(bf))[:3]} beside "
                           f"{sorted(set(other))[:3]}")
        return out

    @staticmethod
    def _apply_bf16_casts(dag_model, summary, verbose=True, skip_weights=None,
                          quantized=None, keep_outputs=None) -> dict:
        """Write bf16_partition into the graph: declarations, payloads, Casts."""
        skip_weights = skip_weights or set()
        tag = "[half-domain:bf16]"
        part = GraphFp16.bf16_partition(dag_model, quantized=quantized,
                                        keep_outputs=keep_outputs)
        decls, width = part["decls"], part["width"]
        summary.update(domain=part["domain"], forced=part["forced"],
                       blockers=part["blockers"], conflicts=[], casts=0,
                       cast_pairs={})
        name_of = {_FLOAT: "float32", _FLOAT16: "float16",
                   _BFLOAT16: "bfloat16"}
        short = {_FLOAT: "fp32", _FLOAT16: "fp16", _BFLOAT16: "bf16"}

        # 1. Declarations: each candidate at its width, everywhere it is spelled.
        for name, w in width.items():
            for slot, key in decls[name]["slots"]:
                cur = slot.get(key)
                if isinstance(cur, str):
                    if cur in ("float32", "float16") and cur != name_of[w]:
                        slot[key] = name_of[w]
                        summary["declared"] += 1
                elif cur in (_FLOAT, _FLOAT16) and cur != w:
                    slot[key] = w
                    summary["declared"] += 1
        # Graph inputs are bf16 even when the dtype was spelled as an int.
        for e in dag_model.inputs:
            if e.get("name") in width and width[e["name"]] == _BFLOAT16:
                e["dtype"] = "bfloat16"
        # An export Cast whose output became bf16 now converts to bf16.
        for node in dag_model.nodes.values():
            if part["kinds"][node.name] == "cast" and node.outputs:
                out = node.outputs[0].get("name")
                if width.get(out) == _BFLOAT16:
                    node.attributes["to"] = _BFLOAT16

        # 2. Initializer payloads.
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        renamed_init = {}
        for name in sorted(part["init_uses"]):
            uses = part["init_uses"][name]
            if _BFLOAT16 not in uses:
                continue
            init = dag_model.initializers.get(name)
            if init is None:
                continue
            target = name
            if len(uses) > 1:
                # Read by a bf16 node AND by an island/mover: the island keeps
                # the export's bytes, the bf16 readers get their own copy.
                target = name + "__bf16"
                renamed_init[name] = target
            else:
                for slot, key in decls[name]["slots"]:
                    cur = slot.get(key)
                    if cur in (_FLOAT, _FLOAT16):
                        slot[key] = _BFLOAT16
                        summary["declared"] += 1
            if name in skip_weights and target == name:
                summary.setdefault("deferred_to_quantizer", []).append(name)
                continue
            if name in deferred:
                # The bytes stay in the source file, so the bf16 payload is
                # produced at write time (weight_stream.write_payload): a bf16
                # source verbatim, an fp16 one rounded once. Left as it was,
                # the row wrote float16 under the bf16 declaration -- a node
                # binding bf16 activations to an fp16 weight, which the
                # runtime refuses, where the in-memory twin got real bf16.
                if weight_stream.mark_bf16_payload(
                        deferred, name, init, target,
                        dag_model.initializers):
                    summary["converted"] += 1
                    # The audit row the in-memory branch below records,
                    # accumulated from the source band by band.
                    if numeric_audit.wanted():
                        numeric_audit.record(
                            target, "bf16",
                            weight_stream.bf16_payload_roundtrip(
                                deferred[target]))
                    if verbose:
                        print(f"{tag} '{target}' is streamed; its bf16 "
                              "payload is written at trailer time")
                else:
                    # A row that encodes or reorders its payload (a byte
                    # format, the down_act lane-major fold) keeps its
                    # width: the
                    # write-time conversion only covers a plain copy and the
                    # gate/up interleave. The
                    # runtime's bf16 gate refuses the mixed node at load;
                    # mixed_half_kinds exempts weight slots, so say it here.
                    if verbose:
                        print(f"{tag} WARNING: streamed '{name}' cannot be "
                              "rewritten to bf16 at write time; its payload "
                              "keeps the source width")
                continue
            if int(init.data_type) not in (_FLOAT, _FLOAT16):
                continue
            raw = numpy_helper.to_array(init)
            src = raw.astype(np.float32, copy=False)
            packed = GraphFp16._bf16_payload(target, src)
            dag_model.initializers[target] = packed
            summary["bytes_before"] += raw.nbytes
            summary["bytes_after"] += len(packed.raw_data)
            summary["converted"] += 1
            if numeric_audit.wanted():
                # Decoded a chunk at a time, on the chunk boundaries
                # pair_stats would use, so the row is the same without a
                # whole-weight fp32 copy of the payload.
                bits = np.frombuffer(packed.raw_data, dtype=np.uint16)
                flat = src.reshape(-1)
                step = numeric_audit._CHUNK_ELEMS
                rt = numeric_audit.RoundTrip("bf16")
                for i in range(0, flat.size, step):
                    rt.add(flat[i:i + step],
                           bf16_weights.bf16_bits_to_fp32(bits[i:i + step]))
                if flat.size == 0:
                    rt.add(flat, bits)
                numeric_audit.record(target, "bf16", rt)
        if renamed_init:
            for node in dag_model.nodes.values():
                if part["kinds"][node.name] != "bf16":
                    continue
                for e in node.inputs:
                    if e.get("name") in renamed_init:
                        e["name"] = renamed_init[e["name"]]
                        e["dtype"] = _BFLOAT16

        # 3. Boundary Casts, each placed right after its source's producer
        #    (graph inputs: at the front), so the node order stays topological.
        shape_of = {}
        for node in dag_model.nodes.values():
            for e in list(node.inputs) + list(node.outputs):
                if e.get("name") and "shape" in e:
                    shape_of.setdefault(e["name"], e.get("shape"))
        for e in dag_model.inputs:
            shape_of.setdefault(e.get("name"), e.get("shape"))

        producer = {}
        for node in dag_model.nodes.values():
            for e in node.outputs:
                producer[e.get("name")] = node.name
        after: Dict[str, list] = {}     # producer node (or None) -> new casts
        used = set(dag_model.nodes)

        def new_cast(src, src_w, dst, dst_w):
            base = f"vkop_cast_{src}_to_{short[dst_w]}"
            nm, k = base, 1
            while nm in used:
                nm, k = f"{base}_{k}", k + 1
            used.add(nm)
            cast = Node("Cast", nm, {"to": dst_w},
                        [{"name": src, "shape": shape_of.get(src) or [],
                          "dtype": src_w}],
                        [{"name": dst, "shape": shape_of.get(src) or [],
                          "dtype": dst_w}])
            after.setdefault(producer.get(src), []).append(cast)
            summary["casts"] += 1
            pair = f"{short[src_w]}->{short[dst_w]}"
            summary["cast_pairs"][pair] = summary["cast_pairs"].get(pair, 0) + 1

        for (src, need), readers in sorted(part["casts"].items(),
                                           key=lambda kv: (kv[0][0], kv[0][1])):
            dst = f"{src}__{short[need]}"
            new_cast(src, width[src], dst, need)
            for node, i in readers:
                node.inputs[i]["name"] = dst
                node.inputs[i]["dtype"] = need

        # A graph output its producer leaves at the wrong width: the producer
        # writes `<name>__<width>`, a Cast writes the output name itself.
        for name, want in sorted(part["out_casts"].items()):
            src = f"{name}__{short[width[name]]}"
            for node in dag_model.nodes.values():
                for e in list(node.inputs) + list(node.outputs):
                    if e.get("name") == name:
                        e["name"] = src
            for casts in after.values():
                for c in casts:
                    for e in c.inputs:
                        if e.get("name") == name:
                            e["name"] = src
            producer[src] = producer.get(name)
            shape_of[src] = shape_of.get(name)
            new_cast(src, width[name], name, want)
            for e in dag_model.outputs:
                if e.get("name") == name:
                    e["dtype"] = name_of[want]
        for e in dag_model.outputs:
            name = e.get("name")
            if name in width and name not in part["out_casts"] and \
                    isinstance(e.get("dtype"), str) and \
                    e["dtype"] in ("float32", "float16"):
                e["dtype"] = name_of[width[name]]

        # An export Cast left converting bf16 to bf16 (its source became bf16
        # as well) is a copy: its readers take the source directly.
        drop = {}
        outs = {e.get("name") for e in dag_model.outputs}
        for node in dag_model.nodes.values():
            if part["kinds"][node.name] != "cast" or not node.inputs or \
                    not node.outputs:
                continue
            src, dst = node.inputs[0].get("name"), node.outputs[0].get("name")
            if width.get(src) == _BFLOAT16 and width.get(dst) == _BFLOAT16 \
                    and dst not in outs:
                drop[node.name] = (dst, src)
        if drop:
            alias = {dst: src for dst, src in drop.values()}
            for nm in drop:
                del dag_model.nodes[nm]
            for node in list(dag_model.nodes.values()) + [
                    c for cs in after.values() for c in cs]:
                for e in node.inputs:
                    if e.get("name") in alias:
                        e["name"] = alias[e["name"]]
            for nm in drop:
                if nm in after:
                    # Casts placed after a dropped node read its (now
                    # aliased) output: place them after the source's producer.
                    moved = after.pop(nm)
                    src = drop[nm][1]
                    after.setdefault(producer.get(src), []).extend(moved)
            summary["dropped_casts"] = len(drop)

        if after or drop:
            ordered = {}
            for c in after.get(None, ()):
                ordered[c.name] = c
            for nm, node in dag_model.nodes.items():
                ordered[nm] = node
                for c in after.get(nm, ()):
                    ordered[c.name] = c
            dag_model.nodes.clear()
            dag_model.nodes.update(ordered)
            dag_model.build_dependencies()

        # 4. The mixed-kind refusal, on the finished graph.
        conflicts = GraphFp16.bf16_kind_conflicts(dag_model)
        summary["conflicts"] = conflicts
        if conflicts:
            summary["refused"] = True
            if verbose:
                print(f"{tag} REFUSED: {len(conflicts)} node(s) would bind "
                      "bf16 beside another float width:")
                for line in conflicts[:10]:
                    print(f"{tag}   {line}")
            return summary

        if verbose:
            for node_name, why in sorted(part["blockers"].items())[:20]:
                print(f"{tag} keeps the export width: {node_name}: {why}")
            if len(part["blockers"]) > 20:
                print(f"{tag} ... and {len(part['blockers']) - 20} more")
            pairs = ", ".join(f"{k} x{v}" for k, v in
                              sorted(summary["cast_pairs"].items()))
            print(f"{tag} {len(part['domain'])} tensor(s) bf16, "
                  f"{len(part['forced'])} keep the export width, "
                  f"{summary['casts']} boundary Cast(s)"
                  + (f" ({pairs})" if pairs else "") + ", "
                  f"{summary['converted']} weight(s) to bf16 "
                  f"({summary['bytes_before']} -> {summary['bytes_after']} "
                  "bytes)")
        return summary

    @staticmethod
    def apply(dag_model, target_backend: str = "buffer",
              verbose: bool = True, skip_weights=None,
              half: str = "fp16", quantized=None,
              keep_outputs=None) -> dict:
        """Declare and store the FP16 domain; returns what it did.

        Under half="bf16" the work is done by _apply_bf16_casts (per-op
        partition plus boundary Casts); there `keep_outputs` names graph
        outputs that keep the export's width (default _BF16_KEEP_OUTPUTS).

        `skip_weights` names initializers whose BYTES must not be rewritten
        even when their tensor is in the domain. A weight-only quantization
        pass (-q int8/int4/fp8/nf4/nvfp4/awq) computes its scale and codes from
        the stored values, so downcasting it here first would move every code
        that sits on a rounding boundary: measured as a single int8 code
        flipping 33 -> 34 in test_kn_weight_layout, and it would equally change
        what the streamed and in-memory payloads agree on. The DECLARATION
        still flips -- the op runs fp16 -- and the quantizer then replaces the
        payload outright, so the width of the intermediate never reaches the
        artifact.

        Nothing is written when the domain is empty or the audit finds a
        conflict, so a graph that cannot be flipped stays exactly the model it
        arrived as.
        """
        skip_weights = skip_weights or set()
        summary = {"converted": 0, "declared": 0, "skipped_backend": False,
                   "refused": False, "out_of_range": [], "bytes_before": 0,
                   "bytes_after": 0, "domain": set(), "forced": set(),
                   "blockers": {}, "conflicts": [], "casts": 0}
        if target_backend != "buffer":
            summary["skipped_backend"] = True
            if verbose:
                print(f"[half-domain:{half}] {target_backend} backend: this pass only "
                      "rewrites declarations, and the image backend ignores "
                      "them (it builds every graph input as fp16), so there "
                      "is nothing to declare here.")
            return summary

        if half == "bf16":
            return GraphFp16._apply_bf16_casts(
                dag_model, summary, verbose=verbose,
                skip_weights=skip_weights, quantized=quantized,
                keep_outputs=keep_outputs)

        plan = GraphFp16.plan(dag_model, half, quantized=quantized)
        (summary["domain"], summary["forced"], summary["blockers"],
         summary["conflicts"]) = (plan["domain"], plan["forced"],
                                  plan["blockers"], plan["conflicts"])
        summary["casts"] = plan.get("casts", 0)
        if plan["conflicts"]:
            summary["refused"] = True
            if verbose:
                print(f"[half-domain:{half}] REFUSED: {len(plan['conflicts'])} node(s) "
                      "would mix FP32 and FP16 operands, which the runtime "
                      "cannot execute -- it picks one shader per node from its "
                      "data input. A boundary between the two domains needs a "
                      "Cast node, and this graph does not have one:")
                for line in plan["conflicts"][:10]:
                    print(f"[half-domain:{half}]   {line}")
            return summary

        if verbose:
            for node_name, why in sorted(plan["blockers"].items()):
                print(f"[half-domain:{half}] stays FP32: {node_name}: {why}")

        # The half-width target (fp16 here; bf16 returned above). Everything
        # downstream -- the archive keys, the loader's ElemKind, the panel's
        # shader builds -- follows from the dtype this writes.
        # A name in the domain is rewritten FROM the exported width, which is
        # always FLOAT -- a slot already spelled bfloat16 or float16 was put
        # there by an earlier decision (an op that must stay wide, a Cast's
        # `to` attribute) and is not this pass's to change. Widening every
        # _FLOAT here would have rewritten a Cast(to=fp32) output to bf16,
        # i.e. silently inverted the boundary it exists to provide.
        half_elem = _FLOAT16
        half_name = "float16"
        for name in plan["domain"]:
            for slot, key in plan["decls"][name]["slots"]:
                if slot.get(key) == _FLOAT:
                    slot[key] = half_elem
                    summary["declared"] += 1
                elif slot.get(key) == "float32":
                    slot[key] = half_name
                    summary["declared"] += 1

        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        for name in sorted(plan["domain"]):
            if name in skip_weights:
                # A weight-only pass owns this payload; see the docstring.
                summary.setdefault("deferred_to_quantizer", []).append(name)
                continue
            init = dag_model.initializers.get(name)
            if init is None or int(init.data_type) != _FLOAT:
                continue
            if name in deferred:
                # No bytes in the DAG to rewrite; weight_stream lays the
                # payload down and records its dtype at trailer time.
                if verbose:
                    print(f"[half-domain:{half}] '{name}' is streamed; its payload "
                          "dtype is decided at write time")
                continue
            arr = numpy_helper.to_array(init)
            summary["bytes_before"] += arr.nbytes
            if arr.size:
                peak = float(np.abs(arr).max())
                if peak > _FP16_MAX:
                    summary["out_of_range"].append((name, peak))
            with np.errstate(over="ignore"):
                # Past 65504 a value saturates to Inf. numpy would warn, and
                # the report above already names the tensor: this is the
                # defined outcome, not an error the pass can avert.
                halves = np.ascontiguousarray(arr.astype(np.float16))
            fp16 = numpy_helper.from_array(halves, name)
            dag_model.initializers[name] = fp16
            summary["bytes_after"] += len(fp16.raw_data)
            summary["converted"] += 1
            # The kernel reads `halves` widened back to fp32, so that is the
            # pair the numeric audit compares (numeric_audit.py). A weight the
            # pass left FP32 has no row: nothing was costed against a format.
            # `halves` as is: RoundTrip widens each chunk to float64, and
            # fp16 -> fp64 is exact, so no whole-weight fp32 copy is needed.
            if numeric_audit.wanted():
                numeric_audit.record_roundtrip(name, "fp16", arr, halves)

        # A Constant node is not materialized yet -- save_to_binary does that
        # at write time -- so its value still lives in node.attributes["value"]
        # and the loop above cannot see it. It must be converted HERE, in
        # lockstep with the declaration just flipped: the loader hands the
        # buffer to whatever shader the domain picked, so an fp32 payload
        # under an fp16 declaration is read at half density (that is the H3
        # adaln-bias corruption _downcast_bfloat16 documents). Only the
        # constants whose tensor the domain took are touched; the rest keep
        # their width, which is exactly what "literal" classification means.
        for node in dag_model.nodes.values():
            if node.op_type != "Constant":
                continue
            for entry in node.outputs:
                name = entry.get("name")
                if name not in plan["domain"]:
                    continue
                value = node.attributes.get("value")
                if not isinstance(value, np.ndarray) or \
                        value.dtype != np.float32:
                    continue
                summary["bytes_before"] += value.nbytes
                if value.size and float(np.abs(value).max()) > _FP16_MAX:
                    summary["out_of_range"].append(
                        (name, float(np.abs(value).max())))
                with np.errstate(over="ignore"):
                    node.attributes["value"] = np.ascontiguousarray(
                        value.astype(np.float16))
                summary["bytes_after"] += value.size * 2
                summary["converted"] += 1

        if verbose:
            # The tag says the DOMAIN pass, not the width: under
            # --act bf16 the tensors are BFLOAT16 and a "FP16
            # domain" line reads as if the flag had been ignored (it did
            # exactly that in a debugging session). Report the actual target.
            print(f"[half-domain:{half}] {len(plan['domain'])} tensor(s) half, "
                  f"{len(plan['forced'])} stay FP32, "
                  f"{summary['casts']} boundary Cast(s), "
                  f"{summary['converted']} weight(s) downcast "
                  f"({summary['bytes_before']} -> {summary['bytes_after']} bytes)")
            if summary["out_of_range"]:
                print(f"[half-domain:{half}] WARNING: {len(summary['out_of_range'])} "
                      "tensor(s) hold a magnitude past FP16's 65504 and become "
                      "Inf: " + ", ".join(
                          f"{n} (max {v:.6g})"
                          for n, v in summary["out_of_range"][:5]))
        return summary
