"""Annotate fp8-weight MatMul nodes with the --matmul-quant fp8row448 contract.

The runtime's fp8row448 arm (`ops/Matmul.hpp` `matmul_quant_` /
`core/CudaBridge.cpp` `gemm_f8x8_bf16_fallback`) is a NON-GENERIC CUDA path:
it row-quantizes a bf16 activation on the fly to E4M3 (one fp32 scale per
row) and multiplies it against an E4M3 weight carrying one fp32 scale per
output column, writing bf16.  It is selected ONLY when this pass writes the
`matmul_quant` attribute, keeping the decision in the converter CLI rather
than in the op's shape/format heuristics.

The pass is fail-closed for every plain (or swiglu-folded) fp8 E4M3 weight
MatMul: each one must satisfy the runtime contract (rank-2 weight, transB in
{0, 1}, exactly [A bf16, W e4m3, scale fp32] -> bf16, N % 64 == 0,
K % 32 == 0), or conversion raises.  A node that carries an excluded epilogue
(col_bias/epi_bias/epi_scale/down_act/gelu/attn_softmax/hadamard) is SKIPPED
instead: it is not annotated and stays on the ordinary Vulkan fp8-weight route
(under --act bf16, fp16_graph admits it via its own col_bias slots and the
pack pass).
An fp32-in/fp32-out MatMul (the export's width island, e.g. a shape-ineligible
small-N projection) is SKIPPED too: it runs the ordinary fp32 byte-weight route
and never the bf16 row-quant arm.

The pass runs after every fusion pass (including the H3 attention rewrite)
and BEFORE `Quantizer._validate_folded_weights` (which accepts a folded fp8
SwiGLU MatMul only when the stamped attribute is present) and BEFORE
`KnWeightLayout.apply` (which flips a transB=1 [N, K] byte weight to [K, N]
and removes transB).  That is why transB=1 with an [N, K] weight is valid
here even though the runtime contract requires transB=0: KnWeightLayout
performs the flip before the artifact is written.
"""

import numpy as np
from onnx import TensorProto

# The only quantization contract the runtime implements for this arm.
MATMUL_QUANT_FP8ROW448 = "fp8row448"

# Epilogues/folds the fp8row448 CUDA kernel does not implement.  A node
# carrying any of these is skipped rather than annotated, and is left to the
# ordinary routes (under --act bf16 it remains an fp8-weight island).
_EXCLUDED_EPILOGUE_ATTRS = (
    "col_bias",
    "epi_bias",
    "epi_scale",
    "down_act",
    "gelu",
    "attn_softmax",
    "hadamard",
    "a_scale",
)

_E4M3 = int(TensorProto.FLOAT8E4M3FN)
_BF16 = int(TensorProto.BFLOAT16)
_FLOAT = int(TensorProto.FLOAT)


def _unwrap(v):
    """Unwrap the single-element list spelling and decode bytes."""
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return v


def _as_int(v, default=0):
    v = _unwrap(v)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _is_set(v):
    """An attribute value as a boolean flag (0/None/[]/"" are unset)."""
    v = _unwrap(v)
    if v in (None, "", 0, False):
        return False
    if isinstance(v, str):
        s = v.strip().lower()
        return s not in ("0", "false", "off")
    try:
        if isinstance(v, (list, tuple)):
            return any(_is_set(x) for x in v)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v != 0
    except TypeError:
        pass
    return True


def _elem_as_int(dtype):
    """A node entry's dtype as an ONNX elem_type int, or None.

    The parser records ONNX enum ints; graph I/O and vkop_dtype overrides may
    spell the float widths as names ("bfloat16").  Only the spellings the
    contract needs are mapped; anything else stays unrecognised and fails the
    contract check.
    """
    if isinstance(dtype, bool):
        return None
    if isinstance(dtype, (int, np.integer)):
        return int(dtype)
    if isinstance(dtype, str):
        return {"bfloat16": _BF16, "float32": _FLOAT, "float16": 10}.get(
            dtype.strip().lower())
    return None


def _positive_dim(v):
    """`v` as a positive int dim, or None for dynamic/non-positive/unknown."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v) if int(v) > 0 else None
    return None


def _last_dim(entry):
    if not isinstance(entry, dict):
        return None
    shape = entry.get("shape")
    if not shape:
        return None
    return _positive_dim(shape[-1])


def _weight_is_e4m3(dag_model, name):
    """Is initializer `name` an fp8 E4M3 weight?

    Checks both the proto's data_type and the deferred-weight entry: the
    converter patches the proto for deferred tensors, but a hand-built or
    not-yet-patched DAG may still spell the SOURCE float in the proto while
    the deferred entry records the payload format under `quant`/`data_type`.
    """
    if not name:
        return False
    init = dag_model.initializers.get(name)
    dtype = getattr(init, "data_type", None) if init is not None else None
    if dtype == _E4M3:
        return True
    deferred = getattr(dag_model, "deferred_weights", {}) or {}
    entry = deferred.get(name)
    if isinstance(entry, dict):
        if entry.get("quant") == "fp8e4m3" or \
                entry.get("data_type") == _E4M3:
            return True
    return False


def _weight_dims(dag_model, name, input_entry):
    """The weight's declared 2-D dims (initializer first, deferred fallback)."""
    init = dag_model.initializers.get(name)
    if init is not None and len(getattr(init, "dims", [])) > 0:
        return [int(d) for d in init.dims]
    deferred = getattr(dag_model, "deferred_weights", {}) or {}
    entry = deferred.get(name)
    if isinstance(entry, dict) and entry.get("dims"):
        return [int(d) for d in entry["dims"]]
    if isinstance(input_entry, dict) and input_entry.get("shape"):
        return list(input_entry["shape"])
    return []


def _is_excluded_epilogue(attrs):
    for a in _EXCLUDED_EPILOGUE_ATTRS:
        v = attrs.get(a)
        if a in ("epi_scale", "a_scale"):
            # Presence of a folded activation/output scale is an epilogue even
            # when its value happens to be 1.0.
            if _unwrap(v) not in (None, ""):
                return True, a
            continue
        if _is_set(v):
            return True, a
    if _is_set(attrs.get("transA")):
        return True, "transA"
    return False, None


def apply(dag_model, quant: str) -> int:
    """Stamp `matmul_quant=quant` on every eligible fp8-weight MatMul node.

    Returns the number of annotated nodes.  Raises ValueError if `quant` is
    unknown, when a plain/swiglu fp8-weight MatMul violates the contract, or
    when no MatMul was annotated (fail-closed, like attn_quant).
    """
    if quant != MATMUL_QUANT_FP8ROW448:
        raise ValueError(
            f"--matmul-quant {quant!r}: expected {MATMUL_QUANT_FP8ROW448}")

    deferred = getattr(dag_model, "deferred_weights", {}) or {}
    count = 0
    skipped = 0

    for node in dag_model.nodes.values():
        if node.op_type != "MatMul" or len(node.inputs) < 2:
            continue
        wname = node.inputs[1].get("name")
        if not wname or not _weight_is_e4m3(dag_model, wname):
            continue

        attrs = node.attributes or {}
        excluded, why = _is_excluded_epilogue(attrs)
        if excluded:
            skipped += 1
            continue

        def fail(reason):
            raise ValueError(
                f"--matmul-quant {quant}: node {node.name!r} violates the "
                f"fp8row448 contract: {reason}")

        # transB: 0 ([K, N]) or 1 ([N, K]); KnWeightLayout flips the latter
        # before the runtime sees it, so both are valid here.
        raw_tb = _unwrap(attrs.get("transB", 0))
        if raw_tb in (None, ""):
            trans_b = 0
        else:
            try:
                trans_b = int(raw_tb)
            except (TypeError, ValueError):
                fail(f"transB={raw_tb!r} is not 0 or 1")
            if trans_b not in (0, 1):
                fail(f"transB={trans_b} is not 0 or 1")

        if len(node.inputs) != 3:
            fail(f"expected 3 inputs [A, W, scale], got {len(node.inputs)}")
        if not node.outputs:
            fail("node has no output")
        a_in, w_in, s_in = node.inputs[0], node.inputs[1], node.inputs[2]
        out = node.outputs[0]

        # Operand contract: bf16 A, fp32 scale initializer, bf16 output.
        a_dtype = _elem_as_int(a_in.get("dtype"))
        out_dtype = _elem_as_int(out.get("dtype"))
        if a_dtype == _FLOAT and out_dtype == _FLOAT:
            # An fp32 MatMul (the export's own width island, e.g. a small-N
            # projection the bf16 domain pass kept wide because its shape is
            # not fp8row-eligible) runs the ordinary fp32 byte-weight route;
            # it never takes the bf16 row-quant arm, so leave it unannotated.
            skipped += 1
            continue
        if a_dtype != _BF16:
            fail(f"input 0 dtype {a_in.get('dtype')!r} is not bfloat16")
        if out_dtype != _BF16:
            fail(f"output dtype {out.get('dtype')!r} is not bfloat16")
        sname = s_in.get("name")
        s_init = dag_model.initializers.get(sname) if sname else None
        if s_init is None:
            fail(f"input 2 {sname!r} is not an initializer")
        if getattr(s_init, "data_type", None) != _FLOAT:
            fail(f"input 2 {sname!r} has dtype {s_init.data_type}, "
                 f"expected FLOAT")

        # Weight must be a rank-2 matrix with positive dims.
        wdims = _weight_dims(dag_model, wname, w_in)
        if len(wdims) != 2:
            fail(f"weight {wname!r} is rank {len(wdims)}, expected 2-D")
        if any(not isinstance(d, int) or d <= 0 for d in wdims):
            fail(f"weight {wname!r} dims {wdims} are not positive integers")
        if trans_b == 1:
            n, k = wdims[0], wdims[1]
        else:
            k, n = wdims[0], wdims[1]

        # Cross-check the shapes the graph carries, when known.
        a_last = _positive_dim(a_in.get("shape")[-1]) \
            if a_in.get("shape") else None
        if a_last is not None and a_last != k:
            fail(f"A's last dim {a_last} != weight K {k}")
        out_last = _last_dim(out)
        if out_last is not None:
            if _is_set(attrs.get("swiglu")):
                # A SwiGLU fold's B is [K, 2*N_up] (or [2*N_up, K]) and the
                # product's output is [.., N_up] = N/2.  Accept the full width
                # too so a node whose B already holds N_up columns stays valid.
                ok = out_last == n or out_last * 2 == n
            else:
                ok = out_last == n
            if not ok:
                fail(f"output last dim {out_last} != weight N {n}")

        if n % 64 != 0:
            fail(f"N={n} is not a multiple of 64")
        if k % 32 != 0:
            fail(f"K={k} is not a multiple of 32")

        # An existing attribute is fine when it agrees; a conflicting one is
        # a converter bug and must not be silently overwritten.
        prev = _unwrap(attrs.get("matmul_quant"))
        if prev not in (None, "", quant):
            fail(f"already carries matmul_quant={prev!r}")

        node.attributes = dict(attrs)
        node.attributes["matmul_quant"] = quant
        count += 1

    if count == 0:
        detail = (f" ({skipped} fp8-weight MatMul(s) skipped: "
                  f"col_bias/unsupported epilogue)") if skipped else ""
        raise ValueError(
            f"--matmul-quant {quant}: the graph has no eligible fp8 E4M3 "
            f"weight MatMul node to annotate{detail}; the flag is for "
            f"-q fp8e4m3 --act bf16 graphs")

    msg = (f"[matmul-quant] annotated {count} MatMul node(s) with "
           f"matmul_quant={quant}")
    if skipped:
        msg += (f" ({skipped} fp8-weight MatMul(s) skipped: "
                f"col_bias/unsupported epilogue)")
    print(msg)
    return count
