"""Rewrite ops the runtime has no kernel for into ones it does.

Why this exists
---------------
`validate_supported_ops` is a hard gate: a graph with one op_type the runtime
cannot execute is refused outright, because a silently-skipped node is a wrong
answer with a green test. That gate is right, but it makes every missing op a
cliff -- the MiniMax-H3 audio VAE decoder, which is otherwise fully covered
(Conv/ConvTranspose/Pad/Reduce/Sin all have kernels), was refused over two
standard ONNX spellings that have exact rewrites:

  * **CastLike** -- `CastLike(x, y)` is `Cast(x, to=y.dtype)`. The dtype is a
    constant at conversion time (it is the declared type of `y`), so this is a
    pure spelling change with no numerics at all. 130 sites on the audio VAE.
  * **Reciprocal** -- `1/x`. `Div(1, x)` is the same operation; the runtime has
    a Div kernel and a constant folder that folds the scalar. 127 sites.

This is the "legalize" step a compiler has between its dialect and its
instruction selector (TVM's Legalize pass, TRT's op-conversion layer). It is
NOT a fusion and must not change what the graph computes: every rewrite here is
bit-exact, which is what `tests/test_legalize.py` checks against ORT.

Scope
-----
Only ops with an exact, kernel-backed rewrite are listed. A missing op whose
only rewrite would be lossy or needs a new kernel belongs in the kernel, not
here -- the gate should still fire.

Ordering
--------
Runs on the DAG *before* the fusion passes (ModelConverter.apply_optimizations),
so a rewrite cannot fight a matcher: no fusion pattern in this tree matches
CastLike or Reciprocal, so the position is about intent -- legalization is part
of "what the graph means", fusions are "how to execute it". It also runs before
the fp16 domain pass, which is what lets a graph that only had a CastLike be
type-planned at all (the pass reads declared dtypes, and CastLike carries none
of its own).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# ONNX TensorProto elem_type <-> the dtype names dag.py stores on tensors.
_ELEM_NAME = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32",
    7: "int64", 8: "string", 9: "bool", 10: "float16", 11: "float64",
    12: "uint32", 13: "uint64", 16: "bfloat16",
}


def _dtype_of(dag_model, name: str) -> Optional[int]:
    """The elem_type a tensor is declared with, from any place it is named.

    Node entries carry the int; graph inputs/outputs carry the NAME (see
    fp16_graph.GraphFp16._decls, which is the pass this has to agree with).
    A tensor nobody declares returns None and the rewrite is skipped -- an
    invented dtype here would be a silent re-type of the graph.
    """
    for node in dag_model.nodes.values():
        for e in list(node.inputs) + list(node.outputs):
            if e.get("name") == name:
                d = e.get("dtype")
                if isinstance(d, int):
                    return d
                if isinstance(d, str):
                    return {v: k for k, v in _ELEM_NAME.items()}.get(d)
    for e in list(getattr(dag_model, "inputs", [])) + \
            list(getattr(dag_model, "outputs", [])):
        if e.get("name") == name:
            d = e.get("dtype")
            if isinstance(d, int):
                return d
            if isinstance(d, str):
                return {v: k for k, v in _ELEM_NAME.items()}.get(d)
    init = dag_model.initializers.get(name)
    if init is not None:
        return init.data_type
    return None


def cast_like(dag_model) -> List[Tuple[str, str]]:
    """CastLike(x, like) -> Cast(x, to=like.dtype).

    ONNX defines CastLike as "cast x to the type of the SECOND input". That
    type is static -- it is whatever the graph (or the initializer) declares
    for `like` -- so the op is a Cast with the attribute filled in. 130 of
    them on the H3 audio VAE, all of them `Constant -> CastLike(Pad(...))`
    feeding an Expand, i.e. a dtype normalization the export wrote because the
    source model had a mixed-precision buffer.

    The rewrite also stops `CastLike(Constant, Pad(...))` treating the Pad
    output as a VALUE input: the second operand only supplied the target type,
    and the resulting Cast reads the Constant. That is what lets the audio
    VAE's 127 Pad->CastLike(bias) edges fold their Pad into the Conv.
    """
    rewrites = []
    for node in list(dag_model.nodes.values()):
        if node.op_type != "CastLike" or len(node.inputs) < 2:
            continue
        if node.inputs[0].get("name") == node.inputs[1].get("name"):
            continue
        to = _dtype_of(dag_model, node.inputs[1].get("name"))
        if to is None:
            continue  # unresolved target type: leave it for the gate to report
        node.op_type = "Cast"
        node.attributes = {"to": int(to)}
        node.inputs = node.inputs[:1]
        rewrites.append((node.name, f"Cast(to={_ELEM_NAME.get(to, to)})"))
    return rewrites


def reciprocal(dag_model) -> List[Tuple[str, str]]:
    """Reciprocal(x) -> Div(1, x).

    `1/x` and Reciprocal are the same function; the runtime splits Div into a
    kernel it has (div.comp) and a scalar initializer the folder can carry.
    The constant is added as a 1-element initializer IN THE OPERAND'S OWN
    DECLARED WIDTH -- Div has no mixed-width form (core/runtime.cpp picks the
    shader build from the first input's dtype, so an f32 one beside an fp16 x
    reads both operands at f32 stride and returns garbage) -- and the Div keeps
    the node's own output tensor, so nothing downstream moves. Exact except at
    x = 0, where both spellings produce the same Inf.
    """
    rewrites = []
    for node in list(dag_model.nodes.values()):
        if node.op_type != "Reciprocal" or len(node.inputs) != 1:
            continue
        elem = _dtype_of(dag_model, node.inputs[0].get("name"))
        # bf16 and non-float operands: no single-width constant is derivable
        # here (numpy has no bf16), so leave those to the gate.
        np_dtype = {1: np.float32, 10: np.float16, 11: np.float64}.get(elem)
        if np_dtype is None:
            continue
        one_name = f"{node.name}__one"
        if one_name not in dag_model.initializers:
            try:
                from onnx import numpy_helper
                dag_model.initializers[one_name] = numpy_helper.from_array(
                    np.array(1.0, dtype=np_dtype), one_name)
            except Exception:
                continue
        node.op_type = "Div"
        node.attributes = {}
        node.inputs = [{"name": one_name, "shape": [1],
                        "dtype": int(elem)}, node.inputs[0]]
        rewrites.append((node.name, "Div(1, x)"))
    return rewrites


# Order matters only in that each entry must leave the graph in a state the
# next one can read; none of these overlap.
_PASSES = (cast_like, reciprocal)


def apply(dag_model, verbose: bool = True) -> int:
    """Rewrite every legalizable op in place; return the node count rewritten."""
    total = 0
    for fn in _PASSES:
        out = fn(dag_model)
        if out and verbose:
            kinds: Dict[str, int] = {}
            for _, what in out:
                kinds[what] = kinds.get(what, 0) + 1
            detail = ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items()))
            print(f"[legalize] {len(out)} node(s) rewritten: {detail}")
        total += len(out)
    return total
