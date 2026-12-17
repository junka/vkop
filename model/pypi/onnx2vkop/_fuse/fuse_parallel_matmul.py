"""Concatenate sibling projections into one GEMM + a Split.

A transformer layer's q, k and v projections all read the SAME normalized
hidden state and differ only in their weight. That is three dispatches that
share their whole input read, their launch, and their host-side setup, and on a
decode step (one token, [1, K]) it is three narrow GEMVs that never fill the
machine. The same is true of a SwiGLU pair's gate and up (they must stay two
outputs, but they are one [K, 2N] product).

Measured on Qwen3-VL-2B's `llm.onnx`: 28 qkv triples and 28 gate/up pairs, i.e.
112 MatMuls of a 28-layer model's 28*7 = 196, all with a float weight and no
epilogue -- 392 dispatches per forward become 168.

What it emits
-------------
    W  = Concat([Wq, Wk, Wv], axis=1)            (an initializer, [K, Nq+Nk+Nv])
    Y  = MatMul(X, W)                            (one node, one dispatch)
    Yq, Yk, Yv = Split(Y, axis=1, split=[Nq, Nk, Nv])

The Split is a view/band copy on the buffer backend (`ops/Split.hpp`), and this
pass runs BEFORE quantization, so the merged weight is quantized as one table
rather than three. If it ran after, the merge would have to re-quantize three
payloads into one and re-derive their shared scale.

Contract (fail-closed)
----------------------
  * > 1 consumer, no graph output, and every consumer on ONE activation tensor
    with the SAME dtype.
  * Every weight is a 2-D initializer, every MatMul has no epilogue input (a
    4-input quantized MatMul, a `col_bias`, a `transB` mix) and no batched
    weight. A mixed transB would need both orientations in one payload.
  * The outputs are all split again immediately OR are all graph-level values
    whose shapes are known -- the emitter needs to declare the Split's outputs,
    and a wrong declared shape is an unsound kernel binding.
  * The concatenated weight must fit `_MERGE_BYTES_CAP`. A merged projection is
    read as one table by the kernel, and the quantizer's per-column scale table
    grows with it; there is no benefit past the point where the table stops
    fitting nicely, and a 100 MiB merge would change the payload's streaming
    behaviour.

Why the outputs can be reused instead of rewritten
--------------------------------------------------
The Split writes the SAME tensor names the individual MatMuls wrote, so no
consumer is rewired. That is the same trick `fold_col_bias` uses, and it is what
keeps the pass from having to re-derive every downstream node's recorded shape.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from onnx import numpy_helper

try:
    from ..dag import Node  # noqa: F401  (type reference only)
except ImportError:  # flat-module layout
    from dag import Node  # noqa: F401


# A merged weight above this is not worth the table it becomes. Sized from the
# real case rather than guessed: Qwen3-VL-2B's gate/up pair is 2 * 24 MiB fp16,
# so a 32 MiB cap silently dropped every SwiGLU merge (28 pairs) while letting
# the 16 MiB qkv triples through -- the measured op counts showed 28 merges and
# 56 leftovers. 128 MiB covers a 4 B model's gate/up at fp16 and still refuses
# a merge whose concatenation would dominate the payload.
_MERGE_BYTES_CAP = 128 << 20

# dtypes npm's Split can emit. Kept to the widths the Split kernel handles.
_MERGE_DTYPES = frozenset({1, 10, 16})  # FLOAT, FLOAT16, BFLOAT16


def _last_dim(entry) -> Optional[int]:
    """The entry's LAST declared dim, or None if unknown.

    A dynamic LLM graph declares its activations `[-1, -1, K]`, so requiring the
    whole shape to be static -- which is what `_shape_of` means and what the
    first version of this pass asked for -- made it dead on exactly the models
    it exists for (llm.onnx: `qkv groups after parse: 56`, zero merged). K is
    the one dim the merge depends on: the weight's first axis has to be it, and
    the Split is along the last axis, whose extent is the merged weight's N.
    M and the batch axes stay symbolic and travel through unchanged.
    """
    shp = entry.get("shape")
    if not shp:
        return None
    last = shp[-1]
    return int(last) if isinstance(last, int) and last > 0 else None


class CombineParallelMatMulPass:
    """Turn sibling MatMuls sharing an activation into one MatMul + Split."""

    name = "combine_parallel_matmul"

    def apply(self, dag_model) -> int:
        return combine_parallel_matmul(dag_model)

    def __repr__(self):
        return f"OptimizationPass({self.name})"


def _is_mergeable(node, inits) -> bool:
    """A MatMul this pass can merge: float 2-D constant weight, no epilogue."""
    if node.op_type != "MatMul" or len(node.inputs) != 2:
        return False
    if not node.outputs or len(node.outputs) != 1:
        return False
    w = node.inputs[1].get("name")
    init = inits.get(w)
    if init is None or len(init.dims) != 2:
        return False
    if init.data_type not in _MERGE_DTYPES:
        return False
    if node.attributes:
        # transB / col_bias / epi_bias / swiglu / ... all change the product's
        # meaning. Only a bare MatMul is safe to merge, and a bare MatMul is
        # what a projection export writes.
        return False
    # K must be known (see _last_dim); the leading axes may be symbolic.
    return _last_dim(node.inputs[0]) is not None


def combine_parallel_matmul(dag_model) -> int:
    inits = dag_model.initializers
    deferred = getattr(dag_model, "deferred_weights", {}) or {}
    consumers: Dict[str, List] = {}
    for n in dag_model.nodes.values():
        for i in n.inputs:
            consumers.setdefault(i.get("name"), []).append(n)

    graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}

    groups: Dict[str, List] = {}
    for n in dag_model.nodes.values():
        if not _is_mergeable(n, inits):
            continue
        # A weight left in its external file (streaming conversion) has no
        # bytes to concatenate. The pass is deferred-inert on those models;
        # skip before `numpy_helper.to_array` so it does not raise and get
        # rolled back (and logged with a traceback) every round.
        if n.inputs[1].get("name") in deferred:
            continue
        groups.setdefault(n.inputs[0]["name"], []).append(n)

    added = 0
    for act_name, group in groups.items():
        if len(group) < 2:
            continue
        # Deterministic order: the Split's output order has to be stable or the
        # artifact differs between runs for no reason.
        group.sort(key=lambda g: g.name)
        if _merge_group(dag_model, act_name, group, consumers, graph_outputs):
            added += 1
    if added:
        dag_model.build_dependencies()
    return added


def _merge_group(dag_model, act_name, group, consumers, graph_outputs) -> bool:
    inits = dag_model.initializers
    act = group[0].inputs[0]

    arrays = []
    widths = []
    for n in group:
        if _last_dim(n.outputs[0]) is None:
            return False
        if n.outputs[0]["name"] in graph_outputs:
            # A graph output's declared shape would have to be preserved while
            # its producer changes; Split can write it, but only if that shape is
            # exactly the slice -- and the graph declares it, not us.
            return False
        arr = numpy_helper.to_array(inits[n.inputs[1]["name"]])
        arrays.append(arr)
        widths.append(int(arr.shape[1]))
        # The activation's K must be what the weight expects, or the merged
        # product is a different one.
        if arr.shape[0] != int(_last_dim(act)):
            return False
        # The declared output width has to be the weight's, or the Split's
        # `split` list and the consumer's view disagree about where a slice
        # starts -- a silent wrong answer, the only kind this pass can produce.
        if int(_last_dim(n.outputs[0])) != int(arr.shape[1]):
            return False

    total = sum(a.nbytes for a in arrays)
    if total > _MERGE_BYTES_CAP:
        return False
    if any(a.dtype != arrays[0].dtype for a in arrays):
        return False

    merged = np.ascontiguousarray(np.concatenate(arrays, axis=1))
    merged_name = f"{group[0].name}_merged"

    # Everything the merge needs must already be true, or nothing is written:
    # a half-applied group would be worse than none.
    # The leading axes are the activation's, symbolic ones included: the Split
    # is on the last axis, whose extent is the merged weight's N.
    out_shape = list(act.get("shape") or [])[:-1] + [int(merged.shape[1])]
    split_name = f"{group[0].name}_split"
    group_names = {n.name for n in group}
    for n in group:
        if n.name not in dag_model.nodes:
            return False

    inits[merged_name] = numpy_helper.from_array(merged, merged_name)
    mm = Node(
        op_type="MatMul",
        name=f"{group[0].name}_combined",
        attributes={},
        inputs=[dict(act), {"name": merged_name,
                            "shape": [int(merged.shape[0]), int(merged.shape[1])],
                            "dtype": arrays[0].dtype}],
        outputs=[{"name": split_name, "shape": out_shape,
                  "dtype": group[0].outputs[0].get("dtype")}],
    )
    sp = Node(
        op_type="Split",
        name=f"{group[0].name}_split_node",
        attributes={"axis": -1, "split": widths},
        inputs=[{"name": split_name, "shape": out_shape,
                 "dtype": group[0].outputs[0].get("dtype")}],
        # SAME names as the MatMuls being replaced: no consumer is rewired.
        outputs=[dict(n.outputs[0]) for n in group],
    )
    dag_model.nodes[mm.name] = mm
    dag_model.nodes[sp.name] = sp
    for n in group:
        del dag_model.nodes[n.name]
        # Drop the per-projection weight only if nothing else reads it. The
        # reader list was built before these nodes were deleted, so a reader
        # that is one of the group's own MatMuls is not a survivor.
        wname = n.inputs[1]["name"]
        if all(c.name in group_names for c in consumers.get(wname, [])):
            inits.pop(wname, None)
    print(f"[combine_parallel_matmul] {len(group)} MatMul(s) over '{act_name}' "
          f"-> one [{int(merged.shape[0])}, {int(merged.shape[1])}] product "
          f"+ Split({widths})")
    return True
