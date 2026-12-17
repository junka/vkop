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
from onnx import TensorProto, numpy_helper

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
        groups.setdefault(n.inputs[0]["name"], []).append(n)

    added = 0
    for act_name, group in groups.items():
        if len(group) < 2:
            continue
        # Deterministic order: the Split's output order has to be stable or the
        # artifact differs between runs for no reason.
        group.sort(key=lambda g: g.name)
        # Streaming conversion: a weight in `deferred_weights` has no bytes in
        # memory, so it cannot go through `numpy_helper.to_array`. Its group is
        # merged with a COLUMN-CONCATENTATED payload written band-by-band from
        # the sources at trailer time instead (weight_stream._write_col_concat).
        # A group mixing deferred and in-memory weights is split into two
        # homogeneous subsets: one merged payload has one source kind.
        defl = [n for n in group if n.inputs[1].get("name") in deferred]
        mem = [n for n in group if n.inputs[1].get("name") not in deferred]
        if len(mem) >= 2 and _merge_group(dag_model, act_name, mem,
                                          consumers, graph_outputs):
            added += 1
        if len(defl) >= 2 and _merge_deferred_group(
                dag_model, act_name, defl, consumers, graph_outputs, deferred):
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


_DEFERRED_BLOCKERS = ("quant", "lane_major", "interleave", "stack",
                      "transpose_payload", "transpose_payload_to_nk",
                      "col_concat", "src_dims")


def _merge_deferred_group(dag_model, act_name, group, consumers, graph_outputs,
                          deferred) -> bool:
    """Merge a group whose weights were left in their source files.

    The concatenated payload is produced at write time from the source ranges
    (weight_stream._write_col_concat): each band is a slice of rows from every
    source, concatenated along the columns -- exactly `np.concatenate(axis=1)`
    of the in-memory arrays, without ever holding them. The entry's shape is
    the merged `[K, sum N]`; its bytes count equals the sum of the source
    extents, and the graph's split widths stay in the same deterministic order
    as the sources in the entry.
    """
    inits = dag_model.initializers
    act = group[0].inputs[0]
    act_k = _last_dim(act)
    if act_k is None:
        return False

    widths = []
    sources = []
    k_dim = None
    src_dtype = None
    data_type = None
    total = 0
    for n in group:
        if _last_dim(n.outputs[0]) is None:
            return False
        if n.outputs[0]["name"] in graph_outputs:
            return False
        wname = n.inputs[1]["name"]
        init = inits.get(wname)
        e = deferred.get(wname)
        if init is None or e is None:
            return False
        # Only plain 16-bit pass-through rows: a quantized or already re-laid
        # entry has its own payload writer and cannot be column-sliced as raw
        # elements. A byte format would need a quantizing reader (a different
        # payload shape), so it is refused here rather than half-done.
        if any(e.get(key) is not None for key in _DEFERRED_BLOCKERS):
            return False
        if e.get("out_bf16") or e.get("keep_bf16"):
            return False
        if tuple(int(d) for d in init.dims) != tuple(int(d) for d in e["dims"]):
            return False
        if len(init.dims) != 2:
            return False
        k, n_i = int(init.dims[0]), int(init.dims[1])
        if k_dim is None:
            k_dim = k
        elif k != k_dim:
            return False
        if k != int(act_k):
            return False
        if int(_last_dim(n.outputs[0])) != n_i:
            return False
        e_data_type = int(e.get("data_type", init.data_type))
        e_src_dtype = int(e.get("src_dtype", e_data_type))
        if int(init.data_type) != e_data_type:
            return False
        if e_src_dtype not in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            return False
        if int(e["length"]) != k * n_i * 2:
            return False
        if not e.get("location"):
            return False
        if data_type is None:
            data_type = e_data_type
            src_dtype = e_src_dtype
        elif e_data_type != data_type or e_src_dtype != src_dtype:
            return False
        # A weight read outside the group cannot be dropped from `deferred`:
        # its other reader needs the original name/range untouched.
        if any(c.name not in {g.name for g in group}
               for c in consumers.get(wname, [])):
            return False
        widths.append(n_i)
        sources.append(dict(e))
        total += int(e["length"])

    if total > _MERGE_BYTES_CAP:
        return False
    total_n = sum(widths)
    if total != k_dim * total_n * 2:
        return False

    merged_name = f"{group[0].name}_merged"
    first = sources[0]
    entry = {
        "name": merged_name,
        "location": first["location"],
        "base_dir": first.get("base_dir"),
        "offset": int(first["offset"]),
        "length": total,
        "data_type": data_type,
        "src_dtype": src_dtype,
        "dims": (k_dim, total_n),
        "consumers": 1,
        "col_concat": {"k": k_dim, "w": sources, "widths": widths},
    }
    # The marker initializer: a deferred placeholder with the merged shape and
    # an external-data reference whose extent is the sum of the sources. Its
    # bytes are produced by write_payload, never decoded here.
    t = TensorProto()
    t.CopyFrom(inits[group[0].inputs[1]["name"]])
    t.name = merged_name
    del t.dims[:]
    t.dims.extend([k_dim, total_n])
    t.data_location = TensorProto.EXTERNAL
    del t.external_data[:]
    for key, val in (("location", entry["location"]),
                     ("offset", str(entry["offset"])),
                     ("length", str(total))):
        kv = t.external_data.add()
        kv.key = key
        kv.value = val
    t.raw_data = b""

    out_shape = list(act.get("shape") or [])[:-1] + [total_n]
    split_name = f"{group[0].name}_split"
    group_names = {n.name for n in group}
    for n in group:
        if n.name not in dag_model.nodes:
            return False

    inits[merged_name] = t
    deferred[merged_name] = entry
    mm = Node(
        op_type="MatMul",
        name=f"{group[0].name}_combined",
        attributes={},
        inputs=[dict(act), {"name": merged_name,
                            "shape": [k_dim, total_n],
                            "dtype": group[0].inputs[1].get("dtype",
                                                            data_type)}],
        outputs=[{"name": split_name, "shape": out_shape,
                  "dtype": group[0].outputs[0].get("dtype")}],
    )
    sp = Node(
        op_type="Split",
        name=f"{group[0].name}_split_node",
        attributes={"axis": -1, "split": widths},
        inputs=[{"name": split_name, "shape": out_shape,
                 "dtype": group[0].outputs[0].get("dtype")}],
        outputs=[dict(n.outputs[0]) for n in group],
    )
    dag_model.nodes[mm.name] = mm
    dag_model.nodes[sp.name] = sp
    for n in group:
        del dag_model.nodes[n.name]
        wname = n.inputs[1]["name"]
        if all(c.name in group_names for c in consumers.get(wname, [])):
            inits.pop(wname, None)
            deferred.pop(wname, None)
    print(f"[combine_parallel_matmul] {len(group)} streamed MatMul(s) over "
          f"'{act_name}' -> one [{k_dim}, {total_n}] product (column-concat "
          f"payload) + Split({widths})")
    return True
