"""Weight-space constant folding: evaluate a pure subgraph of the weight side.

The ONNX-level ConstantFolder (optimizer.py) folds a node only when ALL its
inputs are already known constants, and it refuses to materialize a result above
1 MiB (protobuf's serialization cap). Both limits are about shape chains, which
is what it was written for. A WEIGHT expression is the case they get wrong:

    W = Mul(weight_v, Div(weight_g, ReduceL2(weight_v, axes)))

-- the weight-norm form every PyTorch `weight_norm` / `parametrize` export writes
out. Its 33 MiB weight_v is not a shape constant and its result is above 1 MiB,
so nothing folds: 135 ReduceL2 + 135 Div + 135 Mul stayed LIVE in the MiniMax-H3
audio VAE decoder, reading 232 MiB of weights three times per forward pass, and
every consumer saw a NON-CONSTANT weight -- so no Conv layout annotation, no
quantization, and `layout_audit` counted "255 non-constant weight(s)".

What this pass does
-------------------
Find each pure-constant subgraph ("island"), evaluate it with numpy, and replace
the island with ONE initializer per boundary output. Island nodes are deleted,
and so are the initializers only they read.

Contract (all fail-closed -- "cannot prove it, do not touch it")
---------------------------------------------------------------
  * A node takes part only if its op_type is in `_EVAL_OPS | _LAYOUT_OPS`, an
    operation this pass evaluates EXACTLY. `Shape` is not one of them: its value
    depends on a runtime shape, not on any constant.
  * The island may not read a graph input (runtime data) and may not write a
    graph output or a graph input name (the I/O contract pins those).
  * Every boundary value is materialized under the SAME tensor name, so
    consumers need no rewiring; their recorded shape is refreshed from the
    computed array, and their recorded dtype is enforced on it.
  * The fold must not grow the blob: the bytes written have to be no more than
    the initializers and Constant payloads the island alone reads. An `Expand`
    of a 12-byte filter to a Conv's weight geometry is exactly the case this
    rejects -- the VAE has 254 of them -- while a weight-norm result (one
    rotated weight_v) always passes, because it replaces weight_v itself.

Why the DAG and not the proto
-----------------------------
The DAG is where the weight/bias slots are already identified by op_type, where
`dag_model.initializers` is the one name-keyed value store every later stage
reads, and where a 33 MiB result can be materialized without a proto that has to
stay under 2 GiB.

Ordering
--------
Registered at the front of the CLEANUP tier, i.e. before every fusion. Three
things read a weight's VALUE and all of them are wrong on a live expression:

  * `fuse_conv_bn` skips a Conv whose weight is not an initializer
    (fuse_conv.py), so on the audio VAE every weight-normalized Conv was also a
    missed BN fold;
  * `ConvWeightLayoutPass` (CONV_LAYOUT) annotates nothing for a non-constant
    weight;
  * quantization, which runs after all passes, quantizes nothing it cannot read.

Folding first turns all three on. Nothing earlier depends on the island still
being nodes: an island is by construction made only of constant operands, which
is not a shape any activation matcher in this tree wants.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import numpy as np
from onnx import TensorProto, numpy_helper

try:
    from ..dag import Node  # noqa: F401  (type reference only)
except ImportError:  # flat-module layout
    from dag import Node  # noqa: F401


# Elementwise / reduce ops this pass evaluates exactly. Anything absent makes
# the island unfoldable rather than approximately folded: an op that needs the
# runtime (Conv/MatMul/Shape/Cast-to-an-unknown-type) ends the constant island.
_EVAL_OPS = frozenset({
    "Add", "Sub", "Mul", "Div", "Pow", "Neg", "Abs", "Sqrt", "Exp", "Log",
    "Sin", "Cos", "Tanh", "Relu", "Floor", "Ceil", "Round", "Sign",
    "Reciprocal", "Clip", "Cast", "ReduceL2", "ReduceMean", "ReduceSum",
    "ReduceMax", "ReduceMin", "ReduceProd",
})

# Shape/permutation ops. Separate set only because their attributes decode
# differently, not because they are less exact.
_LAYOUT_OPS = frozenset({
    "Reshape", "Transpose", "Flatten", "Squeeze", "Unsqueeze", "Concat",
    "Split", "Slice", "Gather", "Expand", "Tile",
})

_KNOWN = _EVAL_OPS | _LAYOUT_OPS

# A constant folded into a WEIGHT SLOT may exceed what it frees, because a
# weight the pipeline cannot read as an initializer is invisible to layout
# annotation and quantization. Capped: this exception exists for a small
# broadcast (a depthwise filter, a scale, a mask), not for duplicating a weight.
_WEIGHT_SLOT_FOLD_CAP = 1 << 20


def _weight_slot_indices(op_type: str):
    """The input indices that carry an op's constant weights.

    Only ops whose weight operands are separate, purely constant tensors:
    MatMul (B at 1), the Conv family (kernel at 1, bias at 2 when present),
    Gemm (B at 1, C at 2). An entry-point for a new op belongs here when a
    later stage reads its operand's VALUES, which in this pipeline means layout
    annotation and the quantizer.
    """
    if op_type == "MatMul":
        return (1,)
    if op_type in ("Gemm", "Conv", "Conv2d", "Conv1d", "ConvTranspose"):
        return (1, 2)
    return ()

_NP_TYPE = {
    TensorProto.FLOAT: np.float32, TensorProto.UINT8: np.uint8,
    TensorProto.INT8: np.int8, TensorProto.UINT16: np.uint16,
    TensorProto.INT16: np.int16, TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64, TensorProto.BOOL: np.bool_,
    TensorProto.FLOAT16: np.float16, TensorProto.DOUBLE: np.float64,
    TensorProto.UINT32: np.uint32, TensorProto.UINT64: np.uint64,
}


def _is_layout_only_weight_node(node, readers, consumer_map) -> bool:
    """Is this a pure reshape/permute whose only job is to describe a weight?

    True for a Transpose/Reshape/Squeeze/Unsqueeze/Flatten whose every output
    feeds a weight slot (directly, or through another layout-only node). Those
    belong to `fuse_transpose_into_matmul` / `KnWeightLayout`, which need to see
    the node's shape rather than a materialized array. See the call site.
    """
    if node.op_type not in ("Transpose", "Reshape", "Squeeze", "Unsqueeze",
                            "Flatten"):
        return False
    if not node.outputs:
        return False
    for out in node.outputs:
        nm = out.get("name")
        hits = consumer_map.get(nm, [])
        if not hits:
            return False
        for consumer in hits:
            if consumer.op_type in ("Transpose", "Reshape", "Squeeze",
                                    "Unsqueeze", "Flatten"):
                continue  # the chain continues; its tail decides
            slots = _weight_slot_indices(consumer.op_type)
            if not any(slot < len(consumer.inputs)
                       and consumer.inputs[slot].get("name") == nm
                       for slot in slots):
                return False
    return True


def _eval_node(node, values: Dict[str, np.ndarray]) -> Optional[List[np.ndarray]]:
    """The node's outputs as ndarrays, or None if this pass cannot compute them.

    Deliberately strict: returning None is how a shape or attribute numpy
    cannot reproduce (a negative axis off the end, a Reshape target read wrong)
    becomes "leave the graph alone" rather than a silently wrong weight.
    """
    op = node.op_type
    # ONNX spells omitted optional inputs as "". Dropping them shifts every
    # positional decode (e.g. Clip(x, "", max) would become Clip(x, min=max)).
    # An empty placeholder is therefore fail-closed: the island stays live.
    names = [i.get("name") for i in node.inputs]
    if any(not nm for nm in names):
        return None
    if any(nm not in values for nm in names):
        return None  # an operand this pass could not value: not foldable
    ins = [values[nm] for nm in names]
    attrs = node.attributes or {}

    def as_list(v):
        if isinstance(v, (list, tuple)):
            return [int(x) for x in v]
        return [int(v)]

    try:
        if op == "Add":
            return [ins[0] + ins[1]]
        if op == "Sub":
            return [ins[0] - ins[1]]
        if op == "Mul":
            return [ins[0] * ins[1]]
        if op == "Div":
            return [ins[0] / ins[1]]
        if op == "Pow":
            return [np.power(ins[0], ins[1])]
        if op == "Neg":
            return [-ins[0]]
        if op == "Abs":
            return [np.abs(ins[0])]
        if op == "Sqrt":
            return [np.sqrt(ins[0])]
        if op == "Exp":
            return [np.exp(ins[0])]
        if op == "Log":
            return [np.log(ins[0])]
        if op == "Sin":
            return [np.sin(ins[0])]
        if op == "Cos":
            return [np.cos(ins[0])]
        if op == "Tanh":
            return [np.tanh(ins[0])]
        if op == "Relu":
            return [np.maximum(ins[0], 0)]
        if op == "Floor":
            return [np.floor(ins[0])]
        if op == "Ceil":
            return [np.ceil(ins[0])]
        if op == "Sign":
            return [np.sign(ins[0])]
        if op == "Round":
            return [np.round(ins[0])]
        if op == "Reciprocal":
            return [np.reciprocal(ins[0])]
        if op == "Clip":
            lo = attrs.get("min", -np.inf)
            hi = attrs.get("max", np.inf)
            if len(ins) > 1 and "min" not in attrs:
                lo = float(ins[1].reshape(-1)[0])
            if len(ins) > 2 and "max" not in attrs:
                hi = float(ins[2].reshape(-1)[0])
            return [np.clip(ins[0], lo, hi)]
        if op == "Cast":
            np_dtype = _NP_TYPE.get(int(attrs.get("to", -1)))
            if np_dtype is None:
                return None
            return [ins[0].astype(np_dtype)]
        if op in ("ReduceL2", "ReduceMean", "ReduceSum", "ReduceMax",
                  "ReduceMin", "ReduceProd"):
            keepdims = bool(int(attrs.get("keepdims", 1)))
            axes = attrs.get("axes")
            if axes is None and len(ins) > 1:
                axes = ins[1].reshape(-1).tolist()
            ax = tuple(as_list(axes)) if axes is not None else None
            if op == "ReduceL2":
                # sqrt(sum(x^2)) -- the norm, not the squared norm. Accumulated
                # in float64: a 1024x2048x7 weight summed in fp32 moves the
                # normalized weight in its last bits, and this value ships.
                acc = np.sum(np.square(ins[0].astype(np.float64)), axis=ax,
                             keepdims=keepdims)
                return [np.sqrt(acc).astype(ins[0].dtype)]
            fn = {"ReduceMean": np.mean, "ReduceSum": np.sum,
                  "ReduceMax": np.max, "ReduceMin": np.min,
                  "ReduceProd": np.prod}[op]
            return [np.asarray(fn(ins[0], axis=ax, keepdims=keepdims))]
        if op == "Reshape":
            if len(ins) < 2:
                return None
            return [ins[0].reshape(ins[1].astype(np.int64).tolist())]
        if op == "Transpose":
            return [np.transpose(ins[0], attrs.get("perm"))]
        if op == "Flatten":
            axis = int(attrs.get("axis", 1))
            return [ins[0].reshape(int(np.prod(ins[0].shape[:axis])), -1)]
        if op == "Squeeze":
            axes = attrs.get("axes")
            if axes is None and len(ins) > 1:
                axes = ins[1].reshape(-1).tolist()
            return [np.squeeze(ins[0],
                               axis=tuple(as_list(axes)) if axes is not None
                               else None)]
        if op == "Unsqueeze":
            axes = attrs.get("axes")
            if axes is None and len(ins) > 1:
                axes = ins[1].reshape(-1).tolist()
            if axes is None:
                return None
            out = ins[0]
            for ax in sorted(as_list(axes)):
                out = np.expand_dims(out, ax)
            return [out]
        if op == "Concat":
            return [np.concatenate(ins, axis=int(attrs.get("axis", 0)))]
        if op == "Split":
            axis = int(attrs.get("axis", 0))
            splits = attrs.get("split")
            if splits is None:
                n = len(node.outputs)
                if n <= 0 or ins[0].shape[axis] % n:
                    return None
                chunks = np.split(ins[0], n, axis=axis)
            else:
                chunks = np.split(ins[0], np.cumsum(as_list(splits))[:-1],
                                  axis=axis)
            return [np.ascontiguousarray(c) for c in chunks]
        if op == "Slice":
            x = ins[0]
            if len(ins) >= 3:
                starts = ins[1].reshape(-1).tolist()
                ends = ins[2].reshape(-1).tolist()
                axes = (ins[3].reshape(-1).tolist() if len(ins) > 3
                        else list(range(x.ndim)))
                steps = (ins[4].reshape(-1).tolist() if len(ins) > 4
                         else [1] * len(axes))
            else:
                starts = as_list(attrs.get("starts"))
                ends = as_list(attrs.get("ends"))
                axes = as_list(attrs.get("axes", list(range(len(starts)))))
                steps = as_list(attrs.get("steps", [1] * len(starts)))
            idx = [slice(None)] * x.ndim
            for a, s, e, st in zip(axes, starts, ends, steps):
                idx[int(a)] = slice(int(s), int(e), int(st))
            return [x[tuple(idx)]]
        if op == "Gather":
            return [np.take(ins[0], ins[1], axis=int(attrs.get("axis", 0)))]
        if op == "Expand":
            if len(ins) < 2:
                return None
            # ONNX Expand's output is the BROADCAST of the input shape with the
            # target shape, not the target itself: `Expand([1,1,12], [512,1,1])`
            # is `[512,1,12]`. Every one of the audio VAE's 254 depthwise filters
            # is exactly this, and broadcasting and the target were not
            # interchangeable there -- `np.broadcast_to(x, [512,1,1])` raises.
            target = [int(d) for d in ins[1].astype(np.int64).reshape(-1)]
            shape = list(np.broadcast_shapes(ins[0].shape, target))
            return [np.broadcast_to(ins[0], shape).copy()]
        if op == "Tile":
            if len(ins) < 2:
                return None
            return [np.tile(ins[0], ins[1].astype(np.int64).tolist())]
    except Exception:
        return None
    return None


def _init_bytes(dag_model, name: str) -> int:
    init = dag_model.initializers.get(name)
    if init is None:
        return 0
    n = 1
    for d in init.dims:
        n *= int(d)
    np_dtype = _NP_TYPE.get(init.data_type)
    return n * (np.dtype(np_dtype).itemsize if np_dtype is not None else 4)


def fold_weight_islands(dag_model) -> int:
    """Fold every pure-constant island. Returns how many islands were folded."""
    nodes = list(dag_model.nodes.values())
    producer = {}
    for n in nodes:
        for out in n.outputs:
            if out.get("name"):
                producer[out["name"]] = n

    graph_inputs = {i.get("name") for i in getattr(dag_model, "inputs", [])}
    graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}

    def const_value(name: str) -> Optional[np.ndarray]:
        init = dag_model.initializers.get(name)
        if init is not None:
            try:
                return numpy_helper.to_array(init)
            except Exception:
                return None
        if name in graph_inputs:
            return None
        n = producer.get(name)
        if n is None or n.op_type != "Constant":
            return None
        a = n.attributes or {}
        if isinstance(a.get("value"), np.ndarray):
            return a["value"]
        if "value_ints" in a:
            return np.array(list(a["value_ints"]), dtype=np.int64)
        if "value_int" in a:
            return np.array([int(a["value_int"])], dtype=np.int64)
        if "value_floats" in a:
            return np.array(list(a["value_floats"]), dtype=np.float32)
        if "value_float" in a:
            return np.array([float(a["value_float"])], dtype=np.float32)
        return None

    # Island membership, to a fixpoint: a node belongs if every input is a
    # constant (initializer or Constant node) or another island node. Iterating
    # in graph order would drop a node whose producer is listed later.
    evaluable: Dict[str, bool] = {}
    for _ in range(64):
        changed = False
        for n in nodes:
            if n.op_type == "Constant":
                continue
            ok = n.op_type in _KNOWN
            if ok:
                for inp in n.inputs:
                    nm = inp.get("name")
                    if not nm:
                        ok = False
                        break
                    if nm in dag_model.initializers:
                        continue
                    p = producer.get(nm)
                    # A Constant node is a constant source (const_value knows
                    # every spelling), so it must not need to be "evaluable"
                    # itself -- the loop skips Constant nodes entirely.
                    if p is not None and p.op_type == "Constant":
                        if const_value(nm) is None:
                            ok = False
                            break
                        continue
                    if p is None or not evaluable.get(p.name, False):
                        ok = False
                        break
            if evaluable.get(n.name) != ok:
                evaluable[n.name] = ok
                changed = True
        if not changed:
            break

    readers: Dict[str, List[str]] = {}
    consumer_map: Dict[str, List] = {}
    for n in nodes:
        for inp in n.inputs:
            nm = inp.get("name")
            if nm:
                readers.setdefault(nm, []).append(n.name)
                consumer_map.setdefault(nm, []).append(n)

    # Leave the pure-LAYOUT nodes feeding a weight slot alone. Those are not
    # "compute a weight", they are "describe how to read one", and the pipeline
    # has a pass for each (`fuse_transpose_into_matmul` turns `Transpose(W)`
    # into `transB=1`; `KnWeightLayout` then decides the on-disk orientation).
    # Folding `Transpose(W)` into an initializer under a NEW name made
    # test_kn_weight_layout's `Transpose -> MatMul` come out as a materialized
    # `Wt`: the layout pass then saw a weight already in [K, N] and reported
    # "0 rewritten", a different artifact from the one the exporter's shape
    # produces -- same product, different bytes on disk, and the name later
    # stages look the weight up by was gone.
    #
    # Arithmetic islands are unaffected: the audio VAE's weight_norm is
    # ReduceL2/Div/Mul, none of which is in the layout set, and it is those that
    # were invisible to layout annotation and quantization.
    island_nodes = [n for n in nodes
                    if n.op_type != "Constant" and evaluable.get(n.name)
                    and not _is_layout_only_weight_node(n, readers, consumer_map)]
    if not island_nodes:
        return 0
    island_set = {n.name for n in island_nodes}

    parent: Dict[str, str] = {nm: nm for nm in island_set}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n in island_nodes:
        for inp in n.inputs:
            p = producer.get(inp.get("name"))
            if p is not None and p.name in island_set:
                ra, rb = find(n.name), find(p.name)
                if ra != rb:
                    parent[ra] = rb

    components: Dict[str, List] = {}
    for n in island_nodes:
        components.setdefault(find(n.name), []).append(n)

    folded = 0
    for comp in components.values():
        if _fold_one(dag_model, comp, producer, const_value, readers,
                     graph_inputs, graph_outputs):
            folded += 1
    return folded


def _fold_one(dag_model, comp, producer, const_value, readers,
              graph_inputs, graph_outputs) -> bool:
    """Evaluate one island and swap it for initializers. True if folded."""
    comp_names = {n.name for n in comp}

    # Topological order inside the island. A cycle is a malformed graph.
    order, emitted, pending = [], set(), list(comp)
    while pending:
        progressed = False
        for n in list(pending):
            if all(not (p := producer.get(inp.get("name"))) or
                   p.name not in comp_names or p.name in emitted
                   for inp in n.inputs):
                order.append(n)
                emitted.add(n.name)
                pending.remove(n)
                progressed = True
        if not progressed:
            return False

    values: Dict[str, np.ndarray] = {}
    for n in order:
        ins = dict(values)
        for inp in n.inputs:
            nm = inp.get("name")
            if nm and nm not in ins:
                v = const_value(nm)
                if v is None:
                    return False
                ins[nm] = v
        outs = _eval_node(n, ins)
        if outs is None or len(outs) != len(n.outputs):
            return False
        for out, arr in zip(n.outputs, outs):
            arr = np.ascontiguousarray(arr)
            if arr.size == 0:
                return False  # a zero-length weight is a runtime trap
            values[out.get("name")] = arr

    # Boundary outputs: island outputs a node OUTSIDE the island reads. An
    # island nothing outside reads is dead and the liveness prune will take it;
    # materializing its bytes here would only add them to the blob.
    #
    # The blob-size rule below is per BOUNDARY, not per island. An island can
    # hold several independent boundaries -- a Conv weight and the small
    # `Expand`-fed filter next to it are one component because they share no
    # freed initializer but do share the island's Constant nodes. Testing the
    # SUM against the sum refused the whole island whenever the big boundary was
    # an Expand (the result is the expanded weight while the source is a 12-byte
    # filter), which took the small boundary down with it.
    boundaries = []
    for n in comp:
        for out in n.outputs:
            nm = out.get("name")
            if not nm or nm in graph_outputs or nm in graph_inputs:
                return False  # the I/O contract pins this name
            if any(r not in comp_names for r in readers.get(nm, [])):
                boundaries.append((out, values[nm]))
    if not boundaries:
        return False

    # The fold must not grow the blob. What it can free: the initializers and
    # Constant payloads read ONLY by this island, counted once per island --
    # they are shared by every boundary, so charging each boundary for them
    # would let one big boundary pay for an unbounded number of small ones.
    source_bytes = 0
    droppable: List[str] = []
    seen_sources: Set[str] = set()
    for n in comp:
        for inp in n.inputs:
            nm = inp.get("name")
            if not nm or nm in seen_sources:
                continue
            seen_sources.add(nm)
            if any(r not in comp_names for r in readers.get(nm, [])):
                continue  # still read outside: it survives, nothing is freed
            if nm in dag_model.initializers:
                source_bytes += _init_bytes(dag_model, nm)
                droppable.append(nm)
            else:
                v = const_value(nm)
                if v is not None:
                    source_bytes += v.nbytes

    # The one exception to "never grow the blob", and it is worth its price: a
    # constant that feeds a WEIGHT SLOT of a live node must become an
    # initializer whether or not the fold pays for itself. A weight the pipeline
    # can only see as a computed tensor is invisible to every later stage --
    # `ConvWeightLayoutPass` annotates no layout for it, quantization cannot
    # read its values, and `layout_audit` reports it as "non-constant". The
    # MiniMax-H3 audio VAE decoder pays 0.01 MiB -> 0.14 MiB for exactly this:
    # 254 `Expand`s of a 12-byte filter to a `[C, 1, 1]` depthwise kernel, which
    # turn 254 Convs into nodes with a readable weight. Capped at 1 MiB so the
    # exception stays about small broadcasts (a filter, a scale, a mask), never
    # about a weight-sized materialization.
    weight_slot_names: Set[str] = set()
    for other in dag_model.nodes.values():
        if other.name in comp_names:
            continue
        if len(other.inputs) < 2:
            continue
        for slot in _weight_slot_indices(other.op_type):
            if slot < len(other.inputs):
                nm = other.inputs[slot].get("name")
                if nm:
                    weight_slot_names.add(nm)

    # KEEP the boundaries that fit, in ascending size, so the budget goes to the
    # small ones first and one oversized result cannot starve them. A dropped
    # boundary means its producing node stays live and its consumers keep
    # reading it as a computed tensor -- the graph is still correct, it just
    # carries that expression. If nothing fits, the island is left untouched.
    ranked = sorted(boundaries, key=lambda b: b[1].nbytes)
    chosen, budget = [], source_bytes
    for out, arr in ranked:
        fits = arr.nbytes <= budget
        # The weight-slot exception: a small broadcast into a weight slot is
        # taken even when nothing it reads can be freed.
        if not fits and out.get("name") in weight_slot_names \
                and arr.nbytes <= _WEIGHT_SLOT_FOLD_CAP:
            fits = True
            budget += arr.nbytes  # do not let the overflow eat the rest
        if fits:
            chosen.append((out, arr))
            budget -= arr.nbytes
    if not chosen:
        return False
    # A chosen boundary whose producer also feeds a DROPPED boundary cannot be
    # materialized alone: the producer must stay, and its other output is still
    # needed. Such islands are left to the next round (the dropped branch keeps
    # its node alive), so only take boundaries whose producers can go.
    #
    # Keyed by tensor NAME, not by position or object identity: `chosen` holds
    # re-built tuples, so an id()-based set matched none of them and every
    # boundary -- including the one just chosen -- looked dropped.
    chosen_names = {out.get("name") for out, _ in chosen}
    dropped_outs = {out.get("name") for out, _ in boundaries
                    if out.get("name") not in chosen_names}
    if any(o.get("name") in dropped_outs
           for n in comp for o in n.outputs):
        # Conservative: an island with a live producer cannot have ANY node
        # deleted, so materializing a boundary would duplicate work the graph
        # still does. Leave the whole island alone.
        return False
    boundaries = chosen
    result_bytes = sum(arr.nbytes for _, arr in boundaries)

    # Commit. The boundary names are kept, so no consumer is rewired; their
    # recorded shape is refreshed from the computed array and any recorded dtype
    # is enforced on it (numpy promotes where ONNX would not, e.g. int64 math).
    written = []
    for out, arr in boundaries:
        nm = out["name"]
        declared = out.get("dtype")
        np_dtype = _NP_TYPE.get(declared) if isinstance(declared, int) else None
        if np_dtype is not None and arr.dtype != np.dtype(np_dtype):
            arr = arr.astype(np_dtype)
        dag_model.initializers[nm] = numpy_helper.from_array(
            np.ascontiguousarray(arr), nm)
        written.append(arr)
        shape = [int(d) for d in arr.shape]
        for other in dag_model.nodes.values():
            for e in other.inputs:
                if e.get("name") == nm:
                    e["shape"] = shape
                    if isinstance(declared, int):
                        e["dtype"] = declared

    for n in comp:
        dag_model.nodes.pop(n.name, None)
    freed = 0
    for nm in droppable:
        freed += _init_bytes(dag_model, nm)
        del dag_model.initializers[nm]

    total = sum(a.nbytes for a in written)
    print(f"[fold_const_weight] {len(comp)} node(s) -> {len(boundaries)} "
          f"initializer(s) ({total / 2**20:.1f} MiB in, {freed / 2**20:.1f} MiB "
          f"of sources dropped)")
    return True
