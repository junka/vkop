"""Opt-in H3 BF16 attention fold, after activation dtype propagation.

Two forms, chosen by what the graph actually carries:

* **Full fold** (H3's real graph): the Q and K Muls take a constant scalar and
  a head-reorder Transpose, V arrives through the same head-reorder Transpose,
  and the PV output is transposed straight back. The Q/K scalars fold into the
  Attention op's `scale` attribute (scale_q * scale_k) and all four transposes
  fold into the per-operand `seq_major=1` layout ([B,S,H,D]), so the op reads
  the pre-transpose tensors directly and writes the post-transpose output
  tensor directly. This is an approximate transformation: the bf16 rounding
  of the Q*scale and K*scale outputs is dropped (the kernel applies the product
  in fp32 to the score), in addition to the fusion's own score/softmax
  rounding. It removes two full-tensor Muls and four Transposes per block.

* **Minimal fold** (fallback, e.g. a graph-input scalar or a shared
  transpose): keep the already-rounded Q/K Mul outputs. K reaches the existing
  Attention kernel in its [B,H,S,D] layout by collapsing the two transposes
  around the K scale into the one that was already there (retargeting the
  existing Transpose instead of inserting another), while the Muls and the
  other transposes stay. The fused kernel does not round the score and softmax
  intermediates to BF16, so the fusion itself is still approximate and must
  be validated on the model; the transpose collapse itself is exact.
"""

import struct
import math

import numpy as np
from onnx import TensorProto, numpy_helper

from .dag import Node
from .optimizer import FusionOptimizer


def _bf16(tensor):
    return tensor.get("dtype") in (16, "bfloat16")


def _compatible(*dims):
    known = {d for d in dims if isinstance(d, int) and d > 0}
    return len(known) <= 1 and all(isinstance(d, int) and d != 0 for d in dims)


def _shape_matches(got, want):
    return (len(got) == len(want)
            and all(_compatible(g, w) for g, w in zip(got, want)))


def _plain_matmul(node):
    return (node is not None and node.op_type == "MatMul"
            and len(node.inputs) == 2 and len(node.outputs) == 1
            and all(k in ("transA", "transB") and int(v or 0) == 0
                    for k, v in node.attributes.items()))


def _const_scalar(dag, producer, name):
    """Single finite scalar value of `name` (initializer or Constant), else None."""
    init = dag.initializers.get(name)
    if init is not None:
        try:
            arr = numpy_helper.to_array(init)
            if arr.size == 1:
                val = float(arr.reshape(-1)[0])
                return val if math.isfinite(val) else None
        except Exception:
            pass
        # bf16 decode fallback for environments without ml_dtypes.
        if init.data_type == TensorProto.BFLOAT16:
            if len(init.raw_data) >= 2:
                bits = int.from_bytes(init.raw_data[:2], "little")
            elif len(init.int32_data) >= 1:
                bits = int(init.int32_data[0]) & 0xFFFF
            else:
                return None
            val = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
            return val if math.isfinite(val) else None
        return None
    cn = producer.get(name)
    if cn is not None and cn.op_type == "Constant" and len(cn.outputs) == 1:
        v = cn.attributes.get("value")
        if isinstance(v, np.ndarray) and v.size == 1:
            val = float(v.reshape(-1)[0])
        elif "value_float" in cn.attributes:
            val = float(cn.attributes["value_float"])
        elif "value_int" in cn.attributes:
            val = float(cn.attributes["value_int"])
        else:
            return None
        return val if math.isfinite(val) else None
    return None


def _scalar_mul(dag, producer, node):
    """(data_tensor, data_index, scalar_value) for `Mul(tensor, scalar)`."""
    if (node is None or node.op_type != "Mul" or len(node.inputs) != 2
            or len(node.outputs) != 1):
        return None
    for i, t in enumerate(node.inputs):
        val = _const_scalar(dag, producer, t["name"])
        if val is not None:
            return node.inputs[1 - i], 1 - i, val
    return None


def _head_transpose(producer, consumers, graph_outputs, tensor, node, index,
                    perm):
    if tensor["name"] in graph_outputs:
        return None
    if consumers.get(tensor["name"]) != [(node, index)]:
        return None
    tr = producer.get(tensor["name"])
    if (tr is None or tr.op_type != "Transpose" or len(tr.inputs) != 1
            or len(tr.outputs) != 1
            or [int(p) for p in tr.attributes.get("perm", [])] != perm):
        return None
    return tr


def fold_existing(dag):
    """Fold around Attention nodes that already carry `h3_self_attention`.

    The converter's unfused matcher creates those nodes; a .vkopbin written by
    an older converter already has them, with the Q/K scalar Muls and the
    Q/K/V/Y head-reorder Transposes still in the graph. This is the same full
    fold as `apply`, on an existing node: constant Q/K scalar Muls into
    `scale`, the four head-reorder Transposes into `seq_major=1`, and the undo
    Transpose's output tensor taken over by the op. Returns the number folded.
    """
    producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag)
    graph_outputs = {t["name"] for t in dag.outputs}

    def only_consumer(tensor, node, index):
        return (tensor["name"] not in graph_outputs
                and consumers.get(tensor["name"]) == [(node, index)])

    def head_tr(tensor, node, index, perms):
        if tensor["name"] in graph_outputs:
            return None
        if consumers.get(tensor["name"]) != [(node, index)]:
            return None
        tr = producer.get(tensor["name"])
        if (tr is None or tr.op_type != "Transpose" or len(tr.inputs) != 1
                or len(tr.outputs) != 1):
            return None
        if [int(p) for p in tr.attributes.get("perm", [])] not in perms:
            return None
        return tr

    count = 0
    for att in list(dag.nodes.values()):
        if (att.op_type != "Attention" or len(att.inputs) != 3
                or len(att.outputs) != 1
                or not att.attributes.get("h3_self_attention")):
            continue
        q, k, v = att.inputs
        q_mul, k_mul = producer.get(q["name"]), producer.get(k["name"])
        q_sc = _scalar_mul(dag, producer, q_mul)
        k_sc = _scalar_mul(dag, producer, k_mul)
        if (q_sc is None or k_sc is None
                or not only_consumer(q, att, 0)
                or not only_consumer(k, att, 1)):
            continue
        q_data, q_idx, q_s = q_sc
        k_data, k_idx, k_s = k_sc
        q_tr = head_tr(q_data, q_mul, q_idx, ([0, 2, 1, 3],))
        k_tr = head_tr(k_data, k_mul, k_idx, ([0, 2, 1, 3], [0, 2, 3, 1]))
        v_tr = head_tr(v, att, 2, ([0, 2, 1, 3],))
        if q_tr is None or k_tr is None or v_tr is None:
            continue
        y_tr = None
        if att.outputs[0]["name"] not in graph_outputs:
            y_cs = consumers.get(att.outputs[0]["name"], [])
            if len(y_cs) == 1 and y_cs[0][1] == 0:
                cand = y_cs[0][0]
                if (cand.op_type == "Transpose" and len(cand.inputs) == 1
                        and len(cand.outputs) == 1
                        and [int(p) for p in cand.attributes.get("perm", [])]
                        == [0, 2, 1, 3]):
                    y_tr = cand
        if y_tr is None:
            continue
        q_src, k_src, v_src = q_tr.inputs[0], k_tr.inputs[0], v_tr.inputs[0]
        y_out = y_tr.outputs[0]
        if not all(_bf16(t) for t in (q_src, k_src, v_src, y_out)):
            continue
        shapes = [list(t.get("shape") or [])
                  for t in (q_src, k_src, v_src, y_out)]
        if any(len(s) != 4 or s[3] != 128 for s in shapes):
            continue
        b0, s1, h2, _ = shapes[0]
        if not all(_compatible(b0, s[0]) and _compatible(s1, s[1])
                   and _compatible(h2, s[2]) for s in shapes):
            continue
        att.inputs = [q_src, k_src, v_src]
        att.outputs = [y_out]
        attrs = dict(att.attributes)
        scale = float(attrs.get("scale", 1.0)) * q_s * k_s
        if scale != 1.0:
            attrs["scale"] = format(scale, ".9g")
        else:
            attrs.pop("scale", None)
        attrs["seq_major"] = 1
        att.attributes = attrs
        for node in (q_mul, k_mul, q_tr, k_tr, v_tr, y_tr):
            dag.nodes.pop(node.name, None)
        count += 1
    if count:
        dag.build_dependencies()
    return count


def apply(dag):
    """Fold only the H3-shaped BF16 chain; return the number of folds."""
    producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag)
    graph_outputs = {t["name"] for t in dag.outputs}
    used_names = ({t["name"] for n in dag.nodes.values()
                   for t in n.inputs + n.outputs}
                  | {t["name"] for t in dag.inputs + dag.outputs}
                  | set(dag.initializers))

    def unique(base, used):
        name = base
        suffix = 0
        while name in used:
            suffix += 1
            name = f"{base}_{suffix}"
        used.add(name)
        return name

    def only_consumer(tensor, node, index):
        return (tensor["name"] not in graph_outputs
                and consumers.get(tensor["name"]) == [(node, index)])

    count = 0
    for softmax in list(dag.nodes.values()):
        if (softmax.op_type != "Softmax" or len(softmax.inputs) != 1
                or len(softmax.outputs) != 1
                or set(softmax.attributes) != {"axis"}
                or softmax.attributes["axis"] not in (-1, 3)):
            continue
        score, prob = softmax.inputs[0], softmax.outputs[0]
        qk = producer.get(score["name"])
        readers = consumers.get(prob["name"], [])
        if len(readers) != 1:
            continue
        pv, index = readers[0]
        if (index != 0 or not _plain_matmul(qk) or not _plain_matmul(pv)
                or not only_consumer(qk.outputs[0], softmax, 0)
                or not only_consumer(prob, pv, 0)):
            continue
        q, kt = qk.inputs
        v = pv.inputs[1]
        q_mul, k_mul = producer.get(q["name"]), producer.get(kt["name"])
        if (q_mul is None or q_mul.op_type != "Mul"
                or k_mul is None or k_mul.op_type != "Mul"):
            continue
        # H3 has a [B,S,H,D] -> [B,H,D,S] transpose before the K Mul.
        if not any(
            (p := producer.get(t["name"])) is not None
            and p.op_type == "Transpose"
            and list(p.attributes.get("perm", [])) == [0, 2, 3, 1]
            for t in k_mul.inputs
        ):
            continue
        tensors = (q, kt, v, score, qk.outputs[0], prob, pv.inputs[0],
                   pv.outputs[0])
        if not all(_bf16(t) for t in tensors):
            continue
        shapes = [list(t.get("shape") or []) for t in (q, kt, v, score, prob,
                                                        pv.outputs[0])]
        if any(len(s) != 4 for s in shapes):
            continue
        qs, ks, vs, ss, ps, ys = shapes
        if qs[3] != 128 or ks[2] != 128 or vs[3] != 128 or ys[3] != 128:
            continue
        if not all(_compatible(*dims) for dims in (
            (qs[0], ks[0], vs[0], ss[0], ps[0], ys[0]),
            (qs[1], ks[1], vs[1], ss[1], ps[1], ys[1]),
            (qs[2], ks[3], vs[2], ss[2], ss[3], ps[2], ps[3], ys[2]),
        )):
            continue

        # ---- full fold: scalar Muls + all four head-reorder transposes ----
        q_scalar = _scalar_mul(dag, producer, q_mul)
        k_scalar = _scalar_mul(dag, producer, k_mul)
        full = None
        if (q_scalar is not None and k_scalar is not None
                and only_consumer(q, qk, 0) and only_consumer(kt, qk, 1)):
            q_data, q_idx, q_s = q_scalar
            k_data, k_idx, k_s = k_scalar
            q_tr = _head_transpose(producer, consumers, graph_outputs,
                                   q_data, q_mul, q_idx, [0, 2, 1, 3])
            k_tr = _head_transpose(producer, consumers, graph_outputs,
                                   k_data, k_mul, k_idx, [0, 2, 3, 1])
            v_tr = _head_transpose(producer, consumers, graph_outputs,
                                   v, pv, 1, [0, 2, 1, 3])
            y_tr = None
            if pv.outputs[0]["name"] not in graph_outputs:
                y_cs = consumers.get(pv.outputs[0]["name"], [])
                if len(y_cs) == 1 and y_cs[0][1] == 0:
                    cand = y_cs[0][0]
                    if (cand.op_type == "Transpose" and len(cand.inputs) == 1
                            and len(cand.outputs) == 1
                            and [int(p) for p in cand.attributes.get("perm", [])]
                            == [0, 2, 1, 3]):
                        y_tr = cand
            if (q_tr is not None and k_tr is not None and v_tr is not None
                    and y_tr is not None):
                q_src, k_src, v_src = (q_tr.inputs[0], k_tr.inputs[0],
                                       v_tr.inputs[0])
                y_out = y_tr.outputs[0]
                if all(_bf16(t) for t in (q_src, k_src, v_src, y_out)):
                    qsrc_s = list(q_src.get("shape") or [])
                    ksrc_s = list(k_src.get("shape") or [])
                    vsrc_s = list(v_src.get("shape") or [])
                    ysrc_s = list(y_out.get("shape") or [])
                    # seq_major feeds the op [B,S,H,D] for every operand and
                    # writes Y in that same order.
                    if (len(qsrc_s) == 4 and len(ksrc_s) == 4
                            and len(vsrc_s) == 4 and len(ysrc_s) == 4
                            and qsrc_s[3] == 128 and ksrc_s[3] == 128
                            and vsrc_s[3] == 128 and ysrc_s[3] == 128
                            and _shape_matches(
                                qsrc_s, [qs[0], qs[2], qs[1], qs[3]])
                            and _shape_matches(
                                ksrc_s, [ks[0], ks[3], ks[1], ks[2]])
                            and _shape_matches(
                                vsrc_s, [vs[0], vs[2], vs[1], vs[3]])
                            and _shape_matches(
                                ysrc_s, [ys[0], ys[2], ys[1], ys[3]])):
                        full = {
                            "inputs": [q_src, k_src, v_src],
                            "output": y_out,
                            "scale": q_s * k_s,
                            "nodes": [q_mul, k_mul, q_tr, k_tr, v_tr, y_tr],
                        }

        k_name = unique(f"{kt['name']}__h3_attention_k", used_names)
        transpose_name = unique(f"H3_Attention_K_Transpose_{pv.name}",
                                set(dag.nodes))
        attention_name = unique(f"H3_Attention_{pv.name}",
                                set(dag.nodes) | {transpose_name})
        if full is not None:
            attrs = {"causal": 0, "h3_self_attention": 1, "seq_major": 1}
            scale = full["scale"]
            if scale != 1.0:
                attrs["scale"] = format(scale, ".9g")
            dag.nodes[attention_name] = Node(
                "Attention", attention_name, attrs, full["inputs"],
                [full["output"]])
        else:
            # K arrives here as the Mul's output in [B,H,D,S], produced by
            # Transpose([0,2,3,1]) from [B,S,H,D]. The chain
            #     Transpose([0,2,3,1]) -> Mul(scalar) -> Transpose([0,1,3,2])
            # collapses to a single Transpose([0,2,1,3]) followed by the same
            # Mul: permutations and a scalar multiply commute. Retargeting the
            # existing Transpose instead of appending one leaves the Mul to
            # produce [B,H,S,D] directly, so the kernel keeps reading the
            # native pitch -- one full-tensor permutation fewer per block, and
            # no seq-major read (which would space consecutive KV rows H*D
            # apart, and K is re-read by every query block).
            kt_perm_src = next(
                (p for p in (producer.get(t["name"]) for t in k_mul.inputs)
                 if p is not None and p.op_type == "Transpose"
                 and [int(x) for x in p.attributes.get("perm", [])]
                 == [0, 2, 3, 1]),
                None)
            retargeted = (kt_perm_src is not None
                          and only_consumer(kt_perm_src.outputs[0], k_mul, 0))
            if retargeted:
                kt_perm_src.attributes = dict(kt_perm_src.attributes)
                kt_perm_src.attributes["perm"] = [0, 2, 1, 3]
                kt_perm_src.outputs = [dict(kt_perm_src.outputs[0],
                                            shape=[ks[0], ks[1], ks[2], ks[3]])]
                dag.nodes[attention_name] = Node(
                    "Attention", attention_name,
                    {"causal": 0, "h3_self_attention": 1},
                    [q, kt, v], pv.outputs[:])
            else:
                k = dict(kt, name=k_name, shape=[ks[0], ks[1], ks[3], ks[2]])
                dag.nodes[transpose_name] = Node(
                    "Transpose", transpose_name, {"perm": [0, 1, 3, 2]},
                    [kt], [k])
                dag.nodes[attention_name] = Node(
                    "Attention", attention_name,
                    {"causal": 0, "h3_self_attention": 1},
                    [q, k, v], pv.outputs[:])
        for node in (qk, softmax, pv):
            del dag.nodes[node.name]
        if full is not None:
            for node in full["nodes"]:
                del dag.nodes[node.name]
        count += 1

    if count:
        dag.build_dependencies()
    return count
