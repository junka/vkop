"""MatMul epilogue folds.

SwiGLU gate/up/down, the interleaved variant, the Hadamard tag, and the column
bias/scale. These attach to a MatMul already in its final shape -- before the
generic elemwise fuser swallows the Sigmoid/Mul chain they match.
"""

from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper, TensorProto, helper

try:
    from ..dag import Node
    from .fuse_shared import fuse_trace, fuse_trace_on
except ImportError:  # flat-module layout
    from dag import Node
    from fuse_shared import fuse_trace, fuse_trace_on

# `FusionOptimizer` is bound into this module's globals by optimizer.py once the
# aggregate class exists (see the bottom of that file). The pass bodies below
# spell shared helpers as `FusionOptimizer.<helper>`, which is a global lookup
# here, so that binding is all they need.

# Quantized weight formats the MatMul epilogue folds accept. A deferred entry
# names its format under `quant`; an in-memory payload is recognized by its
# initializer's ONNX element type (int8, fp8, 4-bit).
_QUANT_FORMATS = frozenset({"int8", "int4", "fp8e4m3", "fp8e5m2"})
_QUANT_PAYLOAD_TYPES = frozenset({
    TensorProto.INT8,
    TensorProto.INT4,
    TensorProto.UINT4,
    TensorProto.FLOAT8E4M3FN,
    TensorProto.FLOAT8E5M2,
    TensorProto.FLOAT4E2M1,
})


def _quantized_weight(dag_model, wname):
    """True when weight `wname` is a quantized byte/4-bit payload.

    A deferred weight keeps its source (often FLOAT) type in the proto, so its
    `quant` entry is the only signal; an in-memory weight carries no deferred
    entry and is recognized by its initializer's payload type.
    """
    entry = (getattr(dag_model, "deferred_weights", {}) or {}).get(wname)
    if entry is not None and entry.get("quant") in _QUANT_FORMATS:
        return True
    init = dag_model.initializers.get(wname)
    return (init is not None and
            getattr(init, "data_type", None) in _QUANT_PAYLOAD_TYPES)


class MatMulEpilogueFusionPasses:
    @staticmethod
    def match_swiglu_down_proj(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)
        inits = dag_model.initializers

        def _single(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def _other(node, keep):
            # The input of `node` that is not `keep` (None if ambiguous).
            rest = [i for i in node.inputs if i["name"] != keep]
            return rest[0] if len(rest) == 1 else None

        matches = []
        for down in dag_model.nodes.values():
            if down.op_type != "MatMul" or len(down.inputs) != 2:
                continue
            wd = down.inputs[1]["name"]
            if wd not in inits or down.attributes.get("transB", 0):
                continue
            m2 = producer.get(down.inputs[0]["name"])
            if m2 is None or m2.op_type != "Mul" or len(m2.inputs) != 2:
                continue
            # m2 = Mul(m1, up): one operand is the silu product, the other the
            # up projection.
            m1 = None
            up = None
            for a, b in ((m2.inputs[0], m2.inputs[1]), (m2.inputs[1], m2.inputs[0])):
                p = producer.get(b["name"])
                if p is not None and p.op_type == "Mul":
                    m1, up = p, producer.get(a["name"])
            if m1 is None or up is None or up.op_type != "MatMul":
                continue
            if len(m1.inputs) != 2 or len(up.inputs) != 2:
                continue
            # m1 = Mul(gate, Sigmoid(gate)).
            gate = None
            mul_self = None
            for a, b in ((m1.inputs[0], m1.inputs[1]), (m1.inputs[1], m1.inputs[0])):
                p = producer.get(b["name"])
                if p is not None and p.op_type == "Sigmoid":
                    cand = producer.get(a["name"])
                    if cand is not None and cand.op_type == "MatMul":
                        gate, mul_self = cand, p
                        break
            if gate is None or len(gate.inputs) != 2:
                continue
            x, wg = gate.inputs
            if wg["name"] not in inits:
                x, wg = wg, x
            if wg["name"] not in inits:
                continue
            wx, wu = up.inputs
            if wu["name"] not in inits:
                wx, wu = wu, wx
            if wu["name"] not in inits or wx["name"] != x["name"]:
                continue
            # Every tensor in the chain is read exactly once: the fold deletes
            # the four nodes, and the down MatMul is the chain's only exit.
            # gate feeds both m1 and the Sigmoid, which is part of the pattern,
            # so it is allowed one reader on each side and nothing else.
            chain = (up.outputs[0]["name"], mul_self.outputs[0]["name"],
                     m1.outputs[0]["name"], m2.outputs[0]["name"])
            if any(_single(t) is None for t in chain):
                continue
            gname = gate.outputs[0]["name"]
            greaders = consumers.get(gname, [])
            if not (len(greaders) == 2 and mul_self in greaders and m1 in greaders):
                continue
            # Shapes: Wd [N_up, hidden], Wg/Wu [K_out, N_up].
            wdt = inits[wd]
            wgt = inits[wg["name"]]
            wut = inits[wu["name"]]
            if min(len(wdt.dims), len(wgt.dims), len(wut.dims)) != 2:
                continue
            if wgt.dims != wut.dims or wgt.dims[1] != wdt.dims[0]:
                continue
            matches.append({
                "down": down,
                "gate": gate,
                "up": up,
                "sigmoid": mul_self,
                "m1": m1,
                "m2": m2,
                "x": x,
                "wd": wd,
                "wg": wg["name"],
                "wu": wu["name"],
                "wd_dims": wdt.dims,
            })
        if fuse_trace_on("fuse_swiglu_gate_up"):
            fuse_trace("fuse_swiglu_gate_up", f"matches={len(matches)}")
            for down in dag_model.nodes.values():
                if down.op_type == "MatMul" and len(down.inputs) == 2:
                    wd = down.inputs[1]["name"]
                    fuse_trace(
                        "fuse_swiglu_gate_up",
                        f"  cand {down.name} wd_init={wd in inits} "
                        f"transB={down.attributes.get('transB', 0)} "
                        f"wd_dims={list(inits[wd].dims) if wd in inits else None}")
        return matches

    @staticmethod
    def fold_swiglu_down_proj(dag_model, match) -> bool:
        down = match["down"]
        entry = FusionOptimizer._input_entry
        weight = FusionOptimizer._fold_weight_entry
        fused = Node(
            op_type="MatMul",
            name=down.name,
            attributes=dict(down.attributes),
            inputs=[
                match["x"],
                weight(match["wd"], entry(down, match["wd"]),
                       init=dag_model.initializers.get(match["wd"])),
                weight(match["wg"], entry(match["gate"], match["wg"]),
                       init=dag_model.initializers.get(match["wg"])),
                weight(match["wu"], entry(match["up"], match["wu"]),
                       init=dag_model.initializers.get(match["wu"])),
            ],
            outputs=down.outputs[:],
        )
        fused.attributes["down_act"] = [1]
        # The fold's stage 1 walks one lane per up column, so in the source's
        # [K_out, N_up] layout every load is a 2-byte access a whole row apart.
        # Reorder Wg/Wu to [K_out][ceil(N_up/8)][8] so a lane reads its eight
        # columns as one 16-byte word -- the same density the plain GEMV gets,
        # for free, and the same numel. A deferred (streamed) weight is
        # reordered on the way into the trailer instead of in RAM here.
        n_up = int(match["wd_dims"][0])
        pad = (n_up + 7) // 8 * 8
        for key in ("wg", "wu"):
            src = match[key]
            entry = getattr(dag_model, "deferred_weights", {}).get(src)
            if entry is not None:
                entry["lane_major"] = (int(entry["dims"][0]), n_up, pad)
            elif src in dag_model.initializers:
                arr = numpy_helper.to_array(dag_model.initializers[src])
                k_dim = int(arr.shape[0])
                flat = np.zeros((k_dim, pad), dtype=arr.dtype)
                flat[:, :n_up] = arr
                grouped = flat.reshape(k_dim, pad // 8, 8)
                dag_model.initializers[src] = numpy_helper.from_array(
                    np.ascontiguousarray(grouped), src)
        del dag_model.nodes[down.name]
        for k in ("gate", "up", "sigmoid", "m1", "m2"):
            n = match.get(k)
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_swiglu_gate_up(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)
        inits = dag_model.initializers
        deferred = getattr(dag_model, "deferred_weights", {}) or {}

        def _single(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def _plain_fp16(name):
            t = inits.get(name)
            if t is None or len(t.dims) != 2:
                return False
            e = deferred.get(name)
            if e is not None:
                return (e.get("quant") is None and e.get("lane_major") is None
                        and e.get("transpose_payload") is None
                        and e.get("interleave") is None
                        and e.get("data_type") == TensorProto.FLOAT16
                        and t.data_type == TensorProto.FLOAT16)
            return t.data_type in (TensorProto.FLOAT16, TensorProto.FLOAT)

        matches = []
        for m2 in dag_model.nodes.values():
            if m2.op_type != "Mul" or len(m2.inputs) != 2:
                continue
            m1 = up = None
            for a, b in ((m2.inputs[0], m2.inputs[1]),
                         (m2.inputs[1], m2.inputs[0])):
                p = producer.get(b["name"])
                q = producer.get(a["name"])
                if (p is not None and p.op_type == "Mul" and q is not None
                        and q.op_type == "MatMul"):
                    m1, up = p, q
                    break
            if (m1 is None or len(m1.inputs) != 2
                    or len(up.inputs) not in (2, 3, 4)):
                continue
            gate = sig = None
            for a, b in ((m1.inputs[0], m1.inputs[1]),
                         (m1.inputs[1], m1.inputs[0])):
                p = producer.get(b["name"])
                if p is not None and p.op_type == "Sigmoid":
                    cand = producer.get(a["name"])
                    if (cand is not None and cand.op_type == "MatMul"
                            and p.inputs[0]["name"] == a["name"]):
                        gate, sig = cand, p
                        break
            if gate is None or gate is up or len(gate.inputs) not in (2, 3, 4):
                continue
            # transB: both weights the checkpoint's [N, K] rows (an
            # --hf-checkpoint graph references them in place). The fold's B
            # is then [2N, K] with ROWS interleaved four at a time; a streamed
            # int8/int4 pair keeps that order (InterleavedReader rows mode)
            # until KnWeightLayout flips it to the [K, 2N] column interleave.
            tb_g = int(gate.attributes.get("transB", 0) or 0)
            tb_u = int(up.attributes.get("transB", 0) or 0)
            if tb_g != tb_u:
                continue
            quant_pair = None
            if len(gate.inputs) >= 3 or len(up.inputs) >= 3:
                quant_pair = FusionOptimizer._streamed_4bit_pair(
                    dag_model, gate, up, trans_b=bool(tb_g))
                if quant_pair is None:
                    continue
            if any(k != "transB" for k in list(gate.attributes) + list(up.attributes)):
                continue
            x, wg = gate.inputs[:2]
            xu, wu = up.inputs[:2]
            if x["name"] != xu["name"] or wg["name"] == wu["name"]:
                continue
            if quant_pair is None and not (_plain_fp16(wg["name"])
                                           and _plain_fp16(wu["name"])):
                continue
            if (wg["name"] in deferred) != (wu["name"] in deferred):
                continue
            tg, tu = inits[wg["name"]], inits[wu["name"]]
            if list(tg.dims) != list(tu.dims) or tg.data_type != tu.data_type:
                continue
            if tb_g:
                n_dim, k_dim = int(tg.dims[0]), int(tg.dims[1])
            else:
                k_dim, n_dim = int(tg.dims[0]), int(tg.dims[1])
            if n_dim % 4 != 0:
                continue
            if tb_g and wg["name"] in deferred:
                eg_, eu_ = deferred[wg["name"]], deferred[wu["name"]]
                # The row writer reads both sources band by band from their
                # files: same 16-bit source type, one row = K elements each.
                if (eg_.get("stack") is not None or eu_.get("stack") is not None
                        or eg_.get("src_dtype", eg_.get("data_type"))
                        != eu_.get("src_dtype", eu_.get("data_type"))
                        or bool(eg_.get("out_bf16")) != bool(eu_.get("out_bf16"))
                        or int(eg_["length"]) != k_dim * n_dim * 2
                        or int(eu_["length"]) != k_dim * n_dim * 2):
                    continue
            if quant_pair is not None:
                # Each scale table is [K/group, N] for its own weight; the
                # interleave needs the two to line up row for row.
                sg = inits[quant_pair[0]["scale"]]
                su = inits[quant_pair[1]["scale"]]
                if quant_pair[0]["quant"] in ("kq2", "kq3", "kq4"):
                    # kq: fp16 [N, K/group, 2] (scale, min), one row per
                    # output column.
                    if list(sg.dims) != list(su.dims) or len(sg.dims) != 3 \
                            or int(sg.dims[0]) != n_dim \
                            or int(sg.dims[2]) != 2:
                        continue
                # int8: one scale per output column, [N].
                elif list(sg.dims) != list(su.dims) \
                        or int(sg.dims[-1]) != n_dim \
                        or len(sg.dims) != (1 if quant_pair[0]["quant"] ==
                                            "int8" else 2):
                    continue
                # Each scale must be read by its MatMul alone: the fold
                # replaces both tables with the interleaved one.
                if (len(consumers.get(quant_pair[0]["scale"], [])) != 1
                        or len(consumers.get(quant_pair[1]["scale"], [])) != 1):
                    continue
                if any(len(consumers.get(e["scale_global"], [])) != 1
                       for e in quant_pair if e.get("quant") == "nvfp4"):
                    continue
            if any(_single(t) is None for t in (up.outputs[0]["name"],
                                               sig.outputs[0]["name"],
                                               m1.outputs[0]["name"])):
                continue
            greaders = consumers.get(gate.outputs[0]["name"], [])
            if not (len(greaders) == 2 and sig in greaders and m1 in greaders):
                continue
            # Both weights must be read by this pair alone: the fold replaces
            # them with the interleaved one.
            if (len(consumers.get(wg["name"], [])) != 1
                    or len(consumers.get(wu["name"], [])) != 1):
                continue
            matches.append({"gate": gate, "up": up, "sigmoid": sig, "m1": m1,
                            "m2": m2, "x": x, "wg": wg["name"],
                            "wu": wu["name"], "k": k_dim, "n": n_dim,
                            "quant": quant_pair is not None,
                            "trans_b": bool(tb_g)})
        return matches

    @staticmethod
    def match_hadamard_matmul(dag_model):
        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) != 2:
                continue
            if "hadamard" in mm.attributes or any(
                    k != "transB" for k in mm.attributes) or \
                    mm.attributes.get("transB", 0):
                continue
            ad = list(mm.inputs[0].get("shape") or [])
            if not ad or ad[-1] != 256:
                continue
            t = dag_model.initializers.get(mm.inputs[1]["name"])
            if t is None or list(t.dims) != [256, 256]:
                continue
            try:
                if t.data_type == TensorProto.BFLOAT16:
                    from ..bf16_weights import bf16_bits_to_fp32
                    raw = np.frombuffer(t.raw_data, "<u2") if t.raw_data else \
                        np.array(t.int32_data, np.uint32).astype("<u2")
                    w = bf16_bits_to_fp32(raw).reshape(256, 256)
                else:
                    w = numpy_helper.to_array(t).astype(np.float32)
            except Exception:
                continue
            if w.shape != (256, 256) or not np.array_equal(
                    w, FusionOptimizer._hadamard256()):
                continue
            matches.append({"mm": mm})
        return matches

    @staticmethod
    def fold_hadamard_matmul(dag_model, match) -> bool:
        match["mm"].attributes["hadamard"] = [256]
        return True

    @staticmethod
    def match_swiglu_interleaved(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)

        def only(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def dims(entry):
            return list(entry.get("shape") or [])

        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) not in (2, 3):
                continue
            # transB is allowed: a streamed [N, K] weight is relaid as [K, N]
            # by a later pass, which keeps the node's other attributes.
            if any(k != "transB" for k in mm.attributes):
                continue
            # The weight may still sit behind its Transpose here (folded at a
            # lower priority); N comes from the product's shape, and
            # _validate_folded_weights checks the final B. The product may be
            # rank 2 [M, 2F] or rank 3 [B, S, 2F] (the diffusers H3 MLP on a
            # packed sequence is rank 3).
            od = list(mm.outputs[0].get("shape") or [])
            if (len(od) not in (2, 3) or not isinstance(od[-1], int)
                    or od[-1] <= 0):
                continue
            n2 = int(od[-1])
            if n2 % 16 != 0:
                continue
            r1 = only(mm.outputs[0]["name"])
            # A biased linear (Gemm lowered to MatMul + Add): the bias rides
            # into the fused MatMul as col_bias=1, [A, B, bias(, scale)].
            # Only a quantized weight takes it -- int8/fp8/int4 are the
            # formats ops/Matmul.hpp accepts a column bias for.
            bias_add, bias_arr = None, None
            if r1 is not None and r1.op_type == "Add" and len(r1.inputs) == 2:
                other = [i for i in r1.inputs
                         if i["name"] != mm.outputs[0]["name"]]
                bias_arr = (FusionOptimizer._swiglu_bias_array(
                    dag_model, other[0]["name"]) if len(other) == 1 else None)
                wname = mm.inputs[1]["name"]
                wp = producer.get(wname)
                if wp is not None and wp.op_type == "Transpose":
                    wname = wp.inputs[0]["name"]
                if (bias_arr is None or bias_arr.shape != (n2,)
                        or len(mm.inputs) not in (2, 3)
                        or not _quantized_weight(dag_model, wname)):
                    continue
                bias_add = r1
                r1 = only(r1.outputs[0]["name"])
            if r1 is None or r1.op_type != "Reshape":
                continue
            d1 = dims(r1.outputs[0])
            if len(d1) != 4 or d1[2:] != [2, 4] or d1[1] * 8 != n2:
                continue
            gs = consumers.get(r1.outputs[0]["name"], [])
            if len(gs) != 2 or any(g.op_type != "Gather" for g in gs):
                continue
            sel = {}
            for g in gs:
                ax = int(g.attributes.get("axis", 0))
                if ax not in (2, -2):
                    break
                v = FusionOptimizer._const_scalar_ints(
                    dag_model, producer, g, [1])
                arr = FusionOptimizer._guard_const_array(
                    g.inputs[1]["name"], dag_model, producer)
                if v is None or arr is None or arr.ndim != 0:
                    break
                sel[v[0]] = g
            if set(sel) != {0, 1}:
                continue
            gate, up = sel[0], sel[1]
            greaders = consumers.get(gate.outputs[0]["name"], [])
            sig = next((c for c in greaders if c.op_type == "Sigmoid"), None)
            m1 = next((c for c in greaders if c.op_type == "Mul"), None)
            if sig is None or m1 is None or len(greaders) != 2:
                continue
            gname, sname = gate.outputs[0]["name"], sig.outputs[0]["name"]
            if sorted(i["name"] for i in m1.inputs) != sorted([gname, sname]):
                continue
            if only(sname) is not m1:
                continue
            m2 = only(m1.outputs[0]["name"])
            if m2 is None or m2.op_type != "Mul" or len(m2.inputs) != 2:
                continue
            if sorted(i["name"] for i in m2.inputs) != sorted(
                    [m1.outputs[0]["name"], up.outputs[0]["name"]]):
                continue
            if only(up.outputs[0]["name"]) is not m2:
                continue
            r2 = only(m2.outputs[0]["name"])
            if r2 is None or r2.op_type != "Reshape":
                continue
            d2 = dims(r2.outputs[0])
            # [M, F] or the rank-3 [B, S, F] form the diffusers H3 MLP emits
            # (its reshape target is computed from Shape(x) rather than a
            # constant -1, so the shape-inference dims are normally symbolic).
            if (len(d2) not in (2, 3) or not isinstance(d2[-1], int)
                    or d2[-1] * 2 != n2):
                continue
            matches.append({"mm": mm, "r1": r1, "gate": gate, "up": up,
                            "sig": sig, "m1": m1, "m2": m2, "r2": r2,
                            "bias_add": bias_add, "bias_arr": bias_arr})
        return matches

    @staticmethod
    def match_col_bias(dag_model):
        """MatMul(A, W) -> Add(bias[N]) with W float or int8/fp8/4-bit.

        The folded node keeps the bias as an extra input, and WHICH input
        depends on whether the weight carries a scale table:

          quantized W: [A, W, bias, scale, ...] -- the existing contract;
                       bias at index 2, every trailing scale input preserved
                       after it.
          float W:     [A, W, bias] -- the same scratch + pack-pass bias,
                       with no scale table to sit ahead of.

        The float form deliberately does NOT take the kernel's epi_bias
        epilogue, which also implements a per-output-column add. Every route
        carrying epi_bias is excluded from split-K and from the cooperative-
        matrix GEMM (core/KernelSelect.cpp), so folding onto it moves the GEMM
        to fused_fp16: on the Qwen3-VL vision tower the 105 biased projections
        took 102 ms against 49 ms for the unfolded graph (a separate Add each).
        The pack pass costs the dispatch the Add cost and keeps every route, so
        the fold is dispatch-neutral rather than a 2x regression. 16-bit
        activations only, and N % 8 == 0 (the pack pass writes four product
        columns per output word).

        Measured on the Qwen3-VL vision tower: 102 such Adds reach the final
        graph, 92 below a MatMul (the MLP's 3-deep Gemms and the qkv/proj
        projections, all lowered by lower_gemm_to_matmul). Each was its own
        dispatch and its own graph level.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) not in (2, 3):
                continue
            if any(k != "transB" for k in mm.attributes):
                continue
            od = list(mm.outputs[0].get("shape") or [])
            if not od or not isinstance(od[-1], int) or od[-1] <= 0:
                continue
            n = int(od[-1])
            cs = consumers.get(mm.outputs[0]["name"], [])
            if len(cs) != 1 or cs[0][0].op_type != "Add":
                continue
            add = cs[0][0]
            if len(add.inputs) != 2:
                continue
            other = [i for i in add.inputs if i["name"] != mm.outputs[0]["name"]]
            if len(other) != 1:
                continue
            arr = FusionOptimizer._swiglu_bias_array(dag_model, other[0]["name"])
            if arr is None or arr.shape != (n,):
                continue
            wname = mm.inputs[1]["name"]
            wp = producer.get(wname)
            if wp is not None and wp.op_type == "Transpose":
                wname = wp.inputs[0]["name"]
            if _quantized_weight(dag_model, wname):
                # A quantized fold carries a scale table (int8/fp8 column
                # scale, or a 4-bit group table), so the bias sits ahead of
                # it and every trailing input is preserved after the bias.
                # Only the rank-2 contract exists; the deferred entry does not
                # record the payload's rank, so let the runtime refuse one it
                # cannot serve rather than guess here.
                matches.append({"mm": mm, "add": add, "bias_arr": arr,
                                "float_weight": False})
                continue
            # Float weight: [A, W, bias] on the col_bias pack-pass contract.
            # N % 8 == 0 is the pack pass's four-columns-per-word geometry
            # (the quantized form has the same requirement, enforced on the
            # runtime side); a 16-bit activation because no fp32 route reads
            # that fp32 bias table into its packed half output.
            wshape = list(mm.inputs[1].get("shape") or [])
            if len(wshape) != 2:
                continue
            if (n % 8) != 0:
                continue
            act_dtype = mm.inputs[0].get("dtype")
            if act_dtype not in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                continue
            matches.append({"mm": mm, "add": add, "bias_arr": arr,
                            "float_weight": True})
        if matches:
            nf = sum(1 for m in matches if m["float_weight"])
            print(f"[fuse_col_bias] {len(matches)} MatMul + column bias "
                  f"({nf} float weight, {len(matches) - nf} quantized)")
        return matches

    @staticmethod
    def fold_col_bias(dag_model, match) -> bool:
        mm, add = match["mm"], match["add"]
        if mm.name not in dag_model.nodes or add.name not in dag_model.nodes:
            return False
        bname = mm.name + "_col_bias"
        float_weight = match.get("float_weight", False)
        n = int(match["bias_arr"].shape[0])
        # inputs[2] either way, and always an fp32 [N] table: the pack pass
        # reads it as float and adds it after rounding the product to the
        # activation's width, exactly like a separate Add would. (The epi_bias
        # route would need it pre-packed as half2/bf16x2, but that route is
        # not taken -- see match_col_bias.)
        dag_model.initializers[bname] = numpy_helper.from_array(
            np.ascontiguousarray(match["bias_arr"], dtype=np.float32), bname)
        bias_in = {"name": bname, "shape": [n], "dtype": TensorProto.FLOAT}
        if float_weight:
            # Same col_bias contract as the quantized form; only the absence of
            # a trailing scale table differs.
            fused = Node(
                op_type="MatMul", name=mm.name + "_cb",
                attributes=dict(mm.attributes, col_bias=[1]),
                inputs=mm.inputs[:2] + [bias_in],
                outputs=add.outputs[:])
        else:
            fused = Node(
                op_type="MatMul", name=mm.name + "_cb",
                attributes=dict(mm.attributes, col_bias=[1]),
                inputs=mm.inputs[:2] + [bias_in] + mm.inputs[2:],
                outputs=add.outputs[:])
        del dag_model.nodes[mm.name]
        del dag_model.nodes[add.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_col_scale(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul":
                continue
            if any(k not in ("transB", "col_bias") for k in mm.attributes):
                continue
            cb = mm.attributes.get("col_bias")
            cb = int((cb[0] if isinstance(cb, list) and cb else cb) or 0)
            sidx = 3 if cb else 2
            if len(mm.inputs) != sidx + 1:
                continue
            od = list(mm.outputs[0].get("shape") or [])
            if not od or not isinstance(od[-1], int) or od[-1] <= 0:
                continue
            n = int(od[-1])
            cs = consumers.get(mm.outputs[0]["name"], [])
            if len(cs) != 1 or cs[0][0].op_type != "Mul" or \
                    len(cs[0][0].inputs) != 2:
                continue
            mul = cs[0][0]
            other = [i for i in mul.inputs if i["name"] != mm.outputs[0]["name"]]
            if len(other) != 1:
                continue
            arr = FusionOptimizer._swiglu_bias_array(dag_model, other[0]["name"])
            if arr is None or arr.shape != (n,):
                continue
            wname = mm.inputs[1]["name"]
            wp = producer.get(wname)
            if wp is not None and wp.op_type == "Transpose":
                wname = wp.inputs[0]["name"]
            e = deferred.get(wname)
            if (e is None or e.get("quant") not in _QUANT_FORMATS
                    or e.get("scale") != mm.inputs[sidx]["name"]
                    or e.get("scale") not in dag_model.initializers):
                continue
            matches.append({"mm": mm, "mul": mul, "s": arr, "entry": e,
                            "sidx": sidx, "cb": cb})
        if matches:
            print(f"[fuse_col_scale] {len(matches)} MatMul * column scale")
        return matches

    @staticmethod
    def fold_col_scale(dag_model, match) -> bool:
        mm, mul, s_, e = match["mm"], match["mul"], match["s"], match["entry"]
        if mm.name not in dag_model.nodes or mul.name not in dag_model.nodes:
            return False
        sname = e["scale"]
        orig = np.asarray(numpy_helper.to_array(dag_model.initializers[sname]),
                          dtype=np.float32)
        # The payload writer quantizes with the ORIGINAL table (codes stay
        # what they were); the graph's table becomes scale * s.
        if e.get("scale_values") is None:
            e["scale_values"] = orig.copy()
        new_s = numpy_helper.from_array(
            np.ascontiguousarray(orig * s_[None, :] if orig.ndim == 2
                                 else orig * s_, dtype=np.float32), sname + "_cs")
        dag_model.initializers[sname + "_cs"] = new_s
        inputs = mm.inputs[:]
        inputs[match["sidx"]] = dict(inputs[match["sidx"]], name=sname + "_cs")
        if match["cb"]:
            bname = inputs[2]["name"]
            b = np.asarray(numpy_helper.to_array(dag_model.initializers[bname]),
                           dtype=np.float32)
            dag_model.initializers[bname] = numpy_helper.from_array(
                np.ascontiguousarray(b * s_, dtype=np.float32), bname)
        fused = Node(op_type="MatMul", name=mm.name + "_cs",
                     attributes=dict(mm.attributes), inputs=inputs,
                     outputs=mul.outputs[:])
        del dag_model.nodes[mm.name]
        del dag_model.nodes[mul.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def fold_swiglu_interleaved(dag_model, match) -> bool:
        mm = match["mm"]
        attrs = dict(mm.attributes, swiglu=[1])
        inputs = mm.inputs[:]
        if match.get("bias_add") is not None:
            # fp32 bias: the Metal epilogue and the pack pass read floats.
            bname = mm.name + "_col_bias"
            dag_model.initializers[bname] = numpy_helper.from_array(
                np.ascontiguousarray(match["bias_arr"], dtype=np.float32),
                bname)
            n2 = int(match["bias_arr"].shape[0])
            inputs = inputs[:2] + [{"name": bname, "shape": [n2],
                                    "dtype": TensorProto.FLOAT}] + inputs[2:]
            attrs["col_bias"] = [1]
        fused = Node(
            op_type="MatMul",
            name=mm.name + "_swiglu",
            attributes=attrs,
            inputs=inputs,
            outputs=match["r2"].outputs[:],
        )
        for key in ("mm", "bias_add", "r1", "gate", "up", "sig", "m1", "m2",
                    "r2"):
            n = match.get(key)
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def fold_swiglu_gate_up(dag_model, match) -> bool:
        wg, wu = match["wg"], match["wu"]
        k_dim, n_dim = match["k"], match["n"]
        name = wg + "__swiglu_gu"
        inits = dag_model.initializers
        deferred = getattr(dag_model, "deferred_weights", None)
        tg = inits[wg]
        if deferred is not None and wg in deferred:
            eg, eu = deferred[wg], deferred[wu]
            t = TensorProto()
            t.CopyFrom(tg)
            t.name = name
            del t.dims[:]
            t.dims.extend([2 * n_dim, k_dim] if match.get("trans_b")
                          else [k_dim, 2 * n_dim])
            for kv in t.external_data:
                if kv.key == "length":
                    kv.value = str(2 * int(eg["length"]))
            entry = dict(eg)
            entry["name"] = name
            entry["length"] = 2 * int(eg["length"])
            entry["dims"] = ((2 * n_dim, k_dim) if match.get("trans_b")
                             else (k_dim, 2 * n_dim))
            entry["consumers"] = 1
            entry["interleave"] = {"g": dict(eg), "u": dict(eu),
                                   "k": k_dim, "n": n_dim}
            if match.get("trans_b"):
                entry["interleave"]["rows"] = True
            if match.get("quant") and eg.get("quant") == "nvfp4":
                # One [K, 2N] nvfp4 payload, like the in-memory pass encodes
                # the fp16 fold -- but its scales cannot be interleaved from
                # the two weights' own: the in-memory encode takes ONE global
                # factor over gate and up together, and every e4m3 block byte
                # is relative to it. So the two levels are re-derived from the
                # interleaved matrix itself: one more band-at-a-time sweep of
                # the two sources (InterleavedReader), the same grouped absmax
                # and the same Quantizer._nvfp4_scales -- byte for byte what
                # the in-memory pass computes.
                from .. import quant_payload, weight_stream as _ws
                scale_name = name + "_scale"
                global_name = name + "_scale_global"
                reader = quant_payload.reader_for(
                    entry, name,
                    path_for=lambda e: _ws.source_read_path(
                        e, None, e.get("base_dir") or ""))
                codes_t, global_scale, _deq, dead = quant_payload.nvfp4_tables(
                    reader, False, name)
                del _deq
                groups = codes_t.shape[0]
                for old in (eg["scale"], eu["scale"],
                            eg["scale_global"], eu["scale_global"]):
                    del inits[old]
                inits[scale_name] = helper.make_tensor(
                    scale_name, TensorProto.FLOAT8E4M3FN,
                    [groups, 2 * n_dim], codes_t.reshape(-1).tobytes(),
                    raw=True)
                inits[global_name] = numpy_helper.from_array(
                    np.array([global_scale], dtype=np.float32), global_name)
                entry["scale"] = scale_name
                entry["scale_global"] = global_name
                entry["nvfp4_dead"] = int(dead)
                entry.pop("scale_values", None)
                quant_scale = {"name": scale_name,
                               "shape": [groups, 2 * n_dim]}
                quant_global = {"name": global_name, "shape": [1]}
            elif match.get("quant") and eg.get("quant") in (
                    "kq2", "kq3", "kq4"):
                # kq: the writer re-encodes the interleaved [2N, K] rows
                # (InterleavedReader rows mode) against a table whose rows
                # interleave the same way, four at a time -- every row keeps
                # its own fp16 (scale, min), so the codes are the unfused
                # weights' codes, moved.
                scale_name = name + "_scale"
                sg = numpy_helper.to_array(inits[eg["scale"]])
                su = numpy_helper.to_array(inits[eu["scale"]])
                ng = sg.shape[1]
                sgu = np.concatenate(
                    [sg.reshape(n_dim // 4, 4, ng, 2),
                     su.reshape(n_dim // 4, 4, ng, 2)],
                    axis=1).reshape(2 * n_dim, ng, 2)
                del inits[eg["scale"]]
                del inits[eu["scale"]]
                inits[scale_name] = numpy_helper.from_array(
                    np.ascontiguousarray(sgu, dtype=np.float16), scale_name)
                entry["scale"] = scale_name
                entry.pop("scale_values", None)
                quant_scale = {"name": scale_name,
                               "shape": list(sgu.shape)}
            elif match.get("quant"):
                # The fused weight is encoded as ONE [K, 2N] 4-bit payload,
                # exactly as the in-memory pass encodes the fp16 fold: the
                # writer reads the interleaved bands
                # (quant_payload.InterleavedReader). A group's absmax runs
                # along K, so the interleaved matrix's table is the two
                # tables' columns interleaved the same way -- the same fp32
                # values the in-memory quantizer computes, in the same order.
                scale_name = name + "_scale"
                sg = numpy_helper.to_array(inits[eg["scale"]])
                su = numpy_helper.to_array(inits[eu["scale"]])
                # int8's per-column [N] scale is one row of the same table.
                flat = sg.ndim == 1
                groups = 1 if flat else sg.shape[0]
                sgu = np.concatenate(
                    [sg.reshape(groups, n_dim // 4, 4),
                     su.reshape(groups, n_dim // 4, 4)], axis=2)
                sgu = sgu.reshape((2 * n_dim,) if flat
                                  else (groups, 2 * n_dim))
                scale_init = numpy_helper.from_array(
                    np.ascontiguousarray(sgu, dtype=np.float32),
                    scale_name)
                scale_init.data_type = TensorProto.FLOAT
                del inits[eg["scale"]]
                del inits[eu["scale"]]
                inits[scale_name] = scale_init
                entry["scale"] = scale_name
                entry.pop("scale_values", None)
                quant_scale = {"name": scale_name,
                               "shape": list(sgu.shape)}
            deferred[name] = entry
            deferred.pop(wg, None)
            deferred.pop(wu, None)
        elif match.get("trans_b"):
            # [N, K] each -> [2N, K], rows interleaved four at a time: the
            # transpose of the [K, 2N] column interleave below.
            g = numpy_helper.to_array(tg)
            u = numpy_helper.to_array(inits[wu])
            gu = np.concatenate([g.reshape(n_dim // 4, 4, k_dim),
                                 u.reshape(n_dim // 4, 4, k_dim)], axis=1)
            t = numpy_helper.from_array(
                np.ascontiguousarray(gu.reshape(2 * n_dim, k_dim)), name)
        else:
            g = numpy_helper.to_array(tg)
            u = numpy_helper.to_array(inits[wu])
            gu = np.concatenate([g.reshape(k_dim, n_dim // 4, 4),
                                 u.reshape(k_dim, n_dim // 4, 4)], axis=2)
            t = numpy_helper.from_array(
                np.ascontiguousarray(gu.reshape(k_dim, 2 * n_dim)), name)
        inits[name] = t
        del inits[wg]
        del inits[wu]
        inputs = [match["x"], FusionOptimizer._fold_weight_entry(
            name, FusionOptimizer._input_entry(match["gate"], wg),
            FusionOptimizer._input_entry(match["up"], wu), init=t)]
        if match.get("quant"):
            inputs.append(quant_scale)
            if deferred is not None and \
                    deferred.get(name, {}).get("quant") == "nvfp4":
                inputs.append(quant_global)
        fused = Node(
            op_type="MatMul",
            name=match["gate"].name + "_swiglu",
            attributes=({"swiglu": [1], "transB": 1} if match.get("trans_b")
                        else {"swiglu": [1]}),
            inputs=inputs,
            outputs=match["m2"].outputs[:],
        )
        for key in ("gate", "up", "sigmoid", "m1", "m2"):
            n = match[key]
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_qdq_weight_into_matmul(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)

        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) != 2:
                continue
            # A must be the activation, not a constant: on the A side there is
            # no per-column scale to index, so the byte-weight kernel cannot be
            # used at all.
            if mm.inputs[0]["name"] in dag_model.initializers:
                continue
            b_name = mm.inputs[1]["name"]
            # Optional Cast between the DQ and the MatMul (the injector emits
            # fp32 DQ and casts to fp16 for the fp16 MatMul).
            cast_node = None
            chain_out = b_name
            p = producer.get(b_name)
            if p is not None and p.op_type == "Cast":
                cast_node = p
                chain_out = p.inputs[0]["name"]
            dq_node = producer.get(chain_out)
            if dq_node is None or dq_node.op_type != "DequantizeLinear":
                continue
            if len(dq_node.inputs) < 2:
                continue
            q_name = dq_node.inputs[0]["name"]
            s_name = dq_node.inputs[1]["name"]
            zp_name = dq_node.inputs[2]["name"] if len(dq_node.inputs) > 2 else None
            # Weight-only dequant: a constant quantized payload, a scalar
            # scale, and (optionally) a scalar zero_point. A DQ over an
            # activation tensor has no initializer here and is left alone.
            if q_name not in dag_model.initializers or s_name not in dag_model.initializers:
                continue
            if zp_name is not None and zp_name not in dag_model.initializers:
                continue
            q_t = dag_model.initializers[q_name]
            if q_t.data_type not in (onnx.TensorProto.UINT8, onnx.TensorProto.INT8):
                continue
            if len(q_t.dims) != 2:
                continue
            s_t = dag_model.initializers[s_name]
            # Per-axis / per-tensor scales are not what the injector emits, and
            # the fold's own per-column scale replaces it anyway; refuse
            # anything that is not a scalar so a per-axis model is never
            # silently mis-folded.
            if len(s_t.dims) != 0:
                continue
            # The DQ (and the Cast) must have exactly one consumer, otherwise
            # rewriting them to an int8 weight would corrupt the other readers.
            if len(consumers.get(chain_out, [])) != 1:
                continue
            if cast_node is not None and len(consumers.get(b_name, [])) != 1:
                continue
            matches.append({
                "matmul_node": mm,
                "dq_node": dq_node,
                "cast_node": cast_node,
                "q_name": q_name,
                "s_name": s_name,
                "zp_name": zp_name,
            })
        print(f"Found {len(matches)} DequantizeLinear(weight)->MatMul patterns for potential fusion")
        return matches

    @staticmethod
    def fold_qdq_weight_into_matmul(dag_model, match) -> bool:
        mm = match["matmul_node"]
        dq = match["dq_node"]
        cast_node = match.get("cast_node")

        q = numpy_helper.to_array(dag_model.initializers[match["q_name"]]).astype(np.float32)
        s_arr = np.asarray(numpy_helper.to_array(dag_model.initializers[match["s_name"]])).reshape(-1)
        s = float(s_arr[0]) if s_arr.size else 1.0
        zp = 0.0
        if match["zp_name"] is not None:
            zp_arr = np.asarray(
                numpy_helper.to_array(dag_model.initializers[match["zp_name"]])).reshape(-1)
            if zp_arr.size:
                zp = float(zp_arr[0])

        # Reconstruct the fp32 weight ORT would have fed MatMul, then re-encode
        # it symmetrically per output column. transB says which physical axis
        # carries the output columns: transB=0 stores B as [K, N] (reduce
        # axis 0 -> length N), transB=1 as [N, K] (reduce axis 1 -> length N).
        dec = (q - zp) * s
        trans_b = int(mm.attributes.get("transB", 0) or 0)
        axis = 1 if trans_b else 0
        amax = np.amax(np.abs(dec), axis=axis, keepdims=True)
        scale_kd = np.where(amax == 0, 1.0, amax / 127.0)
        q_i8 = np.clip(np.round(dec / scale_kd), -127, 127).astype(np.int8)
        scale = np.squeeze(scale_kd, axis=axis).astype(np.float32).reshape(-1)

        # The byte payload and the scale keep their original initializer names
        # (the MatMul is about to point at them). The zp initializer is what the
        # fold absorbs, so it goes away.
        int8_init = numpy_helper.from_array(q_i8, match["q_name"])
        int8_init.data_type = onnx.TensorProto.INT8
        dag_model.initializers[match["q_name"]] = int8_init

        scale_init = numpy_helper.from_array(scale, match["s_name"])
        scale_init.data_type = onnx.TensorProto.FLOAT
        dag_model.initializers[match["s_name"]] = scale_init

        if match["zp_name"] is not None:
            dag_model.initializers.pop(match["zp_name"], None)

        new_inputs = [
            mm.inputs[0],
            {"name": match["q_name"], "shape": list(q_i8.shape)},
            {"name": match["s_name"], "shape": list(scale.shape)},
        ]
        fused = Node(
            op_type="MatMul",
            name=mm.name,  # keep MatMul's name (its output tensor stays)
            attributes=dict(mm.attributes),
            inputs=new_inputs,
            outputs=mm.outputs[:],
        )
        del dag_model.nodes[mm.name]
        if cast_node is not None and cast_node.name in dag_model.nodes:
            del dag_model.nodes[cast_node.name]
        if dq.name in dag_model.nodes:
            del dag_model.nodes[dq.name]
        dag_model.nodes[fused.name] = fused
        return True

