"""Norm, rope, reduce and Gemm lowerings.

The "one math op per dispatch" folds: RMSNorm, LayerNorm, RotaryEmbedding, the
reduce unification and the Gemm -> MatMul lowering. The attention family reads
the nodes this one leaves behind.
"""

import numpy as np
import onnx
from onnx import numpy_helper, TensorProto

try:
    from ..dag import Node
    from .fuse_shared import NP_DTYPE as _NP_DTYPE, fuse_trace, fuse_trace_on
except ImportError:  # flat-module layout
    from dag import Node
    from fuse_shared import NP_DTYPE as _NP_DTYPE, fuse_trace, fuse_trace_on

# `FusionOptimizer` is bound into this module's globals by optimizer.py once the
# aggregate class exists (see the bottom of that file). The pass bodies below
# spell shared helpers as `FusionOptimizer.<helper>`, which is a global lookup
# here, so that binding is all they need.

# Element types that store a weight-only quantized payload (see
# weight_stream._PAYLOAD_DTYPES). A Gemm whose B is one of these carries its
# dequant scale after the bias slot instead of a plain C.
_QUANT_WEIGHT_DTYPES = frozenset({
    TensorProto.INT8, TensorProto.UINT8,
    TensorProto.INT4, TensorProto.UINT4,
    TensorProto.FLOAT8E4M3FN, TensorProto.FLOAT8E5M2,
    TensorProto.FLOAT4E2M1,
})

# The `quant` spellings a deferred weight entry records. The kq formats have
# vkop-private dtype codes (not ONNX element types), so a dtype check alone
# cannot see them.
_QUANT_WEIGHT_FORMATS = frozenset({
    "int8", "int4", "fp8e4m3", "fp8e5m2", "nf4", "nvfp4",
    "kq2", "kq3", "kq4",
})


# View ops a weight may sit behind. A deferred weight's bytes stay in its file,
# so a producer like Transpose cannot fold away; quant_payload.finalize still
# appends the scale to the terminal Gemm, whose input 1 is the view's output.
_WEIGHT_VIEW_OPS = frozenset({"Transpose", "Reshape", "Squeeze", "Unsqueeze"})
_WEIGHT_VIEW_HOPS = 8


def _gemm_weight_quantized(dag_model, name) -> bool:
    """True when Gemm's B operand `name` is a quantized weight payload.

    An in-memory quantizer rewrites the initializer's element type, while a
    deferred (streamed) weight's payload dtype can live only on its
    `deferred_weights` entry (the proto tensor may still say FLOAT). Check
    both: the input COUNT cannot tell `[A, B, scale]` from `[A, B, C]`, so
    the bias slot decision below has to know the weight's format first.

    The operand may be a view of the initializer (an unfolded Transpose in
    front of a streamed weight), so follow single-input view producers before
    giving up.
    """
    if not name:
        return False
    deferred = getattr(dag_model, "deferred_weights", {}) or {}
    producers = None
    cur = name
    for _ in range(_WEIGHT_VIEW_HOPS):
        if cur in dag_model.initializers or cur in deferred:
            break
        if producers is None:
            producers = {}
            for n in dag_model.nodes.values():
                if n.op_type in _WEIGHT_VIEW_OPS and len(n.inputs) == 1 \
                        and len(n.outputs) == 1:
                    producers[n.outputs[0]["name"]] = n
        pn = producers.get(cur)
        if pn is None:
            return False
        nxt = pn.inputs[0].get("name")
        if not nxt or nxt == cur:
            return False
        cur = nxt
    init = dag_model.initializers.get(cur)
    if init is not None and getattr(init, "data_type", None) in \
            _QUANT_WEIGHT_DTYPES:
        return True
    entry = deferred.get(cur)
    if isinstance(entry, dict):
        if entry.get("data_type") in _QUANT_WEIGHT_DTYPES:
            return True
        if entry.get("quant") in _QUANT_WEIGHT_FORMATS:
            return True
    return False


class NormFusionPasses:
    @staticmethod
    def match_gemm_to_matmul(dag_model):
        """Lower every ONNX Gemm to MatMul (+ Add for the bias).

        Gemm and MatMul compute the same matrix product; the runtime only has
        high-performance kernels behind MatMul (split-K GEMV, WIDE, coopmat,
        tiled). Gemm's extras -- alpha, beta, transA, fused activation -- are
        unused on every model this converter sees (the GAP+Conv fusion emits
        alpha=1, beta=1, transA=0, transB=0, no activation; no other path
        produces a Gemm). Lowering here routes the image classifier head
        through the same kernels as the LLM MatMuls and lets Gemm's op/shader
        be deleted downstream.

        Supported: alpha==1, beta in {0,1}, transA==0, no activation.
        transB!=0 is carried as a MatMul attribute (the runtime reads B
        transposed, same convention as the Transpose->MatMul fusion). beta==1
        with a bias C becomes MatMul -> Add(C). Anything else is left alone
        (fail-closed) so a future Gemm with a real alpha/activation is not
        silently mis-compiled.
        """
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "Gemm":
                continue
            attrs = node.attributes or {}
            alpha = attrs.get("alpha", 1.0)
            beta = attrs.get("beta", 1.0)
            trans_a = attrs.get("transA", 0)
            activation = attrs.get("activation")
            # A quantized weight's scale rides in the slot right after the
            # bias, or right after B when there is no bias -- so the input
            # COUNT alone cannot say whether input 2 is C or a scale. The
            # runtime keys it off the weight's format (ops/Gemm.hpp:
            # `weight_int8 ? (inputs.size() == 4) : (inputs.size() > 2)`), and
            # this pass has to agree or it turns `[A, B, scale]` into
            # MatMul + Add(scale).
            weight_quantized = False
            if len(node.inputs) > 1:
                weight_quantized = _gemm_weight_quantized(
                    dag_model, node.inputs[1].get("name"))
            if weight_quantized:
                has_bias = len(node.inputs) >= 4
            else:
                has_bias = len(node.inputs) >= 3
            if trans_a != 0 or alpha != 1.0 or activation:
                # Not equivalent to a plain MatMul(+Add); leave for the Gemm
                # runtime op if it ever exists. Print so the gap is visible.
                print(f"  skip Gemm->MatMul for '{node.name}': "
                      f"alpha={alpha}, transA={trans_a}, activation={activation}")
                continue
            if beta == 1.0 and not has_bias:
                # beta defaults to 1 but there is no C to apply it to -- a no-op.
                beta = 0.0
            if beta not in (0.0, 1.0):
                print(f"  skip Gemm->MatMul for '{node.name}': beta={beta}")
                continue
            matches.append({"node": node, "beta": beta,
                            "has_bias": has_bias})
        return matches

    @staticmethod
    def fold_gemm_to_matmul(dag_model, match) -> bool:
        node = match["node"]
        beta = match["beta"]
        has_bias = match["has_bias"]
        trans_b = (node.attributes or {}).get("transB", 0)
        orig_output = node.outputs[0]
        out_name = orig_output["name"]

        # A weight-only quantized Gemm carries its dequant scale as the LAST
        # input: [A, B_int8, C, scale] with a bias, [A, B_int8, scale] without
        # (ops/Gemm.hpp derives which with `weight_int8 ? (size == 4) : (size >
        # 2)`). Lowering rebuilds the node as a MatMul, so the scale has to
        # travel with it -- MatMul's spelling is [A, B, scale]. Dropping it left
        # the weight with no table, which the runtime rejects, and a deferred
        # int4 weight would have been encoded without one.
        #
        # The bias, when present, is consumed by the Add below and must NOT be
        # carried; when absent, input 2 is already the scale and rides along.
        scale = node.inputs[3:] if (has_bias and len(node.inputs) > 3) else (
            node.inputs[2:] if (not has_bias and len(node.inputs) > 2) else [])
        bias = node.inputs[2] if has_bias else None

        if beta == 1.0:
            # MatMul writes a fresh tensor; Add reads it + the bias, writes the
            # Gemm's original output. Keeps every downstream consumer intact.
            mm_out_name = f"{out_name}_mm"
            mm_out = {"name": mm_out_name,
                      "shape": list(orig_output.get("shape", [])),
                      "dtype": orig_output.get("dtype"),
                      "value_dynamic": orig_output.get("value_dynamic", False)}
            mm_node = Node(
                op_type="MatMul",
                name=f"{node.name}_mm",
                attributes={"transB": trans_b} if trans_b else {},
                inputs=[node.inputs[0], node.inputs[1]] + list(scale),
                outputs=[mm_out],
            )
            # The Add's first operand references the MatMul's output. Node input
            # dicts are {name, shape, dtype, value_dynamic} everywhere else (the
            # parser builds them that way, and writes an explicit "shape": [] for
            # a tensor it cannot resolve), so mirror mm_out rather than passing a
            # bare {"name": ...}: that ref saved an empty ShapeRef, and
            # dag.build_shape_vec then raised KeyError('shape') *at save time* --
            # after the whole 4-minute conversion, with no .vkopbin written.
            mm_in = {"name": mm_out_name,
                     "shape": list(mm_out["shape"]),
                     "dtype": mm_out["dtype"],
                     "value_dynamic": mm_out["value_dynamic"]}
            add_node = Node(
                op_type="Add",
                name=f"{node.name}_bias",
                attributes={},
                inputs=[mm_in, bias],
                outputs=[orig_output],
            )
            dag_model.nodes[mm_node.name] = mm_node
            dag_model.nodes[add_node.name] = add_node
            del dag_model.nodes[node.name]
            print(f"Lowered Gemm '{node.name}' -> MatMul + Add(bias)")
        else:
            mm_node = Node(
                op_type="MatMul",
                name=node.name,
                attributes={"transB": trans_b} if trans_b else {},
                inputs=[node.inputs[0], node.inputs[1]] + list(scale),
                outputs=[orig_output],
            )
            dag_model.nodes[node.name] = mm_node
            print(f"Lowered Gemm '{node.name}' -> MatMul")
        return True

    @staticmethod
    def match_reduce_ops(dag_model):
        """Match all reduceXX operators for unification."""
        matches = []

        reduce_ops_map = {
            "ReduceSum": "sum",
            "ReduceMean": "mean",
            "ReduceMax": "max",
            "ReduceMin": "min",
            "ReduceProd": "prod",
            "ReduceSumSquare": "sum_square",
            "ReduceL1": "l1_norm",
            "ReduceL2": "l2_norm",
            "ReduceLogSum": "log_sum",
            "ReduceLogSumExp": "log_sum_exp",
        }

        for node in dag_model.nodes.values():
            op_type = node.op_type

            if op_type not in reduce_ops_map:
                continue

            axes = []
            noop_with_empty_axes = node.attributes.get("noop_with_empty_axes", 0)

            if "axes" in node.attributes:
                axes = node.attributes["axes"]
            else:
                if len(node.inputs) > 1:
                    axes_input_name = node.inputs[1]["name"]
                    if axes_input_name in dag_model.initializers:
                        axes_tensor = dag_model.initializers[axes_input_name]
                        axes_array = numpy_helper.to_array(axes_tensor)
                        axes = (
                            axes_array.tolist()
                            if hasattr(axes_array, "tolist")
                            else list(axes_array)
                        )

            if len(axes) == 0:
                if noop_with_empty_axes == 1:
                    continue
                elif noop_with_empty_axes == 0:
                    input_shape = node.inputs[0]["shape"]
                    axes = list(range(len(input_shape)))

            input_shape = node.inputs[0]["shape"]
            normalized_axes = []
            for ax in axes:
                if ax < 0:
                    normalized_axes.append(len(input_shape) + ax)
                else:
                    normalized_axes.append(ax)

            matches.append(
                {
                    "node": node,
                    "reduce_op": reduce_ops_map[op_type],
                    "normalized_axes": normalized_axes,
                }
            )

        return matches

    @staticmethod
    def fold_reduce_ops(dag_model, match) -> bool:
        """Fold matched reduce operator into unified Reduce node."""
        node = match["node"]
        reduce_op = match["reduce_op"]
        normalized_axes = match["normalized_axes"]

        reduce_attributes = {
            "reduce_op": reduce_op,
            "axes": normalized_axes,
            "keepdims": node.attributes.get("keepdims", 1),
        }

        reduce_inputs = [node.inputs[0]]

        reduce_node = Node(
            op_type="Reduce",
            name=node.name,
            attributes=reduce_attributes,
            inputs=reduce_inputs,
            outputs=node.outputs[:],
        )

        del dag_model.nodes[node.name]
        dag_model.nodes[reduce_node.name] = reduce_node

        print(f"Unified {node.op_type} '{node.name}' into Reduce node")
        return True

    @staticmethod
    def match_isnan_where_softmax(dag_model):
        """
        Match pattern where IsNaN + Where is used to create a mask for Softmax.

        The pattern to match:
            softmax
            |     |
        IsNaN     |
            |     |
            Where
            |
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        # 遍历所有Softmax节点
        for softmax_node in dag_model.nodes.values():
            if softmax_node.op_type != "Softmax":
                continue

            # 检查Softmax的输出是否同时连接到IsNaN和Where节点
            softmax_output_name = softmax_node.outputs[0]["name"]
            
            # 获取使用这个输出的所有消费者节点
            softmax_consumers = consumers.get(softmax_output_name, [])
            
            # 分离IsNaN和Where节点
            isnan_node = None
            where_node = None
            
            for consumer_node, _ in softmax_consumers:
                if consumer_node.op_type == "IsNaN":
                    isnan_node = consumer_node
                elif consumer_node.op_type == "Where":
                    where_node = consumer_node
            
            # 如果同时找到了IsNaN和Where节点
            if isnan_node and where_node:
                # 检查IsNaN的输出是否也连接到Where节点
                isnan_output_name = isnan_node.outputs[0]["name"]
                isnan_consumers = consumers.get(isnan_output_name, [])
                
                # 检查Where节点是否消费了IsNaN的输出
                isnan_output_used_by_where = any(
                    consumer_node == where_node for consumer_node, _ in isnan_consumers
                )
                
                if not isnan_output_used_by_where:
                    continue
                    
                # 验证Where节点有三个输入：condition, X, Y
                if len(where_node.inputs) == 3:
                    # 找到三个输入：条件、X值、Y值
                    condition_input = None
                    x_input = None
                    y_input = None

                    for i, inp in enumerate(where_node.inputs):
                        if inp["name"] == isnan_output_name:  # IsNaN的输出
                            condition_input = inp
                        elif inp["name"] == softmax_output_name:  # Softmax的输出
                            if x_input is None:
                                x_input = inp
                            else:
                                y_input = inp
                        else:  # 其他输入（通常是常量）
                            if x_input is None:
                                x_input = inp
                            elif y_input is None:
                                y_input = inp

                    # 确保找到了所有输入
                    if condition_input and x_input and y_input:
                        matches.append(
                            {
                                "softmax_node": softmax_node,
                                "isnan_node": isnan_node,
                                "where_node": where_node,
                                "condition_input": condition_input,
                                "x_input": x_input,
                                "y_input": y_input,
                            }
                        )
        return matches

    @staticmethod
    def fold_isnan_where_softmax(dag_model, match) -> bool:
        """
        Fold the IsNaN + Where pattern after Softmax into a modified Softmax operator.
        """
        softmax_node = match["softmax_node"]
        isnan_node = match["isnan_node"]
        where_node = match["where_node"]

        # 检查Where的Y输入是否是常量（通常是0）
        y_input = match["y_input"]
        replacement_value = 0.0

        if y_input["name"] in dag_model.initializers:
            # 如果Y输入是初始化器（常量），获取其值
            initializer = dag_model.initializers[y_input["name"]]
            tensor_array = numpy_helper.to_array(initializer)
            replacement_value = tensor_array.item() if tensor_array.size == 1 else 0.0

        # 获取Softmax的属性
        softmax_attrs = dict(softmax_node.attributes)
        softmax_attrs["nan_optimization"] = True
        softmax_attrs["nan_replacement_value"] = float(replacement_value)

        # 创建融合后的Softmax节点
        fused_softmax_node = Node(
            op_type="Softmax",
            name=f"{softmax_node.name}_nan_handled",
            attributes=softmax_attrs,
            inputs=softmax_node.inputs[:],  # 使用原始Softmax的输入
            outputs=where_node.outputs[:],  # 输出使用Where的输出
        )

        # 删除旧的节点
        nodes_to_delete = [isnan_node, where_node]
        for node in nodes_to_delete:
            if node.name in dag_model.nodes:
                del dag_model.nodes[node.name]

        # 替换Softmax节点
        if softmax_node.name in dag_model.nodes:
            del dag_model.nodes[softmax_node.name]

        # 添加融合后的节点
        dag_model.nodes[fused_softmax_node.name] = fused_softmax_node

        print(
            f"Fused Softmax + IsNaN + Where pattern into enhanced Softmax: {fused_softmax_node.name}"
        )
        return True

    @staticmethod
    def match_rotary_embedding(dag_model):
        """Match the decomposed HF apply_rotary_pos_emb per-layer subgraph:

            X (Q/K, 4D [B,heads,seq,head_dim])
           / \\
         Slice  Slice_1          (first_half / second_half, axis=-1)
           |       |
           |      Neg
           |       |
           ---Concat---             (rotate_half = Concat(Neg(Slice_1), Slice))
               |
         Mul(cos)  Mul_1(sin)       (cos/sin from /rotary_emb/*, pre-broadcast)
               \\    /
                Add                 (q_rot = X*cos + rotate_half(X)*sin)
                 |
                 Y

        Bottom-up from each Add whose two inputs are both Mul outputs. cos/sin
        may pass through a Cast (fp16<->fp32); we follow a single Cast hop to
        find the rotary cos/sin tensor (the shared /Unsqueeze_6 / /Unsqueeze_7
        broadcast output), which becomes the fused node's cos/sin input.
        """
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n

        def _other_input(node, exclude_name):
            for inp in node.inputs:
                if inp["name"] != exclude_name:
                    return inp
            return None

        def _follow_cast(tdict):
            """If tdict is produced by a Cast, return the Cast's input dict;
            otherwise return tdict unchanged. (cos/sin sometimes Cast hop.)"""
            pn = producer.get(tdict["name"])
            if pn is not None and pn.op_type == "Cast" and len(pn.inputs) >= 1:
                return pn.inputs[0]
            return tdict

        matches = []
        for add_node in list(dag_model.nodes.values()):
            if add_node.op_type != "Add" or len(add_node.inputs) != 2:
                continue
            mul_a = producer.get(add_node.inputs[0]["name"])
            mul_b = producer.get(add_node.inputs[1]["name"])
            if (mul_a is None or mul_b is None or
                    mul_a.op_type != "Mul" or mul_b.op_type != "Mul"):
                continue
            # One Mul is X*cos, the other is rotate_half(X)*sin. The rotate_half
            # Mul's non-cos input is a Concat; the X*cos Mul's non-cos input is
            # X directly.
            def _classify(mul):
                # Returns (x_input, cos_sin_input, is_rotate_half) or None.
                ia = mul.inputs[0]
                ib = mul.inputs[1]
                pa = producer.get(ia["name"])
                # rotate_half branch: one input produced by Concat.
                if pa is not None and pa.op_type == "Concat":
                    return ib, ia, True   # other is sin, this is rotate_half
                pb = producer.get(ib["name"])
                if pb is not None and pb.op_type == "Concat":
                    return ia, ib, True
                # X*cos branch: neither input is a Concat (X + cos).
                return None, None, False
            ca = _classify(mul_a)
            cb = _classify(mul_b)
            if ca[2] and not cb[2]:
                rot_mul, x_mul = mul_a, mul_b
                rot_other = ca[1]      # the sin input (Concat) for rot_mul
            elif cb[2] and not ca[2]:
                rot_mul, x_mul = mul_b, mul_a
                rot_other = cb[1]
            else:
                continue  # need exactly one rotate_half Mul

            # rotate_half Concat: Concat(Neg(Slice_1), Slice)
            concat_node = producer.get(rot_other["name"])
            if (concat_node is None or concat_node.op_type != "Concat" or
                    len(concat_node.inputs) != 2):
                continue
            in0 = concat_node.inputs[0]
            in1 = concat_node.inputs[1]
            neg_node = producer.get(in0["name"])
            slice_first = in1
            if neg_node is None or neg_node.op_type != "Neg":
                # try the other ordering
                neg_node = producer.get(in1["name"])
                slice_first = in0
                if neg_node is None or neg_node.op_type != "Neg":
                    continue
            # Neg's input is Slice_1 (second half).
            slice_1_node = producer.get(neg_node.inputs[0]["name"])
            if slice_1_node is None or slice_1_node.op_type != "Slice":
                continue
            # slice_first must be a Slice on the same X.
            slice_node = producer.get(slice_first["name"])
            if slice_node is None or slice_node.op_type != "Slice":
                continue
            # Both slices share the same data input X.
            if slice_node.inputs[0]["name"] != slice_1_node.inputs[0]["name"]:
                continue
            x_name = slice_node.inputs[0]["name"]
            # x_mul's X input must equal x_name; the other input is cos.
            x_in_xmul = None
            cos_in = None
            for inp in x_mul.inputs:
                if inp["name"] == x_name:
                    x_in_xmul = inp
                else:
                    cos_in = inp
            if x_in_xmul is None or cos_in is None:
                continue
            # rot_mul's sin input is the non-Concat input.
            sin_in = _other_input(rot_mul, rot_other["name"])
            if sin_in is None:
                continue
            # Follow a Cast hop on cos/sin to reach the rotary broadcast tensor.
            cos_in = _follow_cast(cos_in)
            sin_in = _follow_cast(sin_in)

            matches.append({
                "x_name": x_name,
                "x_input": slice_node.inputs[0],  # X tensor dict
                "cos_input": cos_in,
                "sin_input": sin_in,
                "add_node": add_node,
                "mul_cos": x_mul,
                "mul_sin": rot_mul,
                "concat_node": concat_node,
                "neg_node": neg_node,
                "slice_node": slice_node,
                "slice_1_node": slice_1_node,
            })
        print(f"Found {len(matches)} rotary-embedding patterns for potential fusion")
        return matches

    @staticmethod
    def match_split_rope(dag_model):
        """Concat([a*c - b*s, b*c + a*s, rest], axis=-1) where a, b, rest are
        Slices X[..., :R], X[..., R:2R], X[..., 2R:] and c/s are [.., R]
        tables shared by both products. Rank-3 seq-major X ([S, H, D]) only:
        RotaryEmbedding's seq_major form, cos/sin [S, 1, 2R] after the fold."""
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        P = lambda t: producer.get(t["name"])

        def mul_parts(node):
            if node is None or node.op_type != "Mul" or len(node.inputs) != 2:
                return None
            return node.inputs[0]["name"], node.inputs[1]["name"]

        def single(name, node):
            cs = consumers.get(name, [])
            return len(cs) == 1 and cs[0][0] is node

        matches = []
        for cat in list(dag_model.nodes.values()):
            if cat.op_type != "Concat" or len(cat.inputs) != 3:
                continue
            if int(cat.attributes.get("axis", 0)) not in (-1, 2):
                continue
            sub, add, rest = P(cat.inputs[0]), P(cat.inputs[1]), P(cat.inputs[2])
            if (sub is None or sub.op_type != "Sub" or add is None
                    or add.op_type != "Add" or rest is None
                    or rest.op_type != "Slice"):
                continue
            m1, m2 = P(sub.inputs[0]), P(sub.inputs[1])
            m3, m4 = P(add.inputs[0]), P(add.inputs[1])
            parts = [mul_parts(m) for m in (m1, m2, m3, m4)]
            if any(p is None for p in parts):
                continue
            # m1 = a*c, m2 = b*s, m3 = b*c, m4 = a*s (operands in any order)
            sl = {}
            tab = {}
            ok = True
            for m, (x0, x1) in zip(("ac", "bs", "bc", "as"), parts):
                p0 = producer.get(x0)
                if p0 is not None and p0.op_type == "Slice":
                    sname, tname = x0, x1
                else:
                    sname, tname = x1, x0
                if sl.setdefault(m[0], sname) != sname or \
                        tab.setdefault(m[1], tname) != tname:
                    ok = False
                    break
            if not ok or len(sl) != 2 or len(tab) != 2 or tab["c"] == tab["s"]:
                continue
            sa, sb = producer.get(sl["a"]), producer.get(sl["b"])
            if sa is None or sb is None or sa.op_type != "Slice" or \
                    sb.op_type != "Slice":
                continue
            x = sa.inputs[0]
            if sb.inputs[0]["name"] != x["name"] or \
                    rest.inputs[0]["name"] != x["name"]:
                continue
            xs = list(x.get("shape") or [])
            if len(xs) != 3 or not isinstance(xs[-1], int):
                continue
            D = xs[-1]
            got = []
            for s_ in (sa, sb, rest):
                v = FusionOptimizer._const_scalar_ints(dag_model, producer, s_,
                                                       [1, 2, 3])
                st = (FusionOptimizer._const_scalar_ints(
                    dag_model, producer, s_, [4])
                      if len(s_.inputs) > 4 and s_.inputs[4]["name"] else [1])
                if v is None or st is None or st[0] != 1 or \
                        v[2] not in (-1, 2):
                    got = None
                    break
                got.append((v[0], min(v[1], D)))
            if not got:
                continue
            (a0, a1), (b0, b1), (r0, r1) = got
            R = a1
            if not (a0 == 0 and b0 == R and b1 == 2 * R and r0 == 2 * R
                    and r1 == D and 0 < 2 * R <= D):
                continue
            # every intermediate read once (Slices: a and b twice, by design)
            inner = [m1, m2, m3, m4, sub, add]
            if not all(single(n.outputs[0]["name"], c) for n, c in
                       ((m1, sub), (m2, sub), (m3, add), (m4, add),
                        (sub, cat), (add, cat))):
                continue
            if not single(rest.outputs[0]["name"], cat):
                continue
            if len(consumers.get(sa.outputs[0]["name"], [])) != 2 or \
                    len(consumers.get(sb.outputs[0]["name"], [])) != 2:
                continue
            ct = next(i for i in m1.inputs if i["name"] == tab["c"])
            st_ = next(i for i in m2.inputs if i["name"] == tab["s"])
            cs = list(ct.get("shape") or [])
            if not cs or cs[-1] != R:
                continue
            matches.append({"cat": cat, "x": x, "cos": ct, "sin": st_,
                            "R": R,
                            "dead": inner + [sa, sb, rest]})
        if matches:
            print(f"[fuse_split_rope] {len(matches)} split-half partial RoPE")
        return matches

    @staticmethod
    def fold_split_rope(dag_model, match) -> bool:
        if any(n.name not in dag_model.nodes for n in match["dead"]) or \
                match["cat"].name not in dag_model.nodes:
            return False
        R = match["R"]
        tabs = []
        for key in ("cos", "sin"):
            t = match[key]
            dname = f"{t['name']}__rope2x"
            if not any(o["name"] == dname for n in dag_model.nodes.values()
                       for o in n.outputs):
                shape = list(t.get("shape") or [])
                shape2 = shape[:-1] + [2 * R]
                dag_model.nodes[f"Concat_{dname}"] = Node(
                    op_type="Concat", name=f"Concat_{dname}",
                    attributes={"axis": -1}, inputs=[dict(t), dict(t)],
                    outputs=[{"name": dname, "shape": shape2,
                              "dtype": t.get("dtype"),
                              "value_dynamic": t.get("value_dynamic", False)}])
            tabs.append({"name": dname,
                         "shape": list(t.get("shape") or [])[:-1] + [2 * R],
                         "dtype": t.get("dtype"),
                         "value_dynamic": t.get("value_dynamic", False)})
        cat = match["cat"]
        fused = Node(op_type="RotaryEmbedding",
                     name=f"RotaryEmbedding_split_{cat.name}", attributes={},
                     inputs=[dict(match["x"])] + tabs,
                     outputs=cat.outputs[:])
        for n in match["dead"] + [cat]:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        dag_model.build_dependencies()
        return True

    @staticmethod
    def fold_rotary_embedding(dag_model, match) -> bool:
        """Fold the 7-node rotate_half subgraph into one RotaryEmbedding node.

        New node: RotaryEmbedding(X, cos, sin) -> Add's output. cos/sin are the
        pre-broadcast [B,1,S,head_dim] tensors (shared across layers, NOT
        deleted). Only the per-layer apply nodes (Slice, Slice_1, Neg, Concat,
        Mul(cos), Mul_1(sin), Add) are removed.
        """
        add_node = match["add_node"]
        x_input = match["x_input"]
        cos_input = match["cos_input"]
        sin_input = match["sin_input"]

        fused = Node(
            op_type="RotaryEmbedding",
            name=f"RotaryEmbedding_fused_{add_node.name}",
            attributes={},
            inputs=[x_input, cos_input, sin_input],
            outputs=add_node.outputs[:],  # reuse the Add's output tensor
        )

        nodes_to_delete = [
            match["slice_node"], match["slice_1_node"], match["neg_node"],
            match["concat_node"], match["mul_cos"], match["mul_sin"],
            match["add_node"],
        ]
        for n in nodes_to_delete:
            if n and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]

        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_rms_norm(dag_model):
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers.setdefault(i["name"], []).append(n)

        def _single_consumer(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def _resolve_eps(eps_input):
            """eps is a scalar Constant (folded to initializer) or Constant
            node with a value/value_float attr. Return a python float or None.
            The dag_model stores Constant `value` attrs as ndarrays (converter
            applies numpy_helper.to_array at load), while initializers remain
            TensorProtos — handle both."""
            def _to_float(v):
                try:
                    import numpy as np
                    if isinstance(v, np.ndarray):
                        return float(v.reshape(-1)[0])
                except Exception:
                    pass
                try:
                    from onnx import numpy_helper
                    return float(numpy_helper.to_array(v).reshape(-1)[0])
                except Exception:
                    return None

            name = eps_input["name"]
            # initializer (ConstantFolder folds Constants into initializers).
            init = dag_model.initializers.get(name)
            if init is not None:
                f = _to_float(init)
                if f is not None:
                    return f
            # Constant node (value or value_float attr).
            cn = producer.get(name)
            if cn is not None and cn.op_type == "Constant":
                v = cn.attributes.get("value")
                if v is not None:
                    f = _to_float(v)
                    if f is not None:
                        return f
                if "value_float" in cn.attributes:
                    return float(cn.attributes["value_float"])
            return None

        matches = []
        # One line per reduction arm, so a real conversion can say WHY its
        # norms did not fuse. Off by default (it allocates a Counter per call
        # and the matcher runs once per optimization round). Enable with
        # VKOP_FUSE_TRACE=1 (or the older VKOP_RMSNORM_DEBUG).
        _dbg = fuse_trace_on("fuse_rms_norm")
        _why = {}
        def _miss(reason, node=None):
            if _dbg:
                _why[reason] = _why.get(reason, 0) + 1
                if _why[reason] == 1 and node is not None:
                    fuse_trace("fuse_rms_norm",
                               f"first '{reason}': {node.name}")
            return None
        for rm_node in list(dag_model.nodes.values()):
            if rm_node.op_type != "ReduceMean":
                continue
            pow_node = producer.get(rm_node.inputs[0]["name"])
            if pow_node is None or pow_node.op_type != "Pow":
                if _dbg:
                    _miss(f"pow is {pow_node.op_type if pow_node else None}")
                continue
            cast0 = producer.get(pow_node.inputs[0]["name"])
            if cast0 is None:
                # No producer at all: `Pow` reads a graph input or a constant,
                # which is not a norm of an activation. Keep the old refusal.
                continue
            # The fp32-promotion Cast is OPTIONAL. It is only how the export
            # spells `x.float() ** 2`; an optimizer pass that proves it a
            # no-op (onnxoptimizer's eliminate_nop_cast does exactly that once
            # the residual Add feeding it is fp32) leaves `Pow` reading the
            # activation through a Reshape/Add/Gather instead. Requiring the
            # Cast by shape silently dropped EVERY norm in the graph --
            # measured on the MiniMax-H3 DiT (bf16): 210 of 210, at 268 ms per
            # denoising step, while the same model's fp16 text tower kept all
            # 200 of its fusions. So: a Cast here means x is its input, and
            # anything else means x is `Pow`'s input itself.
            if cast0.op_type != "Cast":
                cast0 = None
            # x is the activation the norm scales: the promotion Cast's input
            # when that Cast survived, else whatever `Pow` reads directly.
            x_input = (cast0.inputs[0] if cast0 is not None
                       else pow_node.inputs[0])
            # ... and the tensor the inverse-RMS multiply sees is the Cast's
            # OUTPUT when there is one (the promotion happens before the
            # multiply), else that same direct input.
            mul1_x = (cast0.outputs[0]["name"] if cast0 is not None
                      else pow_node.inputs[0]["name"])
            # Walk the forward chain. The head is fixed --
            #     ReduceMean -> Add(eps) -> Sqrt -> Div(1/x) -> Mul(x * inv)
            # -- and so is the tail's weight multiply, but BOTH Casts in the
            # export's spelling are optional:
            #
            #   Cast(x -> fp32) Pow ReduceMean Add Sqrt Div Mul[1]
            #   [Cast(narrow to act width)] Mul[2](weight)
            #
            # `Mul1` produces fp32 (or whatever width the promotion made it).
            # The narrowing Cast back to the activation width is what Mul2
            # consumes. Which of the two Casts survive is up to the exporter's
            # and the optimizer's dtype inference, and requiring either one by
            # shape silently drops norms: on the MiniMax-H3 DiT (bf16) every
            # one of its 210 norms inferred Mul1's output as bf16 already, the
            # narrowing Cast folded away, and the chain walk broke exactly
            # there ("chain broke at Cast (got Mul)"), while the same model's
            # fp16 text tower kept all 200. So the walk takes the fixed
            # skeleton and treats a Cast as an optional narrowing step.
            chain = []
            cur = rm_node
            broken = None
            for op_type in ["Add", "Sqrt", "Div", "Mul"]:
                nxt = _single_consumer(cur.outputs[0]["name"])
                if nxt is None or nxt.op_type != op_type:
                    broken = (f"{op_type} (got "
                              f"{nxt.op_type if nxt is not None else 'none'})")
                    break
                chain.append(nxt)
                cur = nxt
            if broken is not None:
                if _dbg:
                    _miss(f"chain broke at {broken}", rm_node)
                continue
            add_node, sqrt_node, div_node, mul1_node = chain

            # Optional narrowing Cast, then the weight multiply.
            nxt = _single_consumer(mul1_node.outputs[0]["name"])
            cast1_node = None
            if nxt is not None and nxt.op_type == "Cast":
                cast1_node = nxt
                nxt = _single_consumer(cast1_node.outputs[0]["name"])
            mul2_node = nxt if (nxt is not None and nxt.op_type == "Mul") \
                else None
            # Weightless (q/k norm, `rms(x, None)`): the chain ends at the
            # narrowing Cast and the fused node gets a ones weight of the
            # normalized axis. A `Mul1` with no consumer at all is NOT that --
            # its result is dead, and fusing it would resurrect the norm.
            weightless = cast1_node is not None and mul2_node is None
            if mul2_node is None and not weightless:
                if _dbg:
                    _miss(f"tail is {nxt.op_type if nxt is not None else 'none'}"
                          f" after mul1", rm_node)
                continue

            # eps: Add's non-ReduceMean input.
            eps_val = None
            for inp in add_node.inputs:
                if inp["name"] == rm_node.outputs[0]["name"]:
                    continue
                eps_val = _resolve_eps(inp)
                if eps_val is not None:
                    break
            if eps_val is None:
                if _dbg:
                    _miss("eps unresolved", rm_node)
                continue

            # Div must be 1/sqrt (numerator is a scalar Constant, denom is Sqrt).
            # Mul1 must multiply x (the norm's input, through the promotion Cast
            # when there is one) by Div (inv_rms): one input is x's output, the
            # other is Div's output.
            cast0_out = mul1_x
            div_out = div_node.outputs[0]["name"]
            mul1_ins = {i["name"] for i in mul1_node.inputs}
            if cast0_out not in mul1_ins or div_out not in mul1_ins:
                if _dbg:
                    _miss(f"mul1 missing x({mul1_x in mul1_ins}) "
                          f"or div({div_out in mul1_ins})", rm_node)
                continue

            # Mul2 (final): one input is the normalized x (through the
            # narrowing Cast when it survived), the other is the weight. A
            # weightless norm has no Mul2 at all -- its result is the cast
            # output, or Mul1's when even the Cast folded away.
            norm_out = (cast1_node.outputs[0]["name"] if cast1_node is not None
                        else mul1_node.outputs[0]["name"])
            weight_input = None
            ones_dim = None
            if mul2_node is not None:
                for inp in mul2_node.inputs:
                    if inp["name"] != norm_out:
                        weight_input = inp
                        break
                if weight_input is None:
                    if _dbg:
                        _miss("mul2 has no weight input", rm_node)
                    continue
            elif not weightless:
                # A Mul1 that feeds something else entirely: not a norm.
                if _dbg:
                    _miss("mul1 does not end the norm", rm_node)
                continue

            # x_input is the activation the norm scales (assigned above, next
            # to the optional-Cast handling).

            # axis from ReduceMean.axes (default [-1]).
            axis = -1
            axes_attr = rm_node.attributes.get("axes")
            if isinstance(axes_attr, list) and len(axes_attr) == 1:
                axis = int(axes_attr[0])
            if weightless:
                xs = list(x_input.get("shape") or [])
                if (not xs or axis not in (-1, len(xs) - 1)
                        or not isinstance(xs[-1], int) or xs[-1] <= 0
                        or rm_node.attributes.get("keepdims", 1) in (0, [0])):
                    if _dbg:
                        _miss(f"weightless shape axis={axis} xs={xs} "
                              f"keepdims={rm_node.attributes.get('keepdims', 1)}",
                              rm_node)
                    continue
                ones_dim = int(xs[-1])

            matches.append({
                "x_input": x_input,
                "weight_input": weight_input,
                "ones_dim": ones_dim,
                "eps_val": eps_val,
                "axis": axis,
                "mul2_node": mul2_node if mul2_node is not None else (
                    cast1_node if cast1_node is not None else mul1_node),
                "nodes_to_delete": [
                    cast0, pow_node, rm_node, add_node, sqrt_node,
                    div_node, mul1_node, cast1_node, mul2_node,
                ],
            })
        if _dbg and _why:
            fuse_trace("fuse_rms_norm", f"missed: {_why}")
        print(f"Found {len(matches)} RMSNorm patterns for potential fusion")
        return matches

    @staticmethod
    def fold_rms_norm(dag_model, match) -> bool:
        """Emit RMSNorm(x, weight) -> Mul2's output. Delete the 9 source nodes."""
        mul2_node = match["mul2_node"]
        weight_input = match["weight_input"]
        if weight_input is None:
            d = match["ones_dim"]
            wname = f"rmsnorm_ones_{d}"
            if wname not in dag_model.initializers:
                dag_model.initializers[wname] = numpy_helper.from_array(
                    np.ones(d, dtype=np.float32), wname)
            weight_input = {"name": wname, "shape": [d],
                            "dtype": TensorProto.FLOAT}
        fused = Node(
            op_type="RMSNorm",
            name=f"RMSNorm_fused_{mul2_node.name}",
            attributes={"eps": match["eps_val"], "axis": match["axis"]},
            inputs=[match["x_input"], weight_input],
            outputs=mul2_node.outputs[:],  # reuse the final Mul's output tensor
        )
        for n in match["nodes_to_delete"]:
            if n and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- AdaLN modulation into RMSNorm (DiT blocks) ----
    # Folds
    #     y = RMSNorm(x, w)
    #     out = y * (1 + scale[row]) + shift[row]
    # where scale / shift are `Gather(axis=0)(Slice(last axis)(table, s, e),
    # idx)` rows of a modulation table, and (for the residual path)
    #     r = gate[row] * sublayer_out
    #     s = x + r ; y = RMSNorm(s, w)
    # into ONE RMSNorm with adaln=1 (and gate=1). ops/RMSNorm.hpp reads the
    # table rows by index itself, so the [S, H] scale/shift/gate tensors are
    # never materialized. MiniMax-H3: 112 RMSNorms (50 blocks x 2 + norm_out +
    # refiner), each saving 2-3 gathers of 816 MB and a FusedElemwise/Mul over
    # them. Runs after fuse_elemwise_chain (60, POST_ELEMWISE tier) so the
    # modulate chain is one FusedElemwise.

    _ADALN_DTYPE_BY_NAME = {
        "float32": TensorProto.FLOAT, "float16": TensorProto.FLOAT16,
        "bfloat16": TensorProto.BFLOAT16, "float64": TensorProto.DOUBLE,
        "int64": TensorProto.INT64, "int32": TensorProto.INT32,
    }

    @staticmethod
    def _adaln_elem_type(dtype):
        if isinstance(dtype, int):
            return dtype
        if isinstance(dtype, str):
            return FusionOptimizer._ADALN_DTYPE_BY_NAME.get(dtype)
        return None

    @staticmethod
    def _adaln_fe_program(fe, y_name):
        """(scale_name, shift_name) when `fe` computes y * (1 + scale) + shift.

        Evaluates the register program symbolically: three ops, ADD with the
        scalar 1.0, MUL with the RMSNorm output, ADD with the shift leaf. Both
        operand orders are accepted.
        """
        ops = fe.attributes.get("ops")
        scalars = fe.attributes.get("scalars")
        if not ops or len(ops) != 12 or not scalars or len(scalars) != 1:
            return None
        try:
            if float(scalars[0]) != 1.0:
                return None
        except (TypeError, ValueError):
            return None
        names = [e.get("name") for e in fe.inputs]
        if len(names) != 4 or y_name not in names:
            return None
        y_idx = names.index(y_name)
        regs = {k: ("in", k) for k in range(len(names))}

        def operand(code):
            try:
                c = int(code)
            except (TypeError, ValueError):
                return None
            if c >= 100:
                return ("scalar", c - 100)
            return regs.get(c)

        try:
            words = [tuple(int(v) for v in ops[i:i + 4])
                     for i in range(0, 12, 4)]
        except (TypeError, ValueError):
            return None
        op, dst, a, b = words[0]
        ta, tb = operand(a), operand(b)
        if op != 1 or ta is None or tb is None:
            return None
        if not ((ta[0] == "scalar" and tb[0] == "in") or
                (tb[0] == "scalar" and ta[0] == "in")):
            return None
        if (ta[0] == "scalar" and ta[1] != 0) or \
                (tb[0] == "scalar" and tb[1] != 0):
            return None
        one_plus = ("add", ta, tb)
        regs[dst] = one_plus
        op, dst2, a, b = words[1]
        ta, tb = operand(a), operand(b)
        if op != 3 or ta is None or tb is None:
            return None
        if ta == one_plus and tb == ("in", y_idx):
            pass
        elif tb == one_plus and ta == ("in", y_idx):
            pass
        else:
            return None
        prod = ("mul", ("in", y_idx), one_plus)
        regs[dst2] = prod
        op, dst, a, b = words[2]
        ta, tb = operand(a), operand(b)
        if op != 1 or dst != 0 or ta is None or tb is None:
            return None
        if ta == prod and tb[0] == "in":
            shift_tok = tb
        elif tb == prod and ta[0] == "in":
            shift_tok = ta
        else:
            return None
        scale_tok = one_plus[1] if one_plus[1][0] == "in" else one_plus[2]
        if scale_tok[1] == shift_tok[1]:
            return None
        return names[scale_tok[1]], names[shift_tok[1]]

    @staticmethod
    def _adaln_slice_gather(dag_model, producer, prods, consumers, gnode,
                            inner):
        """Decode `Gather(axis=0)(Slice(last axis)(table, s, e), idx)`.

        Returns {gather, slice, table, idx, start, stride} or None. The slice
        width must equal `inner`, the RMSNorm's normalized width, so the fused
        kernel reads exactly the columns the gathered tensor carried.
        """
        if gnode is None or gnode.op_type != "Gather" or \
                len(gnode.inputs) != 2 or len(gnode.outputs) != 1:
            return None
        try:
            axis = int(gnode.attributes.get("axis", 0))
        except (TypeError, ValueError):
            return None
        if axis != 0 or not gnode.inputs[1].get("name"):
            return None
        idx_name = gnode.inputs[1]["name"]
        if FusionOptimizer._adaln_elem_type(
                FusionOptimizer._tensor_dtype(dag_model, idx_name)) != \
                TensorProto.INT64:
            return None
        ishape = FusionOptimizer.tensor_shape(dag_model, prods,
                                              gnode.inputs[1])
        if ishape is not None and len(ishape) != 1:
            return None
        sl = producer.get(gnode.inputs[0]["name"])
        if sl is None or sl.op_type != "Slice" or len(sl.outputs) != 1:
            return None
        if len(sl.inputs) < 3 or len(sl.inputs) > 5:
            return None
        if FusionOptimizer.single_consumer(
                dag_model, consumers, sl.outputs[0]["name"]) is not gnode:
            return None
        if len(sl.inputs) >= 5 and sl.inputs[4].get("name"):
            st = FusionOptimizer._const_scalar_ints(dag_model, producer, sl,
                                                    [4])
            if st is None or st[0] != 1:
                return None
        se = FusionOptimizer._const_scalar_ints(dag_model, producer, sl, [1, 2])
        if se is None:
            return None
        start, end = se
        if len(sl.inputs) >= 4 and sl.inputs[3].get("name"):
            ax = FusionOptimizer._const_scalar_ints(dag_model, producer, sl,
                                                    [3])
            if ax is None or len(ax) != 1:
                return None
            a = ax[0]
            if a < 0:
                a += 2
            if a != 1:
                return None
        else:
            return None
        data = sl.inputs[0]
        dshape = FusionOptimizer.tensor_shape(dag_model, prods, data)
        if not dshape or len(dshape) != 2:
            return None
        stride = dshape[1]
        if not isinstance(stride, int) or stride <= 0:
            return None
        if start < 0 or end <= start or end > stride or \
                end - start != inner:
            return None
        return {"gather": gnode, "slice": sl, "table": data,
                "idx": gnode.inputs[1], "start": start, "stride": stride}

    @staticmethod
    def match_fuse_adaln_rmsnorm(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        prods = FusionOptimizer.producer_of(dag_model)
        matches = []
        for rn in list(dag_model.nodes.values()):
            if rn.op_type != "RMSNorm" or rn.attributes.get("adaln"):
                continue
            if not rn.outputs or len(rn.inputs) < 2:
                continue
            try:
                residual = int(rn.attributes.get("residual", 0) or 0)
            except (TypeError, ValueError):
                continue
            if residual not in (0, 1):
                continue
            if residual and (len(rn.inputs) < 3 or len(rn.outputs) < 2):
                continue
            if not residual and len(rn.inputs) != 2:
                continue
            yname = rn.outputs[0]["name"]
            yshape = FusionOptimizer.tensor_shape(dag_model, prods,
                                                  rn.outputs[0])
            if not yshape:
                continue
            rank = len(yshape)
            try:
                axis = int(rn.attributes.get("axis", -1))
            except (TypeError, ValueError):
                continue
            if axis < 0:
                axis += rank
            if axis != rank - 1:
                continue
            inner = yshape[-1]
            # ops/RMSNorm.hpp's AdaLN path is the inner_size > 256 (non-short
            # row) mode.
            if not isinstance(inner, int) or inner <= 256:
                continue
            fe = FusionOptimizer.single_consumer(dag_model, consumers, yname)
            if fe is None or fe.op_type != "FusedElemwise" or \
                    len(fe.inputs) != 4 or len(fe.outputs) != 1:
                continue
            leaves = FusionOptimizer._adaln_fe_program(fe, yname)
            if leaves is None:
                continue
            scale_name, shift_name = leaves
            if FusionOptimizer.single_consumer(
                    dag_model, consumers, scale_name) is not fe or \
                    FusionOptimizer.single_consumer(
                        dag_model, consumers, shift_name) is not fe:
                continue
            scale = FusionOptimizer._adaln_slice_gather(
                dag_model, producer, prods, consumers,
                producer.get(scale_name), inner)
            if scale is None:
                continue
            shift = FusionOptimizer._adaln_slice_gather(
                dag_model, producer, prods, consumers,
                producer.get(shift_name), inner)
            if shift is None or scale["slice"] is shift["slice"]:
                continue
            xdtype = FusionOptimizer._adaln_elem_type(
                FusionOptimizer._tensor_dtype(dag_model, rn.inputs[0]["name"]))
            tdtype = FusionOptimizer._adaln_elem_type(
                FusionOptimizer._tensor_dtype(dag_model,
                                              scale["table"]["name"]))
            if xdtype is not None and tdtype is not None and \
                    xdtype != tdtype:
                continue
            if tdtype is not None and tdtype not in (
                    TensorProto.FLOAT, TensorProto.FLOAT16,
                    TensorProto.BFLOAT16):
                continue

            gate = None
            sub = rn.inputs[2] if residual else None
            mul = None
            if residual:
                rnode = producer.get(rn.inputs[2]["name"])
                if rnode is not None and rnode.op_type == "Mul" and \
                        len(rnode.inputs) == 2 and len(rnode.outputs) == 1 and \
                        FusionOptimizer.single_consumer(
                            dag_model, consumers,
                            rnode.outputs[0]["name"]) is rn:
                    cand = None
                    other = None
                    for i, e in enumerate(rnode.inputs):
                        g = FusionOptimizer._adaln_slice_gather(
                            dag_model, producer, prods, consumers,
                            producer.get(e["name"]), inner)
                        if g is not None:
                            cand = g
                            other = rnode.inputs[1 - i]
                            break
                    if cand is not None and \
                            FusionOptimizer.single_consumer(
                                dag_model, consumers,
                                cand["gather"].outputs[0]["name"]) is rnode:
                        gdtype = FusionOptimizer._adaln_elem_type(
                            FusionOptimizer._tensor_dtype(
                                dag_model, cand["table"]["name"]))
                        if (gdtype is None or gdtype in (
                                TensorProto.FLOAT, TensorProto.FLOAT16,
                                TensorProto.BFLOAT16)) and \
                                (xdtype is None or gdtype is None or
                                 gdtype == xdtype):
                            gate = cand
                            sub = other
                            mul = rnode
            matches.append({
                "rmsnorm": rn, "fe": fe, "scale": scale, "shift": shift,
                "gate": gate, "mul": mul, "sub": sub,
                "residual": residual, "inner": inner,
            })
        if matches:
            print(f"[fuse_adaln_rmsnorm] {len(matches)} modulated RMSNorm "
                  f"chain(s) ({sum(1 for m in matches if m['gate'])} with a "
                  f"gated residual)")
        return matches

    @staticmethod
    def fold_fuse_adaln_rmsnorm(dag_model, match) -> bool:
        rn, fe = match["rmsnorm"], match["fe"]
        scale, shift = match["scale"], match["shift"]
        gate, mul = match["gate"], match["mul"]
        if rn.name not in dag_model.nodes or fe.name not in dag_model.nodes:
            return False
        attrs = dict(rn.attributes)
        attrs["adaln"] = 1
        attrs["shift_off"] = int(shift["start"])
        attrs["scale_off"] = int(scale["start"])
        if gate is not None:
            attrs["gate"] = 1
            attrs["gate_off"] = int(gate["start"])
        inputs = [rn.inputs[0], rn.inputs[1]]
        if match["residual"]:
            inputs.append(match["sub"] if gate is not None else rn.inputs[2])
        inputs += [scale["table"], scale["idx"]]
        if gate is not None:
            inputs += [gate["table"], gate["idx"]]
        outputs = [fe.outputs[0]]
        if match["residual"]:
            outputs += list(rn.outputs[1:])
        fused = Node(
            op_type="RMSNorm",
            name=rn.name,
            attributes=attrs,
            inputs=inputs,
            outputs=outputs,
        )
        dead = [fe, scale["gather"], scale["slice"],
                shift["gather"], shift["slice"]]
        if gate is not None:
            dead += [gate["gather"], gate["slice"], mul]
        del dag_model.nodes[rn.name]
        for n in dead:
            if n is not None:
                dag_model.nodes.pop(n.name, None)
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_decomposed_layernorm(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)

        def only(name):
            return FusionOptimizer.single_consumer(dag_model, consumers, name)

        def shape_of(td):
            s = td.get("shape") if isinstance(td, dict) else None
            return list(s) if isinstance(s, (list, tuple)) and s else None

        matches = []
        for rm in list(dag_model.nodes.values()):
            axis, ok = FusionOptimizer._reduce_mean_axis(dag_model, rm)
            if not ok or len(rm.outputs) != 1:
                continue
            # A mean over the trailing dims of a rank>=1 tensor whose width the
            # export recorded concretely; without that the fold cannot build the
            # ones/zeros weight (or check the affine's shape).
            rm_in_shape = shape_of(rm.inputs[0])
            if not rm_in_shape or not isinstance(rm_in_shape[-1], int) or \
                    rm_in_shape[-1] <= 0:
                continue
            if axis not in (-1, len(rm_in_shape) - 1):
                continue

            # sub = Sub(x, mean) — or Sub(mean, x), which is the same thing
            # negated. Anything else is not a centred activation.
            sub = only(rm.outputs[0]["name"])
            if sub is None or sub.op_type != "Sub" or len(sub.inputs) != 2:
                continue
            mean_name = rm.outputs[0]["name"]
            others = [t for t in sub.inputs if t["name"] != mean_name]
            if len(others) != 1:
                continue
            x_td = others[0]
            reversed_sub = sub.inputs[0]["name"] != x_td["name"]
            # The reduction must centre that same tensor.
            if rm.inputs[0]["name"] != x_td["name"]:
                continue

            # The centred tensor `sub_out` feeds BOTH the square (for the
            # variance) and the normalise step — two readers, so it is not a
            # single-consumer tensor. What the fold needs is instead that every
            # reader of it is part of the match, which the explicit walk below
            # establishes: `sq` must be one of its readers, and `norm` must
            # consume nothing but it and the std.
            sub_out = sub.outputs[0]["name"]
            # Dedup: Mul(sub, sub) reads it twice, and that is one reader.
            sub_cons = list({id(c): c for c, _ in consumers.get(sub_out, [])}
                            .values())
            if not sub_cons:
                continue

            # var = ReduceMean(Mul(sub, sub)) or ReduceMean(Pow(sub, 2)).
            sq = next((c for c in sub_cons if c.op_type in ("Mul", "Pow")), None)
            if sq is None:
                continue
            if sq.op_type == "Mul":
                if len(sq.inputs) != 2 or not all(
                        t["name"] == sub_out for t in sq.inputs):
                    continue
            elif sq.op_type == "Pow":
                if len(sq.inputs) != 2 or sq.inputs[0]["name"] != sub_out:
                    continue
                if FusionOptimizer._const_float(
                        dag_model, producer, sq.inputs[1]["name"]) != 2.0:
                    continue
            else:
                continue

            var = only(sq.outputs[0]["name"])
            if var is None:
                continue
            v_axis, ok = FusionOptimizer._reduce_mean_axis(dag_model, var)
            if not ok or v_axis != axis:
                continue

            # eps: Add(var, c) then Sqrt, or Sqrt(var) directly (eps == 0).
            eps = 0.0
            cur = var.outputs[0]["name"]
            add_eps = only(cur)
            tail = [rm, sub, sq, var]
            if add_eps is not None and add_eps.op_type == "Add" and \
                    len(add_eps.inputs) == 2:
                eps_val = None
                for t in add_eps.inputs:
                    if t["name"] == cur:
                        continue
                    eps_val = FusionOptimizer._const_float(
                        dag_model, producer, t["name"])
                    if eps_val is not None:
                        break
                if eps_val is not None:
                    eps = eps_val
                    cur = add_eps.outputs[0]["name"]
                    tail.append(add_eps)

            sqrt = only(cur)
            if sqrt is None or sqrt.op_type != "Sqrt":
                continue
            tail.append(sqrt)

            # normalise: Div(sub, std), or Mul(sub, Reciprocal(std)). The
            # reciprocal spelling puts one more node between Sqrt and the Mul,
            # so look at what READS std, not at what produces it.
            std_name = sqrt.outputs[0]["name"]
            nxt = only(std_name)
            if nxt is not None and nxt.op_type == "Reciprocal" and \
                    len(nxt.inputs) == 1:
                # Reciprocal is not a runtime op, and 1/sqrt is what the Div
                # expresses anyway — fold it into the same LayerNormalization.
                tail.append(nxt)
                std_name = nxt.outputs[0]["name"]
            norm = only(std_name)
            if norm is None:
                continue
            if norm.op_type == "Div":
                # Order matters: Div(std, sub) is not (x - mean)/std.
                if norm.inputs[0]["name"] != sub_out or \
                        norm.inputs[1]["name"] != std_name:
                    continue
            elif norm.op_type == "Mul":
                if {t["name"] for t in norm.inputs} != {sub_out, std_name}:
                    continue
            else:
                continue
            # Every reader of the centred tensor must be part of this match;
            # a third one would be left reading a tensor the fold deletes.
            if any(c is not sq and c is not norm for c in sub_cons):
                continue
            tail.append(norm)

            # Optional narrowing Cast, then the affine, in either order.
            cur = norm.outputs[0]["name"]
            weight = bias = None
            seen_mul = seen_add = False
            while True:
                nxt = only(cur)
                if nxt is None:
                    break
                if nxt.op_type == "Cast" and len(nxt.inputs) == 1:
                    tail.append(nxt)
                    cur = nxt.outputs[0]["name"]
                    continue
                if nxt.op_type == "Mul" and not seen_mul and len(nxt.inputs) == 2:
                    other = [t for t in nxt.inputs if t["name"] != cur]
                    if len(other) != 1:
                        break
                    weight, seen_mul = other[0], True
                elif nxt.op_type == "Add" and not seen_add and len(nxt.inputs) == 2:
                    other = [t for t in nxt.inputs if t["name"] != cur]
                    if len(other) != 1:
                        break
                    bias, seen_add = other[0], True
                else:
                    break
                tail.append(nxt)
                cur = nxt.outputs[0]["name"]
            # A trailing Cast after the affine (the down-cast).
            nxt = only(cur)
            if nxt is not None and nxt.op_type == "Cast" and len(nxt.inputs) == 1:
                tail.append(nxt)
                cur = nxt.outputs[0]["name"]
            # No affine at all is LayerNorm(x, 1, 0) -- the fold synthesizes
            # both, so this is still one kernel instead of two reductions.

            chans = rm_in_shape[-1]
            # A runtime affine tensor cannot be negated, and the affine, when it
            # is an initializer, must be one value per normalized channel.
            if reversed_sub and weight is not None and \
                    weight["name"] not in dag_model.initializers:
                continue
            bad = False
            x_dtype = x_td.get("dtype")
            for w in (weight, bias):
                if w is None:
                    continue
                ws = shape_of(w)
                if ws is not None and (len(ws) != 1 or ws[0] != chans):
                    bad = True
                    break
                # ops/LayerNorm.hpp requires weight/bias at x's own width --
                # it binds all three through the same dtype switch and throws
                # otherwise. The affine rides through unmodified, so a width
                # difference here would reach execute() as a hard error.
                wd = w.get("dtype")
                if x_dtype is not None and wd is not None and wd != x_dtype:
                    bad = True
                    break
            if bad:
                continue

            matches.append({
                "x_input": x_td,
                "weight": weight,
                "bias": bias,
                "negate_weight": reversed_sub,
                "chans": chans,
                "eps": eps,
                "axis": axis,
                # The last node of the tail writes the result: a trailing Cast
                # when there is one, otherwise the affine Add/Mul.
                "nodes_to_delete": tail,
                "output": tail[-1].outputs[:],
            })
        print(f"Found {len(matches)} decomposed LayerNorm patterns "
              f"for potential fusion")
        return matches

    @staticmethod
    def fold_decomposed_layernorm(dag_model, match) -> bool:
        """Emit LayerNormalization(x, w, b); delete every matched node."""
        chans = match["chans"]
        x_dtype = match["x_input"].get("dtype", TensorProto.FLOAT)
        # ops/LayerNorm.hpp binds x, weight and bias through one dtype switch
        # and throws if they disagree, so a synthesized affine is at x's own
        # width, not fp32.
        np_dtype = _NP_DTYPE.get(x_dtype, np.float32)

        def synth_affine(prefix, fill):
            name = f"{prefix}_{chans}_{x_dtype}"
            if name not in dag_model.initializers:
                dag_model.initializers[name] = numpy_helper.from_array(
                    np.full(chans, fill, dtype=np_dtype), name)
            return {"name": name, "shape": [chans], "dtype": x_dtype}

        weight = match["weight"]
        if weight is None:
            weight = synth_affine("layernorm_ones", 1.0)
        elif match["negate_weight"]:
            src = dag_model.initializers[weight["name"]]
            arr = numpy_helper.to_array(src)
            wname = f"{weight['name']}_neg"
            if wname not in dag_model.initializers:
                dag_model.initializers[wname] = numpy_helper.from_array(
                    -arr, wname)
            weight = dict(weight, name=wname)
        bias = match["bias"]
        if bias is None:
            bias = synth_affine("layernorm_zeros", 0.0)

        out_td = match["output"]
        fused = Node(
            op_type="LayerNormalization",
            name=f"LayerNorm_fused_{match['nodes_to_delete'][-1].name}",
            attributes={"epsilon": match["eps"], "axis": match["axis"]},
            inputs=[match["x_input"], weight, bias],
            outputs=out_td,
        )
        for n in match["nodes_to_delete"]:
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        # A Constant node backing eps/2 is now unused; leave it to the DCE
        # round (match_prune_and_materialize) so this fold stays purely local.
        return True

    @staticmethod
    def match_softmax_topk(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        matches = []
        for tk in list(dag_model.nodes.values()):
            if tk.op_type != "TopK" or tk.attributes.get("softmax"):
                continue
            sm = producer.get(tk.inputs[0]["name"])
            if sm is None or sm.op_type != "Softmax" or len(sm.outputs) != 1:
                continue
            cons = consumers.get(sm.outputs[0]["name"], [])
            if len(cons) != 1 or cons[0][0].name != tk.name:
                continue
            if int(tk.attributes.get("largest", 1)) != 1:
                continue
            shape = sm.inputs[0].get("shape")
            if not shape:
                continue
            rank = len(shape)
            sm_axis = int(sm.attributes.get("axis", -1))
            tk_axis = int(tk.attributes.get("axis", -1))
            if (sm_axis % rank) != rank - 1 or (tk_axis % rank) != rank - 1:
                continue
            n = shape[-1]
            if not isinstance(n, int) or not 0 < n <= \
                    FusionOptimizer._SOFTMAX_TOPK_MAX:
                continue
            matches.append({"softmax": sm, "topk": tk})
        if matches:
            print(f"[fuse_softmax_topk] {len(matches)} Softmax -> TopK "
                  f"router(s)")
        return matches

    @staticmethod
    def fold_softmax_topk(dag_model, match) -> bool:
        sm, tk = match["softmax"], match["topk"]
        if sm.name not in dag_model.nodes or tk.name not in dag_model.nodes:
            return False
        logits = dict(sm.inputs[0])
        if logits.get("dtype") is not None and tk.outputs[0].get("dtype") \
                is not None and logits["dtype"] != tk.outputs[0]["dtype"]:
            return False    # the kernel writes values in the input's dtype
        fused = Node(
            op_type="TopK",
            name=tk.name,
            attributes={**tk.attributes, "softmax": 1},
            inputs=[logits] + [dict(t) for t in tk.inputs[1:]],
            outputs=tk.outputs,
        )
        del dag_model.nodes[sm.name]
        dag_model.nodes[tk.name] = fused
        return True

    @staticmethod
    def match_residual_rmsnorm(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        matches = []
        for rn in list(dag_model.nodes.values()):
            if rn.op_type != "RMSNorm" or len(rn.inputs) != 2 or \
                    len(rn.outputs) != 1 or rn.attributes.get("residual"):
                continue
            add = producer.get(rn.inputs[0]["name"])
            if add is None or add.op_type != "Add" or \
                    len(add.inputs) != 2 or len(add.outputs) != 1:
                continue
            out = add.outputs[0]
            # Two activations of the sum's exact shape and dtype: the kernel
            # adds word for word, with no broadcast and no constant operand.
            ok = True
            for t in add.inputs:
                if t["name"] in dag_model.initializers or \
                        producer.get(t["name"]) is None and \
                        t["name"] not in {i["name"] for i in dag_model.inputs}:
                    ok = False
                    break
                if t.get("shape") is None or out.get("shape") is None or \
                        list(t["shape"]) != list(out["shape"]):
                    ok = False
                    break
                if t.get("dtype") is not None and out.get("dtype") is not None \
                        and t["dtype"] != out["dtype"]:
                    ok = False
                    break
            if not ok:
                continue
            matches.append({"rmsnorm": rn, "add": add})
        if matches:
            print(f"[fuse_residual_rmsnorm] {len(matches)} residual Add -> "
                  f"RMSNorm pair(s)")
        return matches

    @staticmethod
    def fold_residual_rmsnorm(dag_model, match) -> bool:
        rn, add = match["rmsnorm"], match["add"]
        if rn.name not in dag_model.nodes or add.name not in dag_model.nodes:
            return False
        fused = Node(
            op_type="RMSNorm",
            name=rn.name,
            attributes={**rn.attributes, "residual": 1},
            inputs=[dict(add.inputs[0]), dict(rn.inputs[1]),
                    dict(add.inputs[1])],
            outputs=[rn.outputs[0], add.outputs[0]],
        )
        del dag_model.nodes[add.name]
        dag_model.nodes[rn.name] = fused
        return True

    @staticmethod
    def match_skip_layernorm(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        matches = []
        for ln_node in list(dag_model.nodes.values()):
            if ln_node.op_type != "LayerNormalization":
                continue
            # Exactly X, Scale, Bias. A 2-input LayerNormalization would put the
            # fused skip at index 2, where the runtime reads bias.
            if len(ln_node.inputs) != 3:
                continue
            add_node = producer.get(ln_node.inputs[0]["name"])
            if add_node is None or add_node.op_type != "Add":
                continue
            if len(add_node.inputs) != 2 or len(add_node.outputs) != 1:
                continue
            # Where the Add's output goes decides which fold this is:
            #
            #   * only this LayerNormalization -- the plain skip fold, the Add
            #     disappears and `x + skip` never materializes;
            #   * also the block's NEXT residual Add (the pre-norm shape: the
            #     residual stream is live for both readers) -- `residual` mode,
            #     where the op writes BOTH y and x+skip. Before LayerNorm grew
            #     that second output this shape could only be rejected, and it
            #     is the common one: 45 of 52 LayerNorms on the Qwen3-VL vision
            #     tower. RMSNorm's residual=1 mode has covered the LLM half.
            #
            # A consumer that is neither is a reader the fold would delete, so
            # that shape stays unmatched.
            add_out = add_node.outputs[0]
            cons = consumers.get(add_out["name"], [])
            residual_readers = [c for c in cons if c[0].name != ln_node.name]
            if not cons:
                continue
            is_residual = False
            if residual_readers:
                # Any other reader is fine -- the fused node writes the sum as
                # its second output under the Add's own tensor name, so every
                # reader keeps resolving regardless of its op type. The vision
                # tower has a pre-norm Add read by LayerNormalization, the
                # next SkipLayerNorm AND a deepstack Reshape; requiring an Add
                # left those three blocks unfolded. A graph output still
                # declines (the I/O contract pins the producer's output list).
                if any(o.get("name") == add_out["name"]
                       for o in getattr(dag_model, "outputs", [])):
                    continue
                is_residual = True

            matches.append({
                "add_node": add_node,
                "ln_node": ln_node,
                # LayerNormalization's own scale/bias are carried through, not
                # dropped. Order is the runtime's: [X, scale, bias, skip] —
                # LayerNormBuffer reads weight at binding 2 and bias at 3, so
                # the skip has to be appended, not inserted. Which Add operand
                # is the residual does not matter (both are summed), so
                # inputs[0] stays X.
                "inputs": ([add_node.inputs[0]] + ln_node.inputs[1:]
                           + [add_node.inputs[1]]),
                # residual mode appends the Add's own output tensor, which the
                # op now writes as its second output. The Add's readers keep
                # resolving because the name is unchanged.
                "output": (ln_node.outputs[:] + [add_out] if is_residual
                           else ln_node.outputs[:]),
                "residual": is_residual,
                "epsilon": ln_node.attributes.get("epsilon", 1e-5),
                "axis": ln_node.attributes.get("axis", -1),
            })
        print(f"Found {len(matches)} SkipLayerNorm patterns for potential fusion")
        return matches

    @staticmethod
    def fold_skip_layernorm(dag_model, match) -> bool:
        """Fold Add -> LayerNormalization into a 4-input LayerNormalization.

        In `residual` mode the fused node has TWO outputs, [y, x+skip], and the
        Add's own output tensor becomes the second one (see
        match_skip_layernorm). The runtime writes both in the same pass
        (LayerNormPC::residual_out), which is what RMSNorm's residual=1 mode
        already did.
        """
        add_node = match["add_node"]
        ln_node = match["ln_node"]

        attributes = {"epsilon": match["epsilon"], "axis": match["axis"]}
        if match.get("residual"):
            attributes["residual"] = 1
        fused = Node(
            op_type="LayerNormalization",
            name=f"SkipLayerNorm_fused_{ln_node.name}",
            attributes=attributes,
            inputs=match["inputs"],
            outputs=match["output"],
        )
        for n in (add_node, ln_node):
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_layernorm_scale(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        def const_all(tname, value):
            init = dag_model.initializers.get(tname)
            if init is None:
                return False
            arr = numpy_helper.to_array(init)
            return arr.size > 0 and bool(np.all(arr == value))

        def numel(shape):
            n = 1
            for d in shape:
                if not isinstance(d, int) or d <= 0:
                    return None
                n *= d
            return n

        matches = []
        for ln in list(dag_model.nodes.values()):
            if ln.op_type != "LayerNormalization" or len(ln.inputs) != 3:
                continue
            if len(ln.outputs) != 1:
                continue
            axis = ln.attributes.get("axis", -1)
            x_shape = ln.inputs[0].get("shape") or []
            if not x_shape or axis not in (-1, len(x_shape) - 1):
                continue
            chans = x_shape[-1]
            if not isinstance(chans, int) or chans <= 0:
                continue
            if not (const_all(ln.inputs[1]["name"], 1.0)
                    and const_all(ln.inputs[2]["name"], 0.0)):
                continue
            cons = consumers.get(ln.outputs[0]["name"], [])
            if len(cons) != 1 or cons[0][0].op_type != "Mul":
                continue
            mul = cons[0][0]
            if len(mul.inputs) != 2 or len(mul.outputs) != 1:
                continue
            others = [t for t in mul.inputs if t["name"] != ln.outputs[0]["name"]]
            if len(others) != 1:
                continue
            sc = others[0]
            # A runtime tensor (an initializer scale would be folded by the
            # generic constant passes, and the LN weight dtype must match x).
            if sc["name"] in dag_model.initializers:
                continue
            sc_shape = sc.get("shape") or []
            if not sc_shape or sc_shape[-1] != chans or numel(sc_shape) != chans:
                continue
            if sc.get("dtype") != ln.inputs[0].get("dtype"):
                continue
            # The Mul must not broadcast x up (its output keeps x's shape).
            if (mul.outputs[0].get("shape") or x_shape) != x_shape:
                continue
            matches.append({"ln": ln, "mul": mul, "scale": sc})
        print(f"Found {len(matches)} LayerNorm*scale patterns for potential fusion")
        return matches

    @staticmethod
    def fold_layernorm_scale(dag_model, match) -> bool:
        ln, mul = match["ln"], match["mul"]
        if ln.name not in dag_model.nodes or mul.name not in dag_model.nodes:
            return False
        fused = Node(
            op_type="LayerNormalization",
            name=f"LayerNormScale_fused_{ln.name}",
            attributes=dict(ln.attributes),
            inputs=[ln.inputs[0], match["scale"], ln.inputs[2]],
            outputs=mul.outputs[:],
        )
        del dag_model.nodes[ln.name]
        del dag_model.nodes[mul.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_transpose_into_rotary(dag_model):
        """Fold Transpose(perm=[0,2,1,3]) -> RotaryEmbedding(X) into RE with
        input_untransposed=1. The Transpose is the Q/K head-reorder
        ([B,seq,heads,head_dim] -> [B,heads,seq,head_dim]) that precedes RoPE;
        RE can read the untransposed layout directly (the shader swaps the h/s
        decode for its input reads). Only folds when the Transpose feeds RE's X
        input (input[0]) and is its single consumer."""
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers.setdefault(i["name"], []).append(n)

        def _is_head_reorder_perm(perm):
            # perm == [0, 2, 1, 3] (swap dims 1 and 2 of a 4-D tensor). This is
            # the Q/K head-reorder: [B, seq, heads, head_dim] -> [B, heads, seq, head_dim].
            return list(perm) == [0, 2, 1, 3]

        matches = []
        for t_node in list(dag_model.nodes.values()):
            if t_node.op_type != "Transpose":
                continue
            perm_attr = t_node.attributes.get("perm")
            if not isinstance(perm_attr, list) or not _is_head_reorder_perm(perm_attr):
                continue
            cs = consumers.get(t_node.outputs[0]["name"], [])
            if len(cs) != 1 or cs[0].op_type != "RotaryEmbedding":
                continue
            re_node = cs[0]
            # Only fold when the Transpose feeds RE's X (input[0]).
            if re_node.inputs[0]["name"] != t_node.outputs[0]["name"]:
                continue
            matches.append({
                "rotary_node": re_node,
                "transpose_node": t_node,
                "new_x_input": t_node.inputs[0],
            })
        print(f"Found {len(matches)} Transpose->RotaryEmbedding patterns for potential fusion")
        return matches

    @staticmethod
    def fold_transpose_into_rotary(dag_model, match) -> bool:
        re_node = match["rotary_node"]
        t = match["transpose_node"]
        # Replace RE's X input with the Transpose's input, set input_untransposed=1.
        new_inputs = [match["new_x_input"]] + re_node.inputs[1:]
        fused = Node(
            op_type="RotaryEmbedding",
            name=re_node.name,  # keep RE's name (its output tensor stays)
            attributes=dict(re_node.attributes),
            inputs=new_inputs,
            outputs=re_node.outputs[:],
        )
        fused.attributes["input_untransposed"] = 1
        del dag_model.nodes[re_node.name]
        if t.name in dag_model.nodes:
            del dag_model.nodes[t.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_unsqueeze_into_rotary(dag_model):
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                name = i["name"] if isinstance(i, dict) else i
                consumers.setdefault(name, []).append(n)
        matches = []
        for u_node in list(dag_model.nodes.values()):
            if u_node.op_type != "Unsqueeze":
                continue
            # axes may be an attribute (opset ≤11) or input tensor (opset ≥13)
            axes = u_node.attributes.get("axes")
            if not isinstance(axes, list):
                axes = None
                if len(u_node.inputs) >= 2:
                    axes_name = (u_node.inputs[1]["name"]
                                 if isinstance(u_node.inputs[1], dict)
                                 else u_node.inputs[1])
                    axes_init = dag_model.initializers.get(axes_name)
                    if axes_init is not None:
                        try:
                            import onnx.numpy_helper as _nh
                            axes_arr = _nh.to_array(axes_init)
                            axes = axes_arr.flatten().tolist()
                        except Exception:
                            axes = None
            if not isinstance(axes, list) or len(axes) != 1:
                continue
            cs = consumers.get(u_node.outputs[0]["name"], [])
            # Allow shared Unsqueeze (e.g. a single Unsqueeze feeds all 56
            # RE ops' cos or sin input) — every consumer must be RE.
            if not cs or any(c.op_type != "RotaryEmbedding" for c in cs):
                continue
            # One match per Unsqueeze — fold will update ALL RE consumers then
            # delete the Unsqueeze once. Each consumer maps to "cos" or "sin".
            u_out = (u_node.outputs[0]["name"] if isinstance(u_node.outputs[0], dict)
                     else u_node.outputs[0])
            re_updates = []
            for re_node in cs:
                re_cos = (re_node.inputs[1]["name"] if isinstance(re_node.inputs[1], dict)
                          else re_node.inputs[1])
                re_sin = (re_node.inputs[2]["name"] if isinstance(re_node.inputs[2], dict)
                          else re_node.inputs[2])
                which = None
                if re_cos == u_out:
                    which = "cos"
                elif re_sin == u_out:
                    which = "sin"
                if which is None:
                    continue
                re_updates.append({"re_node": re_node, "which_input": which})
            if not re_updates:
                continue
            matches.append({
                "unsqueeze_node": u_node,
                "re_updates": re_updates,
                "new_input": u_node.inputs[0],
            })
        print(f"Found {len(matches)} Unsqueeze->RotaryEmbedding patterns ({sum(len(m['re_updates']) for m in matches)} RE updates)")
        return matches

    @staticmethod
    def fold_unsqueeze_into_rotary(dag_model, match) -> bool:
        u = match["unsqueeze_node"]
        new_input = match["new_input"]
        for upd in match["re_updates"]:
            re_node = upd["re_node"]
            which = upd["which_input"]
            # re_node may already have been replaced by a prior iteration
            # (unlikely since each match covers one Unsqueeze, but safe).
            if re_node.name not in dag_model.nodes:
                continue
            cur = dag_model.nodes[re_node.name]
            inputs = list(cur.inputs)
            idx = 1 if which == "cos" else 2
            inputs[idx] = new_input
            fused = Node(
                op_type="RotaryEmbedding",
                name=cur.name,
                attributes=dict(cur.attributes),
                inputs=inputs,
                outputs=cur.outputs[:],
            )
            dag_model.nodes[cur.name] = fused
        if u.name in dag_model.nodes:
            del dag_model.nodes[u.name]
        return True

    @staticmethod
    def match_cast_into_rotary(dag_model):
        F16, F32 = 10, 1
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "RotaryEmbedding" or len(node.inputs) < 1:
                continue
            if len(node.outputs) != 1:
                continue
            up = producer.get(node.inputs[0]["name"])
            if (up is None or up.op_type != "Cast" or len(up.inputs) != 1
                    or len(up.outputs) != 1 or up.attributes.get("to") != F32):
                continue
            if len(consumers.get(up.outputs[0]["name"], [])) != 1:
                continue
            src = up.inputs[0]
            # X is fp16 on the far side of the up-Cast, or there is nothing to
            # fold — a fp32->fp32 Cast is eliminate_redundant_cast's business.
            if FusionOptimizer._tensor_dtype(dag_model, src["name"]) != F16:
                continue
            cons = consumers.get(node.outputs[0]["name"], [])
            if len(cons) != 1:
                continue
            down, _ = cons[0]
            if (down.op_type != "Cast" or len(down.outputs) != 1
                    or down.attributes.get("to") != F16):
                continue
            matches.append({"rotary": node, "src": src, "up": up,
                            "down": down, "out": down.outputs[0]})
        return matches

    @staticmethod
    def fold_cast_into_rotary(dag_model, match) -> bool:
        """RE reads the fp16 tensor the up-Cast promoted and writes the fp16
        tensor the down-Cast produced; both Casts go away."""
        node = match["rotary"]
        node.inputs = [match["src"]] + list(node.inputs[1:])
        # Y takes over the down-Cast's output tensor so the consumers that named
        # it keep resolving — the same relabelling fuse_attention_seq_major does.
        node.outputs = [match["out"]]
        for n in (match["up"], match["down"]):
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        print(f"Folded the fp16<->fp32 Cast pair around '{node.name}'")
        return True


    @staticmethod
    def match_rmsnorm_into_rotary(dag_model):
        """RMSNorm -> RotaryEmbedding(X) fusion (Qwen3 q_norm/k_norm).

        The 56 per-head norms sit directly in front of the 56 RoPE dispatches
        with one consumer each. Folding the norm into RE sets `norm_eps` and
        appends the 1-D [head_dim] weight as input[3]; rotary.comp then
        normalizes each head row (in fp32, rounding to the storage dtype, then
        rotates) in the same dispatch. The rotation sees exactly the value a
        separate RMSNorm would have stored, so the result is bit-identical.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}
        matches = []
        for rn in list(dag_model.nodes.values()):
            if rn.op_type != "RMSNorm" or len(rn.inputs) != 2 or \
                    len(rn.outputs) != 1:
                continue
            if rn.attributes.get("residual", 0) not in (0, "0", False, None):
                continue
            if rn.attributes.get("axis", -1) not in (-1, "-1"):
                continue
            out_name = rn.outputs[0]["name"]
            if out_name in graph_outputs:
                continue
            cs = consumers.get(out_name, [])
            if len(cs) != 1 or cs[0][0].op_type != "RotaryEmbedding":
                continue
            re_node, slot = cs[0]
            if slot != 0:
                continue
            if len(re_node.inputs) != 3:
                continue
            wname = rn.inputs[1]["name"]
            init = dag_model.initializers.get(wname)
            if init is None:
                continue
            if wname in getattr(dag_model, "deferred_weights", {}) or {}:
                continue
            dims = list(init.dims)
            if len(dims) != 1:
                continue
            xs = list(re_node.inputs[0].get("shape") or [])
            if not xs or not isinstance(xs[-1], int) or xs[-1] <= 0:
                continue
            head_dim = xs[-1]
            if dims[0] != head_dim:
                continue
            if int(init.data_type) != int(re_node.inputs[0].get("dtype") or 0):
                continue
            eps = rn.attributes.get("eps", 1e-6)
            try:
                eps = float(eps)
            except (TypeError, ValueError):
                continue
            matches.append({"rmsnorm": rn, "rotary": re_node,
                            "weight": rn.inputs[1], "eps": eps})
        if matches:
            print(f"[fuse_rmsnorm_into_rotary] {len(matches)} RMSNorm -> "
                  f"RotaryEmbedding pair(s)")
        return matches

    @staticmethod
    def fold_rmsnorm_into_rotary(dag_model, match) -> bool:
        rn, re_node = match["rmsnorm"], match["rotary"]
        if rn.name not in dag_model.nodes or re_node.name not in dag_model.nodes:
            return False
        new_attrs = dict(re_node.attributes)
        new_attrs["norm_eps"] = match["eps"]
        # Point X at the RMSNorm's data input, not its output: the RMSNorm
        # node is deleted, so keeping its output name would leave a dangling
        # reader.
        new_inputs = [rn.inputs[0]] + list(re_node.inputs[1:3]) + [
            match["weight"]]
        fused = Node(
            op_type="RotaryEmbedding",
            name=re_node.name,
            attributes=new_attrs,
            inputs=new_inputs,
            outputs=re_node.outputs[:],
        )
        del dag_model.nodes[rn.name]
        del dag_model.nodes[re_node.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_partial_rope_norm(dag_model):
        """Fold an H3-style partial RoPE slice around RMSNorm + RotaryEmbedding.

        MiniMax-H3 applies RoPE to the first 96 of the 128 head dims as:
            n = RMSNorm(x)                      [B, S, H, 128]
            y = Concat(RotaryEmbedding(n[..., :96], cos96, sin96), n[..., 96:])
        The kernel already supports this as a layout-preserving partial rotary
        (rotary_dim from the cos/sin row width, plus the fused norm and the
        seq-leading rank-4 decode). The fold removes the two Slices and the
        Concat and points X at the RMSNorm's [B,S,H,128] input; the single
        RotaryEmbedding writes the same [B,S,H,128] tensor the Concat did.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}

        def single_read(name, node=None):
            cs = consumers.get(name, [])
            if len(cs) != 1:
                return None
            if node is not None and cs[0][0] is not node:
                return None
            return cs[0][0]

        def span(node, rank):
            """(start, end, axis, step) of a Slice, or None."""
            if (node is None or node.op_type != "Slice"
                    or len(node.inputs) < 4 or len(node.outputs) != 1):
                return None
            vals = FusionOptimizer._const_scalar_ints(dag_model, producer,
                                                      node, [1, 2, 3])
            if vals is None:
                return None
            step = 1
            if len(node.inputs) >= 5 and node.inputs[4]["name"]:
                st = FusionOptimizer._const_scalar_ints(dag_model, producer,
                                                        node, [4])
                if st is None:
                    return None
                step = st[0]
            start, end, ax = vals
            if ax < 0:
                ax += rank
            return start, end, ax, step

        matches = []
        for cat in list(dag_model.nodes.values()):
            if cat.op_type != "Concat" or len(cat.inputs) != 2:
                continue
            axis = int(cat.attributes.get("axis", 0))
            if axis not in (-1, 3):
                continue
            if any(o["name"] in graph_outputs for o in cat.inputs):
                continue
            rot_in, tail_in = cat.inputs
            re_node = producer.get(rot_in["name"])
            tail = producer.get(tail_in["name"])
            if (re_node is None or re_node.op_type != "RotaryEmbedding"
                    or len(re_node.inputs) != 3 or len(re_node.outputs) != 1
                    or tail is None or tail.op_type != "Slice"):
                continue
            if single_read(re_node.outputs[0]["name"]) is not cat:
                continue
            if single_read(tail.outputs[0]["name"]) is not cat:
                continue
            if set(re_node.attributes) - {"seq_major"}:
                continue
            # The RE input is the rotating slice of the RMSNorm output.
            rot_sl = producer.get(re_node.inputs[0]["name"])
            if rot_sl is None or rot_sl.op_type != "Slice":
                continue
            if single_read(rot_sl.outputs[0]["name"]) is not re_node:
                continue
            norm_out = rot_sl.inputs[0]
            if tail.inputs[0]["name"] != norm_out["name"]:
                continue
            rn = producer.get(norm_out["name"])
            if (rn is None or rn.op_type != "RMSNorm" or len(rn.inputs) != 2
                    or len(rn.outputs) != 1):
                continue
            if rn.attributes.get("residual", 0) not in (0, "0", False, None):
                continue
            if rn.attributes.get("axis", -1) not in (-1, "-1"):
                continue
            if norm_out["name"] in graph_outputs:
                continue
            if set(consumers.get(norm_out["name"], [])) != {(rot_sl, 0),
                                                             (tail, 0)}:
                continue
            x = rn.inputs[0]
            xs = list(x.get("shape") or [])
            if (len(xs) != 4 or not isinstance(xs[-1], int) or xs[-1] <= 0):
                continue
            D = xs[-1]
            rs = span(rot_sl, 4)
            ts = span(tail, 4)
            if rs is None or ts is None:
                continue
            r0, r1, rax, rstep = rs
            t0, t1, tax, tstep = ts
            if rax != 3 or tax != 3 or rstep != 1 or tstep != 1:
                continue
            if not (r0 == 0 and 0 < r1 < D and t0 == r1):
                continue
            if t1 != D and t1 < (1 << 62):
                continue
            rd = r1
            cs = list(re_node.inputs[1].get("shape") or [])
            sn = list(re_node.inputs[2].get("shape") or [])
            if (len(cs) != 4 or len(sn) != 4 or cs[3] != rd or sn[3] != rd):
                continue
            # The kernel indexes cos/sin as a flat (b*seq+s)*rd table, so only
            # their total row count (B*S) matters; the batch/seq/1 dims may sit
            # in any order ([B,1,S,rd] or [1,S,1,rd]).
            def known_lead(shape):
                p = 1
                for d in shape:
                    if isinstance(d, int) and d > 0:
                        p *= d
                return p

            if (known_lead(cs[:3]) != known_lead(xs[:2])
                    or known_lead(sn[:3]) != known_lead(xs[:2])):
                continue
            # The RMSNorm must be fusable (one initializer weight of head_dim
            # in X's dtype, not deferred).
            wname = rn.inputs[1]["name"]
            if wname in getattr(dag_model, "deferred_weights", {}) or {}:
                continue
            init = dag_model.initializers.get(wname)
            if init is None:
                continue
            if list(init.dims) != [D]:
                continue
            xdt = x.get("dtype")
            if xdt is not None:
                # Converter DAGs carry the ONNX elem_type int; a graph rebuilt
                # from a .vkopbin carries the canonical dtype name. Accept
                # either spelling.
                _dt_names = {16: "bfloat16", 10: "float16", 1: "float32",
                             2: "uint8", 3: "int8", 6: "int32", 7: "int64"}
                try:
                    xcode = int(xdt)
                except (TypeError, ValueError):
                    xcode = next((k for k, v in _dt_names.items()
                                  if v == xdt), -1)
                if xcode >= 0 and int(init.data_type) != xcode:
                    continue
            eps = rn.attributes.get("eps", 1e-6)
            try:
                eps = float(eps)
            except (TypeError, ValueError):
                continue
            matches.append({
                "concat": cat, "rotary": re_node, "rmsnorm": rn,
                "x": x, "weight": rn.inputs[1], "eps": eps,
                "dead": [rot_sl, tail],
            })
        if matches:
            print(f"[fuse_partial_rope_norm] {len(matches)} partial-RoPE "
                  f"slice pair(s)")
        return matches

    @staticmethod
    def fold_partial_rope_norm(dag_model, match) -> bool:
        cat = match["concat"]
        if cat.name not in dag_model.nodes or (
                match["rotary"].name not in dag_model.nodes):
            return False
        re_node = match["rotary"]
        new_attrs = dict(re_node.attributes)
        new_attrs["norm_eps"] = match["eps"]
        # X is the RMSNorm's [B,S,H,D] input, the same rank-4 seq-major
        # layout the op writes back; declare it explicitly so a static square
        # shape (S == H) cannot fall back to the [B,H,S,D] row decode.
        new_attrs["seq_major"] = 1
        new_inputs = [match["x"]] + list(re_node.inputs[1:3]) + [
            match["weight"]]
        fused = Node(
            op_type="RotaryEmbedding",
            name=re_node.name,
            attributes=new_attrs,
            inputs=new_inputs,
            outputs=cat.outputs[:],
        )
        for rn in (match["rmsnorm"],):
            dag_model.nodes.pop(rn.name, None)
        dag_model.nodes.pop(re_node.name, None)
        dag_model.nodes.pop(cat.name, None)
        for n in match["dead"]:
            dag_model.nodes.pop(n.name, None)
        dag_model.nodes[fused.name] = fused
        dag_model.build_dependencies()
        return True
