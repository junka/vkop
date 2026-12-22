"""Layout / dtype-domain / cleanup folds.

These change what a tensor IS -- its rank, its stride, whether a Cast exists --
without changing what the graph computes. Every later family reads ranks off the
folded form, so this one runs first.
"""

from collections import defaultdict
from typing import Dict, List

import numpy as np
from onnx import numpy_helper, TensorProto

try:
    from ..dag import Node
    from .fuse_shared import concat_axis_ok as _concat_axis_ok
except ImportError:  # flat-module layout
    from dag import Node
    from fuse_shared import concat_axis_ok as _concat_axis_ok

# `FusionOptimizer` is bound into this module's globals by optimizer.py once the
# aggregate class exists (see the bottom of that file). The pass bodies below
# spell shared helpers as `FusionOptimizer.<helper>`, which is a global lookup
# here, so that binding is all they need.


class LayoutFusionPasses:
    @staticmethod
    def match_identity(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Identity" and len(node.inputs) == 1 and len(node.outputs) == 1:
                matches.append({"node": node})
        return matches

    @staticmethod
    def fold_identity(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def _elem_dtype_int(dag_model, name):
        """ONNX elem_type int declared for `name` on any node slot/input/init."""
        for node in dag_model.nodes.values():
            for e in list(node.inputs) + list(node.outputs):
                if e.get("name") == name:
                    d = e.get("dtype")
                    if isinstance(d, int):
                        return d
                    if isinstance(d, str):
                        return {"float32": 1, "float16": 10, "bfloat16": 16,
                                "float64": 11, "int32": 6, "int64": 7,
                                "bool": 9, "uint8": 2, "int8": 3,
                                "uint16": 4, "int16": 5}.get(d)
        for e in list(getattr(dag_model, "inputs", [])) + \
                list(getattr(dag_model, "outputs", [])):
            if e.get("name") == name:
                d = e.get("dtype")
                if isinstance(d, int):
                    return d
                if isinstance(d, str):
                    return {"float32": 1, "float16": 10, "bfloat16": 16,
                            "float64": 11, "int32": 6, "int64": 7,
                            "bool": 9, "uint8": 2, "int8": 3,
                            "uint16": 4, "int16": 5}.get(d)
        init = dag_model.initializers.get(name)
        if init is not None:
            return int(init.data_type)
        return None

    @staticmethod
    def match_cast_to_own_dtype(dag_model):
        """A Cast whose input is already the type its `to` names.

        This is the same rule as eliminate_redundant_cast but it looks at the
        dtype the graph declares at the moment the pass runs; a Cast that became
        a no-op after GraphFp16 widened a tensor (or after a fold rewrote a
        producer's declaration) is caught here instead of staying as a dispatch.
        """
        matches = []
        for node in dag_model.nodes.values():
            if (node.op_type != "Cast" or len(node.inputs) != 1
                    or len(node.outputs) != 1):
                continue
            to = node.attributes.get("to")
            if to is None:
                continue
            src = node.inputs[0].get("name")
            in_t = FusionOptimizer._elem_dtype_int(dag_model, src)
            if in_t is None:
                continue
            if int(in_t) == int(to):
                matches.append({"node": node})
        return matches

    @staticmethod
    def fold_cast_to_own_dtype(dag_model, match) -> bool:
        node = match["node"]
        if node.name not in dag_model.nodes:
            return False
        src = node.inputs[0]["name"]
        dst = node.outputs[0]["name"]
        if not FusionOptimizer._bypass_value(dag_model, dst, src):
            return False
        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def _const_scalar_value(dag_model, name):
        init = dag_model.initializers.get(name)
        if init is None:
            return None
        try:
            arr = numpy_helper.to_array(init).reshape(-1)
        except Exception:
            return None
        if arr.size != 1:
            return None
        return float(arr[0])

    @staticmethod
    def match_algebraic_noop(dag_model):
        """x*1, 1*x, x+0, 0+x, x-0, x/1 (constant scalar operand)."""
        matches = []
        for node in dag_model.nodes.values():
            if (node.op_type not in ("Mul", "Add", "Sub", "Div", "Pow")
                    or len(node.inputs) != 2 or len(node.outputs) != 1):
                continue
            out_name = node.outputs[0]["name"]
            if any(o.get("name") == out_name
                   for o in getattr(dag_model, "outputs", [])):
                continue
            lhs, rhs = node.inputs[0], node.inputs[1]
            a = FusionOptimizer._const_scalar_value(dag_model, lhs.get("name"))
            b = FusionOptimizer._const_scalar_value(dag_model, rhs.get("name"))
            keep = None
            if node.op_type == "Mul" and ((a == 1.0) ^ (b == 1.0)):
                keep = rhs if a == 1.0 else lhs
            elif node.op_type == "Sub" and b == 0.0:
                keep = lhs  # x - 0; 0 - x is NOT x
            elif node.op_type == "Add" and ((a == 0.0) ^ (b == 0.0)):
                # x + 0 and 0 + x both happen in exports.
                keep = rhs if a == 0.0 else lhs
            elif node.op_type == "Div" and b == 1.0:
                keep = lhs
            if keep is not None:
                matches.append({"node": node, "keep": keep})
        return matches

    @staticmethod
    def fold_algebraic_noop(dag_model, match) -> bool:
        node = match["node"]
        if node.name not in dag_model.nodes:
            return False
        keep = match["keep"]
        if keep.get("name") == node.outputs[0]["name"]:
            return False
        if not FusionOptimizer._bypass_value(
                dag_model, node.outputs[0]["name"], keep["name"]):
            return False
        del dag_model.nodes[node.name]
        for inp in node.inputs:
            nm = inp.get("name")
            if nm in dag_model.initializers and not any(
                    i.get("name") == nm for n in dag_model.nodes.values()
                    for i in n.inputs):
                # Leave initializer pruning to the terminal sweep: dropping it
                # here could remove a weight another node still needs if the
                # graph has duplicate readers; the sweep proves it dead.
                pass
        return True

    _CSE_OPS = frozenset((
        "Expand", "Cast", "Concat", "Transpose", "Reshape", "Unsqueeze",
        "Squeeze", "Slice", "Gather", "Add", "Mul", "Sub", "Div", "Neg",
        "Sqrt", "Sin", "Cos", "Tanh", "Sigmoid", "Exp",
    ))

    @staticmethod
    def match_common_subexpression(dag_model):
        """DAG-level CSE for pure nodes with identical op/attrs/inputs.

        ORT and onnxoptimizer do this on the ONNX proto before the fusion
        passes; after those passes (and after GraphFp16 inserts declarations)
        duplicate Expands/Casts/Shape chains can survive. The key includes the
        resolved input shapes and dtypes so a different view never merges.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}
        sigs = {}
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type not in FusionOptimizer._CSE_OPS:
                continue
            if len(node.outputs) != 1:
                continue
            out_name = node.outputs[0]["name"]
            if out_name in graph_outputs:
                continue
            attrs = []
            for k, v in sorted((node.attributes or {}).items()):
                if k in ("vkop_host_shape",):
                    attrs.append((k, str(v)))
                elif isinstance(v, list):
                    attrs.append((k, tuple(v)))
                else:
                    attrs.append((k, str(v)))
            in_sig = []
            ok = True
            for i in node.inputs:
                nm = i.get("name")
                if nm in dag_model.initializers:
                    in_sig.append(("I", nm))
                    continue
                in_t = FusionOptimizer._elem_dtype_int(dag_model, nm)
                in_sh = tuple(i.get("shape") or [])
                in_sig.append(("T", nm, in_sh, in_t))
            key = (node.op_type, tuple(attrs), tuple(in_sig))
            first = sigs.get(key)
            if first is not None:
                matches.append({"node": node, "keep": first})
            else:
                sigs[key] = node
        return matches

    @staticmethod
    def fold_common_subexpression(dag_model, match) -> bool:
        node = match["node"]
        keep = match["keep"]
        if node.name not in dag_model.nodes or keep.name not in dag_model.nodes:
            return False
        if (node.op_type != keep.op_type
                or len(keep.outputs) != 1):
            return False
        if not FusionOptimizer._bypass_value(
                dag_model, node.outputs[0]["name"], keep.outputs[0]["name"]):
            return False
        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_redundant_cast(dag_model):
        matches = []

        # ONNX elem_type int <-> onnx2vkop graph-input dtype string. Cast's
        # `to` attribute is the ONNX elem_type int (1=float32, 10=float16, ...),
        # but dag_model.inputs carry a string dtype, so normalize both sides
        # to the int code before comparing.
        _DTYPE_STR_TO_INT = {
            "float32": 1, "uint8": 2, "int8": 3, "uint16": 4, "int16": 5,
            "int32": 6, "int64": 7, "bool": 9, "float16": 10, "float64": 11,
            "bfloat16": 16,
        }
        # Map a graph-input/initializer/producer-output dtype (str OR int) to
        # the ONNX elem_type int, or None if unknown.
        def _dtype_to_int(d):
            if d is None:
                return None
            if isinstance(d, int):
                return d
            if isinstance(d, str):
                return _DTYPE_STR_TO_INT.get(d)
            return None

        # Build a name -> elem_type-int lookup covering graph inputs AND
        # initializers AND node outputs, so a Cast whose input is a graph
        # input (e.g. RMSNorm's Cast(to=1) fed by the fp16 `inputs_embeds`)
        # resolves its input dtype instead of falling through to the old
        # "None + to=1 => redundant" heuristic (which wrongly deleted the
        # required fp16->fp32 upcast and collapsed the RMSNorm fp32 domain).
        name_to_dtype = {}
        for gi in getattr(dag_model, "inputs", []):
            name_to_dtype[gi["name"]] = _dtype_to_int(gi.get("dtype"))
        for init_name, init in getattr(dag_model, "initializers", {}).items():
            name_to_dtype[init_name] = (
                init.dtype if isinstance(getattr(init, "dtype", None), int)
                else _dtype_to_int(getattr(init, "dtype", None))
            )
        for other_node in dag_model.nodes.values():
            for out in other_node.outputs:
                if "name" in out:
                    name_to_dtype.setdefault(
                        out["name"], _dtype_to_int(out.get("dtype")))

        # 匹配单个冗余Cast（输入输出类型相同）
        for node in dag_model.nodes.values():
            if node.op_type == "Cast":
                input_name = node.inputs[0]["name"]
                input_dtype = name_to_dtype.get(input_name)
                output_dtype = node.attributes.get("to")

                if input_dtype is not None and input_dtype == output_dtype:
                    matches.append({"node": node, "type": "redundant_single"})
                    continue

                # input dtype genuinely unknown: do NOT assume to=1 is
                # redundant. The old heuristic deleted required fp16->fp32
                # upcasts (e.g. RMSNorm's leading Cast) and broke numerics.

        # 匹配连续的Cast，找到可以直接删除的Cast（因为后续Cast会覆盖它的效果）
        # 构建Cast链，找到可以被跳过的Cast节点
        for node in dag_model.nodes.values():
            if node.op_type == "Cast":
                output_name = node.outputs[0]["name"]

                # 查找下一个连接的Cast节点
                for other_node in dag_model.nodes.values():
                    if other_node.op_type == "Cast":
                        for inp in other_node.inputs:
                            if inp["name"] == output_name:
                                # 检查other_node的to类型是否与node的输入类型相同
                                # 如果是这样，那么node是多余的，因为other_node直接将node的输入类型转换为目标类型
                                first_input_name = node.inputs[0]["name"]
                                # 用共享的 name_to_dtype 表（覆盖 graph
                                # inputs/initializers/node outputs），避免
                                # graph-input-fed Cast 链查不到 dtype。
                                first_input_dtype = name_to_dtype.get(
                                    first_input_name)

                                second_output_dtype = other_node.attributes.get("to")

                                # 如果第一个Cast的输入类型与第二个Cast的输出类型相同，则第一个Cast是冗余的
                                if first_input_dtype and first_input_dtype == second_output_dtype:
                                    matches.append(
                                        {
                                            "redundant_node": node,  # 第一个Cast是冗余的
                                            "following_node": other_node,
                                            "type": "redundant_cast_then_cast",
                                        }
                                    )

        # 找到直接将数据转换为其自身类型的Cast（后续Cast覆盖前面的）
        all_cast_nodes = [node for node in dag_model.nodes.values() if node.op_type == "Cast"]

        # 遍历所有Cast节点，检查是否有后续Cast覆盖了它的转换
        for cast_node in all_cast_nodes:
            # 找到所有从这个Cast输出出来的路径
            output_name = cast_node.outputs[0]["name"]

            # 找到所有使用此输出的Cast节点
            connected_cast_nodes = []
            for node in all_cast_nodes:
                for inp in node.inputs:
                    if inp["name"] == output_name:
                        connected_cast_nodes.append(node)

            # 检查连接的Cast节点
            for connected_node in connected_cast_nodes:
                # 获取cast_node的输入类型（用共享查找表，覆盖 graph inputs）
                input_name = cast_node.inputs[0]["name"]
                input_dtype = name_to_dtype.get(input_name)

                # 获取connected_node的目标类型
                target_dtype = connected_node.attributes.get("to")

                # 如果cast_node的输入类型与connected_node的目标类型相同，则cast_node是冗余的
                if input_dtype and input_dtype == target_dtype:
                    matches.append(
                        {
                            "redundant_node": cast_node,
                            "following_node": connected_node,
                            "type": "redundant_cast_then_cast",
                        }
                    )
        print(f"Matched redundant casts: {len(matches)}")
        return matches

    @staticmethod
    def fold_redundant_cast(dag_model, match) -> bool:
        match_type = match["type"]

        if match_type == "redundant_single":
            node = match["node"]
            input_name = node.inputs[0]["name"]
            output_name = node.outputs[0]["name"]

            # 将后续节点的输入从output_name重定向到input_name
            # A Cast that produces a graph output hands that name to its
            # source instead, or stays when the source cannot be renamed
            # (_bypass_value).
            if not FusionOptimizer._bypass_value(dag_model, output_name,
                                                 input_name):
                return False

            # 删除此冗余节点
            to_remove_initializers = []
            for inp in node.inputs[1:]:
                if inp["name"] in dag_model.initializers:
                    to_remove_initializers.append(inp["name"])

            del dag_model.nodes[node.name]
            for init_name in to_remove_initializers:
                if init_name in dag_model.initializers:
                    del dag_model.initializers[init_name]

            return True

        elif match_type == "redundant_chain":
            first_node = match["first_node"]
            second_node = match["second_node"]

            initial_input_name = first_node.inputs[0]["name"]
            final_output_name = second_node.outputs[0]["name"]

            # 将使用最终输出的节点重定向到初始输入
            if not FusionOptimizer._bypass_value(
                    dag_model, final_output_name, initial_input_name):
                return False

            # 删除两个冗余的Cast节点
            del dag_model.nodes[first_node.name]
            del dag_model.nodes[second_node.name]

            return True

        return False

    @staticmethod
    def match_cast_cast_chain(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        for cast1 in dag_model.nodes.values():
            if cast1.op_type != "Cast":
                continue
            out1 = cast1.outputs[0]["name"]
            # 第一个 Cast 的唯一消费者也必须是 Cast（无其他分叉）
            cons = consumers.get(out1, [])
            if len(cons) != 1:
                continue
            cast2, _ = cons[0]
            if cast2.op_type != "Cast":
                continue
            # 互抵条件：cast1.to == cast2 的输入 dtype（即 B->A 回到 A）
            # 简化判定：cast1 的输入 dtype == cast2.to
            in1 = cast1.inputs[0]["name"]
            in1_dtype = FusionOptimizer._tensor_dtype(dag_model, in1)
            to2 = cast2.attributes.get("to")
            if in1_dtype is not None and to2 is not None and in1_dtype == to2:
                matches.append({"cast1": cast1, "cast2": cast2})
        return matches

    @staticmethod
    def fold_cast_cast_chain(dag_model, match) -> bool:
        c1, c2 = match["cast1"], match["cast2"]
        src = c1.inputs[0]["name"]   # 原 dtype A
        dst = c2.outputs[0]["name"]  # 末尾 dtype A
        if not FusionOptimizer._bypass_value(dag_model, dst, src):
            return False
        if c1.name in dag_model.nodes:
            del dag_model.nodes[c1.name]
        if c2.name in dag_model.nodes:
            del dag_model.nodes[c2.name]
        return True

    @staticmethod
    def match_fp32_softmax_island(dag_model):
        F16, F32 = 10, 1
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        matches = []
        for sm in dag_model.nodes.values():
            if sm.op_type != "Softmax" or len(sm.inputs) != 1 or len(sm.outputs) != 1:
                continue
            up = producer.get(sm.inputs[0]["name"])
            if up is None or up.op_type != "Cast" or up.attributes.get("to") != F32:
                continue
            if FusionOptimizer._tensor_dtype(dag_model, up.inputs[0]["name"]) != F16:
                continue
            up_cons = consumers.get(up.outputs[0]["name"], [])
            if len(up_cons) != 1 or up_cons[0][0].name != sm.name:
                continue
            sm_cons = consumers.get(sm.outputs[0]["name"], [])
            if len(sm_cons) != 1:
                continue
            down = sm_cons[0][0]
            if down.op_type != "Cast" or down.attributes.get("to") != F16:
                continue
            matches.append({"up": up, "softmax": sm, "down": down})
        print(f"Found {len(matches)} fp32 Softmax islands for potential fusion")
        return matches

    @staticmethod
    def fold_fp32_softmax_island(dag_model, match) -> bool:
        up, sm, down = match["up"], match["softmax"], match["down"]
        for n in (up, sm, down):
            if n.name not in dag_model.nodes:
                return False
        fused = Node(
            op_type="Softmax",
            name=sm.name,
            attributes=dict(sm.attributes),
            inputs=[up.inputs[0]],
            outputs=down.outputs[:],
        )
        del dag_model.nodes[up.name]
        del dag_model.nodes[down.name]
        dag_model.nodes[sm.name] = fused
        return True

    @staticmethod
    def match_fp32_router_island(dag_model):
        F16, F32 = 10, 1
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        matches = []
        for tk in dag_model.nodes.values():
            if tk.op_type != "TopK" or len(tk.outputs) != 2:
                continue
            sm = producer.get(tk.inputs[0]["name"])
            if (sm is None or sm.op_type != "Softmax" or len(sm.inputs) != 1
                    or len(sm.outputs) != 1):
                continue
            sm_cons = consumers.get(sm.outputs[0]["name"], [])
            if len(sm_cons) != 1 or sm_cons[0][0].name != tk.name:
                continue
            up = producer.get(sm.inputs[0]["name"])
            if up is None or up.op_type != "Cast" or up.attributes.get("to") != F32:
                continue
            if FusionOptimizer._tensor_dtype(dag_model, up.inputs[0]["name"]) != F16:
                continue
            up_cons = consumers.get(up.outputs[0]["name"], [])
            if len(up_cons) != 1 or up_cons[0][0].name != sm.name:
                continue
            v_cons = consumers.get(tk.outputs[0]["name"], [])
            if len(v_cons) != 1:
                continue
            down = v_cons[0][0]
            if down.op_type != "Cast" or down.attributes.get("to") != F16:
                continue
            if tk.outputs[0]["name"] in {o["name"] for o in dag_model.outputs}:
                continue
            matches.append({"up": up, "softmax": sm, "topk": tk, "down": down})
        print(f"Found {len(matches)} fp32 router islands for potential fusion")
        return matches

    @staticmethod
    def fold_fp32_router_island(dag_model, match) -> bool:
        up, sm, tk, down = (match["up"], match["softmax"], match["topk"],
                            match["down"])
        for n in (up, sm, tk, down):
            if n.name not in dag_model.nodes:
                return False
        probs = dict(sm.outputs[0], dtype=10)
        dag_model.nodes[sm.name] = Node(
            op_type="Softmax", name=sm.name, attributes=dict(sm.attributes),
            inputs=[up.inputs[0]], outputs=[probs])
        dag_model.nodes[tk.name] = Node(
            op_type="TopK", name=tk.name, attributes=dict(tk.attributes),
            inputs=[dict(probs)] + tk.inputs[1:],
            outputs=[down.outputs[0], tk.outputs[1]])
        del dag_model.nodes[up.name]
        del dag_model.nodes[down.name]
        return True

    @staticmethod
    def match_cast_wrapped_softmax(dag_model):
        return FusionOptimizer.match_post_unary_upcast(dag_model, "Softmax")

    @staticmethod
    def match_cast_wrapped_layernorm(dag_model):
        return FusionOptimizer.match_post_unary_upcast(dag_model, "LayerNormalization")

    @staticmethod
    def fold_cast_wrapped_softmax(dag_model, match) -> bool:
        return FusionOptimizer.fold_post_unary_upcast(dag_model, match)

    @staticmethod
    def fold_cast_wrapped_layernorm(dag_model, match) -> bool:
        return FusionOptimizer.fold_post_unary_upcast(dag_model, match)

    @staticmethod
    def match_aliasable_squeeze_unsqueeze(dag_model):
        """匹配所有 axes 可解析为常量、且输入 shape 完全 concrete 的 Squeeze/Unsqueeze。

        不再要求单消费者——fold 会把压缩后 shape 传播给全部下游输入，多分叉也安全。
        唯一排除：输出直接是 graph output（别名会改 graph 输出名，破坏契约）。

        关键：输入 shape 必须完全 concrete（无 -1 dynamic sentinel）。fold 通过把
        view 后的 shape 写进下游消费者的 recorded shape 字段来生效，但 runtime 的
        has_dyn 守卫一旦看到 recorded shape 里有 -1 就会跳过 reshape_view，于是下游
        读到的是输入的 live（view 前）shape —— rank 错位 → 广播错（rotary Expand
        [1,8,1,128]→[1,8,2,1,128] 被算成 [1,8,8,1,128]）。动态输入必须保留节点，
        让 runtime 的 Squeeze/Unsqueeze op 真正执行 view。
        """
        matches = []
        graph_outputs = {o["name"] for o in dag_model.outputs}
        for node in dag_model.nodes.values():
            if node.op_type not in ("Squeeze", "Unsqueeze"):
                continue
            axes = FusionOptimizer._axes_as_list(dag_model, node)
            if axes is None:
                continue
            # 输出不能是 graph output（别名会改外部可见名）
            if any(o["name"] in graph_outputs for o in node.outputs):
                continue
            # 输入 shape 必须完全 concrete：含 -1 dynamic sentinel 的不 fold
            in_shape = node.inputs[0].get("shape", [])
            if any(d == -1 for d in in_shape):
                continue
            matches.append({"node": node})
        return matches

    @staticmethod
    def fold_aliasable_squeeze_unsqueeze(dag_model, match) -> bool:
        """别名 Squeeze/Unsqueeze 输出到输入，并把压缩/扩展后 shape 传播给所有
        下游消费者的输入 shape 字段。删节点。"""
        node = match["node"]
        in_name = node.inputs[0]["name"]
        out_name = node.outputs[0]["name"]

        # 算出 view 后的 shape，用于传播给下游。
        in_shape = node.inputs[0].get("shape", [])
        axes = FusionOptimizer._axes_as_list(dag_model, node)
        if node.op_type == "Squeeze":
            new_shape = FusionOptimizer._compute_squeezed_shape(in_shape, axes)
        else:
            new_shape = FusionOptimizer._compute_unsqueezed_shape(in_shape, axes)

        # 别名：下游所有指向 out_name 的输入改指 in_name，并更新其 shape 为 view 后值。
        for n in dag_model.nodes.values():
            for inp in n.inputs:
                if inp["name"] == out_name:
                    inp["name"] = in_name
                    inp["shape"] = list(new_shape)

        # 同步把 graph output 里若引用了 out_name 也改指（上面已排除 graph output，
        # 但保险起见仍处理——理论上不会触发）。
        if node.name in dag_model.nodes:
            del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_nonzero_transpose_squeeze(dag_model):
        """NonZero -> Transpose(perm=[1,0] or default) -> Squeeze(axes=[1]).

        NonZero emits a [1, count] row vector for a 1-D input; the exporter
        then transposes it to [count, 1] and squeezes the trailing 1 to get
        the [count] row indices. Both are pure layout moves: the Squeeze can
        read the NonZero output directly if its axis becomes [0] and its
        recorded input is the [1, count] tensor. Deleting the Transpose saves
        a dispatch and keeps the shared axes initializer intact (a fresh
        initializer is written instead of mutating the shared one).
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}
        matches = []
        for n in dag_model.nodes.values():
            if n.op_type != "NonZero" or len(n.inputs) != 1 or len(n.outputs) != 1:
                continue
            n_out = n.outputs[0]["name"]
            nshape = n.outputs[0].get("shape") or []
            if len(nshape) != 2 or nshape[0] != 1:
                continue
            if n_out in graph_outputs:
                continue
            t = FusionOptimizer.single_consumer(dag_model, consumers, n_out)
            if t is None or t.op_type != "Transpose":
                continue
            if len(t.inputs) != 1 or len(t.outputs) != 1:
                continue
            if t.inputs[0]["name"] != n_out:
                continue
            perm = t.attributes.get("perm")
            if perm is not None and list(perm) != [1, 0]:
                continue
            t_out = t.outputs[0]["name"]
            tshape = t.outputs[0].get("shape") or []
            if len(tshape) != 2 or tshape[1] != 1:
                continue
            if t_out in graph_outputs:
                continue
            q = FusionOptimizer.single_consumer(dag_model, consumers, t_out)
            if q is None or q.op_type != "Squeeze":
                continue
            if len(q.inputs) not in (1, 2) or len(q.outputs) != 1:
                continue
            if q.inputs[0]["name"] != t_out:
                continue
            axes = FusionOptimizer._axes_as_list(dag_model, q)
            if axes is None:
                continue
            norm = sorted({(int(a) + 2 if int(a) < 0 else int(a))
                           for a in axes})
            if norm != [1]:
                continue
            # 2-input opset-13 form must have a constant initializer (already
            # implied by _axes_as_list returning a list); attr form has 1 input.
            matches.append({"nonzero": n, "transpose": t, "squeeze": q})
        return matches

    @staticmethod
    def fold_nonzero_transpose_squeeze(dag_model, match) -> bool:
        n = match["nonzero"]
        t = match["transpose"]
        q = match["squeeze"]
        if (n.name not in dag_model.nodes or t.name not in dag_model.nodes
                or q.name not in dag_model.nodes):
            return False
        n_out = n.outputs[0]["name"]
        t_out = t.outputs[0]["name"]
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}
        _, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        if n_out in graph_outputs or t_out in graph_outputs:
            return False
        if FusionOptimizer.single_consumer(dag_model, consumers, n_out) is not t:
            return False
        if FusionOptimizer.single_consumer(dag_model, consumers, t_out) is not q:
            return False
        if q.inputs[0]["name"] != t_out:
            return False
        axes = FusionOptimizer._axes_as_list(dag_model, q)
        if axes is None:
            return False

        if len(q.inputs) >= 2:
            # New initializer: the existing one is often shared with an
            # Unsqueeze (which must stay [1]); never mutate it.
            base = f"{q.name}_squeeze_axis0"
            new_name = base
            used_nodes = set(dag_model.nodes)
            suffix = 1
            while (new_name in dag_model.initializers
                   or new_name in used_nodes):
                new_name = f"{base}_{suffix}"
                suffix += 1
            dag_model.initializers[new_name] = numpy_helper.from_array(
                np.array([0], dtype=np.int64), new_name)
            q.inputs[1] = {"name": new_name, "shape": [1],
                           "dtype": TensorProto.INT64}
        else:
            q.attributes["axes"] = [0]
        q.inputs[0] = dict(n.outputs[0])
        del dag_model.nodes[t.name]
        return True

    @staticmethod
    def match_deepstack_scatter(dag_model):
        """Deepstack injection:
            Gather(X, idx, 0) + emb  ->  ScatterElements(X, Expand(Unsq(idx,1)),
                                                          updates, axis=0)

        `X` is [R, C], `idx` is [r] (NonZero-derived, unique), `emb` is
        [r, C]; the Expand indices repeat `idx[r]` across every column, so the
        overwrite writes `X[idx[r]] + emb[r]` into rows `idx[r]`. ONNX
        ScatterElements with `reduction="add"` computes exactly
        `X[idx[r], c] += updates[r, c]` -- with the updates being just `emb`,
        and the Gather + Add gone. Indices from NonZero are unique by
        construction, so add-reduction never double-counts.

        The Expand/Unsqueeze/idx chain is shared by all deepstack layers (CSE),
        so those nodes are kept and only the per-layer Gather and Add are
        deleted. Conservative: anything uncertain declines.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}
        matches = []
        for s in dag_model.nodes.values():
            if s.op_type != "ScatterElements":
                continue
            if len(s.inputs) != 3 or len(s.outputs) != 1:
                continue
            red = s.attributes.get("reduction")
            if red is not None and red not in ("none", b"none"):
                continue
            data_dict = s.inputs[0]
            dshape = data_dict.get("shape") or []
            if len(dshape) != 2:
                continue
            axis = s.attributes.get("axis", 0)
            if not isinstance(axis, int):
                continue
            if axis < 0:
                axis += 2
            if axis != 0:
                continue
            a = producer.get(s.inputs[2]["name"])
            if a is None or a.op_type != "Add":
                continue
            if len(a.inputs) != 2 or len(a.outputs) != 1 or a.attributes:
                continue
            a_out = a.outputs[0]["name"]
            if a_out in graph_outputs:
                continue
            if FusionOptimizer.single_consumer(dag_model, consumers, a_out) is not s:
                continue
            # Exactly one of A's inputs is a Gather; the other is the embedding.
            g = None
            emb = None
            gather_count = 0
            for inp in a.inputs:
                p = producer.get(inp["name"])
                if p is not None and p.op_type == "Gather":
                    gather_count += 1
                    g = p
                    continue
                emb = dict(inp)
            if gather_count != 1 or g is None or emb is None:
                continue
            if len(g.inputs) != 2 or len(g.outputs) != 1:
                continue
            if not set(g.attributes).issubset({"axis"}):
                continue
            if g.attributes.get("axis", 0) != 0:
                continue
            g_out = g.outputs[0]["name"]
            if g_out in graph_outputs:
                continue
            if FusionOptimizer.single_consumer(dag_model, consumers, g_out) is not a:
                continue
            if emb["name"] in (g_out, a_out):
                continue
            if g.inputs[0]["name"] != s.inputs[0]["name"]:
                continue
            gdata_shape = g.inputs[0].get("shape") or []
            if len(gdata_shape) != 2:
                continue
            g_idx = g.inputs[1]
            s_idx = s.inputs[1]
            if s_idx["name"] != g_idx["name"]:
                e = producer.get(s_idx["name"])
                if e is None or e.op_type != "Expand":
                    continue
                if len(e.inputs) < 1 or len(e.outputs) != 1:
                    continue
                u = producer.get(e.inputs[0]["name"])
                if u is None or u.op_type != "Unsqueeze":
                    continue
                if len(u.inputs) < 1 or len(u.outputs) != 1:
                    continue
                u_axes = FusionOptimizer._axes_as_list(dag_model, u)
                if u_axes is None:
                    continue
                ushape = u.outputs[0].get("shape") or []
                if len(ushape) != 2:
                    continue
                u_norm = sorted({(int(x) + 2 if int(x) < 0 else int(x))
                                 for x in u_axes})
                if u_norm != [1]:
                    continue
                if ushape[1] != 1:
                    continue
                if u.inputs[0]["name"] != g_idx["name"]:
                    continue
                eshape = e.outputs[0].get("shape") or []
                if len(eshape) != 2:
                    continue
                gidx_shape = g_idx.get("shape") or []
                if len(gidx_shape) >= 1 and gidx_shape[0] is not None:
                    g0 = gidx_shape[0]
                    if eshape[0] != -1 and g0 != -1 and eshape[0] != g0:
                        continue
                emb_shape = emb.get("shape") or []
                if len(emb_shape) == 2 and emb_shape[1] is not None:
                    e1 = eshape[1]
                    c1 = emb_shape[1]
                    if (isinstance(e1, int) and isinstance(c1, int)
                            and e1 >= 0 and c1 >= 0 and e1 != c1):
                        continue
            a_shape = a.outputs[0].get("shape") or []
            if (emb.get("shape") or []) != a_shape:
                continue
            if emb.get("dtype") != a.outputs[0].get("dtype"):
                continue
            g_dtype = g.outputs[0].get("dtype")
            if g_dtype is not None and emb.get("dtype") != g_dtype:
                continue
            matches.append({"scatter": s, "add": a, "gather": g,
                            "emb": dict(emb)})
        return matches

    @staticmethod
    def fold_deepstack_scatter(dag_model, match) -> bool:
        s = match["scatter"]
        a = match["add"]
        g = match["gather"]
        emb = match["emb"]
        if (s.name not in dag_model.nodes or a.name not in dag_model.nodes
                or g.name not in dag_model.nodes):
            return False
        a_out = a.outputs[0]["name"]
        g_out = g.outputs[0]["name"]
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}
        if a_out in graph_outputs or g_out in graph_outputs:
            return False
        _, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        if FusionOptimizer.single_consumer(dag_model, consumers, a_out) is not s:
            return False
        if FusionOptimizer.single_consumer(dag_model, consumers, g_out) is not a:
            return False
        if len(s.inputs) != 3 or s.inputs[2]["name"] != a_out:
            return False
        if emb["name"] in (a_out, g_out):
            return False
        if emb["name"] == s.outputs[0]["name"]:
            return False
        # Mutate in place: S keeps its name/outputs; only updates and reduction
        # change, then the now-dead Gather/Add are deleted.
        s.inputs[2] = dict(emb)
        s.attributes["reduction"] = "add"
        del dag_model.nodes[g.name]
        del dag_model.nodes[a.name]
        return True

    # ---- ScatterRowsAdd: fold the deepstack row-scatter chain ----
    @staticmethod
    def _sra_dtype(dag_model, td, name):
        """Normalize a tensor's element type to an ONNX enum int (or None)."""
        d = td.get("dtype") if isinstance(td, dict) else None
        if isinstance(d, (int, np.integer)):
            return int(d)
        if isinstance(d, str):
            m = {"float32": 1, "float64": 11, "float16": 10, "bfloat16": 16,
                 "int8": 3, "uint8": 2, "uint16": 4, "int16": 5,
                 "int32": 6, "int64": 7, "bool": 9}
            if d in m:
                return m[d]
        return FusionOptimizer._elem_dtype_int(dag_model, name)

    @staticmethod
    def _sra_shape_ok(shape, rank=None, allow_dynamic=True):
        if not isinstance(shape, (list, tuple)):
            return False
        if rank is not None and len(shape) != rank:
            return False
        for d in shape:
            if d is None:
                continue
            if not isinstance(d, (int, np.integer)):
                return False
            d = int(d)
            if d == 0:
                return False
            if d < -1:
                return False
            if d == -1 and not allow_dynamic:
                return False
        return True

    @staticmethod
    def _sra_dim_compat(a, b):
        """Dims agree when both are known positive, or either is dynamic."""
        def known(x):
            return isinstance(x, (int, np.integer)) and int(x) > 0
        if known(a) and known(b):
            return int(a) == int(b)
        return True

    @staticmethod
    def match_scatter_rows_add(dag_model):
        """Deepstack row scatter (after fold_deepstack_scatter):
            Add(X, Y) -> Reshape([-1, C]) -> ScatterElements(axis=0, add,
                data, Expand(Unsq(idx1d, 1), ...), updates) -> Reshape(data.shape)

        == ScatterRowsAdd(data[Add], idx1d, updates, inner=C) whose output has
        the Add's own shape. The scatter reads `data` flat as [rows, C]; the
        pre/post Reshapes are pure views, and the expanded [count, C] int64
        index tensor only repeats the 1-D row index. Folding all three into one
        op removes 6 Reshape nodes, the Expand dispatch and the 3 full data
        buffer copies (in-place when `data` has no other data consumer).
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        producers = FusionOptimizer.producer_of(dag_model)
        graph_outputs = {o.get("name")
                         for o in getattr(dag_model, "outputs", [])}
        graph_inputs = {i.get("name")
                        for i in getattr(dag_model, "inputs", [])}
        matches = []
        for s in dag_model.nodes.values():
            if s.op_type != "ScatterElements":
                continue
            if len(s.inputs) != 3 or len(s.outputs) != 1:
                continue
            if not set(s.attributes).issubset({"axis", "reduction"}):
                continue
            red = s.attributes.get("reduction")
            if red in (b"add",):
                red = "add"
            if red != "add":
                continue
            axis = s.attributes.get("axis", 0)
            if not isinstance(axis, (int, np.integer)):
                continue
            axis = int(axis)
            if axis < 0:
                axis += 2
            if axis != 0:
                continue

            # pre: Reshape(data -> [rows, inner]), single consumer s.
            pre = producer.get(s.inputs[0]["name"])
            if pre is None or pre.op_type != "Reshape":
                continue
            if len(pre.inputs) not in (1, 2) or len(pre.outputs) != 1:
                continue
            if len(pre.inputs) == 1 and \
                    "vkop_host_shape" not in pre.attributes:
                continue
            if not set(pre.attributes).issubset({"allowzero", "vkop_host_shape"}):
                continue
            if int(pre.attributes.get("allowzero", 0) or 0) != 0:
                continue
            pre_out = pre.outputs[0]["name"]
            if pre_out != s.inputs[0]["name"] or pre_out in graph_outputs:
                continue
            if FusionOptimizer.single_consumer(dag_model, consumers,
                                               pre_out) is not s:
                continue
            pre_shape = pre.outputs[0].get("shape") or []
            if not FusionOptimizer._sra_shape_ok(pre_shape, rank=2):
                continue

            # data: Add output, rank >= 2, same trailing width as pre.
            data_name = pre.inputs[0].get("name")
            if not data_name:
                continue
            a = producer.get(data_name)
            if a is None or a.op_type != "Add":
                continue
            if len(a.inputs) != 2 or len(a.outputs) != 1 or a.attributes:
                continue
            if a.outputs[0].get("name") != data_name:
                continue
            if data_name in graph_outputs or data_name in graph_inputs or \
                    data_name in dag_model.initializers:
                continue
            data_shape = a.outputs[0].get("shape") or []
            if len(data_shape) < 2:
                continue
            if not FusionOptimizer._sra_shape_ok(data_shape):
                continue
            pre_id = int(pre_shape[-1]) if isinstance(pre_shape[-1],
                                                      (int, np.integer)) \
                else None
            if pre_id is None or pre_id <= 0:
                continue
            did = int(data_shape[-1]) if isinstance(data_shape[-1],
                                                    (int, np.integer)) \
                else None
            if did is None or did <= 0 or did != pre_id:
                continue
            inner = did
            n_data = FusionOptimizer._numel(data_shape)
            n_pre = FusionOptimizer._numel(pre_shape)
            if n_data is not None and n_pre is not None and \
                    n_data != n_pre:
                continue
            data_dt = FusionOptimizer._sra_dtype(dag_model, a.outputs[0],
                                                 data_name)
            pre_dt = FusionOptimizer._sra_dtype(dag_model, pre.outputs[0],
                                                pre_out)
            if data_dt is not None and pre_dt is not None and \
                    data_dt != pre_dt:
                continue

            # post: Reshape(scatter_out -> data.shape), the only consumer.
            s_out = s.outputs[0]["name"]
            if s_out in graph_outputs:
                continue
            post = FusionOptimizer.single_consumer(dag_model, consumers, s_out)
            if post is None or post.op_type != "Reshape":
                continue
            if len(post.inputs) not in (1, 2) or len(post.outputs) != 1:
                continue
            if len(post.inputs) == 1 and \
                    "vkop_host_shape" not in post.attributes:
                continue
            if not set(post.attributes).issubset({"allowzero",
                                                  "vkop_host_shape"}):
                continue
            if int(post.attributes.get("allowzero", 0) or 0) != 0:
                continue
            if post.inputs[0].get("name") != s_out:
                continue
            post_shape = post.outputs[0].get("shape") or []
            if len(post_shape) != len(data_shape):
                continue
            if not FusionOptimizer._sra_shape_ok(post_shape):
                continue
            if any(not FusionOptimizer._sra_dim_compat(post_shape[k],
                                                       data_shape[k])
                   for k in range(len(data_shape))):
                continue
            n_post = FusionOptimizer._numel(post_shape)
            if n_data is not None and n_post is not None and n_data != n_post:
                continue
            s_out_shape = s.outputs[0].get("shape") or []
            n_sout = FusionOptimizer._numel(s_out_shape)
            if n_post is not None and n_sout is not None and \
                    n_post != n_sout:
                continue
            post_out = post.outputs[0]["name"]
            if post_out == data_name or post_out == s_out:
                continue
            post_dt = FusionOptimizer._sra_dtype(dag_model, post.outputs[0],
                                                 post_out)
            if data_dt is not None and post_dt is not None and \
                    data_dt != post_dt:
                continue

            # updates: [count, inner], same dtype as data.
            upd = s.inputs[2]
            upd_name = upd.get("name")
            if not upd_name or upd_name in (data_name, s_out, post_out):
                continue
            upd_shape = upd.get("shape") or []
            if not FusionOptimizer._sra_shape_ok(upd_shape, rank=2):
                continue
            upd_inner = upd_shape[1]
            if not isinstance(upd_inner, (int, np.integer)) or \
                    int(upd_inner) != inner:
                continue
            upd_dt = FusionOptimizer._sra_dtype(dag_model, upd, upd_name)
            if data_dt is not None and upd_dt is not None and \
                    data_dt != upd_dt:
                continue
            count_dim = upd_shape[0]

            # index chain: Expand(Unsqueeze(idx1d, [1]), [count, inner] ...)
            e = producer.get(s.inputs[1]["name"])
            if e is None or e.op_type != "Expand":
                continue
            if len(e.inputs) not in (1, 2) or len(e.outputs) != 1:
                continue
            if len(e.inputs) == 1 and "vkop_host_shape" not in e.attributes:
                continue
            if not set(e.attributes).issubset({"vkop_host_shape"}):
                continue
            if e.outputs[0].get("name") != s.inputs[1]["name"]:
                continue
            e_shape = e.outputs[0].get("shape") or []
            if not FusionOptimizer._sra_shape_ok(e_shape, rank=2):
                continue
            if e_shape[1] not in (-1, inner):
                continue
            if not FusionOptimizer._sra_dim_compat(e_shape[0], count_dim):
                continue
            e_dt = FusionOptimizer._sra_dtype(dag_model, e.outputs[0],
                                              e.outputs[0]["name"])
            if e_dt is not None and e_dt != 7:
                continue
            e_in = e.inputs[0]
            u = producer.get(e_in.get("name"))
            if u is not None and u.op_type == "Unsqueeze":
                if len(u.inputs) not in (1, 2) or len(u.outputs) != 1:
                    continue
                if not set(u.attributes).issubset({"axes"}):
                    continue
                if u.outputs[0].get("name") != e_in["name"]:
                    continue
                u_axes = FusionOptimizer._axes_as_list(dag_model, u)
                if u_axes is None:
                    continue
                try:
                    u_norm = sorted({(int(x) + 2 if int(x) < 0 else int(x))
                                     for x in u_axes})
                except (TypeError, ValueError):
                    continue
                if u_norm != [1]:
                    continue
                u_shape = u.outputs[0].get("shape") or []
                if not FusionOptimizer._sra_shape_ok(u_shape, rank=2):
                    continue
                if u_shape[1] != 1:
                    continue
                if not FusionOptimizer._sra_dim_compat(u_shape[0], count_dim):
                    continue
                u_dt = FusionOptimizer._sra_dtype(dag_model, u.outputs[0],
                                                  u.outputs[0]["name"])
                if u_dt is not None and u_dt != 7:
                    continue
                idx_in = dict(u.inputs[0])
                col_shape0 = u_shape[0]
            elif u is not None and u.op_type not in ("NonZero", "Squeeze",
                                                     "Gather", "Cast",
                                                     "Slice", "Range",
                                                     "Reshape", "Concat"):
                # Accept an Expand directly over an arbitrary 1-D producer only
                # when the input dict is still the [count, 1] unsqueezed view
                # (fold_aliasable_squeeze_unsqueeze may have rewritten the
                # Expand input to the pre-Unsqueeze tensor name with the view
                # shape). A known producer whose output is not 1-D is refused.
                continue
            else:
                # Unsqueeze folded away (single consumer): Expand's input is
                # the original tensor name carrying the [count, 1] view shape,
                # or a raw 1-D vector (rank-1 Expand is a no-op broadcast).
                e_in_shape = e_in.get("shape") or []
                if len(e_in_shape) == 2 and e_in_shape[1] == 1:
                    if not FusionOptimizer._sra_dim_compat(e_in_shape[0],
                                                           count_dim):
                        continue
                    idx_in = dict(e_in)
                    idx_in["shape"] = [e_in_shape[0]]
                    col_shape0 = e_in_shape[0]
                elif len(e_in_shape) == 1:
                    if not FusionOptimizer._sra_dim_compat(e_in_shape[0],
                                                           count_dim):
                        continue
                    idx_in = dict(e_in)
                    col_shape0 = e_in_shape[0]
                else:
                    continue
            idx_name = idx_in.get("name")
            if not idx_name:
                continue
            idx_prod = producers.get(idx_name)
            if idx_prod is not None:
                idx_td = dict(idx_prod[0].outputs[idx_prod[1]])
            else:
                idx_td = dict(idx_in)
            idx_shape = idx_td.get("shape") or []
            if not FusionOptimizer._sra_shape_ok(idx_shape, rank=1):
                continue
            if not FusionOptimizer._sra_dim_compat(idx_shape[0], count_dim):
                continue
            if not FusionOptimizer._sra_dim_compat(idx_shape[0], e_shape[0]):
                continue
            if not FusionOptimizer._sra_dim_compat(idx_shape[0], col_shape0):
                continue
            idx_dt = FusionOptimizer._sra_dtype(dag_model, idx_td, idx_name)
            if idx_dt is not None and idx_dt != 7:
                continue
            if idx_name in (data_name, s_out, post_out, upd_name):
                continue

            # in_place only when `data` has no consumer other than pre (plus
            # metadata-only Shape/Size readers).
            in_place = True
            pre_uses = 0
            for cn, _ci in consumers.get(data_name, []):
                if cn is pre:
                    pre_uses += 1
                    continue
                if cn.op_type in ("Shape", "Size"):
                    continue
                in_place = False
            if pre_uses != 1:
                in_place = False

            data_td = dict(a.outputs[0])
            upd_prod = producers.get(upd_name)
            if upd_prod is not None:
                upd_td = dict(upd_prod[0].outputs[upd_prod[1]])
            else:
                upd_td = dict(upd)
            matches.append({
                "scatter": s, "pre": pre, "post": post, "add": a,
                "data": data_td, "idx": idx_td, "updates": upd_td,
                "inner": inner, "in_place": in_place,
            })
        return matches

    @staticmethod
    def fold_scatter_rows_add(dag_model, match) -> bool:
        s = match["scatter"]
        pre = match["pre"]
        post = match["post"]
        if (s.name not in dag_model.nodes or pre.name not in dag_model.nodes
                or post.name not in dag_model.nodes):
            return False
        graph_outputs = {o.get("name")
                         for o in getattr(dag_model, "outputs", [])}
        data_name = match["data"]["name"]
        if data_name in graph_outputs:
            return False
        pre_out = pre.outputs[0]["name"]
        s_out = s.outputs[0]["name"]
        if pre_out in graph_outputs or s_out in graph_outputs:
            return False
        if s.inputs[0].get("name") != pre_out:
            return False
        if post.inputs[0].get("name") != s_out:
            return False
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        if FusionOptimizer.single_consumer(dag_model, consumers,
                                           pre_out) is not s:
            return False
        if FusionOptimizer.single_consumer(dag_model, consumers, s_out) is not post:
            return False
        if producer.get(data_name) is not match["add"]:
            return False
        # Re-check in_place against the live consumers (an earlier match's fold
        # could have added a reader).
        in_place = match["in_place"]
        if in_place:
            pre_uses = 0
            for cn, _ci in consumers.get(data_name, []):
                if cn is pre:
                    pre_uses += 1
                    continue
                if cn.op_type in ("Shape", "Size"):
                    continue
                in_place = False
            if pre_uses != 1:
                in_place = False
        post_out_td = dict(post.outputs[0])
        if post_out_td.get("name") == data_name:
            return False
        # Mutate the ScatterElements node in place. It keeps its name/outputs
        # contract via the post Reshape's output tensor name; pre/post are
        # pure view nodes and are deleted.
        s.op_type = "ScatterRowsAdd"
        s.inputs = [dict(match["data"]), dict(match["idx"]),
                    dict(match["updates"])]
        s.attributes = {"inner": int(match["inner"]), "reduction": "add"}
        if in_place:
            s.attributes["in_place"] = True
        s.outputs = [post_out_td]
        del dag_model.nodes[pre.name]
        del dag_model.nodes[post.name]
        return True

    # ---- SinCos: fold duplicate-Concat + Cos/Sin into one dual-output op ----
    @staticmethod
    def _sincos_axis_last(node, input_shape, out_shape):
        ax = node.attributes.get("axis", 0)
        if isinstance(ax, bytes):
            ax = ax.decode()
        try:
            ax = int(ax)
        except (TypeError, ValueError):
            return False
        if ax == -1 or ax == 0xFFFFFFFF:
            return True
        rank = len(out_shape) if isinstance(out_shape, (list, tuple)) else 0
        if rank == 0 and isinstance(input_shape, (list, tuple)):
            rank = len(input_shape)
        if rank <= 0:
            return False
        if ax < 0:
            ax += rank
        return ax == rank - 1

    @staticmethod
    def _sincos_other_scalar_one(dag_model, node, name):
        if node.op_type != "Mul" or len(node.inputs) != 2:
            return False
        other = node.inputs[0] if node.inputs[1].get("name") == name \
            else node.inputs[1]
        return FusionOptimizer._const_scalar_value(
            dag_model, other.get("name")) == 1.0

    @staticmethod
    def _sincos_walk_branch(dag_model, producer, consumers, graph_outputs,
                            base, allow_cast):
        """Follow an optional single-consumer Mul(*1.0) / Cast(to float) chain
        after a Cos/Sin node. Returns (terminal_node, terminal_td, chain) or
        None when a consumer makes the branch non-foldable."""
        chain = []
        cur_node = base
        cur_td = base.outputs[0]
        for _ in range(3):
            out_name = cur_td.get("name")
            if out_name in graph_outputs:
                break
            cs = consumers.get(out_name, [])
            if len(cs) != 1:
                break
            nxt = cs[0][0]
            if nxt.op_type == "Mul" and len(nxt.inputs) == 2 and \
                    len(nxt.outputs) == 1 and \
                    FusionOptimizer._sincos_other_scalar_one(
                        dag_model, nxt, out_name):
                chain.append(nxt)
                cur_node, cur_td = nxt, nxt.outputs[0]
                continue
            if allow_cast and nxt.op_type == "Cast" and \
                    len(nxt.inputs) == 1 and len(nxt.outputs) == 1:
                to = nxt.attributes.get("to")
                if isinstance(to, bytes):
                    to = to.decode()
                try:
                    to = int(to)
                except (TypeError, ValueError):
                    return None
                if to not in (1, 10, 16):
                    return None
                chain.append(nxt)
                cur_node, cur_td = nxt, nxt.outputs[0]
                continue
            # A non-Mul/Cast consumer (or several readers, or a graph output)
            # is downstream of the branch: the SinCos output is the tensor this
            # node already produces, and the reader is left untouched.
            break
        return cur_node, cur_td, chain

    @staticmethod
    def match_sincos(dag_model):
        """Concat([x]*repeat, axis=-1) -> Cos/Sin (optionally through a
        single-consumer Mul(*1.0) and/or Cast to float) becomes one dual-output
        SinCos op:

          phase mode:  SinCos(x, repeat=N) -> [cos, sin]
          table mode:  SinCos(int64 positions, fp32 M, repeat=N) -> [cos, sin]
            when x = MatMul(Transpose(Cast(positions, fp32), [1,2,0]), M)
            with M an fp32 [sections, half] initializer.

        The duplicate Concat is absorbed (SinCos repeats the output columns
        itself) and the two trig dispatches become one.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o.get("name")
                         for o in getattr(dag_model, "outputs", [])}
        matches = []
        for cat in list(dag_model.nodes.values()):
            if cat.op_type != "Concat" or len(cat.outputs) != 1:
                continue
            if len(cat.inputs) < 2:
                continue
            x0 = cat.inputs[0]
            x_name = x0.get("name")
            if not x_name or any(i.get("name") != x_name
                                 for i in cat.inputs):
                continue
            cat_out = cat.outputs[0]
            cat_name = cat_out.get("name")
            if cat_name in graph_outputs:
                continue
            if not FusionOptimizer._sincos_axis_last(
                    cat, x0.get("shape"), cat_out.get("shape")):
                continue
            cs = consumers.get(cat_name, [])
            if len(cs) != 2:
                continue
            c_nodes = [c for c, _i in cs]
            ops = sorted(c.op_type for c in c_nodes)
            if ops != ["Cos", "Sin"]:
                continue
            if any(len(c.inputs) != 1 or len(c.outputs) != 1 or
                   c.inputs[0].get("name") != cat_name for c in c_nodes):
                continue
            repeat = len(cat.inputs)
            cos_node = next(c for c in c_nodes if c.op_type == "Cos")
            sin_node = next(c for c in c_nodes if c.op_type == "Sin")

            # Table mode detection: x = MatMul(Transpose(Cast(pos, f32)),
            # M_fp32_init).
            mm = producer.get(x_name)
            table = None
            if mm is not None and mm.op_type == "MatMul" and \
                    len(mm.inputs) == 2 and len(mm.outputs) == 1 and \
                    x_name not in graph_outputs and \
                    consumers.get(x_name) and \
                    all(c is cat for c, _i in consumers.get(x_name, ())):
                a_td, m_td = mm.inputs[0], mm.inputs[1]
                m_init = dag_model.initializers.get(m_td.get("name"))
                trans = producer.get(a_td.get("name"))
                if (m_init is not None and int(m_init.data_type) == 1 and
                        len(m_init.dims) == 2 and
                        trans is not None and trans.op_type == "Transpose" and
                        len(trans.inputs) == 1 and len(trans.outputs) == 1 and
                        trans.outputs[0].get("name") == a_td.get("name") and
                        FusionOptimizer.single_consumer(
                            dag_model, consumers, a_td.get("name")) is mm):
                    perm = trans.attributes.get("perm")
                    if isinstance(perm, bytes):
                        perm = perm.decode()
                    cast = producer.get(trans.inputs[0].get("name"))
                    if (list(perm or []) == [1, 2, 0] and cast is not None
                            and cast.op_type == "Cast" and
                            len(cast.inputs) == 1 and
                            len(cast.outputs) == 1 and
                            FusionOptimizer.single_consumer(
                                dag_model, consumers,
                                cast.outputs[0].get("name")) is trans):
                        to = cast.attributes.get("to")
                        if isinstance(to, bytes):
                            to = to.decode()
                        try:
                            to = int(to)
                        except (TypeError, ValueError):
                            to = None
                        pos_td = cast.inputs[0]
                        pos_dt = FusionOptimizer._sra_dtype(
                            dag_model, pos_td, pos_td.get("name"))
                        if to == 1 and pos_dt == 7 and \
                                cast.outputs[0].get("name") not in graph_outputs:
                            table = {
                                "matmul": mm, "transpose": trans,
                                "cast": cast, "pos": pos_td, "M": m_td,
                            }
                        else:
                            mm = None
                    else:
                        mm = None
                else:
                    mm = None

            if table is not None:
                # Table mode allows optional Cast terminals.
                cb = FusionOptimizer._sincos_walk_branch(
                    dag_model, producer, consumers, graph_outputs, cos_node,
                    True)
                sb = FusionOptimizer._sincos_walk_branch(
                    dag_model, producer, consumers, graph_outputs, sin_node,
                    True)
                if cb is None or sb is None:
                    continue
                cos_term, cos_td, cos_chain = cb
                sin_term, sin_td, sin_chain = sb
                if cos_td.get("name") == sin_td.get("name"):
                    continue
                # The two terminal nodes must be distinct and not the same
                # tensor node; their outputs must not be graph-shared.
                if cos_term is sin_term:
                    continue
                dt_c = FusionOptimizer._sra_dtype(
                    dag_model, cos_td, cos_td.get("name"))
                dt_s = FusionOptimizer._sra_dtype(
                    dag_model, sin_td, sin_td.get("name"))
                if dt_c not in (1, 10, 16) or dt_c != dt_s:
                    continue
                matches.append({
                    "mode": "table", "concat": cat, "x": x0,
                    "cos_node": cos_node, "sin_node": sin_node,
                    "cos_term": cos_term, "sin_term": sin_term,
                    "cos_td": cos_td, "sin_td": sin_td,
                    "cos_chain": cos_chain, "sin_chain": sin_chain,
                    "repeat": repeat, "table": table,
                })
                continue

            # Phase mode: no Cast anywhere on the branch (the phase-mode
            # outputs share the input dtype), Mul(*1.0) allowed.
            if mm is not None:
                # MatMul without the cast/transpose pattern: leave alone only
                # if it is not a table; phase mode is still valid for any x,
                # so fall through.
                pass
            cb = FusionOptimizer._sincos_walk_branch(
                dag_model, producer, consumers, graph_outputs, cos_node,
                False)
            sb = FusionOptimizer._sincos_walk_branch(
                dag_model, producer, consumers, graph_outputs, sin_node,
                False)
            if cb is None or sb is None:
                continue
            cos_term, cos_td, cos_chain = cb
            sin_term, sin_td, sin_chain = sb
            if cos_term is sin_term or \
                    cos_td.get("name") == sin_td.get("name"):
                continue
            dt_x = FusionOptimizer._sra_dtype(dag_model, x0, x_name)
            dt_c = FusionOptimizer._sra_dtype(
                dag_model, cos_td, cos_td.get("name"))
            dt_s = FusionOptimizer._sra_dtype(
                dag_model, sin_td, sin_td.get("name"))
            if dt_x not in (1, 10, 16) or dt_c != dt_x or dt_s != dt_x:
                continue
            # Static shape compatibility: same rank, last dim * repeat.
            xs = x0.get("shape")
            cs_ = cos_td.get("shape")
            ss_ = sin_td.get("shape")
            if isinstance(xs, (list, tuple)) and len(xs) >= 1 and \
                    isinstance(cs_, (list, tuple)) and len(cs_) != len(xs):
                continue
            if isinstance(cs_, (list, tuple)) and \
                    isinstance(ss_, (list, tuple)) and len(cs_) != len(ss_):
                continue
            if isinstance(xs, (list, tuple)) and len(xs) >= 1 and \
                    isinstance(cs_, (list, tuple)) and len(cs_) >= 1:
                xl, cl = xs[-1], cs_[-1]
                if isinstance(xl, int) and xl > 0 and \
                        isinstance(cl, int) and cl > 0 and \
                        cl != xl * repeat:
                    continue
            matches.append({
                "mode": "phase", "concat": cat, "x": x0,
                "cos_node": cos_node, "sin_node": sin_node,
                "cos_term": cos_term, "sin_term": sin_term,
                "cos_td": cos_td, "sin_td": sin_td,
                "cos_chain": cos_chain, "sin_chain": sin_chain,
                "repeat": repeat,
            })
        return matches

    @staticmethod
    def fold_sincos(dag_model, match) -> bool:
        cat = match["concat"]
        if cat.name not in dag_model.nodes:
            return False
        cos_term = match["cos_term"]
        sin_term = match["sin_term"]
        if cos_term.name not in dag_model.nodes or \
                sin_term.name not in dag_model.nodes:
            return False
        graph_outputs = {o.get("name")
                         for o in getattr(dag_model, "outputs", [])}
        cos_td = dict(match["cos_td"])
        sin_td = dict(match["sin_td"])
        if cos_td.get("name") in graph_outputs and \
                sin_td.get("name") in graph_outputs and \
                cos_td.get("name") == sin_td.get("name"):
            return False
        dead = [cat, match["cos_node"], match["sin_node"]] + \
            list(match["cos_chain"]) + list(match["sin_chain"])
        if match["mode"] == "table":
            t = match["table"]
            dead += [t["matmul"], t["transpose"], t["cast"]]
            inputs = [dict(t["pos"]), dict(t["M"])]
        else:
            inputs = [dict(match["x"])]
        # Mutate the cos terminal node in place (keeps a node name that other
        # passes may have seen) and delete everything else in the chain.
        cos_term.op_type = "SinCos"
        cos_term.inputs = inputs
        cos_term.outputs = [cos_td, sin_td]
        cos_term.attributes = {"repeat": int(match["repeat"])}
        for n in dead:
            if n.name == cos_term.name:
                continue
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.build_dependencies()
        return True

    @staticmethod
    def match_unsqueeze(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Unsqueeze":
                if (
                    len(node.inputs) >= 1
                    and len(node.outputs) >= 1
                    and node.inputs[0]["shape"] == node.outputs[0]["shape"]
                ):
                    matches.append({"node": node})
        return matches

    @staticmethod
    def fold_unsqueeze(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_squeeze(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Squeeze":
                if (
                    len(node.inputs) >= 1
                    and len(node.outputs) >= 1
                    and node.inputs[0]["shape"] == node.outputs[0]["shape"]
                ):
                    matches.append({"node": node})
        return matches

    @staticmethod
    def fold_squeeze(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_redundant_reshape(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Reshape":
                if (
                    len(node.inputs) >= 1
                    and len(node.outputs) >= 1
                    and node.inputs[0]["shape"] == node.outputs[0]["shape"]
                ):
                    matches.append({"node": node})
        return matches

    @staticmethod
    def fold_redundant_reshape(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        to_remove_initializers = []
        for inp in node.inputs[1:]:
            if inp["name"] in dag_model.initializers:
                to_remove_initializers.append(inp["name"])

        del dag_model.nodes[node.name]
        for init_name in to_remove_initializers:
            del dag_model.initializers[init_name]

        return True

    @staticmethod
    def match_redundant_shape(dag_model):
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        initializer_names = set(getattr(dag_model, "initializers", {}))

        groups: Dict[str, List] = {}
        for node in dag_model.nodes.values():
            if node.op_type != "Shape" or len(node.inputs) != 1 or len(node.outputs) != 1:
                continue
            in_name = node.inputs[0]["name"]
            out_name = node.outputs[0]["name"]
            if not in_name or not out_name:
                continue
            # Never delete a node that produces a graph output, and stay
            # explicitly inside the int64 domain (Shape is int64 by
            # definition; a mis-typed graph must not merge across dtypes).
            if out_name in graph_outputs or out_name in initializer_names:
                continue
            if node.outputs[0].get("dtype") != 7:
                continue
            groups.setdefault(in_name, []).append(node)

        matches = []
        for in_name, nodes in groups.items():
            if len(nodes) < 2:
                continue
            canonical = nodes[0]
            duplicates = [n for n in nodes[1:]
                          if n.name in dag_model.nodes
                          and n.outputs[0]["name"] != in_name]
            if not duplicates:
                continue
            matches.append({"canonical": canonical, "duplicates": duplicates})
        return matches

    @staticmethod
    def fold_redundant_shape(dag_model, match) -> bool:
        canonical = match["canonical"]
        if canonical.name not in dag_model.nodes:
            return False
        canon_out = canonical.outputs[0]["name"]
        changed = False
        for dup in match["duplicates"]:
            if dup.name not in dag_model.nodes:
                continue
            dup_out = dup.outputs[0]["name"]
            # Rebind every consumer of the duplicate's shape vector onto the
            # canonical one, then drop the duplicate.
            if dup_out != canon_out:
                for other in dag_model.nodes.values():
                    if other.name == dup.name:
                        continue
                    for inp in other.inputs:
                        if inp["name"] == dup_out:
                            inp["name"] = canon_out
            del dag_model.nodes[dup.name]
            changed = True
        return changed

    @staticmethod
    def match_expand_negone_guard(dag_model):
        producer, _ = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        initializers = getattr(dag_model, "initializers", {})

        nonneg_cache = {}

        def is_nonneg(tname, visiting=None):
            """tname 的值是否被证明逐元素 ≥0（shape 值域）。证不出即否。"""
            if tname in nonneg_cache:
                return nonneg_cache[tname]
            if visiting is None:
                visiting = set()
            if tname in visiting:
                return False  # 环 → 保守 UNKNOWN
            visiting = visiting | {tname}
            res = False
            node = producer.get(tname)
            if node is None:
                if tname in initializers:
                    arr = numpy_helper.to_array(initializers[tname])
                    # 数值 dtype 均可（int/float）：值是字面量，>=0 即非负
                    res = (arr.dtype.kind in "iuf" and arr.size > 0
                           and bool((arr >= 0).all()))
                # graph 输入等其他来源 → UNKNOWN
            elif node.op_type == "Shape":
                res = True  # 张量维度定义非负
            elif node.op_type == "Concat":
                res = all(is_nonneg(i["name"], visiting)
                          for i in node.inputs if i["name"])
            elif node.op_type in FusionOptimizer._VALUE_FROM_INPUT0_OPS:
                res = is_nonneg(node.inputs[0]["name"], visiting)
            elif node.op_type == "Constant":
                arr = node.attributes.get("value")
                res = (isinstance(arr, np.ndarray) and arr.dtype.kind in "iuf"
                       and arr.size > 0 and bool((arr >= 0).all()))
            nonneg_cache[tname] = res
            return res

        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "Where" or len(node.inputs) != 3:
                continue
            out_name = node.outputs[0]["name"]
            if not out_name or out_name in graph_outputs:
                continue
            cond = producer.get(node.inputs[0]["name"])
            if cond is None or cond.op_type != "Equal" or len(cond.inputs) != 2:
                continue
            neg_name = shape_name = None
            for inp in cond.inputs:
                nm = inp["name"]
                arr = FusionOptimizer._guard_const_array(nm, dag_model, producer)
                if (arr is not None and arr.dtype.kind in "iuf" and arr.size > 0
                        and bool((arr < 0).all())):
                    neg_name = nm
                elif not shape_name:
                    shape_name = nm
            if neg_name is None or shape_name is None:
                continue
            if not is_nonneg(shape_name):
                continue
            matches.append({"where": node, "equal": cond,
                            "y_name": node.inputs[2]["name"]})
        return matches

    @staticmethod
    def fold_expand_negone_guard(dag_model, match) -> bool:
        where = match["where"]
        if where.name not in dag_model.nodes:
            return False
        out_name = where.outputs[0]["name"]
        y_name = match["y_name"]
        # Where 的消费者全部改接 Y（Equal 恒 False → Where ≡ Y）
        _, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        for consumer, idx in consumers.get(out_name, []):
            consumer.inputs[idx]["name"] = y_name
        del dag_model.nodes[where.name]
        # Equal 无剩余消费者（且非图输出）才删；否则留给 prune
        equal = match["equal"]
        if equal.name in dag_model.nodes:
            equal_out = equal.outputs[0]["name"]
            graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
            still_used = (equal_out in graph_outputs
                          or any(inp["name"] == equal_out
                                 for n in dag_model.nodes.values()
                                 for inp in n.inputs))
            if not still_used:
                del dag_model.nodes[equal.name]
        return True

    @staticmethod
    def match_repeat_kv_expand(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}

        def sole_consumer(out_name, expected):
            lst = consumers.get(out_name, [])
            return len(lst) == 1 and lst[0][0].name == expected.name

        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "MatMul" or len(node.inputs) < 2:
                continue
            a_dict, b_dict = node.inputs[0], node.inputs[1]
            ashape = a_dict.get("shape")
            rshape = b_dict.get("shape")
            # An input whose rank is not known yet (a deferred weight, a tensor
            # a previous pass produced without metadata) simply cannot be this
            # pattern; `[]` mirrors how the other rank-4 guards read an absent
            # shape and falls out at the same `continue`.
            ashape, rshape = ashape or [], rshape or []
            if len(ashape) != 4 or len(rshape) != 4:
                continue
            # B 侧链：R(Reshape) ← E(Expand) ← U(Unsqueeze) ← X，逐环单消费者
            r_node = producer.get(b_dict["name"])
            if (r_node is None or r_node.op_type != "Reshape"
                    or b_dict["name"] in graph_outputs
                    or not sole_consumer(b_dict["name"], node)):
                continue
            e_node = producer.get(r_node.inputs[0]["name"])
            if e_node is None or e_node.op_type != "Expand":
                continue
            e_out = e_node.outputs[0]["name"]
            if e_out in graph_outputs or not sole_consumer(e_out, r_node):
                continue
            u_node = producer.get(e_node.inputs[0]["name"])
            if u_node is None or u_node.op_type != "Unsqueeze":
                continue
            u_out = u_node.outputs[0]["name"]
            if u_out in graph_outputs or not sole_consumer(u_out, e_node):
                continue
            x_dict = u_node.inputs[0]
            xshape = x_dict.get("shape")
            ushape = u_node.outputs[0].get("shape")
            eshape = e_node.outputs[0].get("shape")
            if len(xshape or ()) != 4 or len(ushape or ()) != 5 or len(eshape or ()) != 5:
                continue
            hkv = xshape[1]
            if hkv in (-1, 0):
                continue
            # U = X 在轴 2 插 1（-1 动态轴按逐位相等核对）
            if not (ushape[0] == xshape[0] and ushape[1] == xshape[1]
                    and ushape[2] == 1 and ushape[3] == xshape[2]
                    and ushape[4] == xshape[3]):
                continue
            # E 与 U 除轴 2 外同形。E[2] 注解可为 -1（target shape 走动态
            # Concat 链，转换期解析不出 rep）——rep 改由 R/A 侧静态 head 数
            # 唯一确定：Reshape 元素数守恒要求 8*E[2] = R[1]，MatMul 批广播
            # 要求 A[1] = R[1]，故 rep = R[1]/hkv = A[1]/hkv。
            if not (eshape[0] == ushape[0] and eshape[1] == ushape[1]
                    and eshape[3] == ushape[3] and eshape[4] == ushape[4]):
                continue
            # R 轴结构：(b, hkv*rep, S, D)
            if not (rshape[0] == xshape[0] and rshape[2] == xshape[2]
                    and rshape[3] == xshape[3]):
                continue
            # rep 静态来源取交集（存在即须一致且 >=2；至少一处静态可证）
            reps = []
            if eshape[2] != -1:
                reps.append(eshape[2])
            if rshape[1] != -1:
                if rshape[1] % hkv != 0:
                    continue
                reps.append(rshape[1] // hkv)
            if ashape[1] != -1:
                if ashape[1] % hkv != 0:
                    continue
                reps.append(ashape[1] // hkv)
            if (not reps or reps[0] < 2
                    or any(r != reps[0] for r in reps)):
                continue
            if x_dict["dtype"] != b_dict["dtype"]:
                continue
            matches.append({
                "mm": node,
                "x_dict": dict(x_dict),
                "chain": [r_node, e_node, u_node],
            })
        return matches

    @staticmethod
    def fold_repeat_kv_expand(dag_model, match) -> bool:
        mm = match["mm"]
        if mm.name not in dag_model.nodes:
            return False
        # B 侧整体改接 X 的输出 dict（A 侧不动）；grouped 复制语义由
        # runtime 的 host lead 维检测 + shader bmap 接管
        mm.inputs[1] = match["x_dict"]
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        _, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        for nd in match["chain"]:
            if nd.name not in dag_model.nodes:
                continue
            out = nd.outputs[0]["name"]
            # 匹配时已验单消费者，此处必为孤儿；防御式保留仍有消费者的节点。
            # consumers 表是 rewiring 后一次性算的，链内下游（R）先删后，
            # 上游（E/U）名下仍挂着已出图的消费者——按「仍在图中」过滤后再判。
            if out in graph_outputs or any(
                    c.name in dag_model.nodes
                    for c, _ in consumers.get(out, [])):
                continue
            del dag_model.nodes[nd.name]
        return True

    @staticmethod
    def match_broadcast_expand(dag_model):
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers[i["name"]].append(n)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])
                         if isinstance(o, dict)}

        def static(shape):
            return (shape is not None and len(shape) > 0
                    and all(isinstance(d, int) and d > 0 for d in shape))

        matches = []
        for ex in dag_model.nodes.values():
            if ex.op_type != "Expand" or len(ex.outputs) != 1:
                continue
            src, out = ex.inputs[0], ex.outputs[0]
            if out["name"] in graph_outputs:
                continue
            s_in, s_out = src.get("shape"), out.get("shape")
            if not (static(s_in) and static(s_out)):
                continue
            readers = consumers.get(out["name"], [])
            if not readers:
                continue
            ok = True
            for r in readers:
                if (r.op_type not in FusionOptimizer._BROADCAST_BINARY
                        or len(r.inputs) != 2 or len(r.outputs) != 1):
                    ok = False
                    break
                if r.inputs[0]["name"] == r.inputs[1]["name"]:
                    ok = False
                    break
                other = r.inputs[1] if r.inputs[0]["name"] == out["name"] \
                    else r.inputs[0]
                s_other, s_r = other.get("shape"), r.outputs[0].get("shape")
                if not (static(s_other) and static(s_r)):
                    ok = False
                    break
                # Dropping the Expand must not change what the reader
                # produces: the broadcast of its two operands without the
                # Expand still has to be the reader's output shape.
                try:
                    b = list(np.broadcast_shapes(tuple(s_other), tuple(s_in)))
                except ValueError:
                    ok = False
                    break
                if b != list(s_r):
                    ok = False
                    break
            if ok:
                matches.append({"expand": ex, "readers": readers})
        return matches

    @staticmethod
    def fold_broadcast_expand(dag_model, match) -> bool:
        ex = match["expand"]
        if ex.name not in dag_model.nodes:
            return False
        src, out_name = ex.inputs[0], ex.outputs[0]["name"]
        for r in match["readers"]:
            r.inputs = [dict(src) if i["name"] == out_name else i
                        for i in r.inputs]
        del dag_model.nodes[ex.name]
        return True

    @staticmethod
    def match_unit_axis_transpose(dag_model):
        matches = []
        for t in dag_model.nodes.values():
            if t.op_type != "Transpose" or len(t.inputs) != 1:
                continue
            shape = t.inputs[0].get("shape")
            out_shape = t.outputs[0].get("shape")
            perm = t.attributes.get("perm")
            if not shape or not out_shape or perm is None:
                continue
            if not all(isinstance(d, int) and d > 0 for d in shape):
                continue
            perm = [int(p) for p in perm]
            if sorted(perm) != list(range(len(shape))) or perm == sorted(perm):
                continue
            moved = [p for p in perm if shape[p] != 1]
            if moved != sorted(moved):
                continue
            if [shape[p] for p in perm] != list(out_shape):
                continue
            matches.append({"node": t})
        return matches

    @staticmethod
    def fold_unit_axis_transpose(dag_model, match) -> bool:
        t = match["node"]
        if t.name not in dag_model.nodes:
            return False
        out = t.outputs[0]
        shape_name = f"{t.name}_unit_reshape_shape"
        dag_model.initializers[shape_name] = numpy_helper.from_array(
            np.array(out["shape"], dtype=np.int64), shape_name)
        dag_model.nodes[t.name] = Node(
            op_type="Reshape",
            name=t.name,
            attributes={},
            inputs=[t.inputs[0], {"name": shape_name,
                                  "shape": [len(out["shape"])],
                                  "dtype": TensorProto.INT64}],
            outputs=t.outputs[:],
        )
        return True

    @staticmethod
    def match_unsqueeze_eliminate(dag_model):
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                name = i["name"] if isinstance(i, dict) else i
                consumers.setdefault(name, []).append(n)
        import onnx.numpy_helper as _nh
        matches = []
        for u_node in list(dag_model.nodes.values()):
            if u_node.op_type != "Unsqueeze":
                continue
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
                            axes_arr = _nh.to_array(axes_init)
                            axes = axes_arr.flatten().tolist()
                        except Exception:
                            axes = None
            if not isinstance(axes, list) or len(axes) != 1:
                continue
            u_out = (u_node.outputs[0]["name"] if isinstance(u_node.outputs[0], dict)
                     else u_node.outputs[0])
            cs = consumers.get(u_out, [])
            if not cs:
                continue
            # All consumers must be the same op type (so fold logic is uniform)
            ctype = cs[0].op_type
            if any(c.op_type != ctype for c in cs):
                continue
            # 升秩 Unsqueeze 删掉之后，消费者读到的是 view **前**的秩（fold 只能
            # 改输入名，改不了生产者的 live shape），所以只有「证明不拿输入秩做
            # 文章」的消费者能折叠。默认拒绝（fail closed）：新 op 要人工确认。
            #   - 逐元素一元 op：out = in 的 shape，只搬数，秩对结果无影响；
            #   - Concat：见下面的轴序条件；
            #   - 其余（Expand 右对齐广播、Gather/ScatterND 用 shape[-1] 当轴/元组
            #     长度、Reshape/Shape/Slice/Reduce/Transpose 读秩……）静默算错，
            #     节点留给 runtime 的 SqueezeUnsqueeze —— 它现在是纯 GPU 别名，
            #     不读回，成本近乎为零。
            if ctype not in FusionOptimizer._UNSQUEEZE_RANK_TRANSPARENT:
                if ctype != "Concat":
                    continue
                # 只有「插入轴严格晚于拼接轴」才安全：那时 Concat 的 axis 在
                # view 前后指向同一个维，输出字节的先后顺序也不变。插入轴等于
                # 或早于拼接轴，axis 会指到隔壁维 —— Qwen3-VL 的 /rotary_emb
                # 就是 Unsqueeze(axes=[-1])x3 → Concat(axis=-1) 被折成 [1,1,21]
                # 而不是 [1,1,20,3]，下游 ScatterND 拿 indices.shape[-1]=21 当
                # index_rank，每个 scatter 目标都越出 256B 的输出 buffer，把
                # fp32 的 rope cos/sin 按数据决定的地址写进相邻的 fp16 权重显存
                # （权重里出现 0xfffa = NaN，decode 从某轮起全 NaN）。
                # 只需要**秩**（轴序比较用的是 len），所以含 -1 的动态形状也能判。
                # 没有记录形状（[]）就判不了秩 → 保留节点。
                in_shape = u_node.inputs[0].get("shape", []) \
                    if isinstance(u_node.inputs[0], dict) else []
                if not in_shape:
                    continue
                out_rank = len(in_shape) + 1
                u_ax = int(axes[0])
                if u_ax < 0:
                    u_ax += out_rank
                if not (0 <= u_ax < out_rank):
                    continue
                if not all(_concat_axis_ok(c, out_rank, u_ax) for c in cs):
                    continue
            # One match per Unsqueeze — fold updates all consumer inputs, then
            # deletes the Unsqueeze once (handles shared consumers correctly).
            consumer_updates = []
            for c in cs:
                new_inputs = []
                replaced_any = False
                for inp in c.inputs:
                    iname = inp["name"] if isinstance(inp, dict) else inp
                    if iname == u_out:
                        new_inputs.append(u_node.inputs[0])
                        replaced_any = True
                    else:
                        new_inputs.append(inp)
                if replaced_any:
                    consumer_updates.append({
                        "consumer_name": c.name,
                        "consumer_type": ctype,
                        "new_inputs": new_inputs,
                        "attributes": dict(c.attributes),
                        "outputs": c.outputs[:],
                    })
            if not consumer_updates:
                continue
            matches.append({
                "unsqueeze_node": u_node,
                "consumer_updates": consumer_updates,
            })
        print(f"Found {len(matches)} generic Unsqueeze elimination patterns ({sum(len(m['consumer_updates']) for m in matches)} consumers)")
        return matches

    @staticmethod
    def fold_unsqueeze_eliminate(dag_model, match) -> bool:
        u = match["unsqueeze_node"]
        for upd in match["consumer_updates"]:
            cname = upd["consumer_name"]
            if cname not in dag_model.nodes:
                continue
            fused = Node(
                op_type=upd["consumer_type"],
                name=cname,
                attributes=upd["attributes"],
                inputs=upd["new_inputs"],
                outputs=upd["outputs"],
            )
            dag_model.nodes[cname] = fused
        if u.name in dag_model.nodes:
            del dag_model.nodes[u.name]
        return True


    # ---- VisualGridEmbed: fold the visual tower's grid/bilinear/RoPE chain ----
    #
    # The Qwen3-VL visual export derives, at run time, the interpolated
    # pos_embed and the RoPE phase from the int64 grid_thw input through ~79
    # tiny nodes: Range/Div/Mul/Add + linspace Gathers for the h/w indices,
    # corner-Index Reshape/Add, fp16/fp32 bilinear weights, four pos_embed
    # Gathers + Muls + Adds, and the phase Range/Cast/Mul/Add/Reshape chain.
    # None of the int64 grid arithmetic can enter the elementwise chain fuser
    # (float-only, scalar-init leaves), and vkop_host_shape covers only
    # Reshape/Expand targets, so every one of those nodes shipped as its own
    # dispatch/readback. One host-only op (ops/VisualGridEmbed.hpp) evaluates
    # the whole chain on the host and caches it on the grid_thw fingerprint.
    #
    # This pass matches the exact pre-LAYOUT graph the exporter emits and
    # replaces the chain with one VisualGridEmbed(grid_thw, lin_fl, lin_dh,
    # pos_embed_padded, inv_hi, inv_lo) -> [pos_embed, phase]; the patch-embed
    # nodes and the Add_9 / Concat / Cos / Sin consumers are untouched (a later
    # fold_sincos turns Concat+Cos+Sin into SinCos on the phase output).

    @staticmethod
    def _vge_init(dag_model, td):
        """Initializer proto behind a tensor dict, or None."""
        name = td.get("name") if isinstance(td, dict) else None
        if not name:
            return None
        return dag_model.initializers.get(name)

    @staticmethod
    def _vge_arr(dag_model, td):
        init = FusionOptimizer._vge_init(dag_model, td)
        if init is None:
            return None
        try:
            return numpy_helper.to_array(init)
        except Exception:
            return None

    @staticmethod
    def match_visual_grid_embed(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o.get("name")
                         for o in getattr(dag_model, "outputs", [])}
        graph_inputs = {e.get("name")
                        for e in getattr(dag_model, "inputs", [])}
        matches = []
        for anchor in list(dag_model.nodes.values()):
            # Anchor: the final Reshape([-1, half]) of the phase chain.
            if anchor.op_type != "Reshape" or len(anchor.inputs) != 2 or \
                    len(anchor.outputs) != 1:
                continue
            if int(anchor.attributes.get("allowzero", 0) or 0) != 0:
                continue
            a_shape = FusionOptimizer._vge_arr(dag_model, anchor.inputs[1])
            if a_shape is None or list(a_shape.shape) != [2] or \
                    int(a_shape[0]) != -1 or int(a_shape[1]) <= 0:
                continue
            # The Reshape's data input is the Add of the hi/lo phase products.
            add12 = producer.get(anchor.inputs[0].get("name"))
            if add12 is None or add12.op_type != "Add" or \
                    len(add12.inputs) != 2:
                continue
            m = FusionOptimizer._match_vge_chain(
                dag_model, producer, consumers, graph_outputs, graph_inputs,
                anchor, add12)
            if m is not None:
                matches.append(m)
        return matches

    @staticmethod
    def _match_vge_chain(dag_model, producer, consumers, graph_outputs,
                         graph_inputs, anchor, add12):
        """Validate one full visual-grid chain anchored at `anchor`."""
        half = int(FusionOptimizer._vge_arr(dag_model, anchor.inputs[1])[1])
        chain = []        # nodes in the chain, in discovery order
        seen = set()

        def fail():
            raise ValueError("no-match")

        def one(td, op, nin=None):
            name = td.get("name") if isinstance(td, dict) else None
            node = producer.get(name) if name else None
            if node is None or node.op_type != op or len(node.outputs) != 1 \
                    or node.outputs[0].get("name") != name:
                fail()
            if nin is not None and len(node.inputs) != nin:
                fail()
            if node.name not in seen:
                seen.add(node.name)
                chain.append(node)
            return node

        def arr(td, *_a, **_k):
            return FusionOptimizer._vge_arr(dag_model, td)

        def want_shape(node, want):
            a = arr(node.inputs[1])
            if a is None or list(a.shape) != [len(want)]:
                fail()
            if [int(x) for x in a] != list(want):
                fail()

        def want_axis_zero(node):
            ax = node.attributes.get("axis", 0)
            if isinstance(ax, bytes):
                ax = ax.decode()
            if int(ax) != 0:
                fail()

        def want_const(td, val):
            a = arr(td)
            if a is None:
                fail()
            if isinstance(val, list):
                if [int(x) for x in a.reshape(-1)] != list(val):
                    fail()
            elif a.size != 1 or float(a.reshape(-1)[0]) != float(val):
                fail()

        def want_init(td, rank=None, elems=None):
            init = FusionOptimizer._vge_init(dag_model, td)
            if init is None:
                fail()
            if rank is not None and len(init.dims) != rank:
                fail()
            if elems is not None and int(init.data_type) not in elems:
                fail()
            return init

        m = 2
        try:
            # ---- phase chain: anchor <- Add(Mul(Mul(Reshape(Cast(...))))) ----
            seen.add(anchor.name)
            chain.append(anchor)
            if add12.name not in seen:
                seen.add(add12.name)
                chain.append(add12)
            # hi side: Add12[0] = Mul(Mul_13 = Mul(Reshape_14, inv_hi))
            hi = one(add12.inputs[0], "Mul", 2)
            lo = one(add12.inputs[1], "Mul", 2)
            if hi.name == lo.name:
                fail()
            # Mul operands: reshape * inv table (allow either order)
            def phase_side(mul, inv_name):
                a, b = mul.inputs[0], mul.inputs[1]
                a_tbl = FusionOptimizer._vge_init(dag_model, a)
                b_tbl = FusionOptimizer._vge_init(dag_model, b)
                if a_tbl is not None and b_tbl is None:
                    r_td, tbl_td = b, a
                elif b_tbl is not None and a_tbl is None:
                    r_td, tbl_td = a, b
                else:
                    fail()
                r = one(r_td, "Reshape", 2)
                t = FusionOptimizer._vge_init(dag_model, tbl_td)
                if t is None or t.name != inv_name or len(t.dims) != 1 or \
                        int(t.dims[0]) != half or int(t.data_type) != 1:
                    fail()
                return r

            r14 = phase_side(hi, "inv_hi")
            r15 = phase_side(lo, "inv_lo")
            # Reshape targets: (mh,1,m,1)/(1,mw,1,m) then .../5-D phase shape.
            s14 = arr(r14.inputs[1])
            s15 = arr(r15.inputs[1])
            if [int(x) for x in s14] != [-1, 1, m, 1, 1] or \
                    [int(x) for x in s15] != [1, -1, 1, m, 1]:
                fail()

            def idx_branch(reshape_node):
                cst = one(reshape_node.inputs[0], "Cast", 1)
                to = cst.attributes.get("to")
                if isinstance(to, bytes):
                    to = to.decode()
                if int(to) != 1:
                    fail()
                r12 = one(cst.inputs[0], "Reshape", 2)
                want_shape(r12, [-1])
                a10 = one(r12.inputs[0], "Add", 2)
                # Add(Mul(Unsqueeze(Range(0, div, 1), [1]), 2), [[0, 1]])
                mu = one(a10.inputs[0], "Mul", 2)
                want_const(a10.inputs[1], [0, 1])
                want_const(mu.inputs[1], 2)
                us = one(mu.inputs[0], "Unsqueeze", 2)
                ax = arr(us.inputs[1])
                if ax is None or list(ax.reshape(-1)) != [1]:
                    fail()
                rg = one(us.inputs[0], "Range", 3)
                want_const(rg.inputs[0], 0)
                want_const(rg.inputs[2], 1)
                return rg.inputs[1]

            h_div = idx_branch(r14)
            w_div = idx_branch(r15)

            # ---- grid_thw -> h, w; Div by 2 ----
            div_h = one(h_div, "Div", 2)
            div_w = one(w_div, "Div", 2)
            want_const(div_h.inputs[1], 2)
            want_const(div_w.inputs[1], 2)
            h_sc = one(div_h.inputs[0], "Gather", 2)
            w_sc = one(div_w.inputs[0], "Gather", 2)
            want_axis_zero(h_sc)
            want_axis_zero(w_sc)
            want_const(h_sc.inputs[1], 1)
            want_const(w_sc.inputs[1], 2)
            g_out_td = h_sc.inputs[0]
            if w_sc.inputs[0].get("name") != g_out_td.get("name"):
                fail()
            g_out = one(g_out_td, "Gather", 2)
            want_axis_zero(g_out)
            want_const(g_out.inputs[1], 0)
            if g_out.inputs[0].get("name") not in graph_inputs:
                fail()
            grid_td = dict(g_out.inputs[0])

            # ---- linspace Gathers: Range(0,h,1) + Div*max -> lin_fl/lin_dh ----
            # Find h/w axis Adds via the linspace table consumers is easier in
            # the forward direction: build from h Div / w Div.
            # h axis: Mul = Mul(Div_h, max_grid); Add = Add(Range(0,h,1), Mul);
            #         Gather_3 = Gather(lin_fl, Add); Gather_4 = Gather(lin_dh, Add)
            h_mul = [n for n in dag_model.nodes.values()
                     if n.op_type == "Mul" and len(n.inputs) == 2 and
                     any(i.get("name") == div_h.outputs[0]["name"]
                         for i in n.inputs)]
            w_mul = [n for n in dag_model.nodes.values()
                     if n.op_type == "Mul" and len(n.inputs) == 2 and
                     any(i.get("name") == div_w.outputs[0]["name"]
                         for i in n.inputs)]
            # (h_mul includes Mul_11? no; that one consumes Unsqueeze not Div)
            if len(h_mul) != 1 or len(w_mul) != 1:
                fail()
            h_mul = one(h_mul[0].outputs[0], "Mul", 2)
            w_mul = one(w_mul[0].outputs[0], "Mul", 2)
            # max_grid constant: one operand is the Div output, the other a
            # scalar int64 constant
            def max_of(mu, div):
                a, b = mu.inputs[0], mu.inputs[1]
                if a.get("name") == div.outputs[0]["name"]:
                    c = arr(b)
                elif b.get("name") == div.outputs[0]["name"]:
                    c = arr(a)
                else:
                    fail()
                if c is None or c.size != 1:
                    fail()
                return int(c.reshape(-1)[0])

            max_grid = max_of(h_mul, div_h)
            if max_of(w_mul, div_w) != max_grid:
                fail()

            def axis_add(mu, h_sc_td):
                # find the Add consuming mu's output and the Range(0,h,1)
                cands = [n for n in dag_model.nodes.values()
                         if n.op_type == "Add" and len(n.inputs) == 2 and
                         any(i.get("name") == mu.outputs[0]["name"]
                             for i in n.inputs)]
                if len(cands) != 1:
                    fail()
                add = one(cands[0].outputs[0], "Add", 2)
                a, b = add.inputs[0], add.inputs[1]
                if a.get("name") == mu.outputs[0]["name"]:
                    r_td = b
                elif b.get("name") == mu.outputs[0]["name"]:
                    r_td = a
                else:
                    fail()
                rg = one(r_td, "Range", 3)
                want_const(rg.inputs[0], 0)
                want_const(rg.inputs[2], 1)
                if rg.inputs[1].get("name") != h_sc_td.get("name"):
                    fail()
                return add

            add_h = axis_add(h_mul, h_sc.outputs[0])
            add_w = axis_add(w_mul, w_sc.outputs[0])

            def axis_gathers(add_node):
                fl = dh = None
                for n in dag_model.nodes.values():
                    if n.op_type != "Gather" or len(n.inputs) != 2:
                        continue
                    if n.inputs[1].get("name") != add_node.outputs[0]["name"]:
                        continue
                    want_axis_zero(n)
                    t = FusionOptimizer._vge_init(dag_model, n.inputs[0])
                    if t is None:
                        continue
                    if t.name == "lin_fl":
                        if fl is not None:
                            fail()
                        fl = one(n.outputs[0], "Gather", 2)
                    elif t.name == "lin_dh":
                        if dh is not None:
                            fail()
                        dh = one(n.outputs[0], "Gather", 2)
                if fl is None or dh is None:
                    fail()
                return fl, dh

            g_fl_h, g_dh_h = axis_gathers(add_h)
            g_fl_w, g_dh_w = axis_gathers(add_w)

            lin_fl_init = want_init(g_fl_h.inputs[0], rank=1, elems=(7,))
            lin_dh_init = want_init(g_dh_h.inputs[0], rank=1, elems=(1, 10))
            if int(lin_dh_init.dims[0]) != int(lin_fl_init.dims[0]):
                fail()
            if g_fl_w.inputs[0].get("name") != "lin_fl" or \
                    g_dh_w.inputs[0].get("name") != "lin_dh":
                fail()

            # ---- weight chain: r6/r7 -> Sub/Sub_1 -> Mul_3..6 ----
            def corner_reshape(td, shape):
                cs = [n for n in dag_model.nodes.values()
                      if n.op_type == "Reshape" and len(n.inputs) == 2 and
                      n.inputs[0].get("name") == td.get("name")]
                if len(cs) != 1:
                    fail()
                r = one(cs[0].outputs[0], "Reshape", 2)
                want_shape(r, shape)
                return r

            r6 = corner_reshape(g_dh_h.outputs[0], [-1, 1, m, 1])
            r7 = corner_reshape(g_dh_w.outputs[0], [1, -1, 1, m])

            sub = None
            sub1 = None
            c_nodes = [n for n in dag_model.nodes.values()
                       if n.op_type == "Sub" and len(n.inputs) == 2]
            if len(c_nodes) != 2:
                fail()
            for n in c_nodes:
                one_oper = n.inputs[0]
                other = n.inputs[1]
                if other.get("name") == r6.outputs[0]["name"]:
                    sub = one(n.outputs[0], "Sub", 2)
                    want_const(one_oper, 1.0)
                elif other.get("name") == r7.outputs[0]["name"]:
                    sub1 = one(n.outputs[0], "Sub", 2)
                    want_const(one_oper, 1.0)
                else:
                    fail()
            if sub is None or sub1 is None:
                fail()
            one24 = FusionOptimizer._vge_init(dag_model, sub.inputs[0])
            if int(one24.data_type) not in (1, 10):
                fail()

            def mul_op(a_name, b_name):
                cands = [n for n in dag_model.nodes.values()
                         if n.op_type == "Mul" and len(n.inputs) == 2 and
                         {n.inputs[0].get("name"),
                          n.inputs[1].get("name")} == {a_name, b_name}]
                return cands

            m3 = mul_op(sub.outputs[0]["name"], sub1.outputs[0]["name"])
            m4 = mul_op(sub.outputs[0]["name"], r7.outputs[0]["name"])
            m5 = mul_op(r6.outputs[0]["name"], sub1.outputs[0]["name"])
            m6 = mul_op(r6.outputs[0]["name"], r7.outputs[0]["name"])
            if any(len(x) != 1 for x in (m3, m4, m5, m6)):
                fail()
            w_nodes = [one(x[0].outputs[0], "Mul", 2) for x in (m3, m4, m5, m6)]

            # ---- corner index chain: rsh/rsh1 -> Add_2 .. Add_5 ----
            m2_cands = [n for n in dag_model.nodes.values()
                        if n.op_type == "Mul" and len(n.inputs) == 2 and
                        any(i.get("name") == g_fl_h.outputs[0]["name"]
                            for i in n.inputs)]
            if len(m2_cands) != 1:
                fail()
            mul2 = one(m2_cands[0].outputs[0], "Mul", 2)
            n_td = mul2.inputs[1] if \
                mul2.inputs[0].get("name") == g_fl_h.outputs[0]["name"] \
                else mul2.inputs[0]
            n_arr = arr(n_td)
            if n_arr is None or n_arr.size != 1:
                fail()
            n_side = int(n_arr.reshape(-1)[0])

            rsh = corner_reshape(mul2.outputs[0], [-1, 1, m, 1])
            rsh1 = corner_reshape(g_fl_w.outputs[0], [1, -1, 1, m])
            add2_cands = [n for n in dag_model.nodes.values()
                          if n.op_type == "Add" and len(n.inputs) == 2 and
                          {n.inputs[0].get("name"),
                           n.inputs[1].get("name")} ==
                          {rsh.outputs[0]["name"], rsh1.outputs[0]["name"]}]
            if len(add2_cands) != 1:
                fail()
            add2 = one(add2_cands[0].outputs[0], "Add", 2)
            add3 = addnd = add5 = None
            for n in dag_model.nodes.values():
                if n.op_type != "Add" or len(n.inputs) != 2:
                    continue
                if n.inputs[0].get("name") == add2.outputs[0]["name"]:
                    c = arr(n.inputs[1])
                elif n.inputs[1].get("name") == add2.outputs[0]["name"]:
                    c = arr(n.inputs[0])
                else:
                    continue
                if c is None or c.size != 1:
                    fail()
                v = int(c.reshape(-1)[0])
                if v == 1:
                    add3 = one(n.outputs[0], "Add", 2)
                elif v == n_side:
                    addnd = one(n.outputs[0], "Add", 2)
            if add3 is None or addnd is None:
                fail()
            cands5 = [n for n in dag_model.nodes.values()
                      if n.op_type == "Add" and len(n.inputs) == 2 and
                      any(i.get("name") == addnd.outputs[0]["name"]
                          for i in n.inputs)]
            if len(cands5) != 1:
                fail()
            add5 = one(cands5[0].outputs[0], "Add", 2)
            c5 = arr(add5.inputs[1]) if \
                add5.inputs[0].get("name") == addnd.outputs[0]["name"] \
                else arr(add5.inputs[0])
            if c5 is None or c5.size != 1 or int(c5.reshape(-1)[0]) != 1:
                fail()

            idx_reshapes = []
            for src in (add2, add3, addnd, add5):
                cs = [n for n in dag_model.nodes.values()
                      if n.op_type == "Reshape" and len(n.inputs) == 2 and
                      n.inputs[0].get("name") == src.outputs[0]["name"]]
                if len(cs) != 1:
                    fail()
                r = one(cs[0].outputs[0], "Reshape", 2)
                want_shape(r, [-1])
                idx_reshapes.append(r)

            # ---- blend: four Gather(pos_embed, idx) * Cast(to=10)(weight) ----
            pe_init = None
            peel = []  # (gather, weight_mul, unsq)
            for k in range(4):
                g_c = [n for n in dag_model.nodes.values()
                       if n.op_type == "Gather" and len(n.inputs) == 2 and
                       n.inputs[1].get("name") ==
                       idx_reshapes[k].outputs[0]["name"]]
                if len(g_c) != 1:
                    fail()
                gnode = one(g_c[0].outputs[0], "Gather", 2)
                want_axis_zero(gnode)
                pe = want_init(gnode.inputs[0], rank=2, elems=(1, 10))
                if pe_init is None:
                    pe_init = pe
                elif pe.name != pe_init.name:
                    fail()
                # weight side: Mul_3..6 -> Reshape(-1) -> Cast(to=10) -> Unsq
                wrs = [n for n in dag_model.nodes.values()
                       if n.op_type == "Reshape" and len(n.inputs) == 2 and
                       n.inputs[0].get("name") == w_nodes[k].outputs[0]["name"]]
                if len(wrs) != 1:
                    fail()
                wr = one(wrs[0].outputs[0], "Reshape", 2)
                want_shape(wr, [-1])
                # Cast(to=10) may have been dropped by a dtype-pass cleanup
                # when the weights already have the target dtype; accept the
                # Reshape output directly in that case.
                c_src = wr.outputs[0]
                c_cs = consumers.get(c_src.get("name"), [])
                if len(c_cs) != 1:
                    fail()
                c_cnode = c_cs[0][0]
                if c_cnode.op_type == "Cast":
                    cst = one(c_cnode.outputs[0], "Cast", 1)
                    if len(cst.inputs) != 1 or \
                            cst.inputs[0].get("name") != c_src.get("name"):
                        fail()
                    to = cst.attributes.get("to")
                    if isinstance(to, bytes):
                        to = to.decode()
                    if int(to) != 10:
                        fail()
                    c_src = cst.outputs[0]
                    c_cs = consumers.get(c_src.get("name"), [])
                    if len(c_cs) != 1:
                        fail()
                    c_cnode = c_cs[0][0]
                if c_cnode.op_type != "Unsqueeze":
                    fail()
                us = one(c_cnode.outputs[0], "Unsqueeze", 2)
                if len(us.inputs) != 2 or \
                        us.inputs[0].get("name") != c_src.get("name"):
                    fail()
                us_ax = arr(us.inputs[1])
                if us_ax is None or list(us_ax.reshape(-1)) != [-1]:
                    fail()
                # Mul(gather, unsq) — allow either order
                mu_c = [n for n in dag_model.nodes.values()
                        if n.op_type == "Mul" and len(n.inputs) == 2 and
                        {n.inputs[0].get("name"), n.inputs[1].get("name")} ==
                        {gnode.outputs[0]["name"], us.outputs[0]["name"]}]
                if len(mu_c) != 1:
                    fail()
                mul = one(mu_c[0].outputs[0], "Mul", 2)
                peel.append(mul)

            # Add_6 = Add(mul0, mul1); Add_7 = Add(Add_6, mul2);
            # Add_8 = Add(Add_7, mul3)
            def add_pair(a_td, b_td):
                cs = [n for n in dag_model.nodes.values()
                      if n.op_type == "Add" and len(n.inputs) == 2 and
                      {n.inputs[0].get("name"),
                       n.inputs[1].get("name")} ==
                      {a_td.get("name"), b_td.get("name")}]
                if len(cs) != 1:
                    fail()
                return one(cs[0].outputs[0], "Add", 2)

            add6 = add_pair(peel[0].outputs[0], peel[1].outputs[0])
            add7 = add_pair(add6.outputs[0], peel[2].outputs[0])
            tail = add_pair(add7.outputs[0], peel[3].outputs[0])

            # ---- consistency: consumers / graph outputs ----
            chain_names = {n.name for n in chain}
            surviving_outputs = {
                tail.outputs[0]["name"], anchor.outputs[0]["name"]}
            for n in chain:
                out_name = n.outputs[0]["name"]
                if out_name in graph_outputs:
                    fail()
                cs = consumers.get(out_name, [])
                if out_name in surviving_outputs:
                    # out0 -> Add_9 (next stage); out1 -> Concat (fold_sincos)
                    # which references the same tensor twice.
                    if not cs or len({c.name for c, _i in cs}) != 1 or \
                            len(cs) > 2:
                        fail()
                    continue
                if any(c.name not in chain_names for c, _i in cs):
                    fail()
            # anchor is the phase output owner (output 1); it is in the chain
            if anchor.name not in chain_names:
                fail()
            # every chain node's input tensor must be a leaf we accept or
            # produced by another chain node
            chain_out_names = {n.outputs[0]["name"] for n in chain}
            for n in chain:
                for inp in n.inputs:
                    nm = inp.get("name")
                    if nm in chain_out_names or nm in dag_model.initializers \
                            or nm in graph_inputs:
                        continue
                    fail()
            spatial = m
        except ValueError:
            return None

        # Inputs in the op's order: grid_thw, lin_fl, lin_dh, pos_embed,
        # inv_hi, inv_lo.
        def leaf_td(name, shape=None):
            init = dag_model.initializers.get(name)
            td = {"name": name}
            if init is not None:
                td["shape"] = [int(d) for d in init.dims]
                td["dtype"] = int(init.data_type)
            elif shape is not None:
                td["shape"] = list(shape)
            return td

        grid_shape = None
        for e in getattr(dag_model, "inputs", []):
            if e.get("name") == grid_td.get("name"):
                grid_shape = e.get("shape")
                gd = e.get("dtype")
                if isinstance(gd, str):
                    gd = {"int64": 7, "float32": 1, "float16": 10,
                          "bfloat16": 16}.get(gd)
        if grid_shape is None:
            return None
        inputs_td = [{"name": grid_td.get("name"),
                      "shape": list(grid_shape),
                      "dtype": 7}]
        for nm in ("lin_fl", "lin_dh", "pos_embed_padded", "inv_hi",
                   "inv_lo"):
            inputs_td.append(leaf_td(nm))
        # inv_hi / inv_lo element types must be float32
        for nm in ("inv_hi", "inv_lo"):
            init = dag_model.initializers.get(nm)
            if init is None or int(init.data_type) != 1:
                return None
        if int(lin_fl_init.data_type) != 7 or \
                int(lin_dh_init.data_type) not in (1, 10):
            return None
        if int(pe_init.data_type) not in (1, 10) or len(pe_init.dims) != 2:
            return None
        return {
            "tail": tail,
            "anchor": anchor,
            "nodes": chain,
            "inputs": inputs_td,
            "out0": dict(tail.outputs[0]),
            "out1": dict(anchor.outputs[0]),
            "spatial_merge": spatial,
            "num_grid_per_side": n_side,
            "max_grid": max_grid,
            "half": half,
        }

    @staticmethod
    def fold_visual_grid_embed(dag_model, match) -> bool:
        tail = match["tail"]
        anchor = match["anchor"]
        if tail.name not in dag_model.nodes or \
                anchor.name not in dag_model.nodes:
            return False
        victims = [n for n in match["nodes"] if n is not tail]
        if any(n.name not in dag_model.nodes for n in victims):
            return False
        # Mutate the tail Add in place: Add_9 keeps reading its output name.
        tail.op_type = "VisualGridEmbed"
        tail.inputs = [dict(t) for t in match["inputs"]]
        tail.outputs = [dict(match["out0"]), dict(match["out1"])]
        tail.attributes = {
            "spatial_merge": int(match["spatial_merge"]),
            "num_grid_per_side": int(match["num_grid_per_side"]),
            "max_grid": int(match["max_grid"]),
        }
        for n in victims:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.build_dependencies()
        return True
