"""Conv-family folds.

BN, bias, activation and gated-Conv compose into the Conv node; the whole-input
Conv becomes Reshape + MatMul. annotate_conv_weight_layout (in optimizer.py)
labels whatever survives, so nothing after this family may create a Conv.
"""

import numpy as np
from onnx import numpy_helper, TensorProto

try:
    from ..dag import Node
except ImportError:  # flat-module layout
    from dag import Node

# `FusionOptimizer` is bound into this module's globals by optimizer.py once the
# aggregate class exists (see the bottom of that file). The pass bodies below
# spell shared helpers as `FusionOptimizer.<helper>`, which is a global lookup
# here, so that binding is all they need.


class ConvFusionPasses:
    @staticmethod
    def match_conv_bn(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Conv":
                continue

            conv_out = node.outputs[0]["name"]
            conv_consumers = consumers.get(conv_out, [])

            if len(conv_consumers) != 1:
                continue

            bn_node, _ = conv_consumers[0]
            if bn_node.op_type != "BatchNormalization":
                continue

            matches.append(
                {
                    "conv_node": node,
                    "bn_node": bn_node,
                }
            )

        return matches

    @staticmethod
    def fold_conv_bn(dag_model, match) -> bool:
        node = match["conv_node"]
        bn_node = match["bn_node"]

        # inputs[1] are merged scale, bias, mean, variance respectively
        tensor_name = bn_node.inputs[1]["name"]
        if tensor_name not in dag_model.initializers:
            print(
                f"Warning: BatchNormalization parameters {tensor_name} not found, skipping fusion"
            )
            return False

        tensor_array = numpy_helper.to_array(dag_model.initializers[tensor_name])
        total_elements = len(tensor_array)
        padded_N = total_elements // 4

        scale_array = np.zeros(padded_N, dtype=np.float32)
        bias_array = np.zeros(padded_N, dtype=np.float32)
        mean_array = np.zeros(padded_N, dtype=np.float32)
        var_array = np.zeros(padded_N, dtype=np.float32)
        for i in range(padded_N // 4):
            base_idx = i * 16
            for j in range(4):
                scale_array[i * 4 + j] = tensor_array[base_idx + j]  # scale
                bias_array[i * 4 + j] = tensor_array[base_idx + 4 + j]  # bias
                mean_array[i * 4 + j] = tensor_array[base_idx + 8 + j]  # mean
                var_array[i * 4 + j] = tensor_array[base_idx + 12 + j]

        eps = float(bn_node.attributes.get("epsilon", 1e-5))

        has_conv_bias = len(node.inputs) > 2  # 输入0是data, 输入1是weights, 输入2是bias(如果有)

        conv_weight_name = node.inputs[1]["name"]
        if conv_weight_name not in dag_model.initializers:
            print(f"Warning: Conv weight {conv_weight_name} not found, skipping fusion")
            return False

        conv_weight = numpy_helper.to_array(dag_model.initializers[conv_weight_name])

        if has_conv_bias:
            conv_bias_name = node.inputs[2]["name"]
            if conv_bias_name not in dag_model.initializers:
                print(f"Warning: Conv bias {conv_bias_name} not found, skipping fusion")
                return False
            conv_bias = numpy_helper.to_array(dag_model.initializers[conv_bias_name])
        else:
            conv_bias = np.zeros(scale_array.shape, dtype=scale_array.dtype)

        print("Fusing Conv node", node.name, "with BN node", bn_node.name)
        # 执行参数融合
        # 计算: gamma / sqrt(var + eps)
        inv_std = scale_array / np.sqrt(var_array + eps)

        # 新权重 = 旧权重 * (gamma / sqrt(var + eps))
        # 对于卷积，我们需要正确处理维度
        fused_weight = conv_weight * inv_std.reshape(
            -1, 1, 1, 1
        )  # reshape to match conv weight shape

        # 新偏置 = (旧偏置 - mean) * (gamma / sqrt(var + eps)) + beta
        fused_bias = (conv_bias - mean_array) * inv_std + bias_array

        # 直接更新dag_model.initializers中的权重和偏置
        # 更新权重为融合后的权重
        fused_weight_tensor = numpy_helper.from_array(fused_weight, conv_weight_name)
        dag_model.initializers[conv_weight_name] = fused_weight_tensor

        # 为偏置创建名称（如果原来没有bias，现在添加）
        if has_conv_bias:
            conv_bias_name = node.inputs[2]["name"]
        else:
            conv_bias_name = f"{node.name}_fused_bias"

        fused_bias_tensor = numpy_helper.from_array(fused_bias, conv_bias_name)
        dag_model.initializers[conv_bias_name] = fused_bias_tensor

        fused = Node(
            op_type=node.op_type,
            name=node.name,
            attributes=dict(node.attributes),
            inputs=[
                node.inputs[0],  # 输入数据
                node.inputs[1],  # 权重（名称不变，但数值已更新）
                {"name": conv_bias_name, "shape": list(fused_bias.shape)},
            ],
            outputs=bn_node.outputs,
        )

        del dag_model.nodes[node.name]
        del dag_model.nodes[bn_node.name]
        dag_model.nodes[fused.name] = fused

        print("Fusing Conv+BN patterns...")
        return True

    @staticmethod
    def match_gated_conv(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Mul" or len(node.inputs) != 2:
                continue

            inp0, inp1 = node.inputs[0]["name"], node.inputs[1]["name"]
            candidates = [(inp0, inp1), (inp1, inp0)]

            matched = False
            for conv_out, sig_out in candidates:
                if conv_out not in producer or sig_out not in producer:
                    continue

                conv_node = producer[conv_out]
                sig_node = producer[sig_out]

                if conv_node.op_type != "Conv" or sig_node.op_type != "Sigmoid":
                    continue

                if len(sig_node.inputs) != 1:
                    continue

                if sig_node.inputs[0]["name"] != conv_out:
                    continue

                conv_consumers = consumers[conv_out]
                if len(conv_consumers) != 2:
                    continue

                consumer_names = {c[0].op_type for c in conv_consumers}
                if consumer_names != {"Sigmoid", "Mul"}:
                    continue

                matches.append(
                    {
                        "conv_node": conv_node,
                        "sig_node": sig_node,
                        "mul_node": node,
                    }
                )
                matched = True
                break

            if matched:
                continue

        return matches

    @staticmethod
    def fold_gated_conv(dag_model, match) -> bool:
        conv_node = match["conv_node"]
        sig_node = match["sig_node"]
        mul_node = match["mul_node"]

        fused = Node(
            op_type=conv_node.op_type,
            name=conv_node.name,
            attributes=dict(conv_node.attributes),
            inputs=conv_node.inputs,
            outputs=mul_node.outputs,
        )
        fused.attributes["activation"] = "Swish"

        del dag_model.nodes[conv_node.name]
        del dag_model.nodes[sig_node.name]
        del dag_model.nodes[mul_node.name]
        dag_model.nodes[fused.name] = fused

        return True

    # Pointwise activations each base op's epilogue implements (shaders/
    # common/activation.comp, ops/Conv2d.hpp, ops/ConvTranspose.hpp, ops/Gemm.hpp,
    # ops/BatchNorm.hpp, BinaryFactory/BufferBinaryFactory). SiLU is the same
    # function as Swish and is spelled Swish in the attribute for Conv/Gemm;
    # Relu6 is Clip(0, 6) as its own epilogue. BatchNorm/Add do not accept a
    # "Swish" string (BinaryFactory's GateSigmoid is a different fused form and
    # the buffer binary parser has no Swish), so those two only take Relu6.
    _BASE_ACTIVATIONS = {
        "Relu": "Relu", "Sigmoid": "Sigmoid", "Tanh": "Tanh",
        "HardSwish": "HardSwish", "Mish": "Mish", "Relu6": "Relu6",
    }
    ACTIVATIONS = {
        "Conv": {**_BASE_ACTIVATIONS, "Swish": "Swish", "SiLU": "Swish"},
        "ConvTranspose": {**_BASE_ACTIVATIONS, "Swish": "Swish",
                          "SiLU": "Swish"},
        "Gemm": {**_BASE_ACTIVATIONS, "Swish": "Swish", "SiLU": "Swish"},
        "BatchNormalization": dict(_BASE_ACTIVATIONS),
        "Add": dict(_BASE_ACTIVATIONS),
    }

    @staticmethod
    def match_conv_activation(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            act_map = ConvFusionPasses.ACTIVATIONS.get(node.op_type)
            if act_map is None:
                continue

            if len(node.outputs) != 1:
                continue

            # A node that already carries an epilogue (Snake, or a previously
            # folded activation) must not have it silently overwritten.
            existing = (node.attributes or {}).get("activation")
            if existing not in (None, "", "None"):
                continue

            out_name = node.outputs[0]["name"]
            outs = consumers.get(out_name, [])

            if len(outs) != 1:
                continue

            next_node, _ = outs[0]

            if next_node.op_type not in act_map:
                continue

            if len(next_node.inputs) != 1:
                continue

            if next_node.inputs[0]["name"] != out_name:
                continue

            if len(next_node.outputs) != 1:
                continue

            matches.append(
                {
                    "base_node": node,
                    "activation_node": next_node,
                    "activation": act_map[next_node.op_type],
                }
            )

        return matches

    @staticmethod
    def fold_conv_activation(dag_model, match) -> bool:
        base_node = match["base_node"]
        activation_node = match["activation_node"]
        if base_node.name not in dag_model.nodes or \
                activation_node.name not in dag_model.nodes:
            return False
        # Never clobber an existing epilogue (Snake table at input 3).
        existing = (base_node.attributes or {}).get("activation")
        if existing not in (None, "", "None"):
            return False

        fused = Node(
            op_type=base_node.op_type,
            name=base_node.name,
            attributes=dict(base_node.attributes),
            inputs=base_node.inputs,
            outputs=activation_node.outputs,
        )
        fused.attributes["activation"] = match.get(
            "activation", activation_node.op_type)

        del dag_model.nodes[base_node.name]
        del dag_model.nodes[activation_node.name]
        dag_model.nodes[fused.name] = fused

        return True

    @staticmethod
    def match_gap_conv(dag_model):
        """
        Match Conv that follows GlobalAveragePool for GEMM replacement.

        Conditions:
        1. GlobalAveragePool output shape is [N, C, 1, 1]
        2. Conv has kernel size 1x1 and stride 1x1
        3. Conv has no padding or padding that maintains the 1x1 output
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Conv":
                continue

            conv_input_name = node.inputs[0]["name"]

            if conv_input_name not in producer:
                continue

            gap_node = producer[conv_input_name]

            if gap_node.op_type != "GlobalAveragePool":
                continue

            kernel_shape = node.attributes.get("kernel_shape", [1, 1])
            strides = node.attributes.get("strides", [1, 1])
            pads = node.attributes.get("pads", [0, 0, 0, 0])

            if kernel_shape == [1, 1] and strides == [1, 1]:
                if pads == [0, 0, 0, 0] or (
                    pads[0] == pads[2] and pads[1] == pads[3] and pads[0] <= 1 and pads[1] <= 1
                ):
                    weight_name = node.inputs[1]["name"]
                    weight_tensor = None

                    if weight_name in dag_model.initializers:
                        weight_tensor = dag_model.initializers[weight_name]
                        original_shape = list(weight_tensor.dims)

                        if not (
                            len(original_shape) == 4
                            and original_shape[2] == 1
                            and original_shape[3] == 1
                        ):
                            continue

                    matches.append(
                        {
                            "gap_node": gap_node,
                            "conv_node": node,
                            "weight_tensor": weight_tensor,
                        }
                    )

        return matches

    @staticmethod
    def fold_gap_conv(dag_model, match) -> bool:
        """Fold matched GAP + Conv pattern into GEMM."""
        gap_node = match["gap_node"]
        conv_node = match["conv_node"]
        weight_tensor = match["weight_tensor"]

        weight_name = conv_node.inputs[1]["name"]

        if weight_tensor and weight_name in dag_model.initializers:
            original_shape = list(weight_tensor.dims)
            new_shape = [original_shape[0], original_shape[1]]

            weight_data = numpy_helper.to_array(weight_tensor)
            reshaped_weight = weight_data.reshape(new_shape)

            new_weight_tensor = numpy_helper.from_array(reshaped_weight, weight_name)
            new_weight_tensor.data_type = weight_tensor.data_type

            dag_model.initializers[weight_name] = new_weight_tensor

        gemm_attributes = {
            "alpha": 1.0,
            "beta": 1.0,
            "transA": 0,
            "transB": 0,
        }

        gemm_inputs = [
            gap_node.outputs[0],
            {
                "name": weight_name,
                "shape": (
                    [original_shape[0], original_shape[1]]
                    if weight_tensor
                    else conv_node.inputs[1]["shape"][:2]
                ),
            },
        ]

        if len(conv_node.inputs) > 2:
            gemm_inputs.append(conv_node.inputs[2])

        gemm_outputs = []
        for output in conv_node.outputs:
            orig_shape = output["shape"]
            new_shape = orig_shape[:]
            if len(new_shape) >= 2 and new_shape[-2:] == [1, 1]:
                new_shape = new_shape[:-2]

            gemm_outputs.append({"name": output["name"], "shape": new_shape})

            if hasattr(dag_model, "outputs"):
                for model_output in dag_model.outputs:
                    if model_output["name"] == output["name"]:
                        model_output["shape"] = new_shape

        gemm_node = Node(
            op_type="Gemm",
            name=f"Gemm_after_GAP_{conv_node.name}",
            attributes=gemm_attributes,
            inputs=gemm_inputs,
            outputs=gemm_outputs,
        )

        del dag_model.nodes[conv_node.name]
        dag_model.nodes[gemm_node.name] = gemm_node

        print(f"Replaced Conv '{conv_node.name}' after GlobalAveragePool with GEMM")
        return True

    @staticmethod
    def match_single_patch_conv(dag_model):
        """Match a Conv whose kernel covers the whole input -- a plain GEMM.

        The ViT/CLIP patch_embed is this shape: kernel == stride == the input's
        whole spatial extent, no pad, no dilation, group 1. Every batch item
        then has exactly one output pixel whose receptive field is the entire
        input, so

            out[b, oc] = sum_{ic,kd,kh,kw} X[b, ic, kd, kh, kw]
                                           * W[oc, ic, kd, kh, kw]

        is a MatMul with A = X flattened to [B, C*KD*KH*KW] (row-major identity
        -- the ONNX element order of X already is that flattening) and
        B = W flattened to [OC, C*KD*KH*KW] read transposed. No im2col
        permutation is needed because there is only one window.

        Worth doing: the SSBO direct convolution is one thread per output
        element with two scalar loads per FMA and no output-channel reuse --
        measured 8 GFLOP/s (75.9 ms) on the Qwen3-VL patch_embed, the single
        largest non-MatMul node of the vision tower, while the graph's own
        MatMuls run at ~270 GFLOP/s.

        Fail-closed on everything that would need a real im2col: overlapping
        windows (stride != kernel), padding, dilation, groups != 1, an input
        spatial dim that is not statically known, a weight that is not a
        constant, a weight shared with another node, or a consumer that would
        read the dropped all-ones output axes (only Reshape/Flatten are
        accepted -- the fold removes the [B, OC, 1, .., 1] -> [B, OC] unit
        dims, which a Concat/Reduce/broadcast consumer would see).
        """
        matches = []
        used = {}
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                used.setdefault(inp["name"], []).append(node.name)
        # Consumers of the Conv output, by tensor name.
        consumers = {}
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                consumers.setdefault(inp["name"], []).append(node)
        for node in dag_model.nodes.values():
            if node.op_type != "Conv" or len(node.inputs) < 2:
                continue
            attrs = node.attributes or {}
            if int(attrs.get("group", 1)) != 1:
                continue
            kernel = [int(k) for k in attrs.get("kernel_shape", [])]
            ndim = len(kernel)
            if ndim not in (2, 3):
                continue
            strides = [int(s) for s in attrs.get("strides", [1] * ndim)]
            dilations = [int(d) for d in attrs.get("dilations", [1] * ndim)]
            pads = [int(p) for p in attrs.get("pads", [0] * (2 * ndim))]
            if len(strides) != ndim or len(dilations) != ndim:
                continue
            if len(pads) != 2 * ndim or any(pads):
                continue
            if any(d != 1 for d in dilations):
                continue
            # Non-overlapping: the windows tile the input exactly.
            if strides != kernel:
                continue
            in_shape = node.inputs[0].get("shape") or []
            if len(in_shape) != ndim + 2 or any(
                not isinstance(d, int) or d <= 0 for d in in_shape[2:]
            ):
                continue
            # One window per batch item: the input *is* the receptive field.
            if [int(s) for s in in_shape[2:]] != kernel:
                continue
            weight_name = node.inputs[1]["name"]
            if weight_name not in dag_model.initializers:
                continue
            if len(used.get(weight_name, [])) != 1:
                # Sharing the constant would make the reshape below a lie for
                # the other consumer.
                continue
            weight_dims = [int(d) for d in dag_model.initializers[weight_name].dims]
            if len(weight_dims) != ndim + 2:
                continue
            if weight_dims[1] != int(in_shape[1]) or weight_dims[2:] != kernel:
                continue
            if any(c.op_type not in ("Reshape", "Flatten")
                   for c in consumers.get(node.outputs[0]["name"], [])):
                continue
            matches.append({
                "conv": node,
                "weight_name": weight_name,
                "kernel": kernel,
                "in_shape": [int(d) for d in in_shape],
                "out_channels": weight_dims[0],
                "has_bias": len(node.inputs) > 2,
            })
        if matches:
            print(f"[fold_single_patch_conv] {len(matches)} whole-input Conv -> "
                  f"MatMul candidate(s)")
        return matches

    @staticmethod
    def fold_single_patch_conv_to_matmul(dag_model, match) -> bool:
        """Rewrite a matched whole-input Conv as Reshape -> MatMul (-> Add).

        The Conv's output lost its all-ones spatial dims, so the tensor the
        consumers see is [B, OC] instead of [B, OC, 1, .., 1] -- the same bytes
        in the same order, and anything down the line either reshapes it (the
        Qwen3-VL tower reshapes it to [B, hidden] immediately) or reads no
        spatial axis. Every consumer's input ref and any graph-output
        declaration are updated to the new rank so shape-based passes
        downstream agree.
        """
        conv = match["conv"]
        weight_name = match["weight_name"]
        in_shape = match["in_shape"]
        out_channels = match["out_channels"]

        weight = dag_model.initializers[weight_name]
        arr = numpy_helper.to_array(weight)
        k = 1
        for d in arr.shape[1:]:
            k *= int(d)
        flat_weight = numpy_helper.from_array(arr.reshape(int(arr.shape[0]), k),
                                              weight_name)
        flat_weight.data_type = weight.data_type
        dag_model.initializers[weight_name] = flat_weight

        orig_output = conv.outputs[0]
        out_name = orig_output["name"]
        dtype = orig_output.get("dtype")
        out_shape = [in_shape[0], out_channels]
        new_nodes = []

        # A must be rank 2. ONNX guarantees a Conv input is [N, C, D, ..], so
        # there is always a flattening Reshape to insert; it is a 1:1 view of
        # the same bytes, which the runtime aliases (no copy).
        a_ref = conv.inputs[0]
        flat_name = f"{conv.name}_patch_flat"
        shape_name = f"{conv.name}_patch_flat_shape"
        shape_arr = np.array([-1, k], dtype=np.int64)
        dag_model.initializers[shape_name] = numpy_helper.from_array(
            shape_arr, shape_name)
        flat_ref = {"name": flat_name, "shape": [-1, k], "dtype": dtype,
                    "value_dynamic": a_ref.get("value_dynamic", False)}
        new_nodes.append(Node(
            op_type="Reshape",
            name=f"{conv.name}_patch_flatten",
            attributes={},
            inputs=[a_ref, {"name": shape_name, "shape": [2],
                            "dtype": TensorProto.INT64}],
            outputs=[flat_ref],
        ))
        a_ref = flat_ref

        if match["has_bias"]:
            mm_ref = {"name": f"{out_name}_mm", "shape": out_shape, "dtype": dtype,
                      "value_dynamic": orig_output.get("value_dynamic", False)}
        else:
            mm_ref = {"name": out_name, "shape": out_shape, "dtype": dtype,
                      "value_dynamic": orig_output.get("value_dynamic", False)}

        # transB: the ONNX weight is [OC, K] -- already the transposed B layout,
        # so nothing has to be materialized.
        new_nodes.append(Node(
            op_type="MatMul",
            name=f"{conv.name}_mm",
            attributes={"transB": 1},
            inputs=[a_ref, {"name": weight_name, "shape": [out_channels, k],
                            "dtype": dtype}],
            outputs=[mm_ref],
        ))

        if match["has_bias"]:
            bias_ref = dict(conv.inputs[2])
            bias_ref["shape"] = list(bias_ref.get("shape") or [out_channels])
            new_nodes.append(Node(
                op_type="Add",
                name=f"{conv.name}_bias",
                attributes={},
                inputs=[dict(mm_ref), bias_ref],
                outputs=[{"name": out_name, "shape": out_shape, "dtype": dtype,
                          "value_dynamic": orig_output.get("value_dynamic", False)}],
            ))

        # The produced tensor really is rank 2 now: repoint every reference to
        # the old rank-5 declaration, including a graph-output declaration.
        for other in dag_model.nodes.values():
            if other is conv:
                continue
            for inp in other.inputs:
                if inp["name"] == out_name:
                    inp["shape"] = list(out_shape)
        if hasattr(dag_model, "outputs"):
            for model_output in dag_model.outputs:
                if model_output["name"] == out_name:
                    model_output["shape"] = list(out_shape)

        del dag_model.nodes[conv.name]
        for node in new_nodes:
            dag_model.nodes[node.name] = node

        print(f"Folded whole-input Conv '{conv.name}' -> Reshape+MatMul"
              f"{'+Add' if match['has_bias'] else ''} "
              f"(K={k}, OC={out_channels}, weight {list(weight.dims)} -> "
              f"[{out_channels}, {k}])")
        return True

    @staticmethod
    def match_reducemean_reshape(dag_model):
        """
        Match ReduceMean + Reshape pattern for GlobalAveragePool replacement.

        Conditions:
        1. ReduceMean operates on HW dimensions (axes=[2, 3] or [-2, -1])
        2. Either:
           - Reshape removes trailing 1x1 dimensions (keepdims=1), OR
           - No reshape needed (keepdims=0 produces desired output shape)
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "ReduceMean":
                continue

            axes = []
            keepdims = node.attributes.get("keepdims", 1)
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

            if len(axes) == 0 and noop_with_empty_axes == 1:
                continue
            elif len(axes) == 0 and noop_with_empty_axes == 0:
                continue

            input_shape = node.inputs[0]["shape"]
            normalized_axes = []
            for ax in axes:
                if ax < 0:
                    normalized_axes.append(len(input_shape) + ax)
                else:
                    normalized_axes.append(ax)

            if sorted(normalized_axes) != [2, 3]:
                continue

            output_after_reduce = node.outputs[0]["shape"]

            if keepdims == 1:
                reducemean_output_name = node.outputs[0]["name"]
                reducemean_consumers = consumers.get(reducemean_output_name, [])

                if len(reducemean_consumers) != 1:
                    continue

                reshape_node, _ = reducemean_consumers[0]

                if reshape_node.op_type != "Reshape":
                    continue

                reshape_node = dag_model.nodes.get(reshape_node.name)
                if not reshape_node:
                    continue

                output_after_reshape = reshape_node.outputs[0]["shape"]

                if (
                    len(output_after_reduce) == 4
                    and output_after_reduce[2] == 1
                    and output_after_reduce[3] == 1
                    and len(output_after_reshape) == len(input_shape) - 2
                    and output_after_reshape[:2] == output_after_reduce[:2]
                ):
                    matches.append(
                        {
                            "reducemean_node": node,
                            "reshape_node": reshape_node,
                            "case": "keepdims_1",
                        }
                    )

            elif keepdims == 0:
                if (
                    len(input_shape) == 4
                    and len(output_after_reduce) == 2
                    and input_shape[0] == output_after_reduce[0]
                    and input_shape[1] == output_after_reduce[1]
                ):
                    matches.append(
                        {
                            "reducemean_node": node,
                            "reshape_node": None,
                            "case": "keepdims_0",
                        }
                    )

        return matches

    @staticmethod
    def fold_reducemean_reshape(dag_model, match) -> bool:
        """Fold matched ReduceMean + Reshape pattern into GlobalAveragePool."""
        reducemean_node = match["reducemean_node"]
        reshape_node = match["reshape_node"]
        case = match["case"]

        globalavgpool_node = Node(
            op_type="GlobalAveragePool",
            name=f"GlobalAveragePool_from_{reducemean_node.name}"
            + (f"_to_{reshape_node.name}" if reshape_node else "_keepdims0"),
            attributes={},
            inputs=[reducemean_node.inputs[0]],
            outputs=[],
        )

        if case == "keepdims_1" and reshape_node:
            globalavgpool_node.outputs = [
                {
                    "name": reshape_node.outputs[0]["name"],
                    "shape": reshape_node.outputs[0]["shape"],
                }
            ]
            del dag_model.nodes[reshape_node.name]
        elif case == "keepdims_0":
            globalavgpool_node.outputs = [reducemean_node.outputs[0]]

        del dag_model.nodes[reducemean_node.name]
        dag_model.nodes[globalavgpool_node.name] = globalavgpool_node

        print(
            f"Replaced ReduceMean '{reducemean_node.name}'"
            + (f" and Reshape '{reshape_node.name}'" if reshape_node else "")
            + " with GlobalAveragePool"
        )
        return True

    @staticmethod
    def match_add_bias(dag_model):
        """
        Match Conv + Add pattern where Add adds bias to Conv output.

        Conditions:
        1. Conv has no bias (only 2 inputs: data and weights)
        2. Add's second input is a 1D constant tensor (bias)
        3. Add has only one consumer or the Conv output is only used by Add
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Conv":
                continue

            if len(node.inputs) != 2:
                continue

            conv_out_name = node.outputs[0]["name"]
            conv_consumers = consumers.get(conv_out_name, [])

            if len(conv_consumers) != 1:
                continue

            add_node, _ = conv_consumers[0]

            if add_node.op_type != "Add":
                continue

            if len(add_node.inputs) != 2:
                continue

            bias_input = None
            for inp in add_node.inputs:
                if inp["name"] != conv_out_name:
                    bias_input = inp
                    break

            if not bias_input:
                continue

            bias_name = bias_input["name"]
            if bias_name not in dag_model.initializers:
                continue

            bias_tensor = dag_model.initializers[bias_name]
            bias_array = numpy_helper.to_array(bias_tensor)

            if len(bias_array.shape) != 1:
                continue

            matches.append(
                {
                    "conv_node": node,
                    "add_node": add_node,
                    "bias_name": bias_name,
                    "bias_array": bias_array,
                }
            )

        return matches

    @staticmethod
    def fold_add_bias(dag_model, match) -> bool:
        """Fold Conv + Add(bias) into Conv with bias."""
        conv_node = match["conv_node"]
        add_node = match["add_node"]
        # bias_name = match["bias_name"]
        bias_array = match["bias_array"]

        new_bias_name = f"{conv_node.name}_bias"
        bias_tensor = numpy_helper.from_array(bias_array, new_bias_name)
        dag_model.initializers[new_bias_name] = bias_tensor

        fused = Node(
            op_type=conv_node.op_type,
            name=conv_node.name,
            attributes=dict(conv_node.attributes),
            inputs=[
                conv_node.inputs[0],
                conv_node.inputs[1],
                {"name": new_bias_name, "shape": list(bias_array.shape)},
            ],
            outputs=add_node.outputs,
        )

        del dag_model.nodes[conv_node.name]
        del dag_model.nodes[add_node.name]
        dag_model.nodes[fused.name] = fused

        print(f"Fused Conv '{conv_node.name}' + Add bias into Conv with bias")
        return True

    # ---- ConvTranspose (or Conv) * scalar -> scale the weights ----
    # The diffusion VAE decoders scale every ConvTranspose output by a constant
    # stabilizer (the audio VAE: 127 `Mul(conv, 2.0)`). The Mul costs a full
    # output-width dispatch and an extra tensor, while `sum(w*x) * s` is
    # exactly `sum((w*s)*x)` when s is a power of two (multiplication by a
    # power of two only adjusts the exponent: bit-exact in fp32/fp16 while it
    # neither overflows nor flushes to zero). That lets the scalar ride in the
    # weight (and bias) instead of a node.
    # ---- Pad(mode=edge) folded into Conv / ConvTranspose ----
    # The diffusion VAEs (H3 video, H3 audio/BigVGAN: 240 Pads) wrap almost every
    # Conv/ConvTranspose in an edge Pad. The Pad costs a full copy of the
    # activation and a dispatch; `Conv(edge_pad(x, p))` is the same kernel with
    # out-of-range taps replicating the border instead of reading zero, so the
    # Pad can ride in the Conv as `pad_mode=1` plus the aggregate spatial pads.
    #
    # Only the rank 3/4 (1-D/2-D) buffer kernels (and the image 2-D kernel)
    # implement pad_mode; the pad's N/C axes must be zero because the kernels
    # only replicate spatial borders. A pad feeding several Conv-transposes
    # (shared upsampler input) is folded into each consumer. Graph outputs and
    # non-Conv readers (an Expand/CastLike dtype probe) decline: the pad tensor
    # name would be torn from the I/O contract or the reader would be deleted.
    @staticmethod
    def _edge_pad_spatial_pads(dag_model, node):
        """(rank, spatial pads [begin..., end...]) for a Pad node, or None.

        `move_input_tensor_to_attr` has normally turned input[1] into the
        `pads` attribute; a Pad whose pads are still an initializer is read
        here too so the match does not depend on that pass's ordering.
        """
        attrs = node.attributes or {}
        mode = attrs.get("mode", "constant")
        if isinstance(mode, bytes):
            mode = mode.decode("utf-8")
        if mode != "edge":
            return None
        pads = attrs.get("pads")
        if pads is None and len(node.inputs) >= 2:
            pname = node.inputs[1]["name"]
            if pname in dag_model.initializers:
                pads = numpy_helper.to_array(
                    dag_model.initializers[pname]).astype(np.int64).tolist()
        if pads is None:
            return None
        pads = [int(p) for p in pads]
        if len(pads) not in (6, 8):
            return None  # rank 3 or 4 only
        rank = len(pads) // 2
        begin = pads[:rank]
        end = pads[rank:]
        spatial = rank - 2
        if any(begin[:2]) or any(end[:2]):
            return None  # channel/batch padding has no kernel-side edge mode
        sp = begin[2:] + end[2:]
        if not any(sp):
            return None
        if attrs.get("constant_value") is not None:
            return None
        return rank, sp

    @staticmethod
    def _consumer_pads_zero(existing, sp_n):
        """True when the consumer's own `pads` attribute is absent or all-zero.

        The folded form stores the Pad's own spatial pads [begin..., end...]
        in the consumer's `pads`; a nonzero conv pad could be summed for Conv
        but not for ConvTranspose (where the input pad scales by `stride`),
        so the fold only takes consumers that have none.
        """
        old = [int(p) for p in (existing or [])]
        return not old or not any(old)

    @staticmethod
    def match_edge_pad(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        for node in dag_model.nodes.values():
            if node.op_type != "Pad" or len(node.outputs) != 1:
                continue
            parsed = FusionOptimizer._edge_pad_spatial_pads(dag_model, node)
            if parsed is None:
                continue
            rank, sp = parsed
            pad_out = node.outputs[0]["name"]
            if pad_out in graph_outputs:
                continue
            cs = consumers.get(pad_out, [])
            if not cs:
                continue
            data_name = node.inputs[0]["name"]
            ok = True
            merged = []
            for cnode, slot in cs:
                if slot != 0 or cnode.op_type not in ("Conv", "Conv2d",
                                                      "ConvTranspose"):
                    ok = False
                    break
                attrs = cnode.attributes or {}
                if attrs.get("auto_pad", "NOTSET") not in ("NOTSET", None):
                    ok = False
                    break
                if attrs.get("pad_mode") not in (None, 0):
                    ok = False
                    break  # already carries folded edge pads
                in_shape = cnode.inputs[0].get("shape") or []
                if len(in_shape) != rank:
                    # The Pad's own output shape is the rank source when the
                    # consumer's copy is missing.
                    in_shape = node.inputs[0].get("shape") or []
                    if len(in_shape) != rank:
                        ok = False
                        break
                if not FusionOptimizer._consumer_pads_zero(
                        attrs.get("pads"), len(sp) // 2):
                    ok = False
                    break
                merged.append((cnode, list(sp)))
            if not ok:
                continue
            matches.append({"pad": node, "consumers": merged,
                            "data_name": data_name})
        if matches:
            print(f"[fold_edge_pad] {len(matches)} edge Pad -> Conv/ConvTranspose")
        return matches

    @staticmethod
    def fold_edge_pad(dag_model, match) -> bool:
        pad = match["pad"]
        if pad.name not in dag_model.nodes:
            return False
        data_name = match["data_name"]
        # The consumer's input copy still describes the Pad's (padded) tensor;
        # after the repoint it reads data_name directly, so its shape must be
        # the unpadded producer's or audit_view_contract rejects the element
        # count mismatch.
        data_shape = pad.inputs[0].get("shape") if pad.inputs else None
        live = []
        for cnode, merged in match["consumers"]:
            # A consumer may have been deleted by an earlier match in this
            # round (shared Pad); its input may already point at data_name.
            cur = dag_model.nodes.get(cnode.name)
            if cur is None:
                continue
            if len(cur.inputs) == 0:
                continue
            cur_in = cur.inputs[0]["name"]
            if cur_in not in (pad.outputs[0]["name"], data_name):
                continue
            attrs = dict(cur.attributes or {})
            attrs["pads"] = list(merged)
            attrs["pad_mode"] = 1
            cur.attributes = attrs
            in_td = dict(cur.inputs[0], name=data_name)
            if data_shape is not None:
                in_td["shape"] = list(data_shape)
            cur.inputs = [in_td] + list(cur.inputs[1:])
            live.append(cnode)
        if not live:
            return False
        del dag_model.nodes[pad.name]
        return True

    @staticmethod
    def _pow2_scalar(dag_model, producer, name):
        """The scalar value `name` if it is a non-negative power of two, else
        None. Reads initializers AND Constant nodes (a pass may not have
        materialized one yet)."""
        v = dag_model.initializers.get(name)
        if v is not None:
            if v.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16):
                return None
            arr = numpy_helper.to_array(v)
        else:
            p = producer.get(name)
            if p is None or p.op_type != "Constant" or p.attributes is None:
                return None
            arr = p.attributes.get("value")
            if arr is None:
                if "value_float" in p.attributes:
                    arr = np.array([float(p.attributes["value_float"])],
                                   dtype=np.float32)
                elif "value_floats" in p.attributes:
                    arr = np.array(list(p.attributes["value_floats"]),
                                   dtype=np.float32)
                else:
                    return None
        if not isinstance(arr, np.ndarray) or arr.size != 1:
            return None
        s = float(arr.reshape(-1)[0])
        if not np.isfinite(s) or s == 0.0:
            return None
        m, e = np.frexp(abs(s))
        if m != 0.5:
            return None
        if s < 0:
            return None
        return s

    @staticmethod
    def match_conv_scalar_mul(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        for node in dag_model.nodes.values():
            if node.op_type != "Mul" or len(node.inputs) != 2:
                continue
            mul_out = node.outputs[0]["name"]
            # One operand is a scalar constant, the other a Conv-family output.
            for scalar_idx, data_idx in ((1, 0), (0, 1)):
                s = FusionOptimizer._pow2_scalar(
                    dag_model, producer, node.inputs[scalar_idx]["name"])
                if s is None:
                    continue
                data_name = node.inputs[data_idx]["name"]
                base = producer.get(data_name)
                if base is None or base.op_type not in ("ConvTranspose", "Conv",
                                                        "Conv2d"):
                    continue
                if data_name in graph_outputs:
                    continue  # the Conv's tensor name is exported; deletion
                    # would tear the I/O contract
                cs = consumers.get(data_name, [])
                if len(cs) != 1 or cs[0][0] is not node:
                    continue
                if len(base.inputs) < 2:
                    continue
                # A nonlinear activation epilogue (Snake) does not commute with
                # an outer scalar scale: scaling the weight would change the
                # pre-activation only for the residual x term, not for sin^2.
                if base.attributes.get("activation") not in (None, "", "None"):
                    continue
                if len(base.inputs) > 3:
                    continue  # extra epilogue parameter inputs
                wname = base.inputs[1]["name"]
                if wname in deferred:
                    continue  # streamed weights: value not in the DAG
                w = dag_model.initializers.get(wname)
                if w is None or w.data_type not in (TensorProto.FLOAT,
                                                    TensorProto.FLOAT16):
                    continue
                # A shared weight must not be scaled in place; a scaled copy
                # would grow the blob. Refuse both.
                if len(consumers.get(wname, [])) != 1:
                    continue
                has_bias = len(base.inputs) > 2 and bool(base.inputs[2].get("name"))
                if has_bias:
                    bname = base.inputs[2]["name"]
                    if bname in deferred:
                        continue
                    binit = dag_model.initializers.get(bname)
                    if binit is None:
                        continue
                    if len(consumers.get(bname, [])) != 1:
                        continue
                matches.append({"mul": node, "base": base, "scalar": s,
                                "weight_name": wname})
                break
        if matches:
            print(f"[fuse_conv_scalar_mul] {len(matches)} Conv/ConvTranspose "
                  f"* scalar")
        return matches

    @staticmethod
    def fold_conv_scalar_mul(dag_model, match) -> bool:
        mul_node = match["mul"]
        base = match["base"]
        s = float(match["scalar"])
        if base.name not in dag_model.nodes or mul_node.name not in dag_model.nodes:
            return False
        wname = match["weight_name"]
        inputs = list(base.inputs)

        def _scaled(arr):
            """Exponent-only scaling, or None if it would round/flush."""
            np_dtype = arr.dtype
            s_cast = np_dtype.type(s)
            if float(s_cast) != s:
                return None  # scalar not representable in this dtype
            with np.errstate(over="ignore", under="ignore"):
                out = (arr * s_cast).astype(np_dtype)
            if not np.all(np.isfinite(out)):
                return None
            if not np.all((arr == 0) | (out != 0)):
                return None  # a nonzero value flushed to zero
            return out

        arr = numpy_helper.to_array(dag_model.initializers[wname])
        scaled = _scaled(arr)
        if scaled is None:
            return False
        bias_update = None
        if len(inputs) > 2 and inputs[2].get("name"):
            bname = inputs[2]["name"]
            bs = _scaled(numpy_helper.to_array(
                dag_model.initializers[bname]))
            if bs is None:
                return False
            bias_update = (bname, bs)
        dag_model.initializers[wname] = numpy_helper.from_array(
            np.ascontiguousarray(scaled), wname)
        if bias_update is not None:
            dag_model.initializers[bias_update[0]] = numpy_helper.from_array(
                np.ascontiguousarray(bias_update[1]), bias_update[0])
        fused = Node(
            op_type=base.op_type,
            name=base.name,
            attributes=dict(base.attributes),
            inputs=inputs,
            outputs=mul_node.outputs,
        )
        del dag_model.nodes[base.name]
        del dag_model.nodes[mul_node.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def _const_int_list(dag_model, producer, name, depth=0):
        """Read a small integer constant (initializer, Constant or a pure
        Cast/Reshape/Squeeze/Unsqueeze/Identity/Concat chain over one) as a
        flat list of ints, or None when it is not a static integer constant."""
        if depth > 8 or not name:
            return None
        init = dag_model.initializers.get(name)
        if init is not None:
            if init.data_type not in (
                    TensorProto.INT64, TensorProto.INT32, TensorProto.INT16,
                    TensorProto.INT8, TensorProto.UINT8, TensorProto.UINT16,
                    TensorProto.UINT32, TensorProto.UINT64):
                return None
            try:
                arr = numpy_helper.to_array(init)
            except Exception:
                return None
            return [int(v) for v in np.asarray(arr).reshape(-1).tolist()]
        node = producer.get(name)
        if node is None:
            return None
        op = node.op_type
        attrs = node.attributes or {}
        if op == "Constant":
            v = attrs.get("value")
            if isinstance(v, np.ndarray) and v.dtype.kind in "iu":
                return [int(x) for x in v.reshape(-1).tolist()]
            if "value_int" in attrs:
                return [int(attrs["value_int"])]
            if "value_ints" in attrs:
                return [int(x) for x in attrs["value_ints"]]
            return None
        if op in ("Cast", "Reshape", "Squeeze", "Unsqueeze", "Identity"):
            if not node.inputs:
                return None
            return ConvFusionPasses._const_int_list(
                dag_model, producer, node.inputs[0]["name"], depth + 1)
        if op == "Concat":
            out = []
            for inp in node.inputs:
                part = ConvFusionPasses._const_int_list(
                    dag_model, producer, inp["name"], depth + 1)
                if part is None:
                    return None
                out.extend(part)
            return out
        return None

    @staticmethod
    def match_convtranspose_slice(dag_model):
        """ConvTranspose -> Slice(begin:end on spatial axes) -> ConvTranspose
        with `out_crop`.

        The audio VAE upsamplers append a Slice(15:-15) on the length axis to
        undo the 15-sample overhang of an edge-padded transposed conv. The
        natural output is 15 longer at each end, so the kernel evaluates the
        natural coordinate ow + crop_begin and writes only the uncropped
        window; the host sizes the output to natural - begin - end.
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        for node in dag_model.nodes.values():
            if node.op_type != "Slice":
                continue
            if len(node.inputs) < 1:
                continue
            src_name = node.inputs[0]["name"]
            if src_name in graph_outputs:
                continue
            base = producer.get(src_name)
            if base is None or base.op_type != "ConvTranspose":
                continue
            if len(base.outputs) != 1:
                continue
            cs = consumers.get(src_name, [])
            if len(cs) != 1 or cs[0][0] is not node:
                continue
            if len(node.outputs) != 1:
                continue
            attrs = dict(base.attributes or {})
            if attrs.get("out_crop") is not None:
                continue
            auto_pad = attrs.get("auto_pad", "NOTSET")
            if isinstance(auto_pad, bytes):
                auto_pad = auto_pad.decode("utf-8")
            if auto_pad not in ("NOTSET", None, "VALID"):
                continue
            if attrs.get("output_shape") is not None:
                continue
            in_shape = base.inputs[0].get("shape") if base.inputs else None
            rank = len(in_shape) if isinstance(in_shape, (list, tuple)) else 0
            if rank not in (3, 4):
                rank = len(node.inputs[0].get("shape") or [])
            if rank not in (3, 4):
                continue
            spatial = rank - 2

            # Slice(starts, ends, axes, steps): inputs 1..4 may be omitted in
            # opset 10+; axes defaults to 0..n-1, steps to 1s.
            def read_param(idx, default):
                if len(node.inputs) <= idx or not node.inputs[idx].get("name"):
                    return default
                return ConvFusionPasses._const_int_list(
                    dag_model, producer, node.inputs[idx]["name"])
            starts = read_param(1, None)
            ends = read_param(2, None)
            if starts is None or ends is None:
                continue
            axes = read_param(3, list(range(len(starts))))
            steps = read_param(4, [1] * len(starts))
            if not axes or not steps or len(axes) != len(starts) or \
                    len(ends) != len(starts) or len(steps) != len(starts):
                continue
            if any(s != 1 for s in steps):
                continue
            out_shape = node.inputs[0].get("shape")
            if not isinstance(out_shape, (list, tuple)) or len(out_shape) != rank:
                out_shape = (base.outputs[0].get("shape")
                             if base.outputs else None)
            in_dims = out_shape if isinstance(out_shape, (list, tuple)) else []
            crop_begin = [0] * spatial
            crop_end = [0] * spatial
            ok = True
            for a, st, en in zip(axes, starts, ends):
                if a < 0:
                    a += rank
                if a < 2 or a >= rank:
                    ok = False
                    break
                sp = a - 2
                if sp >= spatial:
                    ok = False
                    break
                if st < 0:
                    ok = False
                    break
                if en == 0:
                    ok = False
                    break
                cb = int(st)
                if en < 0:
                    ce = -int(en)
                else:
                    dim = in_dims[a] if a < len(in_dims) else -1
                    # A positive end needs the static axis length to turn
                    # into a tail crop; without it we cannot know the crop.
                    if not isinstance(dim, (int, np.integer)) or int(dim) <= 0:
                        ok = False
                        break
                    ce = int(dim) - int(en)
                    if ce < 0:
                        ok = False
                        break
                crop_begin[sp] += cb
                crop_end[sp] += ce
                if crop_begin[sp] < 0 or crop_end[sp] < 0:
                    ok = False
                    break
            if not ok:
                continue
            if not any(crop_begin) and not any(crop_end):
                continue
            crop = crop_begin + crop_end
            matches.append({"slice": node, "base": base, "crop": crop})
        if matches:
            print(f"[fold_convtranspose_slice] {len(matches)} ConvTranspose -> "
                  f"Slice output crops")
        return matches

    @staticmethod
    def fold_convtranspose_slice(dag_model, match) -> bool:
        slice_node = match["slice"]
        base = match["base"]
        if slice_node.name not in dag_model.nodes or \
                base.name not in dag_model.nodes:
            return False
        if len(base.outputs) != 1:
            return False
        base_out = base.outputs[0]["name"]
        # If the premable tensor is also a graph output we cannot rename it
        # away; decline (the matcher already filters this, this is the guard
        # for a mutated graph between match and fold).
        if any(o.get("name") == base_out
               for o in getattr(dag_model, "outputs", [])):
            return False
        attrs = dict(base.attributes or {})
        attrs["out_crop"] = [int(v) for v in match["crop"]]
        base.attributes = attrs
        base.outputs = slice_node.outputs
        del dag_model.nodes[slice_node.name]
        return True

    # ---- ConvTranspose -> FusedElemwise(Snake) fold ----------------------
    # Bow-shaped Snake periodics (`x + sin^2(alpha*x) * ib`) follow 127 of
    # BigVGAN's transposed-conv upsamplers. Once the elementwise chain fuser
    # has collapsed the chain, the program is a fixed 5-word pattern and the
    # kernel already has the epilogue slot (shader `activation`, binding 4).
    _SNAKE_MUL = 3   # OP_MUL
    _SNAKE_ADD = 1   # OP_ADD
    _SNAKE_SIN = 24  # OP_SIN
    _SNAKE_POW = 5   # OP_POW

    @staticmethod
    def _snake_const(dag_model, producer, name):
        """A float constant tensor (initializer or Constant node), else None."""
        if not name:
            return None
        arr = ConvFusionPasses._const_float_array(dag_model, producer, name)
        return arr

    @staticmethod
    def _const_float_array(dag_model, producer, name):
        if name in dag_model.initializers:
            init = dag_model.initializers[name]
            if init.data_type not in (TensorProto.FLOAT,
                                      TensorProto.FLOAT16):
                return None
            return numpy_helper.to_array(init)
        pnode = producer.get(name)
        if pnode is not None and pnode.op_type == "Constant":
            v = pnode.attributes.get("value")
            if isinstance(v, np.ndarray) and v.dtype in (
                    np.float32, np.float16):
                return v
        return None

    @staticmethod
    def _snake_operand(code, src_x, src_a, src_ib, x_name):
        """Map a program operand code to which leaf role it names.

        Codes < 100 are leaf registers (index into fe.inputs); >= 100 are
        entries in the scalars block. Returns ("x"|"alpha"|"ib"|"k"|"?", val)
        where `k` carries the scalar value.
        """
        if code >= 100:
            return ("scalar", code - 100)
        for role, idx in (("alpha", src_a), ("x", src_x), ("ib", src_ib)):
            if code == idx:
                return (role, code)
        return ("other", code)

    @staticmethod
    def match_convtranspose_snake(dag_model):
        """ConvTranspose -> FusedElemwise(Snake) -> Conv, folded into the
        ConvTranspose as activation=Snake with a [2, OC] parameter table.

        Matches any FusedElemwise program structurally equivalent to
        `x + sin(alpha*x)^2 * ib` (alpha and ib per-channel constants of
        length OC, scalar exponent exactly 2.0); operand order of Mul/Add is
        free, register numbering is free. Rejected: the base output is a graph
        output or shared, FE has more than one output or more than one reader
        of its output? (the FE output CAN be a graph output: its name moves
        to the CT), alpha/ib non-constant or wrong length, non-2 mantissa.
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        for node in dag_model.nodes.values():
            if node.op_type != "FusedElemwise":
                continue
            if len(node.outputs) != 1 or len(node.inputs) < 4:
                continue
            # Find the CT reading this FE via its base-output operand.
            base = None
            base_idx = None
            for i, inp in enumerate(node.inputs):
                p = producer.get(inp["name"])
                if p is not None and p.op_type == "ConvTranspose":
                    base = p
                    base_idx = i
                    break
            if base is None or len(base.outputs) != 1:
                continue
            base_out = base.outputs[0]["name"]
            if base_out in graph_outputs:
                continue  # the CT tensor name is exported; renaming would tear it
            # The base_out slot must be the only reader of that tensor, and
            # the FE must be the only consumer.
            cs = consumers.get(base_out, [])
            if len(cs) != 1 or cs[0][0] is not node:
                continue
            if node.inputs[base_idx]["name"] != base_out:
                continue
            attrs = dict(base.attributes or {})
            act = attrs.get("activation")
            if act not in (None, "", "None"):
                continue
            if len(base.inputs) < 2:
                continue
            wname = base.inputs[1]["name"]
            w = dag_model.initializers.get(wname)
            w_shape = None
            if w is not None and len(w.dims) >= 2:
                w_shape = list(w.dims)
            else:
                td_w = base.inputs[1].get("shape")
                if isinstance(td_w, (list, tuple)) and len(td_w) >= 2:
                    w_shape = [int(d) for d in td_w]
            if w_shape is None:
                continue
            group = int(attrs.get("group", 1) or 1)
            oc = int(w_shape[1]) * group
            if oc <= 0:
                continue
            # FE program must be exactly the Snake form.
            words, scalars = FusionOptimizer._fe_program(node)
            if len(words) != 5:
                continue
            # Register map: word 3 is MUL(ib, sin^2); word 4 is ADD(x, that).
            # Find which leaf register is x (base_idx). The remaining leaves
            # should be alpha (MUL with x), ib (MUL with sin^2), and one scalar
            # leaf (the exponent) referenced as >=100.
            if base_idx >= len(node.inputs):
                continue
            try:
                w0 = words[0]
                w1 = words[1]
                w2 = words[2]
                w3 = words[3]
                w4 = words[4]
                if w0[0] != ConvFusionPasses._SNAKE_MUL or \
                        w1[0] != ConvFusionPasses._SNAKE_SIN or \
                        w2[0] != ConvFusionPasses._SNAKE_POW or \
                        w3[0] != ConvFusionPasses._SNAKE_MUL or \
                        w4[0] != ConvFusionPasses._SNAKE_ADD:
                    continue
            except Exception:
                continue
            # w0: dst0 = a0 op b0; one operand is x (base_idx), the other alpha
            if w0[2] == base_idx:
                alpha_code = w0[3]
            elif w0[3] == base_idx:
                alpha_code = w0[2]
            else:
                continue
            if alpha_code >= 100 or alpha_code == base_idx:
                continue
            # w1: sin of dst0
            if w1[2] != w0[1] or w1[3] not in (0,):
                continue
            # w2: pow(sin, scalar 2.0)
            if w2[2] != w1[1]:
                continue
            if w2[3] < 100:
                continue
            sidx = w2[3] - 100
            if sidx >= len(scalars) or abs(float(scalars[sidx]) - 2.0) > 1e-6:
                continue
            # w3: mul(ib, pow_result), either order
            if w3[2] == w2[1]:
                ib_code = w3[3]
            elif w3[3] == w2[1]:
                ib_code = w3[2]
            else:
                continue
            if ib_code >= 100 or ib_code == base_idx or ib_code == alpha_code:
                continue
            # w4: add(x, mul_result), either order, dst is output reg 0
            if w4[1] != 0:
                continue
            xor = {w4[2], w4[3]}
            if xor != {base_idx, w3[1]}:
                continue
            # The remaining leaves must be alpha / ib constants; the scalar
            # leaf (exponent) may be present in inputs as a scalar register.
            if alpha_code >= len(node.inputs) or ib_code >= len(node.inputs):
                continue
            alpha_td = node.inputs[alpha_code]
            ib_td = node.inputs[ib_code]
            alpha = ConvFusionPasses._snake_const(
                dag_model, producer, alpha_td.get("name"))
            ib = ConvFusionPasses._snake_const(
                dag_model, producer, ib_td.get("name"))
            if alpha is None or ib is None:
                continue
            if alpha.size != oc or ib.size != oc:
                continue
            # Only these constant leaves + x + optional scalar leaf allowed.
            allowed_idx = {base_idx, alpha_code, ib_code}
            bad = False
            for i, inp in enumerate(node.inputs):
                nm = inp.get("name")
                if i in allowed_idx:
                    continue
                # A scalar leaf constant (exponent register).
                arr = ConvFusionPasses._snake_const(dag_model, producer, nm)
                if arr is None or arr.size != 1:
                    bad = True
                    break
            if bad:
                continue
            # Existing bias: only at index 2 of CT. It must be an initializer
            # whose sole consumer is this CT, so passing it through at slot 2
            # cannot alias another reader without its own copy.
            if len(base.inputs) > 2:
                bname = base.inputs[2].get("name")
                if bname:
                    if bname not in dag_model.initializers:
                        continue
                    if len(consumers.get(bname, [])) != 1:
                        continue
            if len(base.inputs) > 3:
                # already has extra inputs; not a plain ConvTranspose
                continue
            matches.append({
                "fe": node, "base": base, "alpha": alpha, "ib": ib,
                "alpha_name": alpha_td.get("name"),
                "ib_name": ib_td.get("name"),
                "alpha_dtype": alpha.dtype, "ib_dtype": ib.dtype,
                "alpha_td": alpha_td, "ib_td": ib_td,
                "oc": oc, "base_idx": base_idx,
            })
        if matches:
            print(f"[fuse_convtranspose_snake] {len(matches)} ConvTranspose -> "
                  f"FusedElemwise(Snake) folds")
        return matches

    @staticmethod
    def fold_convtranspose_snake(dag_model, match) -> bool:
        fe = match["fe"]
        base = match["base"]
        if fe.name not in dag_model.nodes or base.name not in dag_model.nodes:
            return False
        if len(base.outputs) != 1 or len(fe.outputs) != 1:
            return False
        base_out = base.outputs[0]["name"]
        if any(o.get("name") == base_out
               for o in getattr(dag_model, "outputs", [])):
            return False
        alpha = np.asarray(match["alpha"], dtype=np.float32).reshape(-1)
        ib = np.asarray(match["ib"], dtype=np.float32).reshape(-1)
        oc = int(match["oc"])
        if alpha.size != oc or ib.size != oc:
            return False
        # Preserve an fp16 export's parameter width; fp32 otherwise.
        if match["alpha_dtype"] == np.float16 and \
                match["ib_dtype"] == np.float16:
            out_dtype = np.float16
            onnx_dt = TensorProto.FLOAT16
        else:
            out_dtype = np.float32
            onnx_dt = TensorProto.FLOAT
        params = np.stack([alpha.astype(out_dtype), ib.astype(out_dtype)],
                          axis=0).astype(out_dtype)
        # Unique initializer name.
        pname = f"{base.name}_snake_params"
        suffix = 0
        while pname in dag_model.initializers or pname in dag_model.nodes:
            suffix += 1
            pname = f"{base.name}_snake_params_{suffix}"
        dag_model.initializers[pname] = numpy_helper.from_array(
            np.ascontiguousarray(params), pname)
        attrs = dict(base.attributes or {})
        attrs["activation"] = "Snake"
        # Keep the bias input at index 2 (placeholder when absent), append
        # params at index 3.
        new_inputs = [dict(base.inputs[0]), dict(base.inputs[1])]
        if len(base.inputs) > 2 and base.inputs[2].get("name"):
            new_inputs.append(dict(base.inputs[2]))
        else:
            new_inputs.append({"name": "", "shape": []})
        new_inputs.append({"name": pname, "shape": [2, oc],
                           "dtype": onnx_dt, "value_dynamic": False})
        base.inputs = new_inputs
        base.attributes = attrs
        base.outputs = fe.outputs
        # Drop the FE; also drop its Constant producers if they have no other
        # readers and delete orphaned old alpha/ib initializers.
        old_names = [inp.get("name") for inp in fe.inputs]
        del dag_model.nodes[fe.name]
        still_read = set()
        for n in dag_model.nodes.values():
            for inp in n.inputs:
                nm = inp.get("name")
                if nm:
                    still_read.add(nm)
        for nm in old_names:
            if not nm or nm == base_out or nm == pname:
                continue
            if nm in still_read:
                continue
            if nm in dag_model.initializers:
                del dag_model.initializers[nm]
            pn = None
            for n in dag_model.nodes.values():
                if n.name == nm:
                    pn = n
                    break
            # Constant producers: delete if no output name is read anymore.
            prod = [n for n in dag_model.nodes.values()
                    if n.op_type == "Constant" and
                    any(o.get("name") == nm for o in n.outputs)]
            for p in prod:
                if not any(o.get("name") in still_read for o in p.outputs):
                    del dag_model.nodes[p.name]
        return True
