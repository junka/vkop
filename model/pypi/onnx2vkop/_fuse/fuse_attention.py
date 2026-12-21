"""The attention family.

The MatMul/Softmax/MatMul fold, the KV-cache rewire, the seq-major head fold,
the QKV component split, and the constant-index Gather fold the KV round
depends on.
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


class AttentionFusionPasses:
    @staticmethod
    def match_const_index_gather(dag_model):
        matches = []
        producer, _consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        for node in dag_model.nodes.values():
            if node.op_type != "Gather" or len(node.inputs) < 2 or not node.outputs:
                continue
            # 三条改写都会改这个张量的来源（换算子 / 变初始器），graph 输出的
            # 声明对它敏感，不碰。
            if any(o["name"] in graph_outputs for o in node.outputs):
                continue
            idx = FusionOptimizer._guard_const_array(
                node.inputs[1]["name"], dag_model, producer)
            if idx is None or idx.dtype.kind not in "iu" or idx.ndim > 1:
                continue
            in_shape = list(node.inputs[0].get("shape") or [])
            if not in_shape or len(idx.reshape(-1)) != idx.size:
                continue
            axis = FusionOptimizer._gather_axis(node, len(in_shape))
            if not (0 <= axis < len(in_shape)):
                continue
            matches.append({"node": node})
        return matches

    @staticmethod
    def fold_const_index_gather(dag_model, match) -> bool:
        node = match["node"]
        if node.name not in dag_model.nodes:
            return False
        producer = FusionOptimizer._ProducerLookup(dag_model)
        data_ref = node.inputs[0]
        data_name = data_ref["name"]
        out_name = node.outputs[0]["name"]
        in_shape = list(data_ref.get("shape") or [])
        idx = FusionOptimizer._guard_const_array(
            node.inputs[1]["name"], dag_model, producer)
        if idx is None or idx.dtype.kind not in "iu" or idx.ndim > 1 or not in_shape:
            return False
        axis = FusionOptimizer._gather_axis(node, len(in_shape))
        if not (0 <= axis < len(in_shape)):
            return False

        # (3) 常量表：转换期切片物化，表和节点一起消失。
        #     标量索引 + 一维表 → 结果是 rank-0，而 0 维初始器在 C++ 端
        #     Tensor<T> 里 size_ = 0（数据会丢），这种形状留给 (1)/(2) 与
        #     ConstantFolder。
        if not (idx.ndim == 0 and len(in_shape) == 1) \
                and out_name not in dag_model.initializers:
            try:
                table = FusionOptimizer._guard_const_array(
                    data_name, dag_model, producer)
            except Exception as e:
                table = None
                print(f"[fold_const_index_gather] table '{data_name}' "
                      f"undecodable ({e}); keeping Gather '{node.name}'")
            graph_inputs = {i["name"] for i in getattr(dag_model, "inputs", [])}
            if (table is not None and table.size
                    and data_name not in graph_inputs
                    and not FusionOptimizer._tensor_refs_elsewhere(
                        dag_model, data_name, node.name)):
                taken = np.ascontiguousarray(np.take(table, idx, axis=axis))
                dag_model.initializers[out_name] = numpy_helper.from_array(
                    taken, out_name)
                del dag_model.nodes[node.name]
                if data_name in dag_model.initializers:
                    del dag_model.initializers[data_name]
                else:
                    src = producer.get(data_name)
                    if src is not None and src.name in dag_model.nodes:
                        del dag_model.nodes[src.name]
                print(f"Materialized const-index Gather '{node.name}' -> "
                      f"initializer '{out_name}' ({list(table.shape)} "
                      f"{table.dtype} -> {list(taken.shape)}; table "
                      f"'{data_name}' dropped)")
                return True

        # (1) 单位长度 axis + 标量索引 → Squeeze（唯一的等价去维）。
        if idx.ndim == 0 and in_shape[axis] == 1:
            axes_name = f"{node.name}/squeeze_axes"
            if axes_name not in dag_model.initializers:
                dag_model.initializers[axes_name] = numpy_helper.from_array(
                    np.array([axis], dtype=np.int64), axes_name)
            dag_model.nodes[node.name] = Node(
                op_type="Squeeze",
                name=node.name,
                attributes={},
                inputs=[dict(data_ref),
                        {"name": axes_name, "shape": [1],
                         "dtype": TensorProto.INT64}],
                outputs=[node.outputs[0]],
            )
            print(f"Folded const-index Gather '{node.name}' -> Squeeze"
                  f"(axes=[{axis}]) (axis {axis} of {in_shape} has extent 1)")
            return True

        # (2) 索引恰是 [0..n-1] → Identity：删节点，消费者改接 data。
        if (idx.ndim == 1 and in_shape[axis] == int(idx.size)
                and np.array_equal(np.arange(idx.size, dtype=idx.dtype),
                                   idx.reshape(-1))
                and out_name not in getattr(dag_model, "causal_mask_inputs", ())):
            for other in dag_model.nodes.values():
                if other.name == node.name:
                    continue
                for inp in other.inputs:
                    if inp["name"] == out_name:
                        inp["name"] = data_name
            del dag_model.nodes[node.name]
            print(f"Folded identity Gather '{node.name}' (indices "
                  f"0..{idx.size - 1} over axis {axis}) -> '{data_name}'")
            return True

        return False

    @staticmethod
    def match_attention(dag_model):
        """Match the *post-fold* fused-attention subgraph.

        The pattern (scale and mask optional; the scale must be *inside* the
        mask Add, which is the order every real export uses):

              Q         K          V
              |         |          |
              |     [Transpose]?   |
              \\        |          |
               MatMul_qk           |
                  |                |
              [Mul/Div(scale)]     |    (HF: QK^T * head_dim**-0.5)
              [Add(att_mask)]      |    (HF: + attention_bias)
                  |                |
               Softmax             |
                  \\               /
                   -----MatMul_v--
                          |
                          Y

        Emits ``Attention(Q, K, V[, mask]) -> Y``, deleting the scale Mul/Div,
        the mask Add, the Softmax, both MatMuls and an unfolded K Transpose.
        ``softmax((QK^T + mask) * s)`` is *not* this pattern — the kernel
        scales QK^T only, so it declines and the MatMul epilogue keeps it.

        Two properties this matcher must have:

        * **Sound.** Every node it deletes is checked single-consumer first.
          The version this replaced checked none of that, required a scale-only
          Q path *and* a scale+transpose K path (so it never matched a modern
          graph, which scales QK^T after the MatMul), and emitted an op the
          runtime did not have. A fold here rewrites a live subgraph, so the
          single-consumer invariant is what makes the deletion safe.
        * **Bounded by what the kernel actually needs.** rank-4 ``[B,H,s,D]``
          inputs, a static even head_dim <= 256 (the shader's compile-time
          envelope), and consistent head counts. Everything else — batch, seq,
          kv_len — is read from the bound tensors at execute() time, so the
          decoder graph's symbolic ``[-1,16,-1,128]`` Q is fine and its 28
          attention blocks route through this op. (The previous kernel staged
          the whole KV row in shared memory and so declined anything symbolic;
          the tiled/online-softmax kernel lifted that.)
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        def _single_consumer(name):
            cs = consumers.get(name, [])
            return cs[0][0] if len(cs) == 1 else None

        def _to_float(v):
            """A 1-element scalar as a python float, or None. Initializers
            arrive as TensorProtos and folded Constants as ndarrays, but a
            plain numpy scalar (np.float32) is neither an ndarray nor a
            TensorProto, so fall back to float() rather than failing."""
            if v is None:
                return None
            try:
                import numpy as np

                arr = v if isinstance(v, np.ndarray) else None
                if arr is None:
                    from onnx import numpy_helper

                    arr = numpy_helper.to_array(v)
                if arr.size == 1:
                    return float(arr.reshape(-1)[0])
            except Exception:
                try:
                    return float(v)
                except Exception:
                    return None
            return None

        def _scalar_const(node):
            """(value, input_index) if node is a Mul/Div with a scalar
            initializer/Constant operand, else None. Constant `value` attrs are
            stored as ndarrays by the loader while initializers stay
            TensorProtos — _to_float accepts both."""
            for i, inp in enumerate(node.inputs):
                v = _to_float(dag_model.initializers.get(inp["name"]))
                if v is not None:
                    return v, i
                p = producer.get(inp["name"])
                if p is not None and p.op_type == "Constant":
                    val = p.attributes.get("value")
                    if val is not None:
                        v = _to_float(val)
                        if v is not None:
                            return v, i
                    if "value_float" in p.attributes:
                        return float(p.attributes["value_float"]), i
            return None

        def _is_scale_node(node):
            return (node is not None and node.op_type in ("Mul", "Div")
                    and len(node.inputs) == 2 and _scalar_const(node) is not None)

        def _add_side(inp):
            """Classify an Add operand: the QK data side feeds a MatMul or a
            scale node; the mask side feeds anything else."""
            p = producer.get(inp["name"])
            if p is None:
                return "mask"
            if p.op_type == "MatMul" or _is_scale_node(p):
                return "data"
            return "mask"

        def _dim_ok(got, want):
            """A recorded dim matches unless both are concrete and differ
            (<= 0 is the symbolic/unknown sentinel)."""
            return got <= 0 or want <= 0 or got == want

        matches = []
        for softmax_node in list(dag_model.nodes.values()):
            if softmax_node.op_type != "Softmax":
                continue
            if len(softmax_node.inputs) != 1 or len(softmax_node.outputs) != 1:
                continue
            sx_out = softmax_node.outputs[0]

            # Softmax feeds exactly one MatMul: P @ V.
            mm_v = _single_consumer(sx_out["name"])
            if mm_v is None or mm_v.op_type != "MatMul":
                continue
            if int(mm_v.attributes.get("transB", 0) or 0) != 0:
                continue
            if len(mm_v.inputs) != 2:
                continue
            v_side = [i for i in mm_v.inputs if i["name"] != sx_out["name"]]
            if len(v_side) != 1:
                continue
            v_input = v_side[0]

            # Peel the optional scale / mask back down to the QK MatMul.
            scale_val = 1.0
            scale_node = None
            add_node = None
            mask_input = None
            matmul_qk = None
            data_name = softmax_node.inputs[0]["name"]
            for _ in range(3):
                p = producer.get(data_name)
                if p is None:
                    break
                if p.op_type == "MatMul":
                    matmul_qk = p
                    break
                if len(p.inputs) != 2:
                    break
                # p's output has at least one consumer (the node below); a
                # _single_consumer() of None means zero *or* several, and
                # deleting a node with several is the unsound case.
                if _single_consumer(p.outputs[0]["name"]) is None:
                    break
                if p.op_type in ("Mul", "Div"):
                    if scale_node is not None:
                        break
                    sc = _scalar_const(p)
                    if sc is None:
                        break
                    val, idx = sc
                    if p.op_type == "Div" and idx != 1:
                        break  # Div(const, x) is not a scale
                    scale_val = (scale_val * val if p.op_type == "Mul"
                                 else scale_val / val)
                    scale_node = p
                    data_name = p.inputs[1 - idx]["name"]
                elif p.op_type == "Add":
                    # The kernel applies scale to QK^T only. Once a scale has
                    # been peeled, this Add is *outside* it — softmax((QK^T +
                    # mask) * s) scales the mask too, which this op cannot
                    # reproduce (the mask is a runtime tensor). Decline; the
                    # scale+bias MatMul epilogue keeps that form.
                    if add_node is not None or scale_node is not None:
                        break
                    data = [i for i in p.inputs if _add_side(i) == "data"]
                    masks = [i for i in p.inputs if _add_side(i) == "mask"]
                    if len(data) != 1 or len(masks) != 1:
                        break  # ambiguous: both look like data, or neither does
                    add_node = p
                    mask_input = masks[0]
                    data_name = data[0]["name"]
                else:
                    break

            # Two accepted QK forms:
            #
            #   [A, B]           plain MatMul, with the scale/mask as separate
            #                    Mul/Add nodes that the walk above peeled.
            #   [A, B, bias]     the same thing after
            #                    fuse_scale_bias_into_matmul folded
            #                    `((A@B) * s) + bias` into the MatMul as
            #                    epi_scale/epi_bias (ops/Matmul.hpp binding 6).
            #                    That pass runs in POST_ELEMWISE, so from its
            #                    round onward EVERY attention QK is this form.
            #                    Requiring 2 inputs here is what silently cost
            #                    28 of 28 blocks on Qwen3-VL once the epilogue
            #                    had fired.
            if matmul_qk is None or len(matmul_qk.inputs) not in (2, 3):
                continue
            if len(matmul_qk.inputs) == 3:
                # The fold is only this pattern when the third operand is the
                # attention bias and the scale is the folded scalar. Any other
                # 3-input MatMul (a quantized weight's [A, B, scale]) is not a
                # QK and must not be turned into Attention.
                if not (matmul_qk.attributes.get("epi_scale") is not None
                        and matmul_qk.attributes.get("epi_bias")):
                    continue
                # `epi_scale` is known here (the walk saw no Mul/Div); the
                # `epi_bias` operand IS this block's mask. Both are exactly
                # what fold_attention emits as attributes/inputs, so nothing
                # is lost by not having peeled them.
                epi_scale = float(matmul_qk.attributes.get("epi_scale") or 1.0)
                if scale_node is not None or add_node is not None:
                    # A scale/mask was peeled *outside* an already-epilogued
                    # MatMul: `(((A@B)*s1)+b1)*s2 ...`. Attention reproduces
                    # exactly one scale and one mask, so layering the epi on
                    # top of a peel would silently drop one of them.
                    continue
                scale_val = epi_scale
                mask_input = matmul_qk.inputs[2]
            if _single_consumer(matmul_qk.outputs[0]["name"]) is None:
                continue
            # The kernel reads A in [.., rows, dim] and B in [.., dim, rows];
            # a transA would hand it one of these already transposed and the
            # head_dim check below would read the wrong axis.
            if int(matmul_qk.attributes.get("transA", 0) or 0) != 0:
                continue
            if int(mm_v.attributes.get("transA", 0) or 0) != 0:
                continue

            # Q and K. transB=1 (fuse_transpose_into_matmul@85 folded K's
            # transpose away) means B is the un-transposed [B,Hkv,kv,D] K —
            # exactly what the op wants. Otherwise accept an explicit 4-D
            # last-two-dims Transpose on B.
            q_in = k_in = transpose_k = None
            if int(matmul_qk.attributes.get("transB", 0) or 0) == 1:
                q_in, k_in = matmul_qk.inputs[0], matmul_qk.inputs[1]
            else:
                tp = producer.get(matmul_qk.inputs[1]["name"])
                if (tp is not None and tp.op_type == "Transpose"
                        and len(tp.inputs) == 1
                        and _single_consumer(tp.outputs[0]["name"]) is not None
                        and list(tp.attributes.get("perm", [])) == [0, 1, 3, 2]):
                    q_in, k_in, transpose_k = matmul_qk.inputs[0], tp.inputs[0], tp
            if q_in is None:
                continue
            # The kernel reads Q/K/V in [B,H,s,D] with no further permute; a
            # Transpose feeding any of them means the memory layout is
            # something else, so decline.
            if any(producer.get(t["name"]) is not None
                   and producer[t["name"]].op_type == "Transpose"
                   for t in (q_in, k_in, v_input)):
                continue

            q_shape = list(q_in.get("shape") or [])
            k_shape = list(k_in.get("shape") or [])
            v_shape = list(v_input.get("shape") or [])
            if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
                continue
            # Batch/seq/kv may be symbolic (recorded as -1): the kernel reads
            # them from the bound tensors at execute() time, so the decoder
            # graph's [-1,16,-1,128] Q reaches the op. What must be static is
            # what the shader's compile-time envelope depends on: head_dim
            # (MAX_HD, even-for-half2) and the head counts' divisibility.
            batch, num_heads, _seq, head_dim = q_shape
            kb, num_kv_heads, kv_len, kd = k_shape
            vb, vhkv, vkv, vd = v_shape
            if head_dim <= 0 or head_dim > 256 or head_dim % 2 != 0:
                continue
            if kd != head_dim or vd != head_dim:
                continue
            if kb != batch or vb != batch:
                continue
            if vhkv != num_kv_heads or vkv != kv_len:
                continue
            if num_heads == 0 or num_kv_heads == 0 or kv_len == 0:
                continue  # a genuinely empty dim, not a symbolic one
            if (num_heads > 0 and num_kv_heads > 0
                    and num_heads % num_kv_heads != 0):
                continue

            # The fused kernel reads the additive bias as ONE flat [B,S,kv]
            # block, indexed (b*S+s)*kv + j. Only a [B,1,S,kv] bias (which is
            # what HF exports and what the drivers ResizeInput per round) or a
            # batch-1 [S,kv] matrix lives in that layout. A per-head
            # [B,H,S,kv] bias, a [1,1,1,kv] row broadcast, or anything else
            # addresses the wrong element — or runs off the end — and no later
            # pass can see it. Declining the fusion keeps the graph's own
            # QK^T + mask Add, which is correct. (Dims the converter baked to
            # 1 are placeholders the driver resizes at run time, so this
            # compares the *recorded* dims; the runtime re-checks the real
            # element count and both are non-negative-or-unknown.)
            if mask_input is not None:
                m_shape = list(mask_input.get("shape") or [])
                ok = False
                if len(m_shape) == 4:
                    mb, mh, ms, mkv = m_shape
                    ok = (mh in (1, -1, 0) and _dim_ok(mb, batch)
                          and _dim_ok(ms, _seq) and _dim_ok(mkv, kv_len))
                elif len(m_shape) == 2 and batch == 1:
                    ok = _dim_ok(m_shape[0], _seq) and _dim_ok(m_shape[1], kv_len)
                if not ok:
                    continue

            nodes_to_delete = [matmul_qk, softmax_node, mm_v]
            for extra in (add_node, scale_node, transpose_k):
                if extra is not None:
                    nodes_to_delete.append(extra)

            matches.append({
                "q_input": q_in,
                "k_input": k_in,
                "v_input": v_input,
                "mask_input": mask_input,
                "scale_val": scale_val,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "matmul_v": mm_v,
                "nodes_to_delete": nodes_to_delete,
            })

        print(f"Found {len(matches)} attention patterns for potential fusion")
        return matches

    @staticmethod
    def fold_attention(dag_model, match) -> bool:
        """Emit Attention(Q, K, V[, mask]) -> Y, reusing the final MatMul's
        output tensor. Q/K/V and the mask are shared tensors (or graph inputs)
        and are NOT deleted — only the per-layer op chain is."""
        mm_v = match["matmul_v"]

        inputs = [match["q_input"], match["k_input"], match["v_input"]]
        if match["mask_input"] is not None:
            inputs.append(match["mask_input"])

        attrs = {
            "num_heads": match["num_heads"],
            "num_kv_heads": match["num_kv_heads"],
            # Causality rides the additive mask the graph already exports (HF
            # materializes attention_bias as [B,1,S,kv]) — the kernel does not
            # synthesize it. Whether that mask is the *standard causal* one
            # (0 at j <= kv - q + i, fp16 min above) is the one thing the
            # graph cannot show, so it is taken from the model's declaration
            # (`vkop_causal_mask:<tensor>` metadata, or VKOP_CAUSAL_MASK at
            # conversion time). With it the kernel stops a causal row's KV
            # sweep at its diagonal, which halves a causal prefill; without
            # it the whole row is swept. The mask itself is applied either
            # way, so the flag can only change the speed, never the answer.
            "causal": 0,
        }
        if match["mask_input"] is not None and match["mask_input"].get(
            "name"
        ) in getattr(dag_model, "causal_mask_inputs", ()):
            attrs["mask_causal"] = 1
        if match["scale_val"] != 1.0:
            attrs["scale"] = match["scale_val"]

        fused = Node(
            op_type="Attention",
            name=f"Attention_fused_{mm_v.name}",
            attributes=attrs,
            inputs=inputs,
            outputs=mm_v.outputs[:],
        )
        for n in match["nodes_to_delete"]:
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused

        print(f"Fused Attention pattern into '{fused.name}'")
        return True

    @staticmethod
    def match_kv_cache_append(dag_model):
        """Match the KV-cache rotation around an already-fused Attention.

        HF's cached decode path never keeps one KV tensor; every layer rotates
        it with a 7-node chain whose cost is linear in the context:

            past_key_values_L [1,2,Hkv,kv_past,D]        (graph input, driver-
                |             |                            preallocated to max_kv)
            Gather(axis=1,0) Gather(axis=1,1)             K history / V history
                 |               |
                 |          Transpose_2   Add_1          this round's projections
                 |               |         |
              Concat_5(ax=2)  Concat_6(ax=2)              K_full / V_full
                 |    |          |    |
                 |    Unsqueeze_32  Unsqueeze_33          (both axes=[1])
                 |        |             |
                 |        ---Concat_12(ax=1)---           present_key_values_L
                 |                            |
            Attention(Q,K_full,V_full,mask)  |           (both K_full/V_full feed
                 |                           |            it *and* the rotation)
                 Y                  present_key_values_L  (graph output)

        Every round both Concats *copy the entire past*, and the two Gathers copy
        it again: 2 Gather + 2 Concat + 2 Unsqueeze + 1 Concat = 7 dispatches per
        layer, 196 per round, moving ~4x the cache. Measured on Qwen3-VL that is
        48-50% of a decode round at kv_len=1024 and 69-71% at 4096.

        The Attention op's cache form subsumes all of it: it takes the history
        straight from `past` (a preallocated [1,2,Hkv,cap,D] SSBO it reads at the
        buffer's own row pitch — appending S rows never moves the past) plus the
        S fresh rows, and appends them to `present` in the same dispatch. So this
        fold rewires K_full/V_full to their *new-rows* operands, hands `past` to
        the op as input 3, makes `present` its output 1, and deletes all 7 nodes.

        Every deleted node is checked single-consumer first: K_full and V_full
        are the only tensors here with two consumers (the Attention and its
        Unsqueeze), and a fold that mis-deletes one would rewrite a live
        subgraph. The Gather index must be 0 for K and 1 for V — that is the
        [1,2,...] layout the op hardcodes — and both gathers must read the *same*
        graph input, which is what makes it a cache rather than two unrelated
        slices.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_inputs = {i["name"] for i in dag_model.inputs}
        graph_outputs = {o["name"] for o in dag_model.outputs}

        def _int_scalar(name):
            """The value of a scalar initializer / Constant output, or None.
            The loader folds Constants into initializers, but a pass that ran
            earlier may have left the node, so check both."""
            v = dag_model.initializers.get(name)
            if v is None:
                p = producer.get(name)
                if p is not None and p.op_type == "Constant":
                    v = p.attributes.get("value")
            if v is None:
                return None
            try:
                import numpy as np

                if not isinstance(v, np.ndarray):
                    from onnx import numpy_helper

                    v = numpy_helper.to_array(v)
                if v.size != 1:
                    return None
                return int(v.reshape(-1)[0])
            except Exception:
                return None

        def _float_scalar(name):
            """_int_scalar's float twin: the value of a scalar fp32 initializer
            (an fp8 cache's per-tensor Q/DQ scale), or None."""
            v = dag_model.initializers.get(name)
            if v is None:
                p = producer.get(name)
                if p is not None and p.op_type == "Constant":
                    v = p.attributes.get("value")
            if v is None:
                return None
            try:
                import numpy as np

                if not isinstance(v, np.ndarray):
                    from onnx import numpy_helper

                    v = numpy_helper.to_array(v)
                if v.size != 1:
                    return None
                return float(v.reshape(-1)[0])
            except Exception:
                return None

        def _axis(node, default=0):
            v = node.attributes.get("axis", default)
            try:
                return int(v)
            except Exception:
                return default

        def _single_consumer(name):
            cs = consumers.get(name, [])
            return cs[0][0] if len(cs) == 1 else None

        def _unsqueezed_at_1(node, src_shape):
            """`node` is Unsqueeze(src) -> a tensor of one higher rank with the
            new axis at 1 and every other dim preserved. Reads the shape rather
            than the axes operand: opset>=13 carries axes as an input, older
            ones as an attribute, and both mean the same thing here."""
            if node is None or node.op_type != "Unsqueeze" or len(node.inputs) < 1:
                return False
            if _single_consumer(node.outputs[0]["name"]) is None:
                return False
            out = list(node.outputs[0].get("shape") or [])
            if len(out) != len(src_shape) + 1 or out[1] != 1:
                return False
            return out[0] == src_shape[0] and out[2:] == list(src_shape[1:])

        matches = []
        for att in list(dag_model.nodes.values()):
            if att.op_type != "Attention" or len(att.inputs) < 3:
                continue
            k_full, v_full = att.inputs[1], att.inputs[2]
            kc = producer.get(k_full["name"])
            vc = producer.get(v_full["name"])
            if kc is None or vc is None:
                continue
            if kc.op_type != "Concat" or vc.op_type != "Concat":
                continue
            if _axis(kc) not in (2, -2) or _axis(vc) not in (2, -2):
                continue
            if len(kc.inputs) != 2 or len(vc.inputs) != 2:
                continue
            # [history, fresh rows] — the order the kernel indexes from kv_past.
            g_k, k_new = producer.get(kc.inputs[0]["name"]), kc.inputs[1]
            g_v, v_new = producer.get(vc.inputs[0]["name"]), vc.inputs[1]
            if g_k is None or g_v is None:
                continue
            if g_k.op_type != "Gather" or g_v.op_type != "Gather":
                continue
            if len(g_k.inputs) != 2 or len(g_v.inputs) != 2:
                continue
            if _axis(g_k, 1) != 1 or _axis(g_v, 1) != 1:
                continue
            past_k, past_v = g_k.inputs[0], g_v.inputs[0]
            if past_k["name"] != past_v["name"]:
                continue
            # An fp8 cache stores the graph's past/present as E4M3 bytes and
            # wraps the boundary in a DequantizeLinear (past -> fp16) /
            # QuantizeLinear (fp16 -> present), so the Gathers read the DQ's
            # output rather than the graph input. Follow that pair: folding it
            # into the op is what lets an fp8 cache stay in place (past ==
            # present) instead of routing the whole history through an fp16
            # intermediate every round — and it is the only way an fp8 cache can
            # take the ring, which requires the history not to move.
            cache_scale = None
            dq_node = producer.get(past_k["name"])
            if dq_node is not None and dq_node.op_type == "DequantizeLinear":
                if len(dq_node.inputs) < 2:
                    continue
                cache_scale = _float_scalar(dq_node.inputs[1]["name"])
                if cache_scale is None or cache_scale <= 0.0:
                    continue
                # The DQ must feed nothing but the two Gathers, or deleting it
                # would strand a live consumer.
                dq_cons = consumers.get(past_k["name"], [])
                if len(dq_cons) != 2:
                    continue
                if not ((dq_cons[0][0] is g_k and dq_cons[1][0] is g_v) or
                        (dq_cons[0][0] is g_v and dq_cons[1][0] is g_k)):
                    continue
                past_k = dq_node.inputs[0]
            if past_k["name"] not in graph_inputs:
                continue  # a cache the driver did not allocate is not a cache
            if past_k["name"] in graph_outputs:
                continue
            # K on dim-1 index 0, V on 1 — the op's layout, and the layout the
            # driver's KVCache::feedback() reads back.
            if _int_scalar(g_k.inputs[1]["name"]) != 0:
                continue
            if _int_scalar(g_v.inputs[1]["name"]) != 1:
                continue
            # The history slices must feed nothing but their Concat; otherwise
            # some other consumer is reading the past and would keep doing so
            # against a tensor this fold stops producing.
            if _single_consumer(g_k.outputs[0]["name"]) is not kc:
                continue
            if _single_consumer(g_v.outputs[0]["name"]) is not vc:
                continue
            # K_full/V_full feed exactly the Attention and their Unsqueeze.
            k_cons = consumers.get(k_full["name"], [])
            v_cons = consumers.get(v_full["name"], [])
            if len(k_cons) != 2 or len(v_cons) != 2:
                continue
            usq_k = next((c[0] for c in k_cons
                          if c[0].op_type == "Unsqueeze" and c[1] == 0), None)
            usq_v = next((c[0] for c in v_cons
                          if c[0].op_type == "Unsqueeze" and c[1] == 0), None)
            if usq_k is None or usq_v is None:
                continue
            if not any(c[0] is att for c in k_cons):
                continue
            if not any(c[0] is att for c in v_cons):
                continue
            k_shape = list(k_full.get("shape") or [])
            v_shape = list(v_full.get("shape") or [])
            if not _unsqueezed_at_1(usq_k, k_shape):
                continue
            if not _unsqueezed_at_1(usq_v, v_shape):
                continue
            # Both Unsqueezes feed one Concat(axis=1) — the `present` tensor,
            # which must be the graph output the driver preallocates.
            present_node = _single_consumer(usq_k.outputs[0]["name"])
            if present_node is None or present_node is not _single_consumer(
                    usq_v.outputs[0]["name"]):
                continue
            if present_node.op_type != "Concat" or len(present_node.inputs) != 2:
                continue
            if _axis(present_node) not in (1, -4):
                continue
            present_out = present_node.outputs[0]
            q_node = None
            if present_out["name"] not in graph_outputs:
                # fp8 cache: the present Concat feeds a QuantizeLinear whose fp8
                # output is the graph output. Both sides must share one scale —
                # the exporter emits a single per-tensor initializer — or the
                # round trip would not be the one the graph describes.
                if cache_scale is None:
                    continue
                q_node = _single_consumer(present_out["name"])
                if (q_node is None or q_node.op_type != "QuantizeLinear" or
                        len(q_node.inputs) < 2):
                    continue
                q_scale = _float_scalar(q_node.inputs[1]["name"])
                if q_scale is None or q_scale != cache_scale:
                    continue
                if q_node.outputs[0]["name"] not in graph_outputs:
                    continue
                present_out = q_node.outputs[0]

            matches.append({
                "attention": att,
                "k_new": k_new,
                "v_new": v_new,
                "past": past_k,
                "present": present_out,
                "cache_scale": cache_scale,
                "nodes_to_delete": [g_k, g_v, kc, vc, usq_k, usq_v,
                                    present_node] +
                                   ([dq_node] if dq_node is not None else []) +
                                   ([q_node] if q_node is not None else []),
            })

        print(f"Found {len(matches)} KV-cache append patterns for potential fusion")
        return matches

    @staticmethod
    def fold_kv_cache_append(dag_model, match) -> bool:
        """Rewire an Attention to the cache form and drop the rotation.

        `past` and `present` are graph inputs/outputs the driver allocated, so
        they are NOT deleted — only the 7-node rotation between them. Output 0
        keeps the MatMul's tensor name; output 1 takes `present`'s, which is how
        the runtime resolves it back to the preallocated buffer.
        """
        att = match["attention"]
        inputs = [att.inputs[0], match["k_new"], match["v_new"], match["past"]]
        inputs += att.inputs[3:]  # the additive mask, when the graph has one
        # A sliding-window ring needs the slot of logical row 0, which no shape
        # carries. The exporter declares it as a 1-element int32 graph input
        # `kv_ring_head`; when present, hand it to the op as a trailing input
        # (after the mask — the op finds it by dtype) and declare the ring. A
        # graph without it converts exactly as before.
        has_ring = any(i["name"] == "kv_ring_head"
                       for i in getattr(dag_model, "inputs", []))
        if has_ring:
            inputs.append({"name": "kv_ring_head"})
        att.inputs = inputs
        att.outputs = att.outputs[:1] + [match["present"]]
        # The cache replaces the mask-carried causality *and* the Concat-chain
        # present tensor; both are attributes the op reads at execute() time.
        att.attributes = dict(att.attributes)
        att.attributes["has_cache"] = 1
        if has_ring:
            att.attributes["has_ring"] = 1
        # fp8 cache: the Q/DQ pair that used to wrap the boundary is gone, so
        # the op owns the scale (it decodes on read, encodes on write). Present
        # only when the matcher followed that pair, so an fp16 cache is
        # unaffected.
        if match.get("cache_scale") is not None:
            att.attributes["cache_scale"] = float(match["cache_scale"])
            # NVFP4 cache: the op stores each D-value head-row as D/2 nibble
            # bytes plus D/16 E4M3 block scales (attention.comp NV_ROW_WORDS),
            # so past/present are 4-bit slot arrays whose last axis is 9*D/8,
            # not D. Declared here, where the format stops being a graph Q/DQ
            # pair and becomes the op's storage, so the runtime allocates and
            # the driver pitches the cache at the real row size.
            FusionOptimizer._widen_nvfp4_cache(dag_model, att, match)
        for n in match["nodes_to_delete"]:
            del dag_model.nodes[n.name]
        print(f"Fused KV-cache append into '{att.name}' "
              f"(present={match['present']['name']})")
        return True

    @staticmethod
    def _attn_head_reorder_rank4(dag_model, producer, consumers, tdict):
        """{"transpose", "src", "unsqueeze": None} when `tdict` is the
        rank-4 native [B,H,S,D] view reached from a rank-4 seq-major
        [B,S,H,D] tensor by a single Transpose(perm=[0,2,1,3]), else None.
        This is the chain a transformer export leaves when its Q/K/V
        projections are reshaped to [B,S,H,D] and then transposed for
        Attention (Q/K are usually consumed earlier by a RotaryEmbedding that
        reads the untransposed form; V survives to here)."""
        cs = consumers.get(tdict["name"], [])
        if len(cs) != 1:
            return None
        tr = producer.get(tdict["name"])
        if (tr is None or tr.op_type != "Transpose" or len(tr.outputs) != 1
                or len(consumers.get(tr.outputs[0]["name"], [])) != 1
                or len(tr.inputs) != 1):
            return None
        perm = tr.attributes.get("perm")
        if not isinstance(perm, list) or [int(p) for p in perm] != [0, 2, 1, 3]:
            return None
        src = tr.inputs[0]
        sdims = src.get("shape")
        if sdims is None or len(sdims) != 4:
            return None
        return {"unsqueeze": None, "transpose": tr, "src": src}

    @staticmethod
    def _attn_chain_like(dag_model, producer, tdict):
        """True when an operand this pass refuses to fold anyway still looks
        like a head-reorder chain (an Unsqueeze of a Transpose [1,0,2], or a
        Transpose [0,2,1,3]) — a malformed chain is declined rather than
        treated as an already-native operand."""
        n = producer.get(tdict["name"])
        if n is None:
            return False
        if n.op_type == "Unsqueeze" and n.inputs:
            p = producer.get(n.inputs[0]["name"])
            if p is not None and p.op_type == "Transpose":
                perm = p.attributes.get("perm")
                if isinstance(perm, list) and [int(x) for x in perm] == [1, 0, 2]:
                    return True
        if n.op_type == "Transpose":
            perm = n.attributes.get("perm")
            if isinstance(perm, list) and [int(x) for x in perm] in (
                    [0, 2, 1, 3], [1, 0, 2]):
                return True
        return False

    @staticmethod
    def match_attention_seq_major(dag_model):
        """Match a fused Attention whose Q/K/V (some or all) are wrapped in a
        head-reorder chain and/or whose output is transposed straight back.

        The per-operand layout bits the op takes (shaders/common/seq_layout.comp)
        let a partial fold happen: a transformer's Q/K arrive head-major from a
        RotaryEmbedding that already read the untransposed tensor, V comes
        straight from a Reshape-plus-Transpose chain, and Y is transposed back
        for o_proj. Nothing about the op's addressing requires the four
        operands to agree, so each matching chain is folded independently and
        its bit — Q 1, K 2, V 4, Y 8 — is set in the `seq_major` attribute.
        A mask equal to 1 would be indistinguishable from the legacy "all
        seq-major" value 1, so that case is refused; all four bits are emitted
        as the legacy 1 so older readers keep working."""
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        matches = []
        for node in list(dag_model.nodes.values()):
            if node.op_type != "Attention":
                continue
            if len(node.inputs) < 3 or len(node.outputs) < 1:
                continue
            # An op may already carry a layout mask from an earlier round: a
            # KV-cache fold in round 2 turns V into a Transpose that was not
            # visible when the Y bit was set in round 1. Accumulate additional
            # bits onto the existing mask; operands already declared are done.
            raw = int(node.attributes.get("seq_major", 0) or 0)
            old_mask = 15 if (raw == 1 or raw < 0) else (raw & 15)
            # All four bits already folded: nothing left to match.
            if old_mask == 15:
                continue
            # An op whose operands are already the rank-3 pre-permute form is
            # malformed for the native read; decline.
            chains = []
            mask = old_mask
            ok = True
            for i in (0, 1, 2):
                if old_mask & (1 << i):
                    chains.append(None)
                    continue
                tdict = node.inputs[i]
                c = FusionOptimizer._attn_head_reorder(
                    dag_model, producer, consumers, tdict)
                if c is None:
                    c = FusionOptimizer._attn_head_reorder_rank4(
                        dag_model, producer, consumers, tdict)
                if c is not None:
                    chains.append(c)
                    mask |= 1 << i
                    continue
                if FusionOptimizer._attn_chain_like(dag_model, producer, tdict):
                    ok = False
                    break
                if len(tdict.get("shape") or []) != 4:
                    ok = False
                    break
                chains.append(None)
            if not ok:
                continue

            # The head counts the op will derive from the shapes must be the
            # ones this graph was built for; a mismatch means the operands
            # were reordered somewhere upstream and the pairing is wrong.
            want = [node.attributes.get("num_heads"),
                    node.attributes.get("num_kv_heads"),
                    node.attributes.get("num_kv_heads")]
            for i, w in enumerate(want):
                if w is None or (old_mask & (1 << i)):
                    continue
                tdict = chains[i]["src"] if chains[i] is not None else node.inputs[i]
                dims = tdict.get("shape") or []
                if chains[i] is not None:
                    # Rank 3 [S,H,D] (vision tower) or rank 4 [B,S,H,D].
                    got = dims[1] if len(dims) == 3 else (
                        dims[2] if len(dims) == 4 else None)
                else:
                    got = dims[1] if len(dims) >= 2 else None
                if not FusionOptimizer._dim_matches(got, int(w)):
                    ok = False
                    break
            if not ok:
                continue

            # The undo Transpose: Y is written in seq-major order too, so it
            # must go, or the result comes out swapped twice.
            y_name = node.outputs[0]["name"]
            cs = consumers.get(y_name, [])
            out_tensor = node.outputs[0]
            otr = osq = None
            if not (old_mask & 8) and len(cs) == 1:
                cand = cs[0][0]
                osq_cand = None
                want_perm = [0, 2, 1, 3]
                if (cand.op_type == "Squeeze" and len(cand.outputs) == 1
                        and FusionOptimizer._axes_as_list(dag_model, cand)
                        == [0]):
                    sq_cs = consumers.get(cand.outputs[0]["name"], [])
                    if len(sq_cs) != 1:
                        cand = None
                    else:
                        osq_cand, cand = cand, sq_cs[0][0]
                        want_perm = [1, 0, 2]
                if (cand is not None and cand.op_type == "Transpose"
                        and len(cand.outputs) == 1):
                    operm = cand.attributes.get("perm")
                    if (isinstance(operm, list)
                            and [int(p) for p in operm] == want_perm):
                        otr, osq = cand, osq_cand
                        out_tensor = cand.outputs[0]
                        mask |= 8

            # Nothing new for this node.
            if mask == old_mask:
                continue
            # 1 is the legacy "all seq-major" encoding; a partial mask must
            # not collide with it (the converter never emits a Q-only mask).
            if mask == 1:
                continue

            nodes_to_delete = []
            for c in chains:
                if c is not None:
                    nodes_to_delete.append(c["transpose"])
                    if c["unsqueeze"] is not None:
                        nodes_to_delete.append(c["unsqueeze"])
            if otr is not None:
                nodes_to_delete.append(otr)
                if osq is not None:
                    nodes_to_delete.append(osq)
            matches.append({
                "attention": node,
                "chains": chains,
                "mask": mask,
                "out_transpose": otr,
                "out_unsqueeze": osq,
                "out_tensor": out_tensor,
                "nodes_to_delete": nodes_to_delete,
            })
        return matches

    @staticmethod
    def fold_attention_seq_major(dag_model, match) -> bool:
        """Move the op's read point onto the pre-permute operands that matched,
        take over the undo Transpose's output tensor when it folded, and
        declare the per-operand layout mask (all four as the legacy 1)."""
        att = match["attention"]
        att.inputs = list(att.inputs)
        for i, chain in enumerate(match["chains"]):
            if chain is not None:
                att.inputs[i] = chain["src"]
        # Y now carries the layout the undo Transpose used to produce, so it
        # takes over that tensor: the consumers that named it keep resolving.
        att.outputs = [match["out_tensor"]] + list(att.outputs[1:])
        att.attributes = dict(att.attributes)
        mask = int(match["mask"])
        att.attributes["seq_major"] = 1 if mask == 15 else mask
        for n in match["nodes_to_delete"]:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        what = ("all operands" if mask == 15 else
                "+".join(s for s, b in
                         (("Q", 1), ("K", 2), ("V", 4), ("Y", 8)) if mask & b))
        print(f"Folded the Q/K/V head-reorder into '{att.name}' "
              f"(seq_major={att.attributes['seq_major']}: {what})")
        return True

    @staticmethod
    def match_attention_flat_output(dag_model):
        """Match an Attention whose Y feeds one Reshape that only flattens the
        last two axes: [B,S,H,D] -> [B,S,H*D] (or, for a batch-1 encoder,
        [S,H*D]).

        fuse_attention_seq_major has already made Y seq-major, whose bytes are
        the contiguous [B,S,H*D] layout already; the Reshape is pure metadata
        (one host-side shape resolve and one graph level per layer). Declaring
        `y_flat` on the op lets execute() publish the flat shape directly and
        the Reshape node disappears (LLM 28, visual 24).
        """
        _producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        producers = FusionOptimizer.producer_of(dag_model)

        def dim_compat(got, want):
            if not isinstance(got, int) or not isinstance(want, int):
                return True
            if got < 0 or want < 0:
                return True
            return got == want

        matches = []
        for node in list(dag_model.nodes.values()):
            if node.op_type != "Attention":
                continue
            if len(node.inputs) < 3 or len(node.outputs) < 1:
                continue
            attrs = node.attributes or {}
            if "y_flat" in attrs:
                continue
            raw = attrs.get("seq_major", 0) or 0
            try:
                raw = int(raw)
            except (TypeError, ValueError):
                continue
            bits = 15 if (raw == 1 or raw < 0) else (raw & 15)
            if not (bits & 8):
                continue  # Y is not seq-major: its bytes are [B,H,S,D]
            y_name = node.outputs[0]["name"]
            rs = FusionOptimizer.single_consumer(dag_model, consumers, y_name)
            if rs is None or rs.op_type != "Reshape":
                continue
            if len(rs.inputs) < 1 or len(rs.outputs) != 1:
                continue
            if rs.inputs[0]["name"] != y_name:
                continue
            if int(rs.attributes.get("allowzero", 0) or 0) != 0:
                continue
            ydims = FusionOptimizer.tensor_shape(
                dag_model, producers, node.outputs[0])
            if not ydims or len(ydims) != 4:
                continue
            heads_d, head_dim_d = ydims[-2], ydims[-1]
            if (not isinstance(heads_d, int) or not isinstance(head_dim_d, int)
                    or heads_d <= 0 or head_dim_d <= 0):
                continue
            width = heads_d * head_dim_d
            rdims = list(rs.outputs[0].get("shape") or [])
            flat_rank = 0
            if len(rdims) == 3:
                if not dim_compat(rdims[0], ydims[0]):
                    continue
                if not dim_compat(rdims[1], ydims[1]):
                    continue
                flat_rank = 1
            elif len(rdims) == 2:
                # [S, H*D] drops the batch axis: only sound when Y's batch is
                # statically 1 (the vision tower's rank-3 Q / [1,S,H,D] Y).
                if ydims[0] != 1:
                    continue
                if not dim_compat(rdims[0], ydims[1]):
                    continue
                flat_rank = 2
            else:
                continue
            if not (isinstance(rdims[-1], int)
                    and (rdims[-1] < 0 or rdims[-1] == width)):
                continue
            y_numel = FusionOptimizer._numel(ydims)
            r_numel = FusionOptimizer._numel(rdims)
            if y_numel is not None and r_numel is not None \
                    and y_numel != r_numel:
                continue
            matches.append({
                "attention": node,
                "reshape": rs,
                "flat_rank": flat_rank,
                "width": width,
            })
        print(f"Found {len(matches)} Attention flat-output patterns "
              f"for potential fusion")
        return matches

    @staticmethod
    def fold_attention_flat_output(dag_model, match) -> bool:
        """Make the Attention write the Reshape's flat shape directly, take
        over the Reshape's output tensor (the consumers keep resolving), and
        drop the Reshape node."""
        att = match["attention"]
        rs = match["reshape"]
        if att.name not in dag_model.nodes or rs.name not in dag_model.nodes:
            return False
        att.outputs = [rs.outputs[0]] + list(att.outputs[1:])
        att.attributes = dict(att.attributes)
        att.attributes["y_flat"] = int(match["flat_rank"])
        del dag_model.nodes[rs.name]
        print(f"Folded flat output Reshape '{rs.name}' into '{att.name}' "
              f"(y_flat={match['flat_rank']})")
        return True

    @staticmethod
    def match_qkv_components(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        matches = []
        for tr in list(dag_model.nodes.values()):
            if (tr.op_type != "Transpose" or len(tr.inputs) != 1
                    or len(tr.outputs) != 1):
                continue
            perm = tr.attributes.get("perm")
            if not isinstance(perm, list) or [int(p) for p in perm] != [1, 0, 2, 3]:
                continue
            src = tr.inputs[0]
            dims = src.get("shape")
            if dims is None or len(dims) != 4:
                continue
            count = dims[1] if isinstance(dims[1], int) else 0
            if count <= 1:
                continue
            # The Transpose's only consumer is the Split ...
            cs = consumers.get(tr.outputs[0]["name"], [])
            if len(cs) != 1:
                continue
            split = cs[0][0]
            if (split.op_type != "Split" or len(split.outputs) != count
                    or int(split.attributes.get("axis", 0)) != 0):
                continue
            # ... and its slices are the even ones: the fold hands each
            # consumer a component *index*, which only describes an equal split.
            sizes = FusionOptimizer._split_sizes(dag_model, split, count)
            if sizes is None:
                sizes = [1] * count
            if sizes != [1] * count:
                continue
            # Each slice: exactly one consumer, a Squeeze that drops the leading
            # size-1 axis (so what the role below reads is the rank-3 tensor its
            # addressing assumes), itself single-consumer.
            entries = []
            for comp, out in enumerate(split.outputs):
                if out["name"] in graph_outputs:
                    break
                cs2 = consumers.get(out["name"], [])
                if len(cs2) != 1:
                    break
                sq = cs2[0][0]
                if (sq.op_type != "Squeeze" or len(sq.inputs) != 2
                        or len(sq.outputs) != 1
                        or FusionOptimizer._axes_as_list(dag_model, sq) != [0]):
                    break
                if sq.outputs[0]["name"] in graph_outputs:
                    break
                cs3 = consumers.get(sq.outputs[0]["name"], [])
                if len(cs3) != 1:
                    break
                role, slot = cs3[0]
                entries.append({"comp": comp, "squeeze": sq, "role": role,
                                "slot": slot})
            else:
                qk = [e for e in entries
                      if e["role"].op_type == "RotaryEmbedding" and e["slot"] == 0
                      and len(e["role"].outputs) == 1]
                vs = [e for e in entries
                      if e["role"].op_type == "Attention" and e["slot"] == 2]
                if len(qk) != 2 or len(vs) != 1:
                    continue
                if len(qk) + len(vs) != count:
                    continue
                att = vs[0]["role"]
                if att.attributes.get("has_cache"):
                    continue
                # The two REs must be this same Attention's Q and K: the fold
                # assumes the tensor's components are the q/k/v of one op, and
                # an RE whose rotated output went elsewhere would mean it is
                # not that operand.
                att_slots = []
                ok = True
                for e in qk:
                    if e["role"].attributes.get("input_untransposed"):
                        ok = False
                        break
                    ocs = consumers.get(e["role"].outputs[0]["name"], [])
                    if (len(ocs) != 1 or ocs[0][0] is not att
                            or ocs[0][1] not in (0, 1)):
                        ok = False
                        break
                    att_slots.append(ocs[0][1])
                if not ok or sorted(att_slots) != [0, 1]:
                    continue
                matches.append({
                    "transpose": tr,
                    "split": split,
                    "src": src,
                    "qk": qk,
                    "v": vs[0],
                    "attention": att,
                    "nodes_to_delete": [tr, split]
                    + [e["squeeze"] for e in entries],
                })
        return matches

    @staticmethod
    def fold_qkv_components(dag_model, match) -> bool:
        """Point Q's and K's RotaryEmbedding and the Attention's V at the
        pre-Transpose [N,C,H,D] tensor, each declaring which component it
        reads, and drop the Transpose/Split/Squeezes."""
        for e in match["qk"]:
            e["role"].inputs = list(e["role"].inputs)
            e["role"].inputs[0] = match["src"]
            e["role"].attributes = dict(e["role"].attributes)
            e["role"].attributes["input_component"] = e["comp"]
        v = match["v"]
        v["role"].inputs = list(v["role"].inputs)
        v["role"].inputs[2] = match["src"]
        v["role"].attributes = dict(v["role"].attributes)
        v["role"].attributes["v_component"] = v["comp"]
        for n in match["nodes_to_delete"]:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        att = match["attention"]
        print(f"Folded the qkv Transpose/Split/Squeeze chain into '{att.name}' "
              f"(components {[e['comp'] for e in match['qk']]} for Q/K, "
              f"{v['comp']} for V)")
        return True

    @staticmethod
    def _split_sizes_attr_or_input(dag_model, split, count):
        """The Split's per-output widths from either the `split` attribute or
        the input[1] initializer (CombineParallelMatMulPass writes the former).
        Returns None when the widths are not statically known or disagree with
        `count` -- the component fold needs them to compute component offsets."""
        raw = split.attributes.get("split")
        vals = None
        if isinstance(raw, (list, tuple)):
            vals = [int(v) for v in raw]
        elif isinstance(raw, str):
            txt = raw.strip()
            if txt.startswith("[") and txt.endswith("]"):
                try:
                    vals = [int(x.strip()) for x in txt[1:-1].split(",") if x.strip()]
                except ValueError:
                    vals = None
        if vals is None and len(split.inputs) >= 2:
            name = split.inputs[1].get("name")
            init = dag_model.initializers.get(name)
            if init is not None:
                try:
                    arr = numpy_helper.to_array(init).reshape(-1)
                    vals = [int(v) for v in arr.tolist()]
                except Exception:
                    vals = None
        if vals is None:
            return None
        return vals if len(vals) == count else None

    @staticmethod
    def match_parallel_qkv_components(dag_model):
        """A merged QKV projection split into K/Q/V then reshaped and consumed
        by two RotaryEmbeddings (Q, K) and one Attention (V).

        CombineParallelMatMulPass turns three sibling q/k/v MatMuls into one
        wide MatMul + Split(axis=-1). The three Split outputs then each feed a
        Reshape to [B,S,H,D] and the two REs read theirs with input_untransposed
        (seq-major), while the Attention reads its V with seq_major bit 4.
        Those pieces are still three Reshape dispatches plus the Split (a host
        readback each round for its widths, or a multi-output dispatch), and
        the three views are adjacent columns of the merged product. Point both
        REs and the Attention's V at the merged [B,S,C_total] tensor with an
        explicit [offset, heads, head_dim, stride] component descriptor and
        delete the Split and its three Reshapes.

        Roles are mapped by Attention input slot, never by Split output order,
        so a graph that packs q/k/v differently still gets the right offsets.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        matches = []
        for split in list(dag_model.nodes.values()):
            if (split.op_type != "Split" or len(split.outputs) != 3
                    or len(split.inputs) < 1):
                continue
            src = split.inputs[0]
            src_shape = list(src.get("shape") or [])
            if len(src_shape) != 3:
                continue
            total = src_shape[2]
            if not isinstance(total, int) or total <= 0:
                continue
            axis = int(split.attributes.get("axis", 0))
            if axis < 0:
                axis += len(src_shape)
            if axis != len(src_shape) - 1:
                continue
            widths = AttentionFusionPasses._split_sizes_attr_or_input(
                dag_model, split, 3)
            if widths is None or len(widths) != 3 or any(w <= 0 for w in widths):
                continue
            if sum(widths) != total:
                continue
            if any(o["name"] in graph_outputs for o in split.outputs):
                continue
            entries = []
            ok = True
            for i, out in enumerate(split.outputs):
                cs = consumers.get(out["name"], [])
                if len(cs) != 1:
                    ok = False
                    break
                rs, slot = cs[0]
                if (slot != 0 or rs.op_type != "Reshape"
                        or len(rs.inputs) < 1 or len(rs.outputs) != 1):
                    ok = False
                    break
                if any(o["name"] in graph_outputs for o in rs.outputs):
                    ok = False
                    break
                if int(rs.attributes.get("allowzero", 0)) != 0:
                    ok = False
                    break
                rshape = list(rs.outputs[0].get("shape") or [])
                if len(rshape) != 4:
                    ok = False
                    break
                heads, head_dim = rshape[2], rshape[3]
                if (not isinstance(heads, int) or not isinstance(head_dim, int)
                        or heads <= 0 or head_dim <= 0
                        or heads * head_dim != widths[i]):
                    ok = False
                    break
                rcs = consumers.get(rs.outputs[0]["name"], [])
                if len(rcs) != 1:
                    ok = False
                    break
                role, rslot = rcs[0]
                entries.append({"comp": i, "width": widths[i], "reshape": rs,
                                "head_shape": rshape, "heads": heads,
                                "head_dim": head_dim, "role": role,
                                "slot": rslot})
            if not ok:
                continue
            qk = []
            v_ent = None
            att = None
            for e in entries:
                role, rslot = e["role"], e["slot"]
                if (role.op_type == "RotaryEmbedding" and rslot == 0
                        and len(role.outputs) == 1):
                    if ("input_component" in role.attributes
                            or "input_combined" in role.attributes):
                        ok = False
                        break
                    if not role.attributes.get("input_untransposed"):
                        ok = False
                        break
                    # RE output is head-major [B, H, S, D]; H and D must be
                    # the static values the component window describes.
                    rshape = list(role.outputs[0].get("shape") or [])
                    if (len(rshape) != 4
                            or rshape[3] != e["head_dim"]
                            or rshape[1] != e["heads"]):
                        ok = False
                        break
                    qk.append(e)
                elif role.op_type == "Attention" and rslot == 2:
                    if att is not None and att is not role:
                        ok = False
                        break
                    att = role
                    v_ent = e
                else:
                    ok = False
                    break
            if not ok or att is None or len(qk) != 2:
                continue
            if ("v_component" in att.attributes
                    or "v_combined" in att.attributes):
                continue
            raw_sm = att.attributes.get("seq_major", 0) or 0
            try:
                raw_sm = int(raw_sm)
            except (TypeError, ValueError):
                continue
            bits = 15 if (raw_sm == 1 or raw_sm < 0) else (raw_sm & 15)
            if not (bits & 4):
                continue
            att_slots = []
            bad = False
            for e in qk:
                ocs = consumers.get(e["role"].outputs[0]["name"], [])
                if (len(ocs) != 1 or ocs[0][0] is not att
                        or ocs[0][1] not in (0, 1)):
                    bad = True
                    break
                e["att_slot"] = ocs[0][1]
                att_slots.append(ocs[0][1])
            if bad or sorted(att_slots) != [0, 1]:
                continue
            q_ent = next(e for e in qk if e["att_slot"] == 0)
            k_ent = next(e for e in qk if e["att_slot"] == 1)
            num_heads = int(att.attributes.get("num_heads", -1))
            num_kv = int(att.attributes.get("num_kv_heads", num_heads))
            if num_heads > 0 and q_ent["heads"] != num_heads:
                continue
            if num_kv > 0 and (k_ent["heads"] != num_kv
                               or v_ent["heads"] != num_kv):
                continue
            if k_ent["heads"] != v_ent["heads"]:
                continue
            if not (q_ent["head_dim"] == k_ent["head_dim"]
                    == v_ent["head_dim"]):
                continue
            offsets = []
            acc = 0
            for w in widths:
                offsets.append(acc)
                acc += w
            for e in entries:
                e["offset"] = offsets[e["comp"]]
                e["stride"] = total
            matches.append({
                "split": split,
                "src": src,
                "qk": qk,
                "v": v_ent,
                "attention": att,
                "nodes_to_delete": [split]
                + [e["reshape"] for e in entries],
            })
        return matches

    @staticmethod
    def fold_parallel_qkv_components(dag_model, match) -> bool:
        """Point the two REs and the Attention's V at the merged projection,
        each declaring its component window, and drop Split + Reshapes."""
        src = match["src"]
        for e in match["qk"]:
            re = e["role"]
            re.inputs = list(re.inputs)
            re.inputs[0] = dict(src)
            re.attributes = dict(re.attributes)
            re.attributes.pop("input_untransposed", None)
            re.attributes["input_combined"] = [
                int(e["offset"]), int(e["heads"]), int(e["head_dim"]),
                int(e["stride"])]
        att = match["attention"]
        v = match["v"]
        att.inputs = list(att.inputs)
        att.inputs[2] = dict(src)
        att.attributes = dict(att.attributes)
        att.attributes["v_combined"] = [
            int(v["offset"]), int(v["heads"]), int(v["head_dim"]),
            int(v["stride"])]
        for n in match["nodes_to_delete"]:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        print(f"Folded the parallel qkv Split/Reshape chain into '{att.name}' "
              f"(Q@{match['qk'][0]['offset']} K@{match['qk'][1]['offset']} "
              f"V@{v['offset']} of {src.get('shape', [0, 0, 0])[2]})")
        return True

    @staticmethod
    def match_transpose_into_matmul(dag_model):
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers.setdefault(i["name"], []).append(n)

        def _is_last_two_swap(perm):
            # perm must be identity except the last two dims swapped:
            # [0,1,2,...,r-1] with [r-2,r-1] -> [r-1,r-2].
            r = len(perm)
            if r < 2:
                return False
            for i in range(r - 2):
                if perm[i] != i:
                    return False
            return perm[r - 2] == r - 1 and perm[r - 1] == r - 2

        matches = []
        for t_node in list(dag_model.nodes.values()):
            if t_node.op_type != "Transpose":
                continue
            perm_attr = t_node.attributes.get("perm")
            if not isinstance(perm_attr, list) or not _is_last_two_swap(perm_attr):
                continue
            # Every consumer must be a MatMul reading it as B (input[1]);
            # folding into A would need a transA flag the shader doesn't have.
            # Several MatMuls may share one transposed weight -- a tied
            # lm_head read by both the tower and a Qwen3.5 MTP head -- and each
            # gets its own transB fold. Left unfolded, the Transpose re-copies
            # the 508 MB table every round (44 ms of a 10 ms decode step).
            out_name = t_node.outputs[0]["name"]
            cs = consumers.get(out_name, [])
            if not cs or any(c.op_type != "MatMul" or
                             c.inputs[1]["name"] != out_name or
                             c.inputs[0]["name"] == out_name for c in cs):
                continue
            # Transpose's input becomes MatMul's B; mark MatMul transB=1.
            new_b = t_node.inputs[0]
            for mm in cs:
                matches.append({
                    "matmul_node": mm,
                    "transpose_node": t_node,
                    "new_b_input": new_b,
                })
        print(f"Found {len(matches)} Transpose->MatMul(transB) patterns for potential fusion")
        return matches

    @staticmethod
    def fold_transpose_into_matmul(dag_model, match) -> bool:
        mm = match["matmul_node"]
        t = match["transpose_node"]
        # Replace MatMul's B input with the Transpose's input, set transB=1.
        # Anything the two nodes carried past their first two inputs rides
        # along: a weight-only quantized MatMul is [A, B, scale]. finalize now
        # puts that scale on the MatMul itself (its terminal consumer), but an
        # artifact converted before that fix carries it on the Transpose -- and
        # a graph the exporter quantized some other way may still. Reading both
        # slots costs nothing and is what keeps those artifacts folding
        # correctly: rebuilding as [A, B] alone stranded 401 scales on nodes
        # that then no longer existed, and the runtime rejected every weight
        # with "MatMul with a int8 weight needs exactly [A, B, scale], got 2
        # inputs". One of the two lists is always empty.
        extra = list(t.inputs[1:]) + list(mm.inputs[2:])
        new_inputs = [mm.inputs[0], match["new_b_input"]] + extra
        fused = Node(
            op_type="MatMul",
            name=mm.name,  # keep MatMul's name (its output tensor stays)
            attributes=dict(mm.attributes),
            inputs=new_inputs,
            outputs=mm.outputs[:],
        )
        fused.attributes["transB"] = 1
        if mm.name not in dag_model.nodes:
            return False
        del dag_model.nodes[mm.name]
        dag_model.nodes[fused.name] = fused
        # Drop the Transpose once nothing reads it any more (a shared weight's
        # other MatMuls are folded by their own matches).
        t_out = t.outputs[0]["name"]
        if t.name in dag_model.nodes and not any(
                i["name"] == t_out for n in dag_model.nodes.values()
                for i in n.inputs):
            del dag_model.nodes[t.name]
        return True

