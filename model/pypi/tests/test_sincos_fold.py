"""fold_sincos: duplicate-Concat + Cos/Sin becomes one dual-output SinCos op.

Two shapes, both from real exports:

  * phase: Reshape_16 -> Concat(axis=-1, dup) -> Cos / Sin, outputs fp32
    (the visual tower's RoPE table, shared by 48 RotaryEmbedding nodes);
  * table: Cast(int64 positions -> fp32) -> Transpose [1,2,0] ->
    MatMul(M fp32 [3,64]) -> Concat(axis=-1, dup) -> [Mul(*1.0)] -> Cos / Sin
    -> Cast(fp16), the LLM mrope table, shared by 56 RE nodes.

The fold mutates the Cos terminal in place into SinCos(inputs..., repeat=N),
reuses both terminal outputs, and deletes the rest of the chain.
"""
import contextlib
import io

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
BF16 = TensorProto.BFLOAT16
I64 = TensorProto.INT64


def td(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def run(m, match=None, fold=None):
    match = match or FusionOptimizer.match_sincos
    fold = fold or FusionOptimizer.fold_sincos
    hits = match(m)
    done = [h for h in hits if fold(m, h)]
    return len(hits), len(done)


def phase_graph(dtype=F32, axis=-1, repeat=2, cos_consumer=None,
                concat_graph_output=False, x_graph_output=False,
                out_dtype=None, extra_branch_consumer=False):
    out_dtype = out_dtype or dtype
    last = 8
    m = DAGBasedModel()
    x = td("x", [4, last], dtype)
    m.inputs = [x]
    cat_out = td("cat", [4, last * repeat], dtype)
    cos_out = td("cos", [4, last * repeat], out_dtype)
    sin_out = td("sin", [4, last * repeat], out_dtype)
    if x_graph_output:
        m.outputs.append(td("x", [4, last], dtype))
    m.outputs.append(cos_out)
    m.outputs.append(sin_out)
    if concat_graph_output:
        m.outputs.append(cat_out)
    m.nodes["cat"] = Node("Concat", "cat", {"axis": axis}, [x] * repeat,
                          [cat_out])
    m.nodes["cos"] = Node("Cos", "cos", {}, [cat_out], [cos_out])
    m.nodes["sin"] = Node("Sin", "sin", {}, [cat_out], [sin_out])
    if cos_consumer == "relu":
        m.nodes["relu"] = Node("Relu", "relu", {}, [cos_out],
                               [td("relu_out", [4, last * repeat], out_dtype)])
        m.outputs.append(td("relu_out", [4, last * repeat], out_dtype))
    elif cos_consumer == "cast":
        m.nodes["cast"] = Node("Cast", "cast", {"to": 10}, [cos_out],
                               [td("cast_out", [4, last * repeat], F16)])
        m.outputs.append(td("cast_out", [4, last * repeat], F16))
    if extra_branch_consumer:
        m.nodes["relu2"] = Node("Relu", "relu2", {}, [sin_out],
                                [td("relu2_out", [4, last * repeat], out_dtype)])
        m.outputs.append(td("relu2_out", [4, last * repeat], out_dtype))
    m.build_dependencies()
    return m


def table_graph(m_dtype=F32, pos_dtype=I64, perm=(1, 2, 0), cast_to=1,
                out_dtype=F16, axis=-1, repeat=2, with_mul=False,
                with_sin_mul=False, match_m=True, m_init=True,
                graph_out_cast=True, sin_consumer=None, m_shape=(3, 8),
                sections=3, bs=10, half=8, concat_out_consumer=False):
    m = DAGBasedModel()
    pos = td("pos", [sections, 2, bs // 2], pos_dtype)
    m.inputs = [pos]
    pos_f = td("pos_f", [sections, 2, bs // 2], pos_dtype if cast_to is None
               else F32)
    pt = td("pt", [2, bs // 2, sections], pos_f["dtype"])
    mm = td("mm", [2, bs // 2, half])
    cc = td("cc", [2, bs // 2, half * repeat], F32)
    cv = td("cv", [2, bs // 2, half * repeat], F32)
    sv = td("sv", [2, bs // 2, half * repeat], F32)
    out_shape = [2, bs // 2, half * repeat]
    cos_out = td("cos_out", out_shape, out_dtype if graph_out_cast else F32)
    sin_out = td("sin_out", out_shape, out_dtype if graph_out_cast else F32)
    m.outputs = [cos_out, sin_out]
    if concat_out_consumer:
        m.nodes["relu_cc"] = Node("Relu", "relu_cc", {}, [cc],
                                  [td("cc_relu", cc["shape"], F32)])
        m.outputs.append(td("cc_relu", cc["shape"], F32))

    cast_node = Node("Cast", "cast", {"to": cast_to}, [pos], [pos_f])
    m.nodes["cast"] = cast_node
    m.nodes["trans"] = Node("Transpose", "trans", {"perm": list(perm)},
                            [pos_f], [pt])
    if m_init:
        arr_dt = np.float16 if m_dtype == F16 else np.float32
        m.initializers["M"] = numpy_helper.from_array(
            np.ones(m_shape, dtype=arr_dt), "M")
        m_td = td("M", list(m_shape), m_dtype)
    else:
        m_td = td("M_in", list(m_shape), m_dtype)
        m.inputs.append(m_td)
    m.nodes["mm"] = Node("MatMul", "mm", {}, [pt, m_td], [mm])
    m.nodes["cat"] = Node("Concat", "cat", {"axis": axis}, [mm] * repeat, [cc])
    if with_mul:
        m.initializers["one"] = numpy_helper.from_array(
            np.array(1.0, np.float32), "one")
        m.nodes["mul"] = Node("Mul", "mul", {}, [cv, td("one", [], F32)],
                              [td("mv", cc["shape"], F32)])
        cos_src = td("mv", cc["shape"], F32)
    else:
        cos_src = cv
    m.nodes["cos"] = Node("Cos", "cos", {}, [cc], [cv])
    if with_sin_mul:
        m.initializers["one_s"] = numpy_helper.from_array(
            np.array(1.0, np.float32), "one_s")
        m.nodes["mul_s"] = Node("Mul", "mul_s", {}, [sv, td("one_s", [], F32)],
                                [td("mvs", cc["shape"], F32)])
        sin_src = td("mvs", cc["shape"], F32)
    else:
        sin_src = sv
    m.nodes["sin"] = Node("Sin", "sin", {}, [cc], [sv])
    if graph_out_cast:
        m.nodes["c1"] = Node("Cast", "c1", {"to": 10}, [cos_src], [cos_out])
        m.nodes["c2"] = Node("Cast", "c2", {"to": 10}, [sin_src], [sin_out])
    else:
        m.outputs[0] = td("cos_out", out_shape, F32)
        m.outputs[1] = td("sin_out", out_shape, F32)
        # Rename the Cos/Sin outputs to the graph output names.
        m.nodes["cos"].outputs = [td("cos_out", out_shape, F32)]
        m.nodes["sin"].outputs = [td("sin_out", out_shape, F32)]
        if with_mul:
            m.nodes["mul"].outputs = [td("cos_out", out_shape, F32)]
            m.nodes["cos"].outputs = [td("mv", out_shape, F32)]
            m.nodes["mul"].inputs = [td("cv", out_shape, F32),
                                     td("one", [], F32)]
        if with_sin_mul:
            m.nodes["mul_s"].outputs = [td("sin_out", out_shape, F32)]
            m.nodes["sin"].outputs = [td("mvs", out_shape, F32)]
            m.nodes["mul_s"].inputs = [td("sv", out_shape, F32),
                                       td("one_s", [], F32)]
        if sin_consumer == "relu":
            m.nodes["sin"].outputs = [td("sv", out_shape, F32)]
            m.nodes["relu"] = Node("Relu", "relu", {}, [sin_src],
                                   [td("sin_out", out_shape, F32)])
            m.outputs[1] = td("sin_out", out_shape, F32)
    m.build_dependencies()
    return m


# ---------------- phase positive ----------------

def test_phase_dup_concat_folds_to_one_sincos():
    m = phase_graph()
    nh, nd = run(m)
    assert nh == 1 and nd == 1
    ops = {n.op_type for n in m.nodes.values()}
    assert ops == {"SinCos"}
    n = m.nodes["cos"]
    assert n.op_type == "SinCos"
    assert [i["name"] for i in n.inputs] == ["x"]
    assert [o["name"] for o in n.outputs] == ["cos", "sin"]
    assert int(n.attributes["repeat"]) == 2


def test_phase_triple_concat_uses_repeat_three():
    m = phase_graph(repeat=3)
    nh, nd = run(m)
    assert nd == 1
    assert int(m.nodes["cos"].attributes["repeat"]) == 3


def test_phase_fp16_preserves_dtype():
    m = phase_graph(dtype=F16)
    nh, nd = run(m)
    assert nd == 1
    assert m.nodes["cos"].outputs[0]["dtype"] == F16
    assert m.nodes["cos"].outputs[1]["dtype"] == F16


def test_phase_downstream_consumer_is_untouched():
    m = phase_graph(cos_consumer="relu")
    nh, nd = run(m)
    assert nd == 1
    assert m.nodes["relu"].op_type == "Relu"
    assert [o["name"] for o in m.nodes["cos"].outputs] == ["cos", "sin"]
    assert m.nodes["relu"].inputs[0]["name"] == "cos"


def test_phase_downstream_cast_and_extra_sin_consumer_untouched():
    m = phase_graph(cos_consumer="cast", extra_branch_consumer=True)
    nh, nd = run(m)
    assert nd == 1
    assert m.nodes["cast"].op_type == "Cast"
    assert m.nodes["relu2"].op_type == "Relu"
    assert [o["name"] for o in m.nodes["cos"].outputs] == ["cos", "sin"]
    assert "cat" not in m.nodes and "sin" not in m.nodes


# ---------------- phase negatives ----------------

def test_phase_negative_axis_not_last():
    m = phase_graph(axis=0)
    assert run(m)[1] == 0


def test_phase_negative_concat_is_graph_output():
    m = phase_graph(concat_graph_output=True)
    assert run(m)[1] == 0


def test_phase_negative_dtype_mismatch():
    m = phase_graph(out_dtype=F16)
    assert run(m)[1] == 0


def test_phase_negative_concat_output_branch_has_cast():
    # A Cast on the branch in phase mode is not a phase fold (it would change
    # the output dtype).
    m = phase_graph()
    m.nodes["cos"] = Node("Cast", "cosc", {"to": 10}, [td("cos", [4, 16])],
                          [td("cos16", [4, 16], F16)])
    m.nodes["sin"].outputs = [td("sin16", [4, 16], F16)]
    m.nodes["sin"].op_type = "Cast"
    m.nodes["sin"].attributes = {"to": 10}
    m.nodes["sin"].inputs = [td("sin", [4, 16])]
    m.outputs = [td("cos16", [4, 16], F16), td("sin", [4, 16], F16)]
    assert run(m)[1] == 0


def test_phase_negative_consumer_mismatch():
    # Cos reader is a Relu (not Mul/Cast), but Sin reader is a Shape: the branch
    # reader is allowed for any single consumer, and non-Mul consumers are
    # terminal, so this still folds (downstream untouched) -- but a Concat with
    # >2 distinct inputs must not.
    m = phase_graph()
    m.nodes["cat"].inputs = [td("x", [4, 8]), td("y", [4, 8])]
    m.inputs.append(td("y", [4, 8]))
    assert run(m)[1] == 0


def test_phase_negative_concat_single_trig_consumer():
    m = phase_graph()
    m.outputs = [td("cos", [4, 16])]
    m.nodes["sin"].outputs = [td("sin_unused", [4, 16])]
    m.outputs.append(td("cat", [4, 16]))
    # Concat is also a graph output -> rejected.
    assert run(m)[1] == 0


# ---------------- table positive ----------------

def test_table_chain_folds_to_sincos():
    m = table_graph()
    nh, nd = run(m)
    assert nh == 1 and nd == 1
    n = m.nodes["c1"]
    assert n.op_type == "SinCos"
    assert [i["name"] for i in n.inputs] == ["pos", "M"]
    assert [o["name"] for o in n.outputs] == ["cos_out", "sin_out"]
    assert int(n.attributes["repeat"]) == 2
    assert set(m.nodes) == {"c1"}
    assert "M" in m.initializers


def test_table_with_mul_one_branches_fold():
    m = table_graph(with_mul=True, with_sin_mul=True)
    nh, nd = run(m)
    assert nd == 1
    assert set(m.nodes) == {"c1"}
    assert [o["name"] for o in m.nodes["c1"].outputs] == ["cos_out", "sin_out"]
    assert int(m.nodes["c1"].attributes["repeat"]) == 2


def test_table_output_fp32_no_cast():
    m = table_graph(graph_out_cast=False)
    nh, nd = run(m)
    assert nd == 1
    n = m.nodes["cos"]
    assert n.op_type == "SinCos"
    assert [o["name"] for o in n.outputs] == ["cos_out", "sin_out"]


def test_table_bf16_output_cast():
    m = table_graph(out_dtype=BF16)
    # The fixture's Cast nodes are fp16; patch the recorded output dtype.
    m.nodes["c1"].outputs[0]["dtype"] = BF16
    m.outputs[0]["dtype"] = BF16
    nh, nd = run(m)
    assert nd == 1
    assert m.nodes["c1"].outputs[0]["dtype"] == BF16


def test_table_downstream_consumer_kept():
    m = table_graph(graph_out_cast=False)
    # Add a Relu consumer on the sin output: the Cast terminals are absent, so
    # the Sin node itself is terminal and the Relu is left alone.
    m.nodes["relu"] = Node("Relu", "relu", {}, [td("sin_out", [2, 5, 16])],
                           [td("relu_out", [2, 5, 16])])
    m.outputs[1] = td("relu_out", [2, 5, 16])
    nh, nd = run(m)
    assert nd == 1
    assert m.nodes["relu"].op_type == "Relu"
    assert m.nodes["relu"].inputs[0]["name"] == "sin_out"


# ---------------- table negatives ----------------

def test_table_negative_wrong_perm():
    m = table_graph(perm=(0, 2, 1))
    # The table pattern does not match; with M as an initializer the phase
    # pattern is still a legal fold (any fp32 x works), so only the table
    # shape is refused. Check the phase match still uses the right input.
    ms = FusionOptimizer.match_sincos(m)
    assert all(x["mode"] == "phase" for x in ms)
    assert len(ms) == 1


def test_table_negative_wrong_axis():
    m = table_graph(axis=1)
    assert run(m)[1] == 0


def test_table_negative_cast_not_fp32():
    m = table_graph(m_dtype=F16)
    ms = FusionOptimizer.match_sincos(m)
    assert all(x["mode"] == "phase" for x in ms)
    assert len(ms) == 1


def test_table_negative_positions_not_int64():
    m = table_graph(pos_dtype=F32)
    ms = FusionOptimizer.match_sincos(m)
    assert all(x["mode"] == "phase" for x in ms)
    assert len(ms) == 1


def test_table_negative_m_not_initializer_still_folds_or_correct_input():
    # A non-initializer M (a graph input) is not the mrope table form; the
    # phase fold can still fire on the MatMul output, which is a plain fp32 x.
    m = table_graph(m_init=False)
    ms = FusionOptimizer.match_sincos(m)
    assert all(x["mode"] == "phase" for x in ms)


def test_table_negative_output_dtypes_differ():
    m = table_graph()
    m.nodes["c2"].outputs[0]["dtype"] = F32
    m.outputs[1]["dtype"] = F32
    assert run(m)[1] == 0


def test_table_negative_concat_shared_with_other_consumer():
    m = table_graph(concat_out_consumer=True)
    assert run(m)[1] == 0


def test_table_negative_concat_is_graph_output():
    m = table_graph()
    m.outputs.append(td("cc", [2, 5, 16]))
    assert run(m)[1] == 0


def test_table_negative_intermediate_graph_output():
    m = table_graph()
    m.outputs.append(td("mm", [2, 5, 8]))
    ms = FusionOptimizer.match_sincos(m)
    assert all(x["mode"] == "phase" for x in ms)


# ---------------- end to end through the optimizer ----------------

def test_folder_is_registered_before_elemwise_chain():
    passes = [p.name for p in
              FusionOptimizer.create_default_optimizer().passes]
    assert "fold_sincos" in passes
    assert passes.index("fold_sincos") < passes.index("fuse_elemwise_chain")


def test_real_llm_mrope_chain_folds(tmp_path):
    """Run the full optimizer over the exported mrope subgraph."""
    nodes = [
        helper.make_node("Cast", ["position_ids"], ["pos_f"], to=1),
        helper.make_node("Transpose", ["pos_f"], ["pt"], perm=[1, 2, 0]),
        helper.make_node("MatMul", ["pt", "M"], ["mm"]),
        helper.make_node("Concat", ["mm", "mm"], ["cc"], axis=-1),
        helper.make_node("Cos", ["cc"], ["cv"]),
        helper.make_node("Constant", [], ["one"],
                         value=numpy_helper.from_array(
                             np.array(1.0, np.float32))),
        helper.make_node("Mul", ["cv", "one"], ["mv"]),
        helper.make_node("Sin", ["cc"], ["sv"]),
        helper.make_node("Constant", [], ["one2"],
                         value=numpy_helper.from_array(
                             np.array(1.0, np.float32))),
        helper.make_node("Mul", ["sv", "one2"], ["mvs"]),
        helper.make_node("Cast", ["mv"], ["c1"], to=10),
        helper.make_node("Cast", ["mvs"], ["c2"], to=10),
    ]
    g = helper.make_graph(
        nodes, "mrope",
        [helper.make_tensor_value_info("position_ids", I64, [3, "", ""])],
        [helper.make_tensor_value_info("c1", F16, ["", "", 128]),
         helper.make_tensor_value_info("c2", F16, ["", "", 128])],
        [numpy_helper.from_array(np.ones((3, 64), np.float32), "M")])
    model = helper.make_model(
        g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model)
    path = str(tmp_path / "mrope.onnx")
    onnx.save(model, path)

    from onnx2vkop.converter import ModelConverter
    c = ModelConverter()
    with contextlib.redirect_stdout(io.StringIO()):
        dag = c.parse_onnx_model(path, 1, quant="fp32")
        c.initializer_merger.move_input_tensor_to_attr(dag)
        c.initializer_merger.merge_initializers(dag)
        c.initializer_merger.convert_flat_to_reshape(dag)
        c.initializer_merger.remove_redundant_reshape(dag)
        c.fusion_optimizer.optimize(dag)
    sines = [n for n in dag.nodes.values() if n.op_type == "SinCos"]
    assert len(sines) == 1
    n = sines[0]
    assert [i["name"] for i in n.inputs] == ["position_ids", "M"]
    assert [o["name"] for o in n.outputs] == ["c1", "c2"]
    assert int(n.attributes["repeat"]) == 2
    ops = {x.op_type for x in dag.nodes.values()}
    assert not (ops & {"Cos", "Sin", "FusedElemwise"})


def test_real_visual_phase_chain_folds(tmp_path):
    nodes = [
        helper.make_node("Add", ["x", "y"], ["z"]),
        helper.make_node("Reshape", ["z", "shp"], ["ph"]),
        helper.make_node("Concat", ["ph", "ph"], ["cc"], axis=-1),
        helper.make_node("Cos", ["cc"], ["cos"]),
        helper.make_node("Sin", ["cc"], ["sin"]),
        helper.make_node("Relu", ["cos"], ["out"]),
    ]
    g = helper.make_graph(
        nodes, "vis",
        [helper.make_tensor_value_info("x", F32, [2, 32]),
         helper.make_tensor_value_info("y", F32, [2, 32])],
        [helper.make_tensor_value_info("out", F32, [2, 64]),
         helper.make_tensor_value_info("sin", F32, [2, 64])],
        [numpy_helper.from_array(np.array([-1, 32], np.int64), "shp")])
    model = helper.make_model(
        g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model)
    path = str(tmp_path / "vis.onnx")
    onnx.save(model, path)

    from onnx2vkop.converter import ModelConverter
    c = ModelConverter()
    with contextlib.redirect_stdout(io.StringIO()):
        dag = c.parse_onnx_model(path, 1, quant="fp32")
        c.initializer_merger.move_input_tensor_to_attr(dag)
        c.initializer_merger.merge_initializers(dag)
        c.initializer_merger.convert_flat_to_reshape(dag)
        c.initializer_merger.remove_redundant_reshape(dag)
        c.fusion_optimizer.optimize(dag)
    sines = [n for n in dag.nodes.values() if n.op_type == "SinCos"]
    assert len(sines) == 1
    n = sines[0]
    assert [o["name"] for o in n.outputs] == ["cos", "sin"]
    assert int(n.attributes["repeat"]) == 2
    relus = [n for n in dag.nodes.values() if n.op_type == "Relu"]
    assert len(relus) == 1 and relus[0].inputs[0]["name"] == "cos"
    assert not any(x.op_type in ("Cos", "Sin") for x in dag.nodes.values())
