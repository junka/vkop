"""Conservative H3 attention fusion: positive and fail-closed graph cases."""

import copy

import pytest

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.h3_attention import apply


def tensor(name, shape, dtype=16):
    return {"name": name, "shape": list(shape), "dtype": dtype,
            "value_dynamic": True}


def build():
    dag = DAGBasedModel()
    qshape, ktshape, scores = [-1, -1, -1, 128], [-1, -1, 128, -1], [-1] * 4
    q = tensor("q", qshape)
    kt = tensor("kt", ktshape)
    v = tensor("v", qshape)
    score = tensor("score", scores)
    prob = tensor("prob", scores)
    out = tensor("out", qshape)
    dag.inputs = [tensor("q0", qshape), tensor("k0", qshape), v]
    dag.nodes = {
        "qt": Node("Transpose", "qt", {"perm": [0, 2, 1, 3]},
                   [dag.inputs[0]], [tensor("qt", qshape)]),
        "kt": Node("Transpose", "kt", {"perm": [0, 2, 3, 1]},
                   [dag.inputs[1]], [tensor("kt0", ktshape)]),
        "qm": Node("Mul", "qm", {},
                   [tensor("qt", qshape), tensor("scale", [1])], [q]),
        "km": Node("Mul", "km", {},
                   [tensor("kt0", ktshape), tensor("scale", [1])], [kt]),
        "qk": Node("MatMul", "qk", {}, [q, kt], [score]),
        "sx": Node("Softmax", "sx", {"axis": -1}, [score], [prob]),
        "pv": Node("MatMul", "pv", {}, [prob, v], [out]),
    }
    dag.outputs = [out]
    dag.build_dependencies()
    return dag


def test_fused_output_keeps_the_bhsd_layout():
    """The fused node emits [B,H,S,D], NOT the [B,S,H*D] diffusers later makes.

    The fold replaces MatMul(P, V) in place, so its output shape is pv's. V is
    [B,H,S,D] (the case asserts vs[3] == 128), so the result is [B,H,S,D] and
    the reference implementation's to_out[0] pre-hook, which sits AFTER
    diffusers' own batch_to_head_dim, sees the same values laid out as
    [B,S,H,D]. Flatten-and-dot the two and they look orthogonal (~4e-3) even
    though neither side is wrong -- that is a comparing artifact, not a kernel
    bug, and it is easy to misread as "attention is broken" in a per-node dump.

    This test pins the layout so the two shapes can never silently agree.
    """
    dag = build()
    assert apply(dag) == 1
    fused = dag.nodes["H3_Attention_pv"]
    out_shape = list(fused.outputs[0]["shape"])
    # Same shape as pv's output, i.e. the query layout, last dim = head_dim.
    assert out_shape == [-1, -1, -1, 128]
    # And it is the V shape, not the score/prob shape (which would be
    # [B,H,S,S] and have 128 nowhere).
    assert out_shape == list(dag.inputs[2]["shape"])


def test_a_head_dim_other_than_128_is_not_folded():
    """head_dim 128 is a hard condition, not a preference.

    It is the only D the fused kernel's H3 self-attention path accepts (see
    ops/Attention.hpp, which throws for anything else), so a model with a
    different head_dim must keep the unfused MatMul/Softmax chain. Getting this
    wrong would either fold a shape the kernel cannot run or leave a dump
    consumer expecting H3_Attention_* nodes with none to find.
    """
    dag = build()

    # Rewrite every 128 to 64: Q/K/V/out all become head_dim 64.
    def shrink(lst):
        for d in lst:
            d["shape"] = [64 if x == 128 else x for x in d["shape"]]

    shrink(dag.inputs)
    shrink(dag.outputs)
    for node in dag.nodes.values():
        shrink(node.inputs)
        shrink(node.outputs)
    dag.build_dependencies()
    assert apply(dag) == 0
    assert "H3_Attention_pv" not in dag.nodes
    assert {"qk", "sx", "pv"} <= set(dag.nodes)


def test_bhsd_vs_bshd_flattened_dot_is_orthogonal():
    """Why a per-node dump makes a correct attention look broken.

    The fused node emits [B,H,S,D]; a reference implementation's to_out pre-hook
    sees the same numbers as [B,S,H,D]. Both are right, but flattening both to
    1-D and taking a cosine -- which is what a name-paired node dump comparison
    does -- reports ~4e-3. Since every checkpoint-free H3 run compares this way,
    the number is a trap worth pinning with its expected magnitude.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    bhsd = rng.standard_normal((1, 56, 64, 128))
    bshd = bhsd.transpose(0, 2, 1, 3)

    def cos(x, y):
        x = x.ravel().astype(np.float64)
        y = y.ravel().astype(np.float64)
        return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))

    # Same tensor, two layouts: the dot is near zero, NOT near one.
    assert abs(cos(bhsd, bshd)) < 0.02
    # The same layout compares as identical, which is what the 0.998 rows of
    # such a table are (they are [B,H,S,D] on both sides).
    assert cos(bhsd, bhsd.copy()) > 0.999999


def build_full_folded(scale_bytes=None, scale_as_constant=False):
    """The H3 shape that actually folds fully: constant Q/K scalar Muls over
    head-reorder transposes, and an undo Transpose after PV."""
    import numpy as np
    from onnx import TensorProto, numpy_helper

    dag = DAGBasedModel()
    bshd = [-1, -1, -1, 128]
    bhsd = [-1, -1, -1, 128]
    # K's MatMul operand is the transposed [B,H,D,S]; the K Mul keeps the
    # upstream metadata shape (head_dim is the static axis).
    ktshape = [-1, -1, 128, -1]
    scores = [-1] * 4
    dag.inputs = [tensor("q0", bshd), tensor("k0", bshd), tensor("v0", bshd)]
    if scale_as_constant:
        dag.nodes["sc"] = Node(
            "Constant", "sc", {"value": np.array([0.296875], dtype=np.float32)},
            [], [tensor("scale", [1])])
        scale_dtype = 1
    else:
        if scale_bytes is None:
            scale_bytes = bytes.fromhex("983e")  # bf16 0.296875
        dag.initializers["scale"] = helper_tensor(
            "scale", TensorProto.BFLOAT16, [1], scale_bytes)
        scale_dtype = 16
    dag.nodes.update({
        "qt": Node("Transpose", "qt", {"perm": [0, 2, 1, 3]},
                   [dag.inputs[0]], [tensor("qt", bhsd)]),
        "kt": Node("Transpose", "kt", {"perm": [0, 2, 3, 1]},
                   [dag.inputs[1]], [tensor("kt0", ktshape)]),
        "vt": Node("Transpose", "vt", {"perm": [0, 2, 1, 3]},
                   [dag.inputs[2]], [tensor("vt0", bhsd)]),
        "qm": Node("Mul", "qm", {},
                   [tensor("qt", bhsd), tensor("scale", [1], scale_dtype)],
                   [tensor("q", bhsd)]),
        "km": Node("Mul", "km", {},
                   [tensor("kt0", ktshape), tensor("scale", [1], scale_dtype)],
                   [tensor("k", ktshape)]),
        "qk": Node("MatMul", "qk", {},
                   [tensor("q", bhsd), tensor("k", ktshape)],
                   [tensor("score", scores)]),
        "sx": Node("Softmax", "sx", {"axis": -1}, [tensor("score", scores)],
                   [tensor("prob", scores)]),
        "pv": Node("MatMul", "pv", {},
                   [tensor("prob", scores), tensor("vt0", bhsd)],
                   [tensor("out_bhsd", bhsd)]),
        "yt": Node("Transpose", "yt", {"perm": [0, 2, 1, 3]},
                   [tensor("out_bhsd", bhsd)],
                   [tensor("out", bshd)]),
    })
    dag.outputs = [tensor("out", bshd)]
    dag.build_dependencies()
    return dag


def helper_tensor(name, dtype, dims, raw):
    from onnx import helper as h
    return h.make_tensor(name, dtype, dims, raw, raw=True)


def test_full_fold_drops_qk_muls_and_all_transposes():
    dag = build_full_folded()
    assert apply(dag) == 1
    assert set(dag.nodes) == {"H3_Attention_pv"}
    fused = dag.nodes["H3_Attention_pv"]
    assert [x["name"] for x in fused.inputs] == ["q0", "k0", "v0"]
    assert fused.outputs[0]["name"] == "out"
    assert [x["shape"] for x in fused.inputs] == [[-1, -1, -1, 128]] * 3
    assert fused.outputs[0]["shape"] == [-1, -1, -1, 128]
    assert fused.attributes == {
        "causal": 0, "h3_self_attention": 1, "seq_major": 1,
        "scale": format(0.296875 * 0.296875, ".9g")}
    assert len(dag.topological_sort()) == len(dag.nodes)
    assert apply(dag) == 0


def test_full_fold_decodes_bf16_scalar():
    dag = build_full_folded()
    assert apply(dag) == 1
    scale = float(dag.nodes["H3_Attention_pv"].attributes["scale"])
    assert scale == pytest.approx(0.296875 * 0.296875, rel=1e-7)


def test_full_fold_accepts_constant_node_scalar():
    dag = build_full_folded(scale_as_constant=True)
    assert apply(dag) == 1
    assert set(dag.nodes) == {"H3_Attention_pv", "sc"}
    assert float(dag.nodes["H3_Attention_pv"].attributes["scale"]) == \
        pytest.approx(0.296875 * 0.296875, rel=1e-7)


def test_full_fold_requires_single_consumer_transposes():
    dag = build_full_folded()
    # A second reader of V's transposed output stops V's transpose from
    # folding (it cannot be deleted).
    dag.nodes["side"] = Node("Identity", "side", {},
                             [tensor("vt0", [-1, -1, -1, 128])],
                             [tensor("side", [-1, -1, -1, 128])])
    dag.build_dependencies()
    assert apply(dag) == 1
    # Falls back to the minimal fold: K transpose retargeted, Muls and Q/V/Y
    # transposes kept, no seq_major / scale folding.
    fused = dag.nodes["H3_Attention_pv"]
    assert "seq_major" not in fused.attributes
    assert "scale" not in fused.attributes
    assert set(dag.nodes) == {"qt", "kt", "vt", "qm", "km", "yt",
                              "H3_Attention_pv", "side"}


def test_full_fold_requires_undo_transpose():
    dag = build_full_folded()
    # Drop the undo transpose: its output is now pv's directly.
    dag.nodes["pv"].outputs = [dict(dag.nodes["pv"].outputs[0],
                                    name="out")]
    del dag.nodes["yt"]
    dag.outputs = [tensor("out", [-1, -1, -1, 128])]
    dag.build_dependencies()
    assert apply(dag) == 1
    fused = dag.nodes["H3_Attention_pv"]
    assert "seq_major" not in fused.attributes


def test_fold_keeps_scaled_inputs_and_builds_dependencies():
    dag = build()
    assert apply(dag) == 1
    # The pre-Mul [0,2,3,1] Transpose is retargeted to [0,2,1,3], so the Mul
    # now produces [B,H,S,D] itself and the op reads it directly: no
    # H3_Attention_K_Transpose is inserted.
    assert set(dag.nodes) == {"qt", "kt", "qm", "km", "H3_Attention_pv"}
    assert dag.nodes["kt"].attributes["perm"] == [0, 2, 1, 3]
    fused = dag.nodes["H3_Attention_pv"]
    assert [x["name"] for x in fused.inputs] == ["q", "kt", "v"]
    assert fused.outputs[0]["name"] == "out"
    assert fused.attributes == {"causal": 0, "h3_self_attention": 1}
    assert fused.dependencies == {"qm", "km"}
    assert len(dag.topological_sort()) == len(dag.nodes)
    assert apply(dag) == 0


@pytest.mark.parametrize("change", [
    "axis", "implicit_axis", "score_graph_output", "prob_graph_output",
    "score_reader", "prob_reader", "swapped_pv", "qk_transpose", "pv_transpose",
    "qk_epilogue", "fp16", "head_dim", "batch_broadcast", "head_broadcast",
    "seq_mismatch", "not_h3_transpose", "not_scaled", "zero_dim",
])
def test_unsafe_patterns_are_not_folded(change):
    dag = build()
    if change == "axis":
        dag.nodes["sx"].attributes["axis"] = 1
    elif change == "implicit_axis":
        dag.nodes["sx"].attributes.clear()
    elif change.endswith("_graph_output"):
        name = change.removesuffix("_graph_output")
        dag.outputs.append(copy.deepcopy(dag.nodes["qk" if name == "score" else "sx"].outputs[0]))
    elif change.endswith("_reader"):
        name = change.removesuffix("_reader")
        dag.nodes["reader"] = Node("Identity", "reader", {},
                                   [tensor(name, [-1] * 4)], [tensor("side", [-1] * 4)])
    elif change == "swapped_pv":
        dag.nodes["pv"].inputs.reverse()
    elif change == "qk_transpose":
        dag.nodes["qk"].attributes["transB"] = 1
    elif change == "pv_transpose":
        dag.nodes["pv"].attributes["transA"] = 1
    elif change == "qk_epilogue":
        dag.nodes["qk"].attributes["epi_bias"] = 1
    elif change == "fp16":
        dag.nodes["pv"].inputs[1]["dtype"] = 10
    elif change == "head_dim":
        dag.nodes["qk"].inputs[0]["shape"][3] = 64
    elif change == "batch_broadcast":
        dag.nodes["qk"].inputs[0]["shape"][0] = 2
        dag.nodes["qk"].inputs[1]["shape"][0] = 1
    elif change == "head_broadcast":
        dag.nodes["qk"].inputs[0]["shape"][1] = 56
        dag.nodes["pv"].inputs[1]["shape"][1] = 1
    elif change == "seq_mismatch":
        dag.nodes["qk"].inputs[0]["shape"][2] = 1018
        dag.nodes["qk"].inputs[1]["shape"][3] = 1017
    elif change == "not_h3_transpose":
        dag.nodes["kt"].attributes["perm"] = [0, 1, 3, 2]
    elif change == "not_scaled":
        dag.nodes["qm"].op_type = "Identity"
    elif change == "zero_dim":
        dag.nodes["qk"].inputs[0]["shape"][0] = 0
    original = set(dag.nodes)
    assert apply(dag) == 0
    assert set(dag.nodes) == original


def test_unique_names_do_not_overwrite_graph_values():
    # The retargeted path adds no node, so the graph needs a *different*
    # collision to exercise unique(): a pre-existing node already named
    # H3_Attention_pv. The fallback path (a consumed-twice K Transpose) keeps
    # its unique-name behaviour and is covered below.
    dag = build()
    dag.inputs.append(tensor("other_in", [1]))
    dag.nodes["H3_Attention_pv"] = Node("Identity", "H3_Attention_pv", {},
                                        [dag.inputs[-1]], [tensor("other", [1])])
    assert apply(dag) == 1
    fused = dag.nodes["H3_Attention_pv_1"]
    # K is the retargeted Transpose's output, still named "kt".
    assert [x["name"] for x in fused.inputs] == ["q", "kt", "v"]


def test_shared_k_transpose_falls_back_to_the_inserted_transpose():
    """A K Transpose read by more than one consumer cannot be retargeted
    in place (that would change the other reader's layout), so the fold must
    keep the old inserted [0,1,3,2] form."""
    dag = build()
    dag.nodes["side"] = Node("Identity", "side", {},
                             [dag.nodes["kt"].outputs[0]], [tensor("side", [-1] * 4)])
    assert apply(dag) == 1
    assert dag.nodes["kt"].attributes["perm"] == [0, 2, 3, 1]
    tp = dag.nodes["H3_Attention_K_Transpose_pv"]
    assert tp.attributes == {"perm": [0, 1, 3, 2]}
    fused = dag.nodes["H3_Attention_pv"]
    assert [x["name"] for x in fused.inputs] == ["q", tp.outputs[0]["name"], "v"]


def test_cli_opt_in_runs_after_bf16_domain(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper
    from onnx2vkop.inspect import ModelView

    shape = [1, "seq", 4, 128]
    graph = h.make_graph([
        h.make_node("Transpose", ["q0"], ["qt"], name="qt", perm=[0, 2, 1, 3]),
        h.make_node("Transpose", ["k0"], ["kt"], name="kt", perm=[0, 2, 3, 1]),
        h.make_node("Mul", ["qt", "scale"], ["q"], name="qm"),
        h.make_node("Mul", ["kt", "scale"], ["k"], name="km"),
        h.make_node("MatMul", ["q", "k"], ["score"], name="qk"),
        h.make_node("Softmax", ["score"], ["prob"], name="sx", axis=-1),
        h.make_node("MatMul", ["prob", "v"], ["out"], name="pv"),
    ], "h3", [h.make_tensor_value_info("q0", T.FLOAT, shape),
               h.make_tensor_value_info("k0", T.FLOAT, shape),
               h.make_tensor_value_info("v", T.FLOAT, [1, 4, "seq", 128])],
       [h.make_tensor_value_info("out", T.FLOAT, [1, 4, "seq", 128])],
       [numpy_helper.from_array(np.array([0.3], dtype=np.float32), "scale")])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 8
    src = tmp_path / "h3.onnx"
    onnx.save(model, str(src))
    pypi = str(Path(__file__).resolve().parents[1])
    base_env = dict(os.environ, PYTHONPATH=pypi)
    base_env.pop("VKOP_NO_FUSIONS", None)
    for switch in (None, "0", "1"):
        enabled = switch == "1"
        out = tmp_path / f"h3_{switch}.vkopbin"
        env = dict(base_env)
        env.pop("VKOP_H3_FUSED_ATTENTION", None)
        if switch is not None:
            env["VKOP_H3_FUSED_ATTENTION"] = switch
        run = subprocess.run(
            [sys.executable, "-m", "onnx2vkop.cli", "-i", str(src), "-o",
             str(out), "--act", "bf16", "--target-backend", "buffer"],
            env=env, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        nodes = ModelView(str(out)).nodes()
        assert sum(n["op_type"] == "Attention" for n in nodes) == int(enabled)
        assert sum(n["op_type"] == "Softmax" for n in nodes) == int(not enabled)
        if enabled:
            assert "[h3-attention] fused 1 " in run.stdout

    run = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "-i", str(src), "-o",
         str(tmp_path / "bad.vkopbin"), "--act", "fp16",
         "--target-backend", "buffer"],
        env=dict(base_env, VKOP_H3_FUSED_ATTENTION="1"),
        capture_output=True, text=True)
    assert run.returncode != 0
    assert "requires --act bf16" in run.stdout + run.stderr


def test_cli_full_fold_removes_muls_and_transposes(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper
    from onnx2vkop.inspect import ModelView

    shape = [1, "seq", 4, 128]
    scale = numpy_helper.from_array(
        np.array([0.296875], dtype=np.float32), "scale")
    graph = h.make_graph([
        h.make_node("Transpose", ["q0"], ["qt"], name="qt", perm=[0, 2, 1, 3]),
        h.make_node("Transpose", ["k0"], ["kt"], name="kt", perm=[0, 2, 3, 1]),
        h.make_node("Transpose", ["v0"], ["vt"], name="vt", perm=[0, 2, 1, 3]),
        h.make_node("Mul", ["qt", "scale"], ["q"], name="qm"),
        h.make_node("Mul", ["kt", "scale"], ["k"], name="km"),
        h.make_node("MatMul", ["q", "k"], ["score"], name="qk"),
        h.make_node("Softmax", ["score"], ["prob"], name="sx", axis=-1),
        h.make_node("MatMul", ["prob", "vt"], ["out_bhsd"], name="pv"),
        h.make_node("Transpose", ["out_bhsd"], ["out"], name="yt",
                    perm=[0, 2, 1, 3]),
    ], "h3", [h.make_tensor_value_info("q0", T.FLOAT, shape),
               h.make_tensor_value_info("k0", T.FLOAT, shape),
               h.make_tensor_value_info("v0", T.FLOAT, shape)],
       [h.make_tensor_value_info("out", T.FLOAT, shape)], [scale])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 8
    src = tmp_path / "h3_full.onnx"
    onnx.save(model, str(src))
    out = tmp_path / "h3_full.vkopbin"
    pypi = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=pypi, VKOP_H3_FUSED_ATTENTION="1")
    env.pop("VKOP_NO_FUSIONS", None)
    run = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "-i", str(src), "-o",
         str(out), "--act", "bf16", "--target-backend", "buffer"],
        env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    nodes = ModelView(str(out)).nodes()
    att = [n for n in nodes if n["op_type"] == "Attention"]
    assert len(att) == 1
    attrs = att[0]["attributes"]
    assert int(attrs["seq_major"]) == 1
    assert abs(float(attrs["scale"]) - 0.296875 * 0.296875) < 1e-6
    assert not any(n["op_type"] in ("Mul", "Transpose", "Softmax")
                   for n in nodes)


def test_real_h3_metadata_if_available():
    """Optional read-only check against the saved real-model metadata."""
    import os
    from onnx2vkop.inspect import ModelView

    path = os.environ.get("VKOP_H3_GRAPH_METADATA")
    if not path:
        pytest.skip("set VKOP_H3_GRAPH_METADATA to a saved model metadata file")
    view = ModelView(path)
    dag = DAGBasedModel()

    def convert(t):
        return dict(t, shape=t["dims"])

    dag.inputs = [convert(t) for t in view.shapes()]
    dag.outputs = [convert(t) for t in view.outputs()]
    for n in view.nodes():
        dag.nodes[n["name"]] = Node(n["op_type"], n["name"], n["attributes"],
                                    [convert(t) for t in n["inputs"]],
                                    [convert(t) for t in n["outputs"]])
    assert apply(dag) == 52
    assert len(dag.topological_sort()) == len(dag.nodes)
