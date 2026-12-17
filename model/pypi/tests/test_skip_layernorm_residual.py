"""Skip-LayerNorm's residual mode: Add -> LayerNorm where the Add's sum is live.

A pre-norm transformer block writes

    h = residual + sublayer(x)
    y = LayerNorm(h, w, b)
    ... h is read again by the next block's residual Add ...

so `h` has TWO readers. The one-output skip fold requires the Add to be
single-consumer and therefore never fires on this shape -- measured on the
Qwen3-VL vision tower, 45 of its 52 LayerNorms. RMSNorm's `residual=1` mode has
carried the equivalent (`[y, x+r]`) for the LLM; this is the LayerNorm half.

Dropping the Add is only sound because the fused node WRITES the sum as its
second output under the Add's own tensor name: every former reader of `h`
keeps resolving, and LayerNormPC::residual_out makes the kernel store it in the
same pass that computes the mean (the value is already in the register).
"""
import contextlib
import io

import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F = TensorProto.FLOAT


def t(name, shape):
    return {"name": name, "shape": list(shape), "dtype": F}


def build_block(normalized_readers):
    """residual -> Add -> (LayerNorm, nxt...) with the given extra readers."""
    m = DAGBasedModel()
    m.inputs = [t("res", [1, 4, 8]), t("sub", [1, 4, 8])]
    m.outputs = [t("y", [1, 4, 8])]
    m.initializers["w"] = numpy_helper.from_array(
        np.ones((8,), np.float32), "w")
    m.initializers["b"] = numpy_helper.from_array(
        np.zeros((8,), np.float32), "b")
    m.nodes["add"] = Node("Add", "add", {}, [t("res", [1, 4, 8]),
                                             t("sub", [1, 4, 8])],
                          [t("h", [1, 4, 8])])
    m.nodes["ln"] = Node("LayerNormalization", "ln", {"axis": -1},
                         [t("h", [1, 4, 8]), t("w", [8]), t("b", [8])],
                         [t("y", [1, 4, 8])])
    for i, op in enumerate(normalized_readers):
        m.nodes[f"n{i}"] = Node(op, f"n{i}", {}, [t("h", [1, 4, 8])],
                                [t(f"o{i}", [1, 4, 8])])
        if op == "Add":
            m.initializers[f"z{i}"] = numpy_helper.from_array(
                np.ones((8,), np.float32), f"z{i}")
            m.nodes[f"n{i}"].inputs.append(t(f"z{i}", [8]))
    return m


def run_fold(m):
    hits = FusionOptimizer.match_skip_layernorm(m)
    for h in hits:
        FusionOptimizer.fold_skip_layernorm(m, h)
    return hits


def test_a_residual_add_read_by_the_next_add_folds_to_two_outputs():
    m = build_block(["Add", "Add"])
    with contextlib.redirect_stdout(io.StringIO()):
        hits = run_fold(m)
    assert len(hits) == 1 and hits[0]["residual"] is True
    assert "add" not in m.nodes
    ln = next(n for n in m.nodes.values()
              if n.op_type == "LayerNormalization")
    assert ln.attributes.get("residual") == 1
    # [y, h]: the sum keeps the Add's tensor name so its readers resolve.
    assert [o["name"] for o in ln.outputs] == ["y", "h"]
    # [x, scale, bias, skip]: the runtime reads the skip at index 3.
    assert [i["name"] for i in ln.inputs] == ["res", "w", "b", "sub"]


def test_a_single_consumer_add_still_folds_to_one_output():
    """The post-norm shape stays exactly as it was: no second output, no
    residual attribute, nothing for the runtime to write."""
    m = build_block([])
    with contextlib.redirect_stdout(io.StringIO()):
        hits = run_fold(m)
    assert len(hits) == 1 and hits[0]["residual"] is False
    ln = next(n for n in m.nodes.values()
              if n.op_type == "LayerNormalization")
    assert "residual" not in ln.attributes
    assert [o["name"] for o in ln.outputs] == ["y"]


def test_a_non_add_reader_also_folds():
    """A reader of any op type (a MatMul, a LayerNorm, a Reshape) keeps
    resolving: the fused node writes the sum under the Add's tensor name as its
    second output. The vision tower's pre-norm Add is read by LayerNorm, the
    next SkipLayerNorm and a deepstack Reshape."""
    m = build_block(["MatMul", "LayerNormalization"])
    with contextlib.redirect_stdout(io.StringIO()):
        hits = run_fold(m)
    assert len(hits) == 1 and hits[0]["residual"] is True
    assert "add" not in m.nodes
    ln = next(n for n in m.nodes.values()
              if n.op_type == "LayerNormalization" and n.name.startswith("Skip"))
    assert [o["name"] for o in ln.outputs] == ["y", "h"]


def test_the_sum_being_a_graph_output_declines():
    m = build_block(["Add"])
    m.outputs.append(t("h", [1, 4, 8]))
    with contextlib.redirect_stdout(io.StringIO()):
        hits = run_fold(m)
    assert hits == []
    assert "add" in m.nodes
