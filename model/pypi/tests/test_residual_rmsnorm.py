"""fuse_residual_rmsnorm: `h = a + b; n = RMSNorm(h)` -> RMSNorm(residual=1)
with inputs [a, w, b] and outputs [n, h]; h keeps its name so its other
readers (the next residual add) are untouched."""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F16 = TensorProto.FLOAT16


def t(name, shape=(1, -1, 64), dtype=F16):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def build(b_shape=(1, -1, 64), b_const=False):
    m = DAGBasedModel()
    m.inputs = [t("x"), t("y")]
    m.initializers["w"] = numpy_helper.from_array(
        np.ones(64, np.float16), "w")
    if b_const:
        m.initializers["c"] = numpy_helper.from_array(
            np.ones((1, 1, 64), np.float16), "c")
    m.nodes["mm"] = Node("Relu", "mm", {}, [t("y")], [t("a")])
    b = t("c", (1, 1, 64)) if b_const else t("x", b_shape)
    m.nodes["add"] = Node("Add", "add", {}, [t("a"), b], [t("h")])
    m.nodes["rn"] = Node("RMSNorm", "rn", {"eps": 1e-6, "axis": -1},
                         [t("h"), t("w", (64,))], [t("n")])
    # the next residual add still reads h
    m.nodes["next"] = Node("Add", "next", {}, [t("h"), t("n")], [t("o")])
    m.outputs = [t("o")]
    return m


def fold_all(m):
    matches = FusionOptimizer.match_residual_rmsnorm(m)
    for mt in matches:
        assert FusionOptimizer.fold_residual_rmsnorm(m, mt)
    return len(matches)


def test_residual_add_folds_into_rmsnorm():
    m = build()
    assert fold_all(m) == 1
    assert "add" not in m.nodes
    rn = m.nodes["rn"]
    assert rn.attributes["residual"] == 1
    assert [i["name"] for i in rn.inputs] == ["a", "w", "x"]
    assert [o["name"] for o in rn.outputs] == ["n", "h"]
    assert [i["name"] for i in m.nodes["next"].inputs] == ["h", "n"]
    assert fold_all(m) == 0                    # idempotent


def test_broadcast_addend_is_not_folded():
    assert fold_all(build(b_shape=(1, 1, 64))) == 0


def test_constant_addend_is_not_folded():
    assert fold_all(build(b_const=True)) == 0
