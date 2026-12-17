"""fuse_rmsnorm_into_rotary: RMSNorm -> RotaryEmbedding(X) becomes one
RotaryEmbedding with attribute norm_eps and the norm weight as input[3]."""
import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F16 = TensorProto.FLOAT16


def t(name, shape, dtype=F16):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def build(axis=-1, wlen=128, eps=1e-6, ninputs=3, norm_op="RMSNorm",
          residual=False):
    m = DAGBasedModel()
    m.inputs = [t("x", (1, -1, 16, 128)), t("cos", (1, -1, 128)),
                t("sin", (1, -1, 128))]
    m.initializers["w"] = numpy_helper.from_array(
        np.ones(wlen, np.float16), "w")
    m.nodes["rn"] = Node(norm_op, "rn",
                         {"eps": eps, "axis": axis,
                          **({"residual": 1} if residual else {})},
                         [t("x", (1, -1, 16, 128)), t("w", (wlen,))],
                         [t("n", (1, -1, 16, 128))])
    ins = [t("n", (1, -1, 16, 128)), t("cos", (1, -1, 128)),
           t("sin", (1, -1, 128))]
    if ninputs == 4:
        ins.append(t("n", (1, -1, 16, 128)))
    m.nodes["re"] = Node("RotaryEmbedding", "re",
                         {"input_untransposed": 1}, ins,
                         [t("y", (1, 16, -1, 128))])
    m.outputs = [t("y", (1, 16, -1, 128))]
    return m


def fold_all(m):
    n = 0
    for mt in FusionOptimizer.match_rmsnorm_into_rotary(m):
        assert FusionOptimizer.fold_rmsnorm_into_rotary(m, mt)
        n += 1
    return n


def test_pair_folds_into_rotary():
    m = build()
    assert fold_all(m) == 1
    assert "rn" not in m.nodes
    re = m.nodes["re"]
    assert re.attributes["norm_eps"] == pytest.approx(1e-6)
    assert re.attributes["input_untransposed"] == 1
    assert [i["name"] for i in re.inputs] == ["x", "cos", "sin", "w"]
    assert [o["name"] for o in re.outputs] == ["y"]
    assert fold_all(m) == 0                  # idempotent


def test_mismatched_weight_length_declines():
    assert fold_all(build(wlen=64)) == 0


def test_non_last_axis_declines():
    assert fold_all(build(axis=1)) == 0


def test_residual_rmsnorm_declines():
    assert fold_all(build(residual=True)) == 0


def test_missing_weight_declines():
    m = build()
    del m.initializers["w"]
    assert fold_all(m) == 0


def test_rotary_with_four_inputs_declines():
    assert fold_all(build(ninputs=4)) == 0


def test_other_norm_op_declines():
    assert fold_all(build(norm_op="LayerNormalization")) == 0
