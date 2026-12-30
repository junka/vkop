"""Gemm -> MatMul lowering of fp8 (and other quantized) weights.

A weight-only quantized Gemm does not carry `[A, B, C]`: quant_payload.finalize
appends the dequant scale after the bias, so the node is `[A, W, C, scale]` with
a bias and `[A, W, scale]` without. The input COUNT alone therefore cannot say
whether input 2 is C or a scale -- the weight's FORMAT has to be checked. A
deferred (streamed) weight can still spell its proto tensor FLOAT while its
payload dtype lives on `dag_model.deferred_weights`, so both signals must be
consulted; missing the deferred one turned a deferred fp8 Gemm into
MatMul + Add(scale).
"""
import contextlib
import io

import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

M, K, N = 4, 16, 8


def td(name, dims, dtype=TensorProto.FLOAT):
    return {"name": name, "shape": list(dims), "dtype": dtype}


def build_gemm(weight_dtype, *, deferred=None, with_bias=True, trans_b=1,
               attrs=None, ret_dtype=TensorProto.FLOAT, with_scale=None):
    """Gemm(A[M,K], W[K,N] or [N,K], bias[N], scale[N])."""
    m = DAGBasedModel()
    if with_scale is None:
        with_scale = weight_dtype != TensorProto.FLOAT or deferred is not None
    w_shape = (N, K) if trans_b else (K, N)
    m.initializers["W"] = numpy_helper.from_array(
        np.zeros(w_shape, dtype=np.float32), "W")
    m.initializers["W"].data_type = weight_dtype
    m.initializers["scale"] = numpy_helper.from_array(
        np.ones(N, dtype=np.float32), "scale")
    m.initializers["bias"] = numpy_helper.from_array(
        np.linspace(-1.0, 1.0, N, dtype=np.float32), "bias")
    if deferred:
        m.deferred_weights = {"W": dict(deferred, name="W", dims=w_shape)}
    inputs = [td("A", [M, K], ret_dtype), td("W", w_shape, weight_dtype)]
    if with_bias:
        inputs.append(td("bias", [N], TensorProto.FLOAT))
    if with_scale:
        inputs.append(td("scale", [N], TensorProto.FLOAT))
    if attrs is None:
        attrs = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": trans_b}
    m.nodes["G"] = Node("Gemm", "G", attrs, inputs,
                        [td("gemm_out", [M, N], ret_dtype)])
    m.outputs = [m.nodes["G"].outputs[0]]
    return m


def match_and_fold(m):
    with contextlib.redirect_stdout(io.StringIO()):
        matches = FusionOptimizer.match_gemm_to_matmul(m)
        assert len(matches) == 1, matches
        FusionOptimizer.fold_gemm_to_matmul(m, matches[0])
    return matches[0]


def only(m, op_type):
    got = [n for n in m.nodes.values() if n.op_type == op_type]
    assert len(got) == 1, (op_type, [n.name for n in m.nodes.values()])
    return got[0]


@pytest.mark.parametrize("fp8_dtype", [TensorProto.FLOAT8E4M3FN,
                                       TensorProto.FLOAT8E5M2])
def test_in_memory_fp8_gemm_with_bias_lowers_to_matmul_plus_add(fp8_dtype):
    """[A, W_fp8, bias, scale] transB=1 -> MatMul[A, W, scale] + Add(bias)."""
    m = build_gemm(fp8_dtype, with_bias=True, trans_b=1)
    match = match_and_fold(m)
    assert match["has_bias"] is True
    assert match["beta"] == 1.0

    assert not any(n.op_type == "Gemm" for n in m.nodes.values())
    mm = only(m, "MatMul")
    add = only(m, "Add")
    assert mm.name == "G_mm"
    assert [i["name"] for i in mm.inputs] == ["A", "W", "scale"]
    # MatMul's [A, B, scale] contract: scale at index 2, never dropped.
    assert mm.inputs[2]["name"] == "scale"
    assert mm.attributes == {"transB": 1}
    # The bias goes to the Add, not into the MatMul as a second scale.
    assert [i["name"] for i in add.inputs] == ["gemm_out_mm", "bias"]
    assert add.inputs[1]["dtype"] == TensorProto.FLOAT
    assert add.outputs[0]["name"] == "gemm_out"


def test_deferred_fp8_proto_float_still_detected_via_entry_dtype():
    """Proto says FLOAT, deferred entry says FP8: must still be quantized."""
    m = build_gemm(TensorProto.FLOAT, deferred={
        "quant": "fp8e4m3",
        "data_type": TensorProto.FLOAT8E4M3FN,
    })
    match = match_and_fold(m)
    assert match["has_bias"] is True
    mm = only(m, "MatMul")
    add = only(m, "Add")
    assert [i["name"] for i in mm.inputs] == ["A", "W", "scale"]
    assert [i["name"] for i in add.inputs] == ["gemm_out_mm", "bias"]
    assert add.outputs[0]["name"] == "gemm_out"


def test_deferred_fp8_detected_from_quant_name_alone():
    """Entry with `quant` but no `data_type`: still recognized as fp8."""
    m = build_gemm(TensorProto.FLOAT, deferred={"quant": "fp8e4m3"})
    match = match_and_fold(m)
    assert match["has_bias"] is True
    assert [i["name"] for i in only(m, "MatMul").inputs] == ["A", "W", "scale"]


def test_deferred_fp8_gemm_without_bias_lowers_to_bare_matmul():
    """[A, W_fp8, scale] (3 inputs) -> MatMul[A, W, scale], no Add."""
    m = build_gemm(TensorProto.FLOAT, with_bias=False, trans_b=1,
                   deferred={"quant": "fp8e4m3",
                             "data_type": TensorProto.FLOAT8E4M3FN})
    with contextlib.redirect_stdout(io.StringIO()):
        matches = FusionOptimizer.match_gemm_to_matmul(m)
    assert len(matches) == 1
    # beta defaults to 1 but there is no C; the match flips it to a no-op.
    assert matches[0]["has_bias"] is False
    assert matches[0]["beta"] == 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        FusionOptimizer.fold_gemm_to_matmul(m, matches[0])
    assert not any(n.op_type == "Add" for n in m.nodes.values())
    mm = only(m, "MatMul")
    assert mm.name == "G"
    assert [i["name"] for i in mm.inputs] == ["A", "W", "scale"]
    assert mm.attributes == {"transB": 1}
    assert mm.outputs[0]["name"] == "gemm_out"


def test_in_memory_fp8_gemm_without_bias_lowers_to_bare_matmul():
    m = build_gemm(TensorProto.FLOAT8E4M3FN, with_bias=False, trans_b=1,
                   attrs={"alpha": 1.0, "beta": 0.0, "transA": 0,
                          "transB": 1})
    match = match_and_fold(m)
    assert match["has_bias"] is False
    assert match["beta"] == 0.0
    assert not any(n.op_type == "Add" for n in m.nodes.values())
    assert [i["name"] for i in only(m, "MatMul").inputs] == ["A", "W", "scale"]


def test_float_gemm_with_bias_keeps_bias_as_add_operand():
    """Regression: a float weight's 3rd input is C, never a scale."""
    m = build_gemm(TensorProto.FLOAT, with_bias=True, trans_b=0,
                   attrs={"alpha": 1.0, "beta": 1.0, "transA": 0,
                          "transB": 0})
    match = match_and_fold(m)
    assert match["has_bias"] is True
    mm = only(m, "MatMul")
    add = only(m, "Add")
    assert [i["name"] for i in mm.inputs] == ["A", "W"]
    assert [i["name"] for i in add.inputs] == ["gemm_out_mm", "bias"]


def test_deferred_fp8_behind_transpose_view_still_detected():
    """A streamed weight can sit behind its unfolded Transpose: the Gemm's
    input 1 is the view's output, not the initializer name."""
    m = DAGBasedModel()
    m.initializers["W"] = numpy_helper.from_array(
        np.zeros((K, N), dtype=np.float32), "W")
    m.initializers["W"].data_type = TensorProto.FLOAT
    m.initializers["scale"] = numpy_helper.from_array(
        np.ones(N, dtype=np.float32), "scale")
    m.deferred_weights = {"W": {
        "name": "W", "quant": "fp8e4m3", "dims": (K, N),
        "data_type": TensorProto.FLOAT8E4M3FN,
    }}
    m.nodes["T"] = Node("Transpose", "T", {"perm": [1, 0]},
                        [td("W", [K, N])],
                        [td("Wt", [N, K])])
    # Biasless biased Gemm spelled [A, Transpose(W), scale]: input 2 is the
    # scale, not C.
    m.nodes["G"] = Node("Gemm", "G",
                        {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1},
                        [td("A", [M, K]), td("Wt", [N, K]),
                         td("scale", [N])],
                        [td("gemm_out", [M, N])])
    m.outputs = [m.nodes["G"].outputs[0]]
    match = match_and_fold(m)
    assert match["has_bias"] is False
    assert match["beta"] == 0.0
    assert not any(n.op_type == "Add" for n in m.nodes.values())
    assert [i["name"] for i in only(m, "MatMul").inputs] == \
        ["A", "Wt", "scale"]


@pytest.mark.parametrize("attrs,why", [
    ({"alpha": 2.0, "beta": 1.0, "transA": 0, "transB": 1}, "alpha"),
    ({"alpha": 1.0, "beta": 1.0, "transA": 1, "transB": 1}, "transA"),
    ({"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1,
      "activation": "Relu"}, "activation"),
    ({"alpha": 1.0, "beta": 0.5, "transA": 0, "transB": 1}, "beta"),
])
def test_other_gates_still_reject_fp8_gemm(attrs, why):
    """The dtype detection must not relax the alpha/transA/activation/beta gates."""
    m = build_gemm(TensorProto.FLOAT8E4M3FN, with_bias=True, trans_b=1,
                   attrs=attrs)
    assert FusionOptimizer.match_gemm_to_matmul(m) == [], why
    assert only(m, "Gemm").op_type == "Gemm"
