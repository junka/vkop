"""Folding an fp8 activation Q/DQ pair into an fp8-weight MatMul (fp8a8).

The fp8 sibling of test_w8a8_activation_fold.py. ops/Matmul.hpp has no fp8-A
fallback either -- when A is an fp8 byte tensor the route must be kCoopmatFp8 or
the kernel throws -- so the converter has to ship a model whose MatMul already
satisfies every gate in core/KernelSelect.cpp's coopmat_fp8_applies before it
re-points A at the QuantizeLinear output.

These cases pin each gate individually, the scale the epilogue multiplies by,
and the one structural difference from the int8 fold: there is NO trailing fp16
fallback input, because fp8a8 folds on every round (the fp8 MMA is a prefill
primitive, not a decode-only one).

The scale assertion is load-bearing: the kernel computes
acc * a_scale * weight_scale, so a dropped attribute is off by the activation
scale (a factor of two here), not merely a little wrong.
"""
import contextlib
import io

import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import Fp8A8ActivationFold

A_SCALE = 0.25  # exact in float32, so the attribute text is stable
E4M3 = TensorProto.FLOAT8E4M3FN
E5M2 = TensorProto.FLOAT8E5M2


def ref(name, shape, dtype=None):
    d = {"name": name, "shape": list(shape)}
    if dtype is not None:
        d["dtype"] = dtype
    return d


def build(
    *,
    m=1,
    k=512,
    n=256,
    out_dtype=TensorProto.FLOAT16,
    zero_point=0,
    with_cast=False,
    transB=0,
    weight_elem=E4M3,
    a_elem=E4M3,
    a_scale=A_SCALE,
    dq_scale=None,
    extra_dq_consumer=False,
    down_act=False,
    epi_bias=False,
):
    mx = DAGBasedModel()
    # An fp8 weight payload: one byte per value. The values are never read here
    # -- the fold only inspects data_type -- so a ones byte pattern is enough.
    mx.initializers["W"] = numpy_helper.from_array(
        np.ones((k, n), np.uint8).view(np.int8), "W")
    mx.initializers["W"].data_type = weight_elem
    mx.initializers["s_a"] = numpy_helper.from_array(
        np.array(a_scale, np.float32), "s_a")
    mx.initializers["zp"] = numpy_helper.from_array(
        np.array(zero_point, np.int8), "zp")
    mx.initializers["s_w"] = numpy_helper.from_array(np.ones(n, np.float32), "s_w")
    dq_scale_name = "s_a"
    if dq_scale is not None:
        mx.initializers["s_dq"] = numpy_helper.from_array(
            np.array(dq_scale, np.float32), "s_dq")
        dq_scale_name = "s_dq"

    mx.nodes["q"] = Node(
        "QuantizeLinear", "q", {},
        [ref("x", (m, k), TensorProto.FLOAT16), ref("s_a", ()), ref("zp", ())],
        [ref("q", (m, k), a_elem)],
    )
    mx.nodes["dq"] = Node(
        "DequantizeLinear", "dq", {},
        [ref("q", (m, k)), ref(dq_scale_name, ()), ref("zp", ())],
        [ref("dq", (m, k), TensorProto.FLOAT)],
    )
    a_name = "dq"
    if with_cast:
        mx.nodes["cast"] = Node(
            "Cast", "cast", {"to": TensorProto.FLOAT16},
            [ref("dq", (m, k))],
            [ref("a", (m, k), TensorProto.FLOAT16)],
        )
        a_name = "a"
    attrs = {"transB": transB}
    if down_act:
        attrs["down_act"] = 1
    if epi_bias:
        attrs["epi_bias"] = 1
    mx.nodes["mm"] = Node(
        "MatMul", "mm", attrs,
        [ref(a_name, (m, k)), ref("W", (k, n)), ref("s_w", (n,))],
        [ref("y", (m, n), out_dtype)],
    )
    if extra_dq_consumer:
        mx.nodes["relu"] = Node(
            "Relu", "relu", {}, [ref("dq", (m, k))],
            [ref("r", (m, k), out_dtype)],
        )
    mx.build_dependencies()
    return mx


def fold(mx):
    with contextlib.redirect_stdout(io.StringIO()):
        return Fp8A8ActivationFold.fold(mx)


def test_folds_fp8_a_and_records_scale():
    mx = build()
    assert fold(mx) == 1

    mm = mx.nodes["mm"]
    assert mm.inputs[0]["name"] == "q"
    assert mm.inputs[0]["dtype"] == E4M3
    assert mm.inputs[0]["shape"] == [1, 512]
    # The epilogue multiplies by this; without it the result is 4x too large.
    assert float(mm.attributes["a_scale"]) == pytest.approx(A_SCALE)
    # Weight contract untouched, and -- unlike the int8 fold -- NO trailing fp16
    # fallback: fp8a8 folds on every round, so there is nothing to fall back to.
    assert [i["name"] for i in mm.inputs] == ["q", "W", "s_w"]
    assert "dq" not in mx.nodes


def test_no_fp16_fallback_input_is_appended():
    # The explicit structural claim: the fold never grows the input list.
    mx = build()
    assert fold(mx) == 1
    assert len(mx.nodes["mm"].inputs) == 3


def test_e5m2_weight_and_activation_fold():
    mx = build(weight_elem=E5M2, a_elem=E5M2)
    assert fold(mx) == 1
    assert mx.nodes["mm"].inputs[0]["dtype"] == E5M2


def test_e5m2_activation_on_an_e4m3_weight_is_refused():
    # The module is compiled with one FP8_T; a mixed pair would re-encode.
    mx = build(weight_elem=E4M3, a_elem=E5M2)
    assert fold(mx) == 0
    assert mx.nodes["mm"].inputs[0]["name"] == "dq"


def test_int8_weight_is_left_to_the_int8_fold():
    mx = build(weight_elem=TensorProto.INT8, a_elem=TensorProto.INT8)
    assert fold(mx) == 0
    assert mx.nodes["mm"].inputs[0]["name"] == "dq"


def test_a_float_weight_never_folds():
    mx = build(weight_elem=TensorProto.FLOAT16, a_elem=E4M3)
    assert fold(mx) == 0


def test_n_not_multiple_of_8_is_refused():
    # The kernel's word staging needs n % 8 == 0 (coopmat_fp8_applies).
    mx = build(n=252)
    assert fold(mx) == 0


def test_k_not_multiple_of_4_is_refused():
    mx = build(k=510)
    assert fold(mx) == 0


def test_transb_is_allowed():
    # The kernel stages both [K, N] and [N, K]; unlike the int8 fold, transB is
    # not a refusal.
    mx = build(transB=1)
    assert fold(mx) == 1


def test_nonzero_zero_point_is_refused():
    mx = build(zero_point=3)
    assert fold(mx) == 0


def test_mismatched_activation_scale_is_refused():
    mx = build(dq_scale=A_SCALE * 2)
    assert fold(mx) == 0


def test_looks_through_fp16_cast():
    mx = build(with_cast=True)
    assert fold(mx) == 1
    assert mx.nodes["mm"].inputs[0]["name"] == "q"
    assert "cast" not in mx.nodes
    assert "dq" not in mx.nodes


def test_moves_the_pair_in_front_of_a_shape_view():
    mx = build(with_cast=True)
    mx.nodes["view"] = Node(
        "Reshape", "view", {},
        [ref("a", (1, 512)), ref("newshape", (2,))],
        [ref("a_v", (1, 512), TensorProto.FLOAT16)],
    )
    mx.nodes["mm"].inputs[0] = ref("a_v", (1, 512))
    mx.build_dependencies()

    assert fold(mx) == 1
    assert mx.nodes["mm"].inputs[0]["name"] == "a_v"
    assert mx.nodes["mm"].inputs[0]["dtype"] == E4M3
    view = mx.nodes["view"]
    assert view.inputs[0]["name"] == "q"
    assert view.inputs[0]["dtype"] == E4M3
    assert float(mx.nodes["mm"].attributes["a_scale"]) == pytest.approx(A_SCALE)


def test_down_act_is_refused():
    # The kernel has no SwiGLU epilogue; folding would drop it at run time.
    mx = build(down_act=True)
    assert fold(mx) == 0


def test_epi_bias_is_refused():
    mx = build(epi_bias=True)
    assert fold(mx) == 0


def test_shared_dq_is_kept():
    # A DQ something else reads must not be pruned.
    mx = build(extra_dq_consumer=True)
    assert fold(mx) == 1
    assert "dq" in mx.nodes
    assert "relu" in mx.nodes


def test_non_fp16_output_is_refused():
    mx = build(out_dtype=TensorProto.FLOAT)
    assert fold(mx) == 0


def test_no_match_reports_zero_and_changes_nothing():
    mx = build(weight_elem=TensorProto.FLOAT16)
    before = [i["name"] for i in mx.nodes["mm"].inputs]
    assert fold(mx) == 0
    assert [i["name"] for i in mx.nodes["mm"].inputs] == before
    assert "a_scale" not in mx.nodes["mm"].attributes
