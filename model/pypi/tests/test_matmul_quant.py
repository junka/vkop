"""--matmul-quant fp8row448 converter pass (`onnx2vkop.matmul_quant`).

The pass stamps `matmul_quant="fp8row448"` on fp8 E4M3 weight MatMuls whose
operands fit the CUDA fp8x8 bf16-output arm (row-quantized bf16 activation,
per-column-scaled E4M3 weight, bf16 output).  It is fail-closed for plain and
swiglu-folded fp8 MatMuls; nodes carrying an excluded epilogue (col_bias,
down_act, gelu, ...) are skipped and stay on the ordinary route.
"""
import argparse
import contextlib
import io
import sys

import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop import converter, matmul_quant
from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.matmul_quant import MATMUL_QUANT_FP8ROW448, apply

BF16 = int(TensorProto.BFLOAT16)
F32 = int(TensorProto.FLOAT)
F16 = int(TensorProto.FLOAT16)
E4M3 = int(TensorProto.FLOAT8E4M3FN)
E5M2 = int(TensorProto.FLOAT8E5M2)


def _fp8_tensor(name, dims, dtype=E4M3):
    t = TensorProto()
    t.name = name
    t.data_type = dtype
    t.dims.extend(list(dims))
    # Content does not matter to the pass; raw bytes keep the proto valid.
    t.raw_data = bytes(int(np.prod(dims)))
    return t


def _float_tensor(name, dims):
    return numpy_helper.from_array(
        np.ones(tuple(dims), dtype=np.float32), name)


def _ref(name, shape, dtype):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def _model(*, attrs=None, a_shape=(4, 64), a_dtype=BF16,
           w_shape=(64, 64), w_dtype=E4M3, out_shape=(4, 64), out_dtype=BF16,
           n_inputs=3, scale=True, scale_dtype=F32, w_name="W",
           extra_nodes=(), extra_inits=None, deferred=None):
    m = DAGBasedModel()
    m.initializers[w_name] = _fp8_tensor(w_name, w_shape, w_dtype)
    if scale:
        m.initializers["S"] = _float_tensor("S", [w_shape[0] if w_shape else 64])
        if scale_dtype != F32:
            m.initializers["S"].data_type = scale_dtype
    inputs = [_ref("x", a_shape, a_dtype), _ref(w_name, w_shape, w_dtype)]
    if n_inputs >= 3:
        inputs.append(_ref("S", [64], F32))
    if n_inputs >= 4:
        inputs.append(_ref("bias", [64], F32))
    m.nodes["mm"] = Node(
        "MatMul", "mm", dict(attrs or {}), inputs,
        [_ref("y", out_shape, out_dtype)])
    for n in extra_nodes:
        m.nodes[n.name] = n
    for k, v in (extra_inits or {}).items():
        m.initializers[k] = v
    if deferred:
        m.deferred_weights = deferred
    return m


def _run(m, quant=MATMUL_QUANT_FP8ROW448):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        n = apply(m, quant)
    return n, buf.getvalue()


def test_transb1_and_transb0_are_annotated():
    for tb in (0, 1):
        m = _model(attrs={"transB": tb})
        n, out = _run(m)
        assert n == 1
        assert m.nodes["mm"].attributes["matmul_quant"] == "fp8row448"
        assert "annotated 1 MatMul node(s)" in out
        assert "fp8row448" in out


def test_transb1_nonk_orientation_derives_n_k_from_weight():
    # transB=1 with a non-square [N=128, K=64] weight: n=128, k=64.
    m = _model(attrs={"transB": 1}, a_shape=(4, 64), w_shape=(128, 64),
               out_shape=(4, 128))
    m.initializers["S"] = _float_tensor("S", [128])
    n, _ = _run(m)
    assert n == 1


def test_swiglu_same_shapes_annotated():
    m = _model(attrs={"swiglu": [1]})
    n, _ = _run(m)
    assert n == 1
    assert m.nodes["mm"].attributes["matmul_quant"] == "fp8row448"


def test_swiglu_folded_output_width_annotated():
    # Real gate/up fold: B [K=64, N=128] (2*N_up), output last dim N_up=64.
    m = _model(attrs={"swiglu": [1]}, w_shape=(64, 128),
               out_shape=(4, 64))
    m.initializers["S"] = _float_tensor("S", [128])
    n, _ = _run(m)
    assert n == 1


def test_col_bias_is_skipped():
    m = _model(attrs={"col_bias": [1]}, n_inputs=4)
    with pytest.raises(ValueError, match="col_bias|unsupported epilogue"):
        _run(m)
    assert "matmul_quant" not in m.nodes["mm"].attributes


def test_col_bias_skipped_while_plain_annotated():
    bias_node = Node(
        "MatMul", "bias_mm", {"col_bias": [1]},
        [_ref("x", (4, 64), BF16), _ref("W", (64, 64), E4M3),
         _ref("bias", (64,), F32), _ref("S", (64,), F32)],
        [_ref("yb", (4, 64), BF16)])
    m = _model(extra_nodes=[bias_node], extra_inits={
        "bias": _float_tensor("bias", [64])})
    n, out = _run(m)
    assert n == 1
    assert m.nodes["mm"].attributes["matmul_quant"] == "fp8row448"
    assert "matmul_quant" not in m.nodes["bias_mm"].attributes
    assert "1 fp8-weight MatMul(s) skipped" in out


@pytest.mark.parametrize("attrs", [
    {"epi_bias": 1}, {"down_act": [1]}, {"gelu": [1]},
    {"attn_softmax": 1}, {"hadamard": [256]},
])
def test_other_excluded_epilogues_are_skipped(attrs):
    m = _model(attrs=attrs)
    with pytest.raises(ValueError):
        _run(m)
    assert "matmul_quant" not in m.nodes["mm"].attributes


@pytest.mark.parametrize("w_shape,trans_b", [
    ((32, 64), 1),    # N=32 not % 64
    ((64, 16), 1),    # K=16 not % 32
    ((16, 64), 0),    # K=16 not % 32
    ((64, 32), 0),    # N=32 not % 64
])
def test_shape_ineligible_fails_closed(w_shape, trans_b):
    k = w_shape[1] if trans_b else w_shape[0]
    n = w_shape[0] if trans_b else w_shape[1]
    m = _model(attrs={"transB": trans_b}, a_shape=(4, k), w_shape=w_shape,
               out_shape=(4, n))
    with pytest.raises(ValueError) as ei:
        _run(m)
    assert "mm" in str(ei.value)
    assert ("64" in str(ei.value) or "32" in str(ei.value))


def test_known_shape_mismatch_fails_closed():
    m = _model(a_shape=(4, 128))  # A last dim 128 != K 64
    with pytest.raises(ValueError, match="A's last dim 128 != weight K 64"):
        _run(m)
    m = _model(out_shape=(4, 128))  # output last dim 128 != N 64
    with pytest.raises(ValueError, match="output last dim 128 != weight N 64"):
        _run(m)


def test_dynamic_shapes_are_not_cross_checked():
    m = _model(a_shape=(-1, 64), out_shape=(-1, 64))
    n, _ = _run(m)
    assert n == 1


def test_non_bf16_operands_fail_closed():
    with pytest.raises(ValueError, match="input 0 dtype"):
        _run(_model(a_dtype=F16))
    with pytest.raises(ValueError, match="output dtype"):
        _run(_model(out_dtype=F16))
    # String dtype spellings accepted for bf16.
    m = _model(a_dtype="bfloat16", out_dtype="bfloat16")
    n, _ = _run(m)
    assert n == 1


def test_scale_contract_fails_closed():
    with pytest.raises(ValueError, match="expected FLOAT"):
        _run(_model(scale_dtype=F16))
    with pytest.raises(ValueError, match="not an initializer"):
        m = _model(scale=False)
        m.nodes["mm"].inputs[2] = _ref("S", [64], F32)
        _run(m)
    with pytest.raises(ValueError, match="expected 3 inputs"):
        _run(_model(n_inputs=4))


def test_bad_transb_and_rank_fail_closed():
    with pytest.raises(ValueError, match="transB"):
        _run(_model(attrs={"transB": 2}))
    m = _model(w_shape=(64, 64))
    m.initializers["W"].dims.append(1)
    m.initializers["W"].dims[0] = 64
    m.initializers["W"].dims[1] = 64
    # rank-3 declared via dims on a separate weight.
    m3 = _model(w_shape=(64, 64))
    del m3.initializers["W"].dims[:]
    m3.initializers["W"].dims.extend([1, 64, 64])
    with pytest.raises(ValueError, match="rank 3"):
        _run(m3)


def test_non_fp8_matmul_ignored_and_no_fp8_raises():
    m = DAGBasedModel()
    m.initializers["Wf"] = numpy_helper.from_array(
        np.ones((64, 64), dtype=np.float32), "Wf")
    m.initializers["S"] = _float_tensor("S", [64])
    m.nodes["mm"] = Node(
        "MatMul", "mm", {},
        [_ref("x", (4, 64), BF16), _ref("Wf", (64, 64), F32),
         _ref("S", (64,), F32)],
        [_ref("y", (4, 64), BF16)])
    # activation x activation MatMul ignored as well.
    m.nodes["aa"] = Node(
        "MatMul", "aa", {},
        [_ref("x", (4, 64), BF16), _ref("x2", (4, 64), BF16)],
        [_ref("y2", (4, 64), BF16)])
    with pytest.raises(ValueError, match="no eligible fp8 E4M3"):
        _run(m)
    assert "matmul_quant" not in m.nodes["mm"].attributes
    assert "matmul_quant" not in m.nodes["aa"].attributes


def test_deferred_fp8_weight_is_annotated():
    m = _model()
    # Initializer proto still spells the SOURCE float; the deferred entry
    # carries the payload format.
    m.initializers["W"] = numpy_helper.from_array(
        np.ones((64, 64), dtype=np.float32), "W")
    m.deferred_weights = {"W": {
        "quant": "fp8e4m3", "data_type": E4M3, "dims": (64, 64)}}
    n, _ = _run(m)
    assert n == 1
    assert m.nodes["mm"].attributes["matmul_quant"] == "fp8row448"

    # Entry data_type alone is enough too.
    m2 = _model()
    m2.initializers["W"] = numpy_helper.from_array(
        np.ones((64, 64), dtype=np.float32), "W")
    m2.deferred_weights = {"W": {"data_type": E4M3, "dims": (64, 64)}}
    n, _ = _run(m2)
    assert n == 1


def test_fp32_island_is_skipped():
    """An fp32-in/fp32-out MatMul (the export width island the bf16 domain
    pass keeps wide because its shape is not fp8row-eligible, e.g. N=32) is
    skipped rather than failing: it runs the ordinary fp32 byte route."""
    m = _model(a_dtype=F32, out_dtype=F32)
    with pytest.raises(ValueError, match="1 fp8-weight MatMul\\(s\\) skipped"):
        _run(m)
    assert "matmul_quant" not in m.nodes["mm"].attributes

    # Beside an eligible bf16 MatMul the island is skipped and the eligible
    # node still gets stamped.
    island = Node(
        "MatMul", "island", {},
        [_ref("xi", (4, 64), F32), _ref("W", (64, 64), E4M3),
         _ref("S", (64,), F32)],
        [_ref("yi", (4, 64), F32)])
    m2 = _model(extra_nodes=[island])
    n, out = _run(m2)
    assert n == 1
    assert m2.nodes["mm"].attributes["matmul_quant"] == "fp8row448"
    assert "matmul_quant" not in m2.nodes["island"].attributes
    assert "1 fp8-weight MatMul(s) skipped" in out


def test_mixed_bf16_source_with_fp32_output_fails_closed():
    """Only a whole fp32 island (A fp32 AND output fp32) is skipped; a bf16
    input feeding an fp32 output is still a contract violation."""
    with pytest.raises(ValueError, match="output dtype"):
        _run(_model(a_dtype=BF16, out_dtype=F32))
    with pytest.raises(ValueError, match="input 0 dtype"):
        _run(_model(a_dtype=F32, out_dtype=BF16))


def test_e5m2_weight_is_ignored():
    m = _model(w_dtype=E5M2)
    with pytest.raises(ValueError, match="no eligible fp8 E4M3"):
        _run(m)


def test_unknown_quant_rejected():
    m = _model()
    with pytest.raises(ValueError, match="expected fp8row448"):
        apply(m, "fp8e5m2")


def test_existing_attribute_idempotent_and_conflict_rejected():
    m = _model(attrs={"matmul_quant": "fp8row448"})
    n, _ = _run(m)
    assert n == 1
    m2 = _model(attrs={"matmul_quant": "other"})
    with pytest.raises(ValueError, match="matmul_quant"):
        _run(m2)


class _Args:
    def __init__(self, **kw):
        self.quant = kw.get("quant", "fp8e4m3")
        self.act = kw.get("act", "bf16")
        self.target_backend = kw.get("target_backend", "auto")
        self.w8a8 = kw.get("w8a8", False)
        self.rgba = kw.get("rgba", False)
        self.unify = kw.get("unify", False)
        self.matmul_quant = kw.get("matmul_quant", "fp8row448")


def test_validate_matmul_quant_args():
    converter._validate_matmul_quant_args(_Args())
    converter._validate_matmul_quant_args(_Args(matmul_quant=None))
    converter._validate_matmul_quant_args(_Args(target_backend="buffer"))

    for kw, needle in [
        ({"quant": "int8"}, "fp8e4m3"),
        ({"quant": "bf16"}, "fp8e4m3"),
        ({"act": "fp16"}, "bf16"),
        ({"act": "fp32"}, "bf16"),
        ({"target_backend": "image"}, "buffer"),
        ({"w8a8": True}, "--w8a8"),
        ({"rgba": True}, "--rgba"),
        ({"unify": True}, "--unify"),
        ({"matmul_quant": "bogus"}, "fp8row448"),
    ]:
        with pytest.raises(ValueError, match=needle):
            converter._validate_matmul_quant_args(_Args(**kw))


def test_argparse_option():
    from onnx2vkop import cli
    saved = sys.argv
    try:
        sys.argv = ["cli", "-i", "x.onnx"]
        args = cli.parse_args()
        assert args.matmul_quant is None
        sys.argv = ["cli", "-i", "x.onnx", "--matmul-quant", "fp8row448",
                    "-q", "fp8e4m3", "--act", "bf16"]
        args = cli.parse_args()
        assert args.matmul_quant == "fp8row448"
        assert (args.quant, args.act) == ("fp8e4m3", "bf16")
    finally:
        sys.argv = saved
    saved = sys.argv
    try:
        sys.argv = ["cli", "-i", "x.onnx", "--matmul-quant", "bad"]
        with pytest.raises(SystemExit):
            cli.parse_args()
    finally:
        sys.argv = saved
