"""fuse_col_bias: the dense MatMul -> Add(bias[N]) fold.

Two forms share one pass, decided by whether the weight carries a scale table:

  quantized W -> [A, W, bias, scale, ...] (unchanged; the runtime's pack pass
                                           adds the bias after dequantizing and
                                           the trailing scale inputs stay)
  float W     -> [A, W, bias]             (+ col_bias=[1], no scale table)

Quantized covers int8/fp8/4-bit, both deferred (a `deferred_weights` entry)
and in-memory (a byte/fp8/4-bit initializer).

Both land on the SAME scratch + pack-pass path. That is the point of these
tests, and it is the correction of a measured mistake: the float form was first
written to use the kernel's `epi_bias` epilogue, which already implements a
per-output-column add. But every route carrying epi_bias is excluded from
split-K and from the cooperative-matrix GEMM (core/KernelSelect.cpp), so on the
Qwen3-VL vision tower the 105 fused projections ran at 102 ms against 49 ms for
the unfolded graph -- a 2x regression that bought a single dispatch. The pack
pass costs the dispatch the standalone Add cost and keeps every route, so the
float form must NOT set epi_bias.
"""
import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

M, K, N = 5, 32, 16
BIAS = np.linspace(-1.0, 1.0, N, dtype=np.float32)


def td(name, dims, dtype=TensorProto.FLOAT16):
    return {"name": name, "shape": list(dims), "dtype": dtype}


def build(*, act_dtype=TensorProto.FLOAT16, n=N, weight_rank=2,
          add_on_weight_side=False, extra_reader=False):
    """MatMul(A[5,K], W[K,N]) -> Add(bias[N]) -> out."""
    m = DAGBasedModel()
    W = (np.ones((K, n), dtype=np.float32) * 0.25).astype(np.float16)
    wdims = [K, n] if weight_rank == 2 else [1, K, n]
    m.initializers["W"] = numpy_helper.from_array(
        W.reshape(wdims).astype(np.float16), "W")
    m.initializers["bias"] = numpy_helper.from_array(
        BIAS[:n].copy(), "bias")
    m.nodes["mm"] = Node(
        "MatMul", "mm", {},
        [td("A", [M, K], act_dtype), {"name": "W", "shape": wdims,
                                      "dtype": act_dtype}],
        [td("mm_out", [M, n], act_dtype)])
    inputs = (["bias", "mm_out"] if add_on_weight_side
              else ["mm_out", "bias"])
    m.nodes["add"] = Node("Add", "add", {}, [td(i, [n], TensorProto.FLOAT)
                                             if i == "bias" else
                                             td("mm_out", [M, n], act_dtype)
                                             for i in inputs],
                          [td("out", [M, n], act_dtype)])
    if extra_reader:
        m.nodes["reader"] = Node("MatMul", "reader", {},
                                 [td("mm_out", [M, n], act_dtype),
                                  td("W2", [n, K], act_dtype)],
                                 [td("other", [M, K], act_dtype)])
    return m


def fold(m):
    mc = FusionOptimizer.match_col_bias(m)
    if not mc:
        return m, mc
    assert len(mc) == 1
    assert FusionOptimizer.fold_col_bias(m, mc[0])
    return m, mc


def only(m, op_type):
    got = [n for n in m.nodes.values() if n.op_type == op_type]
    assert len(got) == 1, (op_type, [n.name for n in m.nodes.values()])
    return got[0]


def test_a_float_weight_bias_folds_onto_the_col_bias_pack_pass():
    m, matches = fold(build())
    assert matches and matches[0]["float_weight"] is True
    mm = only(m, "MatMul")
    assert mm.attributes.get("col_bias") == [1]
    # The whole point: NOT the attention epilogue, which would move every
    # carrying route off split-K and coopmat.
    assert "epi_bias" not in mm.attributes
    # [A, W, bias] -- no scale table, and the bias is the LAST input.
    assert [i["name"] for i in mm.inputs] == ["A", "W", "mm_col_bias"]
    assert mm.inputs[2]["dtype"] == TensorProto.FLOAT
    # The Add is gone and its output tensor name survives.
    assert "add" not in m.nodes
    assert [o["name"] for o in mm.outputs] == ["out"]


def test_the_folded_bias_is_a_float32_table():
    """The pack pass reads the bias as float and adds it after rounding the
    product to the activation's width, exactly like a separate Add. A half
    tensor here would be read as pairs of garbage."""
    m, _ = fold(build())
    arr = numpy_helper.to_array(m.initializers["mm_col_bias"])
    assert arr.dtype == np.float32
    np.testing.assert_array_equal(arr, BIAS)


def test_the_bias_may_also_be_the_first_add_operand():
    m, matches = fold(build(add_on_weight_side=True))
    assert matches
    assert only(m, "MatMul").attributes.get("col_bias") == [1]


def test_a_bf16_activation_folds_the_same_way():
    m, matches = fold(build(act_dtype=TensorProto.BFLOAT16))
    assert matches and matches[0]["float_weight"] is True
    assert only(m, "MatMul").attributes.get("col_bias") == [1]


@pytest.mark.parametrize("n,why", [
    (12, "N % 8 != 0: the pack pass writes four product columns per word"),
])
def test_an_n_the_pack_pass_cannot_cover_is_declined(n, why):
    m, matches = fold(build(n=n))
    assert matches == [], why
    assert "add" in m.nodes


def test_an_fp32_activation_is_declined():
    m, matches = fold(build(act_dtype=TensorProto.FLOAT))
    assert matches == []


def test_a_rank3_weight_is_declined():
    m, matches = fold(build(weight_rank=3))
    assert matches == []


def test_a_matmul_with_a_second_reader_is_declined():
    """The fold deletes the MatMul, so anything else reading its output would
    be left on an unwritten tensor."""
    m, matches = fold(build(extra_reader=True))
    assert matches == []


def test_a_transposed_weight_matmul_still_folds():
    """lower_gemm_to_matmul emits transB=1 for a Transpose-folded weight; the
    pass accepts that attribute and nothing else."""
    m = build()
    m.nodes["mm"].attributes = {"transB": [1]}
    m, matches = fold(m)
    assert matches
    assert only(m, "MatMul").attributes.get("transB") == [1]


# ---------------------------------------------------------------------------
# fp8 / in-memory quantized weights: the scale input must be preserved
# ---------------------------------------------------------------------------

def build_quantized(*, deferred_quant=None, in_memory_dtype=None,
                    w_dtype=TensorProto.FLOAT, with_scale=True):
    """MatMul(A[5,K], W[K,N](, scale)) -> Add(bias[N]) -> out.

    The weight is either a deferred entry (`deferred_quant`) whose proto
    initializer keeps its source FLOAT type, or an in-memory payload of
    `in_memory_dtype`.
    """
    m = DAGBasedModel()
    wdims = [K, N]
    if in_memory_dtype is not None:
        # One byte per value for byte payloads, half a byte for 4-bit ones.
        nbytes = (K * N) // 2 if in_memory_dtype in (
            TensorProto.INT4, TensorProto.UINT4,
            TensorProto.FLOAT4E2M1) else K * N
        raw = bytes([0x38] * nbytes)
        m.initializers["W"] = helper.make_tensor(
            "W", in_memory_dtype, wdims, raw, raw=True)
    else:
        t = numpy_helper.from_array(np.zeros(wdims, dtype=np.float32), "W")
        t.data_type = w_dtype
        m.initializers["W"] = t
    m.initializers["bias"] = numpy_helper.from_array(
        BIAS.copy(), "bias")
    ins = [td("A", [M, K], TensorProto.FLOAT16),
           {"name": "W", "shape": wdims, "dtype": w_dtype}]
    if with_scale:
        m.initializers["W_scale"] = numpy_helper.from_array(
            np.ones(N, dtype=np.float32), "W_scale")
        ins.append({"name": "W_scale", "shape": [N],
                    "dtype": TensorProto.FLOAT})
    m.nodes["mm"] = Node(
        "MatMul", "mm", {}, ins,
        [td("mm_out", [M, N], TensorProto.FLOAT16)])
    m.nodes["add"] = Node(
        "Add", "add", {},
        [td("mm_out", [M, N], TensorProto.FLOAT16),
         td("bias", [N], TensorProto.FLOAT)],
        [td("out", [M, N], TensorProto.FLOAT16)])
    if deferred_quant is not None:
        m.deferred_weights = {
            "W": {"name": "W", "quant": deferred_quant,
                  "scale": "W_scale" if with_scale else None,
                  "data_type": w_dtype, "dims": wdims, "consumers": 1}}
    return m


def test_deferred_fp8_weight_preserves_its_scale_input():
    m = build_quantized(deferred_quant="fp8e4m3")
    assert m.initializers["W"].data_type == TensorProto.FLOAT
    m, matches = fold(m)
    assert matches and matches[0]["float_weight"] is False
    mm = only(m, "MatMul")
    assert mm.attributes.get("col_bias") == [1]
    # [A, W, bias, scale] -- the bias rides AHEAD of the scale, and the scale
    # input the deferred entry appended is not dropped.
    assert [i["name"] for i in mm.inputs] == [
        "A", "W", "mm_col_bias", "W_scale"]
    assert mm.inputs[2]["dtype"] == TensorProto.FLOAT
    assert "W_scale" in m.initializers
    assert "add" not in m.nodes
    assert [o["name"] for o in mm.outputs] == ["out"]


def test_deferred_fp8_e5m2_weight_is_quantized_too():
    m = build_quantized(deferred_quant="fp8e5m2")
    m, matches = fold(m)
    assert matches and matches[0]["float_weight"] is False
    assert [i["name"] for i in only(m, "MatMul").inputs] == [
        "A", "W", "mm_col_bias", "W_scale"]


def test_in_memory_fp8_weight_preserves_its_scale_input():
    m = build_quantized(in_memory_dtype=TensorProto.FLOAT8E4M3FN)
    assert m.deferred_weights == {}
    m, matches = fold(m)
    assert matches and matches[0]["float_weight"] is False
    mm = only(m, "MatMul")
    assert mm.attributes.get("col_bias") == [1]
    assert [i["name"] for i in mm.inputs] == [
        "A", "W", "mm_col_bias", "W_scale"]
    assert mm.inputs[2]["dtype"] == TensorProto.FLOAT
    assert "W_scale" in m.initializers


@pytest.mark.parametrize("dtype", [
    TensorProto.FLOAT8E5M2, TensorProto.INT8, TensorProto.INT4,
    TensorProto.UINT4, TensorProto.FLOAT4E2M1,
], ids=lambda d: TensorProto.DataType.Name(d))
def test_in_memory_quantized_payloads_are_byte_quantized(dtype):
    m = build_quantized(in_memory_dtype=dtype)
    m, matches = fold(m)
    assert matches and matches[0]["float_weight"] is False
    assert [i["name"] for i in only(m, "MatMul").inputs] == [
        "A", "W", "mm_col_bias", "W_scale"]


def test_a_quantized_weight_without_scale_keeps_its_inputs():
    """The quantized branch preserves whatever trails the weight even when the
    graph carries no scale (2-input MatMul)."""
    m = build_quantized(deferred_quant="fp8e4m3", with_scale=False)
    m, matches = fold(m)
    assert matches and matches[0]["float_weight"] is False
    assert [i["name"] for i in only(m, "MatMul").inputs] == [
        "A", "W", "mm_col_bias"]


# ---------------------------------------------------------------------------
# fuse_swiglu_interleaved: biased linear over an fp8 weight
# ---------------------------------------------------------------------------

F = 32
N2 = 2 * F


def build_biased_swiglu_interleaved(*, deferred_quant=None,
                                    in_memory_dtype=None):
    """MatMul(A[M,K], W[K,2F]) -> Add(bias[2F]) -> Reshape[M,F/4,2,4] ->
    Gather(axis=2, 0|1) -> silu(g)*u -> Reshape[M,F]."""
    m = DAGBasedModel()
    wdims = [K, N2]
    if in_memory_dtype is not None:
        raw = bytes([0x38] * (K * N2))
        m.initializers["W"] = helper.make_tensor(
            "W", in_memory_dtype, wdims, raw, raw=True)
    else:
        m.initializers["W"] = numpy_helper.from_array(
            np.zeros(wdims, dtype=np.float32), "W")
    if deferred_quant is not None:
        m.initializers["W_scale"] = numpy_helper.from_array(
            np.ones(N2, dtype=np.float32), "W_scale")
    m.initializers["bias"] = numpy_helper.from_array(
        np.linspace(-1.0, 1.0, N2, dtype=np.float32), "bias")
    m.initializers["s1"] = numpy_helper.from_array(
        np.array([-1, F // 4, 2, 4], np.int64), "s1")
    m.initializers["s2"] = numpy_helper.from_array(
        np.array([-1, F], np.int64), "s2")
    m.initializers["i0"] = numpy_helper.from_array(
        np.array(0, np.int64), "i0")
    m.initializers["i1"] = numpy_helper.from_array(
        np.array(1, np.int64), "i1")

    mm_ins = [td("A", [M, K], TensorProto.FLOAT16),
              {"name": "W", "shape": wdims, "dtype": TensorProto.FLOAT}]
    if deferred_quant is not None:
        mm_ins.append({"name": "W_scale", "shape": [N2],
                       "dtype": TensorProto.FLOAT})
    m.nodes["mm"] = Node(
        "MatMul", "mm", {}, mm_ins,
        [td("h", [M, N2], TensorProto.FLOAT16)])
    m.nodes["mm"].inputs[0]["dtype"] = TensorProto.FLOAT16
    m.nodes["add"] = Node(
        "Add", "add", {},
        [td("h", [M, N2], TensorProto.FLOAT16),
         td("bias", [N2], TensorProto.FLOAT)],
        [td("hb", [M, N2], TensorProto.FLOAT16)])
    m.nodes["r1"] = Node(
        "Reshape", "r1", {},
        [td("hb", [M, N2], TensorProto.FLOAT16),
         td("s1", [4], TensorProto.INT64)],
        [td("h4", [M, F // 4, 2, 4], TensorProto.FLOAT16)])
    m.nodes["gg"] = Node(
        "Gather", "gg", {"axis": 2},
        [td("h4", [M, F // 4, 2, 4], TensorProto.FLOAT16),
         td("i0", [], TensorProto.INT64)],
        [td("g", [M, F // 4, 4], TensorProto.FLOAT16)])
    m.nodes["gu"] = Node(
        "Gather", "gu", {"axis": 2},
        [td("h4", [M, F // 4, 2, 4], TensorProto.FLOAT16),
         td("i1", [], TensorProto.INT64)],
        [td("u", [M, F // 4, 4], TensorProto.FLOAT16)])
    m.nodes["sig"] = Node(
        "Sigmoid", "sig", {}, [td("g", [M, F // 4, 4], TensorProto.FLOAT16)],
        [td("sg", [M, F // 4, 4], TensorProto.FLOAT16)])
    m.nodes["m1"] = Node(
        "Mul", "m1", {},
        [td("g", [M, F // 4, 4], TensorProto.FLOAT16),
         td("sg", [M, F // 4, 4], TensorProto.FLOAT16)],
        [td("silu", [M, F // 4, 4], TensorProto.FLOAT16)])
    m.nodes["m2"] = Node(
        "Mul", "m2", {},
        [td("silu", [M, F // 4, 4], TensorProto.FLOAT16),
         td("u", [M, F // 4, 4], TensorProto.FLOAT16)],
        [td("y4", [M, F // 4, 4], TensorProto.FLOAT16)])
    m.nodes["r2"] = Node(
        "Reshape", "r2", {},
        [td("y4", [M, F // 4, 4], TensorProto.FLOAT16),
         td("s2", [2], TensorProto.INT64)],
        [td("Y", [M, F], TensorProto.FLOAT16)])
    if deferred_quant is not None:
        m.deferred_weights = {
            "W": {"name": "W", "quant": deferred_quant,
                  "scale": "W_scale", "data_type": TensorProto.FLOAT,
                  "dims": wdims, "consumers": 1}}
    return m


def test_biased_swiglu_with_deferred_fp8_matches_and_folds():
    m = build_biased_swiglu_interleaved(deferred_quant="fp8e4m3")
    matches = FusionOptimizer.match_swiglu_interleaved(m)
    assert len(matches) == 1
    mt = matches[0]
    assert mt["bias_add"] is not None
    assert mt["bias_arr"].shape == (N2,)
    assert FusionOptimizer.fold_swiglu_interleaved(m, mt)
    fused = [n for n in m.nodes.values() if n.attributes.get("swiglu")][0]
    assert fused.attributes.get("col_bias") == [1]
    assert [i["name"] for i in fused.inputs] == [
        "A", "W", "mm_col_bias", "W_scale"]
    assert fused.inputs[2]["dtype"] == TensorProto.FLOAT


def test_biased_swiglu_with_in_memory_fp8_matches():
    m = build_biased_swiglu_interleaved(
        in_memory_dtype=TensorProto.FLOAT8E4M3FN)
    matches = FusionOptimizer.match_swiglu_interleaved(m)
    assert len(matches) == 1
    assert matches[0]["bias_add"] is not None


def test_biased_swiglu_with_float_weight_is_still_declined():
    m = build_biased_swiglu_interleaved()
    assert FusionOptimizer.match_swiglu_interleaved(m) == []
