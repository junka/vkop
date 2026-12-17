"""fuse_col_bias: the dense MatMul -> Add(bias[N]) fold.

Two forms share one pass, decided by whether the weight carries a scale table:

  quantized W -> [A, W, bias, scale]   (unchanged; the runtime's pack pass
                                        adds the bias after dequantizing)
  float W     -> [A, W, bias]          (+ col_bias=[1], no scale table)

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
from onnx import TensorProto, numpy_helper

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
