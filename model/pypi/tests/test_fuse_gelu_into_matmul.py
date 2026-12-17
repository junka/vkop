"""fuse_gelu_into_matmul: MatMul(col_bias) -> FusedElemwise GELU tail."""
import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

M, K, N = 5, 32, 16
TANH_OPS = [3, 5, 0, 0, 3, 6, 0, 5, 3, 5, 100, 6, 1, 6, 0, 5,
            3, 5, 101, 6, 10, 6, 5, 0, 1, 5, 102, 6, 3, 6, 0, 5,
            3, 0, 103, 6]
TANH_SCALARS = [0.044708251953125, 0.7978515625, 1.0, 0.5]
ERF_OPS = [4, 4, 0, 100, 13, 5, 4, 0, 1, 4, 5, 101, 3, 5, 0, 4,
           3, 0, 5, 102]
ERF_SCALARS = [1.4140625, 1.0, 0.5]


def td(name, dims, dtype=TensorProto.FLOAT16):
    return {"name": name, "shape": list(dims), "dtype": dtype}


def build(kind="tanh", *, with_col_bias=True, w_dtype=TensorProto.FLOAT16,
          act_dtype=TensorProto.FLOAT16, n=N, fe_consumers=0,
          matmul_input=None, scalar_override=None):
    m = DAGBasedModel()
    W = (np.ones((K, n), dtype=np.float32) * 0.25).astype(np.float16)
    m.initializers["W"] = numpy_helper.from_array(
        W.astype(np.float16), "W")
    m.initializers["bias"] = numpy_helper.from_array(
        np.linspace(-1.0, 1.0, n, dtype=np.float32), "bias")
    if kind == "tanh":
        ops, sc = TANH_OPS, list(TANH_SCALARS)
    else:
        ops, sc = ERF_OPS, list(ERF_SCALARS)
    if scalar_override is not None:
        sc = scalar_override
    consts = {}
    for i, v in enumerate(sc):
        name = f"c{i}"
        m.initializers[name] = numpy_helper.from_array(
            np.array(v, dtype=np.float16), name)
        consts[name] = v
    attrs = {"transB": [1]} if False else {}
    if with_col_bias:
        attrs["col_bias"] = [1]
    mm_in = matmul_input or [td("A", [M, K], act_dtype),
                             {"name": "W", "shape": [n, K] if False else [K, n],
                              "dtype": w_dtype}]
    if with_col_bias:
        mm_in = list(mm_in) + [{"name": "bias", "shape": [n],
                                "dtype": TensorProto.FLOAT}]
    m.nodes["mm"] = Node("MatMul", "mm", attrs, mm_in,
                         [td("mm_out", [M, n], act_dtype)])
    fe_inputs = [td("mm_out", [M, n], act_dtype)]
    # Register order: leaf reg 0 is the MatMul output, then the scalar
    # leaves (the fuser appends each to the scalars block in input order).
    fe_inputs += [{"name": c, "shape": [], "dtype": TensorProto.FLOAT16}
                  for c in consts]
    m.nodes["fe"] = Node(
        "FusedElemwise", "fe",
        {"ops": ops, "scalars": sc, "input_shapes": [],
         "out_shape": [M, n], "rank": 2},
        fe_inputs, [td("out", [M, n], act_dtype)])
    for k in range(fe_consumers):
        m.nodes[f"reader{k}"] = Node(
            "Identity", f"reader{k}", {},
            [td("out", [M, n], act_dtype)],
            [td(f"out{k}", [M, n], act_dtype)])
    return m


def fold(m):
    matches = FusionOptimizer.match_gelu_into_matmul(m)
    assert len(matches) == 1
    assert FusionOptimizer.fold_gelu_into_matmul(m, matches[0])
    return m


@pytest.mark.parametrize("kind,sc", [("tanh", TANH_SCALARS),
                                     ("erf", ERF_SCALARS)])
def test_gelu_program_folds_into_the_col_bias_matmul(kind, sc):
    m = fold(build(kind))
    nodes = list(m.nodes.values())
    assert [n.op_type for n in nodes] == ["MatMul"]
    mm = nodes[0]
    assert mm.attributes.get("col_bias") == [1]
    assert mm.attributes.get("gelu") == [1 if kind == "tanh" else 2]
    assert "fe" not in m.nodes
    assert [o["name"] for o in mm.outputs] == ["out"]
    if kind == "tanh":
        assert abs(float(mm.attributes["gelu_c0"]) - 0.7978515625) < 1e-9
        assert abs(float(mm.attributes["gelu_c1"]) - 0.044708251953125) < 1e-9
    else:
        assert abs(float(mm.attributes["gelu_c0"]) - 1.4140625) < 1e-9
        assert "gelu_c1" not in mm.attributes


def test_a_graph_output_fe_is_not_folded():
    m = build("tanh")
    m.outputs = [td("out", [M, N])]
    assert not FusionOptimizer.match_gelu_into_matmul(m)


def test_matmul_without_col_bias_is_declined():
    m = build("tanh", with_col_bias=False)
    assert not FusionOptimizer.match_gelu_into_matmul(m)


def test_an_n_not_a_multiple_of_eight_is_declined():
    m = build("tanh", n=12)
    assert not FusionOptimizer.match_gelu_into_matmul(m)


def test_a_non_gelu_program_is_declined():
    # tanh GELU with a wrong final scale (0.25, not 0.5) is not GELU.
    m = build("tanh", scalar_override=[0.044708251953125, 0.7978515625, 1.0,
                                       0.25])
    assert not FusionOptimizer.match_gelu_into_matmul(m)


def test_a_bf16_activation_matches():
    m = build("erf", act_dtype=TensorProto.BFLOAT16,
              w_dtype=TensorProto.BFLOAT16)
    m = fold(m)
    assert list(m.nodes.values())[0].attributes.get("gelu") == [2]
