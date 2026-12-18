"""ConvTranspose -> FusedElemwise(Snake) folded into the ConvTranspose epilogue.

The audio VAE decoder has 127 `ConvTranspose -> x + sin(alpha*x)^2 * ib`
sites (BigVGAN Snake). Once fuse_elemwise_chain has collapsed the chain into
one FusedElemwise, the fold moves the parameters into a [2, OC] initializer
and sets activation="Snake". These tests pin the match conditions and the
fold's output shape; the kernel itself is in tests/ConvTransposeTest.cpp and
the ORT lowering in test_ort_lower.py.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer as Opt

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16

# The exact 5-word program the audio VAE's chain produces:
#   mul r4 = r0(alpha) * r1(x)
#   sin r5 = r4
#   pow r4 = r5 ^ s0(2.0)
#   mul r5 = r3(ib) * r4
#   add r0 = r1(x) + r5
SNAKE_OPS = [3, 4, 0, 1, 24, 5, 4, 0, 5, 4, 5, 100, 3, 5, 3, 4, 1, 0, 1, 5]


def t(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def _model(with_bias=False, scalar=2.0, ops=None, oc=8, alpha_shape=None,
           ib_shape=None, alpha_dtype=np.float32, ib_dtype=np.float32,
           fe_is_output=True, ct_out_shared=False, activation=None,
           graph_input=True, ct_output_is_graph=False):
    m = DAGBasedModel()
    w_shape = [oc, 1, 12] if oc == 8 else [oc, 1, 4]
    in_shape = [1, oc, 6]
    out_shape = [1, oc, 12]
    m.initializers["W"] = numpy_helper.from_array(
        np.zeros(w_shape, dtype=np.float32), "W")
    if alpha_shape is None:
        alpha_shape = [1, oc, 1]
    if ib_shape is None:
        ib_shape = [1, oc, 1]
    m.initializers["alpha"] = numpy_helper.from_array(
        np.arange(oc, dtype=alpha_dtype), "alpha")
    m.initializers["ib"] = numpy_helper.from_array(
        np.arange(oc, dtype=ib_dtype) + 1.0, "ib")
    m.initializers["two"] = numpy_helper.from_array(
        np.array(scalar, dtype=np.float32), "two")
    ct_attrs = {"group": oc, "strides": [2], "pads": [5, 5],
                "pad_mode": 1, "out_crop": [15, 15]}
    if activation is not None:
        ct_attrs["activation"] = activation
    ct_inputs = [t("x", in_shape), t("W", w_shape)]
    if with_bias:
        m.initializers["b"] = numpy_helper.from_array(
            np.zeros(oc, dtype=np.float32), "b")
        ct_inputs.append(t("b", [oc]))
    ct_dtype = F16 if alpha_dtype == np.float16 else F32
    ct_inputs = [dict(i, dtype=ct_dtype) for i in ct_inputs]
    m.nodes["ct"] = Node("ConvTranspose", "ct", ct_attrs, ct_inputs,
                         [t("ct_out", out_shape, ct_dtype)])
    fe_inputs = [
        {"name": "alpha", "shape": alpha_shape, "dtype": ct_dtype},
        {"name": "ct_out", "shape": out_shape, "dtype": ct_dtype},
        {"name": "two", "shape": [], "dtype": F32},
        {"name": "ib", "shape": ib_shape, "dtype": ct_dtype},
    ]
    m.nodes["fe"] = Node(
        "FusedElemwise", "fe",
        {"ops": list(ops if ops is not None else SNAKE_OPS),
         "scalars": [scalar],
         "input_shapes": alpha_shape + out_shape + [] + ib_shape,
         "out_shape": out_shape, "rank": 3},
        fe_inputs, [t("snake_out", out_shape, F32)])
    if ct_out_shared:
        m.nodes["other"] = Node("Relu", "other", {},
                                [t("ct_out", out_shape, ct_dtype)],
                                [t("other_out", out_shape, ct_dtype)])
    m.inputs = [t("x", in_shape, ct_dtype)] if graph_input else []
    m.outputs = [t("snake_out", out_shape, F32)]
    if ct_output_is_graph:
        m.outputs.append(t("ct_out", out_shape, ct_dtype))
    if ct_out_shared:
        m.outputs.append(t("other_out", out_shape, ct_dtype))
    m.build_dependencies()
    return m


def test_exact_vae_snake_folds_into_convtranspose():
    m = _model()
    matches = Opt.match_convtranspose_snake(m)
    assert len(matches) == 1
    assert Opt.fold_convtranspose_snake(m, matches[0])
    assert "fe" not in m.nodes
    ct = m.nodes["ct"]
    assert ct.attributes["activation"] == "Snake"
    assert [o["name"] for o in ct.outputs] == ["snake_out"]
    # Inputs: x, W, placeholder bias (empty name), [2, OC] table.
    assert len(ct.inputs) == 4
    assert ct.inputs[2]["name"] == "" and ct.inputs[2]["shape"] == []
    p = ct.inputs[3]
    assert p["name"] == "ct_snake_params"
    assert p["shape"] == [2, 8]
    assert p["dtype"] == F32
    arr = numpy_helper.to_array(m.initializers[p["name"]])
    assert arr.shape == (2, 8)
    np.testing.assert_array_equal(arr[0], np.arange(8, dtype=np.float32))
    np.testing.assert_array_equal(arr[1], np.arange(8, dtype=np.float32) + 1.0)
    # Old per-chain constants are dead and pruned from the initializer dict.
    assert "alpha" not in m.initializers
    assert "ib" not in m.initializers
    assert "two" not in m.initializers


def test_bias_is_kept_at_input_two():
    m = _model(with_bias=True)
    matches = Opt.match_convtranspose_snake(m)
    assert len(matches) == 1
    assert Opt.fold_convtranspose_snake(m, matches[0])
    ct = m.nodes["ct"]
    assert [i["name"] for i in ct.inputs[:3]] == ["x", "W", "b"]
    assert ct.inputs[3]["name"] == "ct_snake_params"


def test_broadcast_shapes_accepted():
    for a_shape, b_shape in (([8], [8]), ([1, 8], [8, 1]), ([1, 8, 1], [8])):
        m = _model(alpha_shape=a_shape, ib_shape=b_shape)
        matches = Opt.match_convtranspose_snake(m)
        assert len(matches) == 1, (a_shape, b_shape)
        assert Opt.fold_convtranspose_snake(m, matches[0])
        arr = numpy_helper.to_array(
            m.initializers["ct_snake_params"])
        assert arr.shape == (2, 8)


def test_fp16_tables_stay_fp16():
    m = _model(alpha_dtype=np.float16, ib_dtype=np.float16)
    matches = Opt.match_convtranspose_snake(m)
    assert len(matches) == 1
    assert Opt.fold_convtranspose_snake(m, matches[0])
    p = m.nodes["ct"].inputs[3]
    assert p["dtype"] == F16
    assert m.initializers[p["name"]].data_type == F16


def test_wrong_exponent_declined():
    m = _model(scalar=3.0)
    m.nodes["fe"].attributes["scalars"] = [3.0]
    assert Opt.match_convtranspose_snake(m) == []


def test_wrong_opcode_sequence_declined():
    ops = list(SNAKE_OPS)
    ops[4] = 25  # Sin -> Cos
    assert Opt.match_convtranspose_snake(_model(ops=ops)) == []


def test_channel_count_mismatch_declined():
    m = _model(alpha_shape=[1, 4, 1])
    m.initializers["alpha"] = numpy_helper.from_array(
        np.arange(4, dtype=np.float32), "alpha")
    assert Opt.match_convtranspose_snake(m) == []


def test_existing_activation_declined():
    assert Opt.match_convtranspose_snake(
        _model(activation="Snake")) == []
    assert Opt.match_convtranspose_snake(
        _model(activation="Relu")) == []


def test_shared_convtranspose_output_declined():
    assert Opt.match_convtranspose_snake(
        _model(ct_out_shared=True)) == []


def test_convtranspose_output_as_graph_output_declined():
    assert Opt.match_convtranspose_snake(
        _model(ct_output_is_graph=True)) == []


def test_non_constant_alpha_declined():
    m = _model()
    # Replace alpha initializer with a graph input (non-constant).
    del m.initializers["alpha"]
    m.inputs.append(t("alpha", [1, 8, 1]))
    assert Opt.match_convtranspose_snake(m) == []


def test_scalar_mul_does_not_fold_over_snake_activation():
    """A scalar Mul after an activation-fused ConvTranspose must not be scaled
    into the weight: Snake is nonlinear, so the output is not linear in x."""
    m = _model()
    matches = Opt.match_convtranspose_snake(m)
    assert Opt.fold_convtranspose_snake(m, matches[0])
    m.initializers["s"] = numpy_helper.from_array(
        np.array(2.0, dtype=np.float32), "s")
    m.nodes["mul"] = Node("Mul", "mul", {},
                          [t("snake_out", [1, 8, 12]),
                           t("s", [], F32)],
                          [t("y", [1, 8, 12])])
    m.outputs = [t("y", [1, 8, 12])]
    m.build_dependencies()
    assert Opt.match_conv_scalar_mul(m) == []
