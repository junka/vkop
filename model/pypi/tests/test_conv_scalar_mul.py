"""Conv/ConvTranspose * scalar -> scale the weights (fold_conv_scalar_mul).

The diffusion VAE decoders stabilise each ConvTranspose output with a constant
power-of-two Mul (the audio VAE: 127 `Mul(conv, 2.0)`). For a power of two the
scaling is an exponent change, so moving it into the weight (and bias) is
bit-exact for every finite value that neither overflows nor flushes.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer as Opt


def t(name, shape, dtype=TensorProto.FLOAT):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def _model(scalar=2.0, with_bias=False, weight=None, dtype=np.float32):
    m = DAGBasedModel()
    if weight is None:
        weight = np.arange(24, dtype=dtype).reshape(4, 6)
    m.initializers["W"] = numpy_helper.from_array(weight, "W")
    m.initializers["s"] = numpy_helper.from_array(
        np.array(scalar, dtype=dtype), "s")
    ins = [t("x", [1, 6, 8]), t("W", list(weight.shape))]
    if with_bias:
        m.initializers["b"] = numpy_helper.from_array(
            np.arange(4, dtype=dtype), "b")
        ins.append(t("b", [4]))
    m.nodes["ct"] = Node("ConvTranspose", "ct", {"pads": [0, 0]},
                         ins, [t("ct_out", [1, 4, 16])])
    m.nodes["mul"] = Node("Mul", "mul", {},
                          [t("ct_out", [1, 4, 16]), t("s", [])],
                          [t("out", [1, 4, 16])])
    m.inputs = [t("x", [1, 6, 8])]
    m.outputs = [t("out", [1, 4, 16])]
    m.build_dependencies()
    return m


def test_power_of_two_scalar_scales_weight_bit_exact():
    m = _model(2.0)
    w0 = numpy_helper.to_array(m.initializers["W"])
    match = Opt.match_conv_scalar_mul(m)
    assert len(match) == 1
    assert Opt.fold_conv_scalar_mul(m, match[0])
    assert "mul" not in m.nodes and "ct" in m.nodes
    assert m.nodes["ct"].outputs[0]["name"] == "out"
    w1 = numpy_helper.to_array(m.initializers["W"])
    assert np.array_equal(w1, (w0 * np.float32(2.0)))


def test_bias_is_scaled_too():
    m = _model(0.5, with_bias=True)
    b0 = numpy_helper.to_array(m.initializers["b"])
    match = Opt.match_conv_scalar_mul(m)
    assert len(match) == 1
    assert Opt.fold_conv_scalar_mul(m, match[0])
    b1 = numpy_helper.to_array(m.initializers["b"])
    assert np.array_equal(b1, (b0 * np.float32(0.5)))


def test_non_power_of_two_scalar_is_refused():
    m = _model(3.0)
    assert Opt.match_conv_scalar_mul(m) == []


def test_overflowing_scale_is_refused():
    w = np.full((4, 6), 3e38, dtype=np.float32)
    m = _model(2.0, weight=w)
    match = Opt.match_conv_scalar_mul(m)
    assert len(match) == 1
    assert not Opt.fold_conv_scalar_mul(m, match[0])
    assert "mul" in m.nodes


def test_shared_weight_is_refused():
    m = _model(2.0)
    # second consumer of W
    m.nodes["mm"] = Node("MatMul", "mm", {},
                         [t("x", [1, 6]), t("W", [4, 6])],
                         [t("y", [1, 4])])
    m.outputs.append(t("y", [1, 4]))
    m.build_dependencies()
    assert Opt.match_conv_scalar_mul(m) == []
