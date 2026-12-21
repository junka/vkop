"""fuse_conv_activation: the pointwise activation epilogue table.

Pins the activator set per base op (Conv/ConvTranspose/Gemm take Swish/SiLU/Relu6;
BatchNormalization/Add take Relu6 only, and SiLU is spelled Swish in the
attribute) and that a ConvTranspose carrying an epilogue (Snake) or a base node
with an existing activation is never overwritten.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer as Opt

F32 = TensorProto.FLOAT


def t(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def _model(base_op="Conv", act_op="Relu", base_attrs=None, shape=None,
           act_attrs=None):
    m = DAGBasedModel()
    if base_op == "Conv":
        shape = shape or [1, 2, 4]
        w_shape = [3, 2, 3]
        out = [1, 3, 6]
        ins = [t("x", shape), t("w", w_shape)]
        attrs = {"strides": [1], "pads": [0, 0], "group": 1}
    elif base_op == "ConvTranspose":
        shape = shape or [1, 2, 4]
        w_shape = [2, 3, 3]
        out = [1, 3, 6]
        ins = [t("x", shape), t("w", w_shape)]
        attrs = {"strides": [1], "pads": [0, 0], "group": 1}
    elif base_op == "Gemm":
        shape = shape or [2, 4]
        w_shape = [4, 3]
        out = [2, 3]
        ins = [t("x", shape), t("w", w_shape)]
        attrs = {"transB": 1}
    else:
        # Add / BatchNormalization: same rank-3 shape, the pass keys on
        # op_type only.
        shape = shape or [1, 3, 6]
        w_shape = [3, 2, 3]
        out = [1, 3, 6]
        ins = [t("x", shape), t("w", w_shape)]
        attrs = {}
    if base_attrs:
        attrs.update(base_attrs)
    m.initializers["w"] = numpy_helper.from_array(
        np.zeros(w_shape, dtype=np.float32), "w")
    m.nodes["base"] = Node(base_op, "base", attrs, ins, [t("base_out", out)])
    act_inputs = [t("base_out", out)]
    if act_op == "Relu6":
        # Relu6 is exported as Clip(min=0, max=6) or a Relu6 node; the pass
        # matches the op type by name, so pin the node spelling here.
        pass
    m.nodes["act"] = Node(act_op, "act", dict(act_attrs or {}),
                          act_inputs, [t("y", out)])
    m.inputs = [t("x", shape)]
    m.outputs = [t("y", out)]
    m.build_dependencies()
    return m


def test_swish_and_silu_and_relu6_fold_into_conv():
    for act, want in (("Swish", "Swish"), ("SiLU", "Swish"),
                      ("Relu6", "Relu6")):
        m = _model("Conv", act)
        ms = Opt.match_conv_activation(m)
        assert len(ms) == 1, act
        assert Opt.fold_conv_activation(m, ms[0])
        assert "act" not in m.nodes
        assert m.nodes["base"].attributes["activation"] == want
        assert m.nodes["base"].outputs[0]["name"] == "y"


def test_swish_folds_into_convtranspose():
    m = _model("ConvTranspose", "SiLU")
    ms = Opt.match_conv_activation(m)
    assert len(ms) == 1
    assert Opt.fold_conv_activation(m, ms[0])
    assert m.nodes["base"].attributes["activation"] == "Swish"
    assert m.nodes["base"].outputs[0]["name"] == "y"


def test_relu6_folds_into_gemm_batchnorm_and_add():
    for op in ("Gemm", "Add", "BatchNormalization"):
        m = _model(op, "Relu6")
        ms = Opt.match_conv_activation(m)
        assert len(ms) == 1, op
        assert Opt.fold_conv_activation(m, ms[0])
        assert m.nodes["base"].attributes["activation"] == "Relu6"


def test_add_and_batchnorm_do_not_take_swish():
    # Swish is only in Conv/ConvTranspose/Gemm's map: the Add and BatchNorm
    # parsers have no "Swish" spelling (binary GateSigmoid is a different
    # fused form, and the buffer binary parser rejects it).
    for op in ("Add", "BatchNormalization"):
        m = _model(op, "Swish")
        m.nodes["base"].op_type = op
        assert Opt.match_conv_activation(m) == []


def test_existing_activation_is_not_overwritten():
    for act in ("Snake", "Relu"):
        m = _model("ConvTranspose", "Relu6")
        m.nodes["base"].attributes["activation"] = act
        assert Opt.match_conv_activation(m) == []
        # Even a match constructed by hand must refuse in the fold.
        m2 = _model("ConvTranspose", "Relu6")
        ms = Opt.match_conv_activation(m2)
        assert len(ms) == 1
        m2.nodes["base"].attributes["activation"] = "Snake"
        assert not Opt.fold_conv_activation(m2, ms[0])


def test_activation_must_be_single_consumer_and_single_input():
    m = _model("Conv", "Relu6")
    # A second reader of the base output blocks the fold.
    m.nodes["other"] = Node("Relu", "other", {}, [t("base_out", [1, 3, 6])],
                            [t("other_out", [1, 3, 6])])
    m.outputs.append(t("other_out", [1, 3, 6]))
    m.build_dependencies()
    assert Opt.match_conv_activation(m) == []
