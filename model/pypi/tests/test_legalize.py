"""The legalize step: standard-ONNX spellings -> ops the runtime has kernels for.

validate_supported_ops is a hard gate (an op the runtime cannot run fails the
conversion, because a silently skipped node is a wrong answer with a green
test). That gate is right, and it is also why every missing op used to be a
cliff: the MiniMax-H3 audio VAE decoder -- Conv/ConvTranspose/Pad/Reduce/Sin
all covered -- was refused over two spellings that rewrite exactly.

The property these tests defend is "bit-exact": a rewrite that changes what the
graph computes would be a wrong answer that got past the gate instead of being
caught by it.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop import legalize
from onnx2vkop.dag import DAGBasedModel, Node

F, F16, I64 = TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.INT64


def t(name, shape, dtype=F):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def model(nodes, initializers=None):
    m = DAGBasedModel()
    for n in nodes:
        m.nodes[n.name] = n
    m.inputs = []
    m.outputs = []
    for name, arr in (initializers or {}).items():
        m.initializers[name] = numpy_helper.from_array(arr, name)
    return m


def test_cast_like_becomes_cast_with_the_like_tensor_type():
    """CastLike(x, like) is Cast(x, to=<like's declared type>): the type is a
    conversion-time constant, so the rewrite adds no rounding."""
    m = model([
        Node("CastLike", "cl", {}, [t("x", [2, 4]), t("like", [1], F16)],
             [t("y", [2, 4], F16)]),
    ])
    assert legalize.apply(m, verbose=False) == 1
    node = m.nodes["cl"]
    assert node.op_type == "Cast"
    assert node.attributes == {"to": F16}
    # The second (type-only) operand is gone; an input left behind would be a
    # dangling edge the runtime binds as a tensor.
    assert [i["name"] for i in node.inputs] == ["x"]
    assert [o["name"] for o in node.outputs] == ["y"]


def test_cast_like_targets_are_resolved_even_for_an_untyped_graph_input():
    """The type may only be declared on a graph input (fp16_graph reads the
    same two places for the same reason: the name is what the proto carries
    there, not the int)."""
    m = model([
        Node("CastLike", "cl", {}, [t("x", [2, 4]), {"name": "like"}],
             [t("y", [2, 4], F16)]),
    ])
    m.inputs = [{"name": "like", "shape": [1], "dtype": "float16"}]
    legalize.apply(m, verbose=False)
    assert m.nodes["cl"].attributes == {"to": F16}


def test_cast_like_with_an_unknown_target_is_left_alone():
    """No declared type anywhere: inventing one would re-type the graph, so
    the gate still reports the node."""
    m = model([
        Node("CastLike", "cl", {}, [t("x", [2, 4]), {"name": "mystery"}],
             [t("y", [2, 4], F16)]),
    ])
    assert legalize.apply(m, verbose=False) == 0
    assert m.nodes["cl"].op_type == "CastLike"


def test_reciprocal_becomes_div_one():
    m = model([
        Node("Reciprocal", "rc", {}, [t("x", [2, 4])], [t("y", [2, 4])]),
    ])
    assert legalize.apply(m, verbose=False) == 1
    node = m.nodes["rc"]
    assert node.op_type == "Div"
    one_name = node.inputs[0]["name"]
    # Div has no mixed-width form: the constant must carry the operand's own
    # declared width, or the kernel reads both operands at the wrong stride.
    assert m.initializers[one_name].data_type == F
    assert float(numpy_helper.to_array(m.initializers[one_name])) == 1.0
    # Output tensor identity is preserved, so no consumer moves.
    assert [o["name"] for o in node.outputs] == ["y"]


def test_reciprocal_of_an_fp16_tensor_gets_an_fp16_one():
    m = model([
        Node("Reciprocal", "rc", {}, [t("x", [2, 4], F16)],
             [t("y", [2, 4], F16)]),
    ])
    legalize.apply(m, verbose=False)
    one = m.initializers[m.nodes["rc"].inputs[0]["name"]]
    assert one.data_type == F16
    assert m.nodes["rc"].inputs[0]["dtype"] == F16


def test_reciprocal_of_an_undeclared_width_is_left_alone():
    """bf16 has no numpy dtype for the constant, and an unknown width has no
    width at all. Both stay for the gate rather than guessing."""
    m = model([
        Node("Reciprocal", "rc", {}, [t("x", [2, 4], 16)], [t("y", [2, 4], 16)]),
    ])
    assert legalize.apply(m, verbose=False) == 0
    assert m.nodes["rc"].op_type == "Reciprocal"


def test_legalize_is_idempotent():
    m = model([
        Node("CastLike", "cl", {}, [t("x", [2, 4]), t("like", [1], F16)],
             [t("y", [2, 4], F16)]),
        Node("Reciprocal", "rc", {}, [t("y", [2, 4], F16)], [t("z", [2, 4], F16)]),
    ])
    assert legalize.apply(m, verbose=False) == 2
    assert legalize.apply(m, verbose=False) == 0
