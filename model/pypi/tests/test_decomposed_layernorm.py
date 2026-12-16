"""Decomposed LayerNorm: the opset<17 / tf2onnx spelling fuses.

BERT / T5 / Whisper exports write LayerNorm out as primitives:

    mean = ReduceMean(x, -1, keepdims=1)
    sub  = Sub(x, mean)
    var  = ReduceMean(sub*sub, -1, keepdims=1)
    y    = Mul(Div(sub, Sqrt(var + eps)), w) + b

`fuse_skip_layernorm` and `fuse_layernorm_scale` only match a real
LayerNormalization node, so before `fuse_decomposed_layernorm` none of this
fused: measured on a synthetic tf2onnx-style block the 56 passes left
`FusedElemwise / Reduce / Reduce / Sub / Mul` — three dispatches and two full
reductions where one LayerNorm kernel (which computes mean and var in one
reduction pass) does the job.

The spelling has variants and each is covered here: Sub(x, mean) and
Sub(mean, x), Mul(s,s) and Pow(s,2), Div(s,std) and Mul(s,1/std), the
optional affine, and fp32-promotion Casts at either end.
"""
import numpy as np
import pytest
from onnx import numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

C = 8


def td(name, shape, dtype=1):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def const(m, name, value):
    m.initializers[name] = numpy_helper.from_array(
        np.array(value, dtype=np.float32), name)
    return {"name": name, "shape": [1], "dtype": 1}


def build(nodes, inputs, outputs, inits=()):
    m = DAGBasedModel()
    for n in nodes:
        m.nodes[n.name] = n
    m.inputs = inputs
    m.outputs = outputs
    for name, value in inits:
        const(m, name, value)
    m.build_dependencies()
    return m


def ln_chain(sub_reversed=False, square="mul", normalize="div",
             weight="W", bias="B", eps_name="eps", head_cast=False,
             tail_cast=False, keep_weight=True, keep_bias=True):
    """The decomposed chain over x [2, 4, C]. Returns (nodes, out_td, x_td)."""
    x_td = td("x", [2, 4, C], dtype=10)
    cur = x_td
    nodes = []
    if head_cast:
        x32 = td("x32", [2, 4, C], dtype=1)
        nodes.append(Node("Cast", "cast_in", {"to": 1}, [x_td], [x32]))
        cur = x32

    # Every intermediate carries the activation width, which is what an export
    # that ran the norm in fp32 declares. Without a head cast that is x's own
    # width (fp16 here).
    dt = cur["dtype"]

    def t(name, shape):
        return td(name, shape, dtype=dt)

    mean = t("mean", [2, 4, 1])
    nodes.append(Node("ReduceMean", "rm1", {"axes": [-1], "keepdims": 1},
                      [cur], [mean]))
    sub = t("sub", [2, 4, C])
    if sub_reversed:
        nodes.append(Node("Sub", "sub", {}, [mean, cur], [sub]))
    else:
        nodes.append(Node("Sub", "sub", {}, [cur, mean], [sub]))

    sq = t("sq", [2, 4, C])
    if square == "mul":
        nodes.append(Node("Mul", "sq", {}, [sub, sub], [sq]))
    else:
        two = td("two", [1], dtype=dt)
        nodes.append(Node("Pow", "sq", {}, [sub, two], [sq]))

    var = t("var", [2, 4, 1])
    nodes.append(Node("ReduceMean", "rm2", {"axes": [-1], "keepdims": 1},
                      [sq], [var]))

    eps = td(eps_name, [1], dtype=dt)
    vpe = t("vpe", [2, 4, 1])
    nodes.append(Node("Add", "add_eps", {}, [var, eps], [vpe]))
    std = t("std", [2, 4, 1])
    nodes.append(Node("Sqrt", "sqrt", {}, [vpe], [std]))

    if normalize == "recip":
        rec = t("rec", [2, 4, 1])
        nodes.append(Node("Reciprocal", "recip", {}, [std], [rec]))
        norm = t("norm", [2, 4, C])
        nodes.append(Node("Mul", "norm", {}, [sub, rec], [norm]))
    else:
        norm = t("norm", [2, 4, C])
        nodes.append(Node("Div", "norm", {}, [sub, std], [norm]))

    cur = norm
    if tail_cast:
        nout = td("n16", [2, 4, C], dtype=10)
        nodes.append(Node("Cast", "cast_down", {"to": 10}, [cur], [nout]))
        cur = nout

    out = td("out", [2, 4, C], dtype=cur["dtype"])
    if keep_weight:
        w = td("W", [C], dtype=cur["dtype"])
        m1 = td("m1", [2, 4, C], dtype=cur["dtype"])
        nodes.append(Node("Mul", "aff_w", {}, [cur, w], [m1]))
        cur = m1
    if keep_bias:
        b = td("B", [C], dtype=cur["dtype"])
        nodes.append(Node("Add", "aff_b", {}, [cur, b], [out]))
        cur = out
    if not keep_weight and not keep_bias:
        raise ValueError("an affine-less chain is not a LayerNorm here")
    out["dtype"] = cur["dtype"]
    inits = [(eps_name, 1e-5), ("W", np.linspace(0.5, 1.5, C)),
             ("B", np.linspace(-0.2, 0.2, C)), ("two", 2.0)]
    return nodes, cur, x_td, inits


def fuse(**kw):
    nodes, out, x_td, inits = ln_chain(**kw)
    inputs = [x_td, td("W", [C], dtype=out["dtype"]),
              td("B", [C], dtype=out["dtype"])]
    m = build(nodes, inputs, [out], inits)
    opt = FusionOptimizer.create_default_optimizer(max_rounds=5)
    opt.optimize(m, verbose=False)
    return m


def only_ln(m):
    types = [n.op_type for n in m.nodes.values()]
    assert types == ["LayerNormalization"], types
    return next(iter(m.nodes.values()))


def test_the_canonical_tf2onnx_spelling_fuses():
    ln = only_ln(fuse())
    assert [t["name"] for t in ln.inputs] == ["x", "W", "B"]
    assert ln.outputs[0]["name"] == "out"
    assert ln.attributes["epsilon"] == pytest.approx(1e-5)
    assert ln.attributes["axis"] == -1


@pytest.mark.parametrize("kw", [
    {"square": "pow"},
    {"normalize": "recip"},
    {"keep_bias": False},
    {"tail_cast": True},
])
def test_every_spelling_variant_fuses(kw):
    ln = only_ln(fuse(**kw))
    assert ln.inputs[0]["name"] == "x"


def test_a_head_promotion_cast_is_kept():
    """Cast(f16 -> f32) -> LayerNorm stays, and the LayerNorm reads the widened
    tensor: the kernel binds x, weight and bias through one dtype switch, so the
    affine must be at x's width, which the bucket framing above already is.
    Dropping the widening would demand fp16 weights the export does not have.
    It is one dispatch for the whole block, and the fp16-domain pass owns that
    decision anyway."""
    m = fuse(head_cast=True)
    types = sorted(n.op_type for n in m.nodes.values())
    assert types == ["Cast", "LayerNormalization"], types
    ln = next(n for n in m.nodes.values() if n.op_type == "LayerNormalization")
    assert ln.inputs[0]["name"] == "x32"


def test_a_missing_affine_gets_ones_and_zeros():
    """weight-only and bias-only chains are still a LayerNorm; the missing
    side becomes the identity constant."""
    ln = only_ln(fuse(keep_bias=False))
    assert ln.inputs[1]["name"] == "W"
    assert ln.inputs[2]["name"].startswith("layernorm_zeros_")

    ln = only_ln(fuse(keep_weight=False))
    assert ln.inputs[1]["name"].startswith("layernorm_ones_")
    assert ln.inputs[2]["name"] == "B"


def test_sub_mean_minus_x_negates_the_weight():
    """Sub(mean, x) is -(x-mean)/std, so the folded weight must be -w."""
    ln = only_ln(fuse(sub_reversed=True))
    assert ln.inputs[1]["name"] != "W"      # the negated copy, not the original


def test_a_shared_centred_tensor_is_still_fused_but_a_third_reader_blocks_it():
    """`sub` has two readers by construction (the square and the normalise).
    A THIRD reader means deleting `sub` strands it, so that chain must not
    fuse."""
    nodes, out, x_td, inits = ln_chain()
    extra = td("extra", [2, 4, C])
    nodes.append(Node("Neg", "neg_extra", {}, [td("sub", [2, 4, C])], [extra]))
    m = build(nodes, [x_td, td("W", [C]), td("B", [C])], [out, extra], inits)
    assert FusionOptimizer.match_decomposed_layernorm(m) == []
    FusionOptimizer.create_default_optimizer(max_rounds=5).optimize(
        m, verbose=False)
    assert not any(n.op_type == "LayerNormalization" for n in m.nodes.values())


def test_a_different_variance_reduction_axis_is_not_fused():
    """Mean over -1 but variance over -2 would not be a LayerNorm."""
    nodes, out, x_td, inits = ln_chain()
    for n in nodes:
        if n.name == "rm2":
            n.attributes["axes"] = [-2]
    m = build(nodes, [x_td, td("W", [C]), td("B", [C])], [out], inits)
    assert FusionOptimizer.match_decomposed_layernorm(m) == []


def test_div_std_by_sub_is_not_fused():
    """Div(std, sub) is the reciprocal of the normalise step."""
    nodes, out, x_td, inits = ln_chain()
    for n in nodes:
        if n.name == "norm":
            n.inputs = [td("std", [2, 4, 1]), td("sub", [2, 4, C])]
    m = build(nodes, [x_td, td("W", [C]), td("B", [C])], [out], inits)
    assert FusionOptimizer.match_decomposed_layernorm(m) == []


def test_keepdims_zero_is_not_fused():
    """Without keepdims the mean broadcasts by outer product, not by trailing
    dim — a different graph."""
    nodes, out, x_td, inits = ln_chain()
    for n in nodes:
        if n.name == "rm1":
            n.attributes["keepdims"] = 0
    m = build(nodes, [x_td, td("W", [C]), td("B", [C])], [out], inits)
    assert FusionOptimizer.match_decomposed_layernorm(m) == []


def test_the_fused_node_is_a_runtime_op():
    from onnx2vkop.optimizer import RUNTIME_OPS
    only_ln(fuse())
    assert "LayerNormalization" in RUNTIME_OPS


def test_an_affine_at_a_different_width_than_x_is_not_fused():
    """ops/LayerNorm.hpp binds x, weight and bias through one dtype switch and
    throws if they disagree. A mismatch here (say an fp16 weight beside the
    fp32 tensor a promotion Cast produced) must decline rather than ship a node
    that fails at execute time."""
    nodes, out, x_td, inits = ln_chain(head_cast=True)
    # Rewrite the affine references to fp16 while the chain runs fp32.
    for n in nodes:
        if n.name in ("aff_w", "aff_b"):
            n.inputs = [dict(t, dtype=10) for t in n.inputs]
    m = build(nodes, [x_td, td("W", [C], dtype=10), td("B", [C], dtype=10)],
              [out], inits)
    assert FusionOptimizer.match_decomposed_layernorm(m) == []


def test_a_synthesized_affine_is_at_xs_width():
    """A missing weight/bias becomes an initializer at the activation's own
    width, not fp32, for the same reason."""
    m = fuse(keep_bias=False)
    ln = only_ln(m)
    arr = numpy_helper.to_array(m.initializers[ln.inputs[2]["name"]])
    assert arr.dtype == np.float16
    assert np.all(arr == 0)


def test_an_affine_less_chain_is_still_a_layernorm():
    """`(x - mean) / std` with no Mul/Add is LayerNorm(x, 1, 0). Both sides
    are synthesized, so it is still one kernel instead of two reductions."""
    # ln_chain deliberately rejects the affine-less case (it exists to build
    # the affine variants), so the chain is written out here.
    x = td("x", [2, 4, C], dtype=10)
    C_ = C

    def t(name, dims):
        return td(name, dims, dtype=10)

    mean, sub, sq, var = (t("mean", [2, 4, 1]), t("sub", [2, 4, C_]),
                          t("sq", [2, 4, C_]), t("var", [2, 4, 1]))
    vpe, std, norm = t("vpe", [2, 4, 1]), t("std", [2, 4, 1]), t("norm", [2, 4, C_])
    eps = td("eps", [1], dtype=10)
    ns = [
        Node("ReduceMean", "rm1", {"axes": [-1], "keepdims": 1}, [x], [mean]),
        Node("Sub", "sub", {}, [x, mean], [sub]),
        Node("Mul", "sq", {}, [sub, sub], [sq]),
        Node("ReduceMean", "rm2", {"axes": [-1], "keepdims": 1}, [sq], [var]),
        Node("Add", "add_eps", {}, [var, eps], [vpe]),
        Node("Sqrt", "sqrt", {}, [vpe], [std]),
        Node("Div", "norm", {}, [sub, std], [norm]),
    ]
    m = build(ns, [x], [norm], [("eps", 1e-5)])
    FusionOptimizer.create_default_optimizer(max_rounds=5).optimize(m,
                                                                   verbose=False)
    ln = only_ln(m)
    assert ln.inputs[1]["name"].startswith("layernorm_ones_")
    assert ln.inputs[2]["name"].startswith("layernorm_zeros_")
