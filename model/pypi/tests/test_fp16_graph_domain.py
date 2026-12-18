"""The FP16 domain pass (fp16_graph.py) is what makes -q fp16 an FP16 artifact.

The runtime takes an op's shader build from the dtype of the tensors it is
handed, so precision is a property of a whole node: one FP16 weight behind an
FP32 Conv walks a 384-byte table as a 768-byte operand, and one FP32 weight in
front of an FP16 MatMul does the same in the other direction. Flipping weights
alone can therefore never produce a smaller model that is also right, which is
what the per-weight guard in test_fp16_weight_dtype_guard.py defends and why
`-q fp16` on an fp32-exported convnet used to convert nothing at all.

The domain pass answers the graph-level question instead: which ops CAN follow
a declared dtype (core/runtime.cpp's `op_shader_fp16` case list, and an op with
no dual FP16 build cannot, because the `_fp16` lookup would resolve to the fp32
key), and, transitively, which tensors may therefore be halves. Everything
below is about that fixed point -- what it flips, what it refuses to flip, and
the one node type allowed to sit between the two widths.
"""
import contextlib
import io

import numpy
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.helper import make_tensor_value_info as vi

from onnx2vkop import numeric_audit
from onnx2vkop.converter import ModelConverter
from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.fp16_graph import GraphFp16
from onnx2vkop.optimizer import Quantizer

F, F16 = TensorProto.FLOAT, TensorProto.FLOAT16


def ref(name, dtype=F):
    """One ShapeRef, as the parser writes it: name + shape + elem_type int."""
    return {"name": name, "shape": [-1], "dtype": dtype}


def build(nodes, inputs=(), outputs=(), initializers=None):
    m = DAGBasedModel()
    for n in nodes:
        m.nodes[n.name] = n
    m.inputs = [{"name": name, "shape": [1, 3, 4, 4], "dtype": "float32"}
               for name in inputs]
    m.outputs = [{"name": name, "shape": [1, 10], "dtype": "float32"}
                for name in outputs]
    for name, arr in (initializers or {}).items():
        m.initializers[name] = numpy_helper.from_array(arr, name)
    return m


def node(op, name, ins, outs, **attrs):
    return Node(op, name, attrs, [ref(n) if isinstance(n, str) else n
                                 for n in ins],
                [ref(n) if isinstance(n, str) else n for n in outs])


def apply(m, backend="buffer"):
    with contextlib.redirect_stdout(io.StringIO()):
        return GraphFp16.apply(m, backend)


def dtype_of(m, name):
    """The elem_type the file will declare for a tensor, from any node entry."""
    for n in m.nodes.values():
        for e in list(n.inputs) + list(n.outputs):
            if e["name"] == name:
                return e.get("dtype")
    return None


# ------------------------------------------------------------------ flipping --


def test_a_conv_chain_flips_every_declaration_and_the_weight_bytes():
    x = node("Conv", "conv", ["x", "W"], ["c"])
    m = build([x], inputs=["x"], outputs=["c"],
              initializers={"W": numpy.ones((4, 4, 1, 1), dtype=numpy.float32)})
    summary = apply(m)

    assert not summary["refused"] and not summary["conflicts"]
    # All four places a dtype is spelled, rewritten by name.
    assert m.inputs[0]["dtype"] == "float16"
    assert m.outputs[0]["dtype"] == "float16"
    assert [e["dtype"] for e in x.inputs] == [F16, F16]
    assert x.outputs[0]["dtype"] == F16
    # And the payload matches the declaration: 16 halves, not 16 floats.
    assert m.initializers["W"].data_type == F16
    assert len(m.initializers["W"].raw_data) == 16 * 2
    assert summary["converted"] == 1
    assert summary["bytes_before"] == 64 and summary["bytes_after"] == 32


def test_the_domain_comes_from_the_op_list_not_from_a_whitelist_of_names():
    """MaxPool/GlobalAveragePool/Add/Relu/Softmax flip because the runtime
    dispatches them from the tensor dtype; the resnet18 op set is exactly
    these, which is why the model that used to convert nothing now does."""
    ops = ["Relu", "MaxPool", "GlobalAveragePool", "Add", "Softmax", "MatMul",
           "Transpose", "Concat", "Reshape", "Conv"]
    n = node(ops[0], "n0", ["a", "W"], ["b"])
    nodes = [n]
    for i, op in enumerate(ops[1:], start=1):
        nodes.append(node(op, f"n{i}", [f"b{i-1}"], [f"b{i}"]))
    m = build(nodes, inputs=["a"], outputs=[f"b{len(ops) - 1}"],
              initializers={"W": numpy.ones((2, 2), dtype=numpy.float32)})
    summary = apply(m)
    assert summary["blockers"] == {}
    assert summary["converted"] == 1
    assert all(dtype_of(m, f"b{i}") == F16 for i in range(len(ops)))


def test_the_weight_pass_after_it_stays_quiet():
    """The zero-conversion warning is about an artifact that stayed FP32.

    After the domain pass every weight already holds halves, so the per-weight
    pass converts nothing and must not claim the model is the FP32 one under a
    different name.
    """
    m = build([node("Conv", "conv", ["x", "W"], ["c"])], inputs=["x"],
              outputs=["c"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32)})
    apply(m)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        Quantizer.quantize_to_fp16_selective(m, "buffer")
    assert "[fp16] WARNING" not in out.getvalue()


def test_plan_computes_without_writing():
    m = build([node("Conv", "conv", ["x", "W"], ["c"])], inputs=["x"],
              outputs=["c"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32)})
    plan = GraphFp16.plan(m)
    assert plan["domain"] == {"x", "W", "c"}
    assert m.initializers["W"].data_type == F
    assert dtype_of(m, "c") == F


# ------------------------------------------------------------------ islands ---


def test_an_op_that_cannot_follow_the_dtype_keeps_its_whole_island_fp32():
    """Gemm is dispatched from --precision, not from the tensor, and has no
    dual FP16 buffer build. The tensor it shares with the Conv above it has to
    stay FP32, which drags the Conv with it -- an FP16 Conv writing halves that
    an FP32 Gemm then reads is the same garbage in the other direction."""
    conv = node("Conv", "conv", ["x", "W"], ["c"])
    gemm = node("Gemm", "head", ["c", "H"], ["y"])
    m = build([conv, gemm], inputs=["x"], outputs=["y"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32),
                            "H": numpy.ones((4, 4), dtype=numpy.float32)})
    summary = apply(m)

    assert summary["domain"] == set()
    assert "head" in summary["blockers"]
    # The Conv is not blocked by nature; it is blocked by what it touches.
    assert "conv" in summary["blockers"]
    assert summary["converted"] == 0
    assert m.initializers["W"].data_type == F
    assert m.inputs[0]["dtype"] == "float32"


def test_a_shared_weight_forces_every_node_that_reads_it_fp32():
    """The exclusion flags cannot be honored under -q fp16 for this reason."""
    mm = node("MatMul", "mm", [ref("a16", TensorProto.FLOAT16), "W"], ["o"])
    bn = node("BatchNormalization", "bn", ["x", "W"], ["b"])
    m = build([mm, bn], inputs=["x"], outputs=["o"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32)})
    m.inputs.append({"name": "a16", "shape": [1, 4], "dtype": "float16"})
    summary = apply(m)

    # W must stay wide for the BatchNorm and the MatMul already reads a FP16
    # activation: the node would mix the two widths, so nothing is rewritten.
    assert summary["refused"]
    assert summary["conflicts"] and "MatMul mm" in summary["conflicts"][0]
    assert m.initializers["W"].data_type == F


def test_a_cast_is_the_only_boundary_and_the_island_stops_at_it():
    """The fp32-domain chain an fp16 export wraps in Cast(to=1)...Cast(to=10).

    Everything before the first Cast and after the second is FP16; the ops
    inside the cast pair keep FP32. This is the shape the per-weight guard was
    written for, and the domain pass has to reproduce its verdict from the
    graph instead of from an op-type list.
    """
    conv = node("Conv", "conv", ["x", "W"], ["c"])
    up = node("Cast", "up", ["c"], ["cf"], to=1)
    pow_ = node("Pow", "pow", ["cf", "two"], ["p"])
    down = node("Cast", "down", ["p"], ["p16"], to=10)
    relu = node("Relu", "relu", ["p16"], ["r16"])
    for e in relu.inputs + relu.outputs + down.outputs:
        e["dtype"] = F16
    m = build([conv, up, pow_, down, relu], inputs=["x"], outputs=["r16"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32),
                            "two": numpy.array(2.0, dtype=numpy.float32)})
    summary = apply(m)

    assert not summary["refused"]
    assert {"x", "W", "c"} <= summary["domain"]
    assert {"cf", "p", "two"} <= summary["forced"]
    # The Cast's INPUT was not forced with its output: that would drag the
    # whole graph back to FP32 at the first Cast(to=1).
    assert conv.outputs[0]["dtype"] == F16
    assert dtype_of(m, "cf") == F and dtype_of(m, "p") == F
    assert m.initializers["W"].data_type == F16
    assert m.initializers["two"].data_type == F
    assert "up" not in summary["blockers"]


def test_a_constant_literal_does_not_drag_its_consumers_wide():
    """A Constant has no shader: its output IS the literal, and no build is
    ever picked from it. It must therefore not seed the propagation.

    This was a real collapse. A Constant was classified "blocked" like a node
    with no FP16 build, so force() put its output in the queue, and every
    consumer of that literal was then forced FP32 in turn -- the whole chain.
    Measured on the MiniMax-H3 VAE decoder: 471 of 3849 blockers were that
    one line, and on the folded graph the exponent of each RMSNorm's Pow
    (`.../norm1/Constant`) is what held all 36 blocks FP32.

    A literal that a consumer DOES leave FP32 still follows it, because the
    consumer's group holds the name (test_a_shared_weight_forces_every_node_
    that_reads_it_fp32 is the same mechanism).
    """
    chain = [node("Constant", "c", [], ["lit"]),
             node("Sigmoid", "sig", ["x"], ["y"]),
             node("Mul", "mul", ["y", "lit"], ["z"]),
             node("Sqrt", "sq", ["z"], ["out"])]
    m = build(chain, inputs=["x"], outputs=["out"])
    m.nodes["c"].attributes["value"] = numpy.array(
        [2.0, 3.0, 4.0, 5.0], dtype=numpy.float32)
    summary = apply(m)
    # The whole chain, literal included, is halves -- and the literal's
    # PAYLOAD is half too, because the loader hands that buffer to the fp16
    # build of Mul and would otherwise read it at half density.
    assert {"lit", "y", "z", "out"} <= summary["domain"]
    assert "c" not in summary["blockers"]
    assert m.nodes["c"].attributes["value"].dtype == numpy.float16
    assert dtype_of(m, "lit") == F16


def test_host_only_ops_neither_block_nor_decide():
    """Squeeze/Unsqueeze/Identity/Shape run without a shader, so their output
    dtype is their input's by construction. They may sit inside either domain
    and must not be read as a blocker."""
    chain = [node("Conv", "conv", ["x", "W"], ["c"]),
             node("Squeeze", "sq", ["c"], ["s"]),
             node("Add", "add", ["s", "k"], ["a"]),
             node("Unsqueeze", "unsq", ["a"], ["u"])]
    m = build(chain, inputs=["x"], outputs=["u"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32),
                            "k": numpy.ones((4,), dtype=numpy.float32)})
    summary = apply(m)
    assert summary["blockers"] == {}
    assert {"W", "k", "c", "s", "a", "u"} <= summary["domain"]
    assert m.initializers["k"].data_type == F16


# ----------------------------------------------------------------- not dtype --


def test_integer_tensors_are_never_touched():
    conv = node("Conv", "conv", ["x", "W"], ["c"])
    gather = node("Gather", "g", [ref("c"), ref("idx", TensorProto.INT64)],
                  ["gc"])
    m = build([conv, gather], inputs=["x"], outputs=["gc"],
              initializers={"W": numpy.ones((4, 4, 1, 1), dtype=numpy.float32),
                            "idx": numpy.arange(4, dtype=numpy.int64)})
    summary = apply(m)
    assert {"x", "W", "c", "gc"} == summary["domain"]
    assert m.initializers["W"].data_type == F16
    # The index operand is not a float tensor in any domain: neither flipped
    # nor forced, in the declaration and not in the payload.
    assert "idx" not in summary["domain"] and "idx" not in summary["forced"]
    assert gather.inputs[1]["dtype"] == TensorProto.INT64
    assert m.initializers["idx"].data_type == TensorProto.INT64


def test_a_blocked_op_collapses_the_domain_upstream_of_it():
    """Equal is dispatched from --precision rather than from the tensor, so its
    operand cannot be halves -- and that operand is a Gather's output, which
    cannot be halves either, and so on back to the graph input.

    Over-conservative for a run that would pass --precision fp16, and that is
    the point: an artifact must not need a flag to be the precision its own
    file declares. The pass leaves the chain FP32 and names the op that
    decided it.
    """
    conv = node("Conv", "conv", ["x", "W"], ["c"])
    gather = node("Gather", "g", [ref("c"), ref("idx", TensorProto.INT64)],
                  ["gc"])
    eq = node("Equal", "eq", [ref("gc"), ref("one", TensorProto.INT64)],
              [ref("mask", TensorProto.BOOL)])
    m = build([conv, gather, eq], inputs=["x"], outputs=["gc"],
              initializers={"W": numpy.ones((4, 4, 1, 1), dtype=numpy.float32),
                            "idx": numpy.arange(4, dtype=numpy.int64),
                            "one": numpy.ones((4, 4), dtype=numpy.int64)})
    summary = apply(m)
    assert summary["domain"] == set()
    assert "eq" in summary["blockers"]
    assert m.initializers["W"].data_type == F
    assert m.inputs[0]["dtype"] == "float32"


def test_an_orphan_weight_stays_wide():
    """A tensor no node references has no consumer to satisfy and no
    declaration to be consistent with; rewriting its bytes is not what a
    precision pass is for."""
    m = build([node("Conv", "conv", ["x", "W"], ["c"])], inputs=["x"],
              outputs=["c"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32),
                            "unused": numpy.ones((4, 4), dtype=numpy.float32)})
    summary = apply(m)
    assert "unused" not in summary["domain"]
    assert m.initializers["unused"].data_type == F
    assert summary["converted"] == 1


def test_an_already_fp16_export_is_left_alone_without_being_refused():
    """No FLOAT candidate exists, so the domain pass has nothing to say and the
    weight pass afterwards owns the leftovers."""
    n = node("MatMul", "mm", ["a", "W"], ["o"])
    for e in n.inputs + n.outputs:
        e["dtype"] = F16
    m = build([n], inputs=["a"], outputs=["o"])
    m.inputs[0]["dtype"] = "float16"
    m.outputs[0]["dtype"] = "float16"
    m.initializers["W"] = numpy_helper.from_array(
        numpy.ones((4, 4), dtype=numpy.float16), "W")
    summary = apply(m)
    assert summary["domain"] == set() and summary["converted"] == 0
    assert not summary["refused"] and not summary["conflicts"]


def test_the_image_backend_has_nothing_to_declare():
    """It builds every graph input as fp16 regardless of the file, so the
    declaration is not what the run reads and rewriting it changes nothing."""
    m = build([node("Conv", "conv", ["x", "W"], ["c"])], inputs=["x"],
              outputs=["c"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32)})
    summary = apply(m, backend="image")
    assert summary["skipped_backend"] and summary["converted"] == 0
    assert m.inputs[0]["dtype"] == "float32"
    assert m.initializers["W"].data_type == F


def test_a_magnitude_past_fp16_is_reported_not_silently_inf():
    big = numpy.array([[70000.0, 1.0]], dtype=numpy.float32)
    m = build([node("Conv", "conv", ["x", "W"], ["c"])], inputs=["x"],
              outputs=["c"], initializers={"W": big})
    summary = apply(m)
    assert summary["out_of_range"] == [("W", 70000.0)]
    halves = numpy.frombuffer(m.initializers["W"].raw_data, dtype=numpy.float16)
    assert numpy.isinf(halves[0]) and halves[1] == 1.0


def test_the_overflowing_weight_also_reaches_the_numeric_audit():
    """The domain pass owns the downcast, so it owns the hand-off: the same
    weight the summary reports as out_of_range is the row the convert-time
    numeric gate counts as overflow (numeric_audit.py)."""
    big = numpy.array([[70000.0, 1.0]], dtype=numpy.float32)
    m = build([node("Conv", "conv", ["x", "W"], ["c"])], inputs=["x"],
              outputs=["c"], initializers={"W": big})
    with contextlib.redirect_stdout(io.StringIO()), \
            numeric_audit.collecting() as audit:
        apply(m)
    row, = [r for r in audit.rows if r.tensor == "W"]
    assert (row.fmt, row.overflow) == ("fp16", 1)
    assert row.flagged


def test_a_declared_input_the_parser_could_not_type_is_transparent():
    """An entry with no dtype is a tensor shape inference could not type; the
    runtime reads it from its producer. Inventing FP16 here would be a
    declaration nothing verified."""
    x_in = {"name": "x", "shape": []}
    conv = Node("Conv", "conv", {}, [x_in, ref("W")], [ref("c")])
    m = build([conv], outputs=["c"],
              initializers={"W": numpy.ones((4, 4), dtype=numpy.float32)})
    summary = apply(m)
    assert "x" not in summary["domain"] and "x" not in summary["forced"]
    assert "x" not in m.nodes["conv"].inputs[0]
    assert {"W", "c"} == summary["domain"]


# ------------------------------------------------------- the real parse path --


def test_the_parser_records_what_the_pass_reads():
    """The hand-built DAGs above must match what parse_onnx_model produces.

    Every test here keys on node input/output entries carrying an ONNX
    elem_type INT and graph I/O carrying a dtype NAME. If the parser ever
    changes one of those, the domain pass would silently read a graph that is
    not there -- so read the real parser once, end to end.

    An entry whose value_info carries `vkop_dtype` is the one exception: it
    carries the NAME (an nf4 payload spelled UINT4), and the domain pass
    resolves it through _elem_of rather than int() (see the nf4 test below).
    """
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/c.onnx"
        graph = helper.make_graph(
            [helper.make_node("Conv", ["x", "W", "b"], ["c"]),
             helper.make_node("Relu", ["c"], ["y"])],
            "c",
            inputs=[vi("x", F, [1, 2, 2, 2])],
            outputs=[vi("y", F, [1, 2, 2, 2])],
            initializer=[
                numpy_helper.from_array(
                    numpy.ones((2, 2, 1, 1), dtype=numpy.float32), "W"),
                numpy_helper.from_array(numpy.ones((2,), dtype=numpy.float32),
                                        "b"),
            ],
        )
        onnx.save(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)]), path)
        m = ModelConverter().parse_onnx_model(path, 1)

        conv = next(n for n in m.nodes.values() if n.op_type == "Conv")
        assert conv.inputs[0]["dtype"] == F, "the parser must type activations"
        assert m.inputs[0]["dtype"] == "float32", "graph I/O is a NAME"

        summary = apply(m)
        assert summary["converted"] == 2
        assert m.initializers["W"].data_type == F16
        assert m.initializers["b"].data_type == F16
        assert m.inputs[0]["dtype"] == "float16"


# ------------------------------- an intermediate keeps its low-bit meaning --
def test_an_intermediates_vkop_dtype_survives_the_parser():
    """A UINT4 payload that MEANS nf4 must reach the DAG as "nf4".

    ONNX has no NF4 element type, so a graph spells the nibbles UINT4 and names
    the meaning in a `vkop_dtype` metadata prop on the value_info. That prop is
    dropped when optimize_model's onnxoptimizer round rebuilds the graph, so the
    converter hoists it to model metadata before optimizing (or the DAG writes
    "uint4" and the consuming DequantizeLinear decodes every nibble through the
    wrong grid -- both are 4-bit, both load, and the answer is just wrong). This
    pins the end-to-end result: the QuantizeLinear's output entry carries the
    string, and the domain pass reads it without choking on the non-int dtype.
    """
    import tempfile

    K, N = 64, 8
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/nf4act.onnx"
        q = helper.make_node(
            "QuantizeLinear", ["x", "s", "zp"], ["xq"], name="q")
        dq = helper.make_node(
            "DequantizeLinear", ["xq", "s", "zp"], ["xdq"], name="dq")
        mm = helper.make_node("MatMul", ["xdq", "W"], ["y"], name="mm")
        xq = vi("xq", TensorProto.UINT4, [1, K])
        xq.metadata_props.add(key="vkop_dtype", value="nf4")
        graph = helper.make_graph(
            [q, dq, mm], "g",
            inputs=[vi("x", F16, [1, K])],
            outputs=[vi("y", F16, [1, N])],
            initializer=[
                numpy_helper.from_array(numpy.float32(0.02), "s"),
                numpy_helper.from_array(numpy.uint8(0), "zp"),
                numpy_helper.from_array(
                    numpy.ones((K, N), dtype=numpy.float32), "W"),
            ],
            value_info=[xq],
        )
        onnx.save(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21)]), path)

        m = ModelConverter().parse_onnx_model(path, 1)
        qn = next(n for n in m.nodes.values() if n.op_type == "QuantizeLinear")
        assert qn.outputs[0]["dtype"] == "nf4", (
            "the intermediate's vkop_dtype must survive optimize_model; a "
            "UINT4 storage type written as-is decodes through the uint4 grid")
        # The domain pass must read the string without int() raising on it.
        summary = GraphFp16.apply(m, "buffer", verbose=False)
        assert not summary["refused"]


# ------------------------------------- the RMSNorm variance chain runs FP32 --
def test_rmsnorm_variance_chain_gets_a_cast_before_the_square():
    """`Pow(x, 2)` overflows fp16, and it is fixed with a Cast, not a force.

    fp16's largest finite value is 65504 and a hidden state of magnitude ~890
    squares to ~7.9e5, so the packed store saturates to +Inf and every
    downstream value becomes NaN (measured with VKOP_NAN_SCAN=1 on MiniMax-H3's
    denoiser at seq=160: `Pow_5416 in[0] min=-889.5 max=462.5 out=7c00`).

    Forcing the square's input wide is not an option: that input IS the hidden
    state, shared across the graph, so one forced activation collapses the
    whole domain (measured: 110 conflicts, domain REFUSED). A Cast is the
    boundary this pass is allowed to create.
    """
    nodes = [
        node("Pow", "sq", ["x", "two"], ["xsq"]),
        node("Reduce", "mean", ["xsq"], ["var"]),
        node("FusedElemwise", "rsqrt", ["var"], ["normed"]),
        node("Mul", "scale", ["normed", "w"], ["y"]),
    ]
    m = build(nodes, inputs=["x"], outputs=["y"],
              initializers={"two": numpy.asarray(2.0, dtype=numpy.float32),
                            "w": numpy.ones(4, dtype=numpy.float32)})
    apply(m)

    # A Cast to FP32 was inserted in front of the square, and the activation
    # itself stayed half (which is what keeps the domain from collapsing).
    casts = [n for n in m.nodes.values() if n.op_type == "Cast"]
    assert len(casts) == 1, [c.name for c in casts]
    assert casts[0].inputs[0]["name"] == "x"
    assert casts[0].outputs[0]["dtype"] == F
    assert dtype_of(m, "x") == F16, dtype_of(m, "x")

    # The squared magnitude and everything that carries it are wide...
    assert dtype_of(m, "xsq") == F
    assert dtype_of(m, "var") == F
    # ...while Sqrt's result, back in range, and its consumers are half again.
    assert dtype_of(m, "normed") == F16, dtype_of(m, "normed")
    assert dtype_of(m, "y") == F16, dtype_of(m, "y")


def test_a_lone_pow_gets_no_cast():
    """A square that is not a variance chain has no overflow and must flip.

    The rule is one recognised pattern, not "any Pow goes wide": a scale-factor
    square takes an input that is already in range, and widening it would cost
    domain coverage for nothing.
    """
    nodes = [
        node("Pow", "sq", ["x", "two"], ["xsq"]),
        node("Mul", "m", ["xsq", "w"], ["y"]),
    ]
    m = build(nodes, inputs=["x"], outputs=["y"],
              initializers={"two": numpy.asarray(2.0, dtype=numpy.float32),
                            "w": numpy.ones(4, dtype=numpy.float32)})
    apply(m)
    assert not [n for n in m.nodes.values() if n.op_type == "Cast"]
    assert dtype_of(m, "xsq") == F16, dtype_of(m, "xsq")


def test_a_sinusoidal_phase_stays_fp32_up_to_the_next_cast():
    """DiT timestep embedding: t * 1000 * freq is a phase in the thousands,
    where fp16 spacing is ~1 rad. The FusedElemwise that computes it reads its
    operands at independent widths, so nothing else would hold it wide; the
    whole cone (graph input and freq table included) and the Sin/Cos must stay
    FP32, and the domain resumes after the export's Cast(to=fp16)."""
    fe = node("FusedElemwise", "fe", ["t", "k", "freq"], ["phase"])
    cos = node("Cos", "cos", ["phase"], ["c"])
    sin = node("Sin", "sin", ["phase"], ["s"])
    cat = node("Concat", "cat", ["c", "s"], ["emb"], axis=-1)
    down = node("Cast", "down", ["emb"], [ref("emb16", F16)], to=F16)
    mm = node("MatMul", "mm", [ref("emb16", F16), "W"], ["h"])
    m = build([fe, cos, sin, cat, down, mm], inputs=["t"], outputs=["h"],
              initializers={"k": numpy.array(1000.0, numpy.float32),
                            "freq": numpy.ones((1, 8), numpy.float32),
                            "W": numpy.ones((16, 4), numpy.float32)})
    plan = GraphFp16.plan(m)
    for name in ("t", "k", "freq", "phase", "c", "s", "emb"):
        assert name in plan["forced"], name
    assert "h" in plan["domain"] and "W" in plan["domain"]
    assert not plan["conflicts"]


def test_an_fp32_rope_table_does_not_drag_rotary_embedding_wide():
    """RotaryEmbedding reads cos/sin at their OWN width.

    ops/RotaryEmbedding.hpp picks the table stride from the table's real dtype
    (`pc.cs_fp32 = inputs[1]->dtype() != uint16_t`), and the shader's internal
    arithmetic is then bit-identical to an all-fp32 run -- the header states
    that property as the reason the Cast pair around RE can be folded away. So
    fp16 X beside an fp32 cos/sin is supported, not a mixed-width corruption.

    Before this exemption the phase rule held cos/sin FP32 (correctly), the
    propagation reached RE through that table, forced X wide too, and the whole
    attention block collapsed: measured on the MiniMax-H3 VAE decoder, where
    `domain` stayed at 255 of 2340 tensors and only 36 of 290 MatMuls got an
    fp16 A operand. With it, 290/290 and no conflict.
    """
    # Q/K/V made fp16-able, then the rotation consumes an fp32 cos/sin table.
    mm = node("MatMul", "mm", ["x", "W"], ["q"])
    re = node("RotaryEmbedding", "re", ["q", "cos", "sin"], ["qr"])
    mm2 = node("MatMul", "mm2", ["qr", "W2"], ["h"])
    m = build([mm, re, mm2], inputs=["x"], outputs=["h"],
              initializers={"W": numpy.ones((16, 4), numpy.float32),
                            "W2": numpy.ones((16, 4), numpy.float32),
                            "cos": numpy.ones((1, 1, 1, 8), numpy.float32),
                            "sin": numpy.ones((1, 1, 1, 8), numpy.float32)})
    # The tables are held fp32 the way the phase rule holds them: a Sin/Cos
    # producer whose cone must stay wide.
    phase = node("FusedElemwise", "fe", ["pos", "freq"], ["ph"])
    c = node("Cos", "c", ["ph"], ["cos_src"])
    s = node("Sin", "s", ["ph"], ["sin_src"])
    m.nodes["fe"] = phase
    m.nodes["c"] = c
    m.nodes["s"] = s
    # Rewire RE to read the tables the phase cone produces.
    m.nodes["re"].inputs[1]["name"] = "cos_src"
    m.nodes["re"].inputs[2]["name"] = "sin_src"
    for nm in ("cos", "sin"):
        del m.initializers[nm]
    m.inputs.append({"name": "pos", "shape": [1, 8], "dtype": "float32"})
    m.initializers["freq"] = numpy_helper.from_array(
        numpy.ones((1, 8), numpy.float32), "freq")
    m.build_dependencies()

    plan = GraphFp16.plan(m)
    # The phase (and therefore the cos/sin tables) stays FP32 ...
    for name in ("pos", "ph", "cos_src", "sin_src"):
        assert name in plan["forced"], name
    # ... while the rotation's DATA path is in the domain.
    for name in ("x", "q", "qr", "h", "W", "W2"):
        assert name in plan["domain"], name
    assert not plan["conflicts"]


def test_a_sin_on_a_long_activation_chain_is_not_a_phase():
    """A cone deeper than _PHASE_CONE_MAX is a Sin activation on a hidden
    state, not an embedding phase: holding it wide would drag the network to
    FP32, so the rule leaves it alone."""
    from onnx2vkop.fp16_graph import _PHASE_CONE_MAX
    nodes, prev = [], "x"
    for i in range(_PHASE_CONE_MAX + 2):
        nodes.append(node("Add", f"a{i}", [prev, "b"], [f"y{i}"]))
        prev = f"y{i}"
    nodes.append(node("Sin", "sin", [prev], ["out"]))
    m = build(nodes, inputs=["x"], outputs=["out"],
              initializers={"b": numpy.ones((1,), numpy.float32)})
    plan = GraphFp16.plan(m)
    assert "x" in plan["domain"] and "out" in plan["domain"]


def test_a_fused_snake_chain_is_declared_fp32():
    """Sin/Cos are chainable opcodes now, so Snake folds into ONE dispatch --
    and a fused chain hides the sinusoid from _hold_phase_chains, which looks
    for a node whose op_type is Sin/Cos.

    Snake is `x + sin^2(ax)/a`: the square (`0.5 - 0.5*cos(2x)`, or just
    sin*sin) is 6.3e-5 at x=0.01 while fp16's spacing near 1 is 2.4e-4, so a
    half-typed square is a rounding random walk rather than a small angle.
    The folded node is therefore forced FP32 at its output. Only that node:
    a FusedElemwise reads each leaf at its own width, so the phase chain stays
    half and the declaration does not drag the graph wide."""
    fe = node("FusedElemwise", "snake", ["a", "x"], ["out"],
              ops=[3, 1, 0, 1, 24, 2, 1, 0, 3, 1, 2, 2])
    down = node("Cast", "down", ["out"], [ref("o16", F16)], to=F16)
    mm = node("MatMul", "mm", [ref("o16", F16), "W"], ["h"])
    m = build([fe, down, mm], inputs=["x"], outputs=["h"],
              initializers={"W": numpy.ones((16, 4), numpy.float32),
                            "a": numpy.ones((1,), numpy.float32)})
    plan = GraphFp16.plan(m)
    assert "out" in plan["forced"], plan["forced"]
    assert "h" in plan["domain"], plan["domain"]
    assert not plan["conflicts"]
    # The export's Cast(to=fp16) IS the boundary: no second one is inserted.
    assert [c.name for c in m.nodes.values() if c.op_type == "Cast"] == ["down"]


def test_a_fused_snake_feeding_a_conv_keeps_the_consumer_in_the_domain():
    """A sinusoid FusedElemwise is an FP32 island; the pass supplies the Cast
    the export left out, so the propagation stops there.

    Without that boundary every node touching the island's output was forced
    wide too -- on the audio VAE decoder, 127 Snake nodes feeding Conv chains
    collapsed the domain from 1352 tensors to 259 and left 389 Conv /
    ConvTranspose weights at FP32."""
    fe = node("FusedElemwise", "snake", ["a", "x"], ["out"],
              ops=[3, 1, 0, 1, 24, 2, 1, 0, 3, 1, 2, 2])
    conv = node("Conv", "conv", ["out", "W"], ["c"])
    add = node("Add", "add", ["c", "b"], ["y"])
    m = build([fe, conv, add], inputs=["x"], outputs=["y"],
              initializers={"W": numpy.ones((4, 4, 1, 1), numpy.float32),
                            "b": numpy.ones((4,), numpy.float32),
                            "a": numpy.ones((1,), numpy.float32)})
    summary = apply(m)

    assert not summary["refused"], summary["conflicts"]
    assert "out" in summary["forced"]
    # The boundary Cast reads the wide island output and writes half.
    casts = [n for n in m.nodes.values() if n.op_type == "Cast"]
    assert len(casts) == 1, [c.name for c in casts]
    cast = casts[0]
    assert cast.attributes["to"] == F16
    assert cast.inputs[0]["name"] == "out" and cast.inputs[0]["dtype"] == F
    assert cast.outputs[0]["dtype"] == F16
    # The consumers read the half side of it.
    assert m.nodes["conv"].inputs[0]["name"] == cast.outputs[0]["name"]
    assert m.nodes["conv"].inputs[0]["dtype"] == F16
    assert dtype_of(m, "out") == F
    assert dtype_of(m, "c") == F16 and dtype_of(m, "y") == F16
    assert m.initializers["W"].data_type == F16
    assert m.initializers["b"].data_type == F16
    # The new Cast is placed right after its producer, so the file stays
    # topological.
    order = list(m.nodes)
    assert order.index(cast.name) == order.index("snake") + 1
    have = {"x"} | set(m.initializers)
    for n in m.nodes.values():
        for e in n.inputs:
            assert e["name"] in have, f"{n.name} reads {e['name']} too early"
        have |= {e["name"] for e in n.outputs}


def test_a_fused_chain_without_sin_or_cos_stays_half():
    """The guard is the sinusoid, not FusedElemwise: a plain pointwise chain
    is exactly what the fp16 domain exists to make half-typed."""
    fe = node("FusedElemwise", "plain", ["a", "x"], ["out"],
              ops=[3, 1, 0, 1, 7, 2, 1, 0])
    mm = node("MatMul", "mm", ["out", "W"], ["h"])
    m = build([fe, mm], inputs=["x"], outputs=["h"],
              initializers={"W": numpy.ones((16, 4), numpy.float32),
                            "a": numpy.ones((1,), numpy.float32)})
    plan = GraphFp16.plan(m)
    assert "out" in plan["domain"] and "h" in plan["domain"]
    assert not plan["conflicts"]


def test_a_variance_chain_behind_an_fp32_cast_gets_no_second_cast():
    """The export's own Cast(to=fp32) already makes the square wide. Inserting
    the widening Cast anyway declared that fp32 tensor half and read its bytes
    as halves (tiny Qwen-Image DiT prefill: /Pow at cos 0.68)."""
    nodes = [
        node("Cast", "up", [ref("x16", F16)], ["x"], to=F),
        node("Pow", "sq", ["x", "two"], ["xsq"]),
        node("Reduce", "mean", ["xsq"], ["var"]),
        node("FusedElemwise", "rsqrt", ["var"], ["normed"]),
    ]
    m = build(nodes, inputs=[], outputs=["normed"],
              initializers={"two": numpy.asarray(2.0, dtype=numpy.float32)})
    m.inputs = [{"name": "x16", "shape": [1, 4], "dtype": "float16"}]
    apply(m)
    casts = [n for n in m.nodes.values() if n.op_type == "Cast"]
    assert [c.name for c in casts] == ["up"]
    assert dtype_of(m, "x") == F
    assert m.nodes["sq"].inputs[0]["name"] == "x"


# ------------------------------------------------------- bf16 as the half --
def test_bf16_writes_a_bfloat16_domain():
    """--act bf16 writes BFLOAT16 declarations instead of FLOAT16.

    Same storage width, packing and arithmetic as fp16; 8 exponent bits instead
    of 5. That is what a graph whose activations exceed fp16's 65504 needs, and
    the checkpoint itself is bf16 (626 of MiniMax-H3's 638 tensors).
    """
    from onnx2vkop.fp16_graph import _BFLOAT16

    nodes = [
        node("Mul", "m", ["x", "w"], ["y"]),
    ]
    m = build(nodes, inputs=["x"], outputs=["y"],
              initializers={"w": numpy.ones(4, dtype=numpy.float32)})
    with contextlib.redirect_stdout(io.StringIO()):
        GraphFp16.apply(m, "buffer", half="bf16")

    assert dtype_of(m, "y") == _BFLOAT16, dtype_of(m, "y")
    assert dtype_of(m, "x") == _BFLOAT16, dtype_of(m, "x")
    print("  PASS (bf16 writes BFLOAT16 declarations)")


def test_bf16_is_not_the_default():
    """The default stays fp16: bf16 trades precision for range, and a model
    that fits fp16 should not pay for the trade."""
    nodes = [node("Mul", "m", ["x", "w"], ["y"])]
    m = build(nodes, inputs=["x"], outputs=["y"],
              initializers={"w": numpy.ones(4, dtype=numpy.float32)})
    apply(m)
    assert dtype_of(m, "y") == F16, dtype_of(m, "y")


def test_a_sinusoid_reader_that_must_stay_wide_gets_no_boundary():
    """A blocked reader cannot follow the dtype, so a half boundary in front
    of it would only make the audit refuse a graph that was fine: Gemm keeps
    reading the wide output and the propagation holds its group wide."""
    fe = node("FusedElemwise", "snake", ["a", "x"], ["out"],
              ops=[3, 1, 0, 1, 24, 2, 1, 0])
    gemm = node("Gemm", "head", ["out", "H"], ["y"])
    m = build([fe, gemm], inputs=["x"], outputs=["y"],
              initializers={"H": numpy.ones((4, 4), numpy.float32),
                            "a": numpy.ones((1,), numpy.float32)})
    summary = apply(m)
    assert not [n for n in m.nodes.values() if n.op_type == "Cast"]
    assert not summary["refused"]
    assert {"out", "H", "y"} <= summary["forced"]
    assert "head" in summary["blockers"]
