"""Streaming large pass-through weights past the converter without holding them.

A 13.9 GB text encoder used to cost 33 GiB of RSS in `onnx2vkop`, and on a 36 GiB
machine that is a Jetsam kill, not a slow build. Two full copies do it: hydration
puts every weight in a TensorProto's `raw_data`, and protobuf hands out a fresh
copy per `raw_data` read, so `raw_map` alone doubles the set before the first
pass runs. A float16 weight that only MatMul/Gemm/Conv ever reads cannot be
folded or content-compared by any pass, so it stays in its external data file and
is copied from there straight into the .vkopbin trailer.

These cases pin the two properties that make that safe rather than lucky:

  * the artifact is the same model -- byte-for-byte against the hydrated path
    when both take the same view branch, and per-tensor payload-equal otherwise;
  * anything that would need a streamed tensor's bytes says so loudly instead of
    reading zero bytes and shipping a hole.

Measured on this repo's own models: llm.onnx (197 of 310 initializers streamed,
3,442,978,248-byte output identical both ways) peaks at 0.169 GiB instead of
10.332 GiB.
"""

import os

import numpy
import onnx
import pytest
from onnx import TensorProto, external_data_helper, helper, numpy_helper

from onnx2vkop import weight_stream as ws
from onnx2vkop.converter import ModelConverter
from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import ONNXOptimizer

ELEMS = 1 << 18  # 512 KiB float16, and three of them clear the 1 MiB blob gate
N_WEIGHTS = 3


def _opts(quant="fp16", unify=False, rgba=False):
    from types import SimpleNamespace
    return SimpleNamespace(quant=quant, unify=unify, rgba=rgba,
                           group_size=64, target_backend="buffer")


def _weights(seed=0):
    """N distinct float16 [64, 2^16] weights -- distinct so a merge is visible."""
    rng = numpy.random.RandomState(seed)
    return [rng.rand(64, ELEMS // 64).astype(numpy.float16) for _ in range(N_WEIGHTS)]


def _model_with_external_weights(tmp_path, location="w.bin"):
    """MatMul chain whose weights live in `location`, as an exporter writes it."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [1, 64])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [1, 64])
    nodes, inits, prev = [], [], "X"
    for i, w in enumerate(_weights()):
        name = "W%d" % i
        inits.append(helper.make_tensor(name, TensorProto.FLOAT16,
                                        list(w.shape), w.tobytes(), raw=True))
        out = "M%d" % i if i < N_WEIGHTS - 1 else "Y"
        nodes.append(helper.make_node("MatMul", [prev, name], [out], name="mm%d" % i))
        prev = out
    graph = helper.make_graph(nodes, "g", [x], [y], inits)
    model = helper.make_model(graph, producer_name="test")
    model.opset_import[0].version = 17
    model.ir_version = 8
    external_data_helper.convert_model_to_external_data(
        model, all_tensors_to_one_file=True, location=location, size_threshold=0)
    onnx.save_model(model, str(tmp_path / "m.onnx"))
    return tmp_path / "m.onnx"


def _convert(tmp_path, out_name, *, stream, monkeypatch, min_mib=0,
             quant="fp16"):
    """Run the pipeline the CLI runs, and return the written bytes."""
    src = _model_with_external_weights(tmp_path)
    monkeypatch.setenv("VKOP_EXTERNAL_BLOB_MB", "1")
    monkeypatch.setenv("VKOP_STREAM_WEIGHTS", "1" if stream else "0")
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", str(min_mib))
    converter = ModelConverter()
    dag = converter.parse_onnx_model(str(src), 1, quant=quant)
    converter.apply_optimizations(dag, _opts(quant=quant))
    out = tmp_path / out_name
    dag.save_to_binary(str(out))
    return out.read_bytes(), dag


# --------------------------------------------------------------------------
# the streaming contract: bytes stay in the file, the model does not change
# --------------------------------------------------------------------------

def test_streamed_weights_never_enter_memory(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    src = _model_with_external_weights(tmp_path)
    model = onnx.load(str(src), load_external_data=False)
    plan = ws.prepare(model, str(tmp_path), quant="fp16")
    assert sorted(plan) == ["W0", "W1", "W2"], capsys.readouterr().out
    for init in model.graph.initializer:
        if init.name in plan:
            assert ws.is_deferred(init), init.name
            assert len(init.raw_data) == 0
    assert "streaming 3 initializer(s)" in capsys.readouterr().out


def test_streamed_conversion_is_the_same_bytes_as_hydrated(tmp_path, monkeypatch):
    """The strongest claim this feature can make: the artifact is identical.

    Both runs must take the same view branch, or the blob layout differs for a
    reason that has nothing to do with streaming -- the hydrated path only
    demotes once 1.5 GiB of inline bytes are present, so the gate is lowered for
    both.
    """
    import onnx2vkop.optimizer as opt
    monkeypatch.setattr(opt, "_VIEW_MIN_INIT_BYTES", 1 << 20)
    streamed, _ = _convert(tmp_path, "s.vkopbin", stream=True,
                           monkeypatch=monkeypatch)
    hydrated, _ = _convert(tmp_path, "h.vkopbin", stream=False,
                           monkeypatch=monkeypatch)
    assert streamed == hydrated, "streamed artifact differs from the hydrated one"
    assert len(streamed) > N_WEIGHTS * ELEMS * 2, "weights missing from the blob"


def test_payloads_land_at_the_offsets_the_side_table_claims(tmp_path, monkeypatch):
    """Read the artifact back: each side-table row must point at its own bytes.

    The runtime only ever sees (name, dtype, dims, offset, size), so that is the
    contract worth checking -- not the writer's internal ordering.
    """
    from onnx2vkop.inspect import ModelView

    src = _model_with_external_weights(tmp_path)
    monkeypatch.setenv("VKOP_EXTERNAL_BLOB_MB", "1")
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    monkeypatch.setenv("VKOP_STREAM_WEIGHTS", "1")
    converter = ModelConverter()
    dag = converter.parse_onnx_model(str(src), 1, quant="fp16")
    converter.apply_optimizations(dag, _opts())
    out = tmp_path / "p.vkopbin"
    dag.save_to_binary(str(out))

    assert dag.deferred_weights, "the model must actually have streamed a weight"
    view = ModelView(str(out))
    blob = view.external_blob_trailer
    assert blob, "expected the external trailer"
    rows = {i["name"]: i for i in view.initializers()}
    with open(out, "rb") as got, open(tmp_path / "w.bin", "rb") as source:
        for name, entry in dag.deferred_weights.items():
            row = rows[name]
            source.seek(entry["offset"])
            want = source.read(entry["length"])
            assert row["size"] == entry["length"] == len(want), name
            got.seek(blob + row["offset"])
            assert got.read(row["size"]) == want, name


def test_weight_a_pass_could_read_is_hydrated_not_streamed(tmp_path, capsys):
    """A big float16 tensor feeding Gather is a value the folder may want."""
    w = numpy.ones((64, ELEMS // 64), dtype=numpy.float16)
    inits = [helper.make_tensor("W", TensorProto.FLOAT16, list(w.shape),
                                w.tobytes(), raw=True)]
    idx = helper.make_tensor("ix", TensorProto.INT64, [1], [0])
    inits.append(idx)
    nodes = [helper.make_node("Gather", ["W", "ix"], ["Y"], name="gather")]
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [1])],
        [], inits)
    model = helper.make_model(graph, producer_name="test")
    model.opset_import[0].version = 17
    external_data_helper.convert_model_to_external_data(
        model, all_tensors_to_one_file=True, location="g.bin", size_threshold=0)
    onnx.save_model(model, str(tmp_path / "g.onnx"))
    loaded = onnx.load(str(tmp_path / "g.onnx"), load_external_data=False)
    plan = ws.prepare(loaded, str(tmp_path), quant="fp16")
    assert plan == {}, "Gather's input is not a pass-through weight"
    assert len(loaded.graph.initializer[0].raw_data) == ELEMS * 2


def _chained_weight_model(tmp_path, *, perm=(1, 0), views=(), value_op=None,
                          branch=False, activation_slot=False, n=64,
                          location="c.bin"):
    """An external fp16 weight reaching MatMul through a chain of ops.

    Models what an exporter emits with constant folding OFF: instead of a folded
    constant, every linear's weight arrives as `Transpose(w)` in MatMul's B
    position. It is not a detail -- on qwen3_8_27b it is 497 of 850 weights and
    48.9 GiB, so a gate that rejects the chain hydrates the whole model.

    `views` inserts extra pure views (`"Identity"`) before the MatMul;
    `value_op` inserts an op that reads the value (`"Cast"`); `branch` gives the
    final view a second consumer -- True: another MatMul reading it as B,
    "activation": a MatMul reading it as A (computes on it), "table": the
    final view feeds MatMul and the RAW weight also feeds ArgmaxEmbed's table
    operand (the tied lm_head of a Qwen3.5 MTP graph); `activation_slot` puts
    the weight in MatMul's A position instead of B.
    """
    w = numpy.ones((n, n), dtype=numpy.float16)
    inits = [helper.make_tensor("W", TensorProto.FLOAT16, [n, n],
                                w.tobytes(), raw=True)]
    nodes = []
    cur = "W"

    if perm is not None:
        nodes.append(helper.make_node("Transpose", [cur], ["T0"],
                                      perm=list(perm), name="t0"))
        cur = "T0"
    for i, vop in enumerate(views):
        out = "V%d" % i
        nodes.append(helper.make_node(vop, [cur], [out], name="v%d" % i))
        cur = out
    if value_op is not None:
        nodes.append(helper.make_node(value_op, [cur], ["C0"],
                                      to=TensorProto.FLOAT, name="c0"))
        cur = "C0"

    if activation_slot:
        # The weight is MatMul's A: the op computes on it, so it is not a
        # weight position however the chain got there.
        nodes.append(helper.make_node("MatMul", [cur, "X"], ["Y"], name="mm"))
        x_shape = [n, n]
    elif branch:
        nodes.append(helper.make_node("MatMul", ["X", cur], ["Y"], name="mm0"))
        if branch == "table":
            nodes.append(helper.make_node("ArgmaxEmbed", ["X", "I", "W"],
                                          ["Y2"], name="ae"))
        elif branch == "activation":
            nodes.append(helper.make_node("MatMul", [cur, "X"], ["Y2"],
                                          name="mm1"))
        else:
            nodes.append(helper.make_node("MatMul", ["X", cur], ["Y2"],
                                          name="mm1"))
        x_shape = [1, n]
    else:
        nodes.append(helper.make_node("MatMul", ["X", cur], ["Y"], name="mm"))
        x_shape = [1, n]

    outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [1, n])]
    if branch:
        outputs.append(
            helper.make_tensor_value_info("Y2", TensorProto.FLOAT16, [1, n]))
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT16, x_shape)]
        + ([helper.make_tensor_value_info("I", TensorProto.INT64, [1])]
           if branch == "table" else []),
        outputs, inits)
    model = helper.make_model(graph, producer_name="test")
    model.opset_import[0].version = 17
    model.ir_version = 8
    external_data_helper.convert_model_to_external_data(
        model, all_tensors_to_one_file=True, location=location,
        size_threshold=0)
    onnx.save_model(model, str(tmp_path / "c.onnx"))
    return tmp_path / "c.onnx"


def _chained_plan(tmp_path, monkeypatch, **kw):
    """Build the chained model and return (deferral plan, reloaded model)."""
    monkeypatch.delenv("VKOP_STREAM_WEIGHTS", raising=False)
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    src = _chained_weight_model(tmp_path, **kw)
    loaded = onnx.load(str(src), load_external_data=False)
    return ws.prepare(loaded, str(tmp_path), quant="fp16"), loaded


def test_a_weight_behind_a_pure_view_is_still_streamed(tmp_path, monkeypatch):
    """`Transpose(w) -> MatMul(B)` must defer -- it is the 27B's main case.

    A view moves indices, not values, so the converter still never reads these
    bytes: the `transB=1` fusion rewrites the MatMul to read the source layout
    directly. Rejecting the chain is what made the streamed 27B conversion
    hydrate 48.9 GiB and get OOM-killed.
    """
    plan, loaded = _chained_plan(tmp_path, monkeypatch)
    assert sorted(plan) == ["W"], "the view chain should not block deferral"
    assert ws.is_deferred(loaded.graph.initializer[0])
    assert len(loaded.graph.initializer[0].raw_data) == 0


def test_a_longer_pure_view_chain_is_still_streamed(tmp_path, monkeypatch):
    """The walk is not a one-hop special case: Transpose -> Identity defers."""
    plan, _ = _chained_plan(tmp_path, monkeypatch, views=("Identity",))
    assert sorted(plan) == ["W"]


def test_a_value_op_on_the_chain_hydrates_the_weight(tmp_path, monkeypatch):
    """`Cast` reads the value, so the chain stops being a pure view.

    A byte-format payload has to ship at the width the graph declares; letting a
    Cast through would let the converter quantize bytes the graph still expects
    at another width.
    """
    plan, loaded = _chained_plan(tmp_path, monkeypatch, value_op="Cast")
    assert plan == {}, "Cast is not a view"
    assert len(loaded.graph.initializer[0].raw_data) > 0


def test_a_branching_view_into_weight_positions_streams(tmp_path, monkeypatch):
    """A view read by two MatMuls, both as B: every path is a view chain ending
    at a weight position, so a 16-bit pass-through payload stays in the file
    (the tied lm_head shared by the tower and an MTP head)."""
    plan, loaded = _chained_plan(tmp_path, monkeypatch, branch=True)
    assert sorted(plan) == ["W"]
    assert len(loaded.graph.initializer[0].raw_data) == 0


def test_a_branch_that_computes_on_the_weight_hydrates(tmp_path, monkeypatch):
    """One branch reads the weight as MatMul's A: that path computes on the
    value, so the whole tensor hydrates."""
    plan, _ = _chained_plan(tmp_path, monkeypatch, branch="activation")
    assert plan == {}


def test_a_table_reader_branch_streams(tmp_path, monkeypatch):
    """W -> Transpose -> MatMul plus W -> ArgmaxEmbed (table operand): the
    runtime kernel only indexes the table's rows."""
    plan, _ = _chained_plan(tmp_path, monkeypatch, branch="table")
    assert sorted(plan) == ["W"]


def test_a_branching_view_hydrates_a_quantized_weight(tmp_path, monkeypatch):
    """A quantizing payload records one layout (scale axis, transposed) per
    tensor, so several readers still hydrate it -- while the same weight
    with one reader defers (the control that keeps this from passing
    vacuously)."""
    monkeypatch.delenv("VKOP_STREAM_WEIGHTS", raising=False)
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    for branch, want in ((False, ["W"]), (True, [])):
        d = tmp_path / str(branch)
        d.mkdir()
        src = _chained_weight_model(d, branch=branch)
        loaded = onnx.load(str(src), load_external_data=False)
        plan = ws.prepare(loaded, str(d), quant="int8", unify=False)
        assert sorted(plan) == want, branch


def test_a_weight_in_the_activation_slot_is_not_a_weight_position(
        tmp_path, monkeypatch):
    """MatMul's A operand is computed on; only operand >= 1 is a weight.

    The view has to be present for this to test anything. `_reachable_as_weight`
    is an ALTERNATIVE to `_only_weight_consumers`, and that older gate looks
    only at the CONSUMER's op type, never at which operand the tensor landed in
    -- so a direct `MatMul(W, X)` is deferred by the original path and this walk
    is never consulted. Keeping the `Transpose` puts the tensor one hop away
    from its consumer, which is the case the new rule governs.
    """
    plan, _ = _chained_plan(tmp_path, monkeypatch, perm=(1, 0),
                            activation_slot=True)
    # `MatMul(T0, X)`: the weight reached MatMul, but as its A operand.
    assert plan == {}


def test_no_view_at_all_still_defers(tmp_path, monkeypatch):
    """The original case has to keep working: MatMul(W) directly."""
    plan, _ = _chained_plan(tmp_path, monkeypatch, perm=None)
    assert sorted(plan) == ["W"]


def test_a_view_chain_over_a_float32_weight_hydrates(tmp_path, monkeypatch):
    """The walk must not widen the dtype gate: fp32 is not pass-through.

    `_reachable_as_weight` is an alternative to the CONSUMER gate only. The
    dtype, length and name gates all still apply, or a weight the quantizer
    would rewrite could slip through on the strength of a view.
    """
    monkeypatch.delenv("VKOP_STREAM_WEIGHTS", raising=False)
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    src = _chained_weight_model(tmp_path, n=64)
    loaded = onnx.load(str(src), load_external_data=False)
    loaded.graph.initializer[0].data_type = TensorProto.FLOAT  # not pass-through
    plan = ws.prepare(loaded, str(tmp_path), quant="fp16")
    assert plan == {}, "fp32 is not a pass-through dtype"


def test_deferral_is_refused_when_a_payload_would_be_rewritten(monkeypatch):
    monkeypatch.delenv("VKOP_STREAM_WEIGHTS", raising=False)
    # AWQ cannot be built from a streamed band: it is a real-valued rescale of
    # the whole weight. (nf4 and nvfp4 stream now: test_streamed_4bit -- nvfp4's
    # per-tensor factor is the max of the same grouped absmax table.)
    for rewritten in ("awq",):
        assert ws.deferral_refusal(rewritten, False, False) is not None, rewritten
    assert ws.deferral_refusal("fp16", True, False) is not None
    assert ws.deferral_refusal("fp16", False, True) is not None
    assert ws.deferral_refusal("fp16", False, False) is None
    monkeypatch.setenv("VKOP_STREAM_WEIGHTS", "0")
    assert "VKOP_STREAM_WEIGHTS=0" in ws.deferral_refusal("fp16", False, False)


def test_a_byte_format_may_stream_and_quantize_on_the_way_out(monkeypatch):
    """int8 / fp8 / int4 keep their scale in one pass over the file.

    int8 and fp8 reduce to one absmax per output column and overwrite the
    values, so a deferred weight can be quantized as it is copied into the
    trailer instead of being inflated into an array first.

    int4 is allowed for a reason that is easy to get backwards: its scale table
    is [K/group, N], which *looks* like a reduction spanning K. It is not --
    each entry is an absmax over its own `group` values of K -- so a
    band-at-a-time sweep accumulates exactly the same table. That is what makes
    a 27B model convertible in 62 GB of RAM at all.
    """
    monkeypatch.delenv("VKOP_STREAM_WEIGHTS", raising=False)
    for value_free in ("int8", "fp8e4m3", "fp8e5m2", "int4", "nf4", "nvfp4"):
        assert ws.deferral_refusal(value_free, False, False) is None
        assert ws.exports_weight_values(value_free, False, False) is False
    assert ws.exports_weight_values("int8", True, False) is True
    assert ws.exports_weight_values("int8", False, True) is True
    for needs_values in ("awq", "fp16", None):
        assert ws.exports_weight_values(needs_values, False, False) is True


def _float32_weights(seed=0):
    rng = numpy.random.RandomState(seed)
    return [rng.randn(64, ELEMS // 64).astype(numpy.float32) for _ in range(N_WEIGHTS)]


def _model_with_external_float32_weights(tmp_path):
    """Same chain, but float32 weights -- the dtype a byte format may defer."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64])
    nodes, inits, prev = [], [], "X"
    for i, w in enumerate(_float32_weights()):
        name = "W%d" % i
        inits.append(helper.make_tensor(name, TensorProto.FLOAT,
                                        list(w.shape), w.tobytes(), raw=True))
        out = "M%d" % i if i < N_WEIGHTS - 1 else "Y"
        nodes.append(helper.make_node("MatMul", [prev, name], [out], name="mm%d" % i))
        prev = out
    graph = helper.make_graph(nodes, "g", [x], [y], inits)
    model = helper.make_model(graph, producer_name="test")
    model.opset_import[0].version = 17
    model.ir_version = 8
    external_data_helper.convert_model_to_external_data(
        model, all_tensors_to_one_file=True, location="w32.bin", size_threshold=0)
    onnx.save_model(model, str(tmp_path / "m32.onnx"))
    return tmp_path / "m32.onnx", _float32_weights()


def test_int8_streams_a_float32_weight_and_writes_the_scale(tmp_path, monkeypatch):
    """A float32 weight under int8 is quantized on its way into the trailer.

    The bytes must be exactly what the in-memory quantizer would write (per
    column amax / 127, two's-complement byte), the side table must call them
    INT8 with one byte per element, and the MatMul must carry the scale as its
    third input -- all without the weight ever becoming an array in RAM.
    """
    from onnx2vkop.inspect import ModelView

    src, weights = _model_with_external_float32_weights(tmp_path)
    monkeypatch.setenv("VKOP_EXTERNAL_BLOB_MB", "1")
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    monkeypatch.setenv("VKOP_STREAM_WEIGHTS", "1")
    converter = ModelConverter()
    dag = converter.parse_onnx_model(str(src), 1, quant="int8")
    converter.apply_optimizations(dag, _opts(quant="int8"))
    out = tmp_path / "s8.vkopbin"
    dag.save_to_binary(str(out))

    streamed = {n: e for n, e in dag.deferred_weights.items() if e.get("quant")}
    assert sorted(streamed) == ["W0", "W1", "W2"], sorted(dag.deferred_weights)
    for name, entry in streamed.items():
        assert entry["data_type"] == TensorProto.INT8, name
        assert entry["length"] == 64 * (ELEMS // 64) * 4, name
        assert entry["scale"] == name + "_scale", name

    view = ModelView(str(out))
    rows = {i["name"]: i for i in view.initializers()}
    blob = view.external_blob_trailer
    wanted = {n: w for n, w in zip(("W0", "W1", "W2"), weights)}
    with open(out, "rb") as f:
        for name, entry in streamed.items():
            w = wanted[name]
            scale = numpy.where(numpy.max(numpy.abs(w), axis=0) == 0, 1.0,
                                numpy.max(numpy.abs(w), axis=0) / 127.0)
            q = numpy.round(w / scale[None, :]).astype(numpy.int8)
            row = rows[name]
            # The side table spells the payload's own names ("int8"), not the
            # ONNX enum: the C++ reader keys on these strings, and vkop's
            # neutral spelling is what every other quantized row carries.
            assert row["name"] == name, row
            assert row["size"] == q.size, row
            assert tuple(entry["dims"]) == tuple(row["dims"]), row
            f.seek(blob + row["offset"])
            assert f.read(row["size"]) == q.tobytes(), name

            scale_row = rows[name + "_scale"]
            assert scale_row["name"] == name + "_scale", scale_row
            f.seek(blob + scale_row["offset"])
            got = numpy.frombuffer(f.read(scale_row["size"]), dtype=numpy.float32)
            numpy.testing.assert_allclose(got, scale.astype(numpy.float32),
                                          rtol=1e-6)


def test_int8_streams_a_float16_weight_too(tmp_path, monkeypatch):
    """The dtype every LLM export actually ships.**

    A float16 source used to take the pass-through branch even under `-q int8`:
    the payload rode into the trailer unchanged (silently unquantized, while
    the console said the model was int8), and any pass that reads the weight --
    the SwiGLU down-act fold reads all three of its weights as one tensor --
    died on a deferred tensor with no bytes. The row must instead carry
    `src_dtype=FLOAT16` and `data_type=INT8`, two source bytes per element in
    `length`, and one payload byte per element on disk.
    """
    src = _model_with_external_weights(tmp_path)
    monkeypatch.setenv("VKOP_EXTERNAL_BLOB_MB", "1")
    monkeypatch.setenv("VKOP_STREAM_WEIGHTS", "1")
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    converter = ModelConverter()
    dag = converter.parse_onnx_model(str(src), 1, quant="int8")
    converter.apply_optimizations(dag, _opts(quant="int8"))
    out = tmp_path / "s8h.vkopbin"
    dag.save_to_binary(str(out))

    streamed = {n: e for n, e in dag.deferred_weights.items() if e.get("quant")}
    assert sorted(streamed) == ["W0", "W1", "W2"], sorted(dag.deferred_weights)
    n_elems = 64 * (ELEMS // 64)
    for name, entry in streamed.items():
        assert entry["src_dtype"] == TensorProto.FLOAT16, name
        assert entry["data_type"] == TensorProto.INT8, name
        # length is the SOURCE extent (2 bytes/elem); the payload is 1/elem.
        assert entry["length"] == n_elems * 2, name
        assert entry["scale"] == name + "_scale", name

    # And the bytes on disk must be the quantized payload, not the fp16 source.
    from onnx2vkop.inspect import ModelView
    view = ModelView(str(out))
    rows = {i["name"]: i for i in view.initializers()}
    blob = view.external_blob_trailer
    src_model = onnx.load(str(src), load_external_data=True)
    wanted = {i.name: numpy_helper.to_array(i) for i in src_model.graph.initializer}
    with open(out, "rb") as f:
        for name, entry in streamed.items():
            w = wanted[name].astype(numpy.float32)
            amax = numpy.max(numpy.abs(w), axis=0)
            scale = numpy.where(amax == 0, 1.0, amax / 127.0)
            q = numpy.round(w / scale[None, :]).astype(numpy.int8)
            row = rows[name]
            assert row["size"] == q.size, (name, row["size"], q.size)
            f.seek(blob + row["offset"])
            assert f.read(row["size"]) == q.tobytes(), name


# --------------------------------------------------------------------------
# bfloat16 -- the dtype a bf16 checkpoint ships, and the one that silently
# took the pass-through branch until `quantizes` learned to accept it
# --------------------------------------------------------------------------

def _bf16_storage(values):
    """The uint16 storage a bfloat16 file holds for these floats.

    numpy has no bfloat16, so the value is built the way every bf16 checkpoint
    stores it: fp32 with the low mantissa half dropped, i.e. its high 16 bits.
    """
    f32 = numpy.asarray(values, dtype=numpy.float32)
    return (f32.view(numpy.uint32) >> 16).astype(numpy.uint16)


def _model_with_external_bf16_weights(tmp_path):
    """Same chain with bfloat16 weights -- what a bf16 checkpoint ships.

    The ONNX tensor is declared BFLOAT16 and its payload is the uint16 storage,
    so the converter sees exactly what it sees on a real MiniMax-H3 export.
    """
    rng = numpy.random.RandomState(0)
    weights = [rng.randn(64, ELEMS // 64).astype(numpy.float32)
               for _ in range(N_WEIGHTS)]
    x = helper.make_tensor_value_info("X", TensorProto.BFLOAT16, [1, 64])
    y = helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, [1, 64])
    nodes, inits, prev = [], [], "X"
    for i, w in enumerate(weights):
        name = "W%d" % i
        inits.append(helper.make_tensor(name, TensorProto.BFLOAT16,
                                        list(w.shape),
                                        _bf16_storage(w).tobytes(), raw=True))
        out = "M%d" % i if i < N_WEIGHTS - 1 else "Y"
        nodes.append(helper.make_node("MatMul", [prev, name], [out], name="mm%d" % i))
        prev = out
    graph = helper.make_graph(nodes, "g", [x], [y], inits)
    model = helper.make_model(graph, producer_name="test")
    model.opset_import[0].version = 17
    model.ir_version = 8
    external_data_helper.convert_model_to_external_data(
        model, all_tensors_to_one_file=True, location="wbf.bin", size_threshold=0)
    onnx.save_model(model, str(tmp_path / "mbf.onnx"))
    return tmp_path / "mbf.onnx", weights


@pytest.mark.parametrize("fmt", ["int8", "int4"])
def test_a_bfloat16_weight_is_quantized_on_the_way_out(tmp_path, monkeypatch, fmt):
    """Every weight in a bf16 checkpoint used to ride through unquantized.

    `prepare`'s `quantizes` predicate accepted FLOAT and FLOAT16 only, so a
    bf16 source took the pass-through branch: the row was written with
    `data_type=FLOAT16` and no `quant` key, the quantizer then skipped every
    deferred weight ("left in its source file, weight_stream builds the
    nibbles"), and both sides assumed the other would encode it. On the real
    MiniMax-H3 text encoder that produced an int4 artifact byte-identical to
    the fp16 one, reporting "Converted 0 tensors to int4 weight-only".

    The source dtype has to survive `_stream_entry`'s in-place FLOAT16 flip, or
    the reader would decode 2-byte bf16 rows as fp16 bit patterns.
    """
    src, weights = _model_with_external_bf16_weights(tmp_path)
    monkeypatch.setenv("VKOP_EXTERNAL_BLOB_MB", "1")
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    monkeypatch.setenv("VKOP_STREAM_WEIGHTS", "1")
    converter = ModelConverter()
    dag = converter.parse_onnx_model(
        str(src), 1, quant=fmt, group_size=64)
    converter.apply_optimizations(dag, _opts(quant=fmt))

    streamed = {n: e for n, e in dag.deferred_weights.items() if e.get("quant")}
    assert sorted(streamed) == ["W0", "W1", "W2"], sorted(dag.deferred_weights)
    for name, entry in streamed.items():
        # The row must describe the FILE (bf16, two bytes per element), not the
        # FLOAT16 the tensor was relabelled to.
        assert entry["src_dtype"] == TensorProto.BFLOAT16, name
        assert entry["length"] == 64 * (ELEMS // 64) * 2, name
        assert entry["scale"] == name + "_scale", name

    # And the codes must be the ones the exact bf16 values quantize to -- a
    # reader that treated the storage as fp16 would produce noise here. The
    # file holds bf16, so the reference is the source rounded to bf16 (the
    # low mantissa half dropped), not the fp32 random draw.
    from onnx2vkop import quant_payload
    w32 = {n: numpy.asarray(w, dtype=numpy.float32)
           for n, w in zip(("W0", "W1", "W2"), weights)}
    for name, entry in streamed.items():
        reader = quant_payload.WeightReader(entry, name)
        got = numpy.concatenate([b for _, b in reader.bands()], axis=0)
        want = ((w32[name].view(numpy.uint32) >> 16) << 16).view(numpy.float32)
        numpy.testing.assert_array_equal(got, want, name)


# --------------------------------------------------------------------------
# the failure modes, each of which has to be loud
# --------------------------------------------------------------------------

def test_content_dedup_cannot_merge_weightless_initializers():
    """The bug that made this necessary.

    With no bytes, two different 96 MB weights are equal to
    `eliminate_duplicate_initializer`. On text_encoder_tiny it collapsed 14
    distinct layer weights into 4. optimize_model now demotes external-payload
    initializers out of the graph for the passes, so nothing merges them and the
    dedup of the genuinely inline constants still happens.
    """
    def build(distinct):
        inits = []
        for i, name in enumerate(["Wa", "Wb"]):
            w = numpy.full((1024, 1024), distinct[i], dtype=numpy.float16)
            inits.append(helper.make_tensor(name, TensorProto.FLOAT16,
                                            list(w.shape), w.tobytes(), raw=True))
        nodes = [helper.make_node("MatMul", ["X", "Wa"], ["Ya"], name="ma"),
                 helper.make_node("MatMul", ["Ya", "Wb"], ["Y"], name="mb")]
        g = helper.make_graph(
            nodes, "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT16, [1, 1024])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [1, 1024])],
            inits)
        m = helper.make_model(g, producer_name="test")
        m.opset_import[0].version = 17
        m.ir_version = 8
        return m

    model = build([1.0, 2.0])
    # Spell the weights as external references with no bytes at all, which is
    # exactly what a pass sees after weight_stream deferred them.
    for init in model.graph.initializer:
        init.data_location = TensorProto.EXTERNAL
        e = init.external_data.add()
        e.key, e.value = "location", "nowhere.bin"
        e = init.external_data.add()
        e.key, e.value = "offset", "0"
        e = init.external_data.add()
        e.key, e.value = "length", str(1024 * 1024 * 2)
        init.raw_data = b""

    out = ONNXOptimizer.optimize_model(model, batch_size=1)
    names = sorted(i.name for i in out.graph.initializer)
    assert names == ["Wa", "Wb"], "distinct weights were merged: %s" % names


def test_to_array_guard_refuses_a_streamed_tensor():
    ws.install_guard()
    init = TensorProto()
    init.name = "Wg"
    init.data_type = TensorProto.FLOAT16
    init.dims.extend([4, 4])
    entry = init.external_data.add()
    entry.key, entry.value = "location", "w.bin"
    init.data_location = TensorProto.EXTERNAL
    with pytest.raises(ws.DeferredWeightError, match="Wg"):
        numpy_helper.to_array(init)
    # A tensor that is not deferred must keep decoding normally, guard or not.
    inline = helper.make_tensor("Wi", TensorProto.FLOAT16, [2],
                                numpy.array([1.5, 2.5], numpy.float16).tobytes(),
                                raw=True)
    assert numpy_helper.to_array(inline).tolist() == [1.5, 2.5]


def _deferred_init(dag, name, dims=(64, 16)):
    """An initializer in exactly the state weight_stream leaves a deferred one in."""
    init = TensorProto()
    init.name = name
    init.data_type = TensorProto.FLOAT16
    init.dims.extend(dims)
    length = dims[0] * dims[1] * 2
    for key, value in (("location", "w.bin"), ("offset", "0"),
                       ("length", str(length))):
        e = init.external_data.add()
        e.key, e.value = key, value
    init.data_location = TensorProto.EXTERNAL
    dag.initializers[name] = init
    dag.deferred_weights[name] = {
        "name": name, "location": "w.bin", "offset": 0, "length": length,
        "data_type": TensorProto.FLOAT16, "dims": tuple(dims), "consumers": 1,
    }
    return length


def _dag_with(deferred_names, referenced_by):
    dag = DAGBasedModel()
    for name in deferred_names:
        _deferred_init(dag, name)
    for node_name, inputs in referenced_by.items():
        n = Node("MatMul", node_name, {},
                 [{"name": i} for i in inputs], [{"name": node_name + "_out"}])
        dag.nodes[n.name] = n
    return dag


def test_verify_deferred_flags_a_weight_a_live_node_still_names():
    dag = _dag_with(["W0"], {"mm0": ["X", "GONE"]})
    del dag.initializers["W0"]
    del dag.deferred_weights["W0"]
    dag.deferred_weights["GONE"] = {
        "name": "GONE", "location": "w.bin", "offset": 0, "length": ELEMS * 2,
        "data_type": TensorProto.FLOAT16, "dims": (64, 16), "consumers": 1}
    with pytest.raises(ws.DeferredWeightError, match="GONE"):
        ws.verify_deferred(dag.deferred_weights, dag)


def test_verify_deferred_lets_a_pruned_weight_go():
    """A fusion that stopped reading a weight is a byte saving, not a bug."""
    dag = _dag_with(["W0"], {})
    ws.verify_deferred(dag.deferred_weights, dag)  # must not raise


def test_verify_deferred_flags_a_changed_tensor():
    dag = _dag_with(["W0"], {"mm0": ["X", "W0"]})
    dag.initializers["W0"].dims[1] = 8  # a pass rewrote the shape it promised
    with pytest.raises(ws.DeferredWeightError, match="changed while deferred"):
        ws.verify_deferred(dag.deferred_weights, dag)


def test_inline_blob_cannot_carry_a_streamed_weight(tmp_path, monkeypatch):
    monkeypatch.setenv("VKOP_EXTERNAL_BLOB_MB", "100000")
    monkeypatch.setenv("VKOP_STREAM_WEIGHTS", "1")
    monkeypatch.setenv("VKOP_STREAM_MIN_MIB", "0")
    src = _model_with_external_weights(tmp_path)
    converter = ModelConverter()
    dag = converter.parse_onnx_model(str(src), 1, quant="fp16")
    converter.apply_optimizations(dag, _opts())
    assert dag.deferred_weights, "the test model must exercise the deferred path"
    with pytest.raises(ws.DeferredWeightError, match="external-blob-mb"):
        dag.save_to_binary(str(tmp_path / "x.vkopbin"))


def test_write_payload_refuses_a_short_source_file(tmp_path):
    entry = {"name": "W", "location": "w.bin", "offset": 0, "length": 4096,
             "data_type": TensorProto.FLOAT16, "dims": (64, 32), "consumers": 1}
    (tmp_path / "w.bin").write_bytes(b"\x00" * 1024)
    with pytest.raises(ws.DeferredWeightError, match="runs out"):
        ws.write_payload(entry, open(tmp_path / "out.bin", "wb"), str(tmp_path))


def test_payload_copy_is_byte_faithful(tmp_path):
    """A payload at a non-zero offset must land whole, with no neighbours."""
    payload = numpy.arange(1 << 16, dtype=numpy.float16).tobytes()
    (tmp_path / "w.bin").write_bytes(b"pad!" + payload)
    entry = {"name": "W", "location": "w.bin", "offset": 4,
             "length": len(payload), "data_type": TensorProto.FLOAT16,
             "dims": (1, len(payload)), "consumers": 1}
    out = tmp_path / "out.bin"
    with open(out, "wb") as f:
        assert ws.write_payload(entry, f, str(tmp_path)) == len(payload)
    assert out.read_bytes() == payload


def test_source_read_path_is_the_plain_location_when_the_files_differ(
        tmp_path):
    entry = {"name": "W", "location": "w.bin", "offset": 0, "length": 8,
             "data_type": TensorProto.FLOAT16, "dims": (4, 1), "consumers": 1}
    (tmp_path / "w.bin").write_bytes(b"\x00" * 8)
    with open(tmp_path / "out.bin", "wb") as f:
        assert ws.source_read_path(entry, f, str(tmp_path)) == str(
            tmp_path / "w.bin")


def test_in_place_guard_pins_only_a_source_that_is_the_destination(tmp_path):
    target = tmp_path / "m.vkopbin"
    target.write_bytes(b"\x00" * 16)
    (tmp_path / "other.bin").write_bytes(b"\x00" * 8)
    deferred = {
        "A": {"name": "A", "location": "m.vkopbin", "offset": 0, "length": 8},
        "B": {"name": "B", "location": "other.bin", "offset": 0, "length": 8},
    }
    with ws.InPlaceSourceGuard.open(deferred, str(target)) as g:
        assert g.active
        assert str(target.resolve()) in g.paths
        assert len(g.paths) == 1        # other.bin is not the destination
    assert not g.active


def test_source_read_path_keeps_an_in_place_reconversion_readable(tmp_path):
    """`onnx2vkop -i m.onnx -o m.vkopbin` whose weights already live in that
    .vkopbin: the writer would truncate the file the reader is seeking in."""
    payload = numpy.arange(4096, dtype=numpy.float16).tobytes()
    target = tmp_path / "m.vkopbin"
    target.write_bytes(b"pad!" + payload)
    entry = {"name": "W", "location": "m.vkopbin", "offset": 4,
             "length": len(payload), "data_type": TensorProto.FLOAT16,
             "dims": (1, len(payload) // 2), "consumers": 1}
    # The guard must be taken before the truncating open -- exactly the order
    # save_to_binary uses.
    with ws.InPlaceSourceGuard.open({"W": entry}, str(target)):
        with open(target, "wb") as f:      # truncates to 0 -- the hazard
            assert ws.write_payload(entry, f, str(tmp_path)) == len(payload)
    assert target.read_bytes() == payload  # read side still saw the old bytes


def test_in_place_reconversion_of_a_quantizing_entry_survives(tmp_path):
    """Same hazard on the WeightReader path (_write_quantized -> bands())."""
    src = numpy.arange(64, dtype=numpy.float32).reshape(8, 8)
    payload = src.tobytes()
    target = tmp_path / "m.vkopbin"
    target.write_bytes(payload)
    entry = {"name": "W", "location": "m.vkopbin", "offset": 0,
             "length": len(payload), "data_type": TensorProto.FLOAT,
             "dims": (8, 8), "consumers": 1, "quant": "int8",
             "scale_values": numpy.ones(8, dtype=numpy.float32)}
    with ws.InPlaceSourceGuard.open({"W": entry}, str(target)):
        with open(target, "wb") as f:
            written = ws.write_payload(entry, f, str(tmp_path))
    assert written == 64                    # one byte per element, 8x8
    assert len(target.read_bytes()) == 64


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
