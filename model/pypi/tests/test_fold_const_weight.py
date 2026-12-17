"""Weight-space constant folding.

`ConstantFolder` (the ONNX-level folder) only folds a node whose inputs are ALL
already known constants, and it refuses to materialize a result above 1 MiB.
A weight-norm expression is exactly the case those two rules leave on the floor:

    W = Mul(weight_v, Div(weight_g, ReduceL2(weight_v, axes)))

Every PyTorch `weight_norm` / `parametrize` export writes this out, and the
MiniMax-H3 audio VAE decoder is 135 of them over 232 MiB of weights: 135
ReduceL2 + 135 Div + 135 Mul stayed live, re-reading the weights three times per
forward pass, and every Conv saw a NON-CONSTANT weight -- so `fuse_conv_bn`
skipped it, `ConvWeightLayoutPass` annotated nothing, and quantization could not
read it.

The tests below pin the contract, which is entirely fail-closed:
  * only ops this pass can evaluate EXACTLY take part (no Shape -- its value is
    a runtime shape);
  * an island may not read a graph input or write a graph output;
  * the boundary name is kept, so consumers are not rewired, and their recorded
    shape is refreshed;
  * the fold may not grow the blob, which is what keeps it from materializing an
    `Expand` of a 12-byte filter into a Conv-sized weight.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import ConstWeightFoldPass

F, F16, I64 = TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.INT64


def t(name, shape, dtype=F):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def init(m, name, arr):
    m.initializers[name] = numpy_helper.from_array(np.asarray(arr), name)


def weight_norm_model(V, G, dtype=F, weight_name="W"):
    """The weight_norm expression as the VAE decoder exports it.

    `V` is `weight_v` (a Conv kernel [O, I, K]), `G` is `weight_g` (=[O, 1, 1]).
    The export normalizes over every axis but the output channel, so the norm is
    a plain reduce over axes [1, 2] of the ORIGINAL shape -- no Reshape, and
    ReduceL2's axes arrive as an initializer input (`val_33` in the ONNX), which
    is the part `ConstantFolder` could not follow.
    """
    m = DAGBasedModel()
    axes = [1, 2]
    norm_shape = [int(V.shape[0])] + [1] * (V.ndim - 1)
    init(m, "wv", V)
    init(m, "wg", G)
    init(m, "axes", np.array(axes, dtype=np.int64))
    m.nodes["norm"] = Node("ReduceL2", "norm",
                           {"keepdims": 1},
                           [t("wv", V.shape, dtype), t("axes", [2], I64)],
                           [t("n", norm_shape, dtype)])
    m.nodes["div"] = Node("Div", "div", {},
                          [t("wg", G.shape, dtype), t("n", norm_shape, dtype)],
                          [t("d", norm_shape, dtype)])
    m.nodes["mul"] = Node("Mul", "mul", {},
                          [t("wv", V.shape, dtype), t("d", norm_shape, dtype)],
                          [t(weight_name, V.shape, dtype)])
    # A consumer that reads the weight as a MatMul's B operand.
    m.nodes["mm"] = Node("MatMul", "mm", {"transB": 1},
                         [t("x", [1, int(V.size // V.shape[-1])], dtype),
                          t(weight_name, V.shape, dtype)],
                         [t("y", [1, int(V.shape[-1])], dtype)])
    m.inputs = [t("x", [1, int(V.size // V.shape[-1])], dtype)]
    m.outputs = [t("y", [1, int(V.shape[-1])], dtype)]
    m.build_dependencies()
    return m


def apply(m):
    ConstWeightFoldPass().apply(m)
    return m


def numpy_weight_norm(V, G):
    """`V * (G / ||V||)` over axes 1.., in the dtype the graph declares."""
    n = np.sqrt(np.sum(np.square(V.astype(np.float64)), axis=(1, 2),
                       keepdims=True))
    return (V * (G / n)).astype(V.dtype)


def test_weight_norm_expression_becomes_one_initializer():
    rng = np.random.default_rng(0)
    V = rng.standard_normal((8, 4, 3)).astype(np.float32)
    G = rng.standard_normal((8, 1, 1)).astype(np.float32)
    m = weight_norm_model(V, G)
    folded = ConstWeightFoldPass().apply(m)
    assert folded == 1, "the four-node weight-norm expression is one island"
    # Every island node is gone, and the consumer still reads the SAME name.
    assert [n for n in m.nodes if n != "mm"] == []
    assert "W" in m.initializers
    got = numpy_helper.to_array(m.initializers["W"])
    want = numpy_weight_norm(V, G)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-6, atol=1e-7), np.abs(got - want).max()
    # The sources were only read by the island, so they are gone: the blob can
    # only shrink.
    for gone in ("wv", "wg", "rs_shape"):
        assert gone not in m.initializers


def test_the_consumer_input_entry_is_not_rewired_but_its_shape_is_refreshed():
    """Consumers are not touched: the boundary value lands under the same name.

    A rewritten operand would be a new edge the rest of the pipeline has to
    re-derive (a MatMul's B slot, a Conv's weight slot); keeping the name means
    the fold is invisible to every later pass except for the value.
    """
    V = np.arange(24, dtype=np.float32).reshape(4, 3, 2) + 1.0
    G = np.ones((4, 1, 1), dtype=np.float32)
    m = weight_norm_model(V, G)
    before = m.nodes["mm"].inputs[1]["name"]
    apply(m)
    after = m.nodes["mm"].inputs[1]
    assert after["name"] == before == "W"
    assert after["shape"] == list(numpy_weight_norm(V, G).shape)


def test_expand_uses_the_BROADCAST_shape_not_the_target_shape():
    """ONNX `Expand(x, target)` broadcasts x's shape WITH the target.

    `Expand([1,1,12], [512,1,1])` is `[512,1,12]`, not `[512,1,1]`. Every one of
    the audio VAE's 254 depthwise filters is this exact shape, and the two forms
    are not interchangeable: using the target directly raised (so the island
    stayed live and 254 Conv weights were invisible to layout/quantization), and
    where the ranks happened to align it produced a WRONG value silently.
    """
    rng = np.random.default_rng(4)
    filt = rng.standard_normal((1, 1, 12)).astype(np.float32)
    m = DAGBasedModel()
    init(m, "filter", filt)
    init(m, "target", np.array([512, 1, 1], dtype=np.int64))
    m.nodes["ex"] = Node("Expand", "ex", {},
                         [t("filter", [1, 1, 12]), t("target", [3], I64)],
                         [t("W", [512, 1, 12])])
    m.nodes["conv"] = Node("ConvTranspose", "conv",
                           {"group": 512, "strides": [2]},
                           [t("pad", [1, 512, 1, 4]), t("W", [512, 1, 12])],
                           [t("o", [1, 512, 1, 8])])
    m.inputs = [t("pad", [1, 512, 1, 4])]
    m.outputs = [t("o", [1, 512, 1, 8])]
    m.build_dependencies()
    folded = ConstWeightFoldPass().apply(m)
    assert folded == 1, "the Expand into a Conv weight slot must fold"
    W = numpy_helper.to_array(m.initializers["W"])
    assert W.shape == (512, 1, 12), (
        "the result is the broadcast of (1,1,12) and (512,1,1)")
    assert np.allclose(W[:, 0, :], np.broadcast_to(filt[:, 0, :], (512, 12)))


def test_a_graph_input_ends_the_island():
    """An island may not read runtime data: `x` is a graph input, so the Mul
    that consumes it is not a constant."""
    rng = np.random.default_rng(1)
    V = rng.standard_normal((4, 2, 2)).astype(np.float32)
    m = DAGBasedModel()
    init(m, "wv", V)
    init(m, "s", np.array([2.0], dtype=np.float32))
    m.nodes["mul"] = Node("Mul", "mul", {}, [t("x", [4, 4]), t("s", [1])],
                          [t("y", [4, 4])])
    m.nodes["mm"] = Node("MatMul", "mm", {"transB": 1},
                         [t("y", [4, 4]), t("wv", V.shape)],
                         [t("o", [4, 2])])
    m.inputs = [t("x", [4, 4])]
    m.outputs = [t("o", [4, 2])]
    m.build_dependencies()
    apply(m)
    assert "mul" in m.nodes, "a Mul over a graph input is not constant"
    assert "wv" in m.initializers


def test_shape_is_not_folded():
    """`Shape`'s value is a runtime shape, not a constant, even when its input
    is one (an initializer's shape is technically constant, but this pass does
    not claim it -- ConstantFolder's shape chain owns that, and a double fold
    would fight it)."""
    m = DAGBasedModel()
    init(m, "wv", np.zeros((4, 2, 2), dtype=np.float32))
    m.nodes["sh"] = Node("Shape", "sh", {}, [t("wv", [4, 2, 2])],
                         [t("s", [3], I64)])
    m.nodes["mul"] = Node("Mul", "mul", {}, [t("x", [3]), t("s", [3], I64)],
                          [t("y", [3])])
    m.inputs = [t("x", [3])]
    m.outputs = [t("y", [3], I64)]
    m.build_dependencies()
    apply(m)
    assert "sh" in m.nodes


def test_a_small_widening_expand_INTO_A_WEIGHT_SLOT_is_folded():
    """A 3-element filter Expanded to a depthwise `[64, 32, 3]` kernel is
    SMALLER than 1 MiB, so the weight-slot exception takes it.

    This is the case the exception exists for: a weight the pipeline can only
    see as a computed tensor is invisible to layout annotation and to
    quantization. Paying 24 KiB to turn 254 such Convs in the H3 audio VAE into
    nodes with a readable weight is the trade the exception records.
    """
    m = DAGBasedModel()
    init(m, "filter", np.array([1.0, 2.0, 3.0], dtype=np.float32))
    init(m, "target", np.array([4, 2, 3], dtype=np.int64))
    m.nodes["ex"] = Node("Expand", "ex", {},
                         [t("filter", [3]), t("target", [3], I64)],
                         [t("W", [4, 2, 3])])
    m.nodes["conv"] = Node("Conv", "conv", {"group": 1},
                           [t("x", [1, 4, 1, 8]), t("W", [4, 2, 3])],
                           [t("o", [1, 2, 1, 6])])
    m.inputs = [t("x", [1, 4, 1, 8])]
    m.outputs = [t("o", [1, 2, 1, 6])]
    m.build_dependencies()
    folded = ConstWeightFoldPass().apply(m)
    assert folded == 1
    assert "ex" not in m.nodes
    W = numpy_helper.to_array(m.initializers["W"])
    assert W.shape == (4, 2, 3)
    assert np.array_equal(W[0, 0], np.array([1.0, 2.0, 3.0], np.float32))


def test_a_weight_slot_fold_above_the_cap_is_refused():
    """The exception is capped at 1 MiB: a weight-SIZED materialization is not a
    small broadcast, and duplicating it would double the blob."""
    m = DAGBasedModel()
    # 4 * 65536 * 4 bytes = 1 MiB exactly, over the cap once it is one element
    # bigger than a filter-scale broadcast.
    n_src = 1024
    src = np.ones(n_src, dtype=np.float32)
    init(m, "filter", src)
    init(m, "target", np.array([2 * 1024, n_src], dtype=np.int64))
    m.nodes["ex"] = Node("Expand", "ex", {},
                         [t("filter", [n_src]), t("target", [2], I64)],
                         [t("W", [2 * 1024, n_src])])
    m.nodes["mm"] = Node("MatMul", "mm", {"transB": 1},
                         [t("x", [1, 2 * 1024]), t("W", [2 * 1024, n_src])],
                         [t("y", [1, n_src])])
    m.inputs = [t("x", [1, 2 * 1024])]
    m.outputs = [t("y", [1, n_src])]
    m.build_dependencies()
    apply(m)
    assert "ex" in m.nodes, "an 8 MiB weight-slot result is not a broadcast"


def test_a_shared_and_oversized_source_keeps_the_fold_from_growing_the_blob():
    """weight_v is read by a second consumer outside the island AND the result
    is above the weight-slot cap.

    Nothing can be freed (weight_v survives) and the weight-slot exception does
    not reach this size, so nothing applies: folding would duplicate 4 MiB. That
    is the conservative answer, and it is what keeps "a fold never doubles a
    weight" true. (A SMALL shared weight does fold -- the exception exists so a
    computable weight always becomes readable; see the cap test above.)
    """
    rng = np.random.default_rng(2)
    V = rng.standard_normal((64, 65, 64)).astype(np.float32)  # > 1 MiB
    G = np.ones((64, 1, 1), dtype=np.float32)
    m = weight_norm_model(V, G)
    # A second reader of weight_v, outside the island.
    m.nodes["other"] = Node("MatMul", "other", {"transB": 1},
                            [t("z", [1, 64 * 64]), t("wv", V.shape)],
                            [t("o2", [1, 64])])
    m.inputs.append(t("z", [1, 64 * 64]))
    m.outputs.append(t("o2", [1, 64]))
    m.build_dependencies()
    apply(m)
    assert "wv" in m.initializers, "weight_v is still read by 'other'"
    assert "W" not in m.initializers, (
        "a 1 MiB duplicate is not a broadcast; the blob-size rule must refuse")


def test_a_boundary_that_is_a_graph_output_is_refused():
    """The artifact's I/O contract pins a graph output's name; materializing the
    island would delete the producer that writes it."""
    m = DAGBasedModel()
    init(m, "a", np.array([1.0, 2.0], dtype=np.float32))
    init(m, "b", np.array([3.0, 4.0], dtype=np.float32))
    m.nodes["mul"] = Node("Mul", "mul", {}, [t("a", [2]), t("b", [2])],
                          [t("y", [2])])
    m.inputs = []
    m.outputs = [t("y", [2])]
    m.build_dependencies()
    apply(m)
    assert "mul" in m.nodes


def test_a_slice_of_an_unshared_table_folds_and_drops_the_table():
    """The weight-side slice case: a big table read only by the island is
    replaced by its slice, so a 2 KiB table becomes 128 B and the Slice op is
    gone. (A table with a SECOND reader outside the island is refused by the
    blob-size rule -- the slice would be added while nothing could be freed.
    That is deliberate: see the module docstring.)"""
    rng = np.random.default_rng(3)
    T = rng.standard_normal((64, 8)).astype(np.float32)
    m = DAGBasedModel()
    init(m, "table", T)
    init(m, "starts", np.array([0], dtype=np.int64))
    init(m, "ends", np.array([4], dtype=np.int64))
    m.nodes["sl"] = Node("Slice", "sl", {},
                         [t("table", T.shape),
                          t("starts", [1], I64), t("ends", [1], I64)],
                         [t("W", [4, 8])])
    m.nodes["mm"] = Node("MatMul", "mm", {"transB": 1},
                         [t("x", [1, 4]), t("W", [4, 8])], [t("y", [1, 8])])
    m.inputs = [t("x", [1, 4])]
    m.outputs = [t("y", [1, 8])]
    m.build_dependencies()
    folded = ConstWeightFoldPass().apply(m)
    assert folded == 1
    assert "sl" not in m.nodes
    assert "table" not in m.initializers, "only the island read it"
    assert np.allclose(numpy_helper.to_array(m.initializers["W"]), T[:4])


def test_an_island_with_no_consumer_outside_is_left_to_the_liveness_prune():
    """Nothing outside reads it: materializing its bytes would only add them to
    the blob, and the dead-node sweep removes the island anyway."""
    m = DAGBasedModel()
    init(m, "a", np.array([1.0, 2.0], dtype=np.float32))
    init(m, "b", np.array([3.0, 4.0], dtype=np.float32))
    m.nodes["mul"] = Node("Mul", "mul", {}, [t("a", [2]), t("b", [2])],
                          [t("dead", [2])])
    m.nodes["keep"] = Node("Mul", "keep", {}, [t("x", [2]), t("y", [2])],
                           [t("o", [2])])
    m.inputs = [t("x", [2]), t("y", [2])]
    m.outputs = [t("o", [2])]
    m.build_dependencies()
    apply(m)
    assert "mul" in m.nodes
    assert "dead" not in m.initializers


def test_a_division_of_integers_keeps_the_declared_dtype():
    """The DAG's entries record a dtype; numpy promotes int/int to float64, and
    a float64 initializer is rejected downstream ("unrecognized dtype"). The
    boundary is cast back to what the consumer's entry declares."""
    m = DAGBasedModel()
    init(m, "a", np.array([4, 9], dtype=np.int64))
    init(m, "b", np.array([2, 3], dtype=np.int64))
    m.nodes["div"] = Node("Div", "div", {}, [t("a", [2], I64), t("b", [2], I64)],
                          [t("q", [2], I64)])
    m.nodes["add"] = Node("Add", "add", {}, [t("x", [2], I64), t("q", [2], I64)],
                          [t("o", [2], I64)])
    m.inputs = [t("x", [2], I64)]
    m.outputs = [t("o", [2], I64)]
    m.build_dependencies()
    apply(m)
    q = numpy_helper.to_array(m.initializers["q"])
    assert q.dtype == np.int64


def test_conv_bias_slot_is_a_weight_slot():
    """The Conv bias (input 2) is a weight slot too: a small constant feeding
    it must materialize as an initializer even when the fold cannot pay for
    itself. The audio VAE feeds 127 Conv biases through Cast -> Expand of a
    scalar zero; those stayed as computed tensors and every Conv then lost its
    layout annotation and quantization."""
    m = DAGBasedModel()
    init(m, "zero", np.array([0.0], dtype=np.float32))
    init(m, "target", np.array([16], dtype=np.int64))
    m.nodes["ex"] = Node("Expand", "ex", {},
                         [t("zero", [1]), t("target", [1], I64)],
                         [t("bias", [16])])
    m.nodes["conv"] = Node("Conv", "conv", {"group": 1},
                           [t("x", [1, 16, 1, 8]), t("W", [16, 1, 3]),
                            t("bias", [16])],
                           [t("o", [1, 16, 1, 6])])
    m.initializers["W"] = numpy_helper.from_array(
        np.ones((16, 1, 3), dtype=np.float32), "W")
    m.inputs = [t("x", [1, 16, 1, 8])]
    m.outputs = [t("o", [1, 16, 1, 6])]
    m.build_dependencies()
    folded = ConstWeightFoldPass().apply(m)
    assert folded == 1
    assert "ex" not in m.nodes
    bias = numpy_helper.to_array(m.initializers["bias"])
    assert bias.shape == (16,)
    assert np.array_equal(bias, np.zeros(16, dtype=np.float32))


def test_an_empty_optional_input_is_fail_closed():
    """ONNX spells an omitted optional input as "". Dropping it from the
    operand list shifts every positional decode: Clip(x, "", max) would turn
    into Clip(x, min=max). The island must stay live instead of folding to a
    wrong constant."""
    m = DAGBasedModel()
    init(m, "w", np.array([-2.0, 3.0], dtype=np.float32))
    init(m, "hi", np.array([1.0], dtype=np.float32))
    m.nodes["clip"] = Node("Clip", "clip", {},
                           [t("w", [2]), t("", [], F), t("hi", [1])],
                           [t("wc", [2])])
    m.nodes["add"] = Node("Add", "add", {},
                          [t("x", [2]), t("wc", [2])],
                          [t("y", [2])])
    m.inputs = [t("x", [2])]
    m.outputs = [t("y", [2])]
    m.build_dependencies()
    apply(m)
    assert "clip" in m.nodes, "a placeholder input must not be folded"
    assert "wc" not in m.initializers


def test_a_constant_node_input_is_folded():
    """A Constant node is a constant source: an island reading one must fold,
    not be refused because the evaluable sweep skips Constant nodes."""
    m = DAGBasedModel()
    m.nodes["cst"] = Node("Constant", "cst",
                          {"value": np.array([2.0, 4.0], dtype=np.float32)},
                          [], [t("cv", [2])])
    init(m, "s", np.array([3.0, 5.0], dtype=np.float32))
    m.nodes["mul"] = Node("Mul", "mul", {},
                          [t("cv", [2]), t("s", [2])], [t("W", [2])])
    m.nodes["add"] = Node("Add", "add", {},
                          [t("x", [2]), t("W", [2])], [t("y", [2])])
    m.inputs = [t("x", [2])]
    m.outputs = [t("y", [2])]
    m.build_dependencies()
    folded = ConstWeightFoldPass().apply(m)
    assert folded == 1
    assert "mul" not in m.nodes
    assert np.array_equal(numpy_helper.to_array(m.initializers["W"]),
                          np.array([6.0, 20.0], dtype=np.float32))
