"""Combining sibling MatMuls into one product + Split.

A transformer layer's q/k/v (and a SwiGLU pair's gate/up) read the SAME
normalized hidden state and differ only in their weight. Three dispatches that
share their input read become one wide GEMM, and the Split that separates the
outputs writes the SAME tensor names the individual MatMuls wrote, so no
consumer is rewired.

The failure mode this pass can have is a SILENT one: if the merged weight's
column order and the Split's `split` list disagree, every slice is misaligned
and the model computes a different function, with no error anywhere. The tests
below pin that alignment, plus every refusal that keeps the pass from producing
a different product.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import CombineParallelMatMulPass

F, F16, I64 = TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.INT64
K = 8


def t(name, shape, dtype=F):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def build(widths=(("q", 4), ("k", 3), ("v", 5)), dtype=F, seed=0,
          attrs=None, weights_are_inits=True):
    """Three MatMuls over one activation, each read by a Relu."""
    rng = np.random.default_rng(seed)
    m = DAGBasedModel()
    m.inputs = [t("X", [1, K], dtype)]
    arrays = {}
    for name, w in widths:
        arr = rng.standard_normal((K, w)).astype(np.float64).astype(
            {F: np.float32, F16: np.float16}[dtype])
        arrays[name] = arr
        if weights_are_inits:
            m.initializers[f"W{name}"] = numpy_helper.from_array(arr, f"W{name}")
        m.nodes[name] = Node(
            "MatMul", name, dict(attrs or {}),
            [t("X", [1, K], dtype), t(f"W{name}", [K, w], dtype)],
            [t(f"Y{name}", [1, w], dtype)])
        m.nodes[f"c{name}"] = Node(
            "Relu", f"c{name}", {}, [t(f"Y{name}", [1, w], dtype)],
            [t(f"A{name}", [1, w], dtype)])
    m.outputs = [t(f"A{name}", [1, w], dtype) for name, w in widths]
    m.build_dependencies()
    return m, arrays


def only(m, op_type):
    return [n for n in m.nodes.values() if n.op_type == op_type]


def merged_array(m):
    (name,) = [k for k in m.initializers if k.endswith("_merged")]
    return numpy_helper.to_array(m.initializers[name])


def test_qkv_becomes_one_matmul_and_a_split():
    m, arrays = build()
    assert CombineParallelMatMulPass().apply(m) == 1
    assert len(only(m, "MatMul")) == 1
    assert len(only(m, "Split")) == 1
    merged = merged_array(m)
    assert merged.shape == (K, 12)


def test_the_column_order_matches_the_split_widths():
    """The silent failure. The merge orders its columns by the group's node
    names; the Split must list the widths in that SAME order, or every slice
    after the first decodes as the wrong projection's weight."""
    m, arrays = build()
    CombineParallelMatMulPass().apply(m)
    split = only(m, "Split")[0]
    widths = split.attributes["split"]
    out_names = [o["name"] for o in split.outputs]
    merged = merged_array(m)
    pos = 0
    seen = {}
    for name, w in zip(out_names, widths):
        seen[name] = merged[:, pos:pos + w]
        pos += w
    assert pos == merged.shape[1]
    # Each declared slice is exactly the original projection's weight.
    for nm, arr in arrays.items():
        want = arr.astype(merged.dtype)
        got = seen[f"Y{nm}"]
        assert np.array_equal(got, want), f"slice for /{nm} is misaligned"


def test_the_consumers_keep_reading_the_same_tensor_names():
    """No consumer is rewired: the Split writes the names the MatMuls wrote."""
    m, _ = build()
    before = {c.name: [i["name"] for i in c.inputs] for c in m.nodes.values()}
    CombineParallelMatMulPass().apply(m)
    after = {c.name: [i["name"] for i in c.inputs] for c in m.nodes.values()}
    for name in ("cq", "ck", "cv"):
        assert after[name] == before[name]


def test_the_per_projection_weights_are_dropped():
    """They are read only by the MatMuls being replaced, so the merged payload
    takes their place rather than sitting next to them."""
    m, _ = build()
    CombineParallelMatMulPass().apply(m)
    assert sorted(m.initializers) == ["k_merged"]


def test_a_bias_or_transpose_attribute_is_not_merged():
    """`transB`, `col_bias`, `epi_bias` all change what the operand means; a
    merged weight has one orientation and one epilogue."""
    for attr in ({"transB": 1}, {"col_bias": 1}):
        m, _ = build(attrs=attr)
        assert CombineParallelMatMulPass().apply(m) == 0
        assert len(only(m, "MatMul")) == 3


def test_a_quantized_four_input_matmul_is_not_merged():
    """A weight-only payload carries a scale table as a third input; merging two
    of those means re-deriving one table from two, which is a quantization pass's
    job (`Quantizer`), not a layout pass's."""
    m, arrays = build()
    for name, w in (("q", 4), ("k", 3), ("v", 5)):
        n = m.nodes[name]
        n.inputs = n.inputs + [t(f"S{name}", [w])]
        m.initializers[f"S{name}"] = numpy_helper.from_array(
            np.ones(w, np.float32), f"S{name}")
    m.build_dependencies()
    assert CombineParallelMatMulPass().apply(m) == 0
    assert len(only(m, "MatMul")) == 3


def test_a_two_element_group_merges():
    """A SwiGLU gate/up pair is two MatMuls, so the group size is not fixed at
    three. The consumer tree differs (Sigmoid on gate, Mul on up); only the
    shared activation and the weight layout matter."""
    m, arrays = build(widths=(("gate", 4), ("up", 4)))
    assert CombineParallelMatMulPass().apply(m) == 1
    assert len(only(m, "MatMul")) == 1
    assert len(only(m, "Split")) == 1


def test_the_blob_cap_admits_a_real_gate_up_pair():
    """The cap has to be sized from the case it exists for.

    A 2B model's gate/up pair at K=2048, N=6144 each is 2 * 24 MiB in fp16. A
    32 MiB cap dropped every such pair while letting the 16 MiB qkv triples
    through -- measured on llm.onnx as "28 merged, 56 left". This pins the
    scale so a smaller cap cannot come back silently.
    """
    k, n = 2048, 6144
    m = DAGBasedModel()
    m.inputs = [t("X", [1, k], F16)]
    for name in ("gate", "up"):
        m.initializers[f"W{name}"] = numpy_helper.from_array(
            np.zeros((k, n), np.float16), f"W{name}")
        m.nodes[name] = Node("MatMul", name, {},
                             [t("X", [1, k], F16),
                              t(f"W{name}", [k, n], F16)],
                             [t(f"Y{name}", [1, n], F16)])
        m.nodes[f"c{name}"] = Node("Relu", f"c{name}", {},
                                   [t(f"Y{name}", [1, n], F16)],
                                   [t(f"A{name}", [1, n], F16)])
    m.outputs = [t("Agate", [1, n], F16), t("Aup", [1, n], F16)]
    m.build_dependencies()
    assert CombineParallelMatMulPass().apply(m) == 1, (
        "a 48 MiB gate/up merge is the case the cap must admit")


def test_a_single_consumer_is_left_alone():
    """One MatMul over an activation is not a group; emitting a Split around it
    would add a dispatch and change nothing."""
    m, _ = build(widths=(("q", 4),))
    assert CombineParallelMatMulPass().apply(m) == 0
    assert len(only(m, "MatMul")) == 1
    assert not only(m, "Split")


def test_mismatched_dtypes_are_not_merged():
    """One merged payload has one dtype; a mixed group would have to convert
    one side, and the Split would have to emit two widths."""
    m, _ = build(widths=(("q", 4), ("k", 3)))
    m.initializers["Wk"] = numpy_helper.from_array(
        np.zeros((K, 3), np.float16), "Wk")
    assert CombineParallelMatMulPass().apply(m) == 0


def test_a_non_initializer_weight_is_not_merged():
    """A weight the pipeline cannot read by value cannot be concatenated.

    The remaining pair may still merge with each other -- that is the pass
    working, not a leak: what must never happen is a merged payload whose one
    member was a live tensor.
    """
    m, _ = build()
    m.initializers.pop("Wk")
    CombineParallelMatMulPass().apply(m)
    split = only(m, "Split")
    if split:
        assert "Yk" not in [o["name"] for o in split[0].outputs]
        assert m.nodes["k"].op_type == "MatMul"


def test_a_graph_output_of_a_projection_is_not_merged():
    """A graph output's shape is the artifact's contract; Split would have to
    reproduce it exactly, and the graph declared it, not this pass."""
    m, _ = build()
    m.outputs.append(t("Yq", [1, 4]))
    assert CombineParallelMatMulPass().apply(m) == 0


def test_the_output_width_must_match_the_weight():
    """If the node's declared output width is not the weight's, the Split's
    `split` list and the consumers' view disagree about slice boundaries."""
    m, _ = build()
    m.nodes["q"].outputs[0]["shape"] = [1, 7]  # weight is [K, 4]
    m.build_dependencies()
    assert CombineParallelMatMulPass().apply(m) == 0


def test_a_deferred_weight_is_skipped_without_raising():
    """In a streaming conversion the weights are left in their external file
    (`dag_model.deferred_weights`) and have no bytes to concatenate. The pass
    must skip those groups silently rather than raising DeferredWeightError and
    being rolled back (with a traceback) every optimizer round."""
    m, _ = build()
    m.deferred_weights = {"Wq": {"src": "x", "offset": 0, "nbytes": 0}}
    # It must not raise: the remaining k/v pair may still merge, but the
    # deferred q projection stays on its own.
    CombineParallelMatMulPass().apply(m)
    assert "q" in m.nodes and m.nodes["q"].op_type == "MatMul"
    split = only(m, "Split")
    if split:
        out_names = [o["name"] for o in split[0].outputs]
        assert "Yq" not in out_names
