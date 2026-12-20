"""fold_deepstack_scatter, fold_scatter_rows_add and fold_nonzero_transpose_squeeze."""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F16 = TensorProto.FLOAT16
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


def td(name, shape, dtype=F16):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def run(m, match, fold):
    hits = match(m)
    for h in hits:
        fold(m, h)
    return len(hits)


# ---------------- deepstack ----------------

def deepstack_graph(
    scatter_data="X", gather_data="X", add_extra_consumer=False,
    scatter_reduction=None, data_rank=2, scatter_axis=0,
    expand_src="idx", emb_shape=(-1, 2048), gather_out_graph_output=False,
    add_attrs=None,
):
    m = DAGBasedModel()
    m.inputs = [td("X", [-1, 2048]), td("deepstack_embeds_0", emb_shape)]
    m.initializers["u_axes"] = numpy_helper.from_array(
        np.array([1], dtype=np.int64), "u_axes")

    data_shape = [-1, 2048] if data_rank == 2 else [-1, 1, 2048]
    s_attrs = {"axis": scatter_axis}
    if scatter_reduction is not None:
        s_attrs["reduction"] = scatter_reduction

    m.nodes["nonzero"] = Node("NonZero", "nonzero", {},
                              [td("mask", [-1], BOOL)],
                              [td("idx", [-1], I64)])
    m.nodes["unsq"] = Node("Unsqueeze", "unsq", {},
                           [td("idx", [-1], I64),
                            td("u_axes", [1], I64)],
                           [td("idx_col", [-1, 1], I64)])
    m.nodes["expand"] = Node("Expand", "expand", {},
                             [td("idx_col", [-1, 1], I64)],
                             [td("E", [-1, -1], I64)])
    # Real graph: the Expand data is Unsqueeze(idx); `expand_src` can change
    # the Unsqueeze input to simulate an unrelated tensor.
    m.nodes["unsq"].inputs[0] = td(expand_src, [-1], I64)
    m.nodes["gather"] = Node("Gather", "gather", {"axis": 0},
                             [td(gather_data, [-1, 2048]),
                              td("idx", [-1], I64)],
                             [td("G", [-1, 2048])])
    m.nodes["add"] = Node("Add", "add", add_attrs or {},
                          [td("G", [-1, 2048]),
                           td("deepstack_embeds_0", emb_shape)],
                          [td("A", [-1, 2048])])
    m.nodes["scatter"] = Node("ScatterElements", "scatter", s_attrs,
                              [td(scatter_data, data_shape),
                               td("E", [-1, -1], I64),
                               td("A", [-1, 2048])],
                              [td("S_out", [-1, 2048])])
    if add_extra_consumer:
        m.nodes["extra"] = Node("Relu", "extra", {},
                                [td("A", [-1, 2048])],
                                [td("extra_out", [-1, 2048])])
        m.outputs = [td("S_out", [-1, 2048]), td("extra_out", [-1, 2048])]
    else:
        m.outputs = [td("S_out", [-1, 2048])]
    if gather_out_graph_output:
        m.outputs.append(td("G", [-1, 2048]))
    m.build_dependencies()
    return m


def test_deepstack_positive():
    m = deepstack_graph()
    ms = FusionOptimizer.match_deepstack_scatter(m)
    assert len(ms) == 1
    assert FusionOptimizer.fold_deepstack_scatter(m, ms[0])
    assert "gather" not in m.nodes
    assert "add" not in m.nodes
    # Shared layout chain stays.
    for k in ("nonzero", "unsq", "expand", "scatter"):
        assert k in m.nodes
    s = m.nodes["scatter"]
    assert [i["name"] for i in s.inputs] == ["X", "E", "deepstack_embeds_0"]
    assert s.inputs[2]["shape"] == [-1, 2048]
    assert s.inputs[2]["dtype"] == F16
    assert s.inputs[0]["name"] == "X"
    assert s.inputs[1]["name"] == "E"
    assert s.attributes["axis"] == 0
    assert s.attributes["reduction"] == "add"
    assert s.name == "scatter"
    assert [o["name"] for o in s.outputs] == ["S_out"]


def test_deepstack_negative_different_gather_data():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(gather_data="Y")) == []


def test_deepstack_negative_add_two_consumers():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(add_extra_consumer=True)) == []


def test_deepstack_negative_existing_reduction():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(scatter_reduction="add")) == []
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(scatter_reduction="mul")) == []


def test_deepstack_negative_data_rank3():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(data_rank=3)) == []


def test_deepstack_negative_scatter_axis1():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(scatter_axis=1)) == []


def test_deepstack_negative_unrelated_expand_src():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(expand_src="other_idx")) == []


def test_deepstack_negative_emb_shape_mismatch():
    m = deepstack_graph()
    # Make emb/Add output shapes disagree statically.
    m.nodes["add"].outputs[0]["shape"] = [-1, 2048]
    m.inputs[1]["shape"] = [-1, 1024]
    m.nodes["add"].inputs[1]["shape"] = [-1, 1024]
    m.nodes["scatter"].inputs[2]["shape"] = [-1, 2048]
    assert FusionOptimizer.match_deepstack_scatter(m) == []


def test_deepstack_negative_gather_output_graph_output():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(gather_out_graph_output=True)) == []


def test_deepstack_negative_add_extra_attribute():
    assert FusionOptimizer.match_deepstack_scatter(
        deepstack_graph(add_attrs={"some_attr": 1})) == []


# ---------------- NonZero -> Transpose -> Squeeze ----------------

def nonzero_graph(perm=(1, 0), axes=(1,), extra_t_consumer=False,
                  n_shape=(1, -1), t_out_graph_output=False,
                  axes_initializer=True):
    m = DAGBasedModel()
    m.inputs = [td("mask", [-1], BOOL)]
    m.initializers["shared_axes"] = numpy_helper.from_array(
        np.array(list(axes), dtype=np.int64), "shared_axes")
    n_attrs = {}
    m.nodes["nz"] = Node("NonZero", "nz", n_attrs,
                         [td("mask", [-1], BOOL)],
                         [td("nz_out", n_shape, I64)])
    t_attrs = {}
    if perm is not None:
        t_attrs["perm"] = list(perm)
    m.nodes["tr"] = Node("Transpose", "tr", t_attrs,
                         [td("nz_out", n_shape, I64)],
                         [td("tr_out", [-1, 1], I64)])
    if axes_initializer:
        ax = td("shared_axes", [1], I64)
    else:
        ax = td("dyn_axes", [1], I64)
    m.nodes["sq"] = Node("Squeeze", "sq", {},
                         [td("tr_out", [-1, 1], I64), ax],
                         [td("row_idx", [-1], I64)])
    # Shared axes consumer: Unsqueeze_35 must keep pointing at shared_axes.
    m.nodes["un"] = Node("Unsqueeze", "un", {},
                         [td("row_idx", [-1], I64),
                          td("shared_axes", [1], I64)],
                         [td("row_col", [-1, 1], I64)])
    m.outputs = [td("row_idx", [-1], I64)]
    if extra_t_consumer:
        m.nodes["extra"] = Node("Relu", "extra", {},
                                [td("tr_out", [-1, 1], I64)],
                                [td("extra_out", [-1, 1], I64)])
        m.outputs.append(td("extra_out", [-1, 1], I64))
    if t_out_graph_output:
        m.outputs.append(td("tr_out", [-1, 1], I64))
    m.build_dependencies()
    return m


def test_nonzero_positive():
    m = nonzero_graph()
    ms = FusionOptimizer.match_nonzero_transpose_squeeze(m)
    assert len(ms) == 1
    assert FusionOptimizer.fold_nonzero_transpose_squeeze(m, ms[0])
    assert "tr" not in m.nodes
    sq = m.nodes["sq"]
    assert sq.inputs[0]["name"] == "nz_out"
    assert sq.inputs[0]["shape"] == [1, -1]
    new_name = sq.inputs[1]["name"]
    assert new_name != "shared_axes"
    assert new_name in m.initializers
    arr = numpy_helper.to_array(m.initializers[new_name])
    assert list(arr) == [0]
    # Shared initializer and its Unsqueeze consumer are untouched.
    old = numpy_helper.to_array(m.initializers["shared_axes"])
    assert list(old) == [1]
    assert m.nodes["un"].inputs[1]["name"] == "shared_axes"
    assert [o["name"] for o in sq.outputs] == ["row_idx"]
    assert sq.outputs[0]["shape"] == [-1]


def test_nonzero_negative_perm_identity():
    assert FusionOptimizer.match_nonzero_transpose_squeeze(
        nonzero_graph(perm=(0, 1))) == []


def test_nonzero_negative_axes_zero():
    assert FusionOptimizer.match_nonzero_transpose_squeeze(
        nonzero_graph(axes=(0,))) == []


def test_nonzero_negative_transpose_extra_consumer():
    assert FusionOptimizer.match_nonzero_transpose_squeeze(
        nonzero_graph(extra_t_consumer=True)) == []


def test_nonzero_negative_nonzero_shape_2_rows():
    assert FusionOptimizer.match_nonzero_transpose_squeeze(
        nonzero_graph(n_shape=(2, -1))) == []


def test_nonzero_negative_transpose_output_graph_output():
    assert FusionOptimizer.match_nonzero_transpose_squeeze(
        nonzero_graph(t_out_graph_output=True)) == []


def test_nonzero_negative_axes_not_initializer():
    assert FusionOptimizer.match_nonzero_transpose_squeeze(
        nonzero_graph(axes_initializer=False)) == []


# ---------------- ScatterRowsAdd (canonical deepstack chain) ----------------

def rows_add_graph(*, reduction="add", extra_pre_consumer=False,
                   extra_scatter_consumer=False, extra_data_consumer=False,
                   post_rank=3, post_dtype=F16, updates_shape=(-1, 2048),
                   updates_dtype=F16, unsq_axes=(1,), idx_rank=1,
                   post_is_reshape=True, data_rank=3, pre_out_graph_output=False,
                   scatter_out_graph_output=False, n_scatters=1,
                   shape_reader=True):
    m = DAGBasedModel()
    data_shape = [-1, -1, 2048] if data_rank == 3 else [-1, 2048]
    post_shape = ([-1, -1, 2048] if post_rank == 3 else [-1, 2048])
    m.inputs = [td("X", data_shape), td("Y", data_shape),
                td("deepstack_embeds_0", updates_shape, updates_dtype)]
    m.initializers["u_axes"] = numpy_helper.from_array(
        np.array(list(unsq_axes), dtype=np.int64), "u_axes")
    m.initializers["pre_shape"] = numpy_helper.from_array(
        np.array([-1, 2048], dtype=np.int64), "pre_shape")
    m.initializers["post_shape"] = numpy_helper.from_array(
        np.array(post_shape, dtype=np.int64), "post_shape")
    m.initializers["expand_shape"] = numpy_helper.from_array(
        np.array([-1, 2048], dtype=np.int64), "expand_shape")

    idx_shape = [-1] if idx_rank == 1 else [1, -1]
    m.nodes["nz"] = Node("NonZero", "nz", {},
                         [td("mask", [-1], BOOL)],
                         [td("idx", idx_shape, I64)])
    idx_in = td("idx", idx_shape, I64)
    m.nodes["unsq"] = Node("Unsqueeze", "unsq", {},
                           [idx_in, td("u_axes", [1], I64)],
                           [td("idx_col", [-1, 1], I64)])
    m.nodes["expand"] = Node("Expand", "expand", {},
                             [td("idx_col", [-1, 1], I64),
                              td("expand_shape", [2], I64)],
                             [td("E", [-1, -1], I64)])
    m.nodes["add"] = Node("Add", "add", {},
                          [td("X", data_shape), td("Y", data_shape)],
                          [td("A", data_shape)])
    if shape_reader:
        m.nodes["shape14"] = Node("Shape", "shape14", {},
                                  [td("A", data_shape)],
                                  [td("a_shape", [len(data_shape)], I64)])
    m.nodes["pre"] = Node("Reshape", "pre", {},
                          [td("A", data_shape),
                           td("pre_shape", [2], I64)],
                          [td("A2", [-1, 2048])])
    m.nodes["scatter"] = Node("ScatterElements", "scatter",
                              {"axis": 0, "reduction": reduction},
                              [td("A2", [-1, 2048]),
                               td("E", [-1, -1], I64),
                               td("deepstack_embeds_0", updates_shape,
                                  updates_dtype)],
                              [td("S_out", [-1, 2048])])
    if post_is_reshape:
        m.nodes["post"] = Node("Reshape", "post", {},
                               [td("S_out", [-1, 2048]),
                                td("post_shape", [len(post_shape)], I64)],
                               [td("Out", post_shape, post_dtype)])
    for i in range(1, n_scatters):
        m.initializers[f"post_shape_{i}"] = numpy_helper.from_array(
            np.array(post_shape, dtype=np.int64), f"post_shape_{i}")
        m.initializers[f"pre_shape_{i}"] = numpy_helper.from_array(
            np.array([-1, 2048], dtype=np.int64), f"pre_shape_{i}")
        m.inputs.append(td(f"deepstack_embeds_{i}", updates_shape,
                           updates_dtype))
        m.nodes[f"add{i}"] = Node("Add", f"add{i}", {},
                                  [td("X", data_shape), td("Y", data_shape)],
                                  [td(f"A_{i}", data_shape)])
        m.nodes[f"pre{i}"] = Node("Reshape", f"pre{i}", {},
                                  [td(f"A_{i}", data_shape),
                                   td(f"pre_shape_{i}", [2], I64)],
                                  [td(f"A2_{i}", [-1, 2048])])
        m.nodes[f"scatter{i}"] = Node("ScatterElements", f"scatter{i}",
                                      {"axis": 0, "reduction": reduction},
                                      [td(f"A2_{i}", [-1, 2048]),
                                       td("E", [-1, -1], I64),
                                       td(f"deepstack_embeds_{i}",
                                          updates_shape, updates_dtype)],
                                      [td(f"S_{i}", [-1, 2048])])
        if post_is_reshape:
            m.nodes[f"post{i}"] = Node("Reshape", f"post{i}", {},
                                       [td(f"S_{i}", [-1, 2048]),
                                        td(f"post_shape_{i}",
                                           [len(post_shape)], I64)],
                                       [td(f"Out{i}", post_shape, post_dtype)])
    if extra_pre_consumer:
        m.nodes["pre_extra"] = Node("Relu", "pre_extra", {},
                                    [td("A2", [-1, 2048])],
                                    [td("pre_extra_out", [-1, 2048])])
    if extra_scatter_consumer:
        m.nodes["s_extra"] = Node("Relu", "s_extra", {},
                                  [td("S_out", [-1, 2048])],
                                  [td("s_extra_out", [-1, 2048])])
    if extra_data_consumer:
        m.nodes["data_extra"] = Node("Relu", "data_extra", {},
                                     [td("A", data_shape)],
                                     [td("data_extra_out", data_shape)])
    outs = [td("Out", post_shape, post_dtype)]
    if not post_is_reshape:
        outs = [td("S_out", [-1, 2048])]
        m.nodes.pop("post", None)
    for i in range(1, n_scatters):
        outs.append(td(f"Out{i}", post_shape, post_dtype)
                    if post_is_reshape else td(f"S_{i}", [-1, 2048]))
    if extra_pre_consumer:
        outs.append(td("pre_extra_out", [-1, 2048]))
    if extra_scatter_consumer:
        outs.append(td("s_extra_out", [-1, 2048]))
    if extra_data_consumer:
        outs.append(td("data_extra_out", data_shape))
    if shape_reader:
        outs.append(td("a_shape", [len(data_shape)], I64))
    if pre_out_graph_output:
        outs.append(td("A2", [-1, 2048]))
    if scatter_out_graph_output:
        outs.append(td("S_out", [-1, 2048]))
    m.outputs = outs
    m.build_dependencies()
    return m


def test_rows_add_positive():
    m = rows_add_graph()
    ms = FusionOptimizer.match_scatter_rows_add(m)
    assert len(ms) == 1
    assert FusionOptimizer.fold_scatter_rows_add(m, ms[0])
    assert "pre" not in m.nodes and "post" not in m.nodes
    assert "add" in m.nodes and "shape14" in m.nodes
    s = m.nodes["scatter"]
    assert s.op_type == "ScatterRowsAdd"
    assert [i["name"] for i in s.inputs] == ["A", "idx", "deepstack_embeds_0"]
    assert [o["name"] for o in s.outputs] == ["Out"]
    assert s.outputs[0]["shape"] == [-1, -1, 2048]
    assert s.outputs[0]["dtype"] == F16
    assert s.attributes["inner"] == 2048
    assert s.attributes["reduction"] == "add"
    assert s.attributes["in_place"] is True
    assert s.name == "scatter"


def test_rows_add_in_place_false_with_extra_data_consumer():
    m = rows_add_graph(extra_data_consumer=True)
    ms = FusionOptimizer.match_scatter_rows_add(m)
    assert len(ms) == 1
    assert ms[0]["in_place"] is False
    assert FusionOptimizer.fold_scatter_rows_add(m, ms[0])
    s = m.nodes["scatter"]
    assert s.op_type == "ScatterRowsAdd"
    assert "in_place" not in s.attributes


def test_rows_add_multiple_scatters_share_expand_chain():
    m = rows_add_graph(n_scatters=3)
    ms = FusionOptimizer.match_scatter_rows_add(m)
    assert len(ms) == 3
    for h in ms:
        assert FusionOptimizer.fold_scatter_rows_add(m, h)
    for i in range(3):
        n = m.nodes["scatter" if i == 0 else f"scatter{i}"]
        assert n.op_type == "ScatterRowsAdd"
        assert n.attributes["in_place"] is True
        data_name = "A" if i == 0 else f"A_{i}"
        assert [x["name"] for x in n.inputs] == [
            data_name, "idx", f"deepstack_embeds_{i}"]
    # The shared Expand/Unsqueeze chain stays (PRUNE removes it later).
    assert "expand" in m.nodes and "unsq" in m.nodes


def test_rows_add_negative_reduction():
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(reduction="none")) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(reduction="mul")) == []


def test_rows_add_negative_extra_consumers():
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(extra_pre_consumer=True)) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(extra_scatter_consumer=True)) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(post_is_reshape=False)) == []


def test_rows_add_negative_shape_or_dtype_mismatch():
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(post_rank=2)) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(post_dtype=TensorProto.FLOAT)) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(updates_shape=(-1, 1024))) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(updates_dtype=TensorProto.FLOAT)) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(unsq_axes=(0,))) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(idx_rank=2)) == []


def test_rows_add_negative_graph_outputs():
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(pre_out_graph_output=True)) == []
    assert FusionOptimizer.match_scatter_rows_add(
        rows_add_graph(scatter_out_graph_output=True)) == []


def test_rows_add_shape_only_consumer_keeps_in_place():
    # Shape(A) is metadata-only and must not disable in-place.
    m = rows_add_graph(shape_reader=True)
    ms = FusionOptimizer.match_scatter_rows_add(m)
    assert len(ms) == 1 and ms[0]["in_place"] is True
