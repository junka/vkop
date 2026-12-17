"""Cleanup passes: redundant Cast, algebraic no-ops, and DAG-level CSE.

Each matcher returns a list of match dicts; each folder returns a bool and
mutates the graph in place (deleting the folded node and rewiring readers).
Tests use small DAGBasedModel graphs with ONNX TensorProto elem_type dtypes
(and string dtypes where the dtype lookup supports them).
"""
import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
I64 = TensorProto.INT64


def td(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def add_scalar_init(m, name, value, dtype=np.float32):
    m.initializers[name] = numpy_helper.from_array(
        np.array(value, dtype=dtype), name)


# ---------------------------------------------------------------------------
# cast-to-own-dtype
# ---------------------------------------------------------------------------

def cast_graph(to=10, src_dtype=F16, src_from_producer=False,
               decl_str_dtype=None, with_to=True, cast_out_graph_output=False):
    """Cast(x -> Cast -> y) followed by a Relu consumer.

    `src_from_producer` makes the Cast input x a node output (from a Relu)
    instead of a graph input. `decl_str_dtype` declares the graph input dtype
    as a string and leaves the dtype off the Cast's input dict, exercising
    the dag.inputs fallback in `_elem_dtype_int`.
    """
    m = DAGBasedModel()
    if decl_str_dtype is not None:
        m.inputs = [{"name": "x", "shape": [2, 3], "dtype": decl_str_dtype}]
        cast_in = {"name": "x", "shape": [2, 3]}
    elif src_from_producer:
        m.nodes["prod"] = Node("Relu", "prod", {},
                               [td("a", [2, 3], src_dtype)],
                               [td("x", [2, 3], src_dtype)])
        cast_in = td("x", [2, 3], src_dtype)
    else:
        m.inputs = [td("x", [2, 3], src_dtype)]
        cast_in = td("x", [2, 3], src_dtype)
    attrs = {"to": to} if with_to else {}
    m.nodes["cast"] = Node("Cast", "cast", attrs, [cast_in],
                           [td("y", [2, 3], to)])
    m.nodes["cons"] = Node("Relu", "cons", {}, [td("y", [2, 3], to)],
                           [td("z", [2, 3], to)])
    if cast_out_graph_output:
        m.outputs = [td("y", [2, 3], to)]
    return m


def test_cast_to_own_dtype_matches_and_folds_from_graph_input():
    m = cast_graph(to=10, src_dtype=F16)
    matches = FusionOptimizer.match_cast_to_own_dtype(m)
    assert len(matches) == 1
    assert matches[0]["node"].name == "cast"
    assert FusionOptimizer.fold_cast_to_own_dtype(m, matches[0]) is True
    assert "cast" not in m.nodes
    cons = m.nodes["cons"]
    assert cons.inputs[0]["name"] == "x"
    # The consumer's own tensor dict shape/dtype survive the rewire.
    assert cons.inputs[0]["shape"] == [2, 3]
    assert cons.inputs[0]["dtype"] == F16
    assert cons.outputs[0]["name"] == "z"


def test_cast_to_own_dtype_matches_from_producer_output():
    m = cast_graph(to=10, src_dtype=F16, src_from_producer=True)
    matches = FusionOptimizer.match_cast_to_own_dtype(m)
    assert len(matches) == 1
    assert FusionOptimizer.fold_cast_to_own_dtype(m, matches[0]) is True
    assert "cast" not in m.nodes
    assert m.nodes["cons"].inputs[0]["name"] == "x"


def test_cast_widening_dtype_does_not_match():
    m = cast_graph(to=10, src_dtype=F32)
    assert FusionOptimizer.match_cast_to_own_dtype(m) == []


def test_cast_missing_to_attr_does_not_match():
    m = cast_graph(to=10, src_dtype=F16, with_to=False)
    assert FusionOptimizer.match_cast_to_own_dtype(m) == []


def test_cast_matches_when_input_dtype_declared_as_string():
    m = cast_graph(to=10, decl_str_dtype="float16")
    matches = FusionOptimizer.match_cast_to_own_dtype(m)
    assert len(matches) == 1
    assert FusionOptimizer.fold_cast_to_own_dtype(m, matches[0]) is True
    assert "cast" not in m.nodes
    assert m.nodes["cons"].inputs[0]["name"] == "x"


def test_cast_graph_output_over_graph_input_matches_but_fold_fails():
    # _bypass_value cannot rename a graph INPUT to the graph-output name, so
    # the matcher reports the match but the fold returns False and keeps it.
    m = cast_graph(to=10, src_dtype=F16, cast_out_graph_output=True)
    matches = FusionOptimizer.match_cast_to_own_dtype(m)
    assert len(matches) == 1
    assert FusionOptimizer.fold_cast_to_own_dtype(m, matches[0]) is False
    assert "cast" in m.nodes
    assert m.nodes["cons"].inputs[0]["name"] == "y"
    assert m.outputs[0]["name"] == "y"


def test_cast_graph_output_over_producer_output_folds_by_renaming_producer():
    # Here `new` (x) is a plain node output, so _bypass_value renames the
    # producer's output x -> y rather than rewiring any reader.
    m = cast_graph(to=10, src_dtype=F16, src_from_producer=True,
                   cast_out_graph_output=True)
    matches = FusionOptimizer.match_cast_to_own_dtype(m)
    assert len(matches) == 1
    assert FusionOptimizer.fold_cast_to_own_dtype(m, matches[0]) is True
    assert "cast" not in m.nodes
    assert m.nodes["prod"].outputs[0]["name"] == "y"
    # The consumer reading y still reads y, now produced by prod.
    assert m.nodes["cons"].inputs[0]["name"] == "y"
    assert m.outputs[0]["name"] == "y"


# ---------------------------------------------------------------------------
# algebraic-noop
# ---------------------------------------------------------------------------

def algebraic_graph(op, lhs, rhs, *, lhs_shape=None, rhs_shape=None):
    """Node `op(lhs, rhs) -> out` followed by a Relu consumer.

    lhs/rhs are input descriptors: a string name (non-constant operand, added
    to graph inputs unless it names an initializer) or a tuple
    (init_name, value, dtype).
    """
    m = DAGBasedModel()
    inputs = []
    for desc, shape in ((lhs, lhs_shape), (rhs, rhs_shape)):
        if isinstance(desc, tuple):
            name, value, nptype = desc
            init_shape = [] if shape is None else shape
            arr = np.array(value, dtype=nptype).reshape(init_shape or ())
            m.initializers[name] = numpy_helper.from_array(arr, name)
            inputs.append(td(name, init_shape if init_shape else [1],
                             TensorProto.FLOAT
                             if nptype == np.float32 else I64))
        elif isinstance(desc, dict):
            # Non-constant graph input descriptor.
            inputs.append(desc)
            m.inputs.append(desc)
        else:
            d = td(desc, [2, 3])
            inputs.append(d)
            m.inputs.append(d)
    m.nodes["n"] = Node(op, "n", {}, inputs, [td("out", [2, 3])])
    m.nodes["cons"] = Node("Relu", "cons", {}, [td("out", [2, 3])],
                           [td("z", [2, 3])])
    return m


ONE = ("one", 1.0, np.float32)
ZERO = ("zero", 0.0, np.float32)
ONE_I64 = ("one_i64", 1, np.int64)
ZERO_I64 = ("zero_i64", 0, np.int64)


@pytest.mark.parametrize("op,lhs,rhs,keep_name", [
    ("Mul", "x", ONE, "x"),
    ("Mul", ONE, "x", "x"),
    ("Add", "x", ZERO, "x"),
    ("Add", ZERO, "x", "x"),
    ("Sub", "x", ZERO, "x"),
    ("Div", "x", ONE, "x"),
    ("Mul", "x", ONE_I64, "x"),
    ("Add", "x", ZERO_I64, "x"),
])
def test_algebraic_noop_matches_and_folds(op, lhs, rhs, keep_name):
    m = algebraic_graph(op, lhs, rhs)
    matches = FusionOptimizer.match_algebraic_noop(m)
    assert len(matches) == 1
    assert matches[0]["keep"]["name"] == keep_name
    assert FusionOptimizer.fold_algebraic_noop(m, matches[0]) is True
    assert "n" not in m.nodes
    assert m.nodes["cons"].inputs[0]["name"] == keep_name
    assert m.nodes["cons"].outputs[0]["name"] == "z"


def test_algebraic_noop_scalar_shapes_0d_and_1d():
    # 0-D (shape []) and 1-D (shape [1]) scalar initializers both parse.
    m = algebraic_graph("Add", "x", ("zero0", 0.0, np.float32),
                        rhs_shape=[])
    assert len(FusionOptimizer.match_algebraic_noop(m)) == 1
    m2 = algebraic_graph("Mul", "x", ("one1", 1.0, np.float32),
                         rhs_shape=[1])
    assert len(FusionOptimizer.match_algebraic_noop(m2)) == 1


@pytest.mark.parametrize("op,lhs,rhs", [
    ("Mul", "x", ("zero", 0.0, np.float32)),
    ("Sub", ZERO, "x"),
    ("Mul", "x", ("two", 2.0, np.float32)),
    ("Div", "x", ("two", 2.0, np.float32)),
    ("Add", "x", ("one", 1.0, np.float32)),
])
def test_algebraic_noop_negatives(op, lhs, rhs):
    m = algebraic_graph(op, lhs, rhs)
    assert FusionOptimizer.match_algebraic_noop(m) == []


def test_algebraic_noop_graph_output_is_not_matched():
    m = algebraic_graph("Add", "x", ZERO)
    m.outputs = [td("out", [2, 3])]
    assert FusionOptimizer.match_algebraic_noop(m) == []


def test_algebraic_noop_both_constants_identical_is_not_matched():
    # Mul(1.0, 1.0): (a == 1.0) ^ (b == 1.0) is False -> no match.
    m = algebraic_graph("Mul", ("one_a", 1.0, np.float32),
                        ("one_b", 1.0, np.float32))
    assert FusionOptimizer.match_algebraic_noop(m) == []


def test_algebraic_noop_non_constant_zero_input_is_not_matched():
    zero_in = td("zero_in", [1])
    m = algebraic_graph("Add", "x", zero_in)
    assert FusionOptimizer.match_algebraic_noop(m) == []


# ---------------------------------------------------------------------------
# common-subexpression DAG CSE
# ---------------------------------------------------------------------------

def expand_node(name, src="x", host_shape="c1,c2048", out=None):
    return Node(
        "Expand", name, {"vkop_host_shape": host_shape},
        [td(src, [-1, 1], I64),
         {"name": "shp", "shape": [2], "dtype": I64}],
        [td(out or f"{name}_out", [1, 2048], I64)])


def expand_cse_graph(count=2, host_shapes=None):
    m = DAGBasedModel()
    m.inputs = [td("x", [-1, 1], I64)]
    m.initializers["shp"] = numpy_helper.from_array(
        np.array([1, 2048], dtype=np.int64), "shp")
    if host_shapes is None:
        host_shapes = ["c1,c2048"] * count
    for i in range(count):
        nm = f"e{i + 1}"
        m.nodes[nm] = expand_node(nm, host_shape=host_shapes[i])
        m.nodes[f"cons{i + 1}"] = Node(
            "Cast", f"cons{i + 1}", {"to": 1},
            [td(f"{nm}_out", [1, 2048], I64)],
            [td(f"z{i + 1}", [1, 2048], F32)])
    m.build_dependencies()
    return m


def test_cse_merges_two_identical_expands():
    m = expand_cse_graph(2)
    matches = FusionOptimizer.match_common_subexpression(m)
    assert len(matches) == 1
    assert matches[0]["node"].name == "e2"
    assert matches[0]["keep"].name == "e1"
    assert FusionOptimizer.fold_common_subexpression(m, matches[0]) is True
    assert "e1" in m.nodes
    assert "e2" not in m.nodes
    assert m.nodes["cons2"].inputs[0]["name"] == "e1_out"


def test_cse_three_identical_expands_merge_to_one():
    m = expand_cse_graph(3)
    matches = FusionOptimizer.match_common_subexpression(m)
    assert len(matches) == 2
    assert [x["node"].name for x in matches] == ["e2", "e3"]
    assert all(x["keep"].name == "e1" for x in matches)
    for mt in matches:
        assert FusionOptimizer.fold_common_subexpression(m, mt) is True
    expands = [n for n in m.nodes.values() if n.op_type == "Expand"]
    assert len(expands) == 1
    assert expands[0].name == "e1"
    for i in (1, 2, 3):
        assert m.nodes[f"cons{i}"].inputs[0]["name"] == "e1_out"


def test_cse_different_vkop_host_shape_does_not_match():
    m = expand_cse_graph(2, host_shapes=["c1,c2048", "c1,c4096"])
    assert FusionOptimizer.match_common_subexpression(m) == []


def test_cse_cast_same_to_different_input_shapes_does_not_match():
    m = DAGBasedModel()
    m.inputs = [td("x", [2, 3], F16)]
    m.initializers["s1"] = numpy_helper.from_array(
        np.array([1], dtype=np.int64), "s1")
    # Same input tensor name x, different recorded shapes on each Cast input.
    m.nodes["c1"] = Node("Cast", "c1", {"to": 1},
                         [{"name": "x", "shape": [2, 3], "dtype": F16}],
                         [td("y1", [2, 3], F32)])
    m.nodes["c2"] = Node("Cast", "c2", {"to": 1},
                         [{"name": "x", "shape": [2, 4], "dtype": F16}],
                         [td("y2", [2, 4], F32)])
    # Positive control: same recorded shape merges.
    assert FusionOptimizer.match_common_subexpression(m) == []
    m.nodes["c3"] = Node("Cast", "c3", {"to": 1},
                         [{"name": "x", "shape": [2, 3], "dtype": F16}],
                         [td("y3", [2, 3], F32)])
    matches = FusionOptimizer.match_common_subexpression(m)
    assert len(matches) == 1
    assert matches[0]["node"].name == "c3"
    assert matches[0]["keep"].name == "c1"


def test_cse_concat_identical_merges_and_different_inputs_do_not():
    m = DAGBasedModel()
    m.inputs = [td("x", [2, 3], F32), td("y", [2, 3], F32)]
    m.nodes["cat1"] = Node("Concat", "cat1", {"axis": -1},
                           [td("x", [2, 3]), td("x", [2, 3])],
                           [td("o1", [2, 6])])
    m.nodes["cat2"] = Node("Concat", "cat2", {"axis": -1},
                           [td("x", [2, 3]), td("x", [2, 3])],
                           [td("o2", [2, 6])])
    matches = FusionOptimizer.match_common_subexpression(m)
    assert len(matches) == 1
    assert matches[0]["node"].name == "cat2"
    assert matches[0]["keep"].name == "cat1"

    m2 = DAGBasedModel()
    m2.inputs = [td("x", [2, 3], F32), td("y", [2, 3], F32)]
    m2.nodes["cat1"] = Node("Concat", "cat1", {"axis": -1},
                            [td("x", [2, 3]), td("x", [2, 3])],
                            [td("o1", [2, 6])])
    m2.nodes["cat2"] = Node("Concat", "cat2", {"axis": -1},
                            [td("x", [2, 3]), td("y", [2, 3])],
                            [td("o2", [2, 6])])
    assert FusionOptimizer.match_common_subexpression(m2) == []


def test_cse_skips_graph_output_nodes():
    # Duplicate whose output is a graph output is skipped as a duplicate.
    m = expand_cse_graph(2)
    m.outputs = [td("e2_out", [1, 2048], I64)]
    assert FusionOptimizer.match_common_subexpression(m) == []

    # A graph-output node is skipped before entering sigs, so when it comes
    # first the later identical node becomes the first registered signature
    # and nothing matches. Assert the matcher's real behavior.
    m2 = expand_cse_graph(2)
    m2.outputs = [td("e1_out", [1, 2048], I64)]
    assert FusionOptimizer.match_common_subexpression(m2) == []


def test_cse_fold_with_graph_output_keep_rewires_consumers():
    # _bypass_value rewires when `old` (the duplicate's output) is not a graph
    # output, even if `new` (the kept node's output) IS the graph output.
    m = expand_cse_graph(2)
    m.outputs = [td("e1_out", [1, 2048], I64)]
    keep = m.nodes["e1"]
    dup = m.nodes["e2"]
    assert FusionOptimizer.fold_common_subexpression(
        m, {"node": dup, "keep": keep}) is True
    assert "e2" not in m.nodes
    assert "e1" in m.nodes
    assert m.nodes["cons2"].inputs[0]["name"] == "e1_out"


def test_cse_non_cse_op_duplicates_are_not_matched():
    m = DAGBasedModel()
    m.inputs = [td("a", [4, 4], F16), td("b", [4, 4], F16)]
    for nm in ("mm1", "mm2"):
        m.nodes[nm] = Node("MatMul", nm, {},
                           [td("a", [4, 4], F16), td("b", [4, 4], F16)],
                           [td(f"{nm}_out", [4, 4], F16)])
    assert FusionOptimizer.match_common_subexpression(m) == []

    assert {"Expand", "Cast", "Concat", "Transpose", "Reshape"} <= \
        FusionOptimizer._CSE_OPS
    assert "MatMul" not in FusionOptimizer._CSE_OPS
