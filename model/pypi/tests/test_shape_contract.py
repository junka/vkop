"""Shape reads ask the producer, and a view must keep its element count.

Each Node stores a COPY of its inputs' tensor dicts. A fold that rewrites a
producer's `outputs[0]["shape"]` leaves every consumer holding the old value --
measured: change a producer's declared output shape and its consumer's input
dict still says the old shape. Every matcher that wants a shape therefore had
to remember to look through the producer, and most did not. That is the
mechanism behind two documented failures (`shape-fold-unknown-rank-zero-dim`,
`visual-static-grid-tile-unlowered`): a matcher reads a stale rank, declines the
pattern, and the fold is silently lost.

Two halves are pinned here:

  * `tensor_shape` / `output_td` read through the producer, so a stale
    consumer copy can no longer mislead a matcher;
  * `audit_view_contract` checks the ONE property that must hold between a
    consumer's copy and its producer -- the same number of elements. Ranks may
    differ, because an aliasing pass deliberately re-spells a view and the
    runtime's reshape_view honours it.
"""
import pytest

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import (
    FusionOptimizer,
    GraphIntegrityError,
    MultiRoundOptimizer,
    PatternBasedFusionPass,
)


def td(name, shape, dtype=1):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def graph():
    """x -> Identity -> t; t -> Neg -> y."""
    m = DAGBasedModel()
    x, t, y = td("x", [2, 4]), td("t", [2, 4]), td("y", [2, 4])
    m.nodes["p"] = Node("Identity", "p", {}, [x], [t])
    m.nodes["c"] = Node("Neg", "c", {}, [dict(t)], [y])
    m.inputs, m.outputs = [x], [y]
    m.build_dependencies()
    return m


def test_tensor_shape_reads_the_producer_not_the_consumer_copy():
    m = graph()
    # Rewrite only the producer's declaration. The consumer keeps its copy.
    m.nodes["p"].outputs[0]["shape"] = [8]
    assert m.nodes["c"].inputs[0]["shape"] == [2, 4]  # still stale

    producers = FusionOptimizer.producer_of(m)
    assert FusionOptimizer.tensor_shape(
        m, producers, m.nodes["c"].inputs[0]) == [8]
    assert FusionOptimizer.output_td(m, producers, "t")["shape"] == [8]


def test_tensor_shape_falls_back_to_the_dict_itself_for_a_graph_input():
    m = graph()
    producers = FusionOptimizer.producer_of(m)
    assert FusionOptimizer.tensor_shape(m, producers, m.nodes["p"].inputs[0]) \
        == [2, 4]
    assert FusionOptimizer.output_td(m, producers, "x") is None


def test_a_matching_view_is_not_a_violation():
    assert FusionOptimizer.audit_view_contract(graph()) == []


def test_a_reshaped_view_with_the_same_element_count_is_allowed():
    """[2,4] -> [1,8] is a legitimate re-spelling: same 8 elements."""
    m = graph()
    m.nodes["c"].inputs[0]["shape"] = [1, 8]
    assert FusionOptimizer.audit_view_contract(m) == []


def test_a_view_whose_element_count_disagrees_is_reported():
    m = graph()
    m.nodes["c"].inputs[0]["shape"] = [1, 5]   # 5 != 8
    bad = FusionOptimizer.audit_view_contract(m)
    assert len(bad) == 1
    node, idx, tensor, want, have = bad[0]
    assert (node, idx, tensor) == ("c", 0, "t")
    assert want == [1, 5] and have == [2, 4]


def test_an_unknown_dim_is_not_reported():
    """A -1 dim says nothing; the live tensor decides at run time."""
    m = graph()
    m.nodes["c"].inputs[0]["shape"] = [-1, 4]
    assert FusionOptimizer.audit_view_contract(m) == []


def test_the_optimizer_fails_a_pass_that_breaks_the_view_contract():
    """A fold that re-declares an input at the wrong size is a wrong-stride
    read at run time. It must name the pass, like every other integrity
    failure."""
    m = graph()

    def matcher(dag_model):
        return [{"node": dag_model.nodes["p"]}]

    def folder(dag_model, match):
        dag_model.nodes["c"].inputs[0]["shape"] = [1, 5]
        return True

    opt = MultiRoundOptimizer(max_rounds=1)
    opt.register_pass(PatternBasedFusionPass("mangle_shape", matcher, folder))
    with pytest.raises(GraphIntegrityError) as e:
        opt.optimize(m, verbose=False)
    assert "mangle_shape" in str(e.value)
    assert "element count" in str(e.value)


def test_a_pre_existing_view_mismatch_is_not_blamed_on_a_pass():
    """A hand-built fixture (or a graph the export wrote inconsistently) should
    not make an unrelated pass fail: only violations the pass INTRODUCES count,
    exactly as for dangling inputs."""
    m = graph()
    m.nodes["c"].inputs[0]["shape"] = [1, 5]     # inconsistent from the start

    def matcher(dag_model):
        return [{"node": dag_model.nodes["p"]}]

    def folder(dag_model, match):
        dag_model.nodes["p"].attributes["touched"] = 1
        return True

    opt = MultiRoundOptimizer(max_rounds=1)
    opt.register_pass(PatternBasedFusionPass("touch_only", matcher, folder))
    opt.optimize(m, verbose=False)   # must not raise
