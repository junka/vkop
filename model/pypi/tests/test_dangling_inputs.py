"""A fusion pass that deletes a producer without rebinding its consumer must
be visible, not silent: the runtime binds an unresolvable input name to an empty
buffer and the kernel reads zeros.

dangling_inputs() is the audit; the writer calls it at the point where every pass
has already run, and MultiRoundOptimizer calls it after each pass and raises
GraphIntegrityError naming that pass -- so the damage is attributed at the moment
it happens instead of surviving to the write.
"""
import pytest

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import (GraphIntegrityError, MultiRoundOptimizer,
                                 OptimizationPass)


def td(name):
    return {"name": name, "shape": [2, 2], "dtype": 1}


def _model(with_stranded):
    m = DAGBasedModel()
    m.inputs = [td("x")]
    m.outputs = [td("out")]
    m.initializers = {}
    m.nodes["mul"] = Node("Mul", "mul", {}, [td("x")], [td("m")])
    if with_stranded:
        m.nodes["add"] = Node("Add", "add", {}, [td("m"), td("gone")], [td("out")])
    else:
        m.nodes["add"] = Node("Add", "add", {}, [td("m"), td("x")], [td("out")])
    return m


def test_finds_the_input_nothing_produces():
    assert _model(True).dangling_inputs() == [("add", "gone")]
    assert _model(False).dangling_inputs() == []


def test_an_initializer_counts_as_a_producer():
    m = _model(False)
    m.initializers["b"] = None
    m.nodes["add"].inputs[1]["name"] = "b"
    assert m.dangling_inputs() == []


def test_writer_reports_stranding_at_write_time(tmp_path, capsys):
    _model(True).save_to_binary(str(tmp_path / "s.vkopbin"))
    out = capsys.readouterr().out
    assert "[integrity] 1 dangling input(s)" in out
    assert "add <- gone" in out


def test_writer_tolerates_an_input_ref_with_no_dims(tmp_path):
    """A name-only input ref must serialize as an empty ShapeRef.

    "No dims recorded" is a legitimate state the reader already understands —
    the parser writes "shape": [] for a tensor it cannot resolve. A hard
    subscript on the key instead made one such ref fatal: KeyError('shape') in
    dag.build_shape_vec, raised at *write* time, after the whole conversion, with
    no .vkopbin produced. The Gemm -> MatMul(+Add) lowering was the caller that
    hit it (104 refs on visual.onnx).
    """
    m = _model(False)
    m.nodes["add"].inputs[0] = {"name": "m"}  # no shape/dtype/value_dynamic
    m.build_dependencies()
    out = tmp_path / "nodims.vkopbin"
    m.save_to_binary(str(out))
    assert out.stat().st_size > 0


def test_the_pass_that_strands_it_is_named(capsys):
    class _StrandPass(OptimizationPass):
        """Deletes a producer and forgets to rebind the consumer that reads it."""

        def __init__(self):
            super().__init__("strand_producer", priority=1)

        def apply(self, dag_model):
            if "producer" not in dag_model.nodes:
                return 0
            del dag_model.nodes["producer"]
            return 1

    m = _model(False)
    m.nodes["producer"] = Node("Identity", "producer", {}, [td("x")], [td("p")])
    m.nodes["add"].inputs[1] = td("p")  # add = mul(x) + producer(x)
    m.build_dependencies()
    assert m.dangling_inputs() == []

    opt = MultiRoundOptimizer(max_rounds=3)
    opt.register_pass(_StrandPass())
    capsys.readouterr()
    # A pass that REPORTS success while stranding an input is a hard error, not
    # a printed warning: a graph with an input nothing produces is never what a
    # conversion meant to ship, and the old warning let the conversion continue
    # and produce an artifact whose kernel reads zeros. The error still names
    # the pass and the stranded tensor -- that is what makes it attributable.
    with pytest.raises(GraphIntegrityError) as excinfo:
        opt.optimize(m, verbose=True)
    assert "strand_producer" in str(excinfo.value)
    assert "add <- p" in str(excinfo.value)


def _rollback_model():
    m = DAGBasedModel()
    m.inputs = [td("x")]
    m.outputs = [td("out")]
    m.nodes["a"] = Node("Relu", "a", {}, [td("x")], [td("t")])
    m.nodes["b"] = Node("Relu", "b", {}, [td("t")], [td("out")])
    m.build_dependencies()
    return m


def test_a_folder_that_raises_is_rolled_back():
    """The all-or-nothing contract.

    79 of the `del dag_model.nodes[...]` sites in optimizer.py are unguarded, so
    a folder that raises can already have deleted part of the graph. The old
    loop swallowed the traceback and carried on with the mutated graph, which
    turns a pass bug into a silently wrong artifact. A raise now restores the
    node table to what the pass was handed.
    """
    class _HalfWay(OptimizationPass):
        def __init__(self):
            super().__init__("half_way", priority=10)

        def apply(self, dag_model):
            del dag_model.nodes["a"]          # mutate ...
            dag_model.nodes["new"] = Node(    # ... and add
                "Relu", "new", {}, [td("x")], [td("ghost")])
            raise RuntimeError("boom")

    m = _rollback_model()
    opt = MultiRoundOptimizer(max_rounds=2)
    opt.register_pass(_HalfWay())
    opt.optimize(m, verbose=False)
    # Both halves of the rollback: "a" is back, "new" is gone.
    assert sorted(m.nodes) == ["a", "b"]


def test_a_rolled_back_pass_cannot_hide_behind_another_pass():
    """A pass that raised must not leave its replacement node alive to be
    picked up by the next pass as if it were valid."""
    class _HalfWay(OptimizationPass):
        def __init__(self):
            super().__init__("half_way", priority=10)

        def apply(self, dag_model):
            dag_model.nodes["new"] = Node(
                "Relu", "new", {}, [td("x")], [td("out")])
            raise RuntimeError("boom")

    seen = []

    class _Observer(OptimizationPass):
        def __init__(self):
            super().__init__("observer", priority=9)

        def apply(self, dag_model):
            seen.append(sorted(dag_model.nodes))
            return 0

    m = _rollback_model()
    opt = MultiRoundOptimizer(max_rounds=2)
    opt.register_pass(_HalfWay())
    opt.register_pass(_Observer())
    opt.optimize(m, verbose=False)
    assert all("new" not in s for s in seen), seen


def test_a_graph_output_counts_as_a_reader():
    """single_consumer() must not call a tensor its own graph output
    single-consumer: deleting its producer strands the output, which the
    liveness prune turns into a 0-node artifact."""
    from onnx2vkop.optimizer import FusionOptimizer

    m = DAGBasedModel()
    m.inputs, m.outputs = [td("x")], [td("mid"), td("out")]
    m.nodes["a"] = Node("Relu", "a", {}, [td("x")], [td("mid")])
    m.nodes["b"] = Node("Relu", "b", {}, [td("mid")], [td("out")])
    producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(m)
    assert FusionOptimizer.single_consumer(m, consumers, "mid") is None
    assert FusionOptimizer.single_consumer(m, consumers, "out") is None
    # A tensor that is neither shared nor exported is still single-consumer.
    m.outputs = [td("out")]
    assert FusionOptimizer.single_consumer(m, consumers, "mid") is m.nodes["b"]


def test_elemwise_chain_stops_at_a_graph_output(tmp_path):
    """The concrete fold that motivated the rule: a 2-op chain whose middle
    tensor is also exported must not collapse (it used to, and the conversion
    died at write time in check_graph_not_hollow)."""
    from onnx2vkop.optimizer import FusionOptimizer

    def t(name):
        return {"name": name, "shape": [8], "dtype": 10}

    m = DAGBasedModel()
    m.inputs = [t("A"), t("B")]
    m.outputs = [t("mid"), t("out")]
    m.nodes["add"] = Node("Add", "add", {}, [t("A"), t("B")], [t("mid")])
    m.nodes["mul"] = Node("Mul", "mul", {}, [t("mid"), t("A")], [t("out")])
    m.build_dependencies()
    assert FusionOptimizer.match_fuse_elemwise_chain(m) == []
