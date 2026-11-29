"""fuse_softmax_topk: an MoE router's Softmax -> TopK becomes TopK(softmax=1)
over the logits (same experts: softmax is monotonic; the kernel writes the
probabilities)."""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F16, I32, I64 = TensorProto.FLOAT16, TensorProto.INT32, TensorProto.INT64


def t(name, dtype=F16, shape=(-1, 60)):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def build(n=60, largest=1, tap=False):
    m = DAGBasedModel()
    m.inputs = [t("logits", shape=(-1, n))]
    m.initializers["k"] = numpy_helper.from_array(np.array([4], np.int64), "k")
    m.nodes["sm"] = Node("Softmax", "sm", {"axis": -1},
                         [t("logits", shape=(-1, n))], [t("p", shape=(-1, n))])
    m.nodes["tk"] = Node("TopK", "tk", {"axis": -1, "largest": largest},
                         [t("p", shape=(-1, n)), t("k", I64, [1])],
                         [t("v", shape=(-1, 4)), t("ids", I32, (-1, 4))])
    if tap:
        m.nodes["tap"] = Node("Relu", "tap", {}, [t("p", shape=(-1, n))],
                              [t("q", shape=(-1, n))])
    m.outputs = [t("v", shape=(-1, 4)), t("ids", I32, (-1, 4))]
    return m


def fold_all(m):
    matches = FusionOptimizer.match_softmax_topk(m)
    for mt in matches:
        assert FusionOptimizer.fold_softmax_topk(m, mt)
    return len(matches)


def test_router_softmax_folds_into_topk():
    m = build()
    assert fold_all(m) == 1
    assert sorted(m.nodes) == ["tk"]
    tk = m.nodes["tk"]
    assert tk.attributes["softmax"] == 1
    assert [i["name"] for i in tk.inputs] == ["logits", "k"]
    assert [o["name"] for o in tk.outputs] == ["v", "ids"]


def test_softmax_read_elsewhere_is_kept():
    assert fold_all(build(tap=True)) == 0


def test_smallest_k_is_not_folded():
    assert fold_all(build(largest=0)) == 0


def test_row_longer_than_one_workgroup_is_not_folded():
    assert fold_all(build(n=300)) == 0
