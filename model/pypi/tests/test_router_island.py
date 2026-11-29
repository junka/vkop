"""fold_fp32_router_island: an MoE router's fp32 Softmax/TopK island.

HF routers write Cast(f16->f32) -> Softmax -> TopK with the top-k values cast
back to f16; the fold drops both Casts (the fp16 Softmax kernel already
computes in fp32 and rounds once), keeping TopK's indices output as it was.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F16, F32, I32, I64 = (TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.INT32,
                      TensorProto.INT64)


def t(name, dtype, shape=(4, 8)):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def build(values_reader="Cast", extra_softmax_reader=False):
    m = DAGBasedModel()
    m.inputs = [t("logits", F16)]
    m.initializers["k"] = numpy_helper.from_array(np.array([2], np.int64), "k")
    m.nodes["up"] = Node("Cast", "up", {"to": F32}, [t("logits", F16)],
                         [t("l32", F32)])
    m.nodes["sm"] = Node("Softmax", "sm", {"axis": -1}, [t("l32", F32)],
                         [t("p", F32)])
    m.nodes["tk"] = Node("TopK", "tk", {"axis": -1, "largest": 1},
                         [t("p", F32), t("k", I64, [1])],
                         [t("v", F32, (4, 2)), t("ids", I32, (4, 2))])
    if values_reader == "Cast":
        m.nodes["down"] = Node("Cast", "down", {"to": F16},
                               [t("v", F32, (4, 2))], [t("w", F16, (4, 2))])
    else:
        m.nodes["down"] = Node("Relu", "down", {}, [t("v", F32, (4, 2))],
                               [t("w", F32, (4, 2))])
    if extra_softmax_reader:
        m.nodes["tap"] = Node("Relu", "tap", {}, [t("p", F32)], [t("q", F32)])
    m.outputs = [t("w", F16, (4, 2)), t("ids", I32, (4, 2))]
    return m


def fold_all(m):
    matches = FusionOptimizer.match_fp32_router_island(m)
    for mt in matches:
        assert FusionOptimizer.fold_fp32_router_island(m, mt)
    return len(matches)


def test_router_island_folds():
    m = build()
    assert fold_all(m) == 1
    assert sorted(n.op_type for n in m.nodes.values()) == ["Softmax", "TopK"]
    sm, tk = m.nodes["sm"], m.nodes["tk"]
    assert sm.inputs[0]["name"] == "logits"
    assert sm.outputs[0]["dtype"] == F16
    assert tk.inputs[0]["name"] == sm.outputs[0]["name"]
    assert tk.inputs[0]["dtype"] == F16
    assert tk.inputs[1]["name"] == "k"
    assert [o["name"] for o in tk.outputs] == ["w", "ids"]
    assert tk.outputs[0]["dtype"] == F16 and tk.outputs[1]["dtype"] == I32


def test_router_island_needs_the_values_downcast():
    assert fold_all(build(values_reader="Relu")) == 0


def test_router_island_needs_softmax_read_by_topk_alone():
    assert fold_all(build(extra_softmax_reader=True)) == 0
