"""fuse_partial_rope_norm: the H3 partial-RoPE slice around RMSNorm+RE folds
into one RotaryEmbedding over the [B,S,H,D] input."""
import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F16 = TensorProto.FLOAT16


def t(name, shape, dtype=F16):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def i64(name, v):
    return numpy_helper.from_array(np.array([v], dtype=np.int64), name)


def build(rd=96, D=128, axis=-1, residual=False, shape=(-1, -1, -1, 128),
          cs_shape=(1, -1, 1, 96), tail_end=None, tail_start=None,
          shared_norm_reader=False):
    m = DAGBasedModel()
    shape = list(shape)
    m.inputs = [t("x", shape), t("cos", cs_shape), t("sin", cs_shape)]
    m.initializers["w"] = numpy_helper.from_array(
        np.ones(D, np.float16), "w")
    m.initializers["s0"] = i64("s0", 0)
    m.initializers["sr"] = i64("sr", rd)
    m.initializers["send"] = i64("send", 9223372036854775807
                                 if tail_end is None else tail_end)
    m.initializers["sax"] = i64("sax", 3)
    m.initializers["sstep"] = i64("sstep", 1)
    m.initializers["send_rot"] = i64("send_rot", rd)
    m.initializers["stail"] = i64("stail", rd if tail_start is None
                                  else tail_start)
    m.nodes["rn"] = Node("RMSNorm", "rn",
                         {"eps": 1e-6, "axis": -1,
                          **({"residual": 1} if residual else {})},
                         [t("x", shape), t("w", [D])],
                         [t("n", shape)])
    m.nodes["srot"] = Node("Slice", "srot", {},
                           [t("n", shape), t("s0", [1]), t("send_rot", [1]),
                            t("sax", [1]), t("sstep", [1])],
                           [t("nr", shape[:-1] + [rd])])
    m.nodes["stail"] = Node("Slice", "stail", {},
                            [t("n", shape), t("stail", [1]), t("send", [1]),
                             t("sax", [1]), t("sstep", [1])],
                            [t("nt", shape[:-1] + [D - rd])])
    m.nodes["re"] = Node("RotaryEmbedding", "re", {},
                         [t("nr", shape[:-1] + [rd]), t("cos", cs_shape),
                          t("sin", cs_shape)],
                         [t("yr", shape[:-1] + [rd])])
    m.nodes["cat"] = Node("Concat", "cat", {"axis": axis},
                          [t("yr", shape[:-1] + [rd]),
                           t("nt", shape[:-1] + [D - rd])],
                          [t("y", shape)])
    if shared_norm_reader:
        m.nodes["side"] = Node("Identity", "side", {}, [t("n", shape)],
                               [t("side_out", shape)])
    m.outputs = [t("y", shape)]
    return m


def fold_all(m):
    n = 0
    for mt in FusionOptimizer.match_partial_rope_norm(m):
        assert FusionOptimizer.fold_partial_rope_norm(m, mt)
        n += 1
    return n


def test_pair_folds_into_rotary():
    m = build()
    assert fold_all(m) == 1
    assert "rn" not in m.nodes and "srot" not in m.nodes
    assert "stail" not in m.nodes and "cat" not in m.nodes
    re = m.nodes["re"]
    assert re.attributes["norm_eps"] == pytest.approx(1e-6)
    assert re.attributes["seq_major"] == 1
    assert [i["name"] for i in re.inputs] == ["x", "cos", "sin", "w"]
    assert [i["shape"] for i in re.inputs[:1]] == [[-1, -1, -1, 128]]
    assert [o["name"] for o in re.outputs] == ["y"]
    assert [o["shape"] for o in re.outputs] == [[-1, -1, -1, 128]]
    assert len(m.topological_sort()) == len(m.nodes)
    assert fold_all(m) == 0  # idempotent


def test_static_shape_and_shared_cos_table():
    m = build(shape=(1, 20, 56, 128), cs_shape=(1, 1, 20, 96))
    assert fold_all(m) == 1
    assert m.nodes["re"].inputs[0]["shape"] == [1, 20, 56, 128]


def test_wrong_tail_start_declines():
    assert fold_all(build(tail_start=64)) == 0


def test_wrong_tail_end_declines():
    assert fold_all(build(tail_end=120)) == 0


def test_non_last_axis_declines():
    assert fold_all(build(axis=1)) == 0


def test_residual_rmsnorm_declines():
    assert fold_all(build(residual=True)) == 0


def test_shared_norm_output_declines():
    assert fold_all(build(shared_norm_reader=True)) == 0


def test_head_dim_not_in_cos_last_axis_declines():
    assert fold_all(build(cs_shape=(1, -1, 1, 64))) == 0


def test_full_rotary_does_not_match():
    # 96 == D means the tail slice is empty; the matcher requires r1 < D.
    assert fold_all(build(rd=128, D=128)) == 0
