"""Standalone tests for fuse_parallel_qkv_components.

CombineParallelMatMulPass emits one wide MatMul + Split(axis=-1) for the
q/k/v projections; each Split output goes through a Reshape to [B,S,H,D] and
feeds RE(Q), RE(K) and Attention(V). The fold points both REs and the
Attention's V at the merged [B,S,C_total] tensor with an explicit
[offset, heads, head_dim, stride] component descriptor and drops the Split
plus the three Reshapes.
"""
import numpy as np
from onnx import numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F16, I64 = 10, 7
B, S = 2, 7
H, Hkv, D = 16, 8, 32
WIDTHS = [Hkv * D, H * D, Hkv * D]   # K, Q, V order (the real export)


def td(name, dims=None, dtype=F16):
    return {"name": name, "shape": list(dims or []), "dtype": dtype}


def build(order=("k", "q", "v"), widths=None, seq_major=12,
          use_attr_split=True, extra_reshape_reader=False,
          re_untransposed=True, wrong_heads=False, has_output=False,
          reshapes_present=True):
    widths = list(widths or [WIDTHS["kqv".index(k)] for k in order])
    total = sum(widths)
    m = DAGBasedModel()
    m.nodes["MM"] = Node("MatMul", "MM", {},
                         [td("x", [B, S, 2048]), td("w", [2048, total])],
                         [td("qkv", [B, S, total])])
    sp_in = [td("qkv", [B, S, total])]
    attrs = {"axis": -1}
    if use_attr_split:
        attrs["split"] = widths
    else:
        sp_in.append(td("sp_w", [len(order)], I64))
        m.initializers["sp_w"] = numpy_helper.from_array(
            np.array(widths, dtype=np.int64), "sp_w")
    m.nodes["SP"] = Node("Split", "SP", attrs, sp_in,
                         [td(f"sl{i}", [B, S, w])
                          for i, w in enumerate(widths)])
    heads = {"k": Hkv, "q": H, "v": Hkv}
    if wrong_heads:
        heads["q"] = Hkv
    for i, role in enumerate(order):
        sl = f"sl{i}"
        if reshapes_present:
            m.nodes[f"RS{i}"] = Node(
                "Reshape", f"RS{i}", {"allowzero": 0},
                [td(sl, [B, S, widths[i]])],
                [td(f"rs{i}", [B, S, heads[role], D])])
            src = f"rs{i}"
        else:
            src = sl
        if role in ("q", "k"):
            m.nodes[f"RE{i}"] = Node(
                "RotaryEmbedding", f"RE{i}",
                dict({"norm_eps": 1e-6},
                     **({"input_untransposed": 1} if re_untransposed else {})),
                [td(src, [B, S, heads[role], D]), td("cos", [B, S, D]),
                 td("sin", [B, S, D]), td("w", [D])],
                [td(f"re{i}", [B, heads[role], S, D])])
        else:
            v_td = td(src, [B, S, heads[role], D])
    # wire Attention
    q_name = next(f"re{i}" for i, r in enumerate(order) if r == "q")
    k_name = next(f"re{i}" for i, r in enumerate(order) if r == "k")
    v_name = next((f"rs{i}" if reshapes_present else f"sl{i}")
                  for i, r in enumerate(order) if r == "v")
    v_shape = [B, S, Hkv, D] if reshapes_present else [B, S, Hkv * D]
    m.nodes["ATT"] = Node(
        "Attention", "ATT",
        {"num_heads": H, "num_kv_heads": Hkv, "causal": 0, "scale": 0.125,
         "seq_major": seq_major, "has_cache": 1},
        [td(q_name, [B, H, S, D]), td(k_name, [B, Hkv, S, D]),
         td(v_name, v_shape), td("past", [1, 2, Hkv, 4, D])],
        [td("y", [B, S, H, D]), td("present", [1, 2, Hkv, 4 + S, D])])
    if extra_reshape_reader:
        m.nodes["SINK"] = Node("Relu", "SINK", {},
                               [td("rs0", [B, S, Hkv, D])],
                               [td("sink", [B, S, Hkv, D])])
    if has_output:
        m.outputs = [td("sl0", [B, S, Hkv * D])]
    return m


def matches(m):
    return FusionOptimizer.match_parallel_qkv_components(m)


def test_real_export_order_folds():
    m = build()
    ms = matches(m)
    assert len(ms) == 1, ms
    assert FusionOptimizer.fold_parallel_qkv_components(m, ms[0])
    att = m.nodes["ATT"]
    assert att.inputs[2]["name"] == "qkv"
    assert att.inputs[2]["shape"] == [B, S, 1024]
    assert att.attributes["v_combined"] == [768, Hkv, D, 1024]
    re_q = m.nodes["RE1"]
    re_k = m.nodes["RE0"]
    assert re_q.inputs[0]["name"] == "qkv"
    assert re_q.attributes["input_combined"] == [256, H, D, 1024]
    assert "input_untransposed" not in re_q.attributes
    assert re_k.attributes["input_combined"] == [0, Hkv, D, 1024]
    assert "SP" not in m.nodes
    for i in range(3):
        assert f"RS{i}" not in m.nodes
    # Q/K still feed the right Attention slots.
    assert att.inputs[0]["name"] == "re1"
    assert att.inputs[1]["name"] == "re0"


def test_order_qkv_maps_by_role_not_position():
    m = build(order=("q", "k", "v"))
    ms = matches(m)
    assert len(ms) == 1
    FusionOptimizer.fold_parallel_qkv_components(m, ms[0])
    assert m.nodes["RE0"].attributes["input_combined"] == [0, H, D, 1024]
    assert m.nodes["RE1"].attributes["input_combined"] == [512, Hkv, D, 1024]
    assert m.nodes["ATT"].attributes["v_combined"] == [768, Hkv, D, 1024]


def test_input_initializer_split_widths_work():
    m = build(use_attr_split=False)
    assert len(matches(m)) == 1


def test_declines_missing_v_seq_major_bit():
    # seq_major=3 sets Q|K only: V must carry its own bit for combined V.
    assert matches(build(seq_major=3)) == []


def test_declines_wrong_head_count():
    assert matches(build(wrong_heads=True)) == []


def test_declines_extra_reshape_consumer():
    assert matches(build(extra_reshape_reader=True)) == []


def test_declines_graph_output():
    assert matches(build(has_output=True)) == []


def test_declines_re_with_input_untransposed_unset():
    assert matches(build(re_untransposed=False)) == []


def test_declines_already_folded():
    m = build()
    ms = matches(m)
    FusionOptimizer.fold_parallel_qkv_components(m, ms[0])
    assert matches(m) == []
