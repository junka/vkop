"""Standalone tests for fuse_attention_flat_output.

fuse_attention_seq_major leaves the Attention's Y seq-major ([B,S,H,D]), whose
bytes are already the row-major [B,S,H*D] layout the o_proj MatMul reads, and
the graph still carries one Reshape per layer to relabel it. Folding that
Reshape into the op as `y_flat` removes the node (and its host-side shape
resolution and graph level) on the LLM (28) and the vision tower (24).

The pass only fires when:
  * Y carries the seq_major Y bit (bit 3) -- otherwise the bytes are [B,H,S,D];
  * the Y tensor has exactly one consumer, a Reshape with allowzero=0 and one
    output, reading Y as its data input (input 0);
  * the Reshape's target is [B,S,H*D] (rank 3) or [S,H*D] (rank 2, only when
    Y's batch dim is statically 1), and its last dim is H*D;
  * neither Y nor the Reshape output is a graph output.
"""
import numpy as np
import pytest
from onnx import numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

H = 16
Hkv = 8
HD = 128
B = 1
S = 5


def tdict(name, dims=None, dtype=10):
    return {"name": name, "shape": list(dims or []), "dtype": dtype}


def build(attrs=None, y_dims=None, rs_in_dims=None, rs_out_dims=None,
          allowzero=0, has_cache=False, multi_consumer=False, y_graph_out=False,
          rs_graph_out=False, rs_input0_other=False, rs_op="Reshape",
          consumer_op="MatMul"):
    """Assemble a post-seq-major Attention + trailing Reshape."""
    m = DAGBasedModel()
    if attrs is None:
        attrs = {"num_heads": H, "num_kv_heads": Hkv, "causal": 0, "scale": 0.1,
                 "seq_major": 12}
        if has_cache:
            attrs["has_cache"] = 1
    y_dims = list(y_dims or [-1, -1, H, HD])
    att_inputs = [
        tdict("q", [-1, H, -1, HD]),
        tdict("k", [-1, Hkv, -1, HD]),
        tdict("v", [-1, -1, Hkv * HD]),
    ]
    att_outputs = [tdict("y", y_dims)]
    if has_cache:
        att_inputs.append(tdict("past", [-1, 2, Hkv, -1, HD]))
        att_outputs.append(tdict("present", [-1, 2, Hkv, -1, HD]))
    att = Node("Attention", "ATT", dict(attrs), att_inputs, att_outputs)
    m.nodes["ATT"] = att

    rs_out_dims = list(rs_out_dims or [-1, -1, H * HD])
    rs_in_dims = list(rs_in_dims or y_dims)
    if rs_op == "Reshape":
        if rs_input0_other:
            m.nodes["CONST"] = Node("Constant", "CONST", {"value": np.zeros(1)},
                                    [], [tdict("shape0", [1])])
            m.nodes["RS"] = Node("Reshape", "RS", {"allowzero": allowzero},
                                 [tdict("shape0", [1]), tdict("y", rs_in_dims)],
                                 [tdict("flat", rs_out_dims)])
        else:
            m.nodes["RS"] = Node("Reshape", "RS", {"allowzero": allowzero},
                                 [tdict("y", rs_in_dims), tdict("shape", [3])],
                                 [tdict("flat", rs_out_dims)])
    else:
        m.nodes["RS"] = Node(rs_op, "RS", {}, [tdict("y", rs_in_dims)],
                             [tdict("flat", rs_out_dims)])
    cons_inputs = [tdict("flat", rs_out_dims), tdict("w", [H * HD, H * HD])]
    m.nodes["CONS"] = Node(consumer_op, "CONS", {}, cons_inputs,
                           [tdict("out", [-1, -1, H * HD])])
    if multi_consumer:
        m.nodes["CONS2"] = Node("Add", "CONS2", {},
                                [tdict("y", y_dims), tdict("z", y_dims)],
                                [tdict("out2", y_dims)])
    m.outputs = [tdict("out", [-1, -1, H * HD])]
    if y_graph_out:
        m.outputs.append(tdict("y", y_dims))
    if rs_graph_out:
        m.outputs.append(tdict("flat", rs_out_dims))
    m.build_dependencies()
    return m


def matches_of(dag):
    return FusionOptimizer.match_attention_flat_output(dag)


def fold(dag):
    ms = matches_of(dag)
    if not ms:
        return 0
    return sum(1 for m in ms
               if FusionOptimizer.fold_attention_flat_output(dag, m))


# ---------------------------------------------------------------- positives

def test_llm_rank3_flat_is_folded():
    m = build(attrs={"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                     "scale": 0.1, "seq_major": 12, "has_cache": 1},
              has_cache=True)
    assert fold(m) == 1
    att = m.nodes["ATT"]
    assert att.attributes["y_flat"] == 1
    assert att.outputs[0]["name"] == "flat"
    assert "RS" not in m.nodes
    assert att.outputs[1]["name"] == "present"


def test_visual_rank2_flat_batch1_is_folded():
    m = build(attrs={"num_heads": H, "num_kv_heads": H, "causal": 0,
                     "scale": 0.125, "seq_major": 1, "v_component": 2},
              y_dims=[1, -1, H, 64], rs_out_dims=[-1, H * 64],
              consumer_op="MatMul")
    m.nodes["ATT"].attributes["num_heads"] = H
    m.nodes["ATT"].inputs = [
        tdict("q", [-1, H, 64]),
        tdict("k", [-1, H, 64]),
        tdict("qkv", [-1, 3, H, 64]),
    ]
    m.nodes["ATT"].outputs = [tdict("y", [1, -1, H, 64])]
    m.nodes["CONS"].inputs[1] = tdict("w", [H * 64, H * 64])
    m.build_dependencies()
    assert fold(m) == 1
    att = m.nodes["ATT"]
    assert att.attributes["y_flat"] == 2
    assert att.outputs[0]["name"] == "flat"
    assert "RS" not in m.nodes


def test_static_batch_gt1_rank3_flat_is_folded():
    m = build(y_dims=[2, -1, H, HD], rs_out_dims=[2, -1, H * HD])
    assert fold(m) == 1
    assert m.nodes["ATT"].attributes["y_flat"] == 1


# ---------------------------------------------------------------- negatives

def test_y_not_seq_major_is_declined():
    m = build(attrs={"num_heads": H, "num_kv_heads": H, "causal": 0,
                     "seq_major": 4})
    assert matches_of(m) == []
    assert fold(m) == 0


def test_already_flat_is_declined():
    m = build(attrs={"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                     "seq_major": 12, "y_flat": 1})
    assert matches_of(m) == []


def test_allowzero_is_declined():
    m = build(allowzero=1)
    assert matches_of(m) == []


def test_wrong_last_dim_is_declined():
    m = build(rs_out_dims=[-1, -1, H * HD + 1])
    assert matches_of(m) == []


def test_wrong_first_dim_is_declined():
    m = build(y_dims=[1, -1, H, HD], rs_out_dims=[-1, -1, H * HD],
              rs_in_dims=[1, -1, H, HD])
    # rs shape [1, -1, H*HD] vs a target [3, -1, H*HD] is impossible here;
    # instead pin a concrete mismatch on the batch axis.
    m.nodes["RS"].outputs[0]["shape"] = [2, -1, H * HD]
    assert matches_of(m) == []


def test_element_count_mismatch_is_declined():
    m = build(y_dims=[1, 7, H, HD], rs_out_dims=[1, 7, H * HD + 2],
              rs_in_dims=[1, 7, H, HD])
    assert matches_of(m) == []


def test_multi_consumer_y_is_declined():
    m = build(multi_consumer=True)
    assert matches_of(m) == []


def test_y_graph_output_is_declined():
    m = build(y_graph_out=True)
    assert matches_of(m) == []


def test_reshape_graph_output_is_folded():
    """The Reshape output stays a graph output: the Attention takes over its
    name and writes the flat shape directly."""
    m = build(rs_graph_out=True)
    assert fold(m) == 1
    assert m.nodes["ATT"].outputs[0]["name"] == "flat"
    assert any(o["name"] == "flat" for o in m.outputs)


def test_rank2_flat_with_batch_gt1_is_declined():
    m = build(y_dims=[2, -1, H, HD], rs_out_dims=[-1, H * HD])
    assert matches_of(m) == []


def test_rank2_flat_with_unknown_batch_is_declined():
    m = build(y_dims=[-1, -1, H, HD], rs_out_dims=[-1, H * HD])
    assert matches_of(m) == []


def test_reshape_with_y_as_shape_input_is_declined():
    m = build(rs_input0_other=True)
    assert matches_of(m) == []


def test_non_reshape_consumer_is_declined():
    m = build(rs_op="Transpose")
    assert matches_of(m) == []
