"""ort_lower: the fused vkop graph, lowered back to ONNX ORT can run.

Two layers of evidence:

  * per-op: a DAG holding one vkop node (the form a fusion pass emits) is
    lowered and run in ORT against a numpy model of what the kernel computes
    (ops/*.hpp). This pins the lowering's reading of each vkop attribute.
  * end to end: an ONNX graph goes through the real converter up to the end
    of fusion, is lowered, and ORT(source) must equal ORT(lowered) on every
    tensor name both expose. This is the check the tool exists for -- a pass
    that changed the math shows up here without a GPU.

onnxruntime is not a converter dependency; the module skips without it.
"""
import contextlib
import io
import os

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

ort = pytest.importorskip("onnxruntime")

from onnx2vkop.dag import DAGBasedModel, Node  # noqa: E402
from onnx2vkop.ort_lower import (LoweringError, lower_dag,  # noqa: E402
                                 upcast_model_to_fp32)

F32 = TensorProto.FLOAT
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RNG = np.random.default_rng(1234)


def td(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def make_dag(nodes, inputs, outputs, inits=None):
    dag = DAGBasedModel()
    dag.inputs = list(inputs)
    dag.outputs = list(outputs)
    for name, arr in (inits or {}).items():
        dag.initializers[name] = numpy_helper.from_array(arr, name)
    for n in nodes:
        dag.add_node(n)
    dag.onnx_opset = 17
    return dag


def run_lowered(dag, feeds):
    model = lower_dag(dag)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, sess.run(None, feeds)))


def rnd(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def close(a, b, tol=1e-5):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


# ----------------------------------------------------------------- per-op

def test_rmsnorm():
    x, w = rnd(2, 5, 16), rnd(16)
    dag = make_dag([Node("RMSNorm", "rn", {"eps": 1e-6, "axis": -1},
                         [td("x", x.shape), td("w", w.shape)],
                         [td("y", x.shape)])],
                   [td("x", x.shape)], [td("y", x.shape)], {"w": w})
    y = run_lowered(dag, {"x": x})["y"]
    ref = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
    close(y, ref)


def test_rmsnorm_residual_adds_and_exposes_the_sum():
    # fuse_residual_rmsnorm: [a, w, b] -> [RMSNorm(a + b), a + b]. The sum keeps
    # the folded Add's name and is read by the next residual add, so both the
    # add and the second output must survive lowering.
    a, b, w = rnd(2, 5, 16), rnd(2, 5, 16), rnd(16)
    dag = make_dag([Node("RMSNorm", "rn", {"eps": 1e-6, "axis": -1,
                                            "residual": 1},
                         [td("a", a.shape), td("w", w.shape), td("b", b.shape)],
                         [td("y", a.shape), td("h", a.shape)])],
                   [td("a", a.shape), td("b", b.shape)],
                   [td("y", a.shape), td("h", a.shape)], {"w": w})
    out = run_lowered(dag, {"a": a, "b": b})
    h = a + b
    close(out["h"], h)
    close(out["y"], h / np.sqrt((h * h).mean(-1, keepdims=True) + 1e-6) * w)


def test_reduce():
    x = rnd(3, 4, 5)
    dag = make_dag([Node("Reduce", "r", {"reduce_op": "sum_square",
                                         "axes": [1], "keepdims": 0},
                         [td("x", x.shape)], [td("y", [3, 5])])],
                   [td("x", x.shape)], [td("y", [3, 5])])
    close(run_lowered(dag, {"x": x})["y"], (x * x).sum(1))


def test_fused_elemwise_program():
    # out = silu(a) * b + 0.5  ->  words: SILU r2=a ; MUL r3=r2*b ; ADD r0=r3+s0
    a, b = rnd(2, 8), rnd(8)
    ops = [14, 2, 0, 0, 3, 3, 2, 1, 1, 0, 3, 100]
    dag = make_dag([Node("FusedElemwise", "fe",
                         {"ops": ops, "scalars": [0.5], "input_shapes": [],
                          "out_shape": [2, 8], "rank": 2},
                         [td("a", a.shape), td("b", b.shape)],
                         [td("y", a.shape)])],
                   [td("a", a.shape), td("b", b.shape)], [td("y", a.shape)])
    ref = a / (1 + np.exp(-a)) * b + 0.5
    close(run_lowered(dag, {"a": a, "b": b})["y"], ref)


def rope_ref(x, cos, sin):
    """x [..., S, D] with cos/sin broadcastable; rotate_half on the first
    cos.shape[-1] dims, the rest passes through."""
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    rot = np.concatenate([-xr[..., rd // 2:], xr[..., :rd // 2]], -1)
    return np.concatenate([xr * cos + rot * sin, xp], -1)


@pytest.mark.parametrize("rd", [8, 6])
def test_rotary_default_and_partial(rd):
    B, H, S, D = 1, 3, 4, 8
    x = rnd(B, H, S, D)
    cos, sin = rnd(B, S, rd), rnd(B, S, rd)       # Unsqueeze folded away
    dag = make_dag([Node("RotaryEmbedding", "re", {},
                         [td("x", x.shape), td("c", cos.shape),
                          td("s", sin.shape)], [td("y", x.shape)])],
                   [td("x", x.shape), td("c", cos.shape), td("s", sin.shape)],
                   [td("y", x.shape)])
    y = run_lowered(dag, {"x": x, "c": cos, "s": sin})["y"]
    close(y, rope_ref(x, cos[:, None], sin[:, None]))


def test_rotary_untransposed():
    B, S, H, D = 1, 5, 2, 8
    x = rnd(B, S, H, D)
    cos, sin = rnd(B, 1, S, D), rnd(B, 1, S, D)
    dag = make_dag([Node("RotaryEmbedding", "re", {"input_untransposed": 1},
                         [td("x", x.shape), td("c", cos.shape),
                          td("s", sin.shape)], [td("y", [B, H, S, D])])],
                   [td("x", x.shape), td("c", cos.shape), td("s", sin.shape)],
                   [td("y", [B, H, S, D])])
    y = run_lowered(dag, {"x": x, "c": cos, "s": sin})["y"]
    close(y, rope_ref(x.transpose(0, 2, 1, 3), cos, sin))


def test_rotary_fused_rmsnorm():
    # fuse_rmsnorm_into_rotary: norm_eps + a 4th weight input -> the lowered
    # graph applies RMSNorm over the last dim before the rotation.
    B, S, H, D = 1, 5, 2, 8
    x, w = rnd(B, S, H, D), rnd(D)
    cos, sin = rnd(B, S, D), rnd(B, S, D)
    dag = make_dag([Node("RotaryEmbedding", "re",
                         {"input_untransposed": 1, "norm_eps": 1e-6},
                         [td("x", x.shape), td("c", cos.shape),
                          td("s", sin.shape), td("w", w.shape)],
                         [td("y", [B, H, S, D])])],
                   [td("x", x.shape), td("c", cos.shape), td("s", sin.shape),
                    td("w", w.shape)], [td("y", [B, H, S, D])], {"w": w})
    y = run_lowered(dag, {"x": x, "c": cos, "s": sin})["y"]
    n = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
    close(y, rope_ref(n.transpose(0, 2, 1, 3), cos, sin))


def test_rotary_component_seq_major():
    S, C, H, D = 6, 3, 2, 8
    x = rnd(S, C, H, D)
    cos, sin = rnd(S, D), rnd(S, D)
    dag = make_dag([Node("RotaryEmbedding", "re", {"input_component": 1},
                         [td("x", x.shape), td("c", cos.shape),
                          td("s", sin.shape)], [td("y", [S, H, D])])],
                   [td("x", x.shape), td("c", cos.shape), td("s", sin.shape)],
                   [td("y", [S, H, D])])
    y = run_lowered(dag, {"x": x, "c": cos, "s": sin})["y"]
    close(y, rope_ref(x[:, 1], cos[:, None], sin[:, None]))


def test_rotary_input_combined_with_norm():
    # fuse_parallel_qkv_components: X is the merged [B,S,C_total] projection;
    # component Q is window [offset, H, D, stride]. The lowerer slices, applies
    # the fused RMSNorm per head, transposes to head-major and rotates.
    B, S, H, D, C_total, off = 2, 3, 2, 8, 24, 8
    x = rnd(B, S, C_total)
    w = rnd(D)
    cos, sin = rnd(B, S, D), rnd(B, S, D)
    spec = [off, H, D, C_total]
    dag = make_dag([Node("RotaryEmbedding", "re",
                         {"input_combined": spec, "norm_eps": 1e-6},
                         [td("x", x.shape), td("c", cos.shape),
                          td("s", sin.shape), td("w", w.shape)],
                         [td("y", [B, H, S, D])])],
                   [td("x", x.shape), td("c", cos.shape), td("s", sin.shape),
                    td("w", w.shape)], [td("y", [B, H, S, D])], {"w": w})
    y = run_lowered(dag, {"x": x, "c": cos, "s": sin})["y"]
    comp = x[..., off:off + H * D].reshape(B, S, H, D)
    n = comp / np.sqrt((comp * comp).mean(-1, keepdims=True) + 1e-6) * w
    ref = rope_ref(n.transpose(0, 2, 1, 3), cos[:, None], sin[:, None])
    close(y, ref)


def test_rotary_input_combined_without_norm():
    B, S, H, D, C_total, off = 1, 4, 3, 8, 48, 16
    x = rnd(B, S, C_total)
    cos, sin = rnd(B, S, D), rnd(B, S, D)
    spec = [off, H, D, C_total]
    dag = make_dag([Node("RotaryEmbedding", "re", {"input_combined": spec},
                         [td("x", x.shape), td("c", cos.shape),
                          td("s", sin.shape)], [td("y", [B, H, S, D])])],
                   [td("x", x.shape), td("c", cos.shape), td("s", sin.shape)],
                   [td("y", [B, H, S, D])])
    y = run_lowered(dag, {"x": x, "c": cos, "s": sin})["y"]
    comp = x[..., off:off + H * D].reshape(B, S, H, D).transpose(0, 2, 1, 3)
    close(y, rope_ref(comp, cos[:, None], sin[:, None]))


def test_attention_v_combined_with_cache():
    # V is the merged [B,S,C_total] projection with V in a trailing window;
    # Q/K are head-major native, V's seq_major bit is set, Y stays native.
    B, H, Hkv, S, P, D, C_total, off = 1, 4, 2, 2, 3, 8, 32, 16
    q = rnd(B, H, S, D)
    k = rnd(B, Hkv, S, D)
    qkv = rnd(B, S, C_total)
    past = rnd(B, 2, Hkv, P, D)
    spec = [off, Hkv, D, C_total]
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                          "has_cache": 1, "seq_major": 4, "v_combined": spec,
                          "scale": 0.5},
                         [td("q", q.shape), td("k", k.shape),
                          td("qkv", qkv.shape), td("past", past.shape)],
                         [td("y", q.shape),
                          td("present", [1, 2, Hkv, P + S, D])])],
                   [td(n, a.shape) for n, a in
                    (("q", q), ("k", k), ("qkv", qkv), ("past", past))],
                   [td("y", q.shape), td("present", [1, 2, Hkv, P + S, D])])
    r = run_lowered(dag, {"q": q, "k": k, "qkv": qkv, "past": past})
    vn = qkv[..., off:off + Hkv * D].reshape(B, S, Hkv, D)
    vn = vn.transpose(0, 2, 1, 3)
    kfull = np.concatenate([past[:, 0], k], 2)
    vfull = np.concatenate([past[:, 1], vn], 2)
    close(r["present"], np.stack([kfull, vfull], 1))
    close(r["y"], attn_ref(q, kfull, vfull, 0.5), 1e-4)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def attn_ref(q, k, v, scale, mask=None, causal=False):
    rep = q.shape[1] // k.shape[1]
    k, v = np.repeat(k, rep, 1), np.repeat(v, rep, 1)
    s = q @ k.transpose(0, 1, 3, 2) * scale
    if mask is not None:
        s = s + mask
    if causal:
        S, KV = s.shape[-2:]
        s = np.where(np.arange(KV)[None] <= (KV - S) + np.arange(S)[:, None],
                     s, -np.inf)
    return softmax(s) @ v


def test_attention_gqa_mask_scale():
    B, H, Hkv, S, KV, D = 1, 4, 2, 3, 5, 8
    q, k, v = rnd(B, H, S, D), rnd(B, Hkv, KV, D), rnd(B, Hkv, KV, D)
    mask = rnd(B, 1, S, KV)
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                          "scale": 0.3, "mask_causal": 1},
                         [td("q", q.shape), td("k", k.shape), td("v", v.shape),
                          td("m", mask.shape)], [td("y", q.shape)])],
                   [td(n, a.shape) for n, a in
                    (("q", q), ("k", k), ("v", v), ("m", mask))],
                   [td("y", q.shape)])
    y = run_lowered(dag, {"q": q, "k": k, "v": v, "m": mask})["y"]
    close(y, attn_ref(q, k, v, 0.3, mask), 1e-4)


def test_attention_with_unknown_head_count_reads_it_from_q():
    """num_heads = -1 (Q's head axis dynamic at conversion, Qwen3.5): the
    repeat factor comes from the runtime shapes."""
    B, H, Hkv, S, KV, D = 1, 4, 2, 3, 5, 8
    q, k, v = rnd(B, H, S, D), rnd(B, Hkv, KV, D), rnd(B, Hkv, KV, D)
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": -1, "num_kv_heads": Hkv, "causal": 0},
                         [td("q", [-1, -1, -1, D]), td("k", [-1, Hkv, -1, D]),
                          td("v", [-1, Hkv, -1, D])], [td("y", [-1, -1, -1, D])])],
                   [td(n, a.shape) for n, a in (("q", q), ("k", k), ("v", v))],
                   [td("y", q.shape)])
    y = run_lowered(dag, {"q": q, "k": k, "v": v})["y"]
    close(y, attn_ref(q, k, v, 1.0), 1e-4)


def test_attention_causal():
    B, H, S, KV, D = 1, 2, 3, 6, 4
    q, k, v = rnd(B, H, S, D), rnd(B, H, KV, D), rnd(B, H, KV, D)
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": H, "causal": 1},
                         [td("q", q.shape), td("k", k.shape), td("v", v.shape)],
                         [td("y", q.shape)])],
                   [td(n, a.shape) for n, a in (("q", q), ("k", k), ("v", v))],
                   [td("y", q.shape)])
    y = run_lowered(dag, {"q": q, "k": k, "v": v})["y"]
    close(y, attn_ref(q, k, v, 1.0, causal=True), 1e-4)


def test_attention_kv_cache_present():
    H, Hkv, S, P, D = 4, 2, 2, 3, 8
    q, kn, vn = rnd(1, H, S, D), rnd(1, Hkv, S, D), rnd(1, Hkv, S, D)
    past = rnd(1, 2, Hkv, P, D)
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                          "has_cache": 1},
                         [td("q", q.shape), td("kn", kn.shape),
                          td("vn", vn.shape), td("past", past.shape)],
                         [td("y", q.shape), td("present", [1, 2, Hkv, P + S, D])])],
                   [td(n, a.shape) for n, a in
                    (("q", q), ("kn", kn), ("vn", vn), ("past", past))],
                   [td("y", q.shape), td("present", [1, 2, Hkv, P + S, D])])
    r = run_lowered(dag, {"q": q, "kn": kn, "vn": vn, "past": past})
    k = np.concatenate([past[:, 0], kn], 2)
    v = np.concatenate([past[:, 1], vn], 2)
    close(r["present"], np.stack([k, v], 1))
    close(r["y"], attn_ref(q, k, v, 1.0), 1e-4)


def test_attention_seq_major_rank3_v_component():
    S, C, H, D = 5, 3, 2, 8
    q, k = rnd(S, H, D), rnd(S, H, D)
    qkv = rnd(S, C, H, D)
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": H, "causal": 0,
                          "seq_major": 1, "v_component": 2, "scale": 0.25},
                         [td("q", q.shape), td("k", k.shape),
                          td("qkv", qkv.shape)], [td("y", [1, S, H, D])])],
                   [td(n, a.shape) for n, a in
                    (("q", q), ("k", k), ("qkv", qkv))],
                   [td("y", [1, S, H, D])])
    y = run_lowered(dag, {"q": q, "k": k, "qkv": qkv})["y"]
    t = lambda a: a.transpose(1, 0, 2)[None]           # [S,H,D] -> [1,H,S,D]
    ref = attn_ref(t(q), t(k), t(qkv[:, 2]), 0.25).transpose(0, 2, 1, 3)
    close(y, ref, 1e-4)


def test_attention_per_operand_seq_major_mask():
    """seq_major as the per-operand bitmask: Q/K native, V [B,S,Hkv,D], Y
    [B,S,H,D] (mask 4|8 = 12) -- the shape fuse_attention_seq_major leaves
    on a transformer graph."""
    B, H, Hkv, S, KV, D = 1, 4, 2, 3, 5, 8
    q, k = rnd(B, H, S, D), rnd(B, Hkv, KV, D)
    v = rnd(B, KV, Hkv, D)                      # seq-major
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                          "scale": 0.3, "seq_major": 12},
                         [td("q", q.shape), td("k", k.shape),
                          td("v", v.shape)], [td("y", [B, S, H, D])])],
                   [td(n, a.shape) for n, a in (("q", q), ("k", k), ("v", v))],
                   [td("y", [B, S, H, D])])
    y = run_lowered(dag, {"q": q, "k": k, "v": v})["y"]
    ref = attn_ref(q, k, v.transpose(0, 2, 1, 3), 0.3).transpose(0, 2, 1, 3)
    close(y, ref, 1e-4)


def test_attention_per_operand_mask_legacy_one_is_all():
    """seq_major=1 keeps the legacy 'all operands seq-major' reading."""
    B, H, Hkv, S, KV, D = 1, 4, 2, 3, 5, 8
    q, k, v = (rnd(B, S, H, D), rnd(B, KV, Hkv, D), rnd(B, KV, Hkv, D))
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                          "scale": 0.3, "seq_major": 1},
                         [td("q", q.shape), td("k", k.shape),
                          td("v", v.shape)], [td("y", [B, S, H, D])])],
                   [td(n, a.shape) for n, a in (("q", q), ("k", k), ("v", v))],
                   [td("y", [B, S, H, D])])
    y = run_lowered(dag, {"q": q, "k": k, "v": v})["y"]
    # q is named q but given [B,S,H,D] bytes here; interpret accordingly.
    qb = q.transpose(0, 2, 1, 3)
    kb = k.transpose(0, 2, 1, 3)
    vb = v.transpose(0, 2, 1, 3)
    ref = attn_ref(qb, kb, vb, 0.3).transpose(0, 2, 1, 3)
    close(y, ref, 1e-4)


def test_attention_flat_output_rank3():
    """fuse_attention_flat_output: Y is published as [B,S,H*D] directly (no
    Reshape node in the lowered graph)."""
    B, H, Hkv, S, KV, D = 2, 4, 2, 3, 5, 8
    q, k = rnd(B, H, S, D), rnd(B, Hkv, KV, D)
    v = rnd(B, KV, Hkv, D)                      # seq-major
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": Hkv, "causal": 0,
                          "scale": 0.3, "seq_major": 12, "y_flat": 1},
                         [td("q", q.shape), td("k", k.shape),
                          td("v", v.shape)],
                         [td("y", [B, S, H * D])])],
                   [td(n, a.shape) for n, a in (("q", q), ("k", k), ("v", v))],
                   [td("y", [B, S, H * D])])
    r = run_lowered(dag, {"q": q, "k": k, "v": v})
    ref = attn_ref(q, k, v.transpose(0, 2, 1, 3), 0.3)
    ref = ref.transpose(0, 2, 1, 3).reshape(B, S, H * D)
    close(r["y"], ref, 1e-4)


def test_attention_flat_output_rank2():
    """Visual form: Y is published as [S,H*D] (batch 1)."""
    S, H, D = 4, 4, 8
    q, k, v = rnd(S, H, D), rnd(S, H, D), rnd(S, H, D)
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": H, "causal": 0,
                          "scale": 0.25, "seq_major": 1, "y_flat": 2},
                         [td("q", q.shape), td("k", k.shape),
                          td("v", v.shape)], [td("y", [S, H * D])])],
                   [td(n, a.shape) for n, a in (("q", q), ("k", k), ("v", v))],
                   [td("y", [S, H * D])])
    r = run_lowered(dag, {"q": q, "k": k, "v": v})
    t = lambda a: a.transpose(1, 0, 2)[None]           # [S,H,D] -> [1,H,S,D]
    ref = attn_ref(t(q), t(k), t(v), 0.25).transpose(0, 2, 1, 3)
    close(r["y"], ref.reshape(S, H * D), 1e-4)


def test_attention_flat_output_requires_y_seq_major():
    S, H, D = 4, 4, 8
    q, k, v = rnd(S, H, D), rnd(S, H, D), rnd(S, H, D)
    dag = make_dag([Node("Attention", "a",
                         {"num_heads": H, "num_kv_heads": H, "causal": 0,
                          "y_flat": 1},
                         [td("q", q.shape), td("k", k.shape),
                          td("v", v.shape)], [td("y", [S, H * D])])],
                   [td(n, a.shape) for n, a in (("q", q), ("k", k), ("v", v))],
                   [td("y", [S, H * D])])
    with pytest.raises(LoweringError):
        lower_dag(dag)


def test_matmul_transb_and_gqa_b():
    a, b = rnd(1, 4, 3, 8), rnd(1, 2, 5, 8)           # B has 2 kv heads, transB
    dag = make_dag([Node("MatMul", "mm", {"transB": 1},
                         [td("a", a.shape), td("b", b.shape)],
                         [td("y", [1, 4, 3, 5])])],
                   [td("a", a.shape), td("b", b.shape)], [td("y", [1, 4, 3, 5])])
    y = run_lowered(dag, {"a": a, "b": b})["y"]
    close(y, a @ np.repeat(b, 2, 1).transpose(0, 1, 3, 2), 1e-4)


def test_matmul_gqa_b_with_a_dynamic_a_takes_heads_from_the_output():
    """Phi-4's QK^T: A declared [-1,-1,-1,-1], B [-1,8,-1,128], Y [-1,24,..];
    with the epilogue scale + mask folded in."""
    a, b, m = rnd(1, 4, 3, 8), rnd(1, 2, 5, 8), rnd(1, 1, 3, 5)
    dag = make_dag([Node("MatMul", "mm",
                         {"transB": 1, "epi_scale": 0.5, "epi_bias": 1},
                         [td("a", [-1, -1, -1, -1]), td("b", [-1, 2, -1, 8]),
                          td("m", [-1, 1, -1, -1])],
                         [td("y", [-1, 4, -1, -1])])],
                   [td("a", a.shape), td("b", b.shape), td("m", m.shape)],
                   [td("y", [1, 4, 3, 5])])
    y = run_lowered(dag, {"a": a, "b": b, "m": m})["y"]
    close(y, a @ np.repeat(b, 2, 1).transpose(0, 1, 3, 2) * 0.5 + m, 1e-4)


@pytest.mark.parametrize("kind,c0,c1", [
    (1, 0.7978515625, 0.044708251953125),
    (2, 1.4140625, None),
])
def test_matmul_col_bias_gelu(kind, c0, c1):
    """The fused GELU pack-pass contract lowers to MatMul + Add(bias) + the
    GELU decomposition the FusedElemwise it replaced used."""
    from scipy.special import erf as _erf
    K, N = 8, 16
    a, w, b = rnd(3, K), rnd(K, N), rnd(N)
    attrs = {"col_bias": [1], "gelu": [kind],
             "gelu_c0": repr(c0)}
    if c1 is not None:
        attrs["gelu_c1"] = repr(c1)
    dag = make_dag([Node("MatMul", "mm", attrs,
                         [td("a", a.shape), td("w", w.shape),
                          td("b", b.shape)],
                         [td("y", [3, N])])],
                   [td("a", a.shape)], [td("y", [3, N])],
                   {"w": w, "b": b})
    y = run_lowered(dag, {"a": a})["y"]
    z = a @ w + b
    if kind == 1:
        ref = 0.5 * z * (1 + np.tanh(c0 * (z + c1 * z ** 3)))
    else:
        ref = 0.5 * z * (1 + _erf(z / c0))
    close(y, ref, 1e-4)


def test_matmul_col_bias_without_gelu():
    K, N = 8, 16
    a, w, b = rnd(3, K), rnd(K, N), rnd(N)
    dag = make_dag([Node("MatMul", "mm", {"col_bias": [1]},
                         [td("a", a.shape), td("w", w.shape),
                          td("b", b.shape)],
                         [td("y", [3, N])])],
                   [td("a", a.shape)], [td("y", [3, N])],
                   {"w": w, "b": b})
    close(run_lowered(dag, {"a": a})["y"], a @ w + b, 1e-5)


def test_matmul_swiglu_interleaved_weight():
    K, N = 8, 12
    x, g, u = rnd(2, K), rnd(K, N), rnd(K, N)
    gu = np.concatenate([g.reshape(K, N // 4, 4), u.reshape(K, N // 4, 4)],
                        axis=2).reshape(K, 2 * N)      # fold_swiglu_gate_up
    dag = make_dag([Node("MatMul", "mm", {"swiglu": [1]},
                         [td("x", x.shape), td("w", gu.shape)],
                         [td("y", [2, N])])],
                   [td("x", x.shape)], [td("y", [2, N])], {"w": gu})
    xg = x @ g
    close(run_lowered(dag, {"x": x})["y"], xg / (1 + np.exp(-xg)) * (x @ u), 1e-4)


def test_matmul_swiglu_interleaved_weight_trans_b():
    # transB=1 stores the fold as [2N, K] with ROWS interleaved four at a time
    # (fold_swiglu_gate_up's trans_b branch), the transpose of the [K, 2N] case.
    K, N = 8, 12
    x, g, u = rnd(2, K), rnd(N, K), rnd(N, K)
    gu = np.concatenate([g.reshape(N // 4, 4, K), u.reshape(N // 4, 4, K)],
                        axis=1).reshape(2 * N, K)
    dag = make_dag([Node("MatMul", "mm", {"swiglu": [1], "transB": 1},
                         [td("x", x.shape), td("w", gu.shape)],
                         [td("y", [2, N])])],
                   [td("x", x.shape)], [td("y", [2, N])], {"w": gu})
    xg = x @ g.T
    close(run_lowered(dag, {"x": x})["y"],
          xg / (1 + np.exp(-xg)) * (x @ u.T), 1e-4)


def test_matmul_down_act_lane_major():
    K, N, O = 8, 12, 6                                 # N_up 12 -> padded 16
    x, g, u, d = rnd(2, K), rnd(K, N), rnd(K, N), rnd(N, O)
    pad = (N + 7) // 8 * 8

    def lane(w):
        f = np.zeros((K, pad), np.float32)
        f[:, :N] = w
        return f.reshape(K, pad // 8, 8)
    dag = make_dag([Node("MatMul", "mm", {"down_act": [1]},
                         [td("x", x.shape), td("wd", d.shape),
                          td("wg", [K, pad // 8, 8]), td("wu", [K, pad // 8, 8])],
                         [td("y", [2, O])])],
                   [td("x", x.shape)], [td("y", [2, O])],
                   {"wd": d, "wg": lane(g), "wu": lane(u)})
    xg = x @ g
    ref = (xg / (1 + np.exp(-xg)) * (x @ u)) @ d
    close(run_lowered(dag, {"x": x})["y"], ref, 1e-4)


@pytest.mark.parametrize("trans_b", [0, 1])
def test_matmul_int8_weight_scale(trans_b):
    K, N = 8, 6
    q = RNG.integers(-127, 128, size=(N, K) if trans_b else (K, N)).astype(np.int8)
    s = (RNG.random(N) * 0.05).astype(np.float32)
    x = rnd(3, K)
    dag = make_dag([Node("MatMul", "mm", {"transB": trans_b},
                         [td("x", x.shape), td("q", q.shape, TensorProto.INT8),
                          td("s", s.shape)], [td("y", [3, N])])],
                   [td("x", x.shape)], [td("y", [3, N])], {"q": q, "s": s})
    w = q.astype(np.float32) * (s[:, None] if trans_b else s[None])
    ref = x @ (w.T if trans_b else w)
    close(run_lowered(dag, {"x": x})["y"], ref, 1e-4)


def test_matmul_exec_only_quant_attr_is_stripped():
    """--matmul-quant stamps matmul_quant='fp8row448' on MatMul nodes; it only
    selects the runtime route and must not change the ORT reference math."""
    K, N = 8, 6
    a, w = rnd(3, K), rnd(K, N)
    dag = make_dag([Node("MatMul", "mm", {"matmul_quant": "fp8row448"},
                         [td("a", a.shape), td("w", w.shape)],
                         [td("y", [3, N])])],
                   [td("a", a.shape)], [td("y", [3, N])], {"w": w})
    close(run_lowered(dag, {"a": a})["y"], a @ w, 1e-5)


def test_matmul_epilogue_scale_bias_softmax():
    a, b, bias = rnd(1, 2, 3, 4), rnd(1, 2, 4, 6), rnd(1, 1, 3, 6)
    dag = make_dag([Node("MatMul", "mm",
                         {"epi_scale": 0.5, "epi_bias": 1, "attn_softmax": 1},
                         [td("a", a.shape), td("b", b.shape),
                          td("bias", bias.shape)], [td("y", [1, 2, 3, 6])])],
                   [td(n, v.shape) for n, v in
                    (("a", a), ("b", b), ("bias", bias))],
                   [td("y", [1, 2, 3, 6])])
    y = run_lowered(dag, {"a": a, "b": b, "bias": bias})["y"]
    close(y, softmax((a @ b) * 0.5 + bias), 1e-5)


def test_conv_swish_activation():
    x, w = rnd(1, 2, 5, 5), rnd(3, 2, 3, 3)
    dag = make_dag([Node("Conv", "c",
                         {"activation": "Swish", "pads": [1, 1, 1, 1],
                          "weight_pack": 1, "weight_transpose": 1},
                         [td("x", x.shape), td("w", w.shape)],
                         [td("y", [1, 3, 5, 5])])],
                   [td("x", x.shape)], [td("y", [1, 3, 5, 5])], {"w": w})
    y = run_lowered(dag, {"x": x})["y"]
    sess = ort.InferenceSession(helper.make_model(helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])], "g",
        [helper.make_tensor_value_info("x", F32, x.shape)],
        [helper.make_tensor_value_info("y", F32, None)],
        [numpy_helper.from_array(w, "w")]),
        opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    ).SerializeToString(),
        providers=["CPUExecutionProvider"])
    c = sess.run(None, {"x": x})[0]
    close(y, c / (1 + np.exp(-c)), 1e-5)


def ort_conv_ref(xp, w, bias=None, op="Conv", **attrs):
    """Run a plain ORT Conv/ConvTranspose on a pre-padded numpy input."""
    inits = [numpy_helper.from_array(w, "w")]
    ins = ["x", "w"]
    if bias is not None:
        inits.append(numpy_helper.from_array(bias, "b"))
        ins.append("b")
    sess = ort.InferenceSession(helper.make_model(helper.make_graph(
        [helper.make_node(op, ins, ["y"], **attrs)], "g",
        [helper.make_tensor_value_info("x", F32, xp.shape)],
        [helper.make_tensor_value_info("y", F32, None)], inits),
        opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    ).SerializeToString(), providers=["CPUExecutionProvider"])
    return sess.run(None, {"x": xp})[0]


def test_conv_edge_pad_mode_emits_edge_pad_before_conv():
    """pad_mode=1 folds Pad(mode=edge) into Conv; lowering restores the Pad."""
    # 1-D Conv with the VAE's asymmetric spatial pads [5, 6].
    x, w, b = rnd(1, 2, 9), rnd(3, 2, 5), rnd(3)
    xp = np.pad(x, ((0, 0), (0, 0), (5, 6)), mode="edge")
    ref = ort_conv_ref(xp, w, b, "Conv", strides=[1])
    dag = make_dag([Node("Conv", "c", {"pads": [5, 6], "pad_mode": 1},
                         [td("x", x.shape), td("w", w.shape),
                          td("b", b.shape)],
                         [td("y", list(ref.shape))])],
                   [td("x", x.shape)], [td("y", list(ref.shape))],
                   {"w": w, "b": b})
    y = run_lowered(dag, {"x": x})["y"]
    assert y.shape == ref.shape
    close(y, ref, 1e-5)

    # 2-D Conv with asymmetric begin/end on both axes.
    x2, w2 = rnd(1, 2, 4, 5), rnd(3, 2, 3, 3)
    xp2 = np.pad(x2, ((0, 0), (0, 0), (1, 2), (2, 1)), mode="edge")
    ref2 = ort_conv_ref(xp2, w2, None, "Conv", pads=[0, 0, 0, 0])
    out_shape = list(ref2.shape)
    dag2 = make_dag([Node("Conv", "c",
                          {"pads": [1, 2, 2, 1], "pad_mode": 1},
                          [td("x", x2.shape), td("w", w2.shape)],
                          [td("y", out_shape)])],
                    [td("x", x2.shape)], [td("y", out_shape)], {"w": w2})
    y2 = run_lowered(dag2, {"x": x2})["y"]
    assert y2.shape == ref2.shape
    close(y2, ref2, 1e-5)


def test_convtranspose_edge_pad_mode_emits_edge_pad_before_op():
    x, w, b = rnd(1, 4, 6), rnd(4, 2, 4), rnd(8)
    xp = np.pad(x, ((0, 0), (0, 0), (2, 1)), mode="edge")
    dag = make_dag([Node("ConvTranspose", "ct",
                         {"pads": [2, 1], "pad_mode": 1,
                          "strides": [2], "group": 4},
                         [td("x", x.shape), td("w", w.shape),
                          td("b", b.shape)],
                         [td("y", [1, 8, 13])])],
                   [td("x", x.shape)], [td("y", [1, 8, 13])],
                   {"w": w, "b": b})
    y = run_lowered(dag, {"x": x})["y"]
    # Reference: ConvTranspose on the replicate-padded input, pads 0.
    ref = ort_conv_ref(xp, w, b, "ConvTranspose", strides=[2], group=4)
    assert y.shape == ref.shape
    close(y, ref, 1e-5)


def test_convtranspose_out_crop_lowered_to_slice():
    """out_crop (folded from a following Slice) lowers to ConvTranspose+Slice."""
    x, w, b = rnd(1, 4, 6), rnd(4, 2, 4), rnd(8)
    xp = np.pad(x, ((0, 0), (0, 0), (2, 1)), mode="edge")
    dag = make_dag([Node("ConvTranspose", "ct",
                         {"pads": [2, 1], "pad_mode": 1, "out_crop": [3, 5],
                          "strides": [2], "group": 4},
                         [td("x", x.shape), td("w", w.shape),
                          td("b", b.shape)],
                         [td("y", [1, 8, 5])])],
                   [td("x", x.shape)], [td("y", [1, 8, 5])],
                   {"w": w, "b": b})
    y = run_lowered(dag, {"x": x})["y"]
    ref = ort_conv_ref(xp, w, b, "ConvTranspose", strides=[2], group=4)
    ref = ref[:, :, 3:ref.shape[2] - 5]
    assert y.shape == ref.shape
    close(y, ref, 1e-5)


def test_convtranspose_snake_activation_lowered():
    """activation=Snake (folded FusedElemwise) lowers to ConvTranspose followed
    by x + sin(alpha*x)^2 * ib with per-channel alpha/ib rows."""
    for is2d in (False, True):
        if is2d:
            # OC = w.shape[1] * group = 2 * 2 = 4
            x, w, b = rnd(1, 4, 4, 3), rnd(4, 2, 3, 3), rnd(4)
            alpha, ib = rnd(1, 4, 1, 1), rnd(1, 4, 1, 1)
            attrs = {"strides": [2, 2], "pads": [1, 1, 1, 1],
                     "output_padding": [1, 1], "group": 2}
            ref_ct = ort_conv_ref(x, w, b, "ConvTranspose", **attrs)
            y_shape = list(ref_ct.shape)
        else:
            x, w, b = rnd(1, 4, 6), rnd(4, 2, 4), rnd(8)
            alpha, ib = rnd(1, 8, 1), rnd(1, 8, 1)
            attrs = {"strides": [2], "pads": [2, 1], "pad_mode": 1,
                     "group": 4}
            xp = np.pad(x, ((0, 0), (0, 0), (2, 1)), mode="edge")
            ref_ct = ort_conv_ref(xp, w, b, "ConvTranspose", strides=[2],
                                  group=4)
            y_shape = list(ref_ct.shape)
        params = np.stack([alpha.reshape(-1), ib.reshape(-1)], 0).astype(
            np.float32)
        dag = make_dag([
            Node("ConvTranspose", "ct",
                 dict(attrs, activation="Snake"),
                 [td("x", x.shape), td("w", w.shape), td("b", b.shape),
                  td("params", params.shape)],
                 [td("y", y_shape)])],
            [td("x", x.shape)], [td("y", y_shape)],
            {"w": w, "b": b, "params": params})
        y = run_lowered(dag, {"x": x})["y"]
        ref = ref_ct + np.sin(alpha * ref_ct) ** 2 * ib
        assert y.shape == ref.shape
        close(y, ref, 1e-5)
    # No-bias form: placeholder at slot 2.
    x, w = rnd(1, 4, 6), rnd(4, 2, 4)
    alpha, ib = rnd(1, 8, 1), rnd(1, 8, 1)
    params = np.stack([alpha.reshape(-1), ib.reshape(-1)], 0).astype(
        np.float32)
    ref_ct = ort_conv_ref(x, w, None, "ConvTranspose", strides=[2], group=4)
    y_shape = list(ref_ct.shape)
    dag = make_dag([
        Node("ConvTranspose", "ct",
             {"strides": [2], "group": 4, "activation": "Snake"},
             [td("x", x.shape), td("w", w.shape),
              {"name": "", "shape": []}, td("params", params.shape)],
             [td("y", y_shape)])],
        [td("x", x.shape)], [td("y", y_shape)], {"w": w, "params": params})
    y = run_lowered(dag, {"x": x})["y"]
    close(y, ref_ct + np.sin(alpha * ref_ct) ** 2 * ib, 1e-5)


def _act_ref(x, act):
    if act == "Relu":
        return np.maximum(x, 0)
    if act == "Sigmoid":
        return 1 / (1 + np.exp(-x))
    if act == "Tanh":
        return np.tanh(x)
    if act == "HardSwish":
        return x * np.clip(x + 3.0, 0.0, 6.0) / 6.0
    if act == "Mish":
        return x * np.tanh(np.log1p(np.exp(x)))
    if act == "Relu6":
        return np.clip(x, 0.0, 6.0)
    if act in ("Swish", "SiLU"):
        return x / (1 + np.exp(-x))
    return x


@pytest.mark.parametrize("act", ["Relu", "Sigmoid", "Tanh", "HardSwish",
                                 "Mish", "Relu6", "Swish", "SiLU"])
def test_convtranspose_standard_activation_lowered(act):
    """ConvTranspose activation=<pointwise> lowers to CT + the activation,
    applied after any folded out_crop Slice."""
    x, w, b = rnd(1, 4, 6), rnd(4, 2, 4), rnd(8)
    attrs = {"pads": [2, 1], "strides": [2], "group": 4}
    ref_ct = ort_conv_ref(x, w, b, "ConvTranspose", **attrs)
    # Crop [2, 3): Slice must run BEFORE the activation.
    out_shape = list(_act_ref(ref_ct, act).shape)
    out_shape[2] -= 5
    dag = make_dag([Node("ConvTranspose", "ct",
                         dict(attrs, out_crop=[2, 3], activation=act),
                         [td("x", x.shape), td("w", w.shape), td("b", b.shape)],
                         [td("y", out_shape)])],
                   [td("x", x.shape)], [td("y", out_shape)],
                   {"w": w, "b": b})
    y = run_lowered(dag, {"x": x})["y"]
    cropped = ref_ct[:, :, 2:ref_ct.shape[2] - 3]
    close(y, _act_ref(cropped, act), 1e-5)


def test_conv_activation_silu_and_relu6_lowered():
    x, w = rnd(1, 2, 5, 5), rnd(3, 2, 3, 3)
    ref = ort_conv_ref(x, w, None, "Conv", pads=[1, 1, 1, 1])
    for act in ("SiLU", "Relu6"):
        dag = make_dag([Node("Conv", "c",
                             {"activation": act, "pads": [1, 1, 1, 1]},
                             [td("x", x.shape), td("w", w.shape)],
                             [td("y", ref.shape)])],
                       [td("x", x.shape)], [td("y", ref.shape)], {"w": w})
        close(run_lowered(dag, {"x": x})["y"], _act_ref(ref, act), 1e-5)


def test_conv_edge_pad_mode_rejects_wrong_pad_count():
    dag = make_dag([Node("Conv", "c", {"pads": [1, 2], "pad_mode": 1},
                         [td("x", [1, 2, 4, 5]), td("w", [3, 2, 3, 3])],
                         [td("y", [1, 3, 4, 5])])],
                   [td("x", [1, 2, 4, 5])], [td("y", [1, 3, 4, 5])],
                   {"w": rnd(3, 2, 3, 3)})
    with pytest.raises(LoweringError, match="spatial pads"):
        lower_dag(dag)


def test_softmax_nan_and_layernorm_skip():
    x, skip = rnd(2, 6), rnd(2, 6)
    x[0, :] = np.nan
    sc, bi = rnd(6), rnd(6)
    dag = make_dag([
        Node("Softmax", "sm", {"axis": -1, "nan_optimization": True,
                               "nan_replacement_value": 0.0},
             [td("x", x.shape)], [td("p", x.shape)]),
        Node("LayerNormalization", "ln", {"axis": -1, "epsilon": 1e-5},
             [td("x2", x.shape), td("sc", [6]), td("bi", [6]), td("skip", x.shape)],
             [td("y", x.shape)]),
    ], [td("x", x.shape), td("x2", x.shape), td("skip", x.shape)],
        [td("p", x.shape), td("y", x.shape)], {"sc": sc, "bi": bi})
    x2 = rnd(2, 6)
    r = run_lowered(dag, {"x": x, "x2": x2, "skip": skip})
    p = softmax(np.nan_to_num(x, nan=0.0))
    p[0] = 0.0
    close(r["p"], p)
    h = x2 + skip
    ref = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5)
    close(r["y"], ref * sc + bi, 1e-4)


def test_aliased_unsqueeze_gets_its_rank_back():
    """fold_unsqueeze deletes the Unsqueeze and leaves the consumer reading the
    rank-2 tensor under its rank-3 dict; the lowering restores the rank."""
    a, b = rnd(4, 6), rnd(1, 5, 6)
    dag = make_dag([Node("Relu", "r", {}, [td("a", a.shape)], [td("ra", a.shape)]),
                    Node("Add", "add", {}, [td("ra", [4, 1, 6]), td("b", b.shape)],
                         [td("y", [4, 5, 6])])],
                   [td("a", a.shape), td("b", b.shape)], [td("y", [4, 5, 6])])
    y = run_lowered(dag, {"a": a, "b": b})["y"]
    close(y, np.maximum(a, 0)[:, None, :] + b)


def test_unknown_semantic_attribute_is_refused():
    dag = make_dag([Node("Relu", "r", {"some_vkop_flag": 1},
                         [td("a", [2])], [td("y", [2])])],
                   [td("a", [2])], [td("y", [2])])
    with pytest.raises(LoweringError, match="some_vkop_flag"):
        lower_dag(dag)


def test_ops_without_ort_counterpart_are_refused():
    dag = make_dag([Node("EmbeddingForward", "e", {},
                         [td("a", [2])], [td("y", [2])])],
                   [td("a", [2])], [td("y", [2])])
    with pytest.raises(LoweringError, match="EmbeddingForward"):
        lower_dag(dag)


@pytest.mark.parametrize("rank3", [False, True])
def test_conv1d_reads_the_state_as_history(rank3):
    C, S, K = 6, 5, 4
    x, w, st = rnd(C, S), rnd(C, K), rnd(C, K - 1)
    xs = [C, S] if rank3 else [1, C, S]
    dag = make_dag([Node("Conv1d", "cv", {"kernel": K},
                         [td("x", xs), td("w", [C, K]), td("st", [C, K - 1])],
                         [td("y", xs), td("st_out", [C, K - 1])])],
                   [td("x", xs), td("st", [C, K - 1])],
                   [td("y", xs), td("st_out", [C, K - 1])], {"w": w})
    r = run_lowered(dag, {"x": x.reshape(xs), "st": st})
    hist = np.concatenate([st, x], 1)
    ref = np.stack([(hist[:, t:t + K] * w).sum(1) for t in range(S)], 1)
    close(r["y"].reshape(C, S), ref)
    close(r["st_out"], hist[:, -(K - 1):])


def gated_delta_ref(q, k, v, g, beta, state):
    """ops/LinearAttention.hpp's recurrence; q/k [S,Hk,Dk], v [S,H,Dv],
    g/beta [S,H], state [H,Dk,Dv]."""
    l2 = lambda t: t / np.sqrt((t * t).sum(-1, keepdims=True) + 1e-6)
    rep = v.shape[1] // q.shape[1]
    qn = np.repeat(l2(q) / np.sqrt(q.shape[-1]), rep, 1)
    kn = np.repeat(l2(k), rep, 1)
    st = state.astype(np.float64).copy()
    outs = []
    for t in range(q.shape[0]):
        st = st * np.exp(g[t])[:, None, None]
        kv = (st * kn[t][:, :, None]).sum(1)
        delta = (v[t] - kv) * beta[t][:, None]
        st = st + kn[t][:, :, None] * delta[:, None, :]
        outs.append((st * qn[t][:, :, None]).sum(1))
    return np.stack(outs), st


@pytest.mark.parametrize("rank4", [True, False])
def test_linear_attention_scan_matches_the_recurrence(rank4):
    S, Hk, H, Dk, Dv = 5, 2, 4, 8, 6
    q, k, v = rnd(S, Hk, Dk), rnd(S, Hk, Dk), rnd(S, H, Dv)
    g = -np.abs(rnd(S, H)) * 0.3
    beta = 1 / (1 + np.exp(-rnd(S, H)))
    st = rnd(H, Dk, Dv) * 0.1
    if rank4:
        feeds = {"q": q[None], "k": k[None], "v": v[None], "g": g[None],
                 "b": beta[None], "st": st[None]}
        shapes = {"q": [1, S, Hk, Dk], "k": [1, S, Hk, Dk], "v": [1, S, H, Dv],
                  "g": [1, S, H], "b": [1, S, H], "st": [1, H, Dk, Dv]}
        out_shape = [1, S, H, Dv]
    else:
        feeds = {"q": q.transpose(1, 0, 2), "k": k.transpose(1, 0, 2),
                 "v": v.transpose(1, 0, 2), "g": g.T.copy(), "b": beta.T.copy(),
                 "st": st}
        shapes = {"q": [Hk, S, Dk], "k": [Hk, S, Dk], "v": [H, S, Dv],
                  "g": [H, S], "b": [H, S], "st": [H, Dk, Dv]}
        out_shape = [H, S, Dv]
    feeds = {n: np.ascontiguousarray(a, np.float32) for n, a in feeds.items()}
    names = ["q", "k", "v", "g", "b", "st"]
    dag = make_dag([Node("LinearAttention", "la",
                         {"heads": H, "dk": Dk, "dv": Dv},
                         [td(n, shapes[n]) for n in names],
                         [td("o", out_shape), td("st_out", shapes["st"])])],
                   [td(n, shapes[n]) for n in names],
                   [td("o", out_shape), td("st_out", shapes["st"])])
    r = run_lowered(dag, feeds)
    ref_o, ref_st = gated_delta_ref(q, k, v, g, beta, st)
    o = r["o"][0] if rank4 else r["o"].transpose(1, 0, 2)
    close(o, ref_o, 1e-4)
    close(r["st_out"].reshape(H, Dk, Dv), ref_st, 1e-4)


# ---------------------------------------------------- end to end (fusion)

def test_kv_cache_fold_is_numerically_neutral():
    """fuse_kv_cache_append on test_kv_cache_fusion's HF fragment: the graph
    before the fold and after it, both lowered, give the same `out` and
    `present` -- the fold's soundness checked numerically, not structurally."""
    import copy

    from onnx2vkop.optimizer import FusionOptimizer
    from test_kv_cache_fusion import build

    before = build()
    after = copy.deepcopy(before)
    ms = FusionOptimizer.match_kv_cache_append(after)
    assert len(ms) == 1 and FusionOptimizer.fold_kv_cache_append(after, ms[0])
    assert after.nodes["ATT"].attributes["has_cache"] == 1
    S = 2
    feeds = {"q": rnd(1, 16, S, 128), "k_new": rnd(1, 8, S, 128),
             "v_new": rnd(1, 8, S, 128), "past_key_values_0": rnd(1, 2, 8, 1, 128),
             "past_key_values_1": rnd(1, 2, 8, 1, 128),
             "attention_bias": rnd(1, 1, 1, 1)}
    r0 = run_lowered(before, feeds)
    r1 = run_lowered(after, feeds)
    for name in ("out", "present_key_values_0"):
        close(r1[name], r0[name], 1e-5)


def fused_dag(path):
    from onnx2vkop.converter import ModelConverter
    c = ModelConverter()
    with contextlib.redirect_stdout(io.StringIO()):
        dag = c.parse_onnx_model(path, 1, quant="fp32")
        c.initializer_merger.move_input_tensor_to_attr(dag)
        c.initializer_merger.merge_initializers(dag)
        c.initializer_merger.convert_flat_to_reshape(dag)
        c.initializer_merger.remove_redundant_reshape(dag)
        pre = {n.outputs[0]["name"]: n for n in dag.nodes.values()}
        c.fusion_optimizer.optimize(dag)
        c._cleanup_orphan_inputs(dag, pre)
        dag.build_dependencies()
    return dag


def ort_all(model, feeds, names=None):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    have = {o.name for o in m.graph.output}
    for n in m.graph.node:
        for o in n.output:
            if o and o not in have and (names is None or o in names):
                have.add(o)
                m.graph.output.append(onnx.ValueInfoProto(name=o))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(m.SerializeToString(), so,
                             providers=["CPUExecutionProvider"])
    ins = {i.name for i in s.get_inputs()}
    return dict(zip([o.name for o in s.get_outputs()],
                    s.run(None, {k: v for k, v in feeds.items() if k in ins})))


def assert_fusion_preserved(src_path, feeds, expect_ops=(), tol=1e-4):
    dag = fused_dag(src_path)
    ops = {n.op_type for n in dag.nodes.values()}
    for op in expect_ops:
        assert op in ops, f"fusion did not produce {op}; got {sorted(ops)}"
    low = lower_dag(dag, base_dir=os.path.dirname(src_path))
    r_low = ort_all(low, feeds)
    src = upcast_model_to_fp32(onnx.load(src_path))
    r_src = ort_all(src, feeds, names=set(r_low))
    common = [n for n in r_low if n in r_src]
    assert common, "no tensor name survived on both sides"
    for n in common:
        a, b = np.asarray(r_src[n], np.float64), np.asarray(r_low[n], np.float64)
        if a.size != b.size:
            raise AssertionError(f"{n}: shape {a.shape} vs {b.shape}")
        if not a.size:
            continue
        b = b.reshape(a.shape)
        scale = max(np.nanmax(np.abs(a)), 1e-6)
        err = np.nanmax(np.abs(a - b)) / scale
        assert err < tol, f"{n}: rel err {err:.3g}"
    return len(common)


def save(tmp_path, nodes, inputs, outputs, inits, name="m.onnx", opset=17):
    g = helper.make_graph(nodes, "g", inputs, outputs,
                          [numpy_helper.from_array(v, k) for k, v in inits.items()])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 10
    m = onnx.shape_inference.infer_shapes(m)
    p = str(tmp_path / name)
    onnx.save(m, p)
    return p


def vi(name, shape, et=F32):
    return helper.make_tensor_value_info(name, et, shape)


def test_e2e_rmsnorm_rope_swiglu(tmp_path):
    """The HF decoder-block shapes fuse into RMSNorm / RotaryEmbedding /
    swiglu MatMul / FusedElemwise, and the lowered graph matches the source."""
    B, H, S, D, K, N = 1, 2, 4, 8, 16, 24
    nodes = [
        # RMSNorm, HF form (fp32 island)
        helper.make_node("Pow", ["x", "two"], ["x2"]),
        helper.make_node("ReduceMean", ["x2"], ["ms"], axes=[-1]),
        helper.make_node("Add", ["ms", "eps"], ["mse"]),
        helper.make_node("Sqrt", ["mse"], ["rms"]),
        helper.make_node("Div", ["one", "rms"], ["inv"]),
        helper.make_node("Mul", ["x", "inv"], ["xn"]),
        helper.make_node("Mul", ["xn", "gamma"], ["h"]),
        # swiglu MLP
        helper.make_node("MatMul", ["h", "wg"], ["g"]),
        helper.make_node("Sigmoid", ["g"], ["sg"]),
        helper.make_node("Mul", ["g", "sg"], ["silu"]),
        helper.make_node("MatMul", ["h", "wu"], ["u"]),
        helper.make_node("Mul", ["silu", "u"], ["act"]),
        helper.make_node("MatMul", ["act", "wd"], ["mlp"]),
        # rotate_half RoPE on q [B,H,S,D]
        helper.make_node("Slice", ["q", "s0", "sh", "ax"], ["q1"]),
        helper.make_node("Slice", ["q", "sh", "send", "ax"], ["q2"]),
        helper.make_node("Neg", ["q2"], ["nq2"]),
        helper.make_node("Concat", ["nq2", "q1"], ["rot"], axis=-1),
        helper.make_node("Mul", ["q", "cos"], ["qc"]),
        helper.make_node("Mul", ["rot", "sin"], ["rs"]),
        helper.make_node("Add", ["qc", "rs"], ["qr"]),
    ]
    inits = {
        "two": np.array(2.0, np.float32), "eps": np.array(1e-6, np.float32),
        "one": np.array(1.0, np.float32), "gamma": rnd(K),
        "wg": rnd(K, N), "wu": rnd(K, N), "wd": rnd(N, K),
        "s0": np.array([0], np.int64), "sh": np.array([D // 2], np.int64),
        "send": np.array([D], np.int64), "ax": np.array([-1], np.int64),
    }
    p = save(tmp_path, nodes,
             [vi("x", [B, S, K]), vi("q", [B, H, S, D]),
              vi("cos", [B, 1, S, D]), vi("sin", [B, 1, S, D])],
             [vi("mlp", [B, S, K]), vi("qr", [B, H, S, D])], inits)
    feeds = {"x": rnd(B, S, K), "q": rnd(B, H, S, D),
             "cos": rnd(B, 1, S, D), "sin": rnd(B, 1, S, D)}
    assert_fusion_preserved(p, feeds, expect_ops=("RotaryEmbedding",))


def test_e2e_conv_swish_and_softmax_nan(tmp_path):
    nodes = [
        helper.make_node("Conv", ["x", "w", "b"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Sigmoid", ["c"], ["sc"]),
        helper.make_node("Mul", ["c", "sc"], ["y"]),
        helper.make_node("Softmax", ["s"], ["p"], axis=-1),
        helper.make_node("IsNaN", ["p"], ["isn"]),
        helper.make_node("Where", ["isn", "zero", "p"], ["pz"]),
    ]
    p = save(tmp_path, nodes, [vi("x", [1, 2, 6, 6]), vi("s", [2, 7])],
             [vi("y", [1, 4, 6, 6]), vi("pz", [2, 7])],
             {"w": rnd(4, 2, 3, 3), "b": rnd(4), "zero": np.array(0.0, np.float32)})
    assert_fusion_preserved(p, {"x": rnd(1, 2, 6, 6), "s": rnd(2, 7)})


def test_e2e_conv_edge_pad_folds_and_matches(tmp_path):
    """Pad(mode=edge) -> Conv/ConvTranspose folds in the real converter, and
    the lowered graph (explicit edge Pad restored) matches the source graph."""
    # 1-D: Conv(edge Pad +5/+6, k=12, s=2) then ConvTranspose(edge Pad +5/+5,
    # s=2, k=12) — the audio VAE's upsampler shape in miniature.
    nodes = [
        helper.make_node("Pad", ["x", "pads1"], ["xp1"], mode="edge"),
        helper.make_node("Conv", ["xp1", "w1", "b1"], ["c1"],
                         strides=[2], kernel_shape=[12], group=1),
        helper.make_node("Pad", ["c1", "pads2"], ["xp2"], mode="edge"),
        helper.make_node("ConvTranspose", ["xp2", "w2", "b2"], ["y"],
                         strides=[2], group=1),
    ]
    inits = {
        "pads1": np.array([0, 0, 5, 0, 0, 6], np.int64),
        "pads2": np.array([0, 0, 5, 0, 0, 5], np.int64),
        "w1": rnd(4, 2, 12), "b1": rnd(4),
        "w2": rnd(4, 4, 12), "b2": rnd(16),
    }
    # shapes: x [1,2,13] -> xp1 [1,2,24] -> c1 [1,4,7] -> xp2 [1,4,17] -> y [1,16,44]
    p = save(tmp_path, nodes, [vi("x", [1, 2, 13])], [vi("y", [1, 16, 44])],
             inits, opset=18)
    feeds = {"x": rnd(1, 2, 13)}
    assert_fusion_preserved(p, feeds, expect_ops=("ConvTranspose",))


def test_e2e_convtranspose_slice_crop_folds_and_matches(tmp_path):
    """ConvTranspose -> Slice crop folds into out_crop; lowered graph equals
    the source graph bit-for-bit in shape and value."""
    nodes = [
        helper.make_node("Pad", ["x", "pads1"], ["xp"], mode="edge"),
        helper.make_node("ConvTranspose", ["xp", "w", "b"], ["ct"],
                         strides=[2], group=1),
        helper.make_node("Slice", ["ct", "s0", "s1", "ax"], ["y"]),
    ]
    inits = {
        "pads1": np.array([0, 0, 5, 0, 0, 5], np.int64),
        "s0": np.array([15], np.int64),
        "s1": np.array([-15], np.int64),
        "ax": np.array([2], np.int64),
        "w": rnd(4, 4, 12), "b": rnd(16),
    }
    p = save(tmp_path, nodes, [vi("x", [1, 4, 9])], [vi("y", [1, 16, 18])],
             inits, opset=18)
    feeds = {"x": rnd(1, 4, 9)}
    assert_fusion_preserved(p, feeds, expect_ops=("ConvTranspose",))
    dag = fused_dag(p)
    sl = [n for n in dag.nodes.values() if n.op_type == "Slice"
          and any(i["name"] == "ct" for i in n.inputs)]
    assert not sl, "Slice should have folded into out_crop"
    cts = [n for n in dag.nodes.values() if n.op_type == "ConvTranspose"]
    assert cts and cts[0].attributes.get("out_crop") == [15, 15]


def test_e2e_convtranspose_snake_folds_and_matches(tmp_path):
    """ConvTranspose -> Mul/alpha -> Sin -> Pow(2) -> Mul(ib) -> Add(x) folds
    into the ConvTranspose Snake epilogue; lowered graph equals the source."""
    nodes = [
        helper.make_node("ConvTranspose", ["x", "w", "b"], ["ct"],
                         strides=[2], pads=[1, 1], group=4),
        helper.make_node("Mul", ["ct", "alpha"], ["m1"]),
        helper.make_node("Sin", ["m1"], ["s1"]),
        helper.make_node("Pow", ["s1", "two"], ["p2"]),
        helper.make_node("Mul", ["p2", "ib"], ["m2"]),
        helper.make_node("Add", ["ct", "m2"], ["y"]),
    ]
    inits = {
        "w": rnd(4, 2, 4), "b": rnd(8),
        "alpha": rnd(1, 8, 1), "ib": rnd(1, 8, 1),
        "two": np.array(2.0, np.float32),
    }
    # output length: (6-1)*2 - 2 + 4 = 12
    p = save(tmp_path, nodes, [vi("x", [1, 4, 6])], [vi("y", [1, 8, 12])],
             inits, opset=18)
    feeds = {"x": rnd(1, 4, 6)}
    assert_fusion_preserved(p, feeds, expect_ops=("ConvTranspose",))
    dag = fused_dag(p)
    fe = [n for n in dag.nodes.values() if n.op_type == "FusedElemwise"]
    assert not fe, "Snake chain should have folded into ConvTranspose"
    cts = [n for n in dag.nodes.values() if n.op_type == "ConvTranspose"]
    assert len(cts) == 1
    assert cts[0].attributes.get("activation") == "Snake"
    assert len(cts[0].inputs) == 4


@pytest.mark.parametrize("rel", [
    "onnx_models/resnet18.onnx",
    "image/exporter/dit_prefill_tiny_static.onnx",
    "image/exporter/dit_decode_tiny_static.onnx",
])
def test_e2e_local_models(rel):
    """Real exports, when the checkout has them (not in git)."""
    path = os.path.join(REPO, rel)
    if not os.path.exists(path):
        pytest.skip(f"{rel} not present")
    m = onnx.load(path, load_external_data=False)
    feeds = {}
    rng = np.random.default_rng(0)
    for i in m.graph.input:
        shp = [d.dim_value or 1 for d in i.type.tensor_type.shape.dim]
        et = i.type.tensor_type.elem_type
        feeds[i.name] = np.zeros(shp, np.int64) if et == TensorProto.INT64 \
            else (rng.standard_normal(shp) * 0.5).astype(np.float32)
    assert_fusion_preserved(path, feeds)


@pytest.mark.parametrize("code,ref,positive", [
    (17, np.abs, False), (18, np.log, True), (19, np.floor, False),
    (20, np.round, False), (23, np.sign, False),
    (22, lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0), False),
])
def test_fused_elemwise_unary_codes(code, ref, positive):
    """Codes 17-23 must lower to the operator the shader computes. Abs/Log/
    Floor/Round/Sign are exact; Softplus is checked through its stable identity
    log1p(exp(-|x|)) + max(x, 0), which is what the shader's large-a shortcut
    is approximating. Log is fed positive values only (log of a negative is
    NaN on both sides, which would make the comparison vacuous)."""
    x = rnd(2, 8) * 0.5 + (2.0 if positive else 0.0)
    ops = [code, 0, 0, 0]
    dag = make_dag([Node("FusedElemwise", "fe",
                         {"ops": ops, "scalars": [], "input_shapes": [],
                          "out_shape": [2, 8], "rank": 2},
                         [td("x", x.shape)], [td("y", x.shape)])],
                   [td("x", x.shape)], [td("y", x.shape)])
    close(run_lowered(dag, {"x": x})["y"], ref(x))


def test_fused_elemwise_round_is_half_to_even():
    """ONNX Round is round-half-to-EVEN; numpy's round() on .5 values picks
    even too, but np.round is a documented trap. Pin the exact tie cases."""
    x = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 3.5], dtype=np.float32)
    dag = make_dag([Node("FusedElemwise", "fe",
                         {"ops": [20, 0, 0, 0], "scalars": [], "input_shapes": [],
                          "out_shape": [6], "rank": 1},
                         [td("x", x.shape)], [td("y", x.shape)])],
                   [td("x", x.shape)], [td("y", x.shape)])
    got = run_lowered(dag, {"x": x})["y"]
    close(got, np.array([0, 2, 2, 0, -2, 4], dtype=np.float32))


def test_fused_elemwise_leaky_reads_alpha_from_the_scalars_block():
    """The program word carries alpha as operand b = 100+idx; the ORT lowering
    must recover the attribute from the scalars block, not from a register."""
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    dag = make_dag([Node("FusedElemwise", "fe",
                         {"ops": [21, 0, 0, 100], "scalars": [0.2],
                          "input_shapes": [], "out_shape": [5], "rank": 1},
                         [td("x", x.shape)], [td("y", x.shape)])],
                   [td("x", x.shape)], [td("y", x.shape)])
    close(run_lowered(dag, {"x": x})["y"],
          np.where(x >= 0, x, x * 0.2).astype(np.float32))


# ----------------------------------------------------------------- SinCos

def test_sincos_phase_lowers_to_dup_concat_cos_sin():
    x = rnd(3, 4)
    dag = make_dag(
        [Node("SinCos", "sc", {"repeat": 2},
              [td("x", x.shape)],
              [td("c", [3, 8]), td("s", [3, 8])])],
        [td("x", x.shape)], [td("c", [3, 8]), td("s", [3, 8])])
    out = run_lowered(dag, {"x": x})
    xr = np.concatenate([x, x], axis=-1)
    close(out["c"], np.cos(xr))
    close(out["s"], np.sin(xr))


def test_sincos_phase_repeat_one_and_fp16_output():
    x = rnd(2, 3, 5)
    x16 = x.astype(np.float16)
    dag = make_dag(
        [Node("SinCos", "sc", {"repeat": 1},
              [td("x", x.shape, TensorProto.FLOAT16)],
              [td("c", x.shape, TensorProto.FLOAT16),
               td("s", x.shape, TensorProto.FLOAT16)])],
        [td("x", x.shape, TensorProto.FLOAT16)],
        [td("c", x.shape, TensorProto.FLOAT16),
         td("s", x.shape, TensorProto.FLOAT16)])
    # lower_dag defaults to fp32=True, so the graph input is fed as fp32 and
    # the lowered reference computes in fp32.
    out = run_lowered(dag, {"x": x})
    close(out["c"], np.cos(x), 1e-4)
    close(out["s"], np.sin(x), 1e-4)


def test_sincos_table_lowers_to_mrope_matmul():
    pos = np.array([[[0, 1, 2, 3, 4]],
                    [[5, 6, 7, 8, 9]],
                    [[1, 1, 1, 1, 1]]], dtype=np.int64)
    m = rnd(3, 4)
    m16 = np.concatenate([m, m], axis=-1)
    dag = make_dag(
        [Node("SinCos", "sc", {"repeat": 2},
              [td("pos", pos.shape, TensorProto.INT64),
               td("M", m.shape)],
              [td("c", [1, 5, 8], TensorProto.FLOAT16),
               td("s", [1, 5, 8], TensorProto.FLOAT16)])],
        [td("pos", pos.shape, TensorProto.INT64)],
        [td("c", [1, 5, 8], TensorProto.FLOAT16),
         td("s", [1, 5, 8], TensorProto.FLOAT16)],
        inits={"M": m})
    out = run_lowered(dag, {"pos": pos})
    ph = pos.astype(np.float32).transpose(1, 2, 0) @ m16
    close(out["c"], np.cos(ph).astype(np.float32), 2e-3)
    close(out["s"], np.sin(ph).astype(np.float32), 2e-3)


def test_sincos_table_fp32_output():
    pos = np.arange(3 * 2 * 2, dtype=np.int64).reshape(3, 2, 2)
    m = rnd(3, 4)
    dag = make_dag(
        [Node("SinCos", "sc", {"repeat": 1},
              [td("pos", pos.shape, TensorProto.INT64), td("M", m.shape)],
              [td("c", [2, 2, 4]), td("s", [2, 2, 4])])],
        [td("pos", pos.shape, TensorProto.INT64)],
        [td("c", [2, 2, 4]), td("s", [2, 2, 4])],
        inits={"M": m})
    out = run_lowered(dag, {"pos": pos})
    ph = pos.astype(np.float32).transpose(1, 2, 0) @ m
    close(out["c"], np.cos(ph))
    close(out["s"], np.sin(ph))


def test_sincos_unknown_attr_and_bad_arity_raise():
    x = rnd(2, 4)
    bad_attr = make_dag(
        [Node("SinCos", "sc", {"repeat": 1, "bogus": 2},
              [td("x", x.shape)],
              [td("c", x.shape), td("s", x.shape)])],
        [td("x", x.shape)], [td("c", x.shape), td("s", x.shape)])
    with pytest.raises(LoweringError):
        lower_dag(bad_attr)
    bad_repeat = make_dag(
        [Node("SinCos", "sc", {"repeat": 0},
              [td("x", x.shape)],
              [td("c", x.shape), td("s", x.shape)])],
        [td("x", x.shape)], [td("c", x.shape), td("s", x.shape)])
    with pytest.raises(LoweringError):
        lower_dag(bad_repeat)
    bad_arity = make_dag(
        [Node("SinCos", "sc", {"repeat": 1},
              [td("x", x.shape)],
              [td("c", x.shape)])],
        [td("x", x.shape)], [td("c", x.shape)])
    with pytest.raises(LoweringError):
        lower_dag(bad_arity)


def test_e2e_sincos_table_chain_folds_and_matches(tmp_path):
    """Cast -> Transpose -> MatMul -> Concat(dup) -> Cos/Sin -> Cast, the LLM
    mrope chain, folds to SinCos and lowers to the same math."""
    nodes = [
        helper.make_node("Cast", ["position_ids"], ["pos_f"], to=1),
        helper.make_node("Transpose", ["pos_f"], ["pt"], perm=[1, 2, 0]),
        helper.make_node("MatMul", ["pt", "M"], ["mm"]),
        helper.make_node("Concat", ["mm", "mm"], ["cc"], axis=-1),
        helper.make_node("Cos", ["cc"], ["cv"]),
        helper.make_node("Sin", ["cc"], ["sv"]),
        helper.make_node("Cast", ["cv"], ["c"], to=10),
        helper.make_node("Cast", ["sv"], ["s"], to=10),
    ]
    inits = {"M": np.random.default_rng(3).standard_normal((3, 4)).astype(
        np.float32)}
    path = save(tmp_path, nodes,
                [vi("position_ids", [3, 2, 5], TensorProto.INT64)],
                [vi("c", [2, 5, 8], TensorProto.FLOAT16),
                 vi("s", [2, 5, 8], TensorProto.FLOAT16)], inits)
    feeds = {"position_ids": np.random.default_rng(4).integers(
        0, 100, size=(3, 2, 5)).astype(np.int64)}
    assert_fusion_preserved(path, feeds, expect_ops=("SinCos",), tol=2e-2)
    dag = fused_dag(path)
    sc = [n for n in dag.nodes.values() if n.op_type == "SinCos"]
    assert len(sc) == 1
    assert int(sc[0].attributes["repeat"]) == 2
    assert len(sc[0].outputs) == 2


def test_e2e_sincos_phase_chain_folds_and_matches(tmp_path):
    """Concat(dup) -> Cos/Sin, the visual phase form, folds to one SinCos."""
    nodes = [
        helper.make_node("Add", ["x", "y"], ["z"]),
        helper.make_node("Concat", ["z", "z"], ["cc"], axis=-1),
        helper.make_node("Cos", ["cc"], ["c"]),
        helper.make_node("Sin", ["cc"], ["s"]),
    ]
    path = save(tmp_path, nodes,
                [vi("x", [4, 8]), vi("y", [4, 8])],
                [vi("c", [4, 16]), vi("s", [4, 16])], {})
    rng = np.random.default_rng(5)
    feeds = {"x": rng.standard_normal((4, 8)).astype(np.float32),
             "y": rng.standard_normal((4, 8)).astype(np.float32)}
    assert_fusion_preserved(path, feeds, expect_ops=("SinCos",))
    dag = fused_dag(path)
    sc = [n for n in dag.nodes.values() if n.op_type == "SinCos"]
    assert len(sc) == 1
    assert int(sc[0].attributes["repeat"]) == 2


# ----------------------------------------------------------------- ScatterRowsAdd

def test_scatter_rows_add_lowers_like_onnx_row_scatter():
    data = rnd(4, 3)
    idx = np.array([0, 2, 0], dtype=np.int64)
    upd = rnd(3, 3)
    for red, ref_fn in (
        ("add", lambda d, i, u: np.add.at(d, i, u)),
        ("none", lambda d, i, u: d.__setitem__(i, u)),
        ("max", lambda d, i, u: [d.__setitem__(int(r), np.maximum(d[int(r)], v)) for r, v in zip(i, u)]),
    ):
        attrs = {"inner": 3, "reduction": red}
        if red == "add":
            attrs["in_place"] = True
        dag = make_dag(
            [Node("ScatterRowsAdd", "sra", attrs,
                  [td("data", data.shape), td("idx", idx.shape, TensorProto.INT64),
                   td("upd", upd.shape)], [td("y", data.shape)])],
            [td("data", data.shape), td("idx", idx.shape, TensorProto.INT64),
             td("upd", upd.shape)],
            [td("y", data.shape)])
        ref = data.copy()
        ref_fn(ref, idx, upd)
        close(run_lowered(dag, {"data": data, "idx": idx, "upd": upd})["y"], ref)


def test_scatter_rows_add_rank3_shape_preserved():
    data = rnd(2, 2, 3)
    idx = np.array([0, 3], dtype=np.int64)
    upd = rnd(2, 3)
    dag = make_dag(
        [Node("ScatterRowsAdd", "sra", {"inner": 3, "reduction": "add"},
              [td("data", data.shape), td("idx", idx.shape, TensorProto.INT64),
               td("upd", upd.shape)], [td("y", data.shape)])],
        [td("data", data.shape), td("idx", idx.shape, TensorProto.INT64),
         td("upd", upd.shape)],
        [td("y", data.shape)])
    ref = data.reshape(4, 3).copy()
    np.add.at(ref, idx, upd)
    close(run_lowered(dag, {"data": data, "idx": idx, "upd": upd})["y"],
          ref.reshape(2, 2, 3))


def test_scatter_rows_add_unknown_attr_raises():
    x = rnd(2, 2)
    dag = make_dag(
        [Node("ScatterRowsAdd", "sra", {"inner": 2, "bogus": 1},
              [td("data", x.shape), td("idx", [1], TensorProto.INT64),
               td("upd", [1, 2])], [td("y", x.shape)])],
        [td("data", x.shape)], [td("y", x.shape)])
    with pytest.raises(LoweringError):
        lower_dag(dag)


def test_e2e_scatter_rows_add_chain_folds_and_matches(tmp_path):
    """Add -> Reshape -> ScatterElements(axis=0, add) -> Reshape, the LLM
    deepstack chain, folds to ScatterRowsAdd and lowers to the same math."""
    # Rank-3 data [2,2,5] so the pre Reshape (flatten to [-1,5]) and the post
    # Reshape (restore [2,2,5]) are real rank changes, as in the LLM.
    nodes = [
        helper.make_node("Add", ["X", "Y"], ["A"]),
        helper.make_node("Reshape", ["A", "pre_shape"], ["A2"]),
        helper.make_node("Unsqueeze", ["idx", "u_axes"], ["idx_col"]),
        helper.make_node("Expand", ["idx_col", "exp_shape"], ["E"]),
        helper.make_node("ScatterElements", ["A2", "E", "emb"], ["S"],
                         axis=0, reduction="add"),
        helper.make_node("Reshape", ["S", "post_shape"], ["Out"]),
    ]
    inits = {
        "pre_shape": np.array([-1, 5], dtype=np.int64),
        "u_axes": np.array([1], dtype=np.int64),
        "exp_shape": np.array([2, 5], dtype=np.int64),
        "post_shape": np.array([2, 2, 5], dtype=np.int64),
    }
    path = save(tmp_path, nodes,
                [vi("X", [2, 2, 5]), vi("Y", [2, 2, 5]),
                 vi("idx", [2], TensorProto.INT64), vi("emb", [2, 5])],
                [vi("Out", [2, 2, 5])], inits)
    rng = np.random.default_rng(7)
    feeds = {"X": rng.standard_normal((2, 2, 5)).astype(np.float32),
             "Y": rng.standard_normal((2, 2, 5)).astype(np.float32),
             "idx": np.array([3, 0], dtype=np.int64),
             "emb": rng.standard_normal((2, 5)).astype(np.float32)}
    assert_fusion_preserved(path, feeds, expect_ops=("ScatterRowsAdd",))
    dag = fused_dag(path)
    sra = [n for n in dag.nodes.values() if n.op_type == "ScatterRowsAdd"]
    assert len(sra) == 1
    assert int(sra[0].attributes["inner"]) == 5
    assert sra[0].attributes["reduction"] == "add"
    assert sra[0].attributes.get("in_place") in (True, "1", 1)


# ------------------------------------------------------- VisualGridEmbed

def _visual_grid_source(tmp_path, m=2, n_side=4, max_grid=8, hid=8, half=4):
    """The pre-fold Qwen3-VL grid/bilinear/RoPE chain, miniature scale."""
    rng = np.random.default_rng(11)
    dh = np.zeros((max_grid // 2 + 1, max_grid), np.float32)
    fl = np.zeros((max_grid // 2 + 1, max_grid), np.int64)
    for h in range(2, max_grid + 1, 2):
        lin = np.linspace(0, n_side - 1, h)
        f = lin.astype(np.int64)
        dh[h // 2, :h] = (lin - f.astype(np.float32)).astype(np.float32)
        fl[h // 2, :h] = f
    inv = rng.standard_normal((half // 2,)).astype(np.float32) * 0.5
    z = np.zeros_like(inv)
    inits = {
        "lin_fl": fl.reshape(-1), "lin_dh": dh.reshape(-1),
        "pos_embed_padded": rng.standard_normal(
            (n_side * n_side + n_side + 1, hid)).astype(np.float32),
        "inv_hi": np.concatenate([inv, z]),
        "inv_lo": np.concatenate([z, inv]),
        "c0": np.array(0, np.int64), "c1": np.array(1, np.int64),
        "c2": np.array(2, np.int64), "c6": np.array(max_grid, np.int64),
        "c11": np.array(n_side, np.int64),
        "c12": np.array([-1, 1, m, 1], np.int64),
        "c13": np.array([1, -1, 1, m], np.int64),
        "c14": np.array([-1], np.int64),
        "c23": np.array(1.0, np.float32),
        "c35": np.array([1], np.int64),
        "c37": np.array([[0, 1]], np.int64),
        "c45": np.array([-1, 1, m, 1, 1], np.int64),
        "c46": np.array([1, -1, 1, m, 1], np.int64),
        "c47": np.array([-1, half], np.int64),
        "two": np.array(2, np.int64),
    }
    nodes = []
    def nd(op, ins, out, **kw):
        nodes.append(helper.make_node(op, ins, [out], name="/" + out, **kw))
    nd("Gather", ["grid_thw", "c0"], "Gather", axis=0)
    nd("Gather", ["Gather", "c1"], "Gather_1", axis=0)
    nd("Gather", ["Gather", "c2"], "Gather_2", axis=0)
    nd("Range", ["c0", "Gather_1", "c1"], "Range")
    nd("Div", ["Gather_1", "c2"], "Div")
    nd("Mul", ["Div", "c6"], "Mul")
    nd("Add", ["Range", "Mul"], "Add")
    nd("Gather", ["lin_fl", "Add"], "Gather_3", axis=0)
    nd("Gather", ["lin_dh", "Add"], "Gather_4", axis=0)
    nd("Range", ["c0", "Gather_2", "c1"], "Range_1")
    nd("Div", ["Gather_2", "c2"], "Div_1")
    nd("Mul", ["Div_1", "c6"], "Mul_1")
    nd("Add", ["Range_1", "Mul_1"], "Add_1")
    nd("Gather", ["lin_fl", "Add_1"], "Gather_5", axis=0)
    nd("Gather", ["lin_dh", "Add_1"], "Gather_6", axis=0)
    nd("Mul", ["Gather_3", "c11"], "Mul_2")
    nd("Reshape", ["Mul_2", "c12"], "Reshape")
    nd("Reshape", ["Gather_5", "c13"], "Reshape_1")
    nd("Add", ["Reshape", "Reshape_1"], "Add_2")
    nd("Reshape", ["Add_2", "c14"], "Reshape_2")
    nd("Add", ["Add_2", "c1"], "Add_3")
    nd("Reshape", ["Add_3", "c14"], "Reshape_3")
    nd("Add", ["Add_2", "c11"], "Add_4")
    nd("Reshape", ["Add_4", "c14"], "Reshape_4")
    nd("Add", ["Add_4", "c1"], "Add_5")
    nd("Reshape", ["Add_5", "c14"], "Reshape_5")
    nd("Reshape", ["Gather_4", "c12"], "Reshape_6")
    nd("Reshape", ["Gather_6", "c13"], "Reshape_7")
    nd("Sub", ["c23", "Reshape_6"], "Sub")
    nd("Sub", ["c23", "Reshape_7"], "Sub_1")
    nd("Mul", ["Sub", "Sub_1"], "Mul_3")
    nd("Mul", ["Sub", "Reshape_7"], "Mul_4")
    nd("Mul", ["Reshape_6", "Sub_1"], "Mul_5")
    nd("Mul", ["Reshape_6", "Reshape_7"], "Mul_6")
    suf_list = ["", "_1", "_2", "_3"]
    for k in range(4):
        gidx = ["Reshape_2", "Reshape_3", "Reshape_4", "Reshape_5"][k]
        widx = ["Mul_3", "Mul_4", "Mul_5", "Mul_6"][k]
        suf = suf_list[k]
        nd("Gather", ["pos_embed_padded", gidx], "Gather_7" + suf, axis=0)
        nd("Reshape", [widx, "c14"], "Reshape_8" + suf)
        nd("Cast", ["Reshape_8" + suf], "Cast_6" + suf, to=10)
        nd("Unsqueeze", ["Cast_6" + suf, "c14"], "Unsqueeze" + suf)
        nd("Mul", ["Gather_7" + suf, "Unsqueeze" + suf], "Mul_7" + suf)
    nd("Add", ["Mul_7", "Mul_7_1"], "Add_6")
    nd("Add", ["Add_6", "Mul_7_2"], "Add_7")
    nd("Add", ["Add_7", "Mul_7_3"], "Add_8")
    nd("Add", ["patch", "Add_8"], "out0")
    nd("Range", ["c0", "Div", "c1"], "Range_2")
    nd("Unsqueeze", ["Range_2", "c35"], "Unsqueeze_4")
    nd("Mul", ["Unsqueeze_4", "two"], "Mul_11")
    nd("Add", ["Mul_11", "c37"], "Add_10")
    nd("Reshape", ["Add_10", "c14"], "Reshape_12")
    nd("Cast", ["Reshape_12"], "Cast_12", to=1)
    nd("Reshape", ["Cast_12", "c45"], "Reshape_14")
    nd("Mul", ["Reshape_14", "inv_hi"], "Mul_13")
    nd("Range", ["c0", "Div_1", "c1"], "Range_3")
    nd("Unsqueeze", ["Range_3", "c35"], "Unsqueeze_5")
    nd("Mul", ["Unsqueeze_5", "two"], "Mul_12")
    nd("Add", ["Mul_12", "c37"], "Add_11")
    nd("Reshape", ["Add_11", "c14"], "Reshape_13")
    nd("Cast", ["Reshape_13"], "Cast_13", to=1)
    nd("Reshape", ["Cast_13", "c46"], "Reshape_15")
    nd("Mul", ["Reshape_15", "inv_lo"], "Mul_14")
    nd("Add", ["Mul_13", "Mul_14"], "Add_12")
    nd("Reshape", ["Add_12", "c47"], "Reshape_16")
    nd("Concat", ["Reshape_16", "Reshape_16"], "phase2", axis=-1)
    p = str(tmp_path / "vge.onnx")
    g = helper.make_graph(nodes, "g",
        [helper.make_tensor_value_info("grid_thw", TensorProto.INT64,
                                       [-1, 3]),
         helper.make_tensor_value_info("patch", F32, [-1, hid])],
        [helper.make_tensor_value_info("out0", F32, [-1, hid]),
         helper.make_tensor_value_info("phase2", F32, [-1, 2 * half])],
        [numpy_helper.from_array(v, k) for k, v in inits.items()])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, p)
    return p, hid, half


def test_e2e_visual_grid_chain_folds_and_lowers(tmp_path):
    p, hid, half = _visual_grid_source(tmp_path)
    rng = np.random.default_rng(21)
    for hh, ww in ((4, 4), (4, 6), (2, 8)):
        feeds = {"grid_thw": np.array([[1, hh, ww]], np.int64),
                 "patch": rng.standard_normal((hh * ww, hid)).astype(np.float32)}
        assert_fusion_preserved(p, feeds, expect_ops=("VisualGridEmbed",))
        dag = fused_dag(p)
        vge = [n for n in dag.nodes.values()
               if n.op_type == "VisualGridEmbed"]
        assert len(vge) == 1
        assert [i["name"] for i in vge[0].inputs] == [
            "grid_thw", "lin_fl", "lin_dh", "pos_embed_padded", "inv_hi",
            "inv_lo"]
        assert int(vge[0].attributes["num_grid_per_side"]) == 4
        assert int(vge[0].attributes["max_grid"]) == 8
        assert int(vge[0].attributes["spatial_merge"]) == 2
        low = lower_dag(dag, base_dir=str(tmp_path))
        r_low = ort_all(low, feeds)
        r_src = ort_all(upcast_model_to_fp32(onnx.load(p)), feeds)
        for nm in ("out0", "phase2"):
            assert np.allclose(r_low[nm], r_src[nm], atol=1e-5, rtol=0), nm


def test_visual_grid_embed_lowering_rejects_unknown_attributes(tmp_path):
    x = np.zeros((4, 8), np.float32)
    dag = make_dag(
        [Node("VisualGridEmbed", "vge", {"bogus": 1},
              [td("grid", [1, 3], TensorProto.INT64), td("lf", [16]),
               td("ld", [16]), td("pe", [4, 8]), td("hi", [4]), td("lo", [4])],
              [td("o0", [4, 8]), td("o1", [4, 4])])],
        [], [td("o0", [4, 8]), td("o1", [4, 4])],
        inits={"lf": np.zeros(16, np.int64), "ld": np.zeros(16, np.float32),
               "pe": np.zeros((4, 8), np.float32),
               "hi": np.zeros(4, np.float32), "lo": np.zeros(4, np.float32)})
    with pytest.raises(LoweringError, match="unknown attributes"):
        lower_dag(dag)
