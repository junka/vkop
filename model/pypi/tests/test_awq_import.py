"""AWQ checkpoint import (awq_source.py) + kq4 end to end.

What these cases pin:

  * AWQ knife/knap packing: nibble i of an int32 word is logical column
    AWQ_ORDER[i]; unpack_nibbles recovers the logical [K, N] codes;
  * dequantize() of a safetensors trio reproduces (q - z) * s in [N, K] order
    (zeros stored directly, scales fp16);
  * gptq_source dispatches AWQ descriptors to awq_source, and
    gptq_source.quant_config still returns None for AWQ;
  * virtual_entries refuses 2/3/8-bit, zero_point=false, and missing qzeros;
  * end to end: a tiny AWQ Qwen3-MoE converted with -q kq4 --expert-quant kq4
    --group-size <g> keeps the checkpoint's own (scale, zero) table and codes
    bit for bit, for both dense linears and expert pools.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from onnx2vkop import awq_source, gptq_source

_PYPI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


# --------------------------------------------------------------------------
# reference packer (independent of the code under test)
# --------------------------------------------------------------------------

def awq_pack_k(q_kn):
    """uint [K, N] -> int32 [K, N/8]: logical column c of each 8-column
    group sits in nibble AWQ_ORDER[c] (so unpack_nibbles' `nib[..., AWQ_ORDER]`
    puts it back)."""
    q = np.asarray(q_kn).astype(np.uint32)
    k, n = q.shape
    assert n % 8 == 0
    words = np.zeros((k, n // 8), dtype=np.uint32)
    for c in range(8):
        words |= q[:, c::8] << np.uint32(4 * AWQ_ORDER[c])
    return words.view(np.int32)


def awq_pack_n(z_gn):
    """qzeros: packed along N -- each row of the [G, N] table is packed by
    awq_pack_k as if it were a [K, N] row-axis, giving [G, N/8]."""
    z = np.asarray(z_gn).astype(np.uint32)
    g, n = z.shape
    assert n % 8 == 0
    words = np.zeros((g, n // 8), dtype=np.uint32)
    for c in range(8):
        words |= z[:, c::8] << np.uint32(4 * AWQ_ORDER[c])
    return words.view(np.int32)


# --------------------------------------------------------------------------
# unpack / dequantize / virtual entries
# --------------------------------------------------------------------------

def test_unpack_nibbles_matches_awq_order():
    rng = np.random.RandomState(0)
    k, n = 64, 128
    q = rng.randint(0, 16, size=(k, n)).astype(np.uint8)
    w = awq_pack_k(q)
    got = awq_source.unpack_nibbles(w)
    assert got.dtype == np.uint8 and got.shape == (k, n)
    np.testing.assert_array_equal(got, q)


def _trio(tmp_path, k=128, n=64, group=32, scales_dtype=np.float16, seed=0,
          extra=None):
    st = pytest.importorskip("safetensors.numpy")
    rng = np.random.RandomState(seed)
    q = rng.randint(0, 16, size=(k, n))
    ng = k // group
    z = rng.randint(0, 16, size=(ng, n))
    s = (rng.rand(ng, n) * 0.02 + 0.004).astype(scales_dtype)
    g = np.arange(k) // group
    ref = ((q.astype(np.float32).T - z[g].T) * s.astype(np.float32)[g].T)
    t = {"layer.qweight": awq_pack_k(q),
         "layer.qzeros": awq_pack_n(z),
         "layer.scales": s}
    if extra:
        t.update(extra)
    st.save_file(t, str(tmp_path / "model.safetensors"))
    return str(tmp_path), np.ascontiguousarray(ref.astype(np.float32)), (q, s, z)


def _index(ckpt):
    from onnx2vkop.stream_export import SafetensorsIndex
    return SafetensorsIndex(ckpt)


def _qc(**kw):
    qc = {"quant_method": "awq", "bits": 4, "group_size": 32,
          "zero_point": True, "version": "gemm"}
    qc.update(kw)
    return qc


@pytest.mark.parametrize("scales_dtype", [np.float16, np.float32])
def test_dequantize_trio(tmp_path, scales_dtype):
    ckpt, ref, (q, s, z) = _trio(tmp_path, scales_dtype=scales_dtype)
    index = _index(ckpt)
    assert awq_source.virtual_entries(index, _qc()) == 1
    e = index.entries["layer.weight"]
    assert e["dtype"] == "F16" and e["shape"] == [64, 128]
    assert e["nbytes"] == 64 * 128 * 2
    assert gptq_source.is_virtual(e["shard"])
    desc = json.loads(e["shard"][len(gptq_source.PREFIX):])
    assert desc["format"] == "awq" and desc["group"] == 32
    w = gptq_source.dequantize(desc)
    assert w.shape == (64, 128)
    np.testing.assert_allclose(w, ref, rtol=0, atol=1e-6)
    want = ref.astype(np.float16).tobytes()
    assert gptq_source.read_range(e["shard"], 0, len(want)) == want
    assert gptq_source.read_range(e["shard"], 130, 77) == want[130:207]
    # scale_zero -> [N, G], and gptq_scale_zero dispatches to it
    s_got, z_got = gptq_source.gptq_scale_zero(desc)
    assert s_got.shape == (64, 4) and z_got.shape == (64, 4)
    np.testing.assert_array_equal(s_got, s.astype(np.float32).T)
    np.testing.assert_array_equal(z_got, z.astype(np.float32).T)
    # raw codes [K, N]
    q_got = gptq_source.unpack_codes(desc)
    assert q_got.shape == (128, 64)
    np.testing.assert_array_equal(q_got, q.astype(np.uint8))


def test_virtual_entries_keeps_real_weight_and_skips_none(tmp_path):
    ckpt, _, _ = _trio(tmp_path, extra={
        "layer.weight": np.ones((64, 128), np.float16)})
    index = _index(ckpt)
    assert awq_source.virtual_entries(index, _qc()) == 0
    assert not gptq_source.is_virtual(index.entries["layer.weight"]["shard"])


@pytest.mark.parametrize("case,match", [
    ("bits2", "bits=2"), ("nz", "zero_point"), ("noqzeros", "qzeros"),
])
def test_virtual_entries_refusals(tmp_path, case, match):
    st = pytest.importorskip("safetensors.numpy")
    if case == "noqzeros":
        st.save_file({"layer.qweight": np.zeros((128, 8), np.int32),
                      "layer.scales": np.ones((4, 64), np.float16)},
                     str(tmp_path / "model.safetensors"))
    else:
        _trio(tmp_path)
    qc = _qc(bits=2 if case == "bits2" else 4,
             zero_point=(case != "nz"))
    with pytest.raises(gptq_source.GptqError, match=match):
        awq_source.virtual_entries(_index(str(tmp_path)), qc)


def test_quant_config_detection(tmp_path):
    def cfg(qc):
        with open(tmp_path / "config.json", "w") as f:
            json.dump({"model_type": "qwen3_moe", "quantization_config": qc}, f)
        return awq_source.quant_config(str(tmp_path)), \
            gptq_source.quant_config(str(tmp_path))
    a, g = cfg(_qc())
    assert a is not None and g is None
    a, g = cfg({"quant_method": "gptq", "bits": 4})
    assert a is None and g is not None
    assert awq_source.quant_config(str(tmp_path)) is None
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"model_type": "qwen3_moe"}, f)
    assert awq_source.quant_config(str(tmp_path)) is None


# --------------------------------------------------------------------------
# end to end: tiny AWQ Qwen3-MoE -> -q kq4 --expert-quant kq4
# --------------------------------------------------------------------------

_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
         "down_proj")


def _tiny_awq_moe(out, group):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    st = pytest.importorskip("safetensors.numpy")
    torch.manual_seed(0)
    cfg = transformers.Qwen3MoeConfig(
        vocab_size=128, hidden_size=64, moe_intermediate_size=32,
        num_experts=4, num_experts_per_tok=2, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=128, tie_word_embeddings=False,
        norm_topk_prob=True)
    transformers.Qwen3MoeForCausalLM(cfg).half().save_pretrained(
        out, safe_serialization=True)
    sd = st.load_file(os.path.join(out, "model.safetensors"))
    rng = np.random.RandomState(0)
    tensors, ref = {}, {}
    for name, v in sd.items():
        if not any(name.endswith(p + ".weight") for p in _PROJ):
            tensors[name] = v
            continue
        n, k = v.shape                         # [N, K]
        ng = k // group
        q = rng.randint(0, 16, size=(k, n)).astype(np.uint8)
        z = rng.randint(0, 16, size=(ng, n)).astype(np.float32)
        s = (rng.rand(ng, n) * 0.02 + 0.005).astype(np.float16)
        g = np.arange(k) // group
        base = name[: -len(".weight")]
        tensors[base + ".qweight"] = awq_pack_k(q)
        tensors[base + ".qzeros"] = awq_pack_n(z.astype(np.uint8))
        tensors[base + ".scales"] = s
        w_ref = ((q.T.astype(np.float32) - z[g].T) * s.astype(np.float32)[g].T)
        ref[base] = dict(
            q=q.T.astype(np.uint8), w=w_ref,                    # [N,K]
            s=s.astype(np.float32).T,                           # [N,G]
            z=z.T.astype(np.float32))                           # [N,G]
    os.remove(os.path.join(out, "model.safetensors"))
    st.save_file(tensors, os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "config.json")) as f:
        c = json.load(f)
    c["quantization_config"] = {
        "quant_method": "awq", "bits": 4, "group_size": group,
        "zero_point": True, "version": "gemm",
        "modules_to_not_convert": ["mlp.gate", "lm_head"]}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(c, f)
    return ref


def test_awq_moe_converts_to_kq4_exactly(tmp_path):
    from onnx2vkop import quant_payload
    group = 32
    ckpt = str(tmp_path / "ckpt")
    ref = _tiny_awq_moe(ckpt, group)
    # 2 layers x (q, k, v, o qkv/o + 4 experts x 3) = 8 dense + 24 expert = 32
    assert len(ref) == 32
    out = tmp_path / "m.vkopbin"
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", "kq4", "--group-size", str(group),
         "--expert-quant", "kq4", "--stream-min-mib", "0"],
        cwd=_PYPI, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "AWQ checkpoint" in p.stdout
    assert "32 linear(s) read as dequantized fp16" in p.stdout

    from onnx2vkop.inspect import ModelView
    view = ModelView(str(out))
    rows = {r["name"]: r for r in view.initializers()}
    data = out.read_bytes()

    def payload(r):
        if view.external_blob_trailer is not None:
            off = view.external_blob_trailer + r["offset"]
            return data[off:off + r["size"]]
        blob = view.root.InitializerBlobAsNumpy().tobytes()
        return blob[r["offset"]:r["offset"] + r["size"]]

    # Dense linears as kq4 (q/k/v fused into one stack).
    want = {}
    for L in range(2):
        a, m = f"model.layers.{L}.self_attn.", f"model.layers.{L}.mlp."
        want[f"layers.{L}.self_attn.qkv_weight"] = [a + "q_proj", a + "k_proj",
                                                    a + "v_proj"]
        want[f"layers.{L}.self_attn.o_proj.weight"] = [a + "o_proj"]
    kq_rows = {n for n, r in rows.items() if r["dtype"] == "kq4"}
    # Qwen3-MoE has no dense MLP: only attention projections and the pools.
    want_experts = {f"layers.{L}.mlp.experts.{p}"
                    for L in range(2)
                    for p in ("gate_up_proj", "down_proj")}
    assert kq_rows == set(want) | want_experts, sorted(
        kq_rows ^ (set(want) | want_experts))
    # Float tensors of the import (lm_head / norms / router gates) stay float.
    assert rows["lm_head.weight"]["dtype"] == "float16"

    def decode_table_and_codes(name, n, k):
        r = rows[name]
        assert r["dims"] == [k, n], (name, r["dims"])
        assert r["size"] == k * n * 4 // 8
        t = rows[name + "_scale"]
        assert t["dtype"] == "float16" and t["dims"] == [n, k // group, 2]
        table = np.frombuffer(payload(t), np.float16).reshape(
            n, k // group, 2)
        words = np.frombuffer(payload(r), "<u4")
        codes_t = np.zeros((n, k), dtype=np.uint8)
        nb = k // 32
        w = words.reshape(n, nb, 4)
        for kk in range(32):
            j, rr = kk // 8, kk % 8
            codes_t[:, np.arange(nb) * 32 + kk] = (
                (w[:, :, j] >> np.uint32(8 * (rr % 4) + 4 * (rr // 4))) & 15)
        return table, codes_t

    for name, parts in want.items():
        q_ref = np.concatenate([ref[pp]["q"] for pp in parts])
        s_ref = np.concatenate([ref[pp]["s"] for pp in parts])
        z_ref = np.concatenate([ref[pp]["z"] for pp in parts])
        n, k = q_ref.shape
        table, codes = decode_table_and_codes(name, n, k)
        np.testing.assert_array_equal(codes, q_ref, err_msg=name)
        np.testing.assert_array_equal(table[..., 0],
                                      s_ref.astype(np.float16), err_msg=name)
        np.testing.assert_array_equal(table[..., 1],
                                      z_ref.astype(np.float16), err_msg=name)

    # Expert pools: exact AWQ table + codes, in kernel row order.
    for L in range(2):
        pre = f"model.layers.{L}.mlp.experts."
        for name, parts in (
                (f"layers.{L}.mlp.experts.gate_up_proj",
                 [ref[f"{pre}{e}.{p}" + "_proj"]
                  for e in range(4) for p in ("gate", "up")]),
                (f"layers.{L}.mlp.experts.down_proj",
                 [ref[f"{pre}{e}.down_proj"] for e in range(4)])):
            q = np.concatenate([p["q"] for p in parts])
            s = np.concatenate([p["s"] for p in parts])
            z = np.concatenate([p["z"] for p in parts])
            words = quant_payload.kq_pack_rows(np.ascontiguousarray(q), 4)
            np.testing.assert_array_equal(
                np.frombuffer(payload(rows[name]), "<u4"), words.reshape(-1))
            tab = np.frombuffer(payload(rows[name + "_kq_table"]),
                                np.float16).reshape(q.shape[0], -1, 2)
            np.testing.assert_array_equal(tab[..., 0], s.astype(np.float16))
            np.testing.assert_array_equal(tab[..., 1], z.astype(np.float16))
    # Router gate weights are real fp16 tensors (not qweight trios).
    assert rows["layers.0.mlp.gate.weight"]["dtype"] == "float16"
