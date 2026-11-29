"""GPTQ checkpoint import + K-major affine low-bit (kq2 / kq3 / kq4) weights.

What these cases pin:

  * gptq_source.unpack_bitstream reads exactly what auto_gptq's packer wrote,
    for bits 2/3/4/8 along either axis -- including 3-bit, whose 96-bit runs
    put values 10 and 21 across a word boundary;
  * dequantize() of a safetensors trio reproduces s * (q - z) under both zero
    conventions (v1 stores z - 1, gptq_v2 stores z), and read_range serves the
    fp16 bytes of exactly that;
  * virtual_entries refuses what a contiguous group table cannot hold
    (desc_act, a permuted g_idx, an unsupported width, a missing qzeros);
  * quant_payload.kq_pack_rows lays a 32-k block out exactly as
    tests/MatMulLowbitTest.cpp pack_kq (the GPU test's packer) does;
  * kq_group_params recovers a GPTQ group's exact grid (codes and all) and
    otherwise falls back to RTN within its error bound;
  * dag._init_byte_len sizes the private 1002-1004 codes at bits/8 per value;
  * end to end: a tiny GPTQ Qwen3 converted with -q kq3 streams every linear as
    a [K, N] kq3 payload + an fp16 [N, K/g, 2] table that decode back to the
    checkpoint's own dequant.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from onnx import TensorProto

from onnx2vkop import gptq_source, quant_payload
from onnx2vkop.dag import _init_byte_len

_PYPI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------
# reference packers (independent of the code under test)
# --------------------------------------------------------------------------

def gptq_pack_k(intw, bits):
    """auto_gptq QuantLinear.pack, literally: uint [K, N] -> int32 [K*bits/32, N]."""
    intw = np.asarray(intw).astype(np.uint32)
    k, n = intw.shape
    qw = np.zeros((k * bits // 32, n), dtype=np.uint32)
    i = row = 0
    if bits in (2, 4, 8):
        while row < qw.shape[0]:
            for j in range(i, i + 32 // bits):
                qw[row] |= intw[j] << np.uint32(bits * (j - i))
            i += 32 // bits
            row += 1
    else:
        assert bits == 3
        while row < qw.shape[0]:
            for j in range(i, i + 10):
                qw[row] |= intw[j] << np.uint32(3 * (j - i))
            i += 10
            qw[row] |= intw[i] << np.uint32(30)
            row += 1
            qw[row] |= (intw[i] >> np.uint32(2)) & np.uint32(1)
            i += 1
            for j in range(i, i + 10):
                qw[row] |= intw[j] << np.uint32(3 * (j - i) + 1)
            i += 10
            qw[row] |= intw[i] << np.uint32(31)
            row += 1
            qw[row] |= (intw[i] >> np.uint32(1)) & np.uint32(3)
            i += 1
            for j in range(i, i + 10):
                qw[row] |= intw[j] << np.uint32(3 * (j - i) + 2)
            i += 10
            row += 1
    return qw.view(np.int32)


def gptq_pack_n(z, bits):
    """qzeros packing: along N (the last axis)."""
    return np.ascontiguousarray(
        gptq_pack_k(np.ascontiguousarray(np.asarray(z).T), bits).T)


def pack_kq_ref(bits, codes_kn):
    """tests/MatMulLowbitTest.cpp pack_kq, transcribed: codes [K, N] ->
    uint32 [N, K/32, bits]."""
    k, n_cols = codes_kn.shape
    nb = k // 32
    out = np.zeros((n_cols, nb, bits), dtype=np.uint32)
    for n in range(n_cols):
        for kb in range(nb):
            b = out[n, kb]
            for kk in range(32):
                q = int(codes_kn[kb * 32 + kk, n])
                if bits == 4:
                    j, r = kk // 8, kk % 8
                    b[j] |= (q & 15) << (8 * (r % 4) + 4 * (r // 4))
                else:
                    j, r = kk // 16, kk % 16
                    b[j] |= (q & 3) << (8 * (r % 4) + 2 * (r // 4))
                    if bits == 3:
                        b[2] |= ((q >> 2) & 1) << (8 * (kk % 4) + kk // 4)
    return out


def unpack_kq_ref(bits, words, k, n_cols):
    """Inverse of pack_kq_ref: uint32 words (any shape, N * K/32 * bits total)
    -> codes [N, K]."""
    nb = k // 32
    w = np.asarray(words, dtype=np.uint32).reshape(n_cols, nb, bits)
    codes = np.zeros((n_cols, k), dtype=np.uint8)
    for kk in range(32):
        if bits == 4:
            j, r = kk // 8, kk % 8
            q = (w[:, :, j] >> np.uint32(8 * (r % 4) + 4 * (r // 4))) & 15
        else:
            j, r = kk // 16, kk % 16
            q = (w[:, :, j] >> np.uint32(8 * (r % 4) + 2 * (r // 4))) & 3
            if bits == 3:
                q = q | (((w[:, :, 2] >> np.uint32(8 * (kk % 4) + kk // 4))
                          & 1) << 2)
        codes[:, np.arange(nb) * 32 + kk] = q
    return codes


# --------------------------------------------------------------------------
# unpack_bitstream
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_unpack_bitstream_matches_auto_gptq_packer(bits):
    rng = np.random.RandomState(bits)
    k, n = 192, 24                      # 192 = two 96-value 3-bit runs
    q = rng.randint(0, 1 << bits, size=(k, n))
    got = gptq_source.unpack_bitstream(gptq_pack_k(q, bits), bits, 0)
    assert got.dtype == np.uint8 and got.shape == (k, n)
    np.testing.assert_array_equal(got, q)
    # qzeros: packed along N
    g, n2 = 5, 96
    z = rng.randint(0, 1 << bits, size=(g, n2))
    gotz = gptq_source.unpack_bitstream(gptq_pack_n(z, bits), bits, 1)
    np.testing.assert_array_equal(gotz, z)


def test_unpack_3bit_word_crossing_values():
    """Values 10 and 21 of a 3-bit run straddle words 0/1 and 1/2: set only
    those to 7 (all bits) and check nothing leaks into neighbours."""
    q = np.zeros((96, 1), dtype=np.int64)
    q[10] = 7
    q[21] = 7
    q[95] = 5
    words = gptq_pack_k(q, 3)
    assert words.view(np.uint32)[0, 0] == 3 << 30          # low 2 bits of v10
    got = gptq_source.unpack_bitstream(words, 3, 0)
    np.testing.assert_array_equal(got[:, 0], q[:, 0])


def test_unpack_bitstream_rejects_partial_run():
    with pytest.raises(gptq_source.GptqError):
        gptq_source.unpack_bitstream(np.zeros((4, 2), np.int32), 3, 0)


# --------------------------------------------------------------------------
# dequantize / virtual_entries on a safetensors trio
# --------------------------------------------------------------------------

def _trio(tmp_path, bits=4, k=128, n=64, group=32, v2=False, gidx="ok",
          scales_dtype=np.float16, seed=0, extra=None):
    """Write X.qweight/qzeros/scales(/g_idx) into tmp_path/model.safetensors;
    return (ckpt dir, reference fp32 [N, K])."""
    st = pytest.importorskip("safetensors.numpy")
    rng = np.random.RandomState(seed)
    q = rng.randint(0, 1 << bits, size=(k, n))
    ng = k // group
    z = rng.randint(1, 1 << bits, size=(ng, n))
    s = (rng.rand(ng, n) * 0.02 + 0.004).astype(np.float16)
    g = np.arange(k) // group
    ref = ((q - z[g]).astype(np.float32) * s.astype(np.float32)[g]).T
    t = {"layer.qweight": gptq_pack_k(q, bits),
         "layer.qzeros": gptq_pack_n(z if v2 else z - 1, bits),
         "layer.scales": s.astype(scales_dtype)}
    if gidx == "ok":
        t["layer.g_idx"] = g.astype(np.int32)
    elif gidx == "permuted":
        t["layer.g_idx"] = rng.permutation(g).astype(np.int32)
    if extra:
        t.update(extra)
    st.save_file(t, str(tmp_path / "model.safetensors"))
    return str(tmp_path), np.ascontiguousarray(ref)


def _index(ckpt):
    from onnx2vkop.stream_export import SafetensorsIndex
    return SafetensorsIndex(ckpt)


def _qc(bits, group=32, **kw):
    qc = {"quant_method": "gptq", "bits": bits, "group_size": group,
          "sym": True, "desc_act": False}
    qc.update(kw)
    return qc


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("v2", [False, True])
def test_dequantize_trio(tmp_path, bits, v2):
    k = 192 if bits == 3 else 128
    ckpt, ref = _trio(tmp_path, bits=bits, k=k, v2=v2, seed=bits)
    index = _index(ckpt)
    qc = _qc(bits, **({"checkpoint_format": "gptq_v2"} if v2 else {}))
    assert gptq_source.virtual_entries(index, qc) == 1
    e = index.entries["layer.weight"]
    assert e["dtype"] == "F16" and e["shape"] == [64, k]
    assert e["nbytes"] == 64 * k * 2
    assert gptq_source.is_virtual(e["shard"])
    desc = json.loads(e["shard"][len(gptq_source.PREFIX):])
    assert desc["group"] == 32 and desc["v2"] is v2
    w = gptq_source.dequantize(desc)
    assert w.shape == (64, k)
    np.testing.assert_array_equal(w, ref)
    # read_range: any window of the fp16 [N, K] bytes
    want = ref.astype(np.float16).tobytes()
    assert gptq_source.read_range(e["shard"], 0, len(want)) == want
    assert gptq_source.read_range(e["shard"], 130, 77) == want[130:207]
    with gptq_source.open_source(e["shard"]) as f:
        f.seek(k * 2)
        assert f.read(k * 2) == want[k * 2: k * 4]
        assert f.tell() == k * 4
    with pytest.raises(gptq_source.GptqError):
        gptq_source.read_range(e["shard"], len(want) - 2, 4)


def test_dequantize_bf16_scales(tmp_path):
    ckpt, ref = _trio(tmp_path, bits=4, scales_dtype=np.float32)
    index = _index(ckpt)
    gptq_source.virtual_entries(index, _qc(4))
    desc = json.loads(index.entries["layer.weight"]["shard"][len(gptq_source.PREFIX):])
    assert desc["scales_dtype"] == "F32"
    np.testing.assert_array_equal(gptq_source.dequantize(desc), ref)


def test_virtual_entries_keeps_real_weight_and_skips_none(tmp_path):
    ckpt, _ = _trio(tmp_path, extra={"layer.weight": np.ones((64, 128), np.float16)})
    index = _index(ckpt)
    assert gptq_source.virtual_entries(index, _qc(4)) == 0
    assert not gptq_source.is_virtual(index.entries["layer.weight"]["shard"])


@pytest.mark.parametrize("case,match", [
    ("desc_act", "desc_act"),
    ("gidx", "g_idx"),
    ("bits5", "bits=5"),
    ("noqzeros", "qzeros"),
])
def test_virtual_entries_refusals(tmp_path, case, match):
    st = pytest.importorskip("safetensors.numpy")
    if case == "noqzeros":
        st.save_file({"layer.qweight": np.zeros((16, 64), np.int32),
                      "layer.scales": np.ones((4, 64), np.float16)},
                     str(tmp_path / "model.safetensors"))
    else:
        _trio(tmp_path, gidx="permuted" if case == "gidx" else "ok")
    qc = _qc(5 if case == "bits5" else 4, desc_act=(case == "desc_act"))
    with pytest.raises(gptq_source.GptqError, match=match):
        gptq_source.virtual_entries(_index(str(tmp_path)), qc)


def test_quant_config_detection(tmp_path):
    def cfg(qc):
        with open(tmp_path / "config.json", "w") as f:
            json.dump({"model_type": "qwen3", "quantization_config": qc}, f)
        return gptq_source.quant_config(str(tmp_path))
    assert cfg({"quant_method": "gptq", "bits": 4})["bits"] == 4
    assert cfg({"quant_method": "auto-round", "packing_format":
                "auto_round:auto_gptq", "bits": 3}) is not None
    assert cfg({"quant_method": "awq", "bits": 4}) is None
    assert cfg({"quant_method": "auto-round", "packing_format": "auto_round:awq"}) is None


# --------------------------------------------------------------------------
# kq packing / grid recovery
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [2, 3, 4])
def test_kq_pack_rows_matches_cpp_pack_kq(bits):
    rng = np.random.RandomState(10 + bits)
    k, n = 96, 16
    codes_kn = rng.randint(0, 1 << bits, size=(k, n)).astype(np.uint8)
    got = quant_payload.kq_pack_rows(np.ascontiguousarray(codes_kn.T), bits)
    assert got.dtype == np.uint32 and got.shape == (n, k // 32 * bits)
    np.testing.assert_array_equal(got.reshape(n, k // 32, bits),
                                  pack_kq_ref(bits, codes_kn))
    np.testing.assert_array_equal(unpack_kq_ref(bits, got, k, n), codes_kn.T)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_kq_group_params_recovers_gptq_grid(bits):
    """fp16 values s*(q - z) on a group's grid: the table + codes reproduce them
    to fp16 rounding, and the codes are q - min(q)."""
    rng = np.random.RandomState(bits)
    rows, ng, group = 24, 4, 64
    levels = (1 << bits) - 1
    q = rng.randint(0, levels + 1, size=(rows, ng, group))
    q[..., 0], q[..., 1] = 0, levels              # full code range per group
    z = rng.randint(0, levels + 1, size=(rows, ng, 1))
    s = (rng.rand(rows, ng, 1) * 0.03 + 0.002).astype(np.float16).astype(np.float32)
    v = ((q - z) * s).astype(np.float16).astype(np.float32)
    scale, zero, on = quant_payload.kq_scale_zero(v, bits)
    assert on.all()
    # On a grid the zero is the integer it is: z - min(q), here z (q has 0).
    np.testing.assert_array_equal(zero, z[..., 0].astype(np.float32))
    table = np.stack([scale, zero], axis=-1).astype(np.float16)
    codes = quant_payload.kq_codes(v, table, bits)
    np.testing.assert_array_equal(codes, q)
    dec = table[..., 0:1].astype(np.float32) * (codes - table[..., 1:2].astype(np.float32))
    # Not bit-exact: the table's scale is re-derived (span / steps) from the
    # fp16-rounded values and stored as fp16, so code * d(scale) adds up to
    # ~levels ulps; well under 1/64 of a step.
    assert (np.abs(dec - v) <= s * 2.0 ** -6).all()


def test_kq_group_params_grid_with_missing_codes():
    """Only even codes occur: the smallest gap is 2 steps; still exact."""
    q = np.tile(np.array([0, 2, 4, 6] * 8), (3, 1))[:, None, :]       # [3,1,32]
    s = np.float32(0.0125)
    v = (q * s - 0.05).astype(np.float16).astype(np.float32)
    scale, zero, on = quant_payload.kq_scale_zero(v, 3)
    assert on.all()
    table = np.stack([scale, zero], -1).astype(np.float16)
    codes = quant_payload.kq_codes(v, table, 3)
    dec = table[..., 0:1].astype(np.float32) * (codes - table[..., 1:2].astype(np.float32))
    np.testing.assert_allclose(dec, v, atol=1e-4, rtol=0)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_kq_group_params_rtn_fallback_bound(bits):
    rng = np.random.RandomState(7)
    v = rng.randn(32, 4, 64).astype(np.float32)
    scale, mn, on = quant_payload.kq_group_params(v, bits)
    assert not on.any()
    levels = (1 << bits) - 1
    codes = np.clip(np.round((v - mn[..., None]) / scale[..., None]), 0, levels)
    err = ((codes * scale[..., None] + mn[..., None] - v) ** 2).sum(-1)
    span = v.max(-1) - v.min(-1)
    # no worse than plain min/max RTN, whose max error is half a step
    bound = v.shape[-1] * (span / levels / 2) ** 2
    assert (err <= bound * (1 + 1e-5)).all()


def test_kq_constant_group_decodes_exactly():
    for c in (0.375, -0.375, 0.0):
        v = np.full((2, 1, 32), c, np.float32)
        scale, zero, _ = quant_payload.kq_scale_zero(v, 3)
        table = np.stack([scale, zero], -1).astype(np.float16)
        codes = quant_payload.kq_codes(v, table, 3)
        dec = table[..., 0:1].astype(np.float32) * (
            codes - table[..., 1:2].astype(np.float32))
        np.testing.assert_array_equal(dec, v)


@pytest.mark.parametrize("code,bits", [(1002, 2), (1003, 3), (1004, 4)])
def test_init_byte_len_kq(code, bits):
    t = TensorProto()
    t.dims.extend([128, 96])
    t.data_type = TensorProto.FLOAT16
    assert _init_byte_len(t, code) == 128 * 96 * bits // 8
    t.data_type = code
    assert _init_byte_len(t) == 128 * 96 * bits // 8


# --------------------------------------------------------------------------
# end to end: tiny GPTQ Qwen3 -> -q kq3
# --------------------------------------------------------------------------

_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
         "down_proj")


def _tiny_gptq(out, bits, group):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    st = pytest.importorskip("safetensors.numpy")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128, tie_word_embeddings=True)
    transformers.Qwen3ForCausalLM(cfg).half().save_pretrained(
        out, safe_serialization=True)
    sd = st.load_file(os.path.join(out, "model.safetensors"))
    rng = np.random.RandomState(0)
    tensors, ref = {}, {}
    for name, v in sd.items():
        if not any(name.endswith(p + ".weight") for p in _PROJ):
            tensors[name] = v
            continue
        n, k = v.shape
        ng = k // group
        q = rng.randint(0, 1 << bits, size=(k, n))
        z = rng.randint(1, 1 << bits, size=(ng, n))
        s = (rng.rand(ng, n) * 0.02 + 0.005).astype(np.float16)
        # AutoRound's symmetric checkpoints carry negative scales too.
        s[rng.rand(ng, n) < 0.3] *= -1
        g = np.arange(k) // group
        base = name[: -len(".weight")]
        tensors[base + ".qweight"] = gptq_pack_k(q, bits)
        tensors[base + ".qzeros"] = gptq_pack_n(z - 1, bits)       # v1
        tensors[base + ".scales"] = s
        tensors[base + ".g_idx"] = g.astype(np.int32)
        ref[base] = (q.T, ((q - z[g]) * s.astype(np.float32)[g]).T.astype(np.float32),
                     s.astype(np.float32).T,                       # [N,K],[N,K],[N,G]
                     z.astype(np.float32).T)                       # zeros [N,G]
    os.remove(os.path.join(out, "model.safetensors"))
    st.save_file(tensors, os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "config.json")) as f:
        c = json.load(f)
    c["quantization_config"] = {"quant_method": "gptq", "bits": bits,
                                "group_size": group, "sym": True,
                                "desc_act": False}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(c, f)
    return ref


def test_gptq_checkpoint_converts_to_kq3(tmp_path):
    bits, group = 3, 32
    ckpt = str(tmp_path / "ckpt")
    ref = _tiny_gptq(ckpt, bits, group)
    out = tmp_path / "m.vkopbin"
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", "kq3", "--group-size", str(group),
         "--stream-min-mib", "0"],
        cwd=_PYPI, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "14 linear(s) read as dequantized fp16" in p.stdout

    from onnx2vkop.inspect import ModelView
    view = ModelView(str(out))
    rows = {r["name"]: r for r in view.initializers()}
    data = out.read_bytes()
    if view.external_blob_trailer is not None:
        def payload(r):
            off = view.external_blob_trailer + r["offset"]
            return data[off:off + r["size"]]
    else:
        blob = view.root.InitializerBlobAsNumpy().tobytes()

        def payload(r):
            return blob[r["offset"]:r["offset"] + r["size"]]

    # Which checkpoint linears each graph weight holds, rows = output columns
    # in order (q/k/v are fused into one projection).
    want = {}
    for L in range(2):
        a, m = f"model.layers.{L}.self_attn.", f"model.layers.{L}.mlp."
        want[f"layers.{L}.self_attn.qkv_weight"] = [a + "q_proj", a + "k_proj",
                                                    a + "v_proj"]
        want[f"layers.{L}.self_attn.o_proj.weight"] = [a + "o_proj"]
        for pj in ("gate_proj", "up_proj", "down_proj"):
            want[f"layers.{L}.mlp.{pj}.weight"] = [m + pj]
    kq_rows = {n for n, r in rows.items() if r["dtype"] == "kq3"}
    # The SwiGLU gate/up fold may merge gate+up into one interleaved [K, 2N]
    # weight; its row order is the fold's business, so it is checked as a
    # permutation of the two checkpoint linears' columns.
    fused = {}
    for L in range(2):
        gu = [f"layers.{L}.mlp.{pj}.weight" for pj in ("gate_proj", "up_proj")]
        if not set(gu) <= kq_rows:
            cand = [nm for nm in kq_rows - set(want)
                    if nm.startswith(f"layers.{L}.mlp.")]
            assert len(cand) == 1, (L, sorted(kq_rows))
            fused[cand[0]] = [f"model.layers.{L}.mlp.gate_proj",
                              f"model.layers.{L}.mlp.up_proj"]
            for nm in gu:
                del want[nm]
    assert kq_rows == set(want) | set(fused), sorted(kq_rows ^ set(want))
    # The float tensors of the import (tied embedding / lm_head) stay float.
    assert rows["lm_head.weight"]["dtype"] == "float16"

    levels = (1 << bits) - 1

    def decode(name, n, k):
        r = rows[name]
        assert r["dims"] == [k, n], (name, r["dims"])
        assert r["size"] == k * n * bits // 8
        t = rows[name + "_scale"]
        assert t["dtype"] == "float16" and t["dims"] == [n, k // group, 2]
        table = np.frombuffer(payload(t), np.float16).reshape(n, k // group, 2)
        codes = unpack_kq_ref(bits, np.frombuffer(payload(r), "<u4"), k, n)
        sc = table[..., 0].astype(np.float32)
        zr = table[..., 1].astype(np.float32)
        g = np.arange(k) // group
        return codes, (sc, zr), sc[:, g] * (codes - zr[:, g])

    for name, parts in fused.items():
        w_ref = np.concatenate([ref[pp][1] for pp in parts])          # [2N, K]
        s_ref = np.concatenate([ref[pp][2] for pp in parts])
        n, k = w_ref.shape
        _codes, _sc, dec = decode(name, n, k)
        tol = np.abs(s_ref[:, np.arange(k) // group]) * 2.0 ** -6
        err = np.abs(dec[:, None, :] - w_ref[None, :, :]).max(-1)       # [2N, 2N]
        match = err <= tol.min(-1)[None, :]
        assert (match.sum(1) >= 1).all(), name
        # a bijection: every checkpoint column appears exactly once
        assert sorted(np.argmin(err, axis=1)) == list(range(n)), name
        # ... and in the octet order matmul_lowbit.comp's swiglu epilogue
        # reads: columns g0..g3 u0..u3 per 8 (gate rows first in w_ref).
        half = n // 2
        octet = [(j // 8) * 4 + (j % 4) + (half if j % 8 >= 4 else 0)
                 for j in range(n)]
        assert list(np.argmin(err, axis=1)) == octet, name

    for name, parts in want.items():
        codes_ref = np.concatenate([ref[pp][0] for pp in parts])       # [N, K]
        w_ref = np.concatenate([ref[pp][1] for pp in parts])
        s_ref = np.concatenate([ref[pp][2] for pp in parts])           # [N, G]
        n, k = w_ref.shape
        codes, (sc, zr), dec = decode(name, n, k)
        # Bit-exact: the table IS the checkpoint's (scale, zero) and the
        # codes are its codes, so scale * (q - zero) in fp32 is the GPTQ
        # dequant exactly.
        z_ref = np.concatenate([ref[pp][3] for pp in parts])           # [N, G]
        np.testing.assert_array_equal(sc, s_ref, err_msg=name)
        np.testing.assert_array_equal(zr, z_ref, err_msg=name)
        np.testing.assert_array_equal(codes, codes_ref, err_msg=name)
        np.testing.assert_array_equal(dec, w_ref, err_msg=name)
