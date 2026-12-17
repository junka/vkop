#!/usr/bin/env python3
"""`--hf-checkpoint` for Qwen2-MoE (hf_builders/qwen2_moe.py).

The graph routes every token to the experts its router picked, through two
custom ops (MoeGateUp / MoeDown, ops/MoeFFN.hpp) reading each layer's whole
expert pool. So:

  * the wrapper's eager forward (the ops' torch implementations) must equal
    HF's own model with true routing, prefill and a decode step, for several
    expert / top-k / norm_topk_prob settings -- this is what "the graph is
    HF's MoE" rests on, since ORT cannot run the custom ops;
  * post_splice must declare the router TopK indices int32 and feed them to
    both ops directly (the exporter's Cast to int64 removed), and declare the
    custom ops' outputs;
  * each pool is the checkpoint's per-expert tensors concatenated, in the
    order the kernels index (gate_e, up_e for e = 0..E-1; down_e), and the
    converter must stream exactly those bytes (bf16 -> fp16) into the trailer.

The GPU side of the same graph is checked against HF in MoeFfnTest (tests/)
and by converting a tiny model end to end.
"""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
onnx = pytest.importorskip("onnx")

from onnx2vkop import hf_import  # noqa: E402
from onnx2vkop.hf_builders import qwen2_moe  # noqa: E402

_PYPI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(experts, top_k, norm=False, layers=2):
    return transformers.Qwen2MoeConfig(
        vocab_size=128, hidden_size=64, moe_intermediate_size=32,
        shared_expert_intermediate_size=48, num_experts=experts,
        num_experts_per_tok=top_k, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, tie_word_embeddings=False,
        norm_topk_prob=norm)


def _model(cfg):
    torch.manual_seed(0)
    m = transformers.Qwen2MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:     # decisive routing, non-trivial activations
                p.normal_(0, 1.0 / p.shape[-1] ** 0.5)
            elif n.endswith(".bias"):  # distinct per layer and projection
                p.normal_(0, 0.1)
    return m


def _tiny(out, experts, top_k, dtype=torch.bfloat16):
    _model(_cfg(experts, top_k)).to(dtype).save_pretrained(
        out, safe_serialization=True, max_shard_size="60KB")
    return out


def _wrapper_inputs(cfg, x, past=None):
    S = x.shape[1]
    nkv = cfg.num_key_value_heads
    hd = cfg.hidden_size // cfg.num_attention_heads
    if past is None:
        pos = torch.arange(S)[None]
        bias = torch.triu(torch.full((S, S), -1e9), 1)[None, None]
        past = [torch.zeros(1, 2, nkv, 0, hd)
                for _ in range(cfg.num_hidden_layers)]
    else:
        kv = past[0].shape[3]
        pos = torch.arange(kv, kv + S)[None]
        bias = torch.zeros(1, 1, S, kv + S)
    return (x, pos, bias, *past)


@pytest.mark.parametrize("experts,top_k,norm", [
    (8, 2, False), (8, 2, True), (6, 4, False), (1, 1, False)])
def test_wrapper_is_hf_with_true_routing(experts, top_k, norm):
    cfg = _cfg(experts, top_k, norm)
    hf = _model(cfg)
    w = qwen2_moe.make_wrapper(copy.deepcopy(hf))
    S = 9
    x = torch.randn(1, S + 1, cfg.hidden_size,
                    generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(inputs_embeds=x).logits
        pre = w(*_wrapper_inputs(cfg, x[:, :S]))
        dec = w(*_wrapper_inputs(cfg, x[:, S:], past=list(pre[1:])))
    torch.testing.assert_close(pre[0], ref[:, :S], atol=2e-5, rtol=0)
    torch.testing.assert_close(dec[0], ref[:, S:], atol=2e-5, rtol=0)


def _export(ckpt, dtype="fp16"):
    path = os.path.join(ckpt, "graph.onnx")
    hf_import.export_graph_onnx(ckpt, path, trace_dtype=dtype)
    return path, onnx.load(path, load_external_data=False)


def test_graph_routes_through_the_moe_ops(tmp_path):
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    _path, m = _export(ckpt)
    g = m.graph
    nodes = list(g.node)
    gate_up = [n for n in nodes if n.op_type == "MoeGateUp"]
    down = [n for n in nodes if n.op_type == "MoeDown"]
    topk = [n for n in nodes if n.op_type == "TopK"]
    assert len(gate_up) == len(down) == len(topk) == 2
    outs = {o.name: o for o in g.output}
    vi = {v.name: v for v in g.value_info}
    for tk, gu, dn in zip(topk, gate_up, down):
        ids = tk.output[1]
        # int32 router ids, read directly by both ops (no Cast in between)
        assert outs[ids].type.tensor_type.elem_type == onnx.TensorProto.INT32
        assert gu.input[1] == ids and dn.input[1] == ids
        # custom-op outputs declared: h [bs, K, I] and y [bs, H], fp16
        hdims = [d.dim_value or d.dim_param
                 for d in vi[gu.output[0]].type.tensor_type.shape.dim]
        assert hdims == ["bs", 2, 32]
        assert vi[dn.output[0]].type.tensor_type.elem_type == \
            onnx.TensorProto.FLOAT16
    assert not any(n.op_type == "Cast" and n.input[0] in
                   {t.output[1] for t in topk} for n in nodes)
    assert ("vkop_causal_mask:attention_bias", "1") in [
        (p.key, p.value) for p in m.metadata_props]

    # Pools: the per-expert tensors, concatenated in kernel order.
    from onnx2vkop.stream_export import SafetensorsIndex
    index = SafetensorsIndex(ckpt)
    inits = {i.name: i for i in g.initializer}
    for L in range(2):
        for name, dims, keys in (
                (f"layers.{L}.mlp.experts.gate_up_proj", [4, 64, 64],
                 [f"model.layers.{L}.mlp.experts.{e}.{p}.weight"
                  for e in range(4) for p in ("gate_proj", "up_proj")]),
                (f"layers.{L}.mlp.experts.down_proj", [4, 64, 32],
                 [f"model.layers.{L}.mlp.experts.{e}.down_proj.weight"
                  for e in range(4)])):
            t = inits[name]
            assert list(t.dims) == dims
            assert t.data_type == onnx.TensorProto.BFLOAT16
            kv = {e.key: e.value for e in t.external_data}
            assert kv["location"] == hf_import.STACK_LOCATION
            srcs = json.loads(kv[hf_import.STACK_KEY])
            want = [(os.path.realpath(index.get(k)["shard"]),
                     index.get(k)["offset"], index.get(k)["nbytes"])
                    for k in keys]
            got = [(os.path.realpath(os.path.join(ckpt, loc)), off, n)
                   for loc, off, n in srcs]
            assert got == want


def test_converter_streams_the_pools(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    out = tmp_path / "m.vkopbin"
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", "fp16"],
        cwd=_PYPI, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]

    from onnx2vkop.inspect import ModelView
    view = ModelView(str(out))
    assert view.external_blob_trailer is not None
    rows = {r["name"]: r for r in view.initializers()}
    ops = {n["op_type"] for n in view.nodes()}
    assert {"MoeGateUp", "MoeDown"} <= ops
    tensors = {}
    for f in os.listdir(ckpt):
        if f.endswith(".safetensors"):
            tensors.update(safetensors.load_file(os.path.join(ckpt, f)))
    data = out.read_bytes()
    for L in range(2):
        pre = f"model.layers.{L}.mlp.experts."
        for name, parts in (
                (f"layers.{L}.mlp.experts.gate_up_proj",
                 [tensors[f"{pre}{e}.{p}.weight"]
                  for e in range(4) for p in ("gate_proj", "up_proj")]),
                (f"layers.{L}.mlp.experts.down_proj",
                 [tensors[f"{pre}{e}.down_proj.weight"] for e in range(4)])):
            r = rows[name]
            assert r["dtype"] == "float16"
            want = torch.cat([t.float().flatten() for t in parts]).half()
            want = want.numpy().tobytes()
            off = view.external_blob_trailer + r["offset"]
            assert r["size"] == len(want)
            assert data[off:off + len(want)] == want, name


def test_converter_writes_int8_pools(tmp_path):
    """--expert-quant int8: per-row codes + fp32 scales, exactly numpy's
    quantization of the checkpoint values, and the ops get the scales."""
    safetensors = pytest.importorskip("safetensors.torch")
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    out = tmp_path / "m.vkopbin"
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", "fp16", "--expert-quant", "int8"],
        cwd=_PYPI, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "4 expert pool(s) -> per-row int8" in p.stdout

    from onnx2vkop.inspect import ModelView
    view = ModelView(str(out))
    rows = {r["name"]: r for r in view.initializers()}
    tensors = {}
    for f in os.listdir(ckpt):
        if f.endswith(".safetensors"):
            tensors.update(safetensors.load_file(os.path.join(ckpt, f)))
    data = out.read_bytes()

    def payload(name, dtype):
        r = rows[name]
        off = view.external_blob_trailer + r["offset"]
        return np.frombuffer(data[off:off + r["size"]], dtype=dtype)

    for L in range(2):
        pre = f"model.layers.{L}.mlp.experts."
        for name, parts in (
                (f"layers.{L}.mlp.experts.gate_up_proj",
                 [tensors[f"{pre}{e}.{p}.weight"]
                  for e in range(4) for p in ("gate_proj", "up_proj")]),
                (f"layers.{L}.mlp.experts.down_proj",
                 [tensors[f"{pre}{e}.down_proj.weight"] for e in range(4)])):
            src = torch.cat([t.float().reshape(-1, t.shape[-1])
                             for t in parts]).numpy()           # [E*R, C]
            scale = (np.abs(src).max(axis=1) / 127.0).astype(np.float32)
            codes = np.clip(np.rint(src / scale[:, None]), -127,
                            127).astype(np.int8)
            assert rows[name]["dtype"] == "int8"
            assert rows[name + "_scale"]["dtype"] == "float32"
            np.testing.assert_array_equal(payload(name, np.int8),
                                          codes.reshape(-1))
            np.testing.assert_array_equal(payload(name + "_scale",
                                                  np.float32), scale)
    ins = {n["name"]: [i["name"] for i in n["inputs"]]
           for n in view.nodes() if n["op_type"] in ("MoeGateUp", "MoeDown")}
    assert all(v[-1].endswith("_scale") for v in ins.values()) and len(ins) == 4


def test_fp32_checkpoint_refused(tmp_path):
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=2, top_k=1,
                 dtype=torch.float32)
    with pytest.raises(hf_import.HFImportError, match="16-bit"):
        _export(ckpt, dtype="fp32")


def test_fused_expert_checkpoint_refused(tmp_path):
    """A checkpoint without per-expert tensors cannot be stacked."""
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=2, top_k=1)
    from onnx2vkop.stream_export import SafetensorsIndex
    index = SafetensorsIndex(ckpt)
    for k in [k for k in index.entries if ".mlp.experts." in k]:
        del index.entries[k]
    config = transformers.AutoConfig.from_pretrained(ckpt)
    with pytest.raises(hf_import.HFImportError, match="per-expert"):
        qwen2_moe.build(config, torch.float32, index)


def test_residual_add_follows_the_moe_sum_directly(tmp_path):
    """MoeDown -> Add(+shared) -> Add(+residual), no Reshape between the two
    Adds: the converter's elementwise-chain fusion only grows through
    single-consumer elementwise ops, so a Reshape there left the residual
    add as its own dispatch in every layer."""
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    _path, m = _export(ckpt)
    nodes = list(m.graph.node)
    readers = {}
    for n in nodes:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    down = [n for n in nodes if n.op_type == "MoeDown"]
    assert len(down) == 2
    for dn in down:
        (moe_sum,) = readers[dn.output[0]]
        assert moe_sum.op_type == "Add"
        (res_add,) = readers[moe_sum.output[0]]
        assert res_add.op_type == "Add"


def _convert(ckpt, out, quant, env=None):
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", quant],
        cwd=_PYPI, capture_output=True, text=True,
        env={**os.environ, **(env or {})})
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]


def _qkv_tensors(path):
    """Per layer, (weight, scale, bias) of the fused projection, found through
    the graph (MatMul -> Split) since an in-memory weight is renamed.
    Each is (dtype, dims, bytes), or None for a missing scale.

    Two spellings reach the artifact, and both mean the same projection:

      MatMul -> Add -> Split   (an export whose bias Add was not folded)
      MatMul -> Split          (fuse_col_bias folded the Add into the node:
                                `col_bias=1`, the bias as inputs[2] and, for
                                a quantized weight, the scale as inputs[3])

    Anything that reads only the first would break the moment the fold fires,
    which is why this resolves the bias through the attribute instead of
    assuming an intervening Add.
    """
    from onnx2vkop.inspect import ModelView
    view = ModelView(str(path))
    data = open(path, "rb").read()
    blob = None if view.external_blob_trailer is not None else \
        view.root.InitializerBlobAsNumpy().tobytes()
    rows = {r["name"]: r for r in view.initializers()}

    def get(name):
        r = rows[name]
        if blob is None:
            off = view.external_blob_trailer + r["offset"]
            raw = data[off:off + r["size"]]
        else:
            raw = blob[r["offset"]:r["offset"] + r["size"]]
        return r["dtype"], r["dims"], raw

    def as_bool(v):
        if isinstance(v, list):
            v = v[0] if v else 0
        return bool(v)

    nodes = {n["name"]: n for n in view.nodes()}
    out = []
    for n in view.nodes():
        if n["op_type"] != "Split":
            continue
        # combine_parallel_matmul merges other sibling projections (the MoE
        # router and shared-expert gates) into 2-way Splits; the q/k/v
        # projection is the 3-way one.
        if len(n["outputs"]) != 3:
            continue
        (src,) = [nodes[d] for d in n["dependencies"]]
        bias_name = None
        if src["op_type"] == "Add":
            (mm,) = [nodes[d] for d in src["dependencies"]]
            mm_out = mm["outputs"][0]["name"]
            bias_name = [i["name"] for i in src["inputs"]
                         if i["name"] != mm_out][0]
        else:
            mm = src
            attrs = mm.get("attributes") or {}
            if as_bool(attrs.get("col_bias")):
                bias_name = mm["inputs"][2]["name"]
        assert mm["op_type"] == "MatMul"
        w = mm["inputs"][1]["name"]
        scale = mm["inputs"][2]["name"] if len(mm["inputs"]) > 2 else None
        if bias_name is not None and scale == bias_name:
            # col_bias with a quantized weight: [A, W, bias, scale].
            scale = mm["inputs"][3]["name"] if len(mm["inputs"]) > 3 else None
        if bias_name is not None and scale == bias_name:
            scale = None
        out.append((get(w), get(scale) if scale else None,
                    get(bias_name) if bias_name else None))
    if not out:
        # The component-read form: fuse_parallel_qkv_components folds the
        # Split + Reshapes into RotaryEmbedding `input_combined` and
        # Attention `v_combined` descriptors that read the fused MatMul
        # output directly. The fused projection is then the col_bias MatMul
        # whose output feeds a node carrying `v_combined`.
        by_name = {n["name"]: n for n in view.nodes()}
        for n in view.nodes():
            if n["op_type"] != "MatMul":
                continue
            consumers = [by_name[d] for d in n.get("dependents", [])]
            if not any((c.get("attributes") or {}).get("v_combined")
                       for c in consumers):
                continue
            attrs = n.get("attributes") or {}
            assert as_bool(attrs.get("col_bias")), n["name"]
            w = n["inputs"][1]["name"]
            bias_name = n["inputs"][2]["name"]
            scale = n["inputs"][3]["name"] if len(n["inputs"]) > 3 else None
            out.append((get(w), get(scale) if scale else None,
                        get(bias_name) if bias_name else None))
    return out


def test_qkv_is_one_projection_streamed_from_the_checkpoint(tmp_path):
    """q/k/v_proj run as ONE MatMul + bias + Split; the fused weight and
    bias are the checkpoint's q, k, v tensors back to back (a stack, never
    concatenated in RAM when it streams), converted bf16 -> fp16."""
    safetensors = pytest.importorskip("safetensors.torch")
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    _path, m = _export(ckpt)
    nodes = list(m.graph.node)
    assert sum(n.op_type == "Split" for n in nodes) == 2
    for n in nodes:
        assert not any(p in i for i in n.input
                       for p in ("q_proj", "k_proj", "v_proj")), n.name

    tensors = {}
    for f in os.listdir(ckpt):
        if f.endswith(".safetensors"):
            tensors.update(safetensors.load_file(os.path.join(ckpt, f)))
    # Streamed (cap 0) and hydrated (default 1 MiB cap: these are KiB).
    for env in ({"VKOP_STREAM_MIN_MIB": "0"}, {}):
        out = tmp_path / "m.vkopbin"
        _convert(ckpt, out, "fp16", env)
        got = _qkv_tensors(out)
        assert len(got) == 2
        for L, (w, scale, b) in enumerate(got):
            at = f"model.layers.{L}.self_attn."
            assert scale is None
            want_b = torch.cat([tensors[f"{at}{q}.bias"].float()
                                for q in ("q_proj", "k_proj", "v_proj")])
            assert b[2] == want_b.half().numpy().tobytes(), (env, L)
            want_w = torch.cat([tensors[f"{at}{q}.weight"].float()
                                for q in ("q_proj", "k_proj", "v_proj")])
            if list(w[1]) != list(want_w.shape):   # stored [K, N]
                want_w = want_w.T.contiguous()
            assert w[2] == want_w.half().numpy().tobytes(), (env, L)


@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_stacked_qkv_quantizes_like_an_in_memory_weight(tmp_path, quant):
    """-q int8/int4: the fused q/k/v weight (a stack of three checkpoint
    tensors) is quantized on the way into the trailer, reading the ranges in
    order, and comes out byte-identical -- payload and scale -- to the
    in-memory quantizer run on the hydrated concatenation
    (VKOP_STREAM_WEIGHTS=0)."""
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    got = {}
    for mode, env in (("stream", {"VKOP_STREAM_MIN_MIB": "0"}),
                      ("memory", {"VKOP_STREAM_WEIGHTS": "0"})):
        out = tmp_path / f"{mode}.vkopbin"
        _convert(ckpt, out, quant, env)
        got[mode] = _qkv_tensors(out)
    assert len(got["stream"]) == len(got["memory"]) == 2
    for (ws, ss, bs), (wm, sm, bm) in zip(got["stream"], got["memory"]):
        assert ws[0] not in ("float16", "bfloat16"), ws[0]   # quantized
        assert ws == wm
        assert ss is not None and ss == sm
        assert bs == bm


def _trailer(out):
    from onnx2vkop.inspect import ModelView
    view = ModelView(str(out))
    rows = {r["name"]: r for r in view.initializers()}
    data = out.read_bytes()

    def payload(name, dtype):
        r = rows[name]
        off = view.external_blob_trailer + r["offset"]
        return np.frombuffer(data[off:off + r["size"]], dtype=dtype)
    return view, rows, payload


def _pool_sources(tensors, L, experts, get):
    pre = f"model.layers.{L}.mlp.experts."
    return (
        (f"layers.{L}.mlp.experts.gate_up_proj",
         [get(f"{pre}{e}.{p}") for e in range(experts)
          for p in ("gate_proj", "up_proj")]),
        (f"layers.{L}.mlp.experts.down_proj",
         [get(f"{pre}{e}.down_proj") for e in range(experts)]))


@pytest.mark.parametrize("fmt,group", [("kq3", 32), ("kq4", 32), ("kq2", 32)])
def test_converter_writes_kq_pools(tmp_path, fmt, group):
    """--expert-quant kq<b>: K-major codes + an fp16 (scale, zero) table
    [E, R, C / G, 2] per pool, exactly quant_payload's encoding of the
    checkpoint values, and the ops get the table."""
    safetensors = pytest.importorskip("safetensors.torch")
    from onnx2vkop import quant_payload
    bits = int(fmt[2])
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    out = tmp_path / "m.vkopbin"
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", "fp16", "--expert-quant", fmt,
         "--group-size", str(group)],
        cwd=_PYPI, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert f"4 expert pool(s) -> K-major {fmt} g{group}" in p.stdout

    view, rows, payload = _trailer(out)
    tensors = {}
    for f in os.listdir(ckpt):
        if f.endswith(".safetensors"):
            tensors.update(safetensors.load_file(os.path.join(ckpt, f)))
    for L in range(2):
        for name, parts in _pool_sources(
                tensors, L, 4, lambda k: tensors[k + ".weight"]):
            src = torch.cat([t.float().reshape(-1, t.shape[-1])
                             for t in parts]).numpy()           # [E*R, C]
            rws, c = src.shape
            ng = c // group
            s, z, _ = quant_payload.kq_scale_zero(
                src.reshape(rws, ng, group), bits)
            table = np.stack([s, z], -1).astype(np.float16)
            codes = quant_payload.kq_codes(src.reshape(rws, ng, group),
                                           table, bits)
            words = quant_payload.kq_pack_rows(codes.reshape(rws, c), bits)
            assert rows[name]["dtype"] == fmt
            assert rows[name + "_kq_table"]["dtype"] == "float16"
            np.testing.assert_array_equal(payload(name, "<u4"),
                                          words.reshape(-1))
            np.testing.assert_array_equal(
                payload(name + "_kq_table", np.float16), table.reshape(-1))
    ins = {n["name"]: [i["name"] for i in n["inputs"]]
           for n in view.nodes() if n["op_type"] in ("MoeGateUp", "MoeDown")}
    assert (all(v[-1].endswith("_kq_table") for v in ins.values())
            and len(ins) == 4)


def _gptq4_trio(w, group, rng):
    """auto_gptq v1 4-bit trio of an [N, K] weight: RTN with an integer zero
    per (group, column); returns (tensors, codes [N, K], scales [N, G],
    zeros [N, G])."""
    n, k = w.shape
    g = w.reshape(n, k // group, group)
    lo, hi = g.min(-1), g.max(-1)
    # Half the groups get a NEGATIVE scale, as sym AutoRound / GPTQ exports
    # carry: code 0 then sits at the group's max.
    neg = rng.rand(*lo.shape) < 0.5
    s = (np.maximum((hi - lo) / 15.0, 1e-4) * np.where(neg, -1, 1)).astype(
        np.float16)
    sf = s.astype(np.float32)
    z = np.clip(np.round(-np.where(neg, hi, lo) / sf), 0, 15)
    q = np.clip(np.round(g / sf[..., None] + z[..., None]), 0, 15)
    q = q.reshape(n, k).astype(np.uint32)
    qkn = q.T                                            # [K, N]
    qw = np.zeros((k // 8, n), dtype=np.uint32)
    for j in range(8):
        qw |= qkn[j::8] << np.uint32(4 * j)
    zs = (z.T.astype(np.uint32) - 1) & 15                # v1: stored z - 1
    qz = np.zeros((k // group, n // 8), dtype=np.uint32)
    for j in range(8):
        qz |= zs[:, j::8] << np.uint32(4 * j)
    t = {"qweight": torch.from_numpy(qw.view(np.int32).copy()),
         "qzeros": torch.from_numpy(qz.view(np.int32).copy()),
         "scales": torch.from_numpy(s.T.copy())}
    return t, q, sf, z.astype(np.float32)


def test_gptq_experts_import_as_kq4_exactly(tmp_path):
    """A GPTQ MoE checkpoint (experts as qweight/qzeros/scales trios): the
    pools stack the virtual dequantized experts, and --expert-quant kq4 at
    the checkpoint's group keeps its codes and (scale, zero) bit for bit."""
    st = pytest.importorskip("safetensors.torch")
    group = 32
    ckpt = tmp_path / "ckpt"
    _tiny(str(ckpt), experts=4, top_k=2)
    tensors = {}
    for f in os.listdir(ckpt):
        if f.endswith(".safetensors"):
            tensors.update(st.load_file(os.path.join(ckpt, f)))
            os.remove(os.path.join(ckpt, f))
    os.remove(os.path.join(ckpt, "model.safetensors.index.json"))
    rng = np.random.RandomState(0)
    ref = {}
    out_t = {}
    for name, t in tensors.items():
        if ".mlp.experts." in name and name.endswith(".weight"):
            base = name[:-len(".weight")]
            trio, q, s, z = _gptq4_trio(t.float().numpy(), group, rng)
            for kk, v in trio.items():
                out_t[f"{base}.{kk}"] = v
            ref[base] = (q, s, z)
        else:
            out_t[name] = t.contiguous()
    st.save_file(out_t, str(ckpt / "model.safetensors"))
    cfg = json.loads((ckpt / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "gptq", "bits": 4,
                                  "group_size": group, "desc_act": False,
                                  "sym": False}
    (ckpt / "config.json").write_text(json.dumps(cfg))

    out = tmp_path / "m.vkopbin"
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", str(ckpt),
         "-o", str(out), "-q", "fp16", "--expert-quant", "kq4",
         "--group-size", str(group)],
        cwd=_PYPI, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    from onnx2vkop import quant_payload
    view, rows, payload = _trailer(out)
    assert any((x[1] < 0).any() for x in ref.values())
    for L in range(2):
        for name, parts in _pool_sources(None, L, 4, lambda k: ref[k]):
            q = np.concatenate([x[0] for x in parts])
            s = np.concatenate([x[1] for x in parts])
            z = np.concatenate([x[2] for x in parts])
            words = quant_payload.kq_pack_rows(q.astype(np.uint8), 4)
            np.testing.assert_array_equal(payload(name, "<u4"),
                                          words.reshape(-1))
            tab = payload(name + "_kq_table", np.float16).reshape(
                q.shape[0], -1, 2).astype(np.float32)
            np.testing.assert_array_equal(tab[..., 0], s)
            np.testing.assert_array_equal(tab[..., 1], z)
    assert "group(s) take a GPTQ checkpoint's table" in p.stdout
    total = sum(1 for line in p.stdout.splitlines() if "K-major kq4" in line)
    assert total == 1
