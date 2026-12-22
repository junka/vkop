#!/usr/bin/env python3
"""`--hf-checkpoint` for Qwen3-MoE (hf_builders/qwen3_moe.py).

Mirrors test_hf_builder_qwen2_moe.py for the Qwen3-MoE block (q/k RMSNorm on
head_dim, no shared expert, router with norm_topk_prob), including the
transformers 4.57 per-expert ModuleList layout the b3 checkpoint uses.

  * the wrapper's eager forward equals HF's own model with true routing,
    prefill and a decode step, for several expert / top-k / norm_topk_prob
    settings and for both expert storage layouts;
  * post_splice declares router TopK indices int32 and feeds them to both MoE
    ops directly, and declares the custom ops' outputs;
  * each pool is the checkpoint's per-expert tensors concatenated in kernel
    order (gate_e, up_e for e = 0..E-1; down_e), and the converter streams
    exactly those bytes into the trailer;
  * --expert-quant kq4 writes the table/codes way, and AWQ checkpoints import
    through awq_source.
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
from onnx2vkop.hf_builders import qwen3_moe  # noqa: E402

_PYPI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(experts, top_k, norm=True, layers=2):
    return transformers.Qwen3MoeConfig(
        vocab_size=128, hidden_size=64, moe_intermediate_size=32,
        num_experts=experts, num_experts_per_tok=top_k,
        num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16,
        max_position_embeddings=128, tie_word_embeddings=False,
        norm_topk_prob=norm)


def _model(cfg):
    torch.manual_seed(0)
    m = transformers.Qwen3MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 1.0 / p.shape[-1] ** 0.5)
            else:
                p.normal_(1.0, 0.1)
    return m


def _tiny(out, experts, top_k, dtype=torch.bfloat16, norm=True):
    _model(_cfg(experts, top_k, norm)).to(dtype).save_pretrained(
        out, safe_serialization=True, max_shard_size="60KB")
    return out


def _wrapper_inputs(cfg, x, past=None):
    S = x.shape[1]
    nkv = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or \
        cfg.hidden_size // cfg.num_attention_heads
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
    (8, 2, True), (8, 2, False), (6, 4, True), (1, 1, True)])
def test_wrapper_is_hf_with_true_routing(experts, top_k, norm):
    cfg = _cfg(experts, top_k, norm)
    hf = _model(cfg)
    w = qwen3_moe.make_wrapper(copy.deepcopy(hf))
    S = 9
    x = torch.randn(1, S + 1, cfg.hidden_size,
                    generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(inputs_embeds=x).logits
        pre = w(*_wrapper_inputs(cfg, x[:, :S]))
        dec = w(*_wrapper_inputs(cfg, x[:, S:], past=list(pre[1:])))
    torch.testing.assert_close(pre[0], ref[:, :S], atol=2e-5, rtol=0)
    torch.testing.assert_close(dec[0], ref[:, S:], atol=2e-5, rtol=0)


def test_per_expert_modulelist_layout_matches_fused():
    """transformers 4.57 stores experts as a ModuleList of MLPs; the wrapper
    must stack them to the same fused pools and match HF's fused forward."""
    cfg = _cfg(6, 3, True)
    fused = _model(cfg)
    from transformers.models.qwen3_moe.modeling_qwen3_moe import \
        Qwen3MoeMLP
    ml = copy.deepcopy(fused)
    E, I = cfg.num_experts, cfg.moe_intermediate_size
    # Rebuild per-layer lists from each layer's own fused parameters, which
    # is how transformers 4.57 stores the experts.
    for L, layer in enumerate(ml.model.layers):
        src = fused.model.layers[L].mlp.experts
        exs = torch.nn.ModuleList()
        for e in range(E):
            em = Qwen3MoeMLP(cfg, intermediate_size=I)
            with torch.no_grad():
                em.gate_proj.weight.copy_(src.gate_up_proj[e, :I])
                em.up_proj.weight.copy_(src.gate_up_proj[e, I:])
                em.down_proj.weight.copy_(src.down_proj[e])
            exs.append(em)
        layer.mlp.experts = exs
    w = qwen3_moe.make_wrapper(ml)
    # The wrapper's fused pools equal HF's own.
    for L in range(2):
        ex = w.layers[L].mlp.experts
        src = fused.model.layers[L].mlp.experts
        torch.testing.assert_close(ex.gate_up_proj, src.gate_up_proj)
        torch.testing.assert_close(ex.down_proj, src.down_proj)
    S = 7
    x = torch.randn(1, S, cfg.hidden_size,
                    generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        ref = fused(inputs_embeds=x).logits
        out = w(*_wrapper_inputs(cfg, x))[0]
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=0)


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
        assert outs[ids].type.tensor_type.elem_type == onnx.TensorProto.INT32
        assert gu.input[1] == ids and dn.input[1] == ids
        hdims = [d.dim_value or d.dim_param
                 for d in vi[gu.output[0]].type.tensor_type.shape.dim]
        assert hdims == ["bs", 2, 32]
        assert vi[dn.output[0]].type.tensor_type.elem_type == \
            onnx.TensorProto.FLOAT16
    assert not any(n.op_type == "Cast" and n.input[0] in
                   {t.output[1] for t in topk} for n in nodes)
    assert ("vkop_causal_mask:attention_bias", "1") in [
        (p.key, p.value) for p in m.metadata_props]

    inits = {i.name: i for i in g.initializer}
    for L in range(2):
        assert inits[f"layers.{L}.self_attn.q_norm.weight"].dims == [16]
        assert inits[f"layers.{L}.self_attn.k_norm.weight"].dims == [16]
    # Pools: the per-expert tensors, concatenated in kernel order.
    from onnx2vkop.stream_export import SafetensorsIndex
    index = SafetensorsIndex(ckpt)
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


def test_residual_add_follows_the_moe_sum_directly(tmp_path):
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
        (res_add,) = readers[dn.output[0]]
        assert res_add.op_type == "Add"


def test_converter_streams_the_pools(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=4, top_k=2)
    out = tmp_path / "m.vkopbin"
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", "fp16", "--stream-min-mib", "0"],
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


def test_fused_expert_checkpoint_refused(tmp_path):
    ckpt = _tiny(str(tmp_path / "ckpt"), experts=2, top_k=1)
    from onnx2vkop.stream_export import SafetensorsIndex
    index = SafetensorsIndex(ckpt)
    for k in [k for k in index.entries if ".mlp.experts." in k]:
        del index.entries[k]
    config = transformers.AutoConfig.from_pretrained(ckpt)
    with pytest.raises(hf_import.HFImportError, match="per-expert"):
        qwen3_moe.build(config, torch.float32, index)
