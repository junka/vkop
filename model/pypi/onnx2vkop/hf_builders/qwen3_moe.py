"""Qwen3-MoE (`Qwen3MoeForCausalLM`, model_type qwen3_moe).

Same I/O contract as qwen3_export_onnx.py. Attention is the Qwen3 one
(q_norm/k_norm RMSNorm on the head dimension, half-split RoPE, GQA) and the
MLP is replaced by `SparseMoeOnnx`:

    h = MoeGateUp(x [T,H], ids [T,K], W_gu [E,2I,H])         -> [T,K,I]
          h[t,s] = silu(x[t] . W_gu[e, :I]^T) * (x[t] . W_gu[e, I:]^T),
          e = ids[t,s]
    y = MoeDown(h, ids, w [T,K], W_d [E,H,I])                 -> [T,H]
          y[t] = sum_s w[t,s] * (h[t,s] . W_d[e]^T)

with HF's router (linear gate -> softmax fp32 -> topk -> optional
norm_topk_prob -> cast to hidden dtype), no shared expert.

HF's Qwen3-MoE block has data-dependent expert loops (`nonzero`/`where`/
`index_add_`) that do not export, so each layer's `mlp` container is REPLACED
(instance-level `mlp.forward = fn` crashes torch's tracer in alias_analysis.cpp)
by `SparseMoeOnnx`, which keeps HF's router (`gate.weight` [E,H]) and holds the
expert weights as two fused parameters:

    experts.gate_up_proj [E, 2I, H]   gate rows (0:I) then up (I:2I), per expert
    experts.down_proj    [E, H, I]

transformers 4.57 keeps the experts as a ModuleList of `Qwen3MoeMLP`
(`experts.E.{gate,up,down}_proj.weight`); transformers 5.x keeps the same two
fused tensors on `Qwen3MoeExperts`. The wrapper builds the fused tensors from
whichever shape `old.experts` has (on meta: zero bytes), and on `--hf-checkpoint`
GraphSpec.stacks declares each pool as the checkpoint's per-expert tensors
concatenated (gate_0, up_0, gate_1, up_1, ... and down_0, down_1, ...), which
the converter streams into the trailer.

Both GPTQ (gptq_source) and AWQ (awq_source) checkpoints are accepted: the
importer gives every qweight/qzeros/scales trio a virtual fp16 `.weight`, so the
experts stack like float tensors and `--expert-quant kq4` at the checkpoint's
group keeps its codes and (scale, zero) table.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hf_import import GraphSpec, HFImportError
from . import common


class _MoeGateUp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, w_gu):
        inter = w_gu.shape[1] // 2
        sel = w_gu[ids.long()]                           # [T, K, 2I, H]
        gu = torch.einsum("th,tknh->tkn", x, sel)        # [T, K, 2I]
        return F.silu(gu[..., :inter]) * gu[..., inter:]

    @staticmethod
    def symbolic(graph, x, ids, w_gu):
        return graph.op("MoeGateUp", x, ids, w_gu)


class _MoeDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, ids, w, w_d):
        sel = w_d[ids.long()]                            # [T, K, H, I]
        y = torch.einsum("tki,tkhi->tkh", h, sel)        # [T, K, H]
        return (y * w.unsqueeze(-1)).sum(dim=1)

    @staticmethod
    def symbolic(graph, h, ids, w, w_d):
        return graph.op("MoeDown", h, ids, w, w_d)


class _FusedExperts(nn.Module):
    """GateUp [E, 2I, H] and down [E, H, I] pools for MoeGateUp/MoeDown.

    Built from either transformers layout: 4.57's ModuleList of per-expert
    MLPs (stacked gate+up then experts, down per expert) or 5.x's
    `Qwen3MoeExperts` whose fused parameters are taken as they are."""

    def __init__(self, old, cfg):
        super().__init__()
        E = int(cfg.num_experts)
        I = int(cfg.moe_intermediate_size)
        H = int(cfg.hidden_size)
        if hasattr(old, "gate_up_proj") and hasattr(old, "down_proj"):
            gu, dp = old.gate_up_proj, old.down_proj
        else:
            if not isinstance(old, (list, tuple, nn.ModuleList)) and \
                    not hasattr(old, "__getitem__"):
                raise HFImportError(
                    "mlp.experts is neither a ModuleList nor a fused "
                    "gate_up_proj/down_proj holder")
            ex = list(old)
            if len(ex) != E:
                raise HFImportError(
                    f"mlp.experts has {len(ex)} entries, config says {E}")
            with torch.no_grad():
                gu = torch.stack(
                    [torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0)
                     for e in ex], dim=0)
                dp = torch.stack([e.down_proj.weight for e in ex], dim=0)
        if tuple(gu.shape) != (E, 2 * I, H) or \
                tuple(dp.shape) != (E, H, I):
            raise HFImportError(
                f"fused expert shapes {tuple(gu.shape)}/{tuple(dp.shape)}, "
                f"expected {(E, 2 * I, H)}/{(E, H, I)}: the experts' row "
                f"layout would silently shift")
        self.gate_up_proj = nn.Parameter(gu.detach(), requires_grad=False)
        self.down_proj = nn.Parameter(dp.detach(), requires_grad=False)


class SparseMoeOnnx(nn.Module):
    """One sparse-MoE layer in export form; replaces Qwen3MoeSparseMoeBlock.

    Router math is HF's: logits = linear(h, W) -> softmax(fp32) -> topk(k) ->
    (if norm_topk_prob) topv /= topv.sum(-1) -> cast to hidden dtype.
    """

    def __init__(self, old, layer_idx, cfg):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden = int(cfg.hidden_size)
        self.num_experts = int(cfg.num_experts)
        self.top_k = int(cfg.num_experts_per_tok)
        self.norm_topk = bool(getattr(cfg, "norm_topk_prob", False))
        self.gate = old.gate
        # Validate the router against the config when it exposes the fields
        # (5.x's Qwen3MoeTopKRouter; 4.57's nn.Linear carries no top_k).
        for attr, want in (("num_experts", self.num_experts),
                           ("top_k", self.top_k)):
            got = getattr(self.gate, attr, None)
            if got is not None and got != want:
                raise HFImportError(
                    f"layer {self.layer_idx} router {attr}={got}, config "
                    f"says {want}")
        if isinstance(self.gate, nn.Linear) and \
                self.gate.out_features != self.num_experts:
            raise HFImportError(
                f"layer {self.layer_idx} router out_features="
                f"{self.gate.out_features}, config says {self.num_experts}")
        self.experts = _FusedExperts(old.experts, cfg)

    def forward(self, x, residual=None):
        """MoE(x), plus `residual` when given, added in the flat [T,H] form
        before the reshape back to [B,S,H] so the converter fuses the residual
        Add into the elementwise chain."""
        B, S, _ = x.shape
        flat = x.reshape(-1, self.hidden)
        # Explicit `.float()` BEFORE softmax: HF's softmax(dtype=float) traced
        # through a module would be Softmax-in-fp16 then Cast, not HF's eager
        # math and refused by the half-domain pass. Cast -> Softmax(fp32) ->
        # TopK is the boundary the converter accepts.
        logits = F.linear(flat, self.gate.weight)
        probs = F.softmax(logits.float(), dim=-1)
        topv, topi = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk:
            topv = topv / topv.sum(dim=-1, keepdim=True)
        gate_w = topv.to(flat.dtype)
        h = _MoeGateUp.apply(flat, topi, self.experts.gate_up_proj)
        y = _MoeDown.apply(h, topi, gate_w, self.experts.down_proj)
        if residual is not None:
            y = residual.reshape(-1, self.hidden) + y
        return y.reshape(B, S, self.hidden)


class Qwen3MoeLM(common.KVDecoderLM):
    """Decoder wrapper: Qwen3 attention (q/k norm), MLP = SparseMoeOnnx."""

    def __init__(self, model):
        super().__init__()
        cfg = model.config
        lm = model.model
        self.layers = lm.layers
        self.norm = lm.norm
        self.lm_head = model.lm_head
        self.rope = common.rope_for(model)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv = int(getattr(cfg, "num_key_value_heads", None)
                          or self.num_heads)
        self.head_dim = int(getattr(cfg, "head_dim", None)
                            or cfg.hidden_size // self.num_heads)
        self.groups = self.num_heads // self.num_kv
        for layer in self.layers:
            common.fuse_linears(layer.self_attn, QKV, "qkv")
        self.scaling = float(getattr(lm.layers[0].self_attn, "scaling",
                                     self.head_dim ** -0.5))

    def block(self, layer, hidden, cos, sin, attention_bias, past_kv):
        nh, nkv, hd = self.num_heads, self.num_kv, self.head_dim
        B, q_len, _ = hidden.shape
        residual = hidden
        h = layer.input_layernorm(hidden)
        attn = layer.self_attn
        q, k, v = common.fused_linear(attn, "qkv", h)
        q = q.reshape(B, q_len, nh, hd)
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        q = q.transpose(1, 2)
        k = k.reshape(B, q_len, nkv, hd)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)
        k = k.transpose(1, 2)
        v = v.reshape(B, q_len, nkv, hd).transpose(1, 2)
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        q = (q * c) + (common.rotate_half(q) * s)
        k = (k * c) + (common.rotate_half(k) * s)
        k_new = torch.cat([past_kv[:, 0], k], dim=2)
        v_new = torch.cat([past_kv[:, 1], v], dim=2)
        out = common.attention_core(
            q, k_new, v_new, attention_bias, self.scaling, self.groups,
            (B, q_len, nh * hd), shared_kv_shape=True)
        hidden = residual + attn.o_proj(out)
        residual = hidden
        h = layer.post_attention_layernorm(hidden)
        hidden = layer.mlp(h, residual)
        return hidden, torch.stack([k_new, v_new], dim=1)


QKV = ("q_proj", "k_proj", "v_proj")


def _allowed_quant(qm, method: str, packing: str) -> bool:
    if method == "gptq":
        return True
    if "auto" in method and "round" in method and "gptq" in packing:
        return True
    if method == "awq":
        qd = qm if isinstance(qm, dict) else (
            qm.to_dict() if hasattr(qm, "to_dict") else {})
        if int(qd.get("bits", 4)) != 4:
            raise HFImportError(
                f"AWQ bits={qd.get('bits')}: only 4-bit AWQ checkpoints are "
                f"imported")
        if not qd.get("zero_point", True):
            raise HFImportError("AWQ zero_point=false is not supported")
        return True
    return False


def check(model) -> None:
    """Structural preconditions; each one is a silent-wrong-model if violated."""
    cfg = model.config
    qm = getattr(cfg, "quantization_config", None)
    if qm is not None:
        qd = qm if isinstance(qm, dict) else (
            qm.to_dict() if hasattr(qm, "to_dict") else {})
        method = str(qd.get("quant_method", "")).lower()
        packing = str(qd.get("packing_format", "") or "").lower()
        if not _allowed_quant(qm, method, packing):
            raise HFImportError(
                f"quantized checkpoint ({qm}): expert weights are not "
                f"fp16/bf16 parameters; dequantize first")
    if getattr(cfg, "decoder_sparse_step", 1) not in (None, 1) or \
            getattr(cfg, "mlp_only_layers", None):
        raise HFImportError(
            f"decoder_sparse_step={getattr(cfg, 'decoder_sparse_step', None)}, "
            f"mlp_only_layers={getattr(cfg, 'mlp_only_layers', None)}: not "
            f"every layer is a sparse MoE block")
    if getattr(cfg, "use_sliding_window", False) or \
            getattr(cfg, "sliding_window", None) not in (None, False, 0):
        raise HFImportError("sliding window attention is not the single "
                            "attention_bias this exporter emits")
    if cfg.tie_word_embeddings:
        raise HFImportError("tie_word_embeddings=true is not the I/O this "
                            "exporter was written for")
    for idx, layer in enumerate(model.model.layers):
        if not hasattr(layer, "mlp") or \
                not hasattr(layer.mlp, "experts") or \
                not hasattr(layer.mlp, "gate"):
            raise HFImportError(
                f"layer {idx} has no sparse MoE block (gate/experts)")
    if int(cfg.num_experts) <= 0:
        raise HFImportError(f"num_experts={cfg.num_experts}")
    e0 = model.model.layers[0].mlp.experts
    want_gu = (cfg.num_experts, 2 * cfg.moe_intermediate_size,
               cfg.hidden_size)
    want_dp = (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)
    if hasattr(e0, "gate_up_proj") and hasattr(e0, "down_proj"):
        if tuple(e0.gate_up_proj.shape) != want_gu or \
                tuple(e0.down_proj.shape) != want_dp:
            raise HFImportError(
                f"fused expert shapes {tuple(e0.gate_up_proj.shape)}/"
                f"{tuple(e0.down_proj.shape)}, expected {want_gu}/{want_dp}")
    else:
        ex = list(e0)
        if len(ex) != int(cfg.num_experts):
            raise HFImportError(
                f"experts list has {len(ex)} entries, config says "
                f"{cfg.num_experts}")
        w0 = ex[0]
        if tuple(w0.gate_proj.weight.shape) != (
                cfg.moe_intermediate_size, cfg.hidden_size) or \
                tuple(w0.up_proj.weight.shape) != (
                    cfg.moe_intermediate_size, cfg.hidden_size) or \
                tuple(w0.down_proj.weight.shape) != (
                    cfg.hidden_size, cfg.moe_intermediate_size):
            raise HFImportError(
                f"per-expert shapes {tuple(w0.gate_proj.weight.shape)}/"
                f"{tuple(w0.up_proj.weight.shape)}/"
                f"{tuple(w0.down_proj.weight.shape)} do not match config")


def make_wrapper(model) -> Qwen3MoeLM:
    """Replace every layer's mlp with SparseMoeOnnx and wrap the model.
    Mutates `model`; on meta nothing is materialized."""
    check(model)
    cfg = model.config
    for idx, layer in enumerate(model.model.layers):
        layer.mlp = SparseMoeOnnx(layer.mlp, idx, cfg)
    return Qwen3MoeLM(model).eval()


def annotate(proto, nlayers: int, top_k: int, inter: int,
             hidden: int) -> list:
    """Graph edits the trace cannot carry; returns the TopK index names.

    * `vkop_causal_mask:attention_bias` = 1: attention_bias is the standard
      causal bias (the converter's fused-attention / no-readback path).
    * Each router TopK's INDICES declared int32 [bs, top_k] and made a graph
      output. Undeclared, the converter guesses fp16, while vkop's TopK kernel
      only writes int32 (ops/Topk.hpp hard gate) and the MoE ops read int32.
    * MoeGateUp / MoeDown outputs declared h [bs, top_k, I] / y [bs, H] at
      their first input's dtype.
    """
    from onnx import TensorProto, helper
    proto.metadata_props.add(key="vkop_causal_mask:attention_bias", value="1")
    g = proto.graph
    dtypes = {v.name: v.type.tensor_type.elem_type
              for v in list(g.value_info) + list(g.input) + list(g.output)}
    for t in g.initializer:
        dtypes[t.name] = t.data_type
    names = []
    for n in g.node:
        if n.op_type == "TopK":
            vi = helper.make_tensor_value_info(n.output[1], TensorProto.INT32,
                                               ["bs", top_k])
            g.value_info.append(vi)
            g.output.append(vi)
            names.append(n.output[1])
        elif n.op_type in ("MoeGateUp", "MoeDown"):
            dt = dtypes.get(n.input[0], TensorProto.FLOAT16)
            dims = (["bs", top_k, inter] if n.op_type == "MoeGateUp"
                    else ["bs", hidden])
            g.value_info.append(
                helper.make_tensor_value_info(n.output[0], dt, dims))
            dtypes[n.output[0]] = dt
    if len(names) != nlayers:
        raise HFImportError(f"{len(names)} TopK node(s), expected {nlayers}")
    # The exporter feeds the second use of the ids through a Cast(to=int64);
    # vkop's TopK writes int32 and both MoE ops read int32, so wire them to
    # the TopK output directly and drop the Cast.
    topk_ids = set(names)
    casts = {n.output[0]: n for n in g.node
             if n.op_type == "Cast" and n.input[0] in topk_ids}
    dropped = set()
    for n in g.node:
        if n.op_type in ("MoeGateUp", "MoeDown") and n.input[1] in casts:
            c = casts[n.input[1]]
            n.input[1] = c.input[0]
            dropped.add(id(c))
        if n.op_type in ("MoeGateUp", "MoeDown") and \
                n.input[1] not in topk_ids:
            raise HFImportError(f"{n.op_type} reads ids {n.input[1]}, not a "
                                f"router TopK output")
    still_read = {i for n in g.node for i in n.input}
    keep = [n for n in g.node
            if not (id(n) in dropped and n.output[0] not in still_read)]
    del g.node[:]
    g.node.extend(keep)
    return names


def build(config, dtype, index) -> GraphSpec:
    from transformers import Qwen3MoeForCausalLM
    cfg = common.text_config(config)
    common.refuse_dynamic_rope(cfg)
    model = common.meta_model(Qwen3MoeForCausalLM, cfg, dtype)
    w = make_wrapper(model)
    nlayers = len(w.layers)
    top_k = int(cfg.num_experts_per_tok)
    num_experts = int(cfg.num_experts)
    inter = int(cfg.moe_intermediate_size)
    hidden = int(cfg.hidden_size)
    prefix = common.text_prefix(index) or "model."
    stacks = {}
    for L in range(nlayers):
        ex = f"{prefix}layers.{L}.mlp.experts."
        gu, dn = [], []
        for e in range(num_experts):
            gu += [f"{ex}{e}.gate_proj.weight", f"{ex}{e}.up_proj.weight"]
            dn.append(f"{ex}{e}.down_proj.weight")
        stacks[f"layers.{L}.mlp.experts.gate_up_proj"] = gu
        stacks[f"layers.{L}.mlp.experts.down_proj"] = dn
    missing = [k for ks in stacks.values() for k in ks
               if k not in index.entries]
    if missing:
        raise HFImportError(
            f"checkpoint lacks per-expert tensors (e.g. {missing[:2]}); a "
            f"fused-expert checkpoint layout is not supported")

    spec = None

    def post_splice(proto):
        names = annotate(proto, nlayers, top_k, inter, hidden)
        for n in names:
            spec.dynamic_axes[n] = {0: "bs"}

    spec = common.llm_spec(
        w, index, nlayers=nlayers, hidden=hidden,
        num_kv=w.num_kv, head_dim=w.head_dim, dtype=dtype,
        ckpt_prefix=prefix, post_splice=post_splice,
        summary={"builder": "qwen3_moe", "layers": nlayers,
                 "experts": num_experts, "top_k": top_k,
                 "experts_op": "MoeGateUp/MoeDown (routed)"})
    has_bias = w.layers[0].self_attn.qkv_bias is not None
    for L in range(nlayers):
        stacks.update(common.fused_stacks(
            f"layers.{L}.self_attn", f"{prefix}layers.{L}.self_attn", QKV,
            "qkv", has_bias))
    spec.stacks = stacks
    return spec
