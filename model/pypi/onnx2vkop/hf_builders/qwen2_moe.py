"""Qwen1.5-MoE / Qwen2-MoE (`Qwen2MoeForCausalLM`, model_type qwen2_moe).

Same I/O contract as qwen3_export_onnx.py; attention is the dense Qwen2 one,
the MLP is replaced by `SparseMoeOnnx`.

The graph computes HF's MoE exactly -- every token uses the experts its router
picked -- with two custom ops the runtime implements (ops/MoeFFN.hpp):

    h = MoeGateUp(x [T,H], ids [T,K], W_gu [E,2I,H])         -> [T,K,I]
          h[t,s] = silu(x[t] . W_gu[e, :I]^T) * (x[t] . W_gu[e, I:]^T),
          e = ids[t,s]
    y = MoeDown(h, ids, w [T,K], W_d [E,H,I])                 -> [T,H]
          y[t] = sum_s w[t,s] * (h[t,s] . W_d[e]^T)

HF's Qwen2MoeExperts.forward has nonzero()/where()/index_add_() data dependent
control flow, which does not export; each layer's `mlp` container is REPLACED
(not forward-patched: an instance-level `mlp.forward = fn` crashes torch
2.10's tracer in alias_analysis.cpp) by `SparseMoeOnnx`, which keeps HF's
router, shared expert and shared_expert_gate and HF's fused expert parameters
(`experts.gate_up_proj` [E, 2I, H], gate rows first; `experts.down_proj`
[E, H, I]). Their eager forward is the real computation, so the wrapper is
checked against HF in torch.

On `--hf-checkpoint` the two expert pools are not in the checkpoint as such
(it stores one tensor per expert and projection); GraphSpec.stacks declares
each as its per-expert tensors concatenated (gate_0, up_0, gate_1, up_1, ...
and down_0, down_1, ...), which the converter streams into the trailer.
Slots are summed in top-k order, HF sums in expert-id order: equal
mathematically, not bitwise.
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


class SparseMoeOnnx(nn.Module):
    """One sparse-MoE layer in export form; replaces Qwen2MoeSparseMoeBlock.

    HF's router (Qwen2MoeTopKRouter.forward): logits = linear(h, W);
    probs = softmax(fp32); topv, topi = topk(probs, k); with norm_topk_prob
    topv /= topv.sum(-1); then cast to the hidden dtype. The flag is baked
    into the graph at export.
    """

    def __init__(self, old, layer_idx, cfg):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden = int(cfg.hidden_size)
        self.num_experts = int(cfg.num_experts)
        self.top_k = int(cfg.num_experts_per_tok)
        self.norm_topk = bool(cfg.norm_topk_prob)
        self.gate = old.gate
        self.experts = old.experts
        self.shared_expert = old.shared_expert
        self.shared_expert_gate = old.shared_expert_gate

    def forward(self, x, residual=None):
        """MoE(x), plus `residual` when given.

        The residual is added in the flat [T,H] form, BEFORE the reshape back
        to [B,S,H]: the trace then reads Add(MoeDown, sh*sg) -> Add(residual)
        with nothing in between, which the converter fuses into one
        FusedElemwise. With HF's `residual + mlp(h)` a Reshape sat between
        the two Adds and the residual add was its own dispatch per layer.
        """
        B, S, _ = x.shape
        flat = x.reshape(-1, self.hidden)
        if self.gate.num_experts != self.num_experts or \
                self.gate.top_k != self.top_k:
            raise HFImportError(
                f"layer {self.layer_idx} router is {self.gate.num_experts}/"
                f"{self.gate.top_k}, config says {self.num_experts}/"
                f"{self.top_k}")
        # HF's router written out with an explicit `.float()` BEFORE the
        # softmax. Calling the module traced `softmax(logits, dtype=float)` as
        # Softmax-in-fp16 then Cast: not HF's eager math, and a Softmax whose
        # fp16 input sits beside an fp32 output, which onnx2vkop's half-domain
        # pass refuses. Cast -> Softmax(fp32) -> TopK is the boundary it
        # accepts.
        logits = F.linear(flat, self.gate.weight)
        probs = F.softmax(logits.float(), dim=-1)
        topv, topi = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk:
            topv = topv / topv.sum(dim=-1, keepdim=True)
        gate_w = topv.to(flat.dtype)
        h = _MoeGateUp.apply(flat, topi, self.experts.gate_up_proj)
        out = _MoeDown.apply(h, topi, gate_w, self.experts.down_proj)
        se = self.shared_expert
        sh = se.down_proj(F.silu(se.gate_proj(flat)) * se.up_proj(flat))
        sg = torch.sigmoid(self.shared_expert_gate(flat))
        y = out + sh * sg
        if residual is not None:
            y = residual.reshape(-1, self.hidden) + y
        return y.reshape(B, S, self.hidden)


class Qwen2MoeLM(nn.Module):
    """Decoder wrapper: dense-Qwen2 attention, MLP = SparseMoeOnnx."""

    def __init__(self, model):
        super().__init__()
        from transformers.models.qwen2_moe.modeling_qwen2_moe import (
            apply_rotary_pos_emb, repeat_kv)
        self._apply_rope = apply_rotary_pos_emb
        self._repeat_kv = repeat_kv
        cfg = model.config
        lm = model.model
        self.layers = lm.layers
        self.norm = lm.norm
        self.lm_head = model.lm_head
        self.rope = common.rope_for(model)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", None)
                            or cfg.hidden_size // self.num_heads)
        self.groups = self.num_heads // self.num_kv
        self.qkv_split = [self.num_heads * self.head_dim,
                          self.num_kv * self.head_dim,
                          self.num_kv * self.head_dim]
        for layer in self.layers:
            fuse_qkv(layer.self_attn)
        self.scaling = float(lm.layers[0].self_attn.scaling)

    def block(self, layer, hidden, cos, sin, attention_bias, past_kv):
        B, q_len, _ = hidden.shape
        residual = hidden
        h = layer.input_layernorm(hidden)
        attn = layer.self_attn
        q, k, v = F.linear(h, attn.qkv_weight, attn.qkv_bias).split(
            self.qkv_split, dim=-1)
        q = q.view(B, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        cs = (B, q_len, self.num_kv, self.head_dim)
        k = k.reshape(cs).transpose(1, 2)
        v = v.reshape(cs).transpose(1, 2)
        q, k = self._apply_rope(q, k, cos, sin)
        k_new = torch.cat([past_kv[:, 0], k], dim=2)
        v_new = torch.cat([past_kv[:, 1], v], dim=2)
        k_r = self._repeat_kv(k_new, self.groups)
        v_r = self._repeat_kv(v_new, self.groups)
        w = torch.matmul(q, k_r.transpose(2, 3)) * self.scaling
        w = w + attention_bias
        w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(w, v_r)
        out = out.transpose(1, 2).reshape(B, q_len,
                                          self.num_heads * self.head_dim)
        hidden = residual + attn.o_proj(out)
        residual = hidden
        h = layer.post_attention_layernorm(hidden)
        hidden = layer.mlp(h, residual)
        return hidden, torch.stack([k_new, v_new], dim=1)

    def forward(self, inputs_embeds, position_ids, attention_bias, *past_kvs):
        hidden = inputs_embeds
        cos, sin = self.rope(position_ids, hidden.dtype)
        presents = []
        for i, layer in enumerate(self.layers):
            hidden, pk = self.block(layer, hidden, cos, sin, attention_bias,
                                    past_kvs[i])
            presents.append(pk)
        hidden = self.norm(hidden)
        return (self.lm_head(hidden), *presents)



QKV = ("q_proj", "k_proj", "v_proj")


def fuse_qkv(attn) -> None:
    """Replace q/k/v_proj with one [Nq+Nk+Nv, H] projection (+ bias).

    The graph then runs ONE GEMV, one bias Add and a Split instead of three
    GEMVs and three Adds; at decode the Split is a zero-copy view (every dim
    before the split axis is 1). On `--hf-checkpoint` the fused tensors are
    declared as GraphSpec.stacks of the checkpoint's own q/k/v tensors, so
    nothing is concatenated in RAM; eagerly (and on meta) the concatenation
    below is the same rows in the same order.
    """
    projs = [getattr(attn, n) for n in QKV]
    biases = [p.bias for p in projs]
    if any(b is None for b in biases) and not all(b is None for b in biases):
        raise HFImportError("q/k/v_proj disagree on having a bias")
    with torch.no_grad():
        attn.qkv_weight = nn.Parameter(
            torch.cat([p.weight for p in projs], dim=0), requires_grad=False)
        attn.qkv_bias = (None if biases[0] is None else nn.Parameter(
            torch.cat(biases, dim=0), requires_grad=False))
    for n in QKV:
        delattr(attn, n)


def qkv_stacks(prefix: str, L: int, has_bias: bool) -> dict:
    """GraphSpec.stacks entries for layer L's fused projection."""
    at = f"{prefix}layers.{L}.self_attn."
    out = {f"layers.{L}.self_attn.qkv_weight":
           [f"{at}{n}.weight" for n in QKV]}
    if has_bias:
        out[f"layers.{L}.self_attn.qkv_bias"] = [f"{at}{n}.bias" for n in QKV]
    return out


def check(model) -> None:
    """Structural preconditions; each one is a silent-wrong-model if violated."""
    cfg = model.config
    qm = getattr(cfg, "quantization_config", None)
    if qm is not None:
        raise HFImportError(f"quantized checkpoint ({qm}): expert weights are "
                            f"not fp16/bf16 parameters; dequantize first")
    if cfg.decoder_sparse_step not in (None, 1) or cfg.mlp_only_layers:
        raise HFImportError(
            f"decoder_sparse_step={cfg.decoder_sparse_step}, mlp_only_layers="
            f"{cfg.mlp_only_layers}: not every layer is a sparse MoE block")
    if cfg.use_sliding_window:
        raise HFImportError("use_sliding_window=true: per-layer window "
                            "policies break the single attention_bias")
    if cfg.tie_word_embeddings:
        raise HFImportError("tie_word_embeddings=true is not the I/O this "
                            "exporter was written for")
    e0 = model.model.layers[0].mlp.experts
    want_gu = (cfg.num_experts, 2 * cfg.moe_intermediate_size,
               cfg.hidden_size)
    want_dp = (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)
    if tuple(e0.gate_up_proj.shape) != want_gu or \
            tuple(e0.down_proj.shape) != want_dp:
        raise HFImportError(
            f"fused expert shapes {tuple(e0.gate_up_proj.shape)}/"
            f"{tuple(e0.down_proj.shape)}, expected {want_gu}/{want_dp}: "
            f"the experts' row layout would silently shift")


def make_wrapper(model) -> Qwen2MoeLM:
    """Replace every layer's mlp with SparseMoeOnnx and wrap the model.
    Mutates `model`; the expert parameters are HF's own (real or meta)."""
    check(model)
    cfg = model.config
    for idx, layer in enumerate(model.model.layers):
        layer.mlp = SparseMoeOnnx(layer.mlp, idx, cfg)
    return Qwen2MoeLM(model).eval()


def annotate(proto, nlayers: int, top_k: int, inter: int,
             hidden: int) -> list:
    """Graph edits the trace cannot carry; returns the TopK index names.

    * `vkop_causal_mask:attention_bias` = 1: attention_bias is the standard
      causal bias (the converter's fused-attention / no-readback path).
    * Each router TopK's INDICES declared int32 [bs, top_k] and made a graph
      output. Undeclared, the converter guesses fp16, while vkop's TopK kernel
      only writes int32 (ops/Topk.hpp hard gate) and the MoE ops read int32.
      A graph.output survives onnxoptimizer, value_info does not. The VALUES
      are left undeclared on purpose: as a graph output the loader would
      pre-bind them fp16 while the kernel writes fp32.
    * MoeGateUp / MoeDown outputs: the legacy exporter infers no shape for a
      custom node, so h [bs, top_k, I] and y [bs, H] are declared at their
      first input's dtype.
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
    from transformers import Qwen2MoeForCausalLM
    cfg = common.text_config(config)
    common.refuse_dynamic_rope(cfg)
    model = common.meta_model(Qwen2MoeForCausalLM, cfg, dtype)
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
        # Keep the router outputs' row axis symbolic through the shape repair
        # that runs right after this hook (it reads spec.dynamic_axes).
        for n in names:
            spec.dynamic_axes[n] = {0: "bs"}

    spec = common.llm_spec(
        w, index, nlayers=nlayers, hidden=hidden,
        num_kv=w.num_kv, head_dim=w.head_dim, dtype=dtype,
        ckpt_prefix=prefix, post_splice=post_splice,
        summary={"builder": "qwen2_moe", "layers": nlayers,
                 "experts": num_experts, "top_k": top_k,
                 "experts_op": "MoeGateUp/MoeDown (routed)"})
    has_bias = w.layers[0].self_attn.qkv_bias is not None
    for L in range(nlayers):
        stacks.update(qkv_stacks(prefix, L, has_bias))
    spec.stacks = stacks
    return spec
