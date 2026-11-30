"""Qwen3.5 text tower (model_type qwen3_5 / qwen3_5_text).

Moved from llm/exporter/export/qwen3_5_export_onnx.py, which now exports from
`make_wrapper`. Differences from the Qwen3 block:

  * hybrid layers: per `layer_types`, most layers are linear attention (gated
    delta net) and every Nth is full attention. Full layers carry a KV cache
    (B,2,NKV,kv,HD); linear layers carry a conv state (1,C_conv,K-1) and a
    recurrent matrix (1,Hv,Dk,Dv), both fp32.
  * q_proj is twice as wide: query then gate (`attn_output_gate`); the
    attention output is multiplied by sigmoid(gate).
  * 3D interleaved MRoPE with partial_rotary_factor (0.25): only the first
    rotary_dim of head_dim rotate. The t/h/w interleave is static, so it is
    one (B,q,3) @ (3,half) matmul against `mrope.M` instead of HF's
    Shape/Gather/Concat/Where chain.
  * zero-centred RMSNorm (`out * (1 + w)`): `1 + w` is folded into the
    parameter and the forward becomes `out * w`, the shape fuse_rms_norm
    knows. On a META model the in-place `+1` writes nowhere, so the fold is
    handed to the splice as `GraphSpec.addend` instead.
  * two custom ops, Conv1d and LinearAttention: both recurrences are strictly
    serial in seq, and unrolling them would pin seq to the export length.
    They are emitted as custom nodes (ops/Conv1d.hpp, ops/LinearAttention.hpp)
    and their output value_info is declared by `annotate_custom_ops`, which
    the legacy exporter cannot infer (`GraphSpec.post_splice`).

I/O (llm.onnx):
  in : inputs_embeds (B,q,H) fp16, position_ids (3,B,q) int64,
       attention_bias (B,1,q,kv) fp16, past_key_values_{i} (full layers),
       conv_state_{i} (1,C_conv,K-1) fp32, recurrent_state_{i} (1,Hv,Dk,Dv)
       fp32 (linear layers)
  out: logits, present_key_values_{i}, conv_state_out_{i},
       recurrent_state_out_{i}
"""
from __future__ import annotations

import dataclasses
import os
import types
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hf_import import GraphSpec, HFImportError, buffers_to_params
from . import common


@dataclasses.dataclass(frozen=True)
class Dims:
    nlayers: int
    hidden: int
    num_heads: int
    num_kv: int
    head_dim: int
    groups: int
    eps: float
    scaling: float
    layer_types: tuple
    full_layers: tuple
    lin_layers: tuple
    lin_heads_k: int
    lin_heads_v: int
    lin_dk: int
    lin_dv: int
    conv_k: int
    key_dim: int
    value_dim: int
    conv_dim: int
    rotary_dim: int
    mtp_layers: int = 0

    @classmethod
    def from_config(cls, tcfg) -> "Dims":
        hd = tcfg.head_dim or tcfg.hidden_size // tcfg.num_attention_heads
        lt = tuple(tcfg.layer_types)
        bad = sorted(set(lt) - {"full_attention", "linear_attention"})
        if bad:
            raise HFImportError(f"qwen3_5: unknown layer types {bad}")
        kd = tcfg.linear_num_key_heads * tcfg.linear_key_head_dim
        vd = tcfg.linear_num_value_heads * tcfg.linear_value_head_dim
        return cls(
            nlayers=tcfg.num_hidden_layers, hidden=tcfg.hidden_size,
            num_heads=tcfg.num_attention_heads,
            num_kv=tcfg.num_key_value_heads, head_dim=hd,
            groups=tcfg.num_attention_heads // tcfg.num_key_value_heads,
            eps=tcfg.rms_norm_eps, scaling=hd ** -0.5, layer_types=lt,
            full_layers=tuple(i for i, t in enumerate(lt)
                              if t == "full_attention"),
            lin_layers=tuple(i for i, t in enumerate(lt)
                             if t == "linear_attention"),
            lin_heads_k=tcfg.linear_num_key_heads,
            lin_heads_v=tcfg.linear_num_value_heads,
            lin_dk=tcfg.linear_key_head_dim, lin_dv=tcfg.linear_value_head_dim,
            conv_k=tcfg.linear_conv_kernel_dim, key_dim=kd, value_dim=vd,
            conv_dim=kd * 2 + vd,
            rotary_dim=int(hd * tcfg.rope_parameters.get(
                "partial_rotary_factor", 1.0)),
            mtp_layers=int(getattr(tcfg, "mtp_num_hidden_layers", 0) or 0))

    @property
    def mtp_kv_layer(self) -> int:
        """KV slot of the MTP head's attention layer: after the tower's own
        layers, so the driver's past_key_values_* discovery picks it up."""
        return self.nlayers


# ---------------------------------------------------------------------------
# zero-centred RMSNorm fold
# ---------------------------------------------------------------------------

def fold_zero_centered_norms(module) -> Dict[str, float]:
    """Fold `1 + weight` into each Qwen3_5RMSNorm and drop the +1 from forward.

    Changing the weight alone is WRONG: HF's forward adds 1 again, giving
    `w + 2` (measured: logits 5% off HF). So both happen together. The gated
    norm (RMSNormGated) is untouched: it adds 1 explicitly in
    `_rmsnorm_gated`, inside linear attention only.

    Returns {parameter name: 1.0}, named as the wrapper names them
    (`layers.N....weight`, `norm.weight`). On a meta model the `add_` is a
    no-op, so the splice must apply this map to the payload (GraphSpec.addend)
    or the graph built for `1 + w` is fed the raw `w`.
    """
    folded = {}

    def make_forward(m):
        eps = m.eps

        def fwd(self, x):
            # ORDER MATTERS for the converter: `fuse_rms_norm` matches
            #   Cast -> Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul
            #        -> Cast -> Mul(weight)
            # (cast back to the activation dtype BEFORE the weight multiply).
            # HF Qwen3_5's multiply-then-cast left 0 of 14 norms fused.
            xf = x.float()
            var = xf.pow(2).mean(-1, keepdim=True)
            xf = xf * torch.rsqrt(var + eps)
            return self.weight * xf.to(x.dtype)  # weight already holds 1 + w

        return types.MethodType(fwd, m)

    def visit(m, path=""):
        for name, child in m.named_children():
            visit(child, f"{path}.{name}" if path else name)
        if type(m).__name__ == "Qwen3_5RMSNorm":
            with torch.no_grad():
                m.weight.data.add_(1.0)
            m.forward = make_forward(m)
            folded[f"{path}.weight"] = 1.0

    visit(module)
    return folded


# ---------------------------------------------------------------------------
# static interleaved MRoPE
# ---------------------------------------------------------------------------

def mrope_table(inv_freq: torch.Tensor, section) -> torch.Tensor:
    """(3, half): column j takes inv_freq[j] from row t/h/w per HF's
    interleave -- a static selection, so the whole HF chain is one matmul."""
    section = list(section)
    if len(section) != 3:
        raise HFImportError(f"mrope_section {section}: expected 3 entries")
    return common.interleaved_mrope_table(inv_freq, section[1], section[2])


class StaticInterleavedMrope(nn.Module):
    def __init__(self, rotary, device=None):
        super().__init__()
        if rotary.inv_freq.device.type == "meta":
            # Rebuild the HF rotary on CPU from the same config for its value.
            with torch.device("cpu"):
                rotary = type(rotary)(config=rotary.config)
        M = mrope_table(rotary.inv_freq, rotary.mrope_section)
        self.M_value = M                     # real table, meta build or not
        self.register_buffer("M", M.to(device) if device else M)
        self.attention_scaling = rotary.attention_scaling

    def forward(self, x, position_ids, also_next: bool = False):
        """(cos, sin); with `also_next` also the pair one position later
        (every MRoPE component + 1, i.e. the next text token) -- the shift is
        fp32 arithmetic after the one int64 cast."""
        assert position_ids.ndim == 3 and position_ids.shape[0] == 3
        pos_t = position_ids.to(torch.float32).permute(1, 2, 0)
        out = []
        for p in ((pos_t, pos_t + 1.0) if also_next else (pos_t,)):
            freqs = torch.matmul(p, self.M)          # (B,q,ROTARY_DIM/2)
            emb = torch.cat((freqs, freqs), dim=-1)  # (B,q,ROTARY_DIM)
            # HF casts back to the activation dtype; without this the fp32
            # cos/sin promote q/k and the attention math silently runs at 2x
            # width.
            out += [(emb.cos() * self.attention_scaling).to(x.dtype),
                    (emb.sin() * self.attention_scaling).to(x.dtype)]
        return tuple(out)


def apply_partial_rope(q, k, cos, sin, rotary_dim):
    """Rotate the first `rotary_dim` dims, pass the rest through."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    h = rotary_dim // 2
    qr1, qr2 = q_rot[..., :h], q_rot[..., h:]
    kr1, kr2 = k_rot[..., :h], k_rot[..., h:]
    q_rot = q_rot * cos + torch.cat((-qr2, qr1), -1) * sin
    k_rot = k_rot * cos + torch.cat((-kr2, kr1), -1) * sin
    return (torch.cat([q_rot, q_pass], -1),
            torch.cat([k_rot, k_pass], -1))


# ---------------------------------------------------------------------------
# the two custom ops
# ---------------------------------------------------------------------------

def _gated_delta_rule(q, k, v, g, beta, state):
    """HF `torch_recurrent_gated_delta_rule`, one sequence: the reference
    `_LinearAttention.forward` runs and the self-check measures against; the
    runtime side is ops/LinearAttention.hpp."""
    B, S = q.shape[0], q.shape[1]
    q_ = q.transpose(1, 2).float()          # (B,Hk,S,Dk)
    k_ = k.transpose(1, 2).float()
    v_ = v.transpose(1, 2).float()          # (B,Hv,S,Dv)
    beta_ = beta.transpose(1, 2).float()
    g_ = g.transpose(1, 2).float()

    eps = 1e-6
    qn = (q_ * torch.rsqrt((q_ * q_).sum(-1, keepdim=True) + eps)
          / (q_.shape[-1] ** 0.5))
    kn = k_ * torch.rsqrt((k_ * k_).sum(-1, keepdim=True) + eps)

    # Expand to Hv heads here (reference only): the graph does this by index.
    rep = v_.shape[1] // qn.shape[1]
    if rep > 1:
        qn = qn.repeat_interleave(rep, dim=1)
        kn = kn.repeat_interleave(rep, dim=1)

    st = state.float() if state is not None else torch.zeros(
        B, v_.shape[1], qn.shape[-1], v_.shape[-1], dtype=torch.float32)

    outs = []
    for i in range(S):
        q_t, k_t, v_t = qn[:, :, i], kn[:, :, i], v_[:, :, i]
        st = st * torch.exp(g_[:, :, i])[..., None, None]
        kv = (st * k_t.unsqueeze(-1)).sum(-2)
        delta = (v_t - kv) * beta_[:, :, i].unsqueeze(-1)
        st = st + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((st * q_t.unsqueeze(-1)).sum(-2))
    out = torch.stack(outs, dim=2).transpose(1, 2).contiguous().to(q.dtype)
    return out, st


def make_custom_ops(d: Dims):
    """The two autograd Functions with this config's attributes baked in.

    `symbolic` is only called by the legacy TorchScript exporter and replaces
    the serial computation with one custom ONNX node; `forward` is the real
    implementation (HF's formula) used by the self-check. Attributes are
    closure constants rather than extra apply() arguments, so the traced node
    is exactly the one the script always emitted.
    """
    heads_v, dk, dv, conv_k = d.lin_heads_v, d.lin_dk, d.lin_dv, d.conv_k

    class _LinearAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, g, beta, state):
            return _gated_delta_rule(q, k, v, g, beta, state)

        @staticmethod
        def symbolic(graph, q, k, v, decay, beta, state):
            # `outputs=` is the TorchScript exporter's multi-output form
            # (`num_outputs` is read as an attribute name and rejected).
            return graph.op("LinearAttention", q, k, v, decay, beta, state,
                            heads_i=heads_v, dk_i=dk, dv_i=dv, outputs=2)

    class _Conv1d(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, state):
            """x [C,S] channel-major, weight [C,K], state [C,K-1].

            Every slice bound is a python constant or a `Tensor.size()` the
            exporter folds: `padded[:, k:k + S]` with `S = x.shape[1]` makes S
            a graph node that dangles once the function becomes one custom op,
            and the legacy exporter dies in peephole ("Argument passed to at()
            was not in the map"). `narrow` keeps the extent a tensor property.
            """
            K = conv_k
            padded = F.pad(x, (K - 1, 0))
            y = torch.zeros_like(x)
            for k in range(K):
                y = y + padded.narrow(1, k, x.size(1)) * weight[:, k].view(
                    -1, 1)
            hist = torch.cat([state, x], dim=1)
            state_out = hist.narrow(1, x.size(1), K - 1)
            return y, state_out

        @staticmethod
        def symbolic(graph, x, weight, state):
            return graph.op("Conv1d", x, weight, state, kernel_i=conv_k,
                            outputs=2)

    return _LinearAttention, _Conv1d


class ArgmaxEmbed(torch.autograd.Function):
    """tok[r] = ids[r] if ids[r] >= 0 else argmax(logits[r]); out = table[tok].

    One custom node (ops/ArgmaxEmbed.hpp): the MTP head needs the token after
    each row, which in a verify round is the row's own top-1 -- picking it on
    the GPU avoids a readback, and vkop has no int64 GPU arithmetic for a
    Where/argmax spelling."""

    @staticmethod
    def forward(ctx, logits, ids, table):
        top = logits.argmax(dim=-1)
        tok = torch.where(ids >= 0, ids, top)
        return F.embedding(tok, table)

    @staticmethod
    def symbolic(graph, logits, ids, table):
        return graph.op("ArgmaxEmbed", logits, ids, table)


class KVCompact(torch.autograd.Function):
    """Identity on `present` [1,2,Hkv,L,D] -- but one custom node
    (ops/KVCompact.hpp) that reads the fused cache at its real row pitch.
    The cache-form Attention stores `present` in the preallocated
    [1,2,Hkv,max_kv,D] buffer and publishes only the logical shape, so any
    generic op slicing it would read every block after the first at the wrong
    offset."""

    @staticmethod
    def forward(ctx, present):
        return present.clone()

    @staticmethod
    def symbolic(graph, present):
        return graph.op("KVCompact", present)


def _rmsnorm_gated(x, gate, weight, eps):
    """HF `Qwen3_5RMSNormGated`: `weight * norm(x)` then `* silu(gate)`.

    The gated norm is NOT zero-centred (its weight initializes to ones; HF
    multiplies by `weight`, not `1 + weight`) -- unlike every Qwen3_5RMSNorm.
    The export script used `1 + weight` until the move here, which doubled
    each linear-attention output: measured on a tiny checkpoint, wrapper vs HF
    logits 2.5e-3 apart at fp32 (S=7), 9.7e-8 with this form. Same op order as
    HF: norm in fp32, cast to the input dtype, weight, then the fp32 gate.
    """
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    xf = (weight * xf.to(x.dtype)).float()
    xf = xf * F.silu(gate.float())
    return xf.to(x.dtype)


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------

def linear_attention_forward(layer, x, conv_state, rec_state, d: Dims,
                             la_op, conv_op):
    """One gated delta net layer, in HF `Qwen3_5GatedDeltaNet.forward` order."""
    la = layer.linear_attn
    B, S, _ = x.shape

    # in_proj_qkv / _z / _b / _a: one fused projection (fuse_linears)
    mixed, z, b, a = common.fused_linear(la, "in_proj", x)
    z = z.reshape(B, S, d.lin_heads_v, d.lin_dv)

    # causal conv: HF's F.conv1d(padding=K-1)[:, :, :S] with the state prefix
    mixed_cs = mixed.transpose(1, 2).contiguous()    # (B,C_conv,S)
    w = la.conv1d.weight.squeeze(1)                  # (C_conv,K)
    # the custom Conv1d takes [C,S] (no batch); B == 1 is the contract
    assert B == 1, "Conv1d custom op assumes batch == 1"
    conv_out, conv_state_out = conv_op.apply(
        mixed_cs[0], w, conv_state[0])               # -> (C,S), (C,K-1)
    conv_out = conv_out.unsqueeze(0)
    conv_state_out = conv_state_out.unsqueeze(0)
    mixed = F.silu(conv_out).transpose(1, 2)         # (B,S,CONV_DIM)

    q, k_, v = torch.split(mixed, [d.key_dim, d.key_dim, d.value_dim], dim=-1)
    q = q.reshape(B, S, d.lin_heads_k, d.lin_dk)
    k_ = k_.reshape(B, S, d.lin_heads_k, d.lin_dk)
    v = v.reshape(B, S, d.lin_heads_v, d.lin_dv)

    beta = torch.sigmoid(b)
    # Decay in fp32 (fp16 A_log.exp() overflows to -inf, HF does the same),
    # handed over at the activation dtype: the LinearAttention kernel binds
    # every data tensor through one buffer type.
    g = (-torch.exp(la.A_log.float())
         * F.softplus(a.float() + la.dt_bias.float())).to(b.dtype)

    # Head expansion stays OUT of the graph: repeat_interleave exports as a
    # Tile (no vkop kernel) and would copy keys per token. LinearAttention.hpp
    # indexes value head h to key head h / (Hv/Hk) -- repeat_interleave's layout.
    core, rec_state_out = la_op.apply(q, k_, v, g, beta, rec_state)

    core = core.reshape(-1, d.lin_dv)
    zz = z.reshape(-1, d.lin_dv)
    out = _rmsnorm_gated(core, zz, la.norm.weight, d.eps)
    return (la.out_proj(out.reshape(B, S, d.value_dim)), conv_state_out,
            rec_state_out)


def full_attention_forward(layer, x, cos, sin, attention_bias, past_kv,
                           d: Dims):
    attn = layer.self_attn
    B, S, _ = x.shape

    qg, k, v = common.fused_linear(attn, "qkv", x)
    qg = qg.reshape(B, S, d.num_heads, d.head_dim * 2)
    q, gate = torch.chunk(qg, 2, dim=-1)
    gate = gate.reshape(B, S, d.num_heads * d.head_dim)

    q = attn.q_norm(q).transpose(1, 2)
    kv_shape = (B, S, d.num_kv, d.head_dim)
    k = attn.k_norm(k.reshape(kv_shape)).transpose(1, 2)
    v = v.reshape(kv_shape).transpose(1, 2)

    q, k = apply_partial_rope(q, k, cos, sin, d.rotary_dim)

    k_new = torch.cat([past_kv[:, 0], k], dim=2)
    v_new = torch.cat([past_kv[:, 1], v], dim=2)
    out = common.attention_core(q, k_new, v_new, attention_bias, d.scaling,
                                d.groups, (B, S, d.num_heads * d.head_dim),
                                recast=True)
    out = out * torch.sigmoid(gate)                  # attn_output_gate
    return attn.o_proj(out), torch.stack([k_new, v_new], dim=1)


def mtp_next_attention(layer, x, cos, sin, attention_bias, present,
                       d: Dims):
    """The MTP layer's attention for a SECOND, chained draft (VKOP_MTP_DEPTH=2).

    Row r sits one position after the verify row r: it sees the MTP cache as
    the first pass left it up to row r (`present` [B,2,kv,past+q,D] under
    `attention_bias` row r) plus its own key. Its K/V are never stored -- the
    next verify round recomputes that position for real. The own-key term is
    a separate score column instead of a [q, past+2q] mask, so the graph needs
    no shape-dependent constant."""
    attn = layer.self_attn
    B, S, _ = x.shape
    qg, k, v = common.fused_linear(attn, "qkv", x)
    qg = qg.reshape(B, S, d.num_heads, d.head_dim * 2)
    q, gate = torch.chunk(qg, 2, dim=-1)
    gate = gate.reshape(B, S, d.num_heads * d.head_dim)
    q = attn.q_norm(q).transpose(1, 2)
    kv_shape = (B, S, d.num_kv, d.head_dim)
    k = attn.k_norm(k.reshape(kv_shape)).transpose(1, 2)
    v = v.reshape(kv_shape).transpose(1, 2)
    q, k = apply_partial_rope(q, k, cos, sin, d.rotary_dim)

    # GQA by grouping the G query heads of each KV head (head h reads KV head
    # h // G) instead of HF's repeat_kv: that one is a Shape/Where/Expand
    # chain on the cache length, which the converter can only fold when it
    # knows the shape -- not after a custom op.
    G = d.groups
    kv = KVCompact.apply(present)                     # [B,2,Hkv,L,D]
    k_c, v_c = kv[:, 0], kv[:, 1]                     # [B,Hkv,L,D]
    qg5 = q.reshape(B, d.num_kv, G, S, d.head_dim)     # [B,Hkv,G,S,D]
    w_c = torch.matmul(qg5.reshape(B, d.num_kv, G * S, d.head_dim),
                       k_c.transpose(2, 3))           # [B,Hkv,G*S,L]
    w_c = (w_c.reshape(B, d.num_kv, G, S, -1) * d.scaling
           + attention_bias.unsqueeze(2))             # bias [B,1,1,S,L]
    w_s = (qg5 * k.unsqueeze(2)).sum(-1, keepdim=True) * d.scaling
    w = F.softmax(torch.cat([w_c, w_s], dim=-1), dim=-1,
                  dtype=torch.float32).to(q.dtype)   # [B,Hkv,G,S,L+1]
    out = torch.matmul(w[..., :-1].reshape(B, d.num_kv, G * S, -1), v_c)
    out = (out.reshape(B, d.num_kv, G, S, d.head_dim)
           + w[..., -1:] * v.unsqueeze(2))
    out = out.reshape(B, d.num_heads, S, d.head_dim)
    out = out.transpose(1, 2).reshape(B, S, d.num_heads * d.head_dim)
    out = out * torch.sigmoid(gate)
    return attn.o_proj(out)


class Qwen3_5LM(nn.Module):
    """HF layer weights, hand-written layer loop; every state is explicit I/O."""

    def __init__(self, model, mtp: bool = False):
        super().__init__()
        full_cfg = model.config
        tcfg = getattr(full_cfg, "text_config", full_cfg)
        self.d = Dims.from_config(tcfg)
        lm = getattr(model.model, "language_model", model.model)
        # Fold BEFORE taking references: the forwards it installs are what
        # the layer loop below calls.
        self.folded = fold_zero_centered_norms(lm)
        self.layers = lm.layers
        self.norm = lm.norm
        self.lm_head = model.lm_head
        # One projection per attention block (common.fuse_linears).
        for idx, layer in enumerate(self.layers):
            if self.d.layer_types[idx] == "full_attention":
                common.fuse_linears(layer.self_attn, QKV, "qkv")
            else:
                common.fuse_linears(layer.linear_attn, IN_PROJ, "in_proj")
        self.mrope = StaticInterleavedMrope(
            lm.rotary_emb, device="meta" if common.is_meta(model) else None)
        self._la, self._conv = make_custom_ops(self.d)
        self.mtp = None
        if mtp:
            self._build_mtp(tcfg, lm)

    def _build_mtp(self, tcfg, lm):
        """The checkpoint's `mtp.*` head (vLLM qwen3_next_mtp): from the
        tower's final hidden h_t and the embedding of token t+1,
            x = fc(cat(pre_fc_norm_embedding(e), pre_fc_norm_hidden(h)))
            x = one full-attention decoder layer (own KV cache)
            logits = lm_head(norm(x))           -> predicts token t+2.
        Its module names match the checkpoint (`mtp.fc`, `mtp.layers.0`,
        `mtp.norm`, ...), so the splice resolves them exactly; its RMSNorms are
        zero-centred like the tower's (checkpoint weights ~0, not ~1) and are
        folded the same way. VKOP_MTP_HIDDEN=pre feeds h before the final norm,
        VKOP_MTP_CAT=he swaps the concat order -- both only for checking which
        wiring the checkpoint was trained with (acceptance rate)."""
        import os
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer, Qwen3_5RMSNorm)
        d = self.d
        if d.mtp_layers != 1:
            raise HFImportError(f"qwen3_5 MTP: {d.mtp_layers} layer(s); only 1 "
                                f"is supported")
        ref = next(lm.parameters())
        H = d.hidden
        with torch.device(ref.device):
            m = nn.Module()
            m.fc = nn.Linear(2 * H, H, bias=False)
            m.layers = nn.ModuleList(
                [Qwen3_5DecoderLayer(tcfg, d.full_layers[0])])
            m.norm = Qwen3_5RMSNorm(H, eps=d.eps)
            m.pre_fc_norm_embedding = Qwen3_5RMSNorm(H, eps=d.eps)
            m.pre_fc_norm_hidden = Qwen3_5RMSNorm(H, eps=d.eps)
        m.to(ref.dtype)
        common.fuse_linears(m.layers[0].self_attn, QKV, "qkv")
        self.folded.update({f"mtp.{k}": v
                            for k, v in fold_zero_centered_norms(m).items()})
        self.mtp = m
        self.embed_tokens = lm.embed_tokens
        # VKOP_MTP_VOCAB=<ids file> (llm/exporter/export/mtp_vocab.py): the
        # head's logits over that subset only. It only proposes drafts, and
        # verification keeps the full lm_head, so the subset changes the
        # acceptance rate, never the output -- while the head stops reading
        # the whole 248k-row table every round. The rows are a computed
        # constant (build() gathers them from the checkpoint); the output
        # becomes `mtp_next_sub`, an index INTO the subset that the driver
        # maps back with the same file.
        self.mtp_vocab = None
        vpath = os.environ.get("VKOP_MTP_VOCAB")
        if vpath:
            with open(vpath) as f:
                ids = sorted({int(x) for x in f.read().split()})
            vocab = int(self.lm_head.weight.shape[0])
            if not ids or ids[0] < 0 or ids[-1] >= vocab:
                raise HFImportError(f"{vpath}: ids outside [0, {vocab})")
            self.mtp_vocab = ids
            self.mtp_head_weight = nn.Parameter(torch.empty(
                len(ids), H, dtype=ref.dtype, device=ref.device),
                requires_grad=False)
        # VKOP_MTP_DEPTH=2: run the head a second time on its own output (the
        # vLLM recursive-MTP recipe: hidden = mtp.norm(x), token = its argmax,
        # position + 1) and also emit `mtp2_next(_sub)`, the draft after the
        # draft -- two drafts per verify round from the one trained layer.
        self.mtp_depth = int(os.environ.get("VKOP_MTP_DEPTH", "1"))
        if self.mtp_depth not in (1, 2):
            raise HFImportError("VKOP_MTP_DEPTH must be 1 or 2")
        self.mtp_hidden_pre = os.environ.get("VKOP_MTP_HIDDEN", "post") == "pre"
        self.mtp_cat_he = os.environ.get("VKOP_MTP_CAT", "eh") == "he"

    def forward(self, inputs_embeds, position_ids, attention_bias, *states):
        d = self.d
        depth2 = self.mtp is not None and self.mtp_depth == 2
        if depth2:
            cos, sin, cos2, sin2 = self.mrope(inputs_embeds, position_ids,
                                              also_next=True)
        else:
            cos, sin = self.mrope(inputs_embeds, position_ids)
        nf, nl = len(d.full_layers), len(d.lin_layers)
        past_kvs = states[:nf]
        conv_states = states[nf:nf + nl]
        rec_states = states[nf + nl:nf + 2 * nl]
        if self.mtp is not None:
            mtp_past, mtp_ids = states[nf + 2 * nl:nf + 2 * nl + 2]

        h = inputs_embeds
        presents, conv_outs, rec_outs = [], [], []
        fi = li = 0
        for idx, layer in enumerate(self.layers):
            residual = h
            h = layer.input_layernorm(h)
            if d.layer_types[idx] == "full_attention":
                a, pk = full_attention_forward(
                    layer, h, cos, sin, attention_bias, past_kvs[fi], d)
                fi += 1
                presents.append(pk)
            else:
                a, cs, rs = linear_attention_forward(
                    layer, h, conv_states[li], rec_states[li], d, self._la,
                    self._conv)
                li += 1
                conv_outs.append(cs)
                rec_outs.append(rs)
            h = residual + a

            residual = h
            h = layer.post_attention_layernorm(h)
            mlp = layer.mlp
            h = mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))
            h = residual + h

        hn = self.norm(h)
        logits = self.lm_head(hn)
        if self.mtp is None:
            return (logits, *presents, *conv_outs, *rec_outs)

        m = self.mtp
        e = ArgmaxEmbed.apply(logits, mtp_ids, self.embed_tokens.weight)
        e = m.pre_fc_norm_embedding(e)
        hh = m.pre_fc_norm_hidden(h if self.mtp_hidden_pre else hn)
        x = m.fc(torch.cat([hh, e] if self.mtp_cat_he else [e, hh], dim=-1))
        layer = m.layers[0]
        residual = x
        x = layer.input_layernorm(x)
        a, mtp_present = full_attention_forward(
            layer, x, cos, sin, attention_bias, mtp_past, d)
        x = residual + a
        residual = x
        x = layer.post_attention_layernorm(x)
        mlp = layer.mlp
        x = mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))
        x = residual + x

        def head(xn):
            if self.mtp_vocab is not None:
                return F.linear(xn, self.mtp_head_weight)
            return self.lm_head(xn)

        xn = m.norm(x)
        mtp_logits = head(xn)
        _, mtp_next = torch.topk(mtp_logits, 1, dim=-1)
        if not depth2:
            return (logits, *presents, *conv_outs, *rec_outs, mtp_present,
                    mtp_next)

        # Second pass: the token is the first pass's own argmax (an index into
        # the subset when there is one; the subset rows ARE its embeddings,
        # the head being tied).
        table = (self.mtp_head_weight if self.mtp_vocab is not None
                 else self.embed_tokens.weight)
        e2 = m.pre_fc_norm_embedding(ArgmaxEmbed.apply(mtp_logits, mtp_ids,
                                                       table))
        x2 = m.fc(torch.cat([e2, m.pre_fc_norm_hidden(xn)], dim=-1))
        residual = x2
        x2 = layer.input_layernorm(x2)
        x2 = residual + mtp_next_attention(layer, x2, cos2, sin2,
                                           attention_bias, mtp_present, d)
        residual = x2
        x2 = layer.post_attention_layernorm(x2)
        x2 = residual + mlp.down_proj(mlp.act_fn(mlp.gate_proj(x2)) *
                                      mlp.up_proj(x2))
        _, mtp2_next = torch.topk(head(m.norm(x2)), 1, dim=-1)
        return (logits, *presents, *conv_outs, *rec_outs, mtp_present,
                mtp_next, mtp2_next)


QKV = ("q_proj", "k_proj", "v_proj")
IN_PROJ = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")


def fused_stacks(d, prefix: str) -> dict:
    """GraphSpec.stacks for every layer's fused projection."""
    out = {}
    for idx in range(d.nlayers):
        full = d.layer_types[idx] == "full_attention"
        mod = "self_attn" if full else "linear_attn"
        out.update(common.fused_stacks(
            f"layers.{idx}.{mod}", f"{prefix}layers.{idx}.{mod}",
            QKV if full else IN_PROJ, "qkv" if full else "in_proj", False))
    return out


def make_wrapper(model, mtp: bool = False) -> Qwen3_5LM:
    return Qwen3_5LM(model, mtp=mtp).eval()


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def llm_io(d: Dims, dtype=torch.float16, *, seq: int = 16, device="cpu",
           mtp: bool = False, mtp_sub: bool = False, mtp_depth: int = 1):
    """(inputs, input_names, output_names, dynamic_axes).

    Every dummy goes on the model's own device: under meta a single CPU tensor
    breaks the trace ("Tensor on device cpu is not on the expected device
    meta")."""
    dev = torch.device(device)
    B, S = 1, seq
    if dev.type == "meta":
        inputs_embeds = torch.empty(B, S, d.hidden, dtype=dtype, device=dev)
    else:
        inputs_embeds = torch.randn(B, S, d.hidden, dtype=dtype, device=dev)
    pos = torch.arange(S, dtype=torch.long, device=dev).view(
        1, 1, -1).expand(3, B, -1)
    causal = torch.triu(torch.full((S, S), torch.finfo(dtype).min,
                                   dtype=dtype, device=dev), diagonal=1)
    attention_bias = causal.unsqueeze(0).unsqueeze(0)
    past_kvs = tuple(torch.zeros(B, 2, d.num_kv, 0, d.head_dim, dtype=dtype,
                                 device=dev) for _ in d.full_layers)
    conv_states = tuple(torch.zeros(B, d.conv_dim, d.conv_k - 1,
                                    dtype=torch.float32, device=dev)
                        for _ in d.lin_layers)
    rec_states = tuple(torch.zeros(B, d.lin_heads_v, d.lin_dk, d.lin_dv,
                                   dtype=torch.float32, device=dev)
                       for _ in d.lin_layers)
    inputs = (inputs_embeds, pos, attention_bias,
              *past_kvs, *conv_states, *rec_states)
    if mtp:
        mtp_past = torch.zeros(B, 2, d.num_kv, 0, d.head_dim, dtype=dtype,
                               device=dev)
        mtp_ids = torch.full((B, S), -1, dtype=torch.long, device=dev)
        inputs = inputs + (mtp_past, mtp_ids)
    input_names = (["inputs_embeds", "position_ids", "attention_bias"]
                   + [f"past_key_values_{i}" for i in d.full_layers]
                   + [f"conv_state_{i}" for i in d.lin_layers]
                   + [f"recurrent_state_{i}" for i in d.lin_layers])
    output_names = (["logits"]
                    + [f"present_key_values_{i}" for i in d.full_layers]
                    + [f"conv_state_out_{i}" for i in d.lin_layers]
                    + [f"recurrent_state_out_{i}" for i in d.lin_layers])
    if mtp:
        k = d.mtp_kv_layer
        input_names += [f"past_key_values_{k}", "mtp_ids"]
        sfx = "_sub" if mtp_sub else ""
        output_names += [f"present_key_values_{k}", "mtp_next" + sfx]
        if mtp_depth == 2:
            output_names.append("mtp2_next" + sfx)
    dynamic_axes = {
        "inputs_embeds": {0: "batch", 1: "seq"},
        "position_ids": {1: "batch", 2: "seq"},
        "attention_bias": {0: "batch", 2: "q_len", 3: "kv_len"},
        "logits": {0: "batch", 1: "seq"},
    }
    for i in d.full_layers + ((d.mtp_kv_layer,) if mtp else ()):
        dynamic_axes[f"past_key_values_{i}"] = {0: "batch", 3: "kv_len"}
        dynamic_axes[f"present_key_values_{i}"] = {0: "batch", 3: "kv_len"}
    if mtp:
        dynamic_axes["mtp_ids"] = {0: "batch", 1: "seq"}
        for n in output_names[-(mtp_depth):]:
            dynamic_axes[n] = {0: "batch", 1: "seq"}
    return inputs, input_names, output_names, dynamic_axes


# ---------------------------------------------------------------------------
# custom-op output declarations
# ---------------------------------------------------------------------------

def annotate_custom_ops(m, d: Dims) -> int:
    """Declare value_info for the Conv1d / LinearAttention outputs, in place.

    The legacy exporter infers no shape for a custom node, so its outputs are
    in neither value_info nor the graph outputs; onnx2vkop then sees
    `shape: []` and the dtype propagation, shape inference and fp16 domain
    decisions all miss (measured: Conv1d's input judged fp16, runtime said
    "fp32-only"). The shapes are written from each op's semantics. Returns
    how many entries were added.
    """
    from onnx import TensorProto, helper

    def _vi(name, dtype, dims):
        return helper.make_tensor_value_info(name, dtype, dims)

    g = m.graph
    have = {v.name for v in list(g.value_info) + list(g.input)
            + list(g.output)}
    added = 0
    for n in g.node:
        if n.op_type == "Conv1d":
            # out [C, S] and state_out [C, K-1]; C and S are the input's.
            x_name = n.input[0]
            x_vi = next((v for v in list(g.value_info) + list(g.input)
                         if v.name == x_name), None)
            c_dim = x_vi.type.tensor_type.shape.dim[0] if x_vi else None
            c = (c_dim.dim_value if (c_dim and c_dim.HasField("dim_value"))
                 else None)
            # out0 follows x's dtype; out1, the conv state, is fp32 in every
            # build (conv1d.comp carries it across rounds). Declaring both
            # FLOAT broke the 27B: x is fp16, the op built the fp32 shader and
            # read halves as floats (output max 1.47e10 instead of ~±40).
            x_dtype = (x_vi.type.tensor_type.elem_type if x_vi else
                       TensorProto.FLOAT)
            g.value_info.append(_vi(n.output[0], x_dtype,
                                    [c if c else "C", "seq"]))
            added += 1
            if n.output[1] not in have:
                g.value_info.append(_vi(n.output[1], TensorProto.FLOAT,
                                        [c if c else "C", d.conv_k - 1]))
                added += 1
        elif n.op_type == "ArgmaxEmbed":
            # out [B, q, H] fp16, the embedding table's dtype.
            if n.output[0] not in have:
                g.value_info.append(_vi(n.output[0], TensorProto.FLOAT16,
                                        ["batch", "seq", d.hidden]))
                added += 1
        elif n.op_type == "TopK" and any(o.name == n.output[1]
                                         for o in g.output):
            # The MTP head's top-1: vkop's TopK writes int32 indices only
            # (ops/Topk.hpp); the graph output must say so or the loader
            # pre-binds int64 (hf_builders/qwen2_moe.py does the same).
            for o in g.output:
                if o.name == n.output[1]:
                    o.type.tensor_type.elem_type = TensorProto.INT32
        elif n.op_type == "LinearAttention":
            # out [Hv, S, Dv] and state_out [Hv, Dk, Dv]
            for out, dims in ((n.output[0], [d.lin_heads_v, "seq", d.lin_dv]),
                              (n.output[1], [d.lin_heads_v, d.lin_dk,
                                             d.lin_dv])):
                if out in have:
                    continue
                g.value_info.append(_vi(out, TensorProto.FLOAT, dims))
                added += 1
    return added


# ---------------------------------------------------------------------------
# self-check (real weights only)
# ---------------------------------------------------------------------------

def self_check(model, wrapper, inputs, tol: float = 0.05) -> float:
    """Wrapper logits against HF's own text model on the same inputs.

    Both sides read the same (folded) weights -- HF's norms were re-pointed
    at the folded forward, so any op-order error shows in the logits."""
    text_model = getattr(model.model, "language_model", model.model)
    emb, pos = inputs[0], inputs[1]
    with torch.no_grad():
        ref = text_model(inputs_embeds=emb, position_ids=pos, use_cache=False)
        ref_logits = model.lm_head(ref.last_hidden_state)
        got = wrapper(*inputs)[0]
    diff = (got.float() - ref_logits.float()).abs()
    print(f"[self-check] logits maxdiff={diff.max().item():.6g} "
          f"mean={diff.mean().item():.6g}")
    if diff.max().item() >= tol:
        raise HFImportError("wrapper diverges from HF")
    return diff.max().item()


# ---------------------------------------------------------------------------
# --hf-checkpoint entry
# ---------------------------------------------------------------------------

def _gather_head_rows(index, prefix, ids):
    """The lm_head rows `ids` as an fp16 [len(ids), H] array, read from the
    checkpoint in row chunks (never the whole table at once). A tied head
    reads the embedding."""
    import numpy as np
    from safetensors import safe_open
    name = common.tied_head_alias(index, prefix).get("lm_head.weight",
                                                    "lm_head.weight")
    if name not in index:
        name = next((k for k in index.entries
                     if k.endswith("lm_head.weight")), name)
    entry = index.get(name)
    want = np.asarray(ids, dtype=np.int64)
    out = None
    with safe_open(entry["shard"], "pt") as f:
        sl = f.get_slice(name)
        rows, H = sl.get_shape()
        out = np.empty((len(ids), H), dtype=np.float16)
        chunk = 16384
        for s0 in range(0, rows, chunk):
            sel = np.nonzero((want >= s0) & (want < s0 + chunk))[0]
            if sel.size == 0:
                continue
            block = sl[s0:min(rows, s0 + chunk)].to(torch.float16).numpy()
            out[sel] = block[want[sel] - s0]
    return out


def build(config, dtype, index) -> GraphSpec:
    from transformers import AutoModelForCausalLM
    if dtype != torch.float16:
        # The graph's contract is fp16 activations with fp32 states; an fp32
        # trace would Cast every fp16 input (measured 75 Casts vs 43) and the
        # Attention boundary then rejects the bias dtype.
        common.warn("qwen3_5 traces at fp16 regardless of --hf-trace-dtype")
        dtype = torch.float16
    # `export_graph_onnx` hands the FULL checkpoint config (`Qwen3_5Config`,
    # with a nested text_config + vision_config). AutoModelForCausalLM maps
    # that to Qwen3_5ForCausalLM, whose __init__ passes the config straight to
    # Qwen3_5TextModel -- which reads config.vocab_size/hidden_size, absent on
    # the full config (transformers 5.3.0). The TEXT sub-config is the right
    # argument; the wrapper already resolves model.model.language_model /
    # model.model for either the conditional-generation or the text-only class
    # (Qwen3_5LM.__init__ getattr fallback). A bare text config has no
    # `text_config`, so it falls through to itself.
    model_cfg = getattr(config, "text_config", config)
    with torch.device("meta"):
        # dtype is REQUIRED: from_config defaults to fp32 (see above).
        try:
            model = AutoModelForCausalLM.from_config(model_cfg, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_config(model_cfg,
                                                     torch_dtype=dtype)
    model.eval()
    import os
    mtp = os.environ.get("VKOP_MTP", "0") == "1"
    w = make_wrapper(model, mtp=mtp)
    d = w.d
    converted = buffers_to_params(w)
    if converted != ["mrope.M"]:
        raise HFImportError(f"unexpected buffers {converted}; only mrope.M "
                            f"has a known value")
    prefix = common.text_prefix(index)
    mtp_sub = mtp and w.mtp_vocab is not None
    inputs, ins, outs, dyn = llm_io(d, dtype, device="meta", mtp=mtp,
                                    mtp_sub=mtp_sub,
                                    mtp_depth=w.mtp_depth if mtp else 1)
    constants = {"mrope.M": w.mrope.M_value.numpy()}
    if mtp_sub:
        constants["mtp_head_weight"] = _gather_head_rows(
            index, prefix, w.mtp_vocab)
    stacks = fused_stacks(d, prefix or "")
    if mtp:
        # The head lives at the checkpoint's top level (`mtp.*`), outside the
        # text prefix.
        stacks.update(common.fused_stacks(
            "mtp.layers.0.self_attn", "mtp.layers.0.self_attn", QKV, "qkv",
            False))
    return GraphSpec(
        wrapper=w, dummies=inputs, input_names=ins, output_names=outs,
        dynamic_axes=dyn, constants=constants,
        aliases=common.tied_head_alias(index, prefix), ckpt_prefix=prefix,
        stacks=stacks,
        addend=dict(w.folded),
        post_splice=lambda proto: annotate_custom_ops(proto, d),
        summary={"builder": "qwen3_5", "layers": d.nlayers,
                 "full": len(d.full_layers), "linear": len(d.lin_layers),
                 "heads": d.num_heads, "kv_heads": d.num_kv,
                 "head_dim": d.head_dim, "rotary_dim": d.rotary_dim,
                 "ckpt_prefix": prefix, "norm_addends": len(w.folded),
                 "mtp": mtp,
                 "mtp_vocab": len(w.mtp_vocab) if mtp_sub else 0,
                 "mtp_depth": w.mtp_depth if mtp else 0})
