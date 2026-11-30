"""Pieces every LLM builder shares, real-weight export and meta trace alike.

A builder module (llama.py, phi3.py, glm.py, ...) owns the architecture: a
`make_wrapper(model)` that turns an HF model into the module the graph is
traced from. That function must work on BOTH

  * a real model (`from_pretrained`), which the in-tree export scripts under
    llm/exporter/export/ feed to `torch.onnx.export` as before, and
  * a meta model (`from_config` under `torch.device("meta")`), which
    `onnx2vkop --hf-checkpoint` traces with no weight bytes and splices to the
    checkpoint's shards (hf_import.py).

One implementation, two drivers: the export script and the CLI cannot drift.

The only thing that needed changing to make one wrapper serve both is RoPE.
HF's rotary modules keep `inv_freq` as a non-persistent buffer computed in
`__init__` (so a meta build has no value for it), move it to the input's
device, and run under autocast -- none of which a meta trace survives.
`StaticRope` does the same arithmetic (`freqs = inv_freq x pos`,
`cat(freqs, freqs)`, cos/sin times `attention_scaling`) from an `inv_freq`
taken from the HF rotary module of the same config, built for real on CPU.
"""
from __future__ import annotations

import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hf_import import GraphSpec, HFImportError, buffers_to_params


# ---------------------------------------------------------------------------
# model construction
# ---------------------------------------------------------------------------

def text_config(config):
    return config.get_text_config() if hasattr(config, "get_text_config") \
        else config


def meta_model(model_cls, config, dtype):
    """`model_cls.from_config(config)` with no storage, in eager attention."""
    try:
        config._attn_implementation = "eager"
    except Exception:
        pass
    # Auto classes spell it from_config, concrete ones _from_config.
    make = getattr(model_cls, "from_config", None) or model_cls._from_config
    with torch.device("meta"):
        try:
            model = make(config, dtype=dtype)
        except TypeError:
            model = make(config, torch_dtype=dtype)
    return model.to(dtype).eval()


def is_meta(module) -> bool:
    for p in module.parameters():
        return p.device.type == "meta"
    return False


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

class StaticRope(nn.Module):
    """cos/sin from position_ids, the HF default-rotary arithmetic.

    `inv_freq` is a Parameter, not a buffer, so a meta build traces it as a
    named graph input that `GraphSpec.constants` fills (see `llm_spec`); on a
    real model it is an ordinary initializer. `value` keeps the real table
    either way.
    """

    def __init__(self, inv_freq: torch.Tensor, attention_scaling: float,
                 device=None):
        super().__init__()
        self.value = inv_freq.detach().float().cpu().clone()
        self.inv_freq = nn.Parameter(self.value.to(device or "cpu"),
                                     requires_grad=False)
        self.attention_scaling = float(attention_scaling)

    @classmethod
    def from_hf(cls, rotary: nn.Module, device=None) -> "StaticRope":
        """Take inv_freq/attention_scaling from an HF rotary module.

        A meta one has no value, so its class is instantiated again on CPU
        from the same config -- cheap, and it applies the config's rope type
        (llama3, yarn, longrope's short factor, ...) exactly as HF does.
        """
        inv = getattr(rotary, "inv_freq", None)
        if inv is None or inv.device.type == "meta":
            cfg = getattr(rotary, "config", None)
            if cfg is None:
                raise HFImportError(f"{type(rotary).__name__} keeps no config "
                                    f"to rebuild inv_freq from")
            with torch.device("cpu"):
                rotary = type(rotary)(config=cfg)
            inv = rotary.inv_freq
        scale = float(getattr(rotary, "attention_scaling", 1.0))
        if device is None:
            device = inv.device
        return cls(inv, scale, device=device)

    def hf_constants(self):
        return {"inv_freq": self.value.numpy()}

    def forward(self, position_ids, dtype):
        inv = self.inv_freq[None, :, None].float()
        inv = inv.expand(position_ids.shape[0], -1, 1)
        freqs = (inv @ position_ids[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype), sin.to(dtype)


def rope_for(model, rotary_path: str = "model.rotary_emb") -> StaticRope:
    obj = model
    for p in rotary_path.split("."):
        obj = getattr(obj, p)
    return StaticRope.from_hf(obj, device="meta" if is_meta(model) else None)


def refuse_dynamic_rope(cfg) -> str:
    params = (getattr(cfg, "rope_parameters", None)
              or getattr(cfg, "rope_scaling", None) or {})
    rtype = (params.get("rope_type") or params.get("type") or "default") \
        if isinstance(params, dict) else "default"
    if rtype == "dynamic":
        raise HFImportError(
            "dynamic-NTK RoPE recomputes inv_freq from the sequence length at "
            "run time; the static graph cannot carry that")
    return rtype


# ---------------------------------------------------------------------------
# the in-tree LLM I/O contract
# ---------------------------------------------------------------------------

def llm_io(nlayers: int, hidden: int, num_kv: int, head_dim: int, dtype,
           *, seq: int = 8, device="cpu", random: bool = True):
    """Dummies + names + dynamic axes of qwen3_export_onnx.py's contract.

      in : inputs_embeds (B,q,H), position_ids (B,q) int64,
           attention_bias (B,1,q,kv), past_key_values_i (B,2,nkv,kv,hd)
      out: logits (B,q,V), present_key_values_i (B,2,nkv,kv,hd)
    """
    B = 1
    if device == "meta":
        emb = torch.empty(B, seq, hidden, dtype=dtype, device="meta")
        pos = torch.empty(B, seq, dtype=torch.long, device="meta")
        bias = torch.empty(B, 1, seq, seq, dtype=dtype, device="meta")
        past = [torch.empty(B, 2, num_kv, 0, head_dim, dtype=dtype,
                            device="meta") for _ in range(nlayers)]
    else:
        emb = (torch.randn if random else torch.zeros)(B, seq, hidden,
                                                       dtype=dtype)
        pos = torch.arange(seq, dtype=torch.long).unsqueeze(0).expand(B, -1)
        causal = torch.triu(torch.full((seq, seq), torch.finfo(dtype).min,
                                       dtype=dtype), diagonal=1)
        bias = causal.unsqueeze(0).unsqueeze(0)
        past = [torch.zeros(B, 2, num_kv, 0, head_dim, dtype=dtype)
                for _ in range(nlayers)]
    dummies = (emb, pos, bias, *past)
    input_names = (["inputs_embeds", "position_ids", "attention_bias"]
                   + [f"past_key_values_{i}" for i in range(nlayers)])
    output_names = (["logits"]
                    + [f"present_key_values_{i}" for i in range(nlayers)])
    dyn = {"inputs_embeds": {0: "batch", 1: "seq"},
           "position_ids": {0: "batch", 1: "seq"},
           "attention_bias": {0: "batch", 2: "q_len", 3: "kv_len"},
           "logits": {0: "batch", 1: "seq"}}
    for i in range(nlayers):
        dyn[f"past_key_values_{i}"] = {0: "batch", 3: "kv_len"}
        dyn[f"present_key_values_{i}"] = {0: "batch", 3: "kv_len"}
    return dummies, input_names, output_names, dyn


# ---------------------------------------------------------------------------
# checkpoint naming
# ---------------------------------------------------------------------------

def text_prefix(index, tail: str = "layers.0.input_layernorm.weight"
                ) -> Optional[str]:
    """Checkpoint prefix of the text tower (`model.`, `model.language_model.`).

    Found from a first-layer tensor; a namesake under a vision tower or an MTP
    head is ignored, since those are what the prefix exists to exclude.
    """
    cands = [k[: -len(tail)] for k in index.entries if k.endswith(tail)]
    skip = ("visual", "vision", "mtp", "audio", "speech")
    cands = [c for c in cands if not any(s in c for s in skip)] or cands
    if not cands:
        return None
    for pref in ("model.language_model.", "model.", ""):
        if pref in cands:
            return pref
    return sorted(cands, key=len)[0]


def tied_head_alias(index, prefix: Optional[str]) -> Dict[str, str]:
    """`lm_head.weight` -> `<prefix>embed_tokens.weight` when the checkpoint
    ties them (stores only the embedding)."""
    if "lm_head.weight" in index.entries or any(
            k.endswith(".lm_head.weight") for k in index.entries):
        return {}
    tied = (prefix or "model.") + "embed_tokens.weight"
    if tied in index.entries:
        return {"lm_head.weight": tied}
    raise HFImportError(f"checkpoint has no lm_head.weight and no {tied} to "
                        f"tie it to")


def rope_constants(wrapper) -> Dict[str, np.ndarray]:
    """{state-dict name: value} for every computed table in `wrapper`.

    A module declares its computed parameters with `hf_constants()` ->
    {local parameter name: ndarray} (StaticRope's inv_freq, Qwen3-VL's mrope
    M): on meta they have no bytes and no checkpoint entry, so the splice
    writes them as inline initializers instead.
    """
    out = {}
    for name, mod in wrapper.named_modules():
        fn = getattr(mod, "hf_constants", None)
        if callable(fn):
            for local, value in fn().items():
                out[(name + "." if name else "") + local] = value
    return out


def llm_spec(wrapper, index, *, nlayers, hidden, num_kv, head_dim, dtype,
             summary=None, ckpt_prefix=None, aliases=None, constants=None,
             addend=None, post_splice=None) -> GraphSpec:
    """GraphSpec for a meta wrapper that speaks the `llm_io` contract."""
    converted = buffers_to_params(wrapper)
    if converted:
        raise HFImportError(f"unexpected buffer(s) {converted[:4]} in the "
                            f"wrapper; their values are unknown on meta")
    prefix = ckpt_prefix if ckpt_prefix is not None else text_prefix(index)
    al = dict(tied_head_alias(index, prefix))
    al.update(aliases or {})
    consts = rope_constants(wrapper)
    consts.update(constants or {})
    dummies, ins, outs, dyn = llm_io(nlayers, hidden, num_kv, head_dim,
                                     dtype, device="meta")
    s = dict(summary or {})
    s.update(ckpt_prefix=prefix, tied_lm_head="lm_head.weight" in al)
    return GraphSpec(wrapper=wrapper, dummies=dummies, input_names=ins,
                     output_names=outs, dynamic_axes=dyn, constants=consts,
                     aliases=al, ckpt_prefix=prefix, addend=dict(addend or {}),
                     post_splice=post_splice, summary=s)


def warn(msg: str) -> None:
    print(f"[hf] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# fused projections
# ---------------------------------------------------------------------------

def fuse_linears(module, names, fused: str) -> list:
    """Replace `module.<names>` (nn.Linear reading the same input) with one
    projection: `module.<fused>_weight` [sum(N_i), H] and, when they have
    biases, `module.<fused>_bias`. Returns the output split sizes, in order.

    Several small GEMVs over the same activation read far below DRAM
    bandwidth (Qwen1.5-MoE's three 8 MB q/k/v GEMVs ran at ~270 GB/s; fused,
    360 GB/s and decode 18.2 -> 15.5 ms/token), and each carries its own
    dispatch. The trace then has ONE MatMul (+ one bias Add) and a Split,
    which at decode is a zero-copy view. On --hf-checkpoint the fused tensors
    are declared as GraphSpec.stacks of the checkpoint's own tensors
    (`fused_stacks`), streamed -- and quantized -- without concatenating
    them; eagerly and on meta the concatenation below is the same rows.
    """
    import torch.nn as nn
    projs = [getattr(module, n) for n in names]
    widths = {int(p.weight.shape[1]) for p in projs}
    if len(widths) != 1:
        raise HFImportError(f"cannot fuse {names}: input widths {widths}")
    biases = [p.bias for p in projs]
    if any(b is None for b in biases) and not all(b is None for b in biases):
        raise HFImportError(f"{names} disagree on having a bias")
    with torch.no_grad():
        setattr(module, f"{fused}_weight", nn.Parameter(
            torch.cat([p.weight for p in projs], dim=0), requires_grad=False))
        setattr(module, f"{fused}_bias", None if biases[0] is None else
                nn.Parameter(torch.cat(biases, dim=0), requires_grad=False))
    # The originals stay: an exporter's self-check runs HF's own forward on
    # these same modules after make_wrapper. The trace reads only the fused
    # parameters, so the originals never reach the graph.
    splits = [int(p.weight.shape[0]) for p in projs]
    module.__dict__[f"{fused}_split"] = splits   # plain attribute, not state
    return splits


def fused_stacks(wrapper_path: str, ckpt_path: str, names, fused: str,
                 has_bias: bool) -> dict:
    """GraphSpec.stacks entries for one `fuse_linears` result.

    `wrapper_path` is the module's name inside the wrapper (e.g.
    "layers.3.self_attn"), `ckpt_path` the same module in the checkpoint
    (e.g. "model.layers.3.self_attn")."""
    out = {f"{wrapper_path}.{fused}_weight":
           [f"{ckpt_path}.{n}.weight" for n in names]}
    if has_bias:
        out[f"{wrapper_path}.{fused}_bias"] = [f"{ckpt_path}.{n}.bias"
                                               for n in names]
    return out


def fused_linear(module, fused: str, x):
    """Run a `fuse_linears` projection and split it back into its parts."""
    y = F.linear(x, getattr(module, f"{fused}_weight"),
                 getattr(module, f"{fused}_bias"))
    return y.split(module.__dict__[f"{fused}_split"], dim=-1)


# ---------------------------------------------------------------------------
# decoder pieces several builders trace op-for-op the same
# ---------------------------------------------------------------------------

def rotate_half(x):
    """HF's rotate_half: [x1 || x2] -> [-x2 || x1] (half-split RoPE)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(x, groups: int):
    """HF's repeat_kv: (B, nkv, L, hd) -> (B, nkv*groups, L, hd), head
    h = kv*groups + j. The converter fuses it into a GQA Attention node that
    reads the cache directly, so the repeat is never materialized."""
    if groups == 1:
        return x
    b, n, slen, d = x.shape
    return x[:, :, None].expand(b, n, groups, slen, d).reshape(
        b, n * groups, slen, d)


def attention_core(q, k, v, attention_bias, scaling: float, groups: int,
                   out_shape, *, shared_kv_shape: bool = False,
                   recast: bool = False):
    """softmax(q k^T * scaling + attention_bias) v with repeat_kv GQA;
    q (B, nq, q, hd), k/v (B, nkv, kv, hd) -> out_shape, i.e. (B, q, nq*hd).

    The form the converter's Attention fusion matches: fp32 softmax, cast
    back to q's dtype, additive bias read as given. The knobs only keep each
    builder's graph exactly what it traced before the helpers were shared:

      * `out_shape` is the caller's: where its B / q / width come from (the
        block input's shape, q's, a config int) is what the trace records.
        A callable is evaluated last, so size arithmetic on traced shapes
        (glm's nq * hd) lands after P @ V as it always did.
      * `shared_kv_shape`: expand v with k's shape (llama/glm) instead of
        reading v's own (HF repeat_kv: phi3, qwen2_moe, qwen3vl, qwen3_5) --
        one Shape chain per layer fewer.
      * `recast`: an extra `.to(q.dtype)` after P @ V (qwen3_5); it traces
        as a Cast even when the dtype already matches.
    """
    if shared_kv_shape and groups > 1:
        b, n, slen, d = k.shape
        k = k[:, :, None].expand(b, n, groups, slen, d).reshape(
            b, n * groups, slen, d)
        v = v[:, :, None].expand(b, n, groups, slen, d).reshape(
            b, n * groups, slen, d)
    else:
        k = repeat_kv(k, groups)
        v = repeat_kv(v, groups)
    w = torch.matmul(q, k.transpose(2, 3)) * scaling
    w = w + attention_bias
    w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(w, v)
    if recast:
        out = out.to(q.dtype)
    out = out.transpose(1, 2)
    return out.reshape(out_shape() if callable(out_shape) else out_shape)


def interleaved_mrope_table(inv_freq: torch.Tensor, s1: int, s2: int
                            ) -> torch.Tensor:
    """(3, half) selection for HF's interleaved MRoPE: column j takes
    inv_freq[j] from row h (j % 3 == 1, j < 3*s1), w (j % 3 == 2, j < 3*s2),
    else t -- a static table, so the whole HF chain is one matmul. Callers
    validate `mrope_section` themselves (their rules differ)."""
    inv = inv_freq.float().cpu()
    half = inv.shape[0]
    sel = torch.zeros(half, dtype=torch.long)
    for j in range(half):
        if j % 3 == 1 and j < 3 * s1:
            sel[j] = 1
        elif j % 3 == 2 and j < 3 * s2:
            sel[j] = 2
    M = torch.zeros(3, half, dtype=torch.float32)
    M[sel, torch.arange(half)] = inv
    return M


class KVDecoderLM(nn.Module):
    """The in-tree LLM loop around a builder's `block()`: RoPE once, every
    layer with its explicit past/present KV, final norm, lm_head. Subclasses
    set `layers`, `norm`, `lm_head`, `rope` and define `block`."""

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
