"""Annotate H3 self-attention with its fp8 (E4M3) quantization contract.

The runtime's fp8 attention route (`ops/Attention.hpp` `try_cuda_h3f8` /
`core/CudaBridge.cpp` `attn_h3f8_fallback`) is a NON-GENERIC arm: it exists
only for the H3 bf16 self-attention chain (`h3_self_attention=1`: batch 1, MHA,
cache-less, mask-free, head_dim 128, seq_major [1,S,H,D]) and is selected
ONLY when this pass writes the `attn_quant` attribute. That keeps the decision
in the quantization model (the converter CLI), not in the op's shape heuristics.

Semantics of the contract (see kernels/attn_flash_h3f8.cu for the arithmetic):
  * Q and K are quantized to E4M3 with one absmax/448 scale per (token row,
    head) inside the kernel's pre-pass; the score is `(q~ . k~) * sq * sk` so
    the two row scales multiply the finished dot product.
  * V is quantized to E4M3 with one scale per (head, 64-token tile) and
    transposed by the pre-pass (8-bit fragments cannot use ldmatrix.trans).
  * P (softmax weights) is E4M3 on a fixed x448 grid after an online running
    max: `Pq = e4m3(exp2(x - m) * 448)`.
  * `attn_rot="wht128"` (optional, `--attn-rot wht128`) applies a normalized
    128-point Walsh-Hadamard rotation to every Q/K row before quantizing; H is
    orthogonal so the score is unchanged, and it spreads the RoPE-channel
    outliers of the last H3 blocks over all 128 dims.

Gates are fail-closed: with `--attn-quant fp8row448` set, EVERY Attention node
in the graph must be an eligible H3 self-attention, and at least one must
exist; otherwise conversion raises instead of emitting an artifact whose op
would silently run a different route than the user asked for.
"""

# The only quantization contract the runtime implements for this arm.
ATTN_QUANT_FP8ROW448 = "fp8row448"
# Optional Q/K rotation contract.
ATTN_ROT_WHT128 = "wht128"

# Attributes on the Attention node that make it ineligible for this arm.
_INELIGIBLE_NONZERO_ATTRS = ("has_cache", "causal", "mask_causal", "y_flat",
                             "v_component", "v_combined")


def _as_int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def apply(dag_model, quant: str, rot: str = "") -> int:
    """Write `attn_quant` (and optional `attn_rot`) onto every Attention node.

    Returns the number of annotated nodes. Raises ValueError on any node that
    does not satisfy the H3 self-attention contract, or when no Attention node
    exists (a scheme that asked for attention quantization matched nothing).
    """
    if quant not in (ATTN_QUANT_FP8ROW448,):
        raise ValueError(
            f"--attn-quant {quant!r}: expected {ATTN_QUANT_FP8ROW448}")
    if rot not in ("", ATTN_ROT_WHT128):
        raise ValueError(f"--attn-rot {rot!r}: expected {ATTN_ROT_WHT128}")

    atts = [n for n in dag_model.nodes.values() if n.op_type == "Attention"]
    if not atts:
        raise ValueError(
            f"--attn-quant {quant}: the graph has no Attention node to "
            f"annotate; the flag is for H3 self-attention models")
    count = 0
    for node in atts:
        attrs = node.attributes or {}
        if not _as_int(attrs.get("h3_self_attention")):
            raise ValueError(
                f"--attn-quant {quant}: node {node.name!r} is not an H3 "
                f"self-attention (h3_self_attention unset); this contract is "
                f"for H3 DiT bodies only")
        bad = [a for a in _INELIGIBLE_NONZERO_ATTRS if _as_int(attrs.get(a))]
        if bad:
            raise ValueError(
                f"--attn-quant {quant}: node {node.name!r} carries "
                f"{', '.join(bad)}; the fp8 arm requires a cache-less, "
                f"mask-free, causal-free, plain-V self-attention")
        # seq_major=1 means all four operands are [B,S,H,D] (the legacy
        # "all" bit mask); the arm addresses that layout only.
        sm = _as_int(attrs.get("seq_major"))
        if sm not in (1, 15):
            raise ValueError(
                f"--attn-quant {quant}: node {node.name!r} has seq_major="
                f"{sm}; the fp8 arm needs the [B,S,H,D] seq-major form")
        node.attributes = dict(attrs)
        node.attributes["attn_quant"] = quant
        if rot:
            node.attributes["attn_rot"] = rot
        count += 1
    print(f"[attn-quant] annotated {count} H3 self-attention node(s) with "
          f"attn_quant={quant}" + (f", attn_rot={rot}" if rot else ""))
    return count
