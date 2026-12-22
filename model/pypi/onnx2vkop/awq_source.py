"""An AWQ (gemm) linear as a virtual fp16 weight.

An AWQ checkpoint stores a Linear as three tensors instead of `X.weight`:

    X.qweight  int32 [K, N / 8]      codes packed along N, 8 nibbles per word
    X.qzeros   int32 [K / group, N / 8]   zero points packed the same way
    X.scales   fp16  [K / group, N]

and dequantizes as  W[n, k] = scales[g, n] * (q[k, n] - z[g, n]),  g = k // group.
Unlike GPTQ, the nibble order inside a word is vLLM's AWQ permutation
`AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]` (nibble `i` of a word is logical column
`AWQ_ORDER[i]`), and the zeros are stored directly (no `z - 1`).

The converter's pipeline speaks float tensors, so this module makes the trio
look like one, exactly like gptq_source: `virtual_entries` adds an `X.weight`
entry to a SafetensorsIndex whose "shard" is a `vkop:gptq:<json>` string (same
PREFIX; the JSON carries `"format": "awq"` so gptq_source's readers dispatch
here) instead of a file, dtype F16, shape [N, K]. Every place that reads a
source byte range asks gptq_source first, which dispatches AWQ descriptors to
`dequantize` below.

The dequantized values lie exactly on each (column, group)'s affine grid, so
`-q kq<bits>` recovers the checkpoint's codes from them (the table comes from
`scale_zero` and the codes from `unpack_nibbles(qweight)`), and nothing about
AWQ has to survive past the kq payload.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

try:
    from .gptq_source import PREFIX, GptqError, _read_ref
except ImportError:  # flat-module layout
    from gptq_source import PREFIX, GptqError, _read_ref

#: nibble i of a word holds logical column AWQ_ORDER[i]
AWQ_ORDER = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.int64)


def is_awq_desc(desc: dict) -> bool:
    return str(desc.get("format", "")).lower() == "awq"


def quant_config(ckpt_dir: str) -> Optional[dict]:
    """The checkpoint's AWQ quantization config, or None.

    Accepts quant_method awq only; anything else returns None so the caller
    keeps its own handling (gptq_source handles GPTQ)."""
    qc = None
    cfg_path = os.path.join(ckpt_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            qc = json.load(f).get("quantization_config")
    if qc is None:
        qpath = os.path.join(ckpt_dir, "quantization_config.json")
        if os.path.exists(qpath):
            with open(qpath) as f:
                qc = json.load(f)
    if not qc:
        return None
    method = str(qc.get("quant_method", "")).lower()
    if method == "awq":
        return qc
    return None


def unpack_nibbles(words: np.ndarray) -> np.ndarray:
    """AWQ-packed int32 words [R, W] -> uint8 [R, W * 8], logical column order
    (nibble i -> column AWQ_ORDER[i])."""
    w = np.asarray(words).view(np.uint32)
    nib = np.stack([(w >> np.uint32(4 * i)) & np.uint32(0xF)
                    for i in range(8)], axis=-1)
    return nib[..., AWQ_ORDER].reshape(w.shape[0], w.shape[1] * 8).astype(
        np.uint8)


def virtual_entries(index, qc: dict) -> int:
    """Add a virtual `X.weight` for every `X.qweight` in `index`; return count.

    Refuses what the dequant below cannot express: AWQ is 4-bit only here, and
    must carry zero points (`zero_point` true) and `group_size` groups."""
    bits = int(qc.get("bits", 0))
    if bits != 4:
        raise GptqError(f"AWQ bits={bits}: only 4-bit is packed this way")
    if not qc.get("zero_point", True):
        raise GptqError("AWQ zero_point=false: the packing has no zero points")
    added = 0
    for name in list(index.entries):
        if not name.endswith(".qweight"):
            continue
        base = name[: -len(".qweight")]
        wname = base + ".weight"
        if wname in index.entries:
            continue
        need = {s: base + "." + s for s in ("qzeros", "scales")}
        for s, key in need.items():
            if key not in index.entries:
                raise GptqError(f"{name}: no {key} beside it")
        qw, qz, sc = (index.entries[name], index.entries[need["qzeros"]],
                      index.entries[need["scales"]])
        if qw["dtype"] != "I32" or qz["dtype"] != "I32":
            raise GptqError(f"{name}: qweight/qzeros must be I32")
        k = int(qw["shape"][0])
        n = int(sc["shape"][1])
        if int(qw["shape"][1]) * 8 != n:
            raise GptqError(f"{name}: qweight {qw['shape']} does not hold "
                            f"N={n} columns")
        ngroups = int(sc["shape"][0])
        if k % ngroups:
            raise GptqError(f"{name}: scales {sc['shape']} do not tile "
                            f"[K={k}, N={n}]")
        if int(qz["shape"][0]) != ngroups or int(qz["shape"][1]) * 8 < n:
            raise GptqError(f"{name}: qzeros {qz['shape']} do not tile "
                            f"[K/group={ngroups}, N={n}]")
        group = k // ngroups
        desc = {
            "bits": bits, "k": k, "n": n, "group": group,
            "format": "awq",
            "qweight": _ref(qw), "qzeros": _ref(qz), "scales": _ref(sc),
            "scales_dtype": sc["dtype"],
        }
        index.entries[wname] = {
            "shard": PREFIX + json.dumps(desc, sort_keys=True),
            "offset": 0,
            "nbytes": n * k * 2,
            "dtype": "F16",
            "shape": [n, k],
        }
        added += 1
    return added


def _ref(e: dict) -> list:
    return [e["shard"], int(e["offset"]), int(e["nbytes"]),
            [int(d) for d in e["shape"]]]


def scale_zero(desc: dict):
    """(scales [N, G], zeros [N, G]) fp32 -- the kq table rows of this weight,
    w[n, k] = scales[n, g] * (q - zeros[n, g])."""
    k, n, group = desc["k"], desc["n"], desc["group"]
    z = unpack_nibbles(_read_ref(desc["qzeros"], np.int32))
    ng = k // group
    if z.shape[0] != ng or z.shape[1] < n:
        raise GptqError(f"AWQ qzeros {z.shape} vs K={k}/group {group} N={n}")
    z = z[:, :n].astype(np.float32)
    sdt = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32}[
        desc["scales_dtype"]]
    s = _read_ref(desc["scales"], sdt)
    if desc["scales_dtype"] == "BF16":
        s = (s.astype(np.uint32) << 16).view(np.float32)
    s = s.astype(np.float32)
    if s.shape != (ng, n):
        raise GptqError(f"AWQ scales {s.shape} vs K/group={ng} N={n}")
    return np.ascontiguousarray(s.T), np.ascontiguousarray(z.T)


def codes(desc: dict) -> np.ndarray:
    """The raw uint8 codes [K, N] (qweight unpacked in AWQ order)."""
    bits, k, n = desc["bits"], desc["k"], desc["n"]
    q = unpack_nibbles(_read_ref(desc["qweight"], np.int32))
    if q.shape != (k, n):
        raise GptqError(f"AWQ qweight {q.shape} vs K={k} N={n}")
    if bits != 4:
        raise GptqError(f"AWQ bits={bits}: only 4-bit")
    return q


def dequantize(desc: dict) -> np.ndarray:
    """The whole weight as fp32 [N, K] (a Linear weight)."""
    k, group = desc["k"], desc["group"]
    q = codes(desc)                                                       # [K, N]
    s, z = scale_zero(desc)                                              # [N, G]
    g = np.arange(k) // group
    w = (q.astype(np.float32).T - z[:, g]) * s[:, g]                     # [N, K]
    return np.ascontiguousarray(w)
