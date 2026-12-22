"""A GPTQ / AutoRound (auto_gptq packing) linear as a virtual fp16 weight.

A GPTQ checkpoint stores a Linear as three tensors instead of `X.weight`:

    X.qweight  int32 [K * bits / 32, N]   codes packed along K
    X.qzeros   int32 [K / group, N * bits / 32]   zero points packed along N
    X.scales   fp16  [K / group, N]

and dequantizes as  W[n, k] = scales[g, n] * (q[k, n] - z[g, n]),  g = k // group.
Both packings are one little-endian bitstream per 32 values: value j of a
32-value run occupies bits [j * bits, (j + 1) * bits) of `bits` consecutive
int32 words -- for bits 2/4/8 that is the familiar "32 / bits values per word",
and for bits 3 it is auto_gptq's 96-bit run (word 0 holds values 0..9 and the
low two bits of value 10, ...). auto_gptq's v1 format (what AutoRound's
"auto_round:auto_gptq" writes) stores `z - 1`; `checkpoint_format: gptq_v2`
stores z itself.

The converter's pipeline speaks float tensors, so this module makes the trio
look like one: `virtual_entries` adds an `X.weight` entry to a SafetensorsIndex
whose "shard" is a `vkop:gptq:<json>` string instead of a file, dtype F16,
shape [N, K] (a Linear weight). Every place that reads a source byte range
(weight_stream, quant_payload's band reader, stream_export._read_all) asks
`read_range` first, which dequantizes the requested rows. Anything that does not
would `open()` the string and fail, so a missed read site cannot silently read
garbage.

The dequantized values lie exactly on each (column, group)'s affine grid, so
`-q kq<bits>` recovers the checkpoint's codes from them (quant_payload's kq
encoder snaps to the grid); nothing about GPTQ has to survive past this module.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Dict, Optional

import numpy as np

PREFIX = "vkop:gptq:"


class GptqError(ValueError):
    pass


def is_virtual(path) -> bool:
    return isinstance(path, str) and path.startswith(PREFIX)


def quant_config(ckpt_dir: str) -> Optional[dict]:
    """The checkpoint's GPTQ-style quantization config, or None.

    Accepts quant_method gptq, or auto-round with an auto_gptq packing; anything
    else (awq, bnb, fp8, ...) is not this module's format and returns None so
    the caller keeps its own handling.
    """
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
    packing = str(qc.get("packing_format", "") or "").lower()
    if method == "gptq" or (method in ("auto-round", "auto_round", "intel/auto-round")
                            and "gptq" in packing):
        return qc
    return None


def virtual_entries(index, qc: dict) -> int:
    """Add a virtual `X.weight` for every `X.qweight` in `index`; return count.

    Refuses what the dequant below cannot express exactly: act-order
    (`desc_act` / a non-trivial g_idx) and an unsupported width. A group that
    is not a multiple of 32 still imports (as float); it is only the kq
    encoder (weight_stream._kq_layout_ok) that declines such a weight.
    """
    bits = int(qc.get("bits", 0))
    if bits not in (2, 3, 4, 8):
        raise GptqError(f"GPTQ bits={bits}: only 2/3/4/8 are packed this way")
    if qc.get("desc_act"):
        raise GptqError("GPTQ desc_act=true (act-order): the K groups are "
                        "permuted, which a contiguous group table cannot hold")
    v2 = str(qc.get("checkpoint_format", "")).lower() == "gptq_v2"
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
        n = int(qw["shape"][1])
        k = int(qw["shape"][0]) * 32 // bits
        ngroups = int(sc["shape"][0])
        if int(sc["shape"][1]) != n or k % ngroups:
            raise GptqError(f"{name}: scales {sc['shape']} do not tile "
                            f"[K={k}, N={n}]")
        group = k // ngroups
        gidx = base + ".g_idx"
        if gidx in index.entries:
            g = _read(index.entries[gidx], np.int32)
            if not np.array_equal(g, np.arange(k, dtype=np.int32) // group):
                raise GptqError(f"{name}: g_idx is not k // group (act-order)")
        desc = {
            "bits": bits, "k": k, "n": n, "group": group, "v2": v2,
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


def _read(e: dict, dtype) -> np.ndarray:
    with open(e["shard"], "rb") as f:
        f.seek(int(e["offset"]))
        raw = f.read(int(e["nbytes"]))
    if len(raw) != int(e["nbytes"]):
        raise GptqError(f"short read at {e['shard']}:{e['offset']}")
    return np.frombuffer(raw, dtype=dtype)


def _read_ref(ref, dtype) -> np.ndarray:
    path, off, nbytes, shape = ref
    arr = _read({"shard": path, "offset": off, "nbytes": nbytes}, dtype)
    return arr.reshape(shape)


def unpack_bitstream(words: np.ndarray, bits: int, axis: int) -> np.ndarray:
    """Codes from int32 words packed `32 / bits`-at-a-time along `axis` as one
    little-endian bitstream per 32 values; returns uint8, that axis * 32 / bits
    long."""
    w = np.moveaxis(words.view(np.uint32), axis, -1)
    lead = w.shape[:-1]
    nruns = w.shape[-1] // bits
    if nruns * bits != w.shape[-1]:
        raise GptqError(f"{w.shape[-1]} words do not hold whole {bits}-bit runs")
    w = w.reshape(*lead, nruns, bits).astype(np.uint64)
    out = np.empty((*lead, nruns, 32), dtype=np.uint8)
    mask = np.uint64((1 << bits) - 1)
    for j in range(32):
        p = j * bits
        wi, sh = p // 32, p % 32
        v = w[..., wi] >> np.uint64(sh)
        if sh + bits > 32:
            v = v | (w[..., wi + 1] << np.uint64(32 - sh))
        out[..., j] = (v & mask).astype(np.uint8)
    out = out.reshape(*lead, nruns * 32)
    return np.moveaxis(out, -1, axis)


def _is_awq(desc: dict) -> bool:
    return str(desc.get("format", "")).lower() == "awq"


def _awq_module():
    try:
        from . import awq_source
    except ImportError:  # flat-module layout
        import awq_source
    return awq_source


def unpack_codes(desc: dict) -> np.ndarray:
    """The raw uint8 codes [K, N] of a trio, from its qweight tensor."""
    if _is_awq(desc):
        return _awq_module().codes(desc)
    return unpack_bitstream(_read_ref(desc["qweight"], np.int32),
                            desc["bits"], 0)


def scales_zeros(desc: dict):
    """The checkpoint's group table as fp32 ([G, N] scales, [G, N] zeros), the
    zeros already in dequant convention (v1's stored + 1 applied)."""
    if _is_awq(desc):
        s, z = _awq_module().scale_zero(desc)
        return np.ascontiguousarray(s.T), np.ascontiguousarray(z.T)
    bits, k, n, group = desc["bits"], desc["k"], desc["n"], desc["group"]
    z = unpack_bitstream(_read_ref(desc["qzeros"], np.int32), bits, 1)   # [G, N]
    if z.shape[0] != k // group or z.shape[1] < n:
        raise GptqError(f"GPTQ qzeros {z.shape} vs K={k}/group {group} N={n}")
    z = z[:, :n].astype(np.float32)
    if not desc.get("v2"):
        z = z + 1.0
    sdt = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32}[
        desc["scales_dtype"]]
    s = _read_ref(desc["scales"], sdt)
    if desc["scales_dtype"] == "BF16":
        s = (s.astype(np.uint32) << 16).view(np.float32)
    return s.astype(np.float32), z


def gptq_scale_zero(desc: dict):
    """(scales [N, G], zeros [N, G]) fp32 -- the kq table rows of this weight,
    w[n, k] = scales[n, g] * (q - zeros[n, g]). Exact in fp16 for an F16
    scales tensor (zeros are small integers)."""
    s, z = scales_zeros(desc)
    return np.ascontiguousarray(s.T), np.ascontiguousarray(z.T)


def dequantize(desc: dict) -> np.ndarray:
    """The whole weight as fp32 [N, K] (a Linear weight)."""
    if _is_awq(desc):
        return _awq_module().dequantize(desc)
    bits, k, n, group = desc["bits"], desc["k"], desc["n"], desc["group"]
    q = unpack_bitstream(_read_ref(desc["qweight"], np.int32), bits, 0)  # [K, N]
    if q.shape != (k, n):
        raise GptqError(f"GPTQ qweight {q.shape} vs K={k} N={n}")
    s, z = scales_zeros(desc)                                             # [G, N]
    g = np.arange(k) // group
    w = (q.astype(np.float32) - z[g]) * s[g]                              # [K, N]
    return np.ascontiguousarray(w.T)


_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_CACHE_SLOTS = 2


def _fp16_weight(path: str) -> np.ndarray:
    """The virtual tensor's bytes as a flat fp16 array (cached, two slots: a
    gate/up pair interleaving band by band reads two weights alternately)."""
    hit = _CACHE.get(path)
    if hit is not None:
        _CACHE.move_to_end(path)
        return hit
    desc = json.loads(path[len(PREFIX):])
    arr = dequantize(desc).astype(np.float16).reshape(-1)
    _CACHE[path] = arr
    while len(_CACHE) > _CACHE_SLOTS:
        _CACHE.popitem(last=False)
    return arr


def read_range(path: str, offset: int, nbytes: int) -> bytes:
    """`nbytes` of the virtual fp16 [N, K] tensor starting at byte `offset`."""
    arr = _fp16_weight(path)
    raw = arr.view(np.uint8)
    if offset < 0 or offset + nbytes > raw.size:
        raise GptqError(f"virtual GPTQ read [{offset}, {offset + nbytes}) past "
                        f"its {raw.size} bytes")
    return raw[offset: offset + nbytes].tobytes()


def read_file_range(path: str, offset: int, nbytes: int) -> bytes:
    """Bytes [offset, offset + nbytes) of a real file or a virtual tensor."""
    if is_virtual(path):
        return read_range(path, offset, nbytes)
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(nbytes)


def summary(index) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for e in index.entries.values():
        if is_virtual(e["shard"]):
            out["virtual"] = out.get("virtual", 0) + 1
    return out


class _VirtualFile:
    """A read-only file object over a virtual tensor (seek/read/tell)."""

    def __init__(self, path: str):
        self._path = path
        self._size = _fp16_weight(path).nbytes
        self._pos = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self._size}[whence]
        self._pos = base + int(offset)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, n: int = -1) -> bytes:
        end = self._size if n is None or n < 0 else min(self._size, self._pos + n)
        if end <= self._pos:
            return b""
        data = read_range(self._path, self._pos, end - self._pos)
        self._pos = end
        return data

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def open_source(path: str, mode: str = "rb"):
    """`open(path, "rb")`, or a file object over a virtual GPTQ tensor."""
    if is_virtual(path):
        return _VirtualFile(path)
    return open(path, mode)
