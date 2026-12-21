"""The one home for a weight format's FACTS and its pure arithmetic.

A weight format is a handful of facts -- how many bits per value, what the
scale spans, what the payload's element type is -- plus the elementwise math
that turns floats into codes. Both are needed by every side of the converter:

  * the graph passes in `optimizer.Quantizer` (in-memory weights),
  * the streamed writer (`quant_payload` / `weight_stream`), which must produce
    the SAME bytes without the matrix ever being in memory,
  * the deferred row's extent rule and dtype table (`dag`),
  * the CLI's scheme table and its validation (`converter`, `cli`).

Before this module each of them spelled the facts out again: the kq bit width
existed as five separate literals, nvfp4's fixed 16 as four, and the nibble
packing twice. Those are not cosmetic copies -- `dag._init_byte_len` derives a
payload's length from the bit width, so a divergence there produces a file
whose side table and bytes disagree, which the runtime reads silently wrong.

So: nothing here touches a graph, an `args`, or a file. Every function takes
values and returns values, and the only imports are numpy's. That is what lets
the streamed writer use it without dragging in `optimizer` (which imports
`onnxoptimizer` and the whole pass pipeline).
"""
from __future__ import annotations

import os

import numpy as np

# ---------------------------------------------------------------------------
# Format facts
# ---------------------------------------------------------------------------

#: The `-q` spellings and how many bits one value costs in the payload. This is
#: the table every extent/offset computation ends up at. `awq` is absent on
#: purpose: it is a real-valued rescale whose GRID names the actual format, and
#: the grid's width is what a payload is measured in.
BITS = {
    "int8": 8,
    "fp8e4m3": 8,
    "fp8e5m2": 8,
    "int4": 4,
    "nf4": 4,
    "nvfp4": 4,
    "kq2": 2,
    "kq3": 3,
    "kq4": 4,
}

#: The grouped 4-bit formats: two codes per byte, a [K/group, N] scale table,
#: and a [K, N]-only payload layout.
FOUR_BIT = ("int4", "nf4", "nvfp4")

#: K-major affine low-bit codes. Their payload has no ONNX element type at all,
#: so a deferred row names it by one of the vkop-private codes below.
KQ = ("kq2", "kq3", "kq4")

#: One scale per output column (or per output channel for a Conv weight).
CHANNEL = ("int8", "fp8e4m3", "fp8e5m2")

#: One scale per run of `group_size` values along K.
GROUP = FOUR_BIT + KQ

#: vkop-private deferred-row codes for the kq payloads (never an ONNX tensor's
#: type). dag's dtype table and byte-length rule are the only readers.
KQ_DATA_TYPES = {"kq2": 1002, "kq3": 1003, "kq4": 1004}

#: The code -> dtype-name direction, which is what dag's element-type table is
#: written in (a deferred row's data_type is the code).
KQ_DTYPE_NAMES = {code: fmt for fmt, code in KQ_DATA_TYPES.items()}

#: code -> bits per value, for the extent rule that turns an element count into
#: a payload length.
KQ_BITS = {code: BITS[fmt] for fmt, code in KQ_DATA_TYPES.items()}

#: name -> width, for the parts that carry the `-q` spelling rather than the code.
KQ_BITS_BY_NAME = {fmt: BITS[fmt] for fmt in KQ}

#: A kq codec writes one (scale, zero) pair per group and packs it in 32-value
#: units, so the group must be a multiple of this and a K block never straddles
#: a group.
KQ_GROUP_ALIGN = 32

#: nvfp4's block is part of what the format IS (e2m1.on defines it): 16
#: contiguous values of K share one fp8 E4M3 scale byte.
NVFP4_BLOCK = 16

#: The group size a group-quantized format defaults to (`--group-size`).
DEFAULT_GROUP = 64


def granularity(fmt: str) -> str:
    """What a format's scale spans: "tensor", "channel" or "group"."""
    if fmt in CHANNEL:
        return "channel"
    if fmt in GROUP:
        return "group"
    return "tensor"


def fixed_group(fmt: str):
    """The group a format pins regardless of `--group-size`, or None."""
    return NVFP4_BLOCK if fmt == "nvfp4" else None


def effective_group(fmt: str, group_size: int) -> int:
    """The group a payload in `fmt` will actually be written with."""
    fixed = fixed_group(fmt)
    if fixed is not None:
        return fixed
    return group_size if granularity(fmt) == "group" else 0


def check_group(fmt: str, group_size: int) -> None:
    """Raise ValueError if `group_size` cannot describe a `fmt` payload.

    Called from the scheme validator and from the streamed gate, so a bad group
    is rejected at argument resolution instead of at the payload writer (or,
    worse, silently accepted by a rule that only checked one of the two).
    """
    if granularity(fmt) != "group":
        return
    if group_size <= 0:
        raise ValueError(
            f"a group-quantized {fmt} weight needs a positive group_size, got "
            f"{group_size}")
    fixed = fixed_group(fmt)
    if fixed is not None and group_size != fixed:
        raise ValueError(
            f"{fmt} has a fixed {fixed}-value block scale, got "
            f"group_size={group_size}")
    if fmt in KQ and group_size % KQ_GROUP_ALIGN:
        raise ValueError(
            f"{fmt} writes a (scale, zero) pair per group, and the codec packs "
            f"it in {KQ_GROUP_ALIGN}-value units; group_size={group_size} is "
            f"not a multiple of {KQ_GROUP_ALIGN}")


# ---------------------------------------------------------------------------
# Nibble packing -- ONNX's int4 layout and the kernels'
# ---------------------------------------------------------------------------

def pack_nibbles(codes) -> np.ndarray:
    """Two 4-bit codes per byte along the LAST axis, the even one low.

    That is ONNX's INT4 packing and the kernel's: `unpack_w4(word, base)` reads
    element `e` from nibble `e` of the word, so a byte holds elements 2c and
    2c+1 of the row. A signed code's nibble is its two's complement, which
    `& 0xF` produces; the shader sign-extends it back with bitfieldExtract.

    The last axis is the output-column axis of a payload row (`uPC.N` columns
    per K) for the transposed writer, and the whole row for a [K, N] one; a
    caller whose last axis is odd cannot be packed and gets a ValueError (the
    streamed writer converts that to its own error type).

    The single implementation of this byte contract: the in-memory 4-bit pass
    and the streamed payload writer both land here, so "the two paths write the
    same bytes" is a property of the code rather than of two comments agreeing.
    """
    codes = np.asarray(codes)
    if codes.shape[-1] % 2:
        raise ValueError(
            f"cannot pack {codes.shape[-1]} codes per row into nibbles; a "
            f"payload row must be an even number of columns")
    nib = codes.astype(np.uint8) & 0xF
    return np.ascontiguousarray(nib[..., 0::2] | (nib[..., 1::2] << 4))


# ---------------------------------------------------------------------------
# NF4: the 16-level codebook and its exact nearest-code rule
# ---------------------------------------------------------------------------

# The real NF4 grid (bitsandbytes / QLoRA). An earlier version used its own 16
# normal-quantile points, which disagreed with the published table on 7 of the
# 16 entries (codes 3, 5, 6, 9, 10, 11; worst |diff| 1.7e-3 at code 11), so
# vkop's "nf4" was a private grid that only agreed with itself.
NF4_CODEBOOK = np.array(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367,
        -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
        -0.09105003625154495, 0.0, 0.07958029955625534,
        0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ],
    dtype=np.float32,
)

_NF4_THRESHOLDS = None


def nf4_thresholds():
    """The exact fp32 boundaries of the nearest-NF4-code rule.

    The rule the payload is defined by is "nearest codebook entry, the lower
    index on a tie", evaluated in float32:

        d_lo = |x - c[j]|,  d_hi = |x - c[j+1]|,  pick j iff d_lo <= d_hi

    for x in (c[j], c[j+1]]. Both distances are monotone in x (fp32 subtraction
    rounds monotonically), so on each interval the rule flips exactly once.
    T[j] is the LARGEST float32 for which it still picks j, found by bisection
    over the ordered fp32 bit patterns -- so it is the rule itself, rounding
    included, not the real midpoint (c[j]+c[j+1])/2, which can sit one ulp off
    it and move a code.

    With T in hand the code of x is just "how many T[j] are below x", which
    needs no gather and no int64 index array (see nf4_encode).
    """
    global _NF4_THRESHOLDS
    if _NF4_THRESHOLDS is not None:
        return _NF4_THRESHOLDS
    cb = NF4_CODEBOOK

    def key(v):      # fp32 -> integer, order-preserving (-0.0 == +0.0)
        b = int(np.float32(v).view(np.int32))
        return b if b >= 0 else -(b & 0x7FFFFFFF)

    def value(k):    # inverse of key
        if k >= 0:
            return np.uint32(k).view(np.float32)
        return np.uint32((-k) | 0x80000000).view(np.float32)

    def picks_lo(x, lo, hi):
        return np.abs(x - lo) <= np.abs(x - hi)

    out = []
    for j in range(len(cb) - 1):
        lo, hi = cb[j], cb[j + 1]
        a, b = key(lo), key(hi)   # picks_lo(a) holds, picks_lo(b) does not
        while b - a > 1:
            m = (a + b) // 2
            if picks_lo(value(m), lo, hi):
                a = m
            else:
                b = m
        out.append(value(a))
    _NF4_THRESHOLDS = np.array(out, dtype=np.float32)
    return _NF4_THRESHOLDS


_NF4_POOL = None


def nf4_pool():
    """The worker pool nf4_encode fans its chunks out to (None: serial).

    At most 8 threads -- past that the chunk passes are memory-bound and
    measured no faster. VKOP_CONVERT_THREADS overrides; 1 keeps it serial."""
    global _NF4_POOL
    if _NF4_POOL is None:
        raw = os.environ.get("VKOP_CONVERT_THREADS", "").strip()
        n = int(raw) if raw.isdigit() else min(8, os.cpu_count() or 1)
        if n <= 1:
            _NF4_POOL = False
        else:
            from concurrent.futures import ThreadPoolExecutor
            _NF4_POOL = ThreadPoolExecutor(n, thread_name_prefix="nf4")
    return _NF4_POOL or None


def nf4_encode(normalized, chunk: int = 1 << 18):
    """Nearest-NF4-code index (int8, 0..15) of every value, same shape.

    Bit-identical to the reference rule -- clip to [-1, 1], NaN -> code 0,
    nearest codebook entry with ties to the lower index -- but computed as
    the count of exact fp32 decision points below each value
    (nf4_thresholds): 15 compare-and-add passes into a uint8, over a
    chunk at a time. That is ~4x faster than the searchsorted +
    two gathers + where it replaces, allocates no int64 index array (8
    bytes per weight), and needs no special cases: NaN compares false
    against every threshold (code 0), +inf true against all (15), -inf
    false against all (0), and anything past +-1 lands on the end codes
    exactly as the clip did.

    The shared encoder for every NF4 producer -- the -q nf4 pass, AWQ and
    the streamed payload writer (quant_payload.code_nibble) -- so the
    three cannot drift apart.
    """
    x = np.ascontiguousarray(normalized, dtype=np.float32)
    flat = x.reshape(-1)
    out = np.zeros(flat.shape, dtype=np.uint8)
    thresholds = nf4_thresholds()

    def encode(s, e):
        xs = flat[s:e]
        o = out[s:e]
        t = np.empty(xs.size, dtype=bool)
        for th in thresholds:
            np.greater(xs, th, out=t)
            o += t

    spans = [(s, min(s + chunk, flat.size))
             for s in range(0, flat.size, chunk)]
    pool = nf4_pool() if len(spans) > 2 else None
    if pool is None:
        for s, e in spans:
            encode(s, e)
    else:
        # Every chunk writes its own slice of `out`, and numpy releases
        # the GIL inside each ufunc, so the chunks run in parallel with a
        # result that cannot depend on the scheduling: ~5x on 8 threads
        # (measured 6.8 -> 1.3 ns per value on an M5 Max).
        list(pool.map(lambda span: encode(*span), spans))
    return out.reshape(x.shape).view(np.int8)


# ---------------------------------------------------------------------------
# The grouped 4-bit grid
# ---------------------------------------------------------------------------

def quantize_w3(w3, fmt: str):
    """Symmetric per-(group, column) 4-bit grid: the grouped weight
    [n_groups, group_size, N] -> (codes, scale_keepdims [n_groups, 1, N]).

    int4 is a signed nibble scaled by the group absmax / 7; nf4 is an index
    into NF4_CODEBOOK scaled by the group absmax itself. Everything after
    this (the half-step error check, the packing) is format-independent, so
    the -q int4/nf4 path, the AWQ path and the streamed-payload path share
    it and write identical bytes for identical input. `float16` is the one
    dtype difference: a half weight's scale table is half precision, which
    is what the blocked kernels validate against and what `_pack_4bit_weight`
    writes into the graph."""
    signed = fmt == "int4"
    half = getattr(w3, "dtype", None) == np.float16
    out_dtype = np.float16 if half else np.float32
    # One fp32 view of the weight, shared by the absmax and the divide: a
    # float32 input is used as is (no copy), a half one is widened once
    # instead of once per use.
    w3f = np.asarray(w3).astype(np.float32, copy=False)
    amax = np.max(np.abs(w3f), axis=1, keepdims=True)
    # The channel formats are quantized over the same [n_groups, group, N]
    # view when AWQ scores a candidate: the caller passes the whole K as one
    # group, so one scale spans every row of an output column. Same scale and
    # code arithmetic as the in-memory -q passes, so the candidate error the
    # AWQ search minimizes is exactly what the shipped kernel will make.
    if fmt == "int8":
        scale_keepdims = np.where(amax == 0, 1.0, amax / 127.0)
        q = w3f / scale_keepdims
        del w3f
        np.round(q, out=q)
        np.clip(q, -127, 127, out=q)
        codes = q.astype(np.int8)
        del q
        return codes, scale_keepdims.astype(out_dtype)
    if fmt in FP8_FORMATS:
        max_finite, exp_bits, mant_bits = FP8_FORMATS[fmt]
        scale_keepdims = np.where(amax == 0, 1.0, amax / max_finite)
        clipped = np.clip(w3f / scale_keepdims, -max_finite, max_finite)
        del w3f
        codes = fp8_encode(clipped, exp_bits, mant_bits)
        del clipped
        _lut, first_bad = fp8_lut(exp_bits, mant_bits, max_finite)
        bad = int(np.count_nonzero((codes & 0x7F) >= first_bad))
        if bad:
            raise ValueError(
                f"{fmt}: {bad} value(s) encoded past the finite range")
        return codes, scale_keepdims.astype(out_dtype)
    if signed:
        scale_keepdims = np.where(amax == 0, 1.0, amax / 7.0)
        q = w3f / scale_keepdims
        del w3f
        # round and clip in place: same values, no two extra weight-sized
        # temporaries.
        np.round(q, out=q)
        np.clip(q, -8, 7, out=q)
        codes = q.astype(np.int8)
        del q
        return codes, scale_keepdims.astype(out_dtype)

    scale_keepdims = np.where(amax == 0, 1.0, amax)
    normalized = w3f / scale_keepdims
    del w3f
    codes = nf4_encode(normalized)
    return codes, scale_keepdims.astype(out_dtype)


def dequantize_w3(codes, scale_keepdims, fmt: str):
    """The float each code stands for, shaped like the w3 it quantized."""
    scale = scale_keepdims.astype(np.float32)
    if fmt == "int4":
        return codes.astype(np.float32) * scale
    if fmt in FP8_FORMATS:
        max_finite, exp_bits, mant_bits = FP8_FORMATS[fmt]
        lut, _first_bad = fp8_lut(exp_bits, mant_bits, max_finite)
        c = np.asarray(codes, dtype=np.uint8)
        mag = lut[c & 0x7F]
        return np.where(c & 0x80, -mag, mag).astype(np.float32) * scale
    if fmt == "int8":
        return codes.astype(np.float32) * scale
    return NF4_CODEBOOK[codes.astype(np.int64)] * scale


# ---------------------------------------------------------------------------
# fp8: the grid, and the byte the shader decodes
# ---------------------------------------------------------------------------

# name -> (largest finite value, exponent bits, mantissa bits). f8_val in
# shaders/buffer/matmul.comp decodes the same two fields out of the same
# byte, so this table and that bit arithmetic are one contract: the largest
# finite value is what a column's scale divides by, and it is also the clip
# that keeps an encoded weight out of the layout's Inf/NaN encodings.
FP8_FORMATS = {
    "fp8e4m3": (448.0, 4, 3),
    "fp8e5m2": (57344.0, 5, 2),
}


def fp8_lut(exp_bits: int, mant_bits: int, max_finite: float):
    """Every magnitude byte (0x00..0x7f) as the float it stands for, plus the
    first magnitude byte that is not a value.

    The same field arithmetic the shader does, from the other direction: the
    two have to agree or the converter ships weights the runtime misreads, so
    a test compares them. numpy has no fp8 dtype and this must not become a
    dependency for one. Past `max_finite` the only encodings left are
    Inf/NaN (E4M3's 0x7f, E5M2's 0x7c..0x7f); the grid formula keeps counting
    them as the next step, so the first bad byte is simply the first one whose
    decoded value exceeds max_finite."""
    bias = 2 ** (exp_bits - 1) - 1
    step = 2.0 ** (1 - bias - mant_bits)
    vals = np.empty(1 << (exp_bits + mant_bits), dtype=np.float32)
    for m in range(vals.size):
        e = m >> mant_bits
        frac = m & ((1 << mant_bits) - 1)
        vals[m] = (
            frac * step
            if e == 0
            else (1.0 + frac / (1 << mant_bits)) * (2.0 ** (e - bias))
        )
    return vals, int(np.searchsorted(vals, max_finite, side="right"))


def fp8_encode(values, exp_bits: int, mant_bits: int) -> np.ndarray:
    """Round-to-nearest-even float32 -> fp8 bytes, fields as the shader
    reads them (sign, then exp_bits exponent, then mant_bits mantissa).

    Handwritten because numpy has no fp8 dtype and the converter must not
    gain a dependency for one. Two regimes, exactly the shader's two:
    - normal: exponent straight from the float32 bits, mantissa rounded with
      np.rint (IEEE round-half-even). A mantissa that rounds up to 2^mant_bits
      carries into the exponent rather than overflowing its field;
    - a value below the smallest normal instead rounds to a multiple of the
      subnormal step, and a carry there lands on the smallest normal's own
      code (8 * 2^-9 IS 2^-6), so no special case beyond the division.

    `values` must already be clipped to the layout's largest finite number:
    above it the only encodings left are Inf/NaN. quantize_to_fp8_weight_only
    clips and then re-checks, so a caller that forgot gets an error, not a
    weight that silently decodes as NaN.
    """
    v = np.asarray(values, dtype=np.float32)
    sign = (v.view(np.uint32) >> 31) & np.uint32(1)
    a = np.abs(v)
    bias = 2 ** (exp_bits - 1) - 1
    min_normal = np.float32(2.0 ** (1 - bias))
    sub_step = np.float32(2.0 ** (1 - bias - mant_bits))
    normal = a >= min_normal
    # Keep the normal-path arithmetic defined for every lane, including the
    # subnormals it will discard.
    a_n = np.where(normal, a, min_normal)
    e = ((a_n.view(np.uint32) >> 23) & 0xFF).astype(np.int32) - 127
    frac = a_n / np.ldexp(np.ones_like(a_n), e) - 1.0
    code_m = np.rint(frac * (1 << mant_bits))
    carry = code_m == (1 << mant_bits)
    e = e + carry.astype(np.int32)
    code_m = np.where(carry, 0, code_m)
    code_n = ((e + bias) << mant_bits) | code_m.astype(np.int32)
    # Only the subnormal lanes' quotient matters, and a normal value divided
    # by the subnormal step overflows int32 (57344 / 2^-16 is 3.8e9), so the
    # rest are zeroed before the divide rather than discarded after it.
    code_s = np.rint(np.where(normal, 0.0, a) / sub_step).astype(np.int32)
    code = np.where(normal, code_n, code_s)
    # The magnitude field is exp_bits + mant_bits wide, so a value past the
    # layout's largest finite one either lands on an Inf/NaN byte (caught by
    # the caller's re-check below) or runs off the end of the field and, once
    # the sign is ORed in and the value truncated to a byte, comes back as a
    # legal-looking small one. Check while it is still wide.
    over = code >= (1 << (exp_bits + mant_bits))
    if np.any(over):
        raise ValueError(
            f"fp8e{exp_bits}m{mant_bits}: {int(over.sum())} value(s), up to "
            f"{float(a[over].max()):g}, overflow the magnitude field and so "
            f"are past the layout's largest finite number"
        )
    return (code.astype(np.uint16) | (sign.astype(np.uint16) << 7)).astype(
        np.uint8
    )


def fp8_max(fmt: str) -> float:
    """The largest finite value of an fp8 grid -- what a column scale divides by."""
    return FP8_FORMATS[fmt][0]


# ---------------------------------------------------------------------------
# E2M1 (NVFP4's element) and the two-level nvfp4 scale
# ---------------------------------------------------------------------------

E2M1_MAX = 6.0
E2M1_GRID = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32
)


def e2m1_encode(values):
    """Round-to-nearest-even float32 -> e2m1 nibbles (sign|exp(2)|mant(1)).

    Handwritten for the same reason as fp8_encode: numpy has no fp4 dtype and
    the converter must not gain a dependency for one. Two regimes again:
    - normal (|v| >= 1.0): the exponent comes straight from the float32 bits
      and the single mantissa bit is that quotient rounded with np.rint
      (IEEE round-half-even), so 0.75 -> 1.0, 2.5 -> 2.0 and 5.0 -> 4.0, which
      is what ml_dtypes' float4_e2m1fn does (a test says so);
    - below the smallest normal: the value is a multiple of the subnormal step
      2^-1, and a carry there lands on the smallest normal's own code
      (1.5 * 0.5 IS 1.0), so no special case beyond the divide.

    `values` must already be clipped to +-6. Unlike fp8, saturating is the
    *only* thing that can go wrong above the grid -- there is no Inf code to
    land on -- so a value past it would carry out of the 3-bit magnitude
    field, and the check below catches that rather than truncating it into a
    legal-looking small code.
    """
    v = np.asarray(values, dtype=np.float32)
    sign = (v.view(np.uint32) >> 31) & np.uint32(1)
    a = np.abs(v)
    normal = a >= 1.0
    a_n = np.where(normal, a, 1.0)
    e = ((a_n.view(np.uint32) >> 23) & 0xFF).astype(np.int32) - 127
    frac = a_n / np.ldexp(np.ones_like(a_n), e) - 1.0
    code_m = np.rint(frac * 2.0)
    carry = code_m == 2.0
    e = e + carry.astype(np.int32)
    code_m = np.where(carry, 0.0, code_m)
    code_n = ((e + 1) << 1) | code_m.astype(np.int32)
    code_s = np.rint(np.where(normal, 0.0, a) / 0.5).astype(np.int32)
    code = np.where(normal, code_n, code_s)
    over = code > 7
    if np.any(over):
        raise ValueError(
            f"e2m1: {int(over.sum())} value(s), up to "
            f"{float(a[over].max()):g}, are past the grid's largest finite "
            f"number 6 and so overflow the magnitude field"
        )
    return (code | (sign << 3)).astype(np.uint8)


def e2m1_decode(nibbles):
    """What the kernel reads back: the nibble's grid value, signed. The
    shader assembles the same number out of fp32 bit fields."""
    m = (np.asarray(nibbles, dtype=np.uint8) & 0x07).astype(np.int64)
    mag = E2M1_GRID[m]
    return np.where(np.asarray(nibbles, dtype=np.uint8) & 0x08, -mag, mag)


# NVFP4's arithmetic, split into the pieces a streamed weight needs one at a
# time. The in-memory pass (quantize_to_nvfp4_weight_only) and the streamed
# one (quant_payload.finalize -> weight_stream._write_int4) both call these,
# so the two produce the same bytes by construction rather than by keeping
# two copies of the formulas in step.
#
# What makes NVFP4 streamable at all: its per-tensor factor is
# amax_tensor / (448 * 6), and amax_tensor is just the max of the per-block
# absmax table -- the same [K/16, N] table int4's grouped_amax already
# accumulates one band at a time. So one sweep gives both scale levels; no
# second whole-matrix pass is needed.

def nvfp4_scales(amax_b, name="<weight>"):
    """The two scale levels from a [n_blocks, N] block-absmax table.

    Returns (scale_codes uint8 [n_blocks, N], global_scale np.float32,
    dequant_scale float32 [n_blocks, N], dead) where `dequant_scale` is what
    the kernel multiplies a code by (e4m3 block scale * global) and `dead`
    counts blocks whose scale rounded to zero while holding nonzero values.
    """
    values_lut, first_bad = fp8_lut(4, 3, 448.0)
    amax_b = np.asarray(amax_b, dtype=np.float32)
    amax_t = float(np.max(amax_b)) if amax_b.size else 0.0
    global_scale = np.float32(
        amax_t / (448.0 * E2M1_MAX) if amax_t > 0 else 1.0
    )
    # <= 448 by construction: amax_b <= amax_t, and global divides
    # amax_t by 448 * 6. Clip anyway, so a bug shows up as an error
    # rather than as an Inf/NaN scale byte.
    s_real = amax_b / (E2M1_MAX * float(global_scale))
    scale_codes = fp8_encode(np.clip(s_real, -448.0, 448.0), 4, 3)
    bad_scale = int(np.count_nonzero((scale_codes & 0x7F) >= first_bad))
    if bad_scale:
        raise ValueError(
            f"nvfp4: block scale of '{name}' encoded {bad_scale} byte(s) "
            f"at or past 0x{first_bad:x}, which is fp8 Inf or NaN"
        )
    # A block whose scale rounds to zero decodes to 0 for every value in
    # it -- the format's own behavior, counted out loud because it is the
    # one thing that can silently flatten a span of weights.
    s = values_lut[scale_codes & 0x7F]
    dead = int(np.count_nonzero((s == 0) & (amax_b > 0)))
    dequant_scale = nvfp4_dequant_table(scale_codes, global_scale)
    return scale_codes, global_scale, dequant_scale, dead


def nvfp4_dequant_table(scale_codes, global_scale):
    """e4m3 block-scale bytes x the fp32 global -> the fp32 factor per block
    the kernel applies (`scale4`: e4m3_val(byte) * uGlobal)."""
    values_lut, _ = fp8_lut(4, 3, 448.0)
    s = values_lut[np.asarray(scale_codes, dtype=np.uint8) & 0x7F]
    return (s * float(global_scale)).astype(np.float32)


def nvfp4_encode(values, dequant_scale):
    """Values -> E2M1 codes against a broadcastable per-value dequant scale.

    A zero scale is divided as 1 only to keep the division finite; the kernel
    multiplies such a block by 0 and flattens it regardless."""
    divide_by = np.where(dequant_scale == 0, np.float32(1.0), dequant_scale)
    return e2m1_encode(np.clip(values / divide_by, -E2M1_MAX, E2M1_MAX))
