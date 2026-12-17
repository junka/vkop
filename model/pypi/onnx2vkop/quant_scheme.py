"""What a quantization command line MEANS, as one checked object.

The two precision axes used to be independent knobs with no cross-check --
`-q` (weight format), `--act` (activation width), `--w8a8`, `--group-size`,
`--awq-format` -- and that split is where the silent failures came from:
`-q int4 --w8a8` folds nothing (the DP4A gate wants an int8 weight) and only
prints a no-op line, so the user believes w8a8 is on.

`QuantScheme` names the whole intent in one struct, `_QUANT_SCHEMES` is the
table of names `--quant-scheme` accepts, and `resolve_precision` /
`scheme_from_flags` are the two entry points that turn a command line into it.
Both spellings pass through one `validate()`, so an impossible combination
fails at argument resolution instead of after the graph work.

This module holds only that resolution: no graph, no passes, no file I/O.
`converter` imports and re-exports every name here, so the long-standing
`from onnx2vkop.converter import resolve_precision` keeps working.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    from . import quant_format
except ImportError:  # flat-module layout
    import quant_format


# Activation dtypes (--act). The two precision axes are independent knobs:
#   -q     WEIGHT format: how initializer payloads are stored (fp16, bf16,
#          int8, fp8*, int4, nf4, nvfp4, awq; fp32 = keep the export's bytes).
#   --act  ACTIVATION dtype: the width the domain pass (fp16_graph.py)
#          declares every half-capable tensor at. fp32 = keep the export's
#          declarations and skip the pass.
# A new activation format goes here first, then into fp16_graph.GraphFp16
# (its element type and range rules) and shader_map (its shader suffix).
ACTIVATION_DTYPES = ("fp16", "bf16", "fp32")

# Weight formats whose kernels have run with an fp32 activation domain. That
# was the only domain for weight-only formats before the FP16 domain became
# the default (2ebbbae). -q bf16 and -q fp16 never had one.
_FP32_ACT_WEIGHT_FORMATS = ("fp32", "int8", "fp8e4m3", "fp8e5m2", "int4",
                            "nf4", "nvfp4", "awq", "kq2", "kq3", "kq4")


@dataclass(frozen=True)
class QuantScheme:
    """One quantization INTENT, spelled once, instead of a beard of flags.

    A quantization decision has four independent axes, and today each lives in
    a different place with no cross-check between them:

      * WEIGHT format and granularity   -- -q, --group-size, --awq-format
      * ACTIVATION format               -- implied by --w8a8, or "whatever the
                                           weight kernel's input is"
      * ACTIVATION granularity          -- hard-coded per tensor in the DP4A op
      * SYMMETRY (zero_point == 0)      -- a kernel property no flag states

    That split is where the silent failures come from: `-q int4 --w8a8` folds
    nothing (the DP4A gate wants an int8 weight) and only prints a no-op line,
    so the user believes w8a8 is on. `--quant-scheme` names the whole intent in
    one string, and `resolve_precision` translates the old flags into this same
    struct so both spellings pass through one consistency check.

    The fields are the RESOLVED facts the converter acts on, not the user's
    words: `weight`/`act` are the -q/--act values, and the extra fields record
    what the scheme PROMISES about the quantized tensors. A scheme the kernels
    cannot honour -- a weight format with an int8 activation but no A8 route, a
    granularity no shader walks -- is rejected at resolution, not at run time.
    """

    weight: str                    # -q value the weight pass consumes
    act: str                       # --act value the domain pass consumes
    weight_bits: Optional[int] = None      # None for a float weight format
    weight_granularity: str = "tensor"     # tensor | channel | group
    group_size: int = 0                    # K values per group (4-bit only)
    act_bits: Optional[int] = None         # None = activation is a float
    act_granularity: str = "tensor"        # tensor | channel (per-axis)
    # The 8-bit activation FORMAT when act_bits is set: "int8" (DP4A / cm2) or
    # "fp8e4m3"/"fp8e5m2" (the fp8 cooperative matrix). act_bits alone is
    # ambiguous -- both are 8 bits -- and the fold pass, the scheme validation
    # and the runtime kernel all need to know which grid the A tensor uses.
    act_format: str = "int8"
    symmetric: bool = True                 # zero_point == 0 on the quantized side
    awq_format: str = ""                   # -q awq's target grid (int4/nf4/...)
    name: str = ""                         # the spelling this came from

    def describe(self) -> str:
        """One line for the precision banner: the whole intent at a glance."""
        if self.weight_bits is None:
            w = f"W={self.weight}(float)"
        else:
            gran = {"tensor": "", "channel": "/ch",
                    "group": f"/g{self.group_size}"}[self.weight_granularity]
            if self.weight == "awq":
                w = f"W=awq->{self.awq_format}{gran}"
            else:
                w = f"W={self.weight}{gran}"
        if self.act_bits is None:
            a = f"A={self.act}(float)"
        else:
            sym = "-asym" if not self.symmetric else ""
            gran = {"tensor": "", "channel": "/ch"}[self.act_granularity]
            if self.act_format in ("fp8e4m3", "fp8e5m2"):
                a = f"A={self.act_format}{gran}{sym}"
            else:
                a = f"A=int{self.act_bits}{gran}{sym}"
        return f"{w} {a}"

    def validate(self) -> "QuantScheme":
        """Raise ValueError if this scheme asks for something no kernel runs.

        Called from every entry point (a `--quant-scheme` name and the legacy
        flag spelling alike) so both routes reject the same contradictions,
        instead of one route raising and the other silently converting a graph
        that then does nothing. Returns self so it chains.
        """
        if self.act_bits is not None:
            # Two activation-quantization CONTRACTS share act_bits=8, and which
            # weight formats they pair with is what tells them apart:
            #   * int8 activation  -> an int8 weight, the DP4A / cm2 contract;
            #   * fp8  activation  -> an fp8 weight, the cooperative-matrix fp8
            #                         contract (route kCoopmatFp8).
            # The weight format is the discriminator because act_bits alone
            # cannot say which 8-bit grid the A tensor uses. `act_format`
            # carries it explicitly (set by the scheme table).
            fp8_act = self.act_format in ("fp8e4m3", "fp8e5m2")
            if fp8_act:
                if not self.weight:
                    pass  # fp8 weights may arrive pre-quantized
                elif self.weight not in ("fp8e4m3", "fp8e5m2"):
                    raise ValueError(
                        f"an fp8 activation (fp8a8) needs an fp8 weight, but "
                        f"the weight format is {self.weight!r}; pass "
                        f"-q fp8e4m3 (or fp8e5m2) or use --quant-scheme fp8a8")
                elif self.weight != self.act_format:
                    raise ValueError(
                        f"an fp8 activation must use the same fp8 format as the "
                        f"weight (the kernel stages one FP8_T); weight is "
                        f"{self.weight!r}, activation is {self.act_format!r}")
                elif self.weight_granularity != "channel":
                    raise ValueError(
                        f"an fp8 activation (fp8a8) pairs with a per-channel "
                        f"fp8 weight, got weight_granularity="
                        f"{self.weight_granularity}")
                if self.act_granularity != "tensor":
                    raise ValueError(
                        f"an fp8 activation (fp8a8) is per-tensor only; the "
                        f"kernel applies one a_scale, got act_granularity="
                        f"{self.act_granularity}")
                if not self.symmetric:
                    raise ValueError(
                        f"an fp8 activation (fp8a8) must be symmetric "
                        f"(zero_point == 0); the kernel has no zero-point "
                        f"correction")
                if self.act not in ("", "fp16"):
                    raise ValueError(
                        f"an fp8 activation (fp8a8) is an fp16-activation "
                        f"route: the fold requires a float16 MatMul output, but "
                        f"the activation dtype is {self.act}. Use --act fp16")
                return self            # The DP4A route folds an int8 activation into a MatMul *weight*;
            #
            # weight_bits None means the weight axis was not given a low-bit
            # format. `--w8a8` alone (weight == "") is legitimate: the weights
            # may arrive pre-quantized int8 from the ONNX file (see
            # PreQuantizedWeights), which is the case this option is for. An
            # explicit FLOAT format (fp16/bf16/fp32) is a real contradiction --
            # it promises no int8 weight will exist.
            if not self.weight:
                pass  # pre-quantized weights: the fold reports at graph time
            elif self.weight != "int8" and not (
                    self.weight == "awq" and self.awq_format == "int8"):
                # AWQ is a weight RESCALE, not a grid: `-q awq --awq-format
                # int8 --w8a8` is the SmoothQuant-shaped pairing (scale the
                # weight, fold 1/s into the input, then quantize the int8
                # grid that follows). Its `weight` field names the transform,
                # so the grid the int8-activation contract cares about lives
                # in awq_format. Refusing it here was the one pairing the
                # transform exists for that no validator would admit.
                raise ValueError(
                    f"an int8 activation (w8a8) needs an int8 weight, but the "
                    f"weight format is {self.weight!r}; pass "
                    f"-q int8, -q awq --awq-format int8, or use "
                    f"--quant-scheme w8a8")
            elif self.weight_granularity != "channel":
                raise ValueError(
                    f"an int8 activation (w8a8) pairs with a per-channel int8 "
                    f"weight, got weight_granularity={self.weight_granularity}")
            if self.act_granularity != "tensor":
                raise ValueError(
                    f"an int8 activation (w8a8) is per-tensor only; the DP4A "
                    f"kernel applies one a_scale, got "
                    f"act_granularity={self.act_granularity}")
            if not self.symmetric:
                raise ValueError(
                    f"an int8 activation (w8a8) must be symmetric (zero_point "
                    f"== 0); the DP4A kernel has no zero-point correction")
            # The fold's gates read the MatMul's declared output type and only
            # accept FLOAT16, so under --act bf16/fp32 it would match nothing
            # and report a no-op after the whole graph was prepared. Say so
            # here instead.
            if self.act not in ("", "fp16"):
                raise ValueError(
                    f"an int8 activation (w8a8) is an fp16-activation route: "
                    f"the DP4A fold requires a float16 MatMul output, but the "
                    f"activation dtype is {self.act}. Use --act fp16, or drop "
                    f"w8a8 and keep the weights-only format")
        if self.weight_bits in (2, 3, 4) and self.weight_granularity == "group":
            # The format's own rule lives in quant_format, so the streamed
            # writer's gate and this one cannot disagree about what group a
            # payload can have. AWQ quantizes to the grid it names.
            fmt = (self.awq_format if self.weight == "awq"
                   and self.awq_format else self.weight)
            quant_format.check_group(fmt, self.group_size)
        return self


# The quantization schemes `--quant-scheme` accepts, as QuantScheme fields.
# Kept as a dict so the CLI's list and the resolver read the SAME table -- a
# name in one and not the other is exactly the drift this option exists to stop.
#
# A scheme name is lower-case and reads W<bits>A<bits>; a trailing format tag
# disambiguates the formats that share a width (w4a16/nf4a16/nvfp4a16, the two
# fp8 grids) and the low-bit codebook families (kq2/kq3/kq4). Only schemes a
# kernel can actually run are listed; `--quant-scheme help` prints this table.
#
# Every -q value has a scheme here, so `-q` can be read as a shorter spelling
# of one of these (see scheme_from_flags): the table is a strict superset.
_QUANT_SCHEMES = {
    # Float artifacts: no quantized tensors, both axes are a width.
    "fp32": dict(weight="fp32", act="fp32"),
    "fp16": dict(weight="fp16", act="fp16"),
    "bf16": dict(weight="bf16", act="bf16"),
    # Weight-only low-bit, float activations (A16). Granularity follows the
    # format's kernel: int8/fp8 are per-channel, 4-bit is per-K-group.
    "w8a16": dict(weight="int8", act="fp16", weight_bits=8,
                  weight_granularity="channel"),
    "w4a16": dict(weight="int4", act="fp16", weight_bits=4,
                  weight_granularity="group", group_size=64),
    "nf4a16": dict(weight="nf4", act="fp16", weight_bits=4,
                   weight_granularity="group", group_size=64),
    "nvfp4a16": dict(weight="nvfp4", act="fp16", weight_bits=4,
                     weight_granularity="group", group_size=16),
    "fp8a16": dict(weight="fp8e4m3", act="fp16", weight_bits=8,
                   weight_granularity="channel"),
    # The e5m2 grid: same contract and width as e4m3, a wider exponent and a
    # coarser mantissa. Only a different -q spelling.
    "fp8e5m2a16": dict(weight="fp8e5m2", act="fp16", weight_bits=8,
                       weight_granularity="channel"),
    # K-major affine low-bit codes (--group-size inputs per (scale, zero) pair).
    # Streamed-only: a weight that cannot stream keeps its float payload.
    "kq2a16": dict(weight="kq2", act="fp16", weight_bits=2,
                   weight_granularity="group", group_size=64),
    "kq3a16": dict(weight="kq3", act="fp16", weight_bits=3,
                   weight_granularity="group", group_size=64),
    "kq4a16": dict(weight="kq4", act="fp16", weight_bits=4,
                   weight_granularity="group", group_size=64),
    # AWQ: a real-valued weight rescale in front of another grid. The grid is
    # the scheme's own field, so `-q awq --awq-format nf4` is one name here.
    "awq-int4": dict(weight="awq", act="fp16", weight_bits=4,
                     weight_granularity="group", group_size=64,
                     awq_format="int4"),
    "awq-nf4": dict(weight="awq", act="fp16", weight_bits=4,
                    weight_granularity="group", group_size=64,
                    awq_format="nf4"),
    "awq-nvfp4": dict(weight="awq", act="fp16", weight_bits=4,
                      weight_granularity="group", group_size=16,
                      awq_format="nvfp4"),
    "awq-int8": dict(weight="awq", act="fp16", weight_bits=8,
                     weight_granularity="channel", awq_format="int8"),
    "awq-fp8e4m3": dict(weight="awq", act="fp16", weight_bits=8,
                        weight_granularity="channel", awq_format="fp8e4m3"),
    "awq-fp8e5m2": dict(weight="awq", act="fp16", weight_bits=8,
                        weight_granularity="channel", awq_format="fp8e5m2"),
    # W8A8: int8 weight AND int8 activation, the DP4A contract. Symmetric and
    # per-tensor on the activation side because that is what the instruction
    # computes (acc * a_scale * w_scale); there is no per-block A8 kernel.
    "w8a8": dict(weight="int8", act="fp16", weight_bits=8,
                 weight_granularity="channel", act_bits=8,
                 act_granularity="tensor", symmetric=True),
    # w8a8 with AWQ's rescale in front: the SmoothQuant-shaped pairing --
    # the weight is rescaled (W*s) and 1/s folded into the norm, then both
    # sides go to the int8 grid. Same kernel contract as w8a8.
    "w8a8-awq": dict(weight="awq", act="fp16", weight_bits=8,
                     weight_granularity="channel", awq_format="int8",
                     act_bits=8, act_granularity="tensor", symmetric=True),
    # fp8a8: fp8 weight AND fp8 activation, the cooperative-matrix fp8
    # contract (route kCoopmatFp8). Same shape of intent as w8a8 -- symmetric,
    # per-tensor activation -- but over the fp8 grid, so the weight format and
    # act_format must agree (the kernel is compiled with one FP8_T).
    "fp8a8": dict(weight="fp8e4m3", act="fp16", weight_bits=8,
                  weight_granularity="channel", act_bits=8,
                  act_granularity="tensor", symmetric=True,
                  act_format="fp8e4m3"),
    "fp8a8e5m2": dict(weight="fp8e5m2", act="fp16", weight_bits=8,
                      weight_granularity="channel", act_bits=8,
                      act_granularity="tensor", symmetric=True,
                      act_format="fp8e5m2"),
}


def parse_quant_scheme(name: str) -> QuantScheme:
    """Turn a `--quant-scheme` name into the resolved QuantScheme.

    Raises ValueError with the accepted names on an unknown spelling, so a
    typo is caught at parse time rather than silently falling back to no
    quantization."""
    key = (name or "").strip().lower()
    if key == "help":
        raise ValueError("`--quant-scheme` accepts: "
                         + ", ".join(sorted(_QUANT_SCHEMES)))
    spec = _QUANT_SCHEMES.get(key)
    if spec is None:
        raise ValueError(
            f"--quant-scheme {name!r} is not a known scheme; expected one of "
            + ", ".join(sorted(_QUANT_SCHEMES)))
    return QuantScheme(name=key, **spec)


def quant_scheme_names():
    """The scheme names, so argparse's `choices` reads this same table."""
    return sorted(_QUANT_SCHEMES)


def scheme_from_flags(quant, act, w8a8: bool, group_size: int,
                      awq_format: str = "int4") -> QuantScheme:
    """Resolve the OLD flag spelling (-q, --act, --w8a8, --group-size,
    --awq-format) into a QuantScheme, raising when the flags contradict.

    This is the placement that kills the silent-no-op class of bug: the flags
    are translated into the same struct a `--quant-scheme` produces, and then
    checked by `QuantScheme.validate`. A conflict that used to print "no
    MatMul satisfied the DP4A gates" after doing nothing now fails loudly
    before any work starts.

    Every -q value has a scheme in `_QUANT_SCHEMES`, so `scheme_name_for_flags`
    can point a deprecated -q at the exact name that replaces it."""
    # The width and the granularity are the payload's facts, not the flag's, so
    # they come from quant_format -- the table the writer, the extent rule and
    # the scheme list all read. AWQ is a rescale whose GRID names the format.
    fmt = awq_format if quant == "awq" else (quant or "")
    bits = quant_format.BITS.get(fmt, 0) or None
    gran = quant_format.granularity(fmt) if bits else "tensor"
    group = quant_format.effective_group(fmt, group_size) if bits else 0
    act_bits = 8 if w8a8 else None
    # The 8-bit activation grid follows the WEIGHT format, not a separate flag:
    # `-q fp8e4m3 --w8a8` means an fp8 activation over fp8 weights (the
    # cooperative-matrix fp8 route), and `-q int8 --w8a8` the int8 one. Making
    # this derivation explicit is what lets validate() reject `-q fp16 --w8a8`
    # (a float weight format with an 8-bit activation) instead of silently
    # resolving it to an int8 activation that folds nothing.
    if act_bits is not None and quant in ("fp8e4m3", "fp8e5m2"):
        act_format = quant
    else:
        act_format = "int8"
    return QuantScheme(
        weight=quant or "", act=act or "",
        weight_bits=bits, weight_granularity=gran,
        group_size=group,
        act_bits=act_bits,
        act_granularity="tensor",
        act_format=act_format,
        symmetric=True,
        awq_format=(awq_format if quant == "awq" else ""),
        name=f"flags(-q={quant},act={act},w8a8={w8a8})",
    )


def scheme_name_for_flags(quant, w8a8=False, awq_format="int4"):
    """The `--quant-scheme` name that means the same thing as these flags.

    Used only to point a deprecated -q spelling at its replacement, so the
    mapping has to be exact: a -q this table cannot name returns None and the
    warning simply omits the pointer."""
    if quant in (None, "", "fp32", "fp16", "bf16"):
        return quant or None
    if w8a8:
        if quant == "int8":
            return "w8a8"
        if quant == "awq" and awq_format == "int8":
            return "w8a8-awq"
        if quant == "fp8e4m3":
            return "fp8a8"
        if quant == "fp8e5m2":
            return "fp8a8e5m2"
        return None
    if quant == "awq":
        return f"awq-{awq_format}" if f"awq-{awq_format}" in _QUANT_SCHEMES \
            else None
    for name, spec in _QUANT_SCHEMES.items():
        if spec.get("weight") == quant and not spec.get("act_bits"):
            return name
    return None


# A pre-quantized payload's on-disk format (as PreQuantizedWeights records it
# on dag_model.prequantized_formats) -> the -q value that would produce the
# same artifact from float weights. The two spellings differ for fp8 (the ONNX
# element type name vs. the flag value), which is exactly why this table is
# needed rather than a string compare.
_PREQUANTIZED_TO_QUANT = {
    "int8": "int8",
    "float8e4m3fn": "fp8e4m3",
    "float8e5m2": "fp8e5m2",
    "int4": "int4",
    "nf4": "nf4",
    "nvfp4": "nvfp4",
}


def check_prequantized_agreement(dag_model, quant, awq_format="int4"):
    """Warn when an explicit -q names a format the file's own weights are not.

    PreQuantizedWeights.fold imports a QDQ weight by keeping its source bytes
    (that is the whole point: no second quantization error). So `-q int4` on a
    file whose weights are int8 does NOT re-encode them -- the imported ones
    stay int8 and only weights still stored as float get the int4 treatment.
    Until now that produced an artifact that disagrees with the command line
    and says nothing about it. This is the report; it is a warning rather than
    an error because the result is still a valid, correct artifact, and a
    mixed graph (some weights float, some pre-quantized) legitimately needs a
    -q for the float half.

    -q fp32 / no -q mean "keep the file's bytes" and are never a mismatch.
    Returns the lines to print (empty when the flags agree)."""
    counts = getattr(dag_model, "prequantized_formats", None)
    if not counts:
        return []
    names = ", ".join(f"{n} {fmt}" for fmt, n in sorted(counts.items()))
    want = awq_format if quant == "awq" else quant
    if want in (None, "", "fp32"):
        # The compatibility path: the graph declares its own quantization and
        # no flag contradicts it, so the file's bytes ARE the scheme. Say which
        # one, because "no -q" on a quantized file is not "float weights".
        return [f"[prequantized] keeping the file's own quantized weights "
                f"({names}); the weight format comes from the graph, not from "
                f"-q."]
    imported = {_PREQUANTIZED_TO_QUANT.get(fmt, fmt) for fmt in counts}
    if imported == {want}:
        return []
    have = "/".join(sorted(imported))
    return [
        f"[prequantized] WARNING: this file already ships quantized weights "
        f"({names}). An imported payload keeps the bytes the file stores, so "
        f"-q {want} does not re-encode it: those weights stay {have}. Pass "
        f"-q {sorted(imported)[0]} to name what the file already carries, or "
        f"-q fp32 to keep the file's bytes explicitly; only a float export "
        f"can actually become -q {want}."
    ]


def resolve_precision(quant, act=None, legacy_half=None, w8a8=False,
                      group_size=64, awq_format="int4"):
    """Settle (-q, --act, --w8a8) into one consistent pair, or raise ValueError.

    `legacy_half` is the deprecated --half-precision spelling of --act.
    Defaults keep every existing command line meaning what it meant:
    no --act gives fp16, except -q fp32, which has always also meant "keep
    the export's activation widths". --act fp32 without -q keeps the weights
    too, i.e. it is -q fp32.

    `w8a8` and `group_size` are checked here rather than only downstream so a
    contradictory combination (an int8 activation over a weight that is not
    int8) fails at argument resolution instead of converting a graph that then
    silently skips the fold. Returns just (quant, act); callers that want the
    full intent build a QuantScheme (see scheme_from_flags) -- this keeps the
    long-standing two-tuple contract intact for the programmatic callers and
    tests that unpack it.
    """
    if legacy_half is not None:
        if act is not None and act != legacy_half:
            raise ValueError(
                f"--half-precision {legacy_half} contradicts --act {act}; "
                f"--half-precision is a deprecated spelling of --act")
        act = legacy_half
    if act is None:
        act = "fp32" if quant == "fp32" else "fp16"
    if act not in ACTIVATION_DTYPES:
        raise ValueError(f"--act {act!r}: expected one of {ACTIVATION_DTYPES}")
    if act == "fp32":
        if quant is None:
            quant = "fp32"
        elif quant not in _FP32_ACT_WEIGHT_FORMATS:
            raise ValueError(
                f"-q {quant} --act fp32: -q {quant} has no fp32-activation "
                f"build (it IS a half-width artifact). Use --act fp16/bf16, "
                f"or -q fp32 to keep the export's widths")
    elif quant == "fp32":
        raise ValueError(
            f"-q fp32 --act {act}: -q fp32 keeps the export's bytes, and a "
            f"half activation domain rewrites the weights it covers. Drop -q "
            f"(weights follow the activation width) or pick a weight format")
    # Contradictions between the weight format and an int8 activation (or a
    # 4-bit group size) fail here, before any graph work, rather than leaving
    # the DP4A fold to skip silently later.
    scheme_from_flags(quant, act, w8a8, group_size, awq_format).validate()
    return quant, act


def activation_dtype(args) -> str:
    """The activation dtype an args object asks for.

    Reads --act when the caller resolved it; otherwise derives it the way
    resolve_precision would, so programmatic callers that only set `quant`
    (and maybe the legacy `half_precision`) keep their old meaning.
    """
    act = getattr(args, "act", None)
    if act is not None:
        return act
    if getattr(args, "quant", None) == "fp32":
        return "fp32"
    return getattr(args, "half_precision", None) or "fp16"
