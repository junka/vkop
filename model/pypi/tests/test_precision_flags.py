"""-q is the WEIGHT format, --act the ACTIVATION dtype.

--half-precision used to pick the activation width while -q fp32 also meant
"keep the export's activations", so one axis lived in two flags. --act is now
the single activation knob (quant_scheme.resolve_precision); --half-precision
is a deprecated alias, and -q fp32 still implies --act fp32.
"""
import subprocess
import sys

import pytest

from test_default_backend_domain import PYPI, dtypes_of, tiny_fp32_model

sys.path.insert(0, PYPI)
from onnx2vkop import quant_format  # noqa: E402
# The resolution layer, imported from its own module: this file exercises the
# command-line meaning, not the pass pipeline. `converter` re-exports the same
# objects (pinned by test_converter_reexports_the_scheme_layer).
from onnx2vkop.quant_scheme import (  # noqa: E402
    QuantScheme,
    activation_dtype,
    check_prequantized_agreement,
    parse_quant_scheme,
    quant_scheme_names,
    resolve_precision,
    scheme_from_flags,
)


@pytest.mark.parametrize("quant,act,legacy,want", [
    (None, None, None, (None, "fp16")),
    ("int4", None, None, ("int4", "fp16")),
    ("fp32", None, None, ("fp32", "fp32")),
    (None, "fp32", None, ("fp32", "fp32")),
    ("int8", "fp32", None, ("int8", "fp32")),
    ("int4", "bf16", None, ("int4", "bf16")),
    (None, None, "bf16", (None, "bf16")),
    (None, "bf16", "bf16", (None, "bf16")),
])
def test_resolve(quant, act, legacy, want):
    assert resolve_precision(quant, act, legacy) == want


@pytest.mark.parametrize("quant,act,legacy", [
    ("fp16", "fp32", None),   # an fp16 artifact has no fp32 activations
    ("bf16", "fp32", None),   # never had an fp32-activation build
    ("fp32", "fp16", None),   # keep-the-bytes vs. a domain that rewrites them
    (None, "fp16", "bf16"),   # the alias contradicts the new flag
])
def test_resolve_rejects(quant, act, legacy):
    with pytest.raises(ValueError):
        resolve_precision(quant, act, legacy)


# --------------------------------------------------------------------------
# --quant-scheme: one name for the whole intent, one table behind the CLI
# --------------------------------------------------------------------------

def test_every_scheme_name_parses_and_validates():
    """The names argparse lists must all resolve, and every resolved scheme
    must pass the same validation a flag spelling goes through."""
    names = quant_scheme_names()
    assert names == sorted(names) and len(names) >= 8
    for name in names:
        scheme = parse_quant_scheme(name)
        scheme.validate()
        assert isinstance(scheme, QuantScheme)
        assert scheme.name == name
        assert scheme.describe()


def test_every_q_value_has_a_replacement_scheme():
    """`--quant-scheme` is meant to REPLACE -q, so the table has to be a strict
    superset of what -q accepts: every -q value (and every --awq-format) must
    map to a scheme name, or a caller could not migrate."""
    from onnx2vkop.quant_scheme import scheme_name_for_flags
    covered = {parse_quant_scheme(n).weight for n in quant_scheme_names()}
    assert {"fp32", "fp16", "bf16", "int8", "fp8e4m3", "fp8e5m2", "int4",
            "nf4", "nvfp4", "kq2", "kq3", "kq4", "awq"} <= covered
    for quant in ("fp32", "fp16", "bf16", "int8", "fp8e4m3", "fp8e5m2",
                  "int4", "nf4", "nvfp4", "kq2", "kq3", "kq4"):
        assert scheme_name_for_flags(quant) is not None, quant
    assert scheme_name_for_flags("int8", w8a8=True) == "w8a8"
    for awq in ("int4", "nf4", "nvfp4", "int8", "fp8e4m3", "fp8e5m2"):
        assert scheme_name_for_flags("awq", awq_format=awq) == f"awq-{awq}"


def test_scheme_replacement_names_resolve_back_to_the_same_weight():
    from onnx2vkop.quant_scheme import scheme_name_for_flags
    for quant in ("int8", "fp8e4m3", "fp8e5m2", "int4", "nf4", "nvfp4",
                  "kq2", "kq3", "kq4"):
        name = scheme_name_for_flags(quant)
        assert parse_quant_scheme(name).weight == quant
    for awq in ("int4", "nf4", "nvfp4", "int8", "fp8e4m3", "fp8e5m2"):
        name = scheme_name_for_flags("awq", awq_format=awq)
        s = parse_quant_scheme(name)
        assert (s.weight, s.awq_format) == ("awq", awq)


def test_every_scheme_weight_is_a_known_q_choice():
    """A scheme's weight is fed straight into `-q`, so it has to be a value the
    -q argument takes -- a name in one table and not the other is exactly the
    drift this option exists to stop. Reads the choices off the real parser."""
    import argparse as _ap
    import sys as _sys
    from onnx2vkop import cli
    recorded = {}
    original = _ap.ArgumentParser.parse_args

    def capture(self, *a, **k):
        for action in self._actions:
            if action.dest == "quant":
                recorded["quant"] = set(action.choices)
        return original(self, *a, **k)

    saved = _sys.argv
    try:
        _sys.argv = ["cli", "-i", "x.onnx"]
        _ap.ArgumentParser.parse_args = capture
        cli.parse_args()
    finally:
        _ap.ArgumentParser.parse_args = original
        _sys.argv = saved
    assert "quant" in recorded
    for name in quant_scheme_names():
        w = parse_quant_scheme(name).weight
        assert w in recorded["quant"], (
            f"--quant-scheme {name} names weight {w!r}, which -q does not take")


def test_converter_reexports_the_scheme_layer():
    """`quant_scheme` is where the resolution lives; `converter` re-exports it
    so the long-standing import spelling keeps working. Pin that: a shim that
    silently stopped tracking the module would make two paths disagree."""
    from onnx2vkop import converter, quant_scheme

    for name in ("QuantScheme", "parse_quant_scheme", "quant_scheme_names",
                 "scheme_from_flags", "scheme_name_for_flags",
                 "resolve_precision", "activation_dtype",
                 "check_prequantized_agreement", "ACTIVATION_DTYPES"):
        assert getattr(converter, name) is getattr(quant_scheme, name), name


def test_scheme_table_agrees_with_the_format_facts():
    """A scheme may not restate a payload fact differently from quant_format.

    The scheme table spells out `weight_bits` / `weight_granularity` /
    `group_size` for every name, and the writer, dag's extent rule and
    quant_format's own gate derive the same three from the format. Two
    spellings of "how wide is an nf4 value" is exactly the drift this layer
    exists to stop, so the table is checked against the single source rather
    than trusted.
    """
    for name in quant_scheme_names():
        s = parse_quant_scheme(name)
        fmt = (s.awq_format if s.weight == "awq" else s.weight)
        if s.weight_bits is None:      # fp32/fp16/bf16: a width, not a payload
            assert fmt not in quant_format.BITS, name
            continue
        assert s.weight_bits == quant_format.BITS[fmt], name
        assert s.weight_granularity == quant_format.granularity(fmt), name
        if s.weight_granularity == "group":
            assert s.group_size == quant_format.effective_group(
                fmt, s.group_size), name
            quant_format.check_group(fmt, s.group_size)


@pytest.mark.parametrize("name,want", [
    ("w8a8", ("int8", "fp16", True)),
    ("w4a16", ("int4", "fp16", False)),
    ("nf4a16", ("nf4", "fp16", False)),
    ("nvfp4a16", ("nvfp4", "fp16", False)),
    ("fp8a16", ("fp8e4m3", "fp16", False)),
    ("w8a16", ("int8", "fp16", False)),
])
def test_scheme_maps_to_the_flags(name, want):
    scheme = parse_quant_scheme(name)
    assert (scheme.weight, scheme.act, scheme.act_bits is not None) == want


def test_nvfp4_scheme_pins_the_fixed_block():
    assert parse_quant_scheme("nvfp4a16").group_size == 16


def test_scheme_from_flags_reproduces_the_named_scheme():
    """`-q int8 --w8a8` and `--quant-scheme w8a8` must land on the SAME resolved
    intent; that equality is what makes the flag path safe to keep."""
    from_flags = scheme_from_flags("int8", "fp16", True, 64)
    named = parse_quant_scheme("w8a8")
    assert (from_flags.weight, from_flags.act, from_flags.weight_bits,
            from_flags.act_bits, from_flags.weight_granularity) == (
        named.weight, named.act, named.weight_bits, named.act_bits,
        named.weight_granularity)


@pytest.mark.parametrize("quant,w8a8,group", [
    ("int4", True, 64),    # an int8 activation over a non-int8 weight
    ("fp16", True, 64),
    ("fp32", True, 64),
    ("int4", False, 0),    # a 4-bit group with no positive group size
])
def test_resolve_rejects_contradictory_quant_flags(quant, w8a8, group):
    """The silent-no-op class: these used to convert a graph and only print
    "no MatMul satisfied the DP4A gates" (or ship a 4-bit weight with a group
    of 0) after the work was done."""
    with pytest.raises(ValueError):
        resolve_precision(quant, None, None, w8a8=w8a8, group_size=group)


def test_resolve_allows_bare_w8a8_for_a_prequantized_file():
    """`--w8a8` with no -q is legitimate: the file may already carry int8
    weights, and the fold reports at graph time if none is found."""
    assert resolve_precision(None, None, None, w8a8=True) == (None, "fp16")


@pytest.mark.parametrize("act", ["bf16", "fp32"])
def test_resolve_rejects_w8a8_off_the_fp16_activation_domain(act):
    """The DP4A fold requires a float16 MatMul output, so w8a8 under another
    activation width would match nothing and print a no-op after the graph was
    prepared. It has to fail at resolution."""
    with pytest.raises(ValueError):
        resolve_precision("int8", act, None, w8a8=True)


def test_scheme_contradicting_an_explicit_flag_is_an_error():
    from onnx2vkop import cli
    import sys as _sys

    def parse(argv):
        saved = _sys.argv
        try:
            _sys.argv = ["cli", "-i", "x.onnx"] + argv
            args = cli.parse_args()
        finally:
            _sys.argv = saved
        return cli._apply_quant_scheme(args)

    with pytest.raises(ValueError):
        parse(["--quant-scheme", "w8a8", "-q", "int4"])
    with pytest.raises(ValueError):
        parse(["--quant-scheme", "w4a16", "--w8a8"])
    with pytest.raises(ValueError):
        parse(["--quant-scheme", "nvfp4a16", "--group-size", "32"])


def test_scheme_accepts_an_explicit_device_act_and_group():
    """The float activation width and the 4-bit group are orthogonal tunables:
    `--quant-scheme fp8a16 --act bf16` and `--quant-scheme w4a16
    --group-size 32` refine the scheme rather than contradicting it."""
    from onnx2vkop import cli
    import sys as _sys

    def parse(argv):
        saved = _sys.argv
        try:
            _sys.argv = ["cli", "-i", "x.onnx"] + argv
            args = cli.parse_args()
        finally:
            _sys.argv = saved
        cli._apply_quant_scheme(args)
        return args

    a = parse(["--quant-scheme", "fp8a16", "--act", "bf16"])
    assert (a.quant, a.act) == ("fp8e4m3", "bf16")
    a = parse(["--quant-scheme", "w4a16", "--group-size", "32"])
    assert (a.quant, a.group_size) == ("int4", 32)
    a = parse(["--quant-scheme", "w8a8"])
    assert (a.quant, a.w8a8) == ("int8", True)


def test_group_scheme_validates_the_effective_group():
    """`--group-size 50` beside a kq scheme is not a conflict with the table
    entry -- it is an invalid EFFECTIVE scheme, and must fail here rather than
    at the streamed encode."""
    from onnx2vkop import cli
    import sys as _sys

    saved = _sys.argv
    try:
        _sys.argv = ["cli", "-i", "x.onnx", "--quant-scheme", "kq2a16",
                     "--group-size", "50"]
        args = cli.parse_args()
    finally:
        _sys.argv = saved
    with pytest.raises(ValueError):
        cli._apply_quant_scheme(args)


@pytest.mark.parametrize("name,want_weight,want_awq", [
    ("awq-int4", "awq", "int4"),
    ("awq-nf4", "awq", "nf4"),
    ("awq-nvfp4", "awq", "nvfp4"),
    ("awq-int8", "awq", "int8"),
    ("awq-fp8e4m3", "awq", "fp8e4m3"),
    ("awq-fp8e5m2", "awq", "fp8e5m2"),
])
def test_awq_schemes_name_their_grid(name, want_weight, want_awq):
    """AWQ is a transform plus a target grid; the scheme holds both, so
    `-q awq --awq-format X` becomes one name."""
    s = parse_quant_scheme(name)
    assert (s.weight, s.awq_format) == (want_weight, want_awq)


def test_deprecated_q_names_the_replacement_scheme(tmp_path):
    """-q keeps working, but prints the one string that replaces it. The hint
    has to be the scheme's exact name, driven through the real CLI on a tiny
    model so this is the line a user sees."""
    src, out = str(tmp_path / "m.onnx"), str(tmp_path / "m.vkopbin")
    tiny_fp32_model(src)
    rc, log = run(src, out, "-q", "int8")
    assert rc == 0, log[-1500:]
    assert "--quant-scheme w8a16" in log, log[-800:]


# --------------------------------------------------------------------------
# a pre-quantized file vs. an explicit -q: report, do not silently disagree
# --------------------------------------------------------------------------

class _FakeDag:
    def __init__(self, counts):
        self.prequantized_formats = counts


def test_prequantized_report_is_silent_when_the_flag_matches():
    dag = _FakeDag({"int8": 3})
    assert check_prequantized_agreement(dag, "int8") == []


def test_prequantized_report_names_the_mismatch():
    """`-q int4` on an int8 file keeps the int8 bytes (the import never
    re-encodes), so the artifact disagrees with the command line -- say so."""
    lines = check_prequantized_agreement(_FakeDag({"int8": 3}), "int4")
    assert len(lines) == 1
    assert "WARNING" in lines[0] and "3 int8" in lines[0]
    assert "-q int4" in lines[0] and "stay int8" in lines[0]


def test_prequantized_report_treats_fp32_as_keep_the_bytes():
    lines = check_prequantized_agreement(_FakeDag({"int4": 2}), "fp32")
    assert len(lines) == 1
    assert "keeping the file's own quantized weights" in lines[0]


def test_prequantized_report_maps_fp8_spellings():
    """The ONNX element type name and the -q value differ for fp8; a matching
    -q must not be reported as a mismatch."""
    assert check_prequantized_agreement(_FakeDag({"float8e4m3fn": 4}),
                                        "fp8e4m3") == []
    assert check_prequantized_agreement(_FakeDag({"float8e5m2": 4}),
                                        "fp8e5m2") == []


def test_prequantized_report_is_empty_on_a_float_graph():
    assert check_prequantized_agreement(_FakeDag({}), "int4") == []


def test_activation_dtype_reads_legacy_args():
    class A:
        pass
    a = A(); a.quant = "fp32"
    assert activation_dtype(a) == "fp32"
    a = A(); a.quant = "int4"; a.half_precision = "bf16"
    assert activation_dtype(a) == "bf16"
    a = A(); a.quant = "int4"; a.act = "fp32"
    assert activation_dtype(a) == "fp32"


def tiny_bf16_capable_model(path):
    """tiny_fp32_model's shape with Add(bias) for the Relu: MatMul (even N)
    and Add are both on the bf16 activation allow-list."""
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
    rng = np.random.default_rng(0)
    w = nh.from_array(rng.standard_normal((64, 64)).astype(np.float32), "w")
    b = nh.from_array(rng.standard_normal((64,)).astype(np.float32), "b")
    g = h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"]),
         h.make_node("Add", ["y", "b"], ["z"])],
        "g",
        [h.make_tensor_value_info("x", T.FLOAT, [4, 64])],
        [h.make_tensor_value_info("z", T.FLOAT, [4, 64])],
        [w, b])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, path)


def run(src, out, *extra):
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "-i", src, "-o", out, *extra],
        capture_output=True, text=True, cwd=PYPI)
    return p.returncode, p.stdout + p.stderr


@pytest.mark.parametrize("flags,io_dt,w_dt", [
    ([], "float16", "float16"),
    (["--act", "bf16"], "bfloat16", "bfloat16"),
    (["--half-precision", "bf16"], "bfloat16", "bfloat16"),
    (["--act", "fp32"], "float32", "float32"),
    (["-q", "fp32"], "float32", "float32"),
    (["-q", "int8"], "float16", "int8"),
    (["-q", "int8", "--act", "fp32"], "float32", "int8"),
], ids=["default", "act-bf16", "legacy-half", "act-fp32", "q-fp32",
        "int8", "int8-act-fp32"])
def test_cli_axes(tmp_path, flags, io_dt, w_dt):
    src, out = str(tmp_path / "m.onnx"), str(tmp_path / "m.vkopbin")
    if "bf16" in flags:
        # tiny_fp32_model ends in a Relu, which has no bf16 activation kernel
        # (core/Bf16Gate.hpp), so under bf16 the domain pass rightly keeps
        # that graph FP32. The flag is what is under test here, so give it
        # a graph whose ops all run bf16.
        tiny_bf16_capable_model(src)
    else:
        tiny_fp32_model(src)
    rc, log = run(src, out, *flags)
    assert rc == 0, log[-2000:]
    io, inits = dtypes_of(out)
    assert io == {"x": io_dt, "z": io_dt}, (io, log[-1500:])
    assert inits["w"] == w_dt, (inits, log[-1500:])
    if "--half-precision" in flags:
        assert "--half-precision is deprecated" in log


def test_cli_rejects_contradiction(tmp_path):
    src, out = str(tmp_path / "m.onnx"), str(tmp_path / "m.vkopbin")
    tiny_fp32_model(src)
    rc, log = run(src, out, "-q", "fp16", "--act", "fp32")
    assert rc != 0 and "-q fp16 --act fp32" in log, log[-800:]


def test_the_w8a8_awq_scheme_is_the_smoothquant_pairing():
    """AWQ's rescale in front of the int8 grid: `-q awq --awq-format int8
    --w8a8` used to be rejected by validate() because it compared `weight`
    against "int8" and saw "awq". Every field the w8a8 kernel contract reads
    has to agree with plain w8a8; only the transform differs."""
    from onnx2vkop.quant_scheme import scheme_from_flags
    named = parse_quant_scheme("w8a8-awq")
    flagged = scheme_from_flags("awq", "fp16", True, 64, "int8")
    for s in (named, flagged):
        assert s.weight == "awq" and s.awq_format == "int8"
        assert s.weight_bits == 8 and s.weight_granularity == "channel"
        assert s.act_bits == 8 and s.act_granularity == "tensor"
        assert s.symmetric and s.act in ("", "fp16")
    named.validate()
    flagged.validate()
    plain = parse_quant_scheme("w8a8")
    # Identical on every kernel-facing field.
    for field in ("weight_bits", "weight_granularity", "act_bits",
                  "act_granularity", "act_format", "symmetric", "act"):
        assert getattr(named, field) == getattr(plain, field), field
