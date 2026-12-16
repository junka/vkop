"""The fused-elements op codes are a wire format shared by three files.

A `FusedElemwise` node carries its computation as a register program of
4-int words `(op_code, dst, a, b)`. Three places must agree on what each
op_code means:

  * `shaders/buffer/fused_elemwise.comp` executes it (`#define OP_*`),
  * `optimizer.py` emits it (`_FUSED_OP_CODES` + the special codes),
  * `tests/test_ort_lower.py`'s lowering (`ort_lower.py`'s `_FE_*` tables)
    re-expresses it as ONNX ops so the fused graph can be checked in ORT.

Nothing compared them. The shader's numbering is the authority, but a code
added to the shader and to `_FUSED_OP_CODES` but not to `ort_lower` turns the
ORT cross-check into a hard error on real models (`FusedElemwise op code N not
lowered`) — the only place that would notice is a conversion that happens to
produce that op.

The authoritative table is parsed out of the shader, so it cannot rot.
"""
from pathlib import Path

import pytest

from onnx2vkop import ort_lower
from onnx2vkop.optimizer import FusionOptimizer

_COMP = Path(__file__).resolve().parents[3] / "shaders" / "buffer" / "fused_elemwise.comp"


def shader_codes():
    """{op name as spelled after OP_, code} straight from the #defines."""
    codes = {}
    for line in _COMP.read_text().splitlines():
        line = line.strip()
        if not line.startswith("#define OP_"):
            continue
        parts = line.split()
        assert len(parts) >= 3, f"unparsed define: {line!r}"
        codes[parts[1][len("OP_"):]] = int(parts[2])
    assert codes, "parsed no OP_ defines — the parser needs updating"
    return codes


SHADER = shader_codes()

# ONNX spellings that differ from the shader's. Everything else is the plain
# upper-case of the op_type; the explicit entry makes a rename fail loudly
# instead of silently falling back to a different code.
_SHADER_NAME = {"LeakyRelu": "LEAKY"}


def test_the_shader_has_no_duplicate_codes():
    seen = {}
    for name, code in SHADER.items():
        assert code not in seen, \
            f"OP_{name} and OP_{seen[code]} both use code {code}"
        seen[code] = name


@pytest.mark.parametrize("on_type", sorted(FusionOptimizer._FUSED_OP_CODES))
def test_every_fusable_op_type_matches_the_shader(on_type):
    """Each ONNX op the chain matcher accepts has the shader's code for it,
    and the shader spells it the way the matcher assumes."""
    code = FusionOptimizer._FUSED_OP_CODES[on_type]
    shader_name = _SHADER_NAME.get(on_type, on_type.upper())
    assert shader_name in SHADER, (
        f"{on_type} has no OP_{shader_name} in the shader; "
        f"shader defines {sorted(SHADER)}")
    assert SHADER[shader_name] == code, (
        f"{on_type}: optimizer says code {code}, shader says OP_{shader_name} "
        f"= {SHADER[shader_name]}")


def test_the_special_codes_match_the_shader():
    """SILU (14) and WHERE (12) are emitted by rewrites rather than by an
    op_type, so they are not in _FUSED_OP_CODES — they must still agree."""
    assert FusionOptimizer._FUSED_OP_CODES_SILU == SHADER["SILU"]
    assert FusionOptimizer._FUSED_OP_CODES_WHERE == SHADER["WHERE"]


def test_the_scalar_attribute_codes_are_unary_in_the_shader():
    """_FUSED_SCALAR_ATTR says these ops read their scalar from an ATTRIBUTE
    and put it in b's slot; the shader must expect exactly that."""
    assert FusionOptimizer._FUSED_SCALAR_ATTR, "table went empty"
    for on_type in FusionOptimizer._FUSED_SCALAR_ATTR:
        code = FusionOptimizer._FUSED_OP_CODES[on_type]
        assert code in SHADER.values()
    # LeakyRelu is the only one, and its b operand is the alpha.
    assert FusionOptimizer._FUSED_SCALAR_ATTR == {"LeakyRelu": "alpha"}
    assert SHADER["LEAKY"] == FusionOptimizer._FUSED_OP_CODES["LeakyRelu"]


def test_ort_lower_covers_every_op_the_optimizer_emits():
    """A code the folder can emit but ort_lower cannot re-express breaks the
    ORT cross-check on exactly the models that use it.

    WHERE is excluded: the shader reserves code 12, but no matcher emits it
    (the chain fuser never grew a Where arm), so there is nothing to lower.
    `test_where_is_still_unemitted` below pins that.
    """
    covered = (set(ort_lower._FE_BINARY) | set(ort_lower._FE_UNARY)
               | {ort_lower._FE_CAST, ort_lower._FE_SILU}
               | set(ort_lower._FE_SCALAR_ATTR))
    emitted = (set(FusionOptimizer._FUSED_OP_CODES.values())
               | {FusionOptimizer._FUSED_OP_CODES_SILU})
    missing = sorted(emitted - covered)
    assert not missing, (
        f"codes {missing} are emit-able but not lowered by ort_lower: "
        f"extend _FE_BINARY/_FE_UNARY/_FE_SCALAR_ATTR")


def test_where_is_still_unemitted():
    """If a pass ever starts emitting WHERE, ort_lower needs a lowering for it
    (and the 'next-reg' operand the shader comment mentions must actually
    exist). Fail here rather than at conversion time on a real model."""
    assert FusionOptimizer._FUSED_OP_CODES_WHERE not in \
        set(FusionOptimizer._FUSED_OP_CODES.values())


def test_ort_lower_names_are_the_shader_names():
    """The lowerer's ONNX op name for a code and the optimizer's op_type for
    that same code must be the same string — otherwise the ORT graph checks a
    different operator than the shader implements."""
    for code, on_type in FusionOptimizer._FUSED_OP_CODES.items():
        name = (ort_lower._FE_BINARY.get(code) or ort_lower._FE_UNARY.get(code)
                or ort_lower._FE_SCALAR_ATTR.get(code))
        if name is None:
            continue
        assert name == on_type, (
            f"code {code}: ort_lower lowers to {name!r}, optimizer calls it "
            f"{on_type!r}")
