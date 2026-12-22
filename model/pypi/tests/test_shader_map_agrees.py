"""shader_map.py and core/ShaderKeys.hpp must describe the same op → shader table.

The Python side drives onnx2vkop's per-model archive filtering;
the C++ side drives Runtime::LoadModel's post-create_from_type `override_spv()`
lookup. A divergence between them is silent at conversion time and shows up
later as either:

  * a model whose archive lacks a shader the graph dispatches on
    (Runtime finds no key and Operator::resolve_primary_spv throws with "this
    libvkop carries no built-in SPIR-V"), or
  * a full-archive run that ships bytes for a shader no graph ever uses, which
    just wastes space.

Both cases pass tests that only exercise the "everything works" path (llm_chat
with the embedded build), so the drift has to be caught here, at the point of
truth. This test parses:

  1. core/ShaderKeys.hpp's `lookup_spec` switch, giving {OpType enum → (image,
     buffer, img_fp16, buf_fp16)}.
  2. ops/Ops.hpp's `convert_opstring_to_enum`, giving {ONNX op_type string →
     OpType enum}. Multiple strings map to one enum (Conv and Conv2d both →
     OpType::CONV2D); we require the Python table to have an entry for every
     string the C++ side recognises.

Then we cross-check the two against shader_map._PRIMARY, keyed by op_type
string. Any drift in either direction fails loudly.
"""
import os
import re
from typing import Dict, Tuple

import pytest

from onnx2vkop import shader_map

REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
SHADER_KEYS_CPP = os.path.join(REPO_ROOT, "core", "ShaderKeys.hpp")
OPS_HPP = os.path.join(REPO_ROOT, "ops", "Ops.hpp")


def _parse_enum_to_shader_spec(path: str) -> Dict[str, Tuple[str, str, bool, bool]]:
    with open(path) as f:
        text = f.read()
    m = re.search(r"auto lookup_spec = \[\]\(T t\)[^{]*\{(.*?)\n    \};", text, re.DOTALL)
    assert m, "could not locate lookup_spec lambda in ShaderKeys.hpp"
    body = m.group(1)
    # Multiple `case T::NAME:` clauses may fall through to one return, so
    # collect all case labels leading up to each return.
    spec_by_enum: Dict[str, Tuple[str, str, bool, bool]] = {}
    pending_cases: list = []
    for line in body.splitlines():
        line = line.strip()
        cm = re.match(r"^case T::([A-Z][A-Z0-9_]*):$", line)
        if cm:
            pending_cases.append(cm.group(1))
            continue
        rm = re.match(r"^return \{([^}]+)\};", line)
        if rm and pending_cases:
            parts = [p.strip() for p in rm.group(1).split(",")]
            if len(parts) != 4:
                continue
            image = _parse_str_or_null(parts[0])
            buffer_ = _parse_str_or_null(parts[1])
            img_fp16 = parts[2] == "true"
            buf_fp16 = parts[3] == "true"
            for e in pending_cases:
                spec_by_enum[e] = (image, buffer_, img_fp16, buf_fp16)
            pending_cases = []
    return spec_by_enum


def _parse_str_or_null(raw: str):
    if raw == "nullptr":
        return None
    m = re.match(r'^"([^"]+)"$', raw)
    if m:
        return m.group(1)
    # Fall through: unknown shapes (e.g. "default:") skip silently.
    return None


def _parse_opstring_to_enum(path: str) -> Dict[str, str]:
    """{ONNX-style op_type string: OpType enum member name}.

    A clause may accept several spellings for one enum (`Conv2d` and `Conv`
    both return CONV2D), and enum members contain digits, so this walks the
    body collecting `name == "…"` conditions until the `return` that consumes
    them rather than pairing one string with one enum.
    """
    with open(path) as f:
        text = f.read()
    m = re.search(
        r"inline OpType convert_opstring_to_enum\([^)]*\)\s*\{(.*?)\n\}",
        text,
        re.DOTALL,
    )
    assert m, "could not locate convert_opstring_to_enum in Ops.hpp"
    result: Dict[str, str] = {}
    pending: list = []
    for raw in m.group(1).splitlines():
        line = raw.strip()
        pending.extend(re.findall(r'name == "([^"]+)"', line))
        rm = re.search(r"return vkop::ops::OpType::([A-Z][A-Z0-9_]*);", line)
        if rm:
            for name in pending:
                result[name] = rm.group(1)
            pending = []
    return result


@pytest.mark.skipif(
    not (os.path.exists(SHADER_KEYS_CPP) and os.path.exists(OPS_HPP)),
    reason="core/ShaderKeys.hpp or ops/Ops.hpp not present",
)
def test_python_table_matches_cpp_table():
    enum_to_spec = _parse_enum_to_shader_spec(SHADER_KEYS_CPP)
    name_to_enum = _parse_opstring_to_enum(OPS_HPP)
    # Every op_type string C++ accepts must be in shader_map._PRIMARY or
    # explicitly host-only (Shape/Squeeze/Unsqueeze/Identity).
    HOST_ONLY = {"Shape", "Squeeze", "Unsqueeze", "VisualGridEmbed"}
    missing = sorted(
        n for n, e in name_to_enum.items()
        if n not in shader_map._PRIMARY and n not in HOST_ONLY
    )
    assert not missing, (
        f"convert_opstring_to_enum accepts {missing} that shader_map._PRIMARY "
        "does not know"
    )
    # For every alias group (Conv/Conv2d, MaxPool/MaxPool2d/Maxpool2d, ...),
    # the shader spec C++ reports must match what shader_map reports for the
    # same string.
    for name, enum in name_to_enum.items():
        if name in HOST_ONLY:
            continue
        if enum not in enum_to_spec:
            continue  # host-only (SHAPE, SQUEEZE, UNSQUEEZE) or unknown
        cpp = enum_to_spec[enum]
        py = shader_map._PRIMARY[name]
        # Spec is (image_basename, buffer_basename, img_fp16, buf_fp16).
        # Python may store None for a missing side; C++ uses nullptr → None
        # after _parse_str_or_null.
        assert tuple(py) == cpp, (
            f"op_type {name!r} (enum {enum}) disagrees: "
            f"python {tuple(py)} vs cpp {cpp}"
        )


def test_secondary_keys_exist_in_master_archive():
    """Every (op, backend) secondary key must exist in the master archive or
    a filtered per-model archive will silently drop it. A filtered archive
    miss at LoadModel time means the op resolves no shader and the whole model
    becomes unrunnable — this catches it at build/CI time instead.

    The fp8 hardware-decode group is the one exception, and only as a group:
    CMake builds those modules only when the configure-time glslc accepts
    GL_EXT_float_e4m3, so a master built with the system 1.3.275 shaderc has
    none of them. All present or all absent — a partial group is an
    inconsistent archive (partial rebuild, hand-edited file) and fails here.
    """
    from filter_shaders import read_master  # tools/ on sys.path in the CLI

    master_path = os.path.join(REPO_ROOT, "build", "vkop_shaders.bin")
    if not os.path.exists(master_path):
        pytest.skip("master archive not built yet (no build/vkop_shaders.bin)")
    master = read_master(master_path)
    f8_present = [k for k in shader_map.FP8_HW_KEYS if k in master]
    assert len(f8_present) in (0, len(shader_map.FP8_HW_KEYS)), (
        "the fp8 hardware-decode group is partly present in "
        f"{master_path}: found {f8_present}. CMake emits those keys "
        "under one VKOP_GLSLC_HAS_FLOAT8 gate, so a partial group means a "
        "stale or hand-edited archive — rebuild it."
    )
    f8_absent_ok = not f8_present
    # The DP4A key is conditional on a different build gate
    # (VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT), so it can be absent for the same
    # class of reason. Checked as a group too, so a partial group still fails.
    dp4a_present = [k for k in shader_map.DP4A_KEYS if k in master]
    assert len(dp4a_present) in (0, len(shader_map.DP4A_KEYS)), (
        "the DP4A group is partly present in "
        f"{master_path}: found {dp4a_present}. CMake emits those keys under "
        "one VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT gate, so a partial group "
        "means a stale or hand-edited archive — rebuild it."
    )
    dp4a_absent_ok = not dp4a_present
    # The native BF16 coopmat key is conditional on the configure-time glslc
    # accepting BFloat16CooperativeMatrixKHR, so it can be absent for the same
    # class of reason. Group check, same shape as the two above.
    bf16_coop_present = [k for k in shader_map.BF16_COOP_KEYS if k in master]
    assert len(bf16_coop_present) in (0, len(shader_map.BF16_COOP_KEYS)), (
        "the native BF16 coopmat group is partly present in "
        f"{master_path}: found {bf16_coop_present}. CMake emits those keys "
        "under one glslc probe, so a partial group means a stale or "
        "hand-edited archive — rebuild it."
    )
    bf16_coop_absent_ok = not bf16_coop_present
    bf16_frag_present = [k for k in shader_map.BF16_FRAG_KEYS if k in master]
    assert len(bf16_frag_present) in (0, len(shader_map.BF16_FRAG_KEYS)), (
        "the in-fragment softmax bf16 attention group is partly present in "
        f"{master_path}: found {bf16_frag_present}. CMake emits those keys "
        "under one maintenance1 glslc probe, so a partial group means a "
        "stale or hand-edited archive — rebuild it."
    )
    bf16_frag_absent_ok = not bf16_frag_present
    # The fp8 cooperative-matrix group (route kCoopmatFp8) is conditional on the
    # narrower VKOP_GLSLC_HAS_FLOAT8_COOPMAT gate (glslc accepting
    # GL_EXT_float_e4m3 at --target-env=vulkan1.3), so it can be absent even on
    # a master that carries the FP8_HW_KEYS group. Group check, same shape.
    f8_coop_present = [k for k in shader_map.FP8_COOP_KEYS if k in master]
    assert len(f8_coop_present) in (0, len(shader_map.FP8_COOP_KEYS)), (
        "the fp8 cooperative-matrix group is partly present in "
        f"{master_path}: found {f8_coop_present}. CMake emits those keys under "
        "one VKOP_GLSLC_HAS_FLOAT8_COOPMAT gate, so a partial group means a "
        "stale or hand-edited archive — rebuild it."
    )
    f8_coop_absent_ok = not f8_coop_present
    # The legacy GL_NV_cooperative_matrix group (route kCoopmat / kCoopmatI8
    # on NV-only drivers) is conditional on the configure-time glslc accepting
    # GL_NV_cooperative_matrix + GL_NV_integer_cooperative_matrix. Group check,
    # same shape as the others.
    nv_coop_present = [k for k in shader_map.NV_COOP_KEYS if k in master]
    assert len(nv_coop_present) in (0, len(shader_map.NV_COOP_KEYS)), (
        "the legacy NV coopmat group is partly present in "
        f"{master_path}: found {nv_coop_present}. CMake emits those keys "
        "under one VKOP_GLSLC_HAS_NV_COOP gate, so a partial group means a "
        "stale or hand-edited archive — rebuild it."
    )
    nv_coop_absent_ok = not nv_coop_present
    for (op, backend), keys in shader_map._SECONDARY.items():
        for k in keys:
            if f8_absent_ok and k in shader_map.FP8_HW_KEYS:
                continue
            if dp4a_absent_ok and k in shader_map.DP4A_KEYS:
                continue
            if bf16_coop_absent_ok and k in shader_map.BF16_COOP_KEYS:
                continue
            if bf16_frag_absent_ok and k in shader_map.BF16_FRAG_KEYS:
                continue
            if f8_coop_absent_ok and k in shader_map.FP8_COOP_KEYS:
                continue
            if nv_coop_absent_ok and k in shader_map.NV_COOP_KEYS:
                continue
            assert k in master, (
                f"secondary key {k!r} declared for ({op}, {backend}) is not "
                "in the master archive -- either the shader was never "
                "compiled or the table lists a stale name"
            )


def test_fp16_buffer_ops_list_both_bda_variants():
    """An op whose buffer shader has a dual fp16 build asks the archive for
    <base>_bda_fp16 when the tensor is fp16 (Operator::try_build_bda_pipeline
    appends _fp16). If that key is not also listed as a secondary variant,
    onnx2vkop never embeds it and the op silently falls back to descriptors.
    The master-archive test cannot see this: the key exists in the master,
    it just never reaches the model. MaxPool was exactly this gap."""
    missing = []
    for op, (_img, buf, _img16, buf16) in shader_map._PRIMARY.items():
        if not buf or not buf16:
            continue
        row = set(shader_map._SECONDARY.get((op, "buffer"), []))
        base = f"buffer_{buf}_bda"
        if base in row and f"{base}_fp16" not in row:
            missing.append((op, f"{base}_fp16"))
    assert not missing, (
        "these fp16 buffer ops ship the fp32 BDA key but not its fp16 twin: "
        f"{missing}; add <base>_bda_fp16 to shader_map._SECONDARY"
    )


def test_every_literal_resolve_spv_key_is_declared():
    """The other direction: every key an op hard-codes into
    Operator::resolve_spv() must appear in shader_map._SECONDARY.

    Those are the pipelines Runtime never sees (they are built lazily inside
    set_runtime_device from a device-feature or dtype test), so nothing derives
    their archive key from the op table -- the C++ literal is the only place it
    exists. Omit one and a converted model's subset simply lacks it: the op
    resolves no shader and loses that kernel, with
    only a runtime warning to say so. This is the silent half of the drift the
    master-archive test above cannot see, because the key does exist in the
    master (CMake compiled it) -- it just never reaches the model.
    """
    ops_dir = os.path.join(REPO_ROOT, "ops")
    literals = set()
    for name in sorted(os.listdir(ops_dir)):
        if not name.endswith((".hpp", ".cpp")):
            continue
        with open(os.path.join(ops_dir, name)) as f:
            literals.update(
                re.findall(r'resolve_spv\(\s*"([^"]+)"', f.read()))
    shipped = {k for keys in shader_map._SECONDARY.values() for k in keys}
    missing = sorted(literals - shipped)
    assert not missing, (
        f"ops/ builds pipelines with {missing}, which shader_map._SECONDARY "
        "does not list, so onnx2vkop never embeds them into a model's archive"
    )


def test_every_coop_module_key_is_declared():
    """CoopModule tables in ops/Matmul.hpp name their shader as a struct
    field, not a resolve_spv("literal"), so
    test_every_literal_resolve_spv_key_is_declared cannot see them.

    Those tables are the tile menus kFp16Modules / kI8Modules: the loader
    probes each listed tile and asks the archive for that key. A key missing
    from shader_map._SECONDARY is never embedded into a converted model, so at
    load time every MatMul logs "needs the shader variant ..." and silently
    falls through to the next listed tile. The model still answers correctly,
    which is what makes it easy to miss: the cost is a failed lookup per op and
    the loss of the tile the device actually listed.

    buffer_matmul_coop_i8_16x8x32 was exactly this case — CMake built it,
    kI8Modules probed it, and only the _bda spelling was declared.

    The retired `_p16` A/B controls are the exception: the table keeps them so
    VKOP_COOP_FORCE_P16 can measure the old two-variant scheme against the
    runtime-stride form on one binary, but no default route selects them. They
    are named in shader_map.COOP_P16_CONTROL_KEYS and must NOT ship in a
    converted model — six dead ~41 KiB modules per model. Excluded here so the
    table's A/B rows do not force them back into every archive.
    """
    txt = open(os.path.join(REPO_ROOT, "ops", "Matmul.hpp")).read()
    probed = set()
    for table in re.finditer(
            r"static constexpr CoopModule (k\w+)\[\] = \{(.*?)\n    \};",
            txt, re.DOTALL):
        probed.update(re.findall(r'"([^"]+)"', table.group(2)))
    assert probed, "could not locate the CoopModule tables in Matmul.hpp"
    # Guard the exclusion: a key must be a real probed table row, or the
    # control list is stale and silently exempting something it should not.
    unknown_controls = sorted(set(shader_map.COOP_P16_CONTROL_KEYS) - probed)
    assert not unknown_controls, (
        f"shader_map.COOP_P16_CONTROL_KEYS names {unknown_controls}, which no "
        "CoopModule table in ops/Matmul.hpp probes -- the list is stale"
    )
    probed -= set(shader_map.COOP_P16_CONTROL_KEYS)
    declared = {k for keys in shader_map._SECONDARY.values() for k in keys}
    missing = sorted(probed - declared)
    assert not missing, (
        f"ops/Matmul.hpp probes coopmat tiles {missing} that "
        "shader_map._SECONDARY does not list, so onnx2vkop never embeds them "
        "and the loader falls through to the next listed tile on every MatMul"
    )
    # The BDA twins are built by the same probe loop (make_coop_bda_pipe
    # appends "_bda"), so a declared tile without its twin loses the BDA path.
    missing_bda = sorted(f"{k}_bda" for k in probed if f"{k}_bda" not in declared)
    assert not missing_bda, (
        f"coopmat tiles {missing_bda} are probed but their BDA build is not "
        "declared in shader_map._SECONDARY"
    )


# ------------------------------------------------------------- kernel plan
# Model.kernel_plans is written into every .vkopbin and read by
# Runtime::kernel_key_for_node in place of the C++ table, and the per-model
# archive is filtered from the same rows. So the plan is now a third copy of
# the op -> key decision; these tests pin it to the two that came before.
def _legacy_key_selection(op_types, backend, emit_fp16=True):
    """The formula shader_keys_for_model used before the plan existed:
    this backend's primary keys + this backend's secondary pipelines -- plus,
    since the bf16 activation builds, the `_bf16` twin of every BUFFER dual
    shader (same source, -DFP16 -DBF16; the image backend has no bf16)."""
    keys = set()
    for op in set(op_types):
        primary = shader_map._primary_keys(op, backend, emit_fp16)
        keys.update(primary)
        if backend == "buffer" and emit_fp16 and len(primary) > 1:
            keys.add(primary[1].replace("_fp16", "_bf16"))
        keys.update(shader_map._SECONDARY.get((op, backend), ()))
    return keys


def test_plan_reproduces_the_legacy_key_selection():
    """The plan-derived selection must equal the formula it replaced, for
    every op and backend. A difference means an already-converted model (or
    one reconverted today) would lose a shader its graph dispatches."""
    ops = shader_map.known_ops()
    for op in sorted(ops, key=str):
        for backend in ("buffer", "image"):
            for emit_fp16 in (True, False):
                got = shader_map.shader_keys_for_model(
                    [op], backend=backend, emit_fp16=emit_fp16)
                want = _legacy_key_selection([op], backend, emit_fp16)
                assert got == want, (op, backend, emit_fp16, got, want)
    for backend in ("buffer", "image"):
        assert (shader_map.shader_keys_for_model(ops, backend=backend)
                == _legacy_key_selection(ops, backend))
    assert (shader_map.shader_keys_for_model(ops, backend="auto")
            == (_legacy_key_selection(ops, "buffer")
                | _legacy_key_selection(ops, "image")))


def test_plan_variants_carry_their_backend_prefix():
    """A pinned backend keeps only the variants matching its prefix (the
    selection _SECONDARY used to make), so a variant spelled with the other
    backend's prefix would be dropped from that archive."""
    for (op, backend), keys in shader_map._SECONDARY.items():
        for k in keys:
            assert k.startswith(backend + "_"), (op, backend, k)


def test_plan_cells_are_post_fallback():
    """Each cell is the key the runtime will ask for, not a raw basename:
    an op without a variant on a backend resolves to the other backend's
    spelling (Attention is buffer-only), and an op that is not in
    DUAL_FP16_SHADERS repeats its fp32 key in the fp16 cell rather than
    leaving the cell empty and letting the runtime guess.

    The image->buffer direction still has to be covered even though no op is
    image-only any more -- it is the half that produced the "image_gemm"
    phantom key, so the fallback itself is what must stay exercised.
    """
    attention = shader_map.plan_for_op("Attention")
    assert attention["image"] == "buffer_attention"
    assert attention["image_fp16"] == "buffer_attention_fp16"
    assert attention["buffer"] == "buffer_attention"
    # AveragePool gained a real buffer variant; its cells must not fall back.
    averagepool = shader_map.plan_for_op("AveragePool")
    assert averagepool["buffer"] == "buffer_averagepool"
    assert averagepool["buffer_fp16"] == "buffer_averagepool"
    # MaxPool gained a real buffer variant; its cells must not fall back.
    maxpool = shader_map.plan_for_op("MaxPool")
    assert maxpool["buffer"] == "buffer_maxpool2d"
    assert maxpool["buffer_fp16"] == "buffer_maxpool2d_fp16"
    # dual: Conv has both an fp32 and an fp16 shader per backend
    assert shader_map.plan_for_op("Conv")["buffer_fp16"] == "buffer_conv2d_fp16"
    # not dual: Gemm's fp16 request resolves to the same shader
    assert shader_map.plan_for_op("Gemm")["buffer_fp16"] == "buffer_gemm"
    # Relu gained an fp16 buffer build; its image path is still single-build
    assert shader_map.plan_for_op("Relu")["buffer_fp16"] == "buffer_relu_fp16"
    assert shader_map.plan_for_op("Relu")["image_fp16"] == "image_relu"
    # host-only ops have no key under any spelling, hence no row
    for host_only in ("Shape", "Squeeze", "Unsqueeze", "Identity", "NotAnOp"):
        assert shader_map.plan_for_op(host_only) is None


RUNTIME_CPP = os.path.join(REPO_ROOT, "core", "runtime.cpp")


def _parse_fp16_dispatch_switch(path: str) -> set:
    """{OpType enum} whose fp16 build is chosen from the tensor dtype.

    The switch's fall-through groups each end in a return; a group is
    dtype-driven when the statement that produced it reads the tensor's
    storage (`typeid(uint16_t)`) and not when it hands back `precision`.
    Reading it through `half_width_kind()` counts too: that helper is the same
    query one level down, made to distinguish fp16 from bf16 -- both ride
    uint16_t storage, so its body is `dtype() == typeid(uint16_t)` plus an
    `elem_kind()` discriminator. Comment lines are skipped because the
    explanations in that switch talk about fp16 without deciding anything.
    """
    with open(path) as f:
        text = f.read()
    m = re.search(r"int op_shader_fp16\([^)]*\)\s*\{(.*?)\n\}", text, re.DOTALL)
    assert m, "could not locate op_shader_fp16 in core/runtime.cpp"
    driven, pending, chunk = set(), [], []

    def reads_the_dtype(line: str) -> bool:
        return "typeid(uint16_t)" in line or "half_width_kind(" in line

    def flush():
        if pending and any(reads_the_dtype(line) for line in chunk):
            driven.update(pending)
        del pending[:]
        del chunk[:]

    for raw in m.group(1).splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        # Enum members carry digits (CONV2D, MAXPOOL2D); a label that does not
        # match one is a statement, not a case.
        cm = re.match(r"^case ops::OpType::([A-Z][A-Z0-9_]*):$", line)
        if cm:
            if chunk:
                flush()
            pending.append(cm.group(1))
            continue
        if line.startswith("default:"):
            flush()
            continue
        # Statements before the first case (the `data_input == nullptr` guard,
        # the `switch` line) also read a dtype-adjacent expression, but they
        # belong to no group; ignoring them while `pending` is empty keeps the
        # prologue from being mistaken for a fall-through body.
        if pending:
            chunk.append(line)
    flush()
    return driven


@pytest.mark.skipif(not (os.path.exists(RUNTIME_CPP) and os.path.exists(OPS_HPP)),
                    reason="core/runtime.cpp or ops/Ops.hpp not present")
def test_fp16_dispatch_table_matches_the_runtime_switch():
    """shader_map._FP16_DTYPE_DRIVEN is the converter's copy of the runtime's
    `op_shader_fp16` case list, in ONNX op_type spellings.

    The domain pass (onnx2vkop/fp16_graph.py) decides an op's precision from
    this list, and the shipped converter cannot read C++ -- so a name that
    entered the switch on one side only would hand an FP16 artifact a node
    whose build comes from --precision instead of from its tensors. That is
    not a slow model, it is a wrong one, and nothing at run time reports it.
    """
    driven_enums = _parse_fp16_dispatch_switch(RUNTIME_CPP)
    name_to_enum = _parse_opstring_to_enum(OPS_HPP)
    by_enum: Dict[str, set] = {}
    for name, enum in name_to_enum.items():
        by_enum.setdefault(enum, set()).add(name)
    expected = {n for e in driven_enums for n in by_enum.get(e, ())}
    # A vkop-internal spelling C++ never accepts joins the group through the
    # shader it shares with an accepted alias ("Maxpool2d" vs "MaxPool2d").
    for name, spec in shader_map._PRIMARY.items():
        if name in name_to_enum or name in expected:
            continue
        if any(o in expected and shader_map._PRIMARY[o][1] == spec[1]
               for o in shader_map._PRIMARY):
            expected.add(name)
    assert expected == shader_map._FP16_DTYPE_DRIVEN, (
        f"runtime switch says {sorted(expected - shader_map._FP16_DTYPE_DRIVEN)} "
        f"are dtype-driven and the table misses them; "
        f"{sorted(shader_map._FP16_DTYPE_DRIVEN - expected)} are in the table "
        "but the switch dispatches them from precision_"
    )


def test_dtype_driven_also_requires_a_real_fp16_build():
    """An op in the switch with no dual build asks for a key that resolves to
    the fp32 shader, so `fp16_dtype_driven` has to say no anyway.

    TopK is exactly that: in the switch, keyed on para_.fp16 internally, but
    with a single buffer build. It must not be able to pull a graph into the
    FP16 domain.
    """
    assert "TopK" in shader_map._FP16_DTYPE_DRIVEN
    assert not shader_map.fp16_dtype_driven("TopK")
    assert shader_map.plan_for_op("TopK")["buffer_fp16"] == \
        shader_map.plan_for_op("TopK")["buffer"]
    for op in ("Conv", "MatMul", "GlobalAveragePool", "MaxPool", "Add"):
        assert shader_map.fp16_dtype_driven(op), op
    # Q/DQ are the other direction: no distinct fp16 build at all, but one
    # format-polymorphic module whose float width comes from the push constant
    # the op fills from the tensor dtype. They must be in the domain or an
    # external QDQ graph never reaches --w8a8's fp16-output gates.
    for op in ("QuantizeLinear", "DequantizeLinear"):
        assert op in shader_map._SINGLE_BUILD_DTYPE_DRIVEN, op
        assert shader_map.fp16_dtype_driven(op), op
        assert shader_map.plan_for_op(op)["buffer_fp16"] == \
            shader_map.plan_for_op(op)["buffer"]
    # Every single-build member must actually lack a dual build; otherwise the
    # exemption would be silently hiding an "asks for a key the archive never
    # carried" case the second half of fp16_dtype_driven exists to prevent.
    for op in shader_map._SINGLE_BUILD_DTYPE_DRIVEN:
        spec = shader_map._PRIMARY[op]
        assert not spec[3], (
            f"{op} is in _SINGLE_BUILD_DTYPE_DRIVEN but _PRIMARY says it has "
            "an fp16 buffer build; drop the exemption")
    # An op the switch does not even list cannot be in the domain either.
    for op in ("Gemm", "BatchNormalization", "AveragePool", "Where", "NotAnOp"):
        assert not shader_map.fp16_dtype_driven(op), op


def test_host_only_ops_have_no_shader_at_all():
    """fp16_graph treats them as dtype-neutral, which is only safe because
    they copy data without computing on it -- no key, no build, no choice."""
    for op in shader_map.HOST_ONLY_OPS:
        assert shader_map.plan_for_op(op) is None, op
        assert not shader_map.fp16_dtype_driven(op), op
