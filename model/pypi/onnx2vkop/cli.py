#!/usr/bin/env python3
"""Command-line interface for onnx2vkop."""

import argparse
import os.path as _osp
import sys
from pathlib import Path

import numpy as np
import onnx

# filter_shaders.py lives in tools/, outside the wheel. Reach it via a path
# hop so the CLI does not have to subprocess out to Python again.
_TOOLS = _osp.normpath(
    _osp.join(_osp.dirname(__file__), "..", "..", "..", "tools")
)
if _osp.isdir(_TOOLS) and _TOOLS not in sys.path:
    sys.path.append(_TOOLS)

try:
    # The command-line resolution layer is its own module: importing it must
    # not cost a full converter import (which pulls in the pass pipeline).
    from .quant_scheme import (
        parse_quant_scheme, quant_scheme_names, resolve_precision,
        scheme_name_for_flags,
    )
    from . import quant_format
    from . import shader_map
    from . import weight_stream
except ImportError:
    from quant_scheme import (
        parse_quant_scheme, quant_scheme_names, resolve_precision,
        scheme_name_for_flags,
    )
    import quant_format
    import shader_map
    import weight_stream

# filter_shaders may or may not be on sys.path yet (the block above appends
# tools/ when it exists); import lazily so a conversion still works, with a
# warning, in a checkout whose tools/ is missing.
try:
    import filter_shaders
except ImportError:
    filter_shaders = None  # build_embedded_archive reports it and moves on


def build_shader_subset(dag_model, master_path, backend="auto"):
    """Read the master archive and keep the keys this graph can dispatch.

    Returns (subset, missing, master_count): `subset` is {archive key:
    SPIR-V bytes} ready for filter_shaders.serialize()/write_subset(),
    `missing` lists the keys the graph asks for that the master doesn't
    have, and `master_count` is how many entries the master holds (for the
    summary lines). The op-type census comes from `dag_model.nodes`, the
    same set the CLI already prints in "Operator Statistics", mapped through
    shader_map.shader_keys_for_model — which is the same plan table
    dag_model.save_to_binary writes into the .vkopbin as Model.kernel_plans.

    backend="auto" (the default) takes the union of the buffer and image key
    sets. Which one the driver picks is a runtime choice -- Runtime defaults
    to the image backend and every in-tree driver calls
    set_backend_buffer(true) -- so a self-contained .vkopbin has to be able
    to answer for both, or a miss leaves the op with no shader at all --
    libvkop embeds no shaders of its own.
    shader_map already over-includes on purpose for the same reason; the
    unused half costs bytes in the file but never faults in, since the op
    never asks for it. Pin "buffer"/"image" for the tight set.
    """
    op_types = ({node.op_type for node in dag_model.nodes.values()} |
                set(getattr(dag_model, "extra_shader_ops", None) or []))
    keys = shader_map.shader_keys_for_model(op_types, backend=backend)
    master = filter_shaders.read_master(master_path)
    # The shared-memory probe module travels with every model when the master
    # carries it. It is not a KernelPlan key (no op dispatches it): Runtime
    # looks it up by name once at load to measure the device's real workgroup
    # shared-memory ceiling. Master archives built before the probe key existed
    # simply omit it and the runtime keeps the reported limit.
    if "buffer_smem_probe" in master:
        keys.add("buffer_smem_probe")
    subset = {k: master[k] for k in keys if k in master}
    # The fp8 hardware-decode group is present in the master only when it was
    # built by a glslc that understands GL_EXT_float_e4m3 (see
    # shader_map.FP8_HW_KEYS). Their absence is a configuration, not a gap:
    # the runtime's device gate never asks for them on a machine whose driver
    # lacks the extension, and an fp8 weight keeps the software decode
    # otherwise -- a slowdown, never a wrong answer. Report the group when it
    # is partly present only, since that IS an inconsistency.
    absent_f8 = [k for k in shader_map.FP8_HW_KEYS if k not in master]
    f8_group_absent = len(absent_f8) == len(shader_map.FP8_HW_KEYS)
    # Same for the DP4A group: its own CMake gate
    # (VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT), its own all-or-nothing check, and
    # its own reason an absence is a configuration rather than a gap -- the
    # route is additionally gated on VKOP_DP4A at run time, so nothing asks
    # for the key unless the operator opted in.
    absent_dp4a = [k for k in shader_map.DP4A_KEYS if k not in master]
    dp4a_group_absent = len(absent_dp4a) == len(shader_map.DP4A_KEYS)
    # And the native BF16 coopmat key: CMake's probe only emits it when the
    # build's glslc can generate BFloat16CooperativeMatrixKHR, so an old SDK
    # master legitimately lacks it. The runtime gate requires the extension,
    # the feature, the 16x16x16 tile and vulkanMemoryModel on top, so a device
    # that could use the route never sees a missing key, and one that cannot
    # never asks for it. A one-key group, spelled as one for the same reason
    # as DP4A_KEYS.
    absent_bf16_coop = [k for k in shader_map.BF16_COOP_KEYS if k not in master]
    bf16_coop_group_absent = (
        len(absent_bf16_coop) == len(shader_map.BF16_COOP_KEYS))
    # Same for the maintenance1 in-fragment softmax builds of that kernel.
    absent_bf16_frag = [k for k in shader_map.BF16_FRAG_KEYS if k not in master]
    bf16_frag_group_absent = (
        len(absent_bf16_frag) == len(shader_map.BF16_FRAG_KEYS))
    # And the legacy NV coopmat group: CMake only emits it when the build's
    # glslc accepts GL_NV_cooperative_matrix + GL_NV_integer_cooperative_matrix
    # (VKOP_GLSLC_HAS_NV_COOP), so an old SDK master lacks all of it. The host
    # gates on DeviceTraits::coopmat_nv at run time, so a device that cannot
    # run them never asks for a key.
    absent_nv_coop = [k for k in shader_map.NV_COOP_KEYS if k not in master]
    nv_coop_group_absent = (
        len(absent_nv_coop) == len(shader_map.NV_COOP_KEYS))
    # The keys above come from the graph's kernel plan, which records the
    # post-fallback spelling per (backend, precision) -- the exact string the
    # runtime will look up. So an absent one is a genuine gap, not a phantom:
    # there is no "image_gather" style entry to filter out, because an op with
    # no image variant already resolves to the buffer spelling. Report them
    # all: each one is a hard failure at
    # pipeline creation, and this is the only place that can say so before the
    # model is deployed. The conditionally-built fp8 group is the one
    # exception, and only when the whole group is absent.
    missing = sorted(k for k in keys
                     if k not in master
                     and not (f8_group_absent and k in shader_map.FP8_HW_KEYS)
                     and not (dp4a_group_absent and k in shader_map.DP4A_KEYS)
                     and not (bf16_coop_group_absent
                              and k in shader_map.BF16_COOP_KEYS)
                     and not (bf16_frag_group_absent
                              and k in shader_map.BF16_FRAG_KEYS)
                     and not (nv_coop_group_absent
                              and k in shader_map.NV_COOP_KEYS))
    if absent_f8 and not f8_group_absent:
        print(
            f"[shaders] {master_path} carries only part of the fp8 "
            f"hardware-decode group (missing {', '.join(absent_f8)}); a "
            "partial group means the archive is inconsistent, and the model "
            "will use the software fp8 decode for those routes. Rebuild the "
            "archive.",
            file=sys.stderr,
        )
    if absent_dp4a and not dp4a_group_absent:
        print(
            f"[shaders] {master_path} carries only part of the DP4A group "
            f"(missing {', '.join(absent_dp4a)}); a partial group means the "
            "archive is inconsistent, and VKOP_DP4A will fall back to the "
            "byte GEMV for those routes. Rebuild the archive.",
            file=sys.stderr,
        )
    if absent_bf16_coop and not bf16_coop_group_absent:
        print(
            f"[shaders] {master_path} carries only part of the native BF16 "
            f"coopmat group (missing {', '.join(absent_bf16_coop)}); a partial "
            "group means the archive is inconsistent, and those MatMuls will "
            "keep the software BF16 route. Rebuild the archive.",
            file=sys.stderr,
        )
    if absent_bf16_frag and not bf16_frag_group_absent:
        print(
            f"[shaders] {master_path} carries only part of the in-fragment "
            f"softmax BF16 attention group (missing "
            f"{', '.join(absent_bf16_frag)}); a partial group means the "
            "archive is inconsistent. Rebuild the archive.",
            file=sys.stderr,
        )
    if absent_nv_coop and not nv_coop_group_absent:
        print(
            f"[shaders] {master_path} carries only part of the legacy NV "
            f"coopmat group (missing {', '.join(absent_nv_coop)}); a partial "
            "group means the archive is inconsistent. Rebuild the archive.",
            file=sys.stderr,
        )
    return subset, missing, len(master)


def report_missing_keys(missing, master_path):
    if not missing:
        return
    for k in missing:
        print(f"[shaders] master has no {k!r}", file=sys.stderr)
    print(
        f"[shaders] {len(missing)} key(s) missing from {master_path}; "
        "an op whose shader is absent will fail at pipeline creation, since "
        "libvkop carries no built-in SPIR-V to fall back on.",
        file=sys.stderr,
    )


def resolve_master_archive(explicit=None):
    """Find the full vkop_shaders.bin to filter the per-model subset from.

    Precedence: --master-archive, then VKOP_MASTER_ARCHIVE, then the two
    build trees next to this checkout (build/, build-strip/). Returns
    (None, None) when nothing is found -- the caller warns and converts
    without an embedded archive rather than failing, since a converter run
    in an environment with no vkop build is legitimate.
    """
    import os
    if explicit:
        return Path(explicit), "--master-archive"
    env = os.environ.get("VKOP_MASTER_ARCHIVE")
    if env:
        return Path(env), "VKOP_MASTER_ARCHIVE"
    root = Path(__file__).resolve().parents[3]  # model/pypi/onnx2vkop -> repo root
    for rel in ("build/vkop_shaders.bin", "build-strip/vkop_shaders.bin"):
        for base in (root, Path.cwd()):
            cand = base / rel
            if cand.is_file():
                return cand, str(cand)
    return None, None


def newest_shader_source(root):
    """mtime of the most recently edited .comp, or None if the tree is absent."""
    best = None
    for p in root.glob("shaders/**/*.comp"):
        m = p.stat().st_mtime
        if best is None or m > best:
            best = m
    return best


def embed_shader_archive(dag_model, master_path, backend="auto", keys_out=None):
    """Build the per-model VKSP subset and return it as bytes to embed.

    The .vkopbin then carries its own shaders: Runtime::LoadModel takes them
    from the file -- there is no other source, since libvkop carries no
    built-in SPIR-V -- and the same rows decide which keys the runtime looks up
    (Model.kernel_plans).

    `keys_out`, when a mutable set/list is passed, receives the keys that were
    actually embedded. The caller needs them for save_to_binary: the plan must
    not name a variant the file does not carry (see shader_map.plan_for_op).
    """
    subset, missing, master_count = build_shader_subset(
        dag_model, master_path, backend)
    report_missing_keys(missing, master_path)
    if keys_out is not None:
        keys_out.update(subset)
    if not subset:
        return None
    # The embedded archive becomes authoritative at load time, so an archive
    # older than the shader sources is worth shouting about: the model would
    # carry kernels from before the edit and silently ignore the rebuild.
    src_mtime = newest_shader_source(Path(__file__).resolve().parents[3])
    if src_mtime is not None and master_path.stat().st_mtime < src_mtime:
        print(
            f"[shaders] WARNING: {master_path} is older than the newest "
            f"shader source in shaders/ -- the embedded SPIR-V is stale. "
            f"Rebuild (cmake --build <dir> --target shader_archive) and "
            f"reconvert.",
            file=sys.stderr,
        )
    blob = filter_shaders.serialize(subset)
    print(
        f"[shaders] embedded {len(subset)} of {master_count} shader(s) from "
        f"{master_path} ({len(blob):,} bytes) into the vkopbin"
    )
    return blob


def build_embedded_archive(args, dag_model, backend, keys_out=None):
    """Resolve the master archive and return the subset to embed, or None.

    Every failure path here is a warning plus a None return, never an abort:
    conversion always produces a model file. The no-archive case is still worth
    printing loudly: libvkop carries no built-in SPIR-V, so a model whose
    .vkopbin lacks the archive fails at op build time with the op and key named.

    `keys_out` is forwarded to embed_shader_archive: the caller hands the
    resulting set to save_to_binary so the kernel plan cannot name a variant
    the embedded archive does not carry.
    """
    if filter_shaders is None:
        print(f"[shaders] no filter_shaders.py under {_TOOLS}; converting "
              f"without an embedded archive", file=sys.stderr)
        return None
    master, how = resolve_master_archive(args.master_archive)
    if master is None:
        print(
            "[shaders] no vkop_shaders.bin found (looked at --master-archive, "
            "$VKOP_MASTER_ARCHIVE, build/vkop_shaders.bin, "
            "build-strip/vkop_shaders.bin); converting without an embedded "
            "archive. libvkop carries no SPIR-V of its own, so this .vkopbin "
            "will not be runnable: build the archive (cmake --build <dir> "
            "--target shader_archive) and reconvert.",
            file=sys.stderr,
        )
        return None
    print(f"[shaders] master archive: {master} (via {how})")
    return embed_shader_archive(dag_model, master, backend=backend,
                                keys_out=keys_out)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert and optimize ONNX models to VKOP format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic conversion
  onnx2vkop -i model.onnx

  # One name for the whole quantization intent. This replaces -q: one string
  # states the weight format AND whether the activation is quantized.
  onnx2vkop -i model.onnx --quant-scheme w8a8      # int8 weight + int8 activation
  onnx2vkop -i model.onnx --quant-scheme w4a16     # int4 weight, fp16 activation
  onnx2vkop -i model.onnx --quant-scheme nvfp4a16  # nvfp4 weight (g16), fp16 act
  onnx2vkop -i model.onnx --quant-scheme nf4a16    # nf4 codebook weight
  onnx2vkop -i model.onnx --quant-scheme kq4a16    # streamed K-major 4-bit
  onnx2vkop -i model.onnx --quant-scheme awq-nf4   # AWQ rescale + nf4 grid
  onnx2vkop -i model.onnx --quant-scheme awq-nf4 --awq-stats stats.npz
  onnx2vkop -i model.onnx --quant-scheme w4a16 --act bf16   # scheme + width
  onnx2vkop -i model.onnx --quant-scheme help      # list the names

  # The older spelling (-q and friends) still works and names the scheme it
  # maps to; --act and --group-size refine either spelling.
  onnx2vkop -i model.onnx -q int4 --act bf16     # == --quant-scheme w4a16 --act bf16
  onnx2vkop -i model.onnx -q int8 --w8a8         # == --quant-scheme w8a8
  onnx2vkop -i model.onnx -q awq --awq-format nf4 --group-size 64  # == awq-nf4
  onnx2vkop -i model.onnx -q fp16                # == --quant-scheme fp16
  onnx2vkop -i model.onnx -q int8 --act fp32     # weight-only, export's fp32 activations

  # An ONNX file that already carries quantized weights (QDQ): the import keeps
  # the file's bytes; `--quant-scheme fp32` / -q fp32 says so explicitly, and an
  # explicit -q naming a different format warns (it cannot re-encode them).

  # With all optimizations
  onnx2vkop -i model.onnx -u -r -b 4

  # Straight from a Hugging Face safetensors checkpoint (no ONNX export step;
  # weights are streamed from the shards)
  onnx2vkop --hf-checkpoint ~/models/Qwen3-4B -o qwen3_4b.vkopbin -q int4

  # Mixed precision: hold one layer's weights wide to localize an accuracy loss
  onnx2vkop -i model.onnx -q int4 --exclude-scope model.layers.0
  onnx2vkop -i model.onnx -q awq --awq-format nf4 \\
      --exclude-node '*/layers.1/attn/*' --exclude-downstream-of /embed
        """,
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("-i", "--input", help="Input ONNX model file path")
    src.add_argument(
        "--hf-checkpoint", metavar="DIR",
        help="Convert a Hugging Face checkpoint directory (config.json + "
             "*.safetensors) instead of an ONNX file. The architecture is "
             "traced on the meta device into a graph-only ONNX whose "
             "initializers point straight into the safetensors shards "
             "(external_data location/offset/length), so no weight byte is "
             "copied before the normal conversion streams them into the "
             ".vkopbin. Needs torch + transformers. See onnx2vkop/hf_import.py.",
    )
    parser.add_argument(
        "-o", "--output", help="Output VKOP binary file path (default: input_name.vkopbin; "
                               "with --hf-checkpoint, <checkpoint dir name>.vkopbin in "
                               "the current directory)"
    )
    parser.add_argument(
        "--hf-builder", metavar="MODULE:FN", default=None,
        help="--hf-checkpoint: the function that turns the config into a "
             "traceable graph (pkg.module:fn or path/to/file.py:fn), called as "
             "fn(config, torch_dtype, index) -> onnx2vkop.hf_import.GraphSpec. "
             "Default: a Llama-family decoder (llama/qwen2/qwen3/mistral) with "
             "the in-tree llm I/O contract -- inputs_embeds, position_ids, "
             "attention_bias, past_key_values_i -> logits, present_key_values_i.",
    )
    parser.add_argument(
        "--hf-trace-dtype", choices=["auto", "fp16", "fp32"], default="auto",
        help="--hf-checkpoint: width the graph is traced at. auto (default): "
             "fp32 under --act bf16/fp32 or for an fp32 checkpoint, else fp16. "
             "A weight stored at that width, or stored as bf16, is referenced "
             "in its shard; any other one is converted into a side file.",
    )
    parser.add_argument(
        "--hf-onnx", metavar="PATH", default=None,
        help="--hf-checkpoint: where to keep the intermediate graph-only ONNX "
             "(default: next to the output, <output stem>.graph.onnx). Its "
             "shard references are relative paths; ONNX Runtime and "
             "onnx.checker refuse a path that leaves the model's directory, so "
             "put it inside the checkpoint directory if you want to run it "
             "there too.",
    )
    parser.add_argument(
        "-q", "--quant", choices=["fp32", "fp16", "bf16", "int8", "fp8e4m3",
                                  "fp8e5m2", "int4", "nf4", "nvfp4", "awq",
                                  "kq2", "kq3", "kq4"],
        help="WEIGHT format, i.e. how initializer payloads are stored. The "
             "activation dtype is --act, a separate knob. fp32 (keep the "
             "export's weight bytes; implies --act fp32), fp16 (an FP16 "
             "artifact: weights follow the activation domain, and an op "
             "whose shader build does not follow the tensor dtype stays FP32 "
             "along with every tensor it touches; a refused domain pass is "
             "an error; see onnx2vkop/fp16_graph.py), int8 (per-column "
             "scale), an fp8 "
             "weight-only MatMul payload with a per-column scale (e4m3 or e5m2, "
             "one byte per value), a 4-bit weight-only MatMul payload with a "
             "per-K-group scale (int4 = signed nibble, nf4 = NF4 codebook index, "
             "nvfp4 = E2M1 nibble with an fp8 e4m3 scale per 16 values plus a "
             "per-tensor fp32 factor), bf16 (every "
             "float MatMul/Gemm B weight and Gather table becomes bfloat16, "
             "rounded to nearest even -- a bf16 source keeps its exact bits; "
             "no scale tensor; implies --keep-bf16), or awq (activation-aware "
             "rescaling in "
             "front of the format named by --awq-format). Without -q the "
             "float weights follow --act. Every byte format "
             "here, awq and bf16 included, skips the weights named by "
             "--exclude-node / "
             "--exclude-scope / --exclude-downstream-of; fp16 does not, see "
             "onnx2vkop/exclusion.py.",
    )
    parser.add_argument(
        "--quant-scheme", metavar="SCHEME",
        help="The whole quantization intent in one name. This REPLACES -q, "
             "--awq-format, --w8a8 and --group-size: -q still works but is the "
             "older spelling of one of these. Accepted schemes: "
             + ", ".join(quant_scheme_names()) + ". Each name is "
             "W<bits>A<bits> resolved against what a kernel can actually run: "
             "w8a16/w4a16/nf4a16/nvfp4a16/fp8a16/fp8e5m2a16 are weight-only "
             "(float activations), kq2a16/kq3a16/kq4a16 are the streamed "
             "K-major codebooks, awq-<grid> is AWQ's rescale in front of that "
             "grid, w8a8 is int8 weight AND int8 activation for the DP4A "
             "route, and fp32/fp16/bf16 are float artifacts. Combining it with "
             "an explicit -q/--awq-format/--w8a8 that disagrees is an error "
             "rather than one silently winning; --act (the float width) and "
             "--group-size (the group) refine the scheme instead. A file that "
             "already ships quantized weights (a QDQ graph) keeps them "
             "regardless; `--quant-scheme fp32` is the spelling that says so "
             "explicitly.",
    )
    parser.add_argument(
        "--expert-quant", choices=("none", "int8", "kq2", "kq3", "kq4"),
        default="none",
        help="Weight format of routed MoE expert pools (MoeGateUp/MoeDown, "
             "e.g. qwen2_moe via --hf-checkpoint), independent of -q: int8 is "
             "symmetric per-row int8 with fp32 row scales, streamed from the "
             "checkpoint. The pools dominate an MoE's size and its per-token "
             "weight traffic, so int8 here halves both while the dense layers "
             "keep -q's width. kq2/kq3/kq4: K-major affine low-bit codes with "
             "an fp16 (scale, zero) pair per --group-size inputs of each pool "
             "row (a multiple of 32); from a GPTQ checkpoint of the same bits "
             "and group the checkpoint's own codes and table are kept.")
    parser.add_argument(
        "--attn-quant", choices=("fp8row448",), default=None,
        help="Quantization contract for H3 self-attention (the Attention node "
             "must carry h3_self_attention=1). fp8row448: Q/K/V on E4M3 with "
             "per-row Q/K scales and per-64-row-tile V scales, P on a fixed "
             "x448 grid, QK^T and PV on the fp8 tensor pipe (mma.m16n8k32). "
             "The runtime arm is a non-generic CUDA path selected ONLY by the "
             "attribute this writes (attn_quant=fp8row448); it requires bf16 "
             "Q/K/V, MHA, cache-less, mask-free, head_dim 128. Fail-closed: "
             "every Attention node in the graph must be eligible H3 "
             "self-attention. Measured: fp8 attention 0.90x the bf16 flash "
             "time, fp8-vs-bf16 output relL2 ~0.9% (block 0) to ~2.5%.")
    parser.add_argument(
        "--attn-rot", choices=("wht128",), default=None,
        help="Optional Q/K rotation for --attn-quant: wht128 applies a "
             "normalized 128-point Walsh-Hadamard rotation to every Q/K row "
             "before quantizing (score unchanged; spreads the RoPE-channel "
             "outliers of the last H3 blocks over all 128 dims). Writes "
             "attn_rot=wht128; requires --attn-quant.")
    parser.add_argument(
        "--matmul-quant", choices=("fp8row448",), default=None,
        help="MatMul quantization contract. fp8row448: the bf16 activation is "
             "row-quantized on the fly to E4M3 (one fp32 scale per row) and "
             "multiplied against an fp8 E4M3 weight with a per-column fp32 "
             "scale by the fp8x8 CUDA kernel (bf16 output); requires -q "
             "fp8e4m3 --act bf16 and the buffer backend. Swiglu=1 is "
             "allowed. Every plain fp8-weight MatMul must satisfy the contract "
             "(3 inputs [A bf16, W e4m3, scale fp32], N%64==0, K%32==0); "
             "nodes with col_bias/other unsupported epilogues are skipped and "
             "stay on the ordinary fp8 route. Fail-closed: "
             "matmul_quant=fp8row448 is stamped on every eligible node only.")
    parser.add_argument(
        "--keep-bf16", action="store_true",
        help="Keep a bfloat16 source weight as bfloat16 instead of "
             "normalizing it to float16, where the runtime reads bf16: a "
             "constant initializer feeding only MatMul/Gemm's B input or "
             "Gather's table input. Every other bf16 tensor (graph I/O, "
             "norm scales, biases, a weight shared with another consumer, a "
             "weight a fusion rewrote) is converted exactly as without the "
             "flag, so the artifact either carries the source bits or what "
             "the default conversion would have. Combines with any -q; a "
             "weight a byte format quantizes is quantized as usual. Not "
             "compatible with --unify/--rgba.",
    )
    parser.add_argument(
        "--transb-decode", action="store_true",
        help="Re-lay small/mid-N linear weights as [N, K] with transB=1 so the "
             "decode (M=1) split-K GEMV walks K contiguously instead of reading "
             "128-256 B of each K row. Measured on a Radeon Pro 560X: fp16 "
             "N>=2048 1.4-2x, int8 N in [2048, 6144] 1.25-1.57x faster than the "
             "[K, N] WIDE form; prefill keeps the tiled/coop kernels, whose "
             "transB staging lands within ~1.15x of the row layout. Off by "
             "default because the crossover is device-dependent (wide-bus GPUs "
             "prefer [K, N] at large N). Band: VKOP_TRANSB_MIN_N / "
             "VKOP_TRANSB_MAX_N (default 2048 / 12288; int8 caps at 6144). "
             "Plain MatMul B operands only -- folds, epilogues and 4-bit "
             "weights are left as exported.",
    )
    parser.add_argument(
        "--group-size", type=int, default=64,
        help="Values of K sharing one fp32 scale for -q int4/nf4 (and one "
             "fp16 scale/min pair for -q kq2/kq3/kq4, a multiple of 32), and for "
             "-q awq when --awq-format is int4/nf4 (default: 64). nvfp4 ignores "
             "it: its block is fixed at 16 values.",
    )
    parser.add_argument(
        "--kq-float-weights", choices=["keep", "kq2", "kq3", "kq4"],
        default="keep",
        help="-q kq2/kq3/kq4 on a GPTQ checkpoint quantizes only the "
             "checkpoint's GPTQ linears (keeping their codes); the linears it "
             "stored in float -- the tied lm_head -- stay fp16 (keep, the "
             "default). kq2/kq3/kq4: quantize those too, min/max RTN with the "
             "same --group-size (e.g. kq4 for the lm_head).",
    )
    parser.add_argument(
        "--awq-format", choices=["int8", "fp8e4m3", "fp8e5m2", "int4", "nf4",
                                 "nvfp4"], default="int4",
        help="The low-bit grid -q awq scales for (default: int4). AWQ's own "
             "transform is a real weight rescale, so it does not depend on the "
             "grid; what the grid decides is which weights are eligible.",
    )
    parser.add_argument(
        "--awq-stats", metavar="NPZ",
        help="-q awq: a .npz of activation magnitudes keyed by tensor name, "
             "used to pick each channel's scale. Without it the scale comes "
             "from the weights alone (AWQ's w_only variant). Produce one with "
             "--awq-calibrate or `onnx2vkop.awq.collect_stats`.",
    )
    parser.add_argument(
        "--awq-calibrate", metavar="NPZ",
        help="-q awq: record activation magnitudes from ONNX Runtime forwards "
             "and write them to this .npz, so the conversion needs no separate "
             "stats step. Pair with --awq-calib-rows / --awq-calib-feed. Real "
             "input rows give a relevant scale; the default is seeded noise.",
    )
    parser.add_argument(
        "--awq-calib-rows", type=int, default=256,
        help="--awq-calibrate: how many forward rows to run (default: 256).",
    )
    parser.add_argument(
        "--awq-calib-feed", metavar="NPZ",
        help="--awq-calibrate: a .npz of graph inputs (name -> array) to run "
             "instead of seeded noise. This is what makes calibration "
             "representative of the deployment prompt.",
    )
    parser.add_argument(
        "--awq-stats-percentile", type=float, default=None,
        metavar="P",
        help="-q awq: reduce the calibration dump with the P-th percentile of "
             "|x| per channel instead of the maximum (0 < P <= 100). The "
             "maximum is the AWQ paper's rule but a single outlier token then "
             "sets a channel's range; 99.9 is TensorRT's typical choice.",
    )
    parser.add_argument(
        "--awq-alpha", type=float, default=0.5,
        help="-q awq: the weight-only exponent, or the fallback when a MatMul "
             "has no stats entry (default: 0.5).",
    )
    parser.add_argument(
        "--awq-grid", type=int, default=20,
        help="-q awq: how many alphas the per-MatMul search tries when stats "
             "are available (default: 20).",
    )
    parser.add_argument(
        "--w8a8", action="store_true",
        help="Fold a QuantizeLinear/DequantizeLinear pair on a MatMul's A input "
             "into an int8 A operand for the DP4A route (VKOP_DP4A at run "
             "time). Only MatMuls that already satisfy the kernel's gates are "
             "rewritten: int8 weight, fp16 output, transB=0, K>=256, K%%4==0, "
             "N%%4==0, int8 scale with zero point 0, and either a static "
             "batch*m<=8 or a symbolic m whose fp16 A can ride along as the "
             "prefill fallback (the DP4A gate is a per-round shape, so a "
             "symbolic m is folded and decode takes the DP4A kernel while "
             "prefill uses the float tile). Everything else keeps its Q/DQ "
             "pair and runs the float route, since the runtime has no int8-A "
             "fallback.",
    )
    parser.add_argument(
        "-u", "--unify", action="store_true", help="Convert initializers to a single memory block"
    )
    parser.add_argument(
        "-r", "--rgba", action="store_true", help="NCHW to RGBA conversion for initializers"
    )
    parser.add_argument(
        "-b", "--batch", type=int, default=1, help="Batch size for inference (default: 1)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__import__('onnx2vkop').__version__}"
    )
    parser.add_argument(
        "--master-archive", metavar="PATH",
        help="Path to the full vkop_shaders.bin the CMake build produced, the "
             "source the per-model subset embedded in the .vkopbin is filtered "
             "from. Defaults to $VKOP_MASTER_ARCHIVE, then "
             "build/vkop_shaders.bin or build-strip/vkop_shaders.bin next to "
             "this checkout. There is no runtime equivalent: the model carries "
             "its own shaders, and nothing at run time can substitute others.",
    )
    parser.add_argument(
        "--target-backend", choices=["auto", "buffer", "image"], default="auto",
        help="Which backend's shader variant names to embed. The default "
             "(auto) ships both, because the backend is the driver's runtime "
             "choice -- Runtime defaults to image and the in-tree drivers "
             "call set_backend_buffer(true) -- and a wrong guess would leave "
             "the op without a shader, since libvkop has no built-in SPIR-V to "
             "fall back on. Unused entries never fault in, so pinning "
             "buffer/image only shrinks the file.",
    )
    parser.add_argument(
        "--act", choices=["fp16", "bf16", "fp32"], default=None,
        help="ACTIVATION dtype: the width the half-domain pass "
             "(fp16_graph.py) declares every half-capable tensor at; ops that "
             "must stay wide keep FP32 behind a Cast. Independent of -q. "
             "fp16 (default; 5 exponent bits, 11 significand bits), bf16 (8 "
             "exponent bits, 7 significand bits -- fp32's RANGE with less "
             "precision -- for a model whose activations legitimately exceed "
             "fp16's 65504: MiniMax-H3's hidden states reach ~4200 and a "
             "14336-wide FFN accumulation crosses the ceiling, which poisons "
             "the graph with Inf/NaN; same storage, packing, dispatch and "
             "32-bit arithmetic as fp16, only the shader module differs, "
             "<key>_bf16), or fp32 (skip the pass and keep the export's "
             "declarations; the default under -q fp32, and allowed beside "
             "the weight-only formats int8/fp8/int4/nf4/nvfp4/awq).",
    )
    parser.add_argument(
        "--half-precision", choices=["fp16", "bf16"], default=None,
        dest="half_precision", help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--extra-shaders", metavar="A,B,C", default=None,
        help="Comma-separated op types whose kernels belong in the embedded "
             "archive and kernel_plans even though the graph has no such node "
             "(e.g. --extra-shaders TopK for a model whose driver registers a "
             "GPU post-process TopK over the logits via "
             "Runtime::RegisterPostProcess). Names use the same spelling as "
             "ONNX op types; a name the shader map does not know is reported "
             "as a missing archive key and embedded as far as possible.",
    )
    # Node/scope-level precision exclusion. Repeatable, and each value may also
    # be a comma-separated list. These are deliberately NOT env knobs: a
    # precision A/B is a per-invocation experiment, and a second config source
    # would let a leftover shell export silently change a run measured without
    # it.
    parser.add_argument(
        "--exclude-node", action="append", default=None, metavar="GLOB",
        dest="exclude_nodes",
        help="Node name glob whose weights stay at the dtype they arrived "
             "with (fnmatch: '*', '?', '[0-9]'). Repeatable, or "
             "comma-separated. Only -q int8/fp8e4m3/fp8e5m2/int4/nf4/nvfp4/awq/bf16 "
             "honour it: the named node runs its wide kernel while the rest of "
             "the model is byte-quantized, which is how a lost percentage "
             "point gets localized to a layer. A pattern that matches no node "
             "fails the conversion -- a flag that selected nothing would "
             "report a clean run and produce the un-excluded model.",
    )
    parser.add_argument(
        "--exclude-scope", action="append", default=None, metavar="PATH",
        dest="exclude_scopes",
        help="Module path prefix: every node whose name starts with it on a "
             "'/' or '.' token boundary, so --exclude-scope model.layers.0 "
             "covers that block's whole subtree and not layer 01. Same rules "
             "as --exclude-node.",
    )
    parser.add_argument(
        "--exclude-downstream-of", action="append", default=None,
        metavar="GLOB", dest="exclude_downstream_of",
        help="Every node that transitively reads the matched node's output, "
             "the node itself included: --exclude-downstream-of /embed keeps "
             "the embedding and everything it feeds wide. Use it when the "
             "suspect is the error a layer passes on rather than one weight "
             "table.",
    )
    # Build-time knobs that mirror env vars the code already reads. Setting
    # these on the CLI overrides the env for the current invocation only.
    parser.add_argument(
        "--external-blob-mb", type=int, default=None, metavar="N",
        help="Weight blob larger than N MiB switches to the external-data "
             "vkopbin layout (default 800, matching the FlatBuffer 2 GiB "
             "vector cap with safety margin). Set to 1 to force a small "
             "model through the external path for testing.",
    )
    parser.add_argument(
        "--max-fold-rounds", type=int, default=None, metavar="N",
        help="ConstantFolder iteration cap (default 25). Raise when a model "
             "has a deep Shape/Gather/Concat chain that needs more rounds "
             "to reach fixed point.",
    )
    parser.add_argument(
        "--max-fuse-rounds", type=int, default=None, metavar="N",
        help="MultiRoundOptimizer iteration cap (default 10). Each round "
             "re-runs every registered fusion pass until nothing changes.",
    )
    parser.add_argument(
        "--no-passes", metavar="A,B,C", default=None,
        help="Comma-separated ONNXOptimizer pass names to skip "
             "(equivalent to VKOP_NO_PASSES=A,B,C). Use to ablate a suspect "
             "pass on a single model without an env edit.",
    )
    parser.add_argument(
        "--no-fusions", metavar="A,B,C", default=None,
        help="Comma-separated FusionOptimizer pass names to skip "
             "(equivalent to VKOP_NO_FUSIONS=A,B,C). fuse_into_attention is "
             "always on: listing it is reported and ignored.",
    )
    parser.add_argument(
        "--all-logits-rows", dest="logits_last_row", action="store_const",
        const="0", default=None,
        help="Keep every sequence position of the `logits` output (equivalent "
             "to VKOP_LOGITS_LAST_ROW=0). By default the LM head is cut to the "
             "last position, which is all a decoder reads; pass this for "
             "perplexity, prompt logprobs or a per-position reference diff.",
    )
    parser.add_argument(
        "--stream-weights", choices=["on", "off"], default=None,
        help="Leave large pass-through weights in the ONNX external-data file "
             "instead of loading them into memory (default on). A float16 "
             "weight only ever read by MatMul/Gemm/Conv cannot be folded or "
             "inspected by any pass, so it is copied from its file straight "
             "into the .vkopbin trailer and never occupies RAM -- which is the "
             "difference between converting a 13 GB model in ~1 GB and in 2x "
             "its weights. off forces the old hydrate-everything path (same as "
             "VKOP_STREAM_WEIGHTS=0) and is what to set when a quantization, "
             "--unify or --rgba needs the payloads.",
    )
    parser.add_argument(
        "--stream-min-mib", type=int, default=None, metavar="N",
        help="Smallest weight (in MiB) that may be left in its file (default "
             "1, the cap the value-free view already demotes at). Set 0 to "
             "defer every eligible tensor, including the small ones -- useful "
             "to test the streaming path on a model that fits in memory.",
    )

    parser.add_argument(
        "--layout-audit", choices=["off", "summary", "full", "strict"],
        default=None,
        help="Report weights whose stored layout costs their kernel speed "
             "(equivalent to VKOP_LAYOUT_AUDIT). summary (default) prints a "
             "one-line tally plus any hazard; full lists every weight; strict "
             "also fails the conversion on a hazard, for CI; off is silent. "
             "See onnx2vkop/layout_audit.py for the three checks.",
    )

    parser.add_argument(
        "--numeric-audit", choices=["off", "summary", "full"], default=None,
        help="Report what the chosen -q format costs each weight, measured at "
             "convert time instead of by running the model (equivalent to "
             "VKOP_NUMERIC_AUDIT). summary (default) prints a per-format tally "
             "plus any weight whose relative L2 error is above its format's "
             "usual cost or whose FP16 downcast overflows; full lists every "
             "weight; off is silent. Report-only -- there is no strict mode: a "
             "weight the format is bad at still computes, and the choice of "
             "accuracy budget is the user's. See onnx2vkop/numeric_audit.py.",
    )

    parser.add_argument(
        "--emit-ort-onnx", metavar="PATH", default=None,
        help="Also write the fused graph, lowered back to standard ONNX, to "
             "PATH (see onnx2vkop/ort_lower.py). Every vkop node output keeps "
             "its tensor name and is a graph output, so ONNX Runtime gives a "
             "per-node reference for the converted graph: compare it with the "
             "source ONNX to check the fusion passes, or with a vkop node dump "
             "to check the kernels. Taken right after fusion, before the FP16 "
             "domain and weight quantization. Forces --stream-weights off.",
    )
    parser.add_argument(
        "--ort-keep-dtype", action="store_true",
        help="With --emit-ort-onnx: keep the export's float widths instead of "
             "computing everything in fp32 (the default, and the better "
             "reference: ORT's CPU EP lacks fp16 kernels for many ops).",
    )

    return parser.parse_args()


def _apply_quant_scheme(args):
    """Map a `--quant-scheme` onto -q/--act/--w8a8/--group-size/--awq-format.

    The scheme states the WEIGHT format (and, for AWQ, its target grid) and
    whether the activation is quantized; those it owns, and an explicit
    `-q`/`--w8a8`/`--awq-format` that disagrees is an error rather than a
    silent winner. The float activation WIDTH (fp16 vs bf16 vs fp32) is
    orthogonal to the quantized format, so an explicit `--act` refines the
    scheme instead of conflicting with it. `--group-size` is likewise a
    tunable for the group-quantized formats (its default 64 counts as "not
    given"), while nvfp4's fixed 16 is the scheme's to state.

    The EFFECTIVE combination is validated, not just the table entry, so
    `--quant-scheme kq2a16 --group-size 50` fails here rather than at the
    streamed encode.

    Returns the resolved QuantScheme, or None when no scheme was asked for.
    """
    if not getattr(args, "quant_scheme", None):
        return None
    scheme = parse_quant_scheme(args.quant_scheme)
    conflicts = []
    if args.quant is not None and args.quant != scheme.weight:
        conflicts.append(f"-q {args.quant} vs scheme weight "
                         f"{scheme.weight or 'unquantized'}")
    if args.w8a8 and scheme.act_bits is None:
        conflicts.append("--w8a8 vs a scheme whose activation is a float")
    if (scheme.weight == "awq" and args.awq_format is not None
            and args.awq_format != scheme.awq_format
            and args.awq_format != "int4"):  # int4 is --awq-format's default
        conflicts.append(f"--awq-format {args.awq_format} vs scheme grid "
                         f"{scheme.awq_format}")
    if (scheme.weight == "nvfp4" and args.group_size != 64
            and args.group_size != quant_format.NVFP4_BLOCK):
        conflicts.append(
            f"--group-size {args.group_size} vs nvfp4's fixed "
            f"{quant_format.NVFP4_BLOCK}")
    if conflicts:
        raise ValueError(
            f"--quant-scheme {scheme.name} contradicts " + "; ".join(conflicts)
            + " -- state the quantization one way only")

    args.quant = scheme.weight or args.quant
    if scheme.weight == "awq":
        args.awq_format = scheme.awq_format
    if args.act is None:
        args.act = scheme.act
    args.w8a8 = scheme.act_bits is not None
    if scheme.weight == "nvfp4":
        args.group_size = quant_format.NVFP4_BLOCK
    elif scheme.weight_granularity == "group":
        # A group size is a real tuning knob; the scheme's 64 is its default,
        # so an explicit flag wins, and an untouched 64 takes the scheme's.
        if args.group_size == 64:
            args.group_size = scheme.group_size
    # Validate what will actually be built, not the table's own default: a
    # `--group-size 50` beside a kq scheme has to fail here.
    from dataclasses import replace
    scheme = replace(scheme, group_size=(
        args.group_size if scheme.weight_granularity == "group"
        else scheme.group_size))
    if args.act is not None and args.act != scheme.act:
        # The banner should describe what will actually be built, so fold the
        # explicit activation width back into the returned scheme.
        scheme = replace(scheme, act=args.act)
    scheme.validate()
    return scheme


def _apply_build_knobs(args) -> None:
    """Push the CLI's build-time knobs into the env the pipeline reads.

    Only the ones the user actually set; anything left as None lets the
    code's own default (or a pre-existing env from the shell) win. This
    keeps CLI and env as two spellings of the same knobs rather than two
    independent config sources that can disagree.
    """
    import os
    mapping = {
        "VKOP_EXTERNAL_BLOB_MB": args.external_blob_mb,
        "VKOP_MAX_FOLD_ROUNDS": args.max_fold_rounds,
        "VKOP_MAX_FUSE_ROUNDS": args.max_fuse_rounds,
        "VKOP_NO_PASSES": args.no_passes,
        "VKOP_NO_FUSIONS": args.no_fusions,
        "VKOP_LOGITS_LAST_ROW": getattr(args, "logits_last_row", None),
        "VKOP_STREAM_WEIGHTS": args.stream_weights,
        "VKOP_STREAM_MIN_MIB": args.stream_min_mib,
        "VKOP_LAYOUT_AUDIT": args.layout_audit,
        "VKOP_NUMERIC_AUDIT": args.numeric_audit,
    }
    for env_name, val in mapping.items():
        if val is not None:
            os.environ[env_name] = str(val)
            print(f"[config] {env_name}={val}")


def _hf_checkpoint_to_onnx(args):
    """--hf-checkpoint: write the graph-only ONNX and return (onnx, output).

    The ONNX references the checkpoint's shards in place (hf_import.py); from
    here on the conversion is the ordinary -i path, so every pass, quantizer
    and audit applies unchanged.
    """
    ckpt = Path(args.hf_checkpoint)
    if not ckpt.is_dir():
        sys.exit(f"Error: --hf-checkpoint '{ckpt}' is not a directory")
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path.cwd() / (ckpt.resolve().name + ".vkopbin")
    onnx_path = (Path(args.hf_onnx) if args.hf_onnx
                 else output_path.with_suffix(".graph.onnx"))
    try:
        from . import hf_import
    except ImportError:
        import hf_import
    try:
        hf_import.export_graph_onnx(
            str(ckpt), str(onnx_path), builder=args.hf_builder,
            trace_dtype=args.hf_trace_dtype, act=args.act)
    except ImportError as e:
        sys.exit(f"Error: --hf-checkpoint needs torch and transformers ({e})")
    except hf_import.HFImportError as e:
        sys.exit(f"Error: {e}")
    return onnx_path, output_path


def main():
    """Main entry point for the CLI."""
    args = parse_args()
    if args.half_precision is not None:
        print("[precision] --half-precision is deprecated; it is --act "
              f"{args.half_precision} (the activation dtype, independent of "
              "-q)", file=sys.stderr)
    try:
        scheme = _apply_quant_scheme(args)
    except ValueError as e:
        sys.exit(f"Error: {e}")
    try:
        args.quant, args.act = resolve_precision(
            args.quant, args.act, args.half_precision,
            w8a8=args.w8a8, group_size=args.group_size,
            awq_format=args.awq_format)
    except ValueError as e:
        sys.exit(f"Error: {e}")
    if scheme is None and (args.quant is not None or args.w8a8):
        # -q is the OLD spelling of what a scheme now states. It keeps working
        # unchanged; the message just names the one string that replaces it,
        # which is also the only spelling that gets the cross-flag validation.
        # Printed only after the combination was accepted, so a rejected
        # command does not also get a migration hint.
        replacement = scheme_name_for_flags(args.quant, args.w8a8,
                                            args.awq_format)
        if args.w8a8 and args.quant in (None, "", "int8"):
            hint = "--quant-scheme w8a8"
        elif replacement:
            hint = f"--quant-scheme {replacement}"
        else:
            hint = "a --quant-scheme name"
        print(f"[precision] -q/--w8a8 are the older spelling of --quant-scheme; "
              f"state this quantization as {hint} (see --quant-scheme help)",
              file=sys.stderr)
    if scheme is not None:
        print(f"[precision] scheme {scheme.name}: {scheme.describe()}")
    print(f"[precision] weights: {args.quant or 'follow --act'}, "
          f"activations: {args.act}")
    if (args.keep_bf16 or args.quant == "bf16") and (args.unify or args.rgba):
        sys.exit("Error: --keep-bf16 / -q bf16 cannot be combined with "
                 "--unify or --rgba (both repack weight payloads; the bf16 "
                 "weight contract covers plain MatMul/Gemm B and Gather table "
                 "initializers only).")
    if args.emit_ort_onnx and args.stream_weights != "off":
        # The lowered graph needs every weight's bytes; a streamed one never
        # enters RAM.
        args.stream_weights = "off"
        print("[ort] --emit-ort-onnx: --stream-weights off", file=sys.stderr)
    _apply_build_knobs(args)

    if args.hf_checkpoint:
        input_path, output_path = _hf_checkpoint_to_onnx(args)
    else:
        # Validate input file
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: Input file '{args.input}' does not exist")
            sys.exit(1)

        if not input_path.suffix.lower() in [".onnx"]:
            print("Error: Input file must be an ONNX model (.onnx)")
            sys.exit(1)

        # Determine output path
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = input_path.with_suffix(".vkopbin")

    print(f"Converting model: {input_path}")
    print(f"Output will be saved to: {output_path}")

    # Imported here rather than at module scope: everything above this point
    # (argument parsing, the precision resolution, `--quant-scheme help`) works
    # without the pass pipeline, and only an actual conversion needs it.
    try:
        from .converter import ModelConverter
    except ImportError:  # flat-module layout
        from converter import ModelConverter

    try:
        # Create converter and run conversion
        converter = ModelConverter()
        # quant/unify/rgba decide whether weights may be streamed, so the parse
        # step needs them: all three either rewrite a payload or concatenate
        # payloads, and a tensor they touch must be in memory.
        # --awq-calibrate writes the stats file before parsing, so the parse
        # step's AWQ pass reads it exactly as it would read a hand-made one.
        # Decided here rather than inside the quantizer because it is a
        # forward-pass job on the ONNX file, not a graph rewrite.
        awq_stats_path = args.awq_stats
        if args.awq_calibrate:
            if args.quant != "awq":
                print("[awq-calibrate] ignored: it applies to -q awq only",
                      file=sys.stderr)
            else:
                from . import awq as _awq
                feed = None
                if args.awq_calib_feed:
                    _d = np.load(args.awq_calib_feed)
                    feed = {k: _d[k] for k in _d.files}
                print(f"[awq-calibrate] running {args.awq_calib_rows} row(s) "
                      f"of {input_path.name} through ONNX Runtime...")
                stats = _awq.collect_stats(
                    str(input_path), rows=args.awq_calib_rows, feed=feed,
                    percentile=args.awq_stats_percentile)
                _awq.save_stats(stats, args.awq_calibrate)
                print(f"[awq-calibrate] wrote {len(stats)} tensor profile(s) to "
                      f"{args.awq_calibrate}")
                awq_stats_path = args.awq_calibrate

        dag_model = converter.parse_onnx_model(
            str(input_path), args.batch, quant=args.quant,
            unify=args.unify, rgba=args.rgba,
            group_size=getattr(args, "group_size", 0),
            keep_bf16=args.keep_bf16, act=args.act,
            exclude=(args.exclude_nodes, args.exclude_scopes,
                     args.exclude_downstream_of),
            expert_quant=args.expert_quant,
            kq_float_weights=getattr(args, "kq_float_weights", "keep"))

        # Create a simple args object for apply_optimizations
        class Args:
            def __init__(self, quant, unify, rgba, group_size, awq_format,
                         awq_stats, awq_alpha, awq_grid, exclude_nodes,
                         exclude_scopes, exclude_downstream_of, w8a8,
                         keep_bf16, emit_ort_onnx, ort_keep_dtype,
                         act="fp16", target_backend="auto",
                         awq_calib_percentile=None, attn_quant=None,
                         attn_rot=None, matmul_quant=None):
                self.quant = quant
                self.unify = unify
                self.rgba = rgba
                self.group_size = group_size
                self.awq_format = awq_format
                self.awq_stats = awq_stats
                self.awq_alpha = awq_alpha
                self.awq_grid = awq_grid
                self.awq_calib_percentile = awq_calib_percentile
                self.exclude_nodes = exclude_nodes
                self.exclude_scopes = exclude_scopes
                self.exclude_downstream_of = exclude_downstream_of
                self.w8a8 = w8a8
                self.keep_bf16 = keep_bf16
                self.emit_ort_onnx = emit_ort_onnx
                self.ort_keep_dtype = ort_keep_dtype
                # The FP16 domain's target width (fp16_graph.py) and the
                # backend whose shader names this artifact embeds. Both are
                # plain attributes read with getattr() downstream; a knob that
                # is NOT forwarded here silently takes its default, which is
                # how --half-precision bf16 produced a float16 artifact.
                self.act = act
                self.target_backend = target_backend
                self.attn_quant = attn_quant
                self.attn_rot = attn_rot
                self.matmul_quant = matmul_quant

        converter.apply_optimizations(
            dag_model, Args(args.quant, args.unify, args.rgba, args.group_size,
                            args.awq_format, awq_stats_path, args.awq_alpha,
                            args.awq_grid, args.exclude_nodes,
                            args.exclude_scopes,
                            args.exclude_downstream_of, args.w8a8,
                            args.keep_bf16, args.emit_ort_onnx,
                            args.ort_keep_dtype,
                            args.act,
                            getattr(args, "target_backend", "auto"),
                            args.awq_stats_percentile,
                            args.attn_quant, args.attn_rot,
                            args.matmul_quant))

        # Post-hoc RegisterPostProcess ops are not graph nodes, so fusion can
        # neither create nor remove them: the extra census is set after the
        # passes and survives to both the archive filter and kernel_plans.
        if args.extra_shaders:
            dag_model.extra_shader_ops = [
                s.strip() for s in args.extra_shaders.split(",") if s.strip()]

        # Print statistics (before binary save — dag_model may be huge for LLMs)
        op_stats = {}
        for node in dag_model.nodes.values():
            op_type = node.op_type
            op_stats[op_type] = op_stats.get(op_type, 0) + 1

        print("\nOperator Statistics:")
        print(f"{'idx':<5} {'type':<20} {'count':<10}")
        for idx, (op_type, count) in enumerate(op_stats.items(), 1):
            print(f"{idx:<5} {op_type:<20} {count:<10}")

        # Build the model's own shader subset, derived from the op census the
        # graph has now. It has to happen here and not later: the key set comes
        # from the final op set, and FusionOptimizer already ran inside
        # apply_optimizations.
        backend = args.target_backend
        embedded_keys = set()
        shader_blob = build_embedded_archive(args, dag_model, backend,
                                             keys_out=embedded_keys)

        # Save the converted model. The key set goes with it so the kernel plan
        # lists exactly what the file carries -- a row naming an absent key
        # would break the "planned keys resolve in the model's own archive"
        # invariant (tests/KernelPlanTest.cpp).
        dag_model.save_to_binary(str(output_path), shader_archive=shader_blob,
                                 available_keys=embedded_keys or None)

        if shader_blob is None:
            print(
                "[shaders] this .vkopbin carries no shaders and will not run "
                "against libvkop, which has no built-in SPIR-V of its own. "
                "Reconvert it with a master archive so it carries its shaders.",
                file=sys.stderr,
            )

        print("\nConversion completed successfully!")
        print(f"Output file size: {output_path.stat().st_size:,} bytes")

    except Exception as e:
        print(f"\nError during conversion: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
