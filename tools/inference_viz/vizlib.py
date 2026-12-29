"""Shared parsing helpers for the vkop inference visualization page.

Everything here is pure Python (no GPU, no Vulkan): it reads a .vkopbin
FlatBuffer with mmap, parses llm_chat / minimax_h3 logs and normalizes the
per-node timing dumps into a group structure the browser page can animate.

The module is imported by both the offline bundle builder and the live server,
so the offline trace and the live log use the exact same phase/group schema.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# vkopbin graph reader (mmap, zero-copy)
# ---------------------------------------------------------------------------


def _generated_root() -> str:
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    return str(repo / "model" / "pypi" / "onnx2vkop" / "generated")


def _as_str(b) -> str:
    if b is None:
        return ""
    return b.decode("utf-8", errors="replace") if isinstance(b, (bytes, bytearray)) else str(b)


def _attr_value(a) -> object:
    t = a.Type()
    if t == 0:
        return _as_str(a.Sval())
    if t == 1:
        return a.Ival()
    if t == 2:
        return float(a.Fval())
    if t == 3:
        n = min(a.IntsLength(), 64)
        return [a.Ints(i) for i in range(n)]
    if t == 4:
        n = min(a.FloatsLength(), 64)
        return [float(a.Floats(i)) for i in range(n)]
    if t == 5:
        return "<tensor>"
    if t == 6:
        return bool(a.Bval())
    return None


def _shape_ref(sr) -> dict:
    dims = [sr.Dims(i) for i in range(sr.DimsLength())]
    return {
        "name": _as_str(sr.Name()),
        "dtype": _as_str(sr.Dtype()),
        "dims": dims,
    }


def read_vkopbin_graph(path: str) -> dict:
    """Read the graph structure of a .vkopbin without touching the weights.

    Uses the generated FlatBuffers bindings from the repository and mmaps the
    file, so reading the 3.4 GB LLM artifact costs milliseconds, not 3.4 GB
    of RAM.
    """
    import mmap

    gen = _generated_root()
    if gen not in sys.path:
        sys.path.insert(0, gen)
    from vkop.model.Model import Model  # type: ignore

    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if size < 8 or mm[4:8] != b"VKOP":
            raise ValueError(f"{path}: not a VKOP model file")
        root = Model.GetRootAs(mm, 0)

        inputs = [_shape_ref(root.Inputs(i)) for i in range(root.InputsLength())]
        outputs = [_shape_ref(root.Outputs(i)) for i in range(root.OutputsLength())]

        nodes = []
        for i in range(root.NodesLength()):
            n = root.Nodes(i)
            attrs = OrderedDict()
            for k in range(n.AttributesLength()):
                a = n.Attributes(k)
                attrs[_as_str(a.Key())] = _attr_value(a)
            ins = [_shape_ref(n.Inputs(j)) for j in range(n.InputsLength())]
            outs = [_shape_ref(n.Outputs(j)) for j in range(n.OutputsLength())]
            deps = [_as_str(n.Dependencies(j)) for j in range(n.DependenciesLength())]
            dependents = [_as_str(n.Dependents(j)) for j in range(n.DependentsLength())]
            nodes.append(
                {
                    "name": _as_str(n.Name()),
                    "op_type": _as_str(n.OpType()),
                    "attributes": attrs,
                    "inputs": ins,
                    "outputs": outs,
                    "dependencies": deps,
                    "dependents": dependents,
                }
            )

        levels = []
        for i in range(root.ConcurrentLevelsLength()):
            lvl = root.ConcurrentLevels(i)
            levels.append([_as_str(lvl.Nodes(j)) for j in range(lvl.NodesLength())])

        init_by_dtype = defaultdict(lambda: {"count": 0, "bytes": 0})
        top = []
        for i in range(root.InitializersLength()):
            ini = root.Initializers(i)
            dt = _as_str(ini.Dtype())
            sz = int(ini.Size())
            init_by_dtype[dt]["count"] += 1
            init_by_dtype[dt]["bytes"] += sz
            top.append(
                {
                    "name": _as_str(ini.Name()),
                    "dtype": dt,
                    "dims": [ini.Dims(j) for j in range(ini.DimsLength())],
                    "size": sz,
                }
            )
        top.sort(key=lambda r: -r["size"])
        version = int(root.Version())
        mm.close()

    summary = {
        "path": str(path),
        "file_size_bytes": size,
        "version": version,
        "num_inputs": len(inputs),
        "num_outputs": len(outputs),
        "num_nodes": len(nodes),
        "num_initializers": sum(v["count"] for v in init_by_dtype.values()),
        "num_concurrent_levels": len(levels),
        "op_type_counts": dict(Counter(n["op_type"] for n in nodes).most_common()),
        "initializer_bytes": sum(v["bytes"] for v in init_by_dtype.values()),
        "initializer_by_dtype": dict(init_by_dtype),
        "top_initializers": top[:10],
    }
    return {
        "source": {"type": "vkopbin", "path": str(path)},
        "summary": summary,
        "inputs": inputs,
        "outputs": outputs,
        "nodes": nodes,
        "levels": levels,
    }


def normalize_graph(doc: dict) -> dict:
    """Accept either read_vkopbin_graph() output or an inspect --json dump."""
    if "nodes" not in doc or "levels" not in doc:
        raise ValueError("graph JSON needs 'nodes' and 'levels'")
    nodes = doc["nodes"]
    for n in nodes:
        n.setdefault("dependencies", [])
        n.setdefault("dependents", [])
        n.setdefault("attributes", {})
        n.setdefault("inputs", [])
        n.setdefault("outputs", [])
    levels = doc["levels"]
    name_to_idx = {n["name"]: i for i, n in enumerate(nodes)}
    level_of_node = {}
    for li, names in enumerate(levels):
        for nm in names:
            if nm in name_to_idx:
                level_of_node[nm] = li
    for n in nodes:
        if "level" not in n:
            n["level"] = level_of_node.get(n["name"], -1)
    summary = doc.get("summary") or {}
    if "num_nodes" not in summary:
        summary["num_nodes"] = len(nodes)
    if "num_concurrent_levels" not in summary:
        summary["num_concurrent_levels"] = len(levels)
    if "num_inputs" not in summary:
        summary["num_inputs"] = len(doc.get("inputs", []))
    if "num_outputs" not in summary:
        summary["num_outputs"] = len(doc.get("outputs", []))
    if "op_type_counts" not in summary:
        summary["op_type_counts"] = dict(Counter(n["op_type"] for n in nodes).most_common())
    return {
        "source": doc.get("source") or {"type": "json", "path": doc.get("path", "")},
        "summary": summary,
        "inputs": doc.get("inputs", []),
        "outputs": doc.get("outputs", []),
        "nodes": nodes,
        "levels": levels,
    }


def load_graph(path: str) -> dict:
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return normalize_graph(json.load(f))
    return normalize_graph(read_vkopbin_graph(path))


# ---------------------------------------------------------------------------
# Log parsers
# ---------------------------------------------------------------------------

_SUBMIT_OP = re.compile(r"^\[submitprof\]\s+([0-9.]+)ms\s+(\w+)\s+(\S+)\s*$")
_SUBMIT_TOTAL = re.compile(r"^\[submitprof\]\s+TOTAL\s+(\d+)\s+([0-9.]+)")
_LLM_PREFILL_SUM = re.compile(
    r"^\[prefill\]\s+([0-9.]+)ms\s+\(wall\s+([0-9.]+)\)\s+→\s+token\s+(\d+)\s*(.*)$"
)
_LLM_STEP_PLAIN = re.compile(
    r"^\[r(\d+)\]\s+([0-9.]+)ms\s+\(wall\s+([0-9.]+)\)\s+past_len=(\d+)\s+"
    r"pos=(-?\d+)(?P<ring>\s+ring)?\s+→\s+(\d+)\s*(?P<text>.*)$"
)
_LLM_STEP_MTP = re.compile(
    r"^\[r(\d+)\]\s+([0-9.]+)ms\s+\(wall\s+([0-9.]+)\)\s+past_len=(\d+)\s+"
    r"mtp\s+\+(\d+)\s+→\s*(?P<text>.*)$"
)
_H3_STEP = re.compile(
    r"^\s*step\s+(\d+)/(\d+)\s+t=([0-9.eE+-]+)\s+sigma=([0-9.eE+-]+)->([0-9.eE+-]+)\s+"
    r"run\s+([0-9.]+)\s*ms"
)
_H3_SAMPLE = re.compile(
    r"^\s*sample\s+n=(\d+)\s+finite=(yes|no)\s+min=([-0-9.eE+]+)\s+"
    r"max=([-0-9.eE+]+)\s+mean=([-0-9.eE+]+)"
)
_H3_LAYOUT = re.compile(
    r"layout:\s*text=(\d+)\s+audio=(\d+)\s+video=(\d+)\s+seq=(\d+)\s+steps=(\d+)"
)
_PROF_OP_LINE = re.compile(r"^\[submitprof\]\s+([0-9.]+)ms\s+(\w+)\s+(\S+)\s*$")


def parse_llm_log(path: str) -> dict:
    """Parse an llm_chat / llm_serve stdout log.

    A ``[submitprof]`` block per Run() phase is:
      op-type table, TOTAL, then ``--- top N slowest ops ---`` with per-node
      lines. The phase summary line (``[prefill] ... -> token`` or
      ``[rN] ... -> token``) follows the block, so the block is attached when
      the summary is seen. Returns phases in execution order.
    """
    summary = {"kind": "llm", "path": str(path), "prompt_tokens": None}
    phases = []
    blocks = []  # completed submitprof blocks in order: (nodes, total_ms)
    cur_nodes = None
    cur_total = None
    mode = None

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            ln = raw.rstrip("\n")
            if "[submitprof] op-type" in ln:
                if cur_nodes is not None:
                    blocks.append((cur_nodes, cur_total))
                cur_nodes = OrderedDict()
                cur_total = None
                mode = "table"
                continue
            if "[submitprof] --- top" in ln:
                mode = "top"
                continue
            if mode == "top" and cur_nodes is not None:
                m = _PROF_OP_LINE.match(ln)
                if m:
                    cur_nodes[m.group(3)] = (float(m.group(1)), m.group(2))
                    continue
            t = _SUBMIT_TOTAL.match(ln)
            if t and cur_nodes is not None:
                cur_total = float(t.group(2))
                continue
            if ln.startswith("[prompt] "):
                m = re.match(r"^\[prompt\]\s+(\d+)\s+tokens", ln)
                if m:
                    summary["prompt_tokens"] = int(m.group(1))
                continue
            if ln.startswith("[prefill] L="):
                m = re.match(r"^\[prefill\]\s+L=(\d+)", ln)
                if m:
                    summary["prefill_len"] = int(m.group(1))
                continue
            m = _LLM_PREFILL_SUM.match(ln)
            if m:
                if cur_nodes is not None:
                    blocks.append((cur_nodes, cur_total))
                    cur_nodes = None
                    cur_total = None
                    mode = None
                blk = blocks.pop(0) if blocks else (OrderedDict(), None)
                phases.append(
                    {
                        "id": "prefill",
                        "kind": "prefill",
                        "index": 0,
                        "label": f"Prefill L={summary.get('prefill_len', '?')}",
                        "ms": float(m.group(1)),
                        "wall_ms": float(m.group(2)),
                        "first_token": int(m.group(3)),
                        "token_text_log": m.group(4).rstrip(),
                        "tokens": [int(m.group(3))],
                        "past_len": 0,
                        "kv_len": summary.get("prefill_len", 0),
                        "nodes": blk[0],
                        "total_ms": blk[1] if blk[1] is not None else float(m.group(1)),
                    }
                )
                continue
            m = _LLM_STEP_PLAIN.match(ln)
            mtp = None
            if not m:
                m = _LLM_STEP_MTP.match(ln)
                mtp = m
            if m:
                if cur_nodes is not None:
                    blocks.append((cur_nodes, cur_total))
                    cur_nodes = None
                    cur_total = None
                    mode = None
                blk = blocks.pop(0) if blocks else (OrderedDict(), None)
                if mtp:
                    idx = int(m.group(1))
                    ms = float(m.group(2))
                    wall = float(m.group(3))
                    past_len = int(m.group(4))
                    pos = past_len
                    tok_id = None
                    tok_text = m.group("text").rstrip()
                    tokens = []
                    ring = False
                else:
                    idx = int(m.group(1))
                    ms = float(m.group(2))
                    wall = float(m.group(3))
                    past_len = int(m.group(4))
                    pos = int(m.group(5))
                    ring = bool(m.group("ring"))
                    tok_id = int(m.group(7))
                    tok_text = m.group("text").rstrip()
                    tokens = [tok_id]
                phases.append(
                    {
                        "id": f"r{idx}",
                        "kind": "decode",
                        "index": idx,
                        "label": f"Decode #{idx}",
                        "ms": ms,
                        "wall_ms": wall,
                        "past_len": past_len,
                        "pos": pos,
                        "ring": ring,
                        "mtp": bool(mtp),
                        "token": tok_id,
                        "token_text_log": tok_text,
                        "tokens": tokens,
                        "kv_len": past_len + 1,
                        "nodes": blk[0],
                        "total_ms": blk[1] if blk[1] is not None else ms,
                    }
                )
                continue
            if ln.startswith("[profile] "):
                continue
    summary["complete"] = bool(phases)
    return {"summary": summary, "phases": phases}


def parse_h3_log(path: str) -> dict:
    """Parse a minimax_h3 driver log (steps, sigma, per-step sample stats)."""
    summary = {
        "kind": "dit",
        "path": str(path),
        "prompt": "",
        "prompt_embeds": None,
        "transformer_graph": "",
        "layout": None,
        "steps_total": None,
        "vae_run_ms": None,
        "video_stats": None,
        "frames": None,
    }
    steps = []
    cur_step = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            ln = raw.rstrip("\n")
            if "[transformer]" in ln:
                summary["transformer_graph"] = ln.split("[transformer]", 1)[1].strip()
            elif "[vae]" in ln:
                summary["vae_graph"] = ln.split("[vae]", 1)[1].strip()
            elif "[text] prompt_embeds" in ln:
                summary["prompt_embeds"] = ln.strip()
            elif "layout:" in ln:
                m = _H3_LAYOUT.search(ln)
                if m:
                    summary["layout"] = {
                        "text": int(m.group(1)),
                        "audio": int(m.group(2)),
                        "video": int(m.group(3)),
                        "seq": int(m.group(4)),
                        "steps": int(m.group(5)),
                    }
            m = _H3_STEP.match(ln)
            if m:
                cur_step = {
                    "step": int(m.group(1)),
                    "steps": int(m.group(2)),
                    "t": float(m.group(3)),
                    "sigma_before": float(m.group(4)),
                    "sigma_after": float(m.group(5)),
                    "ms": float(m.group(6)),
                    "sample": None,
                }
                steps.append(cur_step)
                summary["steps_total"] = int(m.group(2))
                continue
            m = _H3_SAMPLE.match(ln)
            if m and cur_step is not None:
                cur_step["sample"] = {
                    "n": int(m.group(1)),
                    "finite": m.group(2) == "yes",
                    "min": float(m.group(3)),
                    "max": float(m.group(4)),
                    "mean": float(m.group(5)),
                }
                continue
            if re.match(r"^\s*video\s+n=", ln):
                mm = re.search(
                    r"n=(\d+)\s+finite=(yes|no)\s+min=([-0-9.eE+]+)\s+"
                    r"max=([-0-9.eE+]+)\s+mean=([-0-9.eE+]+)",
                    ln,
                )
                if mm:
                    summary["video_stats"] = {
                        "n": int(mm.group(1)),
                        "finite": mm.group(2) == "yes",
                        "min": float(mm.group(3)),
                        "max": float(mm.group(4)),
                        "mean": float(mm.group(5)),
                    }
            mm = re.match(r"^\s*wrote\s+(\d+)\s+PNG frame", ln)
            if mm:
                summary["frames"] = int(mm.group(1))
            mm = re.match(r"^\s*run\s+([0-9.]+)\s+ms", ln)
            if mm and summary["vae_run_ms"] is None and steps:
                # the first bare "  run N ms" after the denoise steps is the VAE graph
                summary["vae_run_ms"] = float(mm.group(1))
    return {"summary": summary, "steps": steps}


# ---------------------------------------------------------------------------
# Graph-aware grouping (layers / blocks / stages)
# ---------------------------------------------------------------------------

LLM_LAYER_STAGE_ORDER = [
    "norm_in",
    "qkv",
    "rope",
    "attention",
    "o_proj",
    "norm_post",
    "mlp_gate_up",
    "mlp_down",
    "deepstack",
    "other",
]
LLM_STAGE_LABELS = {
    "norm_in": "Input RMSNorm",
    "qkv": "Q/K/V proj",
    "rope": "QK norm + RoPE",
    "attention": "Attention + KV",
    "o_proj": "O proj",
    "norm_post": "Post-attn RMSNorm",
    "mlp_gate_up": "Gate/Up MLP",
    "mlp_down": "Down MLP + residual",
    "deepstack": "DeepStack / residual",
    "other": "Other",
}

H3_BLOCK_STAGE_ORDER = [
    "norm",
    "qkv",
    "rope",
    "attention",
    "o_proj",
    "ffn_norm",
    "ffn_gate_up",
    "ffn_down",
    "other",
]
H3_STAGE_LABELS = {
    "norm": "AdaLN + RMSNorm",
    "qkv": "Q/K/V proj",
    "rope": "QK norm + RoPE",
    "attention": "Attention",
    "o_proj": "O proj + residual",
    "ffn_norm": "FFN RMSNorm",
    "ffn_gate_up": "FFN gate/up",
    "ffn_down": "FFN down + residual",
    "other": "Other",
}


def _level_map(graph: dict) -> dict:
    lvl = {}
    for li, names in enumerate(graph["levels"]):
        for nm in names:
            lvl[nm] = li
    for n in graph["nodes"]:
        lvl.setdefault(n["name"], int(n.get("level", -1)))
    return lvl


def llm_layer_spans(graph: dict) -> list:
    """Return [(key,label,start_level,end_level)] for each LLM transformer layer.

    The start of layer N is the level holding ``RMSNorm_fused_/input_layernorm_N``;
    the epilogue starts after the last layer's down_proj (at the final norm).
    """
    lvl = _level_map(graph)
    starts = {}
    final_lvl = None
    for n in graph["nodes"]:
        nm = n["name"]
        m = re.match(r"^RMSNorm_fused_/input_layernorm(?:_(\d+))?/Mul_1$", nm)
        if m:
            starts[int(m.group(1) or 0)] = lvl.get(nm, 0)
        if nm == "RMSNorm_fused_/norm/Mul_1":
            final_lvl = lvl.get(nm)
    if not starts:
        return []
    ordered = sorted(starts.items(), key=lambda kv: kv[1])
    n_levels = len(graph["levels"])
    spans = []
    for i, (idx, st) in enumerate(ordered):
        en = ordered[i + 1][1] - 1 if i + 1 < len(ordered) else n_levels - 1
        if i + 1 == len(ordered) and final_lvl is not None:
            en = max(st, final_lvl - 1)
        spans.append((f"L{idx}", f"Layer {idx}", st, en))
    if final_lvl is not None and final_lvl < n_levels:
        spans.append(("final", "Final norm + LM head", final_lvl, n_levels - 1))
    return spans


def h3_block_spans(graph: dict) -> list:
    """Return [(key,label,start_level,end_level)] for the H3 DiT graph.

    From the converter's level schedule (checked on the reconv body graph):
    0 = prologue, 1..18 refiner0, 19..37 refiner1, 38..39 packing, then 50
    transformer blocks on a 25-level cadence (block 0 = levels 40..64,
    block i starts at 40 + 25*i, attention at +10), then the epilogue
    (norm_out/proj_out/sample gather). Falls back to level chunks for graphs
    that do not match the H3 geometry.
    """
    n_levels = len(graph["levels"])
    if n_levels >= 1000:
        spans = [
            ("pre", "Prologue (proj_in/context)", 0, 0),
            ("ref0", "Refiner 0", 1, 18),
            ("ref1", "Refiner 1", 19, 37),
            ("pack", "Pack", 38, 39),
        ]
        b = 0
        st = 40
        while st + 24 < 1290 and st + 25 <= n_levels:
            spans.append((f"B{b}", f"Block {b}", st, st + 24))
            b += 1
            st += 25
        if st <= n_levels - 1:
            spans.append(("epi", "Epilogue (norm_out/proj_out)", st, n_levels - 1))
        return spans
    # generic fallback: chunks of consecutive levels
    spans = []
    chunk = max(1, math.ceil(n_levels / 16))
    for i, st in enumerate(range(0, n_levels, chunk)):
        spans.append((f"G{i}", f"Group {i}", st, min(n_levels - 1, st + chunk - 1)))
    return spans


def llm_stage_of(node: dict) -> str:
    nm = node["name"]
    op = node["op_type"]
    if "input_layernorm" in nm:
        return "norm_in"
    if any(x in nm for x in ("/q_proj", "/k_proj", "/v_proj")):
        return "qkv"
    if any(
        x in nm
        for x in (
            "q_norm",
            "k_norm",
            "RotaryEmbedding",
            "/Transpose_",
            "/mrope_static",
            "/Add_output_0",
            "/Add_1_output_0",
        )
    ):
        return "rope"
    if op == "Attention":
        return "attention"
    if "/o_proj" in nm:
        return "o_proj"
    if "post_attention_layernorm" in nm:
        return "norm_post"
    if "gate_proj" in nm:
        return "mlp_gate_up"
    if "down_proj" in nm:
        return "mlp_down"
    if any(
        x in nm
        for x in ("/Gather", "/Expand", "/ScatterElements", "/Reshape_9", "/Reshape_11", "/Reshape_20", "/Reshape_31", "deepstack")
    ) and "Add_5" not in nm:
        if op in ("Gather", "Expand", "ScatterElements"):
            return "deepstack"
    if op == "Add" and nm.startswith("/Add_"):
        return "mlp_down"
    if "/Reshape" in nm:
        return "other"
    if "/lm_head" in nm or "norm/Mul_1" in nm:
        return "other"
    return "other"


def h3_stage_of(node: dict, span_start: int, span_end: int) -> str:
    """Map a node in a 25-level H3 transformer block to its stage.

    Offsets measured on the reconv body graph (block 0, levels 40..64):
    0..1 AdaLN+RMSNorm, 2..3 Q/K/V proj, 4..9 QK norm + RoPE, 10 attention,
    11..17 o_proj (+out reshape/projection), 18..19 FFN AdaLN+RMSNorm,
    20..22 FFN gate/up, 23..24 FFN down + residual.
    """
    lvl = node.get("level", -1)
    off = lvl - span_start
    op = node["op_type"]
    if span_end - span_start == 24:  # transformer block: 25-level schedule
        if off <= 1:
            return "norm"
        if off <= 3:
            return "qkv"
        if off <= 9:
            return "rope"
        if off == 10:
            return "attention"
        if off <= 17:
            return "o_proj"
        if off <= 19:
            return "ffn_norm"
        if off <= 22:
            return "ffn_gate_up"
        if off <= 24:
            return "ffn_down"
        return "other"
    if op == "Attention":
        return "attention"
    if op == "RMSNorm":
        return "norm"
    if op == "RotaryEmbedding":
        return "rope"
    if op in ("MatMul", "FusedElemwise", "Mul", "Add", "Pow", "Reduce", "Softmax"):
        return "other"
    return "other"


def group_plan(graph: dict, kind: str) -> dict:
    """Return the static grouping structure for a graph (spans + node->group)."""
    spans = llm_layer_spans(graph) if kind == "llm" else h3_block_spans(graph)
    if not spans:
        spans = h3_block_spans(graph)
    lvl = _level_map(graph)
    groups = []
    for idx, (key, label, st, en) in enumerate(spans):
        stage_order = LLM_LAYER_STAGE_ORDER if kind == "llm" else H3_BLOCK_STAGE_ORDER
        stage_labels = LLM_STAGE_LABELS if kind == "llm" else H3_STAGE_LABELS
        groups.append(
            {
                "index": idx,
                "key": key,
                "label": label,
                "start_level": st,
                "end_level": en,
                "stages": [{"key": s, "label": stage_labels[s]} for s in stage_order],
            }
        )
    group_of_level = {}
    for g in groups:
        for lv in range(g["start_level"], g["end_level"] + 1):
            group_of_level[lv] = g["index"]
    for n in graph["nodes"]:
        lv = lvl.get(n["name"], -1)
        gi = group_of_level.get(lv)
        if gi is None:
            gi = len(groups) - 1 if groups else -1
        n["group"] = gi
        if 0 <= gi < len(groups):
            g = groups[gi]
            if kind == "llm":
                n["stage"] = llm_stage_of(n)
            else:
                n["stage"] = h3_stage_of(n, g["start_level"], g["end_level"])
        else:
            n["stage"] = "other"
    return {"groups": groups, "kind": kind, "stage_order": (
        LLM_LAYER_STAGE_ORDER if kind == "llm" else H3_BLOCK_STAGE_ORDER
    ), "stage_labels": (LLM_STAGE_LABELS if kind == "llm" else H3_STAGE_LABELS)}


def group_timings(graph: dict, plan: dict, timings: dict) -> dict:
    """Aggregate per-node timings ({name: (ms, op_type)}) into group + stage totals."""
    by_name = {n["name"]: n for n in graph["nodes"]}
    groups = [0.0] * len(plan["groups"])
    stage_order = plan["stage_order"]
    stages = [[0.0] * len(stage_order) for _ in plan["groups"]]
    op_totals = defaultdict(float)
    unassigned = 0.0
    matched = 0
    for name, pair in timings.items():
        ms, op = (pair[0], pair[1]) if isinstance(pair, (list, tuple)) else (float(pair), "")
        n = by_name.get(name)
        if n is None:
            unassigned += ms
            continue
        matched += 1
        gi = n.get("group", -1)
        if 0 <= gi < len(groups):
            groups[gi] += ms
            st = n.get("stage", "other")
            if st not in stage_order:
                st = "other"
            stages[gi][stage_order.index(st)] += ms
        op_totals[n["op_type"] or op] += ms
    return {
        "groups_ms": [round(x, 4) for x in groups],
        "stages_ms": [[round(v, 4) for v in row] for row in stages],
        "op_totals": {k: round(v, 4) for k, v in sorted(op_totals.items(), key=lambda kv: -kv[1])},
        "total_ms": round(sum(groups), 4),
        "matched_nodes": matched,
        "unassigned_ms": round(unassigned, 4),
    }


def normalize_profile_json(path: str) -> dict:
    """Accept --profile-out JSON, times_prof5s dict or folded_prof dict."""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    if isinstance(d, dict) and "nodes" in d and isinstance(d["nodes"], list):
        for n in d["nodes"]:
            out[n["name"]] = (float(n["ms"]), n.get("op_type", ""))
    elif isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, list) and len(v) >= 2:
                out[k] = (float(v[0]), str(v[1]))
            elif isinstance(v, (int, float)):
                out[k] = (float(v), "")
    elif isinstance(d, list):
        for k, v in d:
            if isinstance(v, list) and len(v) >= 2:
                out[k] = (float(v[0]), str(v[1]))
            else:
                out[k] = (float(v), "")
    return out


# ---------------------------------------------------------------------------
# Small text-safe formatting helpers
# ---------------------------------------------------------------------------


def top_counts(d: dict, limit: int = 8) -> list:
    return sorted(d.items(), key=lambda kv: -kv[1])[:limit]


def sanitize_float(v, nd: int = 5):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, nd)
