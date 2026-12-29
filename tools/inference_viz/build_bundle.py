#!/usr/bin/env python3
"""Build an offline inference-visualization bundle from real vkop artifacts.

Examples:
  # LLM run: vkop graph + llm_chat/llm_serve log (+ optional --profile JSON)
  python3 tools/inference_viz/build_bundle.py --kind llm \
      --graph /tmp/llm.vkopbin --log /tmp/llm_rust.log \
      --title "Qwen3-VL-2B prefill + decode" --out tools/inference_viz/bundles/llm_rust

  # DiT run: vkop graph + minimax_h3 log + per-node profile JSON
  python3 tools/inference_viz/build_bundle.py --kind dit \
      --graph /tmp/body_full.json --log /tmp/h3now/h3_small.log \
      --profile /tmp/times_prof5s.json \
      --title "MiniMax-H3 50-step loop" --out tools/inference_viz/bundles/h3_demo

The builder needs no GPU.  Extra reference material (HF attention/KV/curves,
media frames/videos) can be dropped into the bundle directory by hand; the
bundles committed with this tool document where their extra files came from.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import vizlib  # noqa: E402


def dump(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def compact_graph(graph: dict, plan: dict, node_ms: list | None = None) -> dict:
    nodes = []
    for i, n in enumerate(graph["nodes"]):
        row = {
            "name": n["name"],
            "op_type": n["op_type"],
            "level": n.get("level", -1),
            "group": n.get("group", -1),
            "stage": n.get("stage", "other"),
            "attributes": {
                k: v
                for k, v in (n.get("attributes") or {}).items()
                if k
                in (
                    "num_heads",
                    "num_kv_heads",
                    "has_cache",
                    "scale",
                    "causal",
                    "mask_causal",
                    "h3_self_attention",
                    "axis",
                    "perm",
                    "eps",
                    "transB",
                    "allowzero",
                )
            },
            "inputs": [
                {"name": x["name"], "dtype": x["dtype"], "dims": x["dims"]}
                for x in n.get("inputs", [])[:8]
            ],
            "outputs": [
                {"name": x["name"], "dtype": x["dtype"], "dims": x["dims"]}
                for x in n.get("outputs", [])[:3]
            ],
            "dependencies": list(n.get("dependencies", []))[:8],
            "dependents": list(n.get("dependents", []))[:8],
        }
        if node_ms is not None and i < len(node_ms):
            row["ms"] = round(float(node_ms[i]), 4)
        nodes.append(row)
    return {
        "source": graph.get("source", {}),
        "summary": graph.get("summary", {}),
        "inputs": graph.get("inputs", []),
        "outputs": graph.get("outputs", []),
        "levels": graph["levels"],
        "nodes": nodes,
        "plan": {
            "kind": plan["kind"],
            "groups": plan["groups"],
            "stage_order": plan["stage_order"],
            "stage_labels": plan["stage_labels"],
        },
    }


def build_llm(args) -> None:
    os.makedirs(os.path.join(args.out, "media"), exist_ok=True)
    graph = vizlib.load_graph(args.graph)
    plan = vizlib.group_plan(graph, "llm")
    log = vizlib.parse_llm_log(args.log)
    if not log["phases"]:
        raise SystemExit("no [prefill]/[rN] phases found in " + args.log)
    idx = {n["name"]: i for i, n in enumerate(graph["nodes"])}
    phases = []
    for p in log["phases"]:
        tz = vizlib.group_timings(graph, plan, p["nodes"])
        arr = [0.0] * len(graph["nodes"])
        for nm, (ms, _op) in p["nodes"].items():
            i = idx.get(nm)
            if i is not None:
                arr[i] = round(ms, 4)
        phases.append(
            {
                "id": p["id"],
                "kind": p["kind"],
                "index": p["index"],
                "label": p["label"],
                "ms": p["ms"],
                "wall_ms": p["wall_ms"],
                "past_len": p.get("past_len"),
                "pos": p.get("pos"),
                "token": p.get("token"),
                "first_token": p.get("first_token"),
                "tokens": p.get("tokens"),
                "log_text": p.get("token_text_log", ""),
                "kv_len": p.get("kv_len"),
                "total_ms": p["total_ms"],
                "node_ms": arr,
                "groups_ms": tz["groups_ms"],
                "stages_ms": tz["stages_ms"],
                "op_totals": [
                    {"type": k, "ms": v}
                    for k, v in list(tz["op_totals"].items())[:12]
                ],
                "matched_nodes": tz["matched_nodes"],
            }
        )
    dump(os.path.join(args.out, "graph.json"), compact_graph(graph, plan))
    dump(os.path.join(args.out, "phases.json"), {"phases": phases})
    manifest = {
        "id": os.path.basename(args.out.rstrip("/")),
        "kind": "llm",
        "title": args.title or "LLM prefill + decode",
        "device": args.device or "",
        "created": args.created or "",
        "description": args.description
        or "vkop LLM graph with per-phase VKOP_SUBMIT_PROF=1 node timings.",
        "files": {
            "graph": "graph.json",
            "phases": "phases.json",
        },
        "media": {},
    }
    existing = os.path.join(args.out, "manifest.json")
    if os.path.exists(existing):
        try:
            old = json.load(open(existing, encoding="utf-8"))
            for key in ("reference", "kv", "curves"):
                if key in old.get("files", {}):
                    manifest["files"][key] = old["files"][key]
            if old.get("media"):
                manifest["media"] = old["media"]
        except Exception:
            pass
    dump(os.path.join(args.out, "manifest.json"), manifest)
    print(
        f"llm bundle -> {args.out}: {len(phases)} phase(s), "
        f"{len(graph['nodes'])} nodes, {len(plan['groups'])} groups"
    )


def build_dit(args) -> None:
    os.makedirs(os.path.join(args.out, "media"), exist_ok=True)
    graph = vizlib.load_graph(args.graph)
    plan = vizlib.group_plan(graph, "dit")
    log = vizlib.parse_h3_log(args.log)
    if not log["steps"]:
        raise SystemExit("no 'step N/M ... run X ms' lines found in " + args.log)
    node_ms = None
    tz = None
    if args.profile:
        timings = vizlib.normalize_profile_json(args.profile)
        # build the node_ms array without mutating graph stage info
        lvl = vizlib._level_map(graph)
        gi_of = {}
        for g in plan["groups"]:
            for lv in range(g["start_level"], g["end_level"] + 1):
                gi_of[lv] = g["index"]
        # attach group/stage (vizlib.group_plan does this on the graph object)
        tz = vizlib.group_timings(graph, plan, timings)
        idx = {n["name"]: i for i, n in enumerate(graph["nodes"])}
        node_ms = [0.0] * len(graph["nodes"])
        for nm, (ms, _op) in timings.items():
            i = idx.get(nm)
            if i is not None:
                node_ms[i] = round(ms, 3)
    steps = log["steps"]
    summary = log["summary"]
    step_ms = [s["ms"] for s in steps]
    steps_out = {
        "summary": {
            "kind": "dit",
            "geometry": summary.get("layout"),
            "transformer_graph": summary.get("transformer_graph", ""),
            "vae_graph": summary.get("vae_graph", ""),
            "steps": steps,
            "step_ms_median": round(float(sorted(step_ms)[len(step_ms) // 2]), 1),
            "step_ms_first": step_ms[0],
            "step_ms_steady": round(
                float(sorted(step_ms[5:])[len(step_ms[5:]) // 2])
                if len(step_ms) > 5
                else step_ms[-1],
                1,
            ),
            "vae_run_ms": summary.get("vae_run_ms"),
            "video_stats": summary.get("video_stats"),
            "frames": summary.get("frames"),
        },
        "sample_curve": [
            {
                "step": s["step"],
                "t": s["t"],
                "sigma_before": s["sigma_before"],
                "sigma_after": s["sigma_after"],
                **{
                    k: s["sample"][k]
                    for k in ("min", "max", "mean")
                    if s.get("sample")
                },
            }
            for s in steps
            if s.get("sample")
        ],
    }
    if tz is not None:
        steps_out["profile"] = {
            "id": "step",
            "kind": "denoise_step",
            "label": "One denoising step (profiled)",
            "ms": tz["total_ms"],
            "groups_ms": tz["groups_ms"],
            "stages_ms": tz["stages_ms"],
            "op_totals": [
                {"type": k, "ms": v}
                for k, v in list(tz["op_totals"].items())[:12]
            ],
            "total_ms": tz["total_ms"],
            "matched_nodes": tz["matched_nodes"],
        }
    dump(os.path.join(args.out, "graph.json"), compact_graph(graph, plan, node_ms))
    dump(os.path.join(args.out, "steps.json"), steps_out)
    manifest = {
        "id": os.path.basename(args.out.rstrip("/")),
        "kind": "dit",
        "title": args.title or "DiT denoising loop",
        "device": args.device or "",
        "created": args.created or "",
        "description": args.description or "vkop DiT graph with step loop log.",
        "files": {"graph": "graph.json", "steps": "steps.json"},
        "media": {},
    }
    existing = os.path.join(args.out, "manifest.json")
    if os.path.exists(existing):
        try:
            old = json.load(open(existing, encoding="utf-8"))
            if "memory" in old.get("files", {}):
                manifest["files"]["memory"] = old["files"]["memory"]
            if old.get("profile_meta"):
                manifest["profile_meta"] = old["profile_meta"]
            if old.get("media"):
                manifest["media"] = old["media"]
        except Exception:
            pass
    dump(os.path.join(args.out, "manifest.json"), manifest)
    print(
        f"dit bundle -> {args.out}: {len(steps)} step(s), "
        f"{len(graph['nodes'])} nodes, {len(plan['groups'])} groups"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["llm", "dit"], required=True)
    ap.add_argument("--graph", required=True, help=".vkopbin or inspect --json dump")
    ap.add_argument("--log", required=True, help="llm_chat/llm_serve or minimax_h3 log")
    ap.add_argument("--profile", help="per-node profile JSON (DiT; optional for LLM)")
    ap.add_argument("--out", required=True, help="bundle output directory")
    ap.add_argument("--title", default="")
    ap.add_argument("--device", default="")
    ap.add_argument("--created", default="")
    ap.add_argument("--description", default="")
    args = ap.parse_args(argv)
    if args.kind == "llm":
        build_llm(args)
    else:
        build_dit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
