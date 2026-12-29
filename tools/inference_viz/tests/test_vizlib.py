#!/usr/bin/env python3
"""Parser/grouping checks for tools/inference_viz (no GPU needed).

Run: python3 tools/inference_viz/tests/test_vizlib.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vizlib  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("  " + str(detail) if not cond else ""))
    if not cond:
        fails.append(name)


def synthetic_graph(num_layers=2, num_levels=40):
    nodes = []
    levels = []
    # build minimal LLM-shaped graph: input_layernorm_N opens layer N
    for i in range(num_layers):
        nodes.append({"name": f"RMSNorm_fused_/input_layernorm{'' if i == 0 else '_' + str(i)}/Mul_1",
                      "op_type": "RMSNorm", "attributes": {}, "inputs": [], "outputs": [],
                      "dependencies": [], "dependents": []})
        nodes.append({"name": f"/q_proj{'' if i == 0 else '_' + str(i)}/MatMul", "op_type": "MatMul",
                      "attributes": {}, "inputs": [], "outputs": [], "dependencies": [], "dependents": []})
        nodes.append({"name": f"/down_proj{'' if i == 0 else '_' + str(i)}/MatMul", "op_type": "MatMul",
                      "attributes": {}, "inputs": [], "outputs": [], "dependencies": [], "dependents": []})
    nodes.append({"name": "RMSNorm_fused_/norm/Mul_1", "op_type": "RMSNorm", "attributes": {},
                  "inputs": [], "outputs": [], "dependencies": [], "dependents": []})
    # levels: 0..num_levels-1, put nodes at fixed positions
    levels = [[] for _ in range(num_levels)]
    for i, n in enumerate(nodes):
        lv = min(num_levels - 1, i * 5)
        levels[lv].append(n["name"])
    doc = {"summary": {"num_nodes": len(nodes), "num_concurrent_levels": num_levels},
           "nodes": nodes, "levels": levels, "inputs": [], "outputs": []}
    return vizlib.normalize_graph(doc)


def test_llm_grouping():
    g = synthetic_graph()
    plan = vizlib.group_plan(g, "llm")
    check("llm layers parsed", len(plan["groups"]) == 3, [x["label"] for x in plan["groups"]])
    check("layer0 has q_proj", any(n["stage"] == "qkv" for n in g["nodes"] if n["group"] == 0))
    check("final group is lm head", plan["groups"][-1]["key"] == "final")
    tz = vizlib.group_timings(g, plan, {n["name"]: (1.0, n["op_type"]) for n in g["nodes"]})
    check("all nodes matched", tz["matched_nodes"] == len(g["nodes"]))
    check("total sums", abs(tz["total_ms"] - len(g["nodes"])) < 1e-6, tz["total_ms"])


def test_llm_log_parser():
    log = """[prompt] 3 tokens, 0 image span(s) (history 0 turns)
[prefill] L=3
[submitprof] op-type       calls   gpu_ms   avg_ms
[submitprof] MatMul            2    10.00    5.000
[submitprof] TOTAL             2    10.00
[submitprof] --- top 2 slowest ops ---
[submitprof]    6.000ms  MatMul       /q_proj/MatMul
[submitprof]    4.000ms  MatMul       /down_proj/MatMul
[prefill] 12.0ms (wall 15.0)  → token 42  hi
[submitprof] op-type       calls   gpu_ms   avg_ms
[submitprof] TOTAL             2     3.00
[submitprof] --- top 2 slowest ops ---
[submitprof]    2.000ms  MatMul       /q_proj/MatMul
[submitprof]    1.000ms  MatMul       /down_proj/MatMul
[r1] 4.0ms (wall 5.0)  past_len=3 pos=3  → 43  there
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(log)
        path = f.name
    try:
        res = vizlib.parse_llm_log(path)
        check("two phases", len(res["phases"]) == 2, len(res["phases"]))
        p0, p1 = res["phases"]
        check("prefill fields", p0["kind"] == "prefill" and p0["ms"] == 12.0 and p0["total_ms"] == 10.0)
        check("decode fields", p1["kind"] == "decode" and p1["token"] == 43 and p1["past_len"] == 3)
        check("node timings attached", abs(p0["nodes"]["/q_proj/MatMul"][0] - 6.0) < 1e-9)
        check("token text kept", p0["token_text_log"] == "hi")
    finally:
        os.unlink(path)


def test_h3_log_parser():
    log = """[transformer] /x/body.vkopbin
  layout: text=8 audio=0 video=4 seq=12 steps=2 (real text conditioning)
  step 1/2  t=0.0000 sigma=1.0000->0.9983  run 100.0 ms
  sample           n=96    finite=yes   min=-2.0 max=3.0 mean=0.5
  step 2/2  t=0.5000 sigma=0.9983->0.0000  run 90.0 ms
  sample           n=96    finite=yes   min=-1.0 max=2.0 mean=0.1
[vae] /x/vae.vkopbin
  run 44.0 ms
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(log)
        path = f.name
    try:
        res = vizlib.parse_h3_log(path)
        check("two steps", len(res["steps"]) == 2)
        check("layout parsed", res["summary"]["layout"]["video"] == 4)
        check("sample attached", res["steps"][0]["sample"]["mean"] == 0.5)
        check("vae run", res["summary"]["vae_run_ms"] == 44.0)
    finally:
        os.unlink(path)


def test_dit_block_spans():
    # H3 geometry: 1295 levels -> 55 groups (pre, ref0, ref1, pack, 50 blocks, epi)
    levels = [[] for _ in range(1295)]
    nodes = [{"name": f"n{i}", "op_type": "MatMul", "attributes": {}, "inputs": [],
              "outputs": [], "dependencies": [], "dependents": []} for i in range(1)]
    for i, n in enumerate(nodes):
        levels[i % 1295].append(n["name"])
    g = vizlib.normalize_graph({"summary": {}, "nodes": nodes, "levels": levels,
                                "inputs": [], "outputs": []})
    spans = vizlib.h3_block_spans(g)
    check("h3 group count", len(spans) == 55, len(spans))
    check("first blocks", spans[4][0] == "B0" and spans[4][2] == 40 and spans[4][3] == 64)
    check("last block", spans[53][0] == "B49" and spans[-1][0] == "epi")


if __name__ == "__main__":
    test_llm_grouping()
    test_llm_log_parser()
    test_h3_log_parser()
    test_dit_block_spans()
    print("\n%s" % ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
    sys.exit(1 if fails else 0)
