# vkop inference visualization

A standalone single-page app for replaying and inspecting vkop inference
traces (LLM prefill/decode and DiT denoising loops).  It is independent of
`llm/server/web_ui.html`.

## Quick start

```bash
# 1. serve the committed offline bundles
python3 tools/inference_viz/serve.py --port 8790
# open http://127.0.0.1:8790/

# 2. build a new bundle from a real run
#    LLM: vkop graph (.vkopbin) + llm_chat/llm_serve log (VKOP_SUBMIT_PROF=1)
python3 tools/inference_viz/build_bundle.py --kind llm \
    --graph /tmp/llm.vkopbin --log /tmp/llm_rust.log \
    --title "Qwen3-VL-2B prefill + decode" --out tools/inference_viz/bundles/llm_rust

#    DiT: inspect JSON (or .vkopbin) + minimax_h3 log + per-node profile JSON
python3 tools/inference_viz/build_bundle.py --kind dit \
    --graph /tmp/body_full.json --log /tmp/h3now/h3_small.log \
    --profile /tmp/times_prof5s.json \
    --title "MiniMax-H3 50-step loop" --out tools/inference_viz/bundles/h3_demo
```

The page deep-links with `?bundle=<id>&tab=overview|replay|timeline|detail|kv`.
A bundle is a directory with `manifest.json` plus the files it names.  Extra
reference material (HF attention/KV/curves, media frames) can be placed in the
bundle directory; the shipped bundles document their provenance in
`manifest.json`.

## What it shows

| tab | contents |
|---|---|
| **总览 (Overview)** | KPI tiles, per-layer/block structure (LLM: per-layer stacked stage bars; DiT: per-block timing heat strip), op-type ranked bars, residual-stream RMS vkop vs HF (log axis), denoise loop / decode token charts |
| **执行回放 (Replay)** | animated step-by-step walk through one prefill/decode step or one DiT denoising step: layer/block cards light up as the replay passes them, node list follows execution order and shows the current node's op, stage, shape, attributes and GPU time |
| **性能时间线 (Timeline)** | per-phase GPU ms bars (LLM) or 50-step denoise bars (DiT), stage totals, top-op ranking, table view |
| **图层细节 · 中间张量 (Detail)** | clickable layer/block grid with stage breakdown, filterable node table, intermediate tensors (LLM: vkop vs HF attention maps, Q/K/V RMS curves, entropy, token/top-k comparison; DiT: per-step previews, final latent, frames, contact sheet, videos, audio, VRAM curve) |
| **KV / Attention** | attention heatmaps per layer/head and token step (HF reference and, for LLM prefill, vkop-computed from dumped Q/K), per-token KV RMS curves, KV length |

## Offline bundle data provenance

* `bundles/h3_demo/`
  * graph: MiniMax-H3 reconv body graph, 2689 nodes / 1295 concurrent levels
    (`/tmp/body_full.json`, read with `onnx2vkop.inspect --json` equivalents).
  * step loop: real 768p 48×84 50-step run log (`/tmp/h3now/h3_small.log`);
    per-node timings: profiled 1080p single-step run
    (`/tmp/times_prof5s.json`, 479.1 s GPU, Attention 83.7%).
  * media: 768p frames/video (`example/minimax_h3/out/b3_48x84_50step_*`,
    `/tmp/h3_va_big_real`), 1080p frame/contact sheet
    (`example/minimax_h3/out/h3_1080p_5s_real`), 256×256 step previews
    (`/tmp/h3now/gif0.png`, `gif7.png`), final latent from `sample.f32`.
* `bundles/llm_rust/`
  * graph: Qwen3-VL-2B fp16 `llm.vkopbin` (569 nodes, 359 levels).
  * phases: real `llm_chat` run log (`/tmp/llm_rust.log`, prompt "Give me
    three tips for learning Rust", 15 prompt tokens + 9 decode steps,
    per-node `VKOP_SUBMIT_PROF=1` on the local Intel ARL device).
  * reference: HF Qwen3-VL-2B-Instruct eager forward (`/tmp/viz_hf_ref.npz`),
    attention maps, KV per-token RMS, tokens/top-k.
  * vkop attention maps: recomputed from `llm_driver` tensor dumps of Q/K
    (`/tmp/viz_qkv_prefill`), using the graph's `attention_bias` mask.
  * **Caveat:** the local `llm.vkopbin` + `build/llm_chat` pair produced a
    numeric mismatch (vkop argmax differs from the HF reference on every
    round; residual RMS diverges from layer 2 onward).  The page shows the
    real vkop timings and the HF reference side by side and labels the
    mismatch; re-run `build_bundle.py` with a clean artifact when available.

## Live mode (reserved)

`serve.py` exposes `GET /api/live` and the page probes it on load: `204` means
"no source attached" and the header shows 离线; a `200` with the same JSON
shape as a bundle manifest + phases turns the header pill into 实时.

The intended producer is a thin sidecar that reads a running `llm_chat` /
`llm_serve` / `minimax_h3` log (the `[submitprof]` blocks and `[prefill]` /
`[rN]` / `step` lines parse identically through `vizlib.parse_llm_log` /
`vizlib.parse_h3_log`) and returns `{bundle, phases}` incrementally.  No C++
changes are required for the log-file route; adding a structured push from the
runtime (`last_run_timings_` is already exposed by `Runtime::last_run_timings()`)
would remove the log scrape.  Neither path is wired yet on purpose — the
offline replay is the contract.

## Files

| file | role |
|---|---|
| `vizlib.py` | .vkopbin graph reader (FlatBuffers + mmap), log parsers, layer/block grouping, timing aggregation |
| `build_bundle.py` | offline bundle builder |
| `serve.py` | tiny static server + `/api/bundles` + reserved `/api/live` |
| `web/index.html` | single-page UI (vanilla JS/SVG, light/dark, no dependencies) |
| `bundles/` | shipped offline bundles |
| `tests/test_vizlib.py` | parser/grouping checks without a GPU |
