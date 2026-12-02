// junka @ 2026
// End-to-end conversational driver for llm.vkopbin (Qwen3 / Qwen3-VL LLM,
// buffer backend). Text in → generated text out, no .npy dumps required.
//
// 架构参数 (NLAYERS / NKV / HD / HIDDEN) 在 LoadModel 之后从 runtime inputs
// 动态推断 —— 同一个驱动同时支持：
//   · Qwen3-VL-2B 多模态：3D MRoPE position_ids + deepstack_embeds_*
//     + image_pad_mask（有 --image/--visual 时自动启用）
//   · Qwen3-8B / Qwen3-4B / 其他纯文本：2D 标准 RoPE，无视觉 I/O
//
// 推理（加载、前缀复用、分块 prefill、MTP 投机解码、采样、KV 环、线性状态）全在
// llm_engine.hpp 的 vkop::llm::Engine 里，与 llm_serve 共用；这里只是 REPL 前端：
// 参数、视觉塔、多轮对话模板、打印。
//
// Reuses:
//   - llm/exporter/driver/llm_engine.hpp   (the shared inference engine)
//   - llm/tokenizer   (BBPE encode/decode + chat template)
//   - llm/exporter/driver/conversation.hpp (多轮上下文：token 级历史 + 整段重 prefill)
//   - llm/exporter/driver/kv_cache.hpp     (KV 预分配 / 每轮 reset / present→past)
//   - llm.vkopbin     (LLM graph, KV-cache as explicit I/O)
//   - embed_tokens.bin (standalone [vocab, hidden] fp16 embedding table,
//     exported by qwen3vl_export_onnx.py 或 qwen3_export_onnx.py)
//
// Usage:
//   llm_chat <model.vkopbin> <embed_tokens.bin> <tokenizer.bin> [max_new]
//            [--image <img>]... --visual <visual.vkopbin>
//   (--image 可重复，多图按给出顺序与 prompt 里的 image_pad 标记一一对应；
//    这些图属于第一轮，之后的轮次靠历史复用它们)
//   (then type prompts on stdin, Ctrl-D to quit)
//   同进程里的每条输入都是下一轮的上下文（VKOP_RAW_PROMPT=1 关掉，每行独立）。
//   带 MTP 头的图在贪心解码时自动走投机解码（VKOP_MTP=0 关掉）；
//   VKOP_SPEC_REF=<ids> 每轮与参考 token 比对，VKOP_SPEC_OUT=<file> 导出本轮 token。
//   测速类开关（verify bench）在 llm_bench。
//
// Build: `make llm_chat` (ENABLE_LLM_CHAT is on by default; `make` builds it
// along with the rest). See the ENABLE_LLM_CHAT block in CMakeLists.txt.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <chrono>

#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "include/logger.hpp"
#include "core/Tensor.hpp"
#include "core/runtime.hpp"
#include "tokenizer.hpp"
#include "image_preproc.hpp"
#include "conversation.hpp"
#include "llm_engine.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "include/stb_image.h"

using vkop::core::ITensor;
using vkop::core::Runtime;
using vkop::core::as_tensor;
using vkop::export_::Conversation;
using vkop::export_::ImageBlock;
using vkop::export_::RenderedContext;
using vkop::export_::preprocess_image_noresize;
using vkop::llm::fill_i64_input;
using vkop::llm::upload_input;

namespace {

// ---- profiling helpers ----
struct PerfMetrics {
    // Prefill (current round)
    double prefill_ms = 0;
    int prefill_tokens = 0;

    // Decode (current round)
    int decode_steps = 0;
    double total_decode_ms = 0;
    std::vector<double> per_token_ms;  // per-step latency for percentile calc
    // Per-step WALL time (fill + upload + Run + argmax), not just rt->Run():
    // the host-side wins (GPU argmax, host-imported decode inputs) live
    // outside Run(), so run_ms alone is blind to them.
    double total_decode_wall_ms = 0;
    std::vector<double> per_token_wall_ms;

    // Session-wide accumulators
    int total_prompt_tokens = 0;
    int total_generated_tokens = 0;
    int total_rounds = 0;

    double prefill_tok_per_sec() const {
        return prefill_ms > 0 ? (prefill_tokens / (prefill_ms / 1000.0)) : 0;
    }
    double decode_tok_per_sec() const {
        return total_decode_ms > 0 ? (decode_steps / (total_decode_ms / 1000.0)) : 0;
    }
    double avg_decode_ms() const {
        return decode_steps > 0 ? (total_decode_ms / decode_steps) : 0;
    }

    // Percentile from per_token_ms (sorted internally).
    double percentile(double p) const {
        if (per_token_ms.empty()) return 0;
        auto sorted = per_token_ms;
        std::sort(sorted.begin(), sorted.end());
        double idx = (p / 100.0) * (sorted.size() - 1);
        size_t lo = static_cast<size_t>(idx);
        size_t hi = lo + 1;
        if (hi >= sorted.size()) return sorted.back();
        double frac = idx - lo;
        return sorted[lo] * (1 - frac) + sorted[hi] * frac;
    }
};

// One image's visual outputs: image_features + 3 deepstack tensors, each
// (n_img, HIDDEN) fp16, plus grid_thw for rope_index.
struct VisualFeatures {
    std::vector<uint16_t> image_features;   // (n_img * HIDDEN)
    std::vector<uint16_t> deepstack[3];     // each (n_img * HIDDEN)
    int n_img = 0;
    int grid_t = 0, grid_h = 0, grid_w = 0;
};

// Visual encoder session: visual.vkopbin is loaded once and reused for every
// image in the session (each run only refills pixel_values + grid_thw and
// re-reads the 4 outputs). The Runtime owns the tensor set, so features must be
// copied out before the next run — run() returns them by value.
struct VisualEngine {
    std::shared_ptr<Runtime> vrt;
    std::shared_ptr<vkop::VulkanCommandPool> cmdpool;

    VisualEngine(const std::shared_ptr<vkop::VulkanCommandPool>& cp,
                 const std::string& visual_vkopbin)
        : cmdpool(cp) {
        vrt = std::make_shared<Runtime>(cmdpool, visual_vkopbin, /*precision=*/1);
        vrt->set_backend_buffer(true);
        std::printf("=== LoadModel (visual) ===\n");
        vrt->LoadModel();
        std::printf("=== LoadModel (visual) done ===\n");
        check_visual_graph(*vrt);
    }

    // The graph takes grid_thw as an input, so the pos_embed interpolation,
    // rotary tables and everything else derived from the grid are computed
    // inside it at run time (see qwen3vl_visual_dynamic.py). The only grid-free
    // constants left are the patch geometry, which image_preproc.hpp must
    // describe exactly. Verify before the first image so a mismatch fails
    // loudly at load instead of silently mis-slicing pixel_values.
    //
    // The row dim (kRow) is a real graph constant; pixel_values' leading dim
    // and image_features' rows are symbolic ("seq_len"/"num_image_patches") and
    // the runtime substitutes 1 for a dynamic dim at load, so they carry no
    // information here — the driver ResizeInput's the first one per image.
    static void check_visual_graph(Runtime& rt) {
        auto pv = rt.GetInput("pixel_values");
        if (!pv)
            throw std::runtime_error("visual graph has no pixel_values input");
        auto g = rt.GetInput("grid_thw");
        if (!g)
            throw std::runtime_error(
                "visual graph has no grid_thw input — it is a static-grid "
                "export; re-export with the current qwen3vl_export_onnx.py");
        if (g->dtype() != typeid(int64_t))
            throw std::runtime_error("visual grid_thw input is not int64");
        auto s = pv->getShape();
        const int row = vkop::export_::kRow;
        if (s.size() != 2 || s[1] != row) {
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                          "visual graph pixel_values [%d,%d] does not match "
                          "compiled constants (want [seq_len,%d] with "
                          "patch=%d temporal=%d chans=%d). The graph was "
                          "exported for a different vision config — re-export "
                          "it with a matching model.",
                          s.empty() ? 0 : s[0], s.size() > 1 ? s[1] : 0, row,
                          vkop::export_::kPatch, vkop::export_::kTemporalPatch,
                          vkop::export_::kInChans);
            throw std::runtime_error(buf);
        }
        std::printf("[visual] graph pixel_values [%d,%d] + grid_thw int64 "
                    "matches patch=%d temporal=%d merge=%d chans=%d (dynamic "
                    "grid)\n",
                    s[0], s[1], vkop::export_::kPatch,
                    vkop::export_::kTemporalPatch, vkop::export_::kMerge,
                    vkop::export_::kInChans);
    }

    VisualFeatures run(const std::string& image_path) {
        VisualFeatures vf;
        int w = 0, h = 0, c = 0;
        unsigned char* img = stbi_load(image_path.c_str(), &w, &h, &c, 3);
        if (!img) throw std::runtime_error("stbi_load failed: " + image_path);
        std::printf("[visual] image %s  %dx%d ch=%d\n", image_path.c_str(), w, h, c);
        auto pr = preprocess_image_noresize(img, h, w, 3);
        stbi_image_free(img);
        if (pr.pixel_values_fp16.empty())
            throw std::runtime_error("image not divisible by patch*merge (16*2=32)");
        vf.grid_t = pr.grid_t; vf.grid_h = pr.grid_h; vf.grid_w = pr.grid_w;
        // n_img (LLM image-token count) = visual pixel seq_len / merge^2. The
        // visual encoder consumes seq_len = grid_t*grid_h*grid_w patches
        // (pre-merge) but emits image_features of (n_img, HIDDEN) where n_img
        // = that / merge^2 (the spatial merge happens inside the visual
        // graph). For 224x224: seq_len=196, n_img=49.
        vf.n_img = pr.seq_len / (vkop::export_::kMerge * vkop::export_::kMerge);
        std::printf("[visual] grid_thw=[%d,%d,%d] n_img=%d seq_len=%d\n",
                    vf.grid_t, vf.grid_h, vf.grid_w, vf.n_img, pr.seq_len);
        if (pr.seq_len != pr.grid_t * pr.grid_h * pr.grid_w) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "preprocess produced seq_len=%d but grid=[%d,%d,%d] "
                          "(=%d patches)",
                          pr.seq_len, pr.grid_t, pr.grid_h, pr.grid_w,
                          pr.grid_t * pr.grid_h * pr.grid_w);
            throw std::runtime_error(buf);
        }

        // grid_thw drives the whole grid-derived half of the graph (pos_embed
        // interpolation table lookup, rotary, merge order), so it is a real
        // input now — one row per image, (1,3) int64 {t,h,w}.
        const int64_t gthw[3] = {vf.grid_t, vf.grid_h, vf.grid_w};
        fill_i64_input(vrt, "grid_thw", {1u, 3u}, gthw);
        upload_input(cmdpool, vrt->GetInput("grid_thw"));
        vrt->ResizeInput("pixel_values",
                         {static_cast<uint32_t>(pr.seq_len),
                          static_cast<uint32_t>(pr.row)});
        auto t = vrt->GetInput("pixel_values");
        as_tensor<uint16_t>(t)->fillToCPU(pr.pixel_values_fp16.data());
        as_tensor<uint16_t>(t)->copyToGPU(cmdpool);
        double ms = vrt->Run();
        vrt->ReadResult();
        std::printf("[visual] run %.1fms\n", ms);

        const char* outs[] = {"image_features", "deepstack_features_0",
                              "deepstack_features_1", "deepstack_features_2"};
        std::vector<uint16_t>* dsts[] = {&vf.image_features, &vf.deepstack[0],
                                         &vf.deepstack[1], &vf.deepstack[2]};
        for (int i = 0; i < 4; ++i) {
            auto o = vrt->GetOutput(outs[i]);
            if (!o) throw std::runtime_error(std::string("no visual output ") + outs[i]);
            auto og = as_tensor<uint16_t>(o);
            og->copyToCPU(cmdpool);
            *dsts[i] = og->data();
        }
        return vf;
    }
};

// VKOP_RAW_PROMPT 调试路径：不过 chat template、也不累积历史，把一行输入当成
// 独立序列（对齐 dump_llm_decode.py 那种 proc(text=[text]) 的参考）。这里只做
// HF processor 的 image pad 展开，凑出 Conversation::render() 同款的序列描述。
RenderedContext render_raw(const std::vector<uint32_t>& ids, uint32_t image_pad_id,
                           const std::vector<ImageBlock>& blocks) {
    RenderedContext r;
    size_t next_block = 0;
    for (uint32_t id : ids) {
        if (image_pad_id && id == image_pad_id && next_block < blocks.size()) {
            const ImageBlock& blk = blocks[next_block];
            r.spans.push_back({static_cast<int>(r.ids.size()), blk.n_img,
                               static_cast<int>(next_block)});
            for (int k = 0; k < blk.n_img; ++k) r.ids.push_back(id);
            ++next_block;
        } else {
            r.ids.push_back(id);
        }
    }
    r.mm_types.assign(r.ids.size(), 0);
    for (const auto& s : r.spans)
        for (int i = 0; i < s.count; ++i) r.mm_types[s.start + i] = 1;
    return r;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "usage: %s <llm.vkopbin> <embed_tokens.bin> <tokenizer.bin> [max_new] "
            "[--image <img>]... --visual <visual.vkopbin> [--max-kv N] "
            "[--kv-kind {auto,fp16,bf16,fp8e4m3,fp8e5m2,int4,nf4,nvfp4}]\n",
            argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string embed_path = argv[2];
    const std::string tok_path = argv[3];
    int max_new = 64;
    int max_kv = 8192;
    std::vector<std::string> image_paths;
    std::string visual_path;
    std::string kv_kind_opt = "auto";
    // 采样（默认贪心，行为不变）。思考模型别用贪心：小模型会在 <think> 里原地
    // 打转。Qwen3/3.5 思考模式推荐 --temp 0.6 --top-k 20 --top-p 0.95。
    vkop::llm::SampleParams sp;
    uint64_t seed = 0;
    // Parse optional positional max_new + --image/--visual flags (any order).
    // --image is repeatable: order defines the image→prompt binding.
    bool have_max = false;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--image" && i + 1 < argc) { image_paths.push_back(argv[++i]); }
        else if (a == "--visual" && i + 1 < argc) { visual_path = argv[++i]; }
        else if (a == "--max-kv" && i + 1 < argc) { max_kv = std::atoi(argv[++i]); }
        else if (a == "--kv-kind" && i + 1 < argc) { kv_kind_opt = argv[++i]; }
        else if (a == "--temp" && i + 1 < argc) { sp.temperature = std::strtof(argv[++i], nullptr); }
        else if (a == "--top-k" && i + 1 < argc) { sp.top_k = std::atoi(argv[++i]); }
        else if (a == "--top-p" && i + 1 < argc) { sp.top_p = std::strtof(argv[++i], nullptr); }
        else if (a == "--rep-pen" && i + 1 < argc) { sp.repetition_penalty = std::strtof(argv[++i], nullptr); }
        else if (a == "--seed" && i + 1 < argc) { seed = std::strtoull(argv[++i], nullptr, 10); }
        else if (!a.empty() && a[0] != '-' && !have_max) {
            max_new = std::atoi(a.c_str()); have_max = true;
        }
        else {
            // A typo'd flag used to be dropped silently, which reads as "the
            // option had no effect" rather than "the option was not parsed".
            std::fprintf(stderr,
                "unknown arg: %s\n"
                "usage: %s <llm.vkopbin> <embed_tokens.bin> <tokenizer.bin> "
                "[max_new] [--image <img>]... --visual <visual.vkopbin> "
                "[--max-kv N] [--kv-kind {auto,fp16,bf16,fp8e4m3,fp8e5m2,int4,nf4,nvfp4}] "
                "[--temp T] [--top-k K] [--top-p P] [--rep-pen R] [--seed S]\n",
                argv[i], argv[0]);
            return 1;
        }
    }
    if (max_kv <= 0) {
        std::fprintf(stderr, "[error] --max-kv must be > 0 (got %d)\n", max_kv);
        return 1;
    }
    if (max_kv < max_new) {
        std::fprintf(stderr, "[error] --max-kv %d < max_new %d — the window must "
                     "hold at least one generation\n", max_kv, max_new);
        return 1;
    }
    const bool multimodal = !image_paths.empty() && !visual_path.empty();
    if (!image_paths.empty() && visual_path.empty()) {
        std::fprintf(stderr,
            "[warn] --image 提供了但没有 --visual —— 没有视觉编码器，图片被忽略\n");
    }

    // ---- the engine: device, model, KV, state, GPU TopK ----
    // 贪心时 TopK 只要 k=1（每步读回一个 id）；采样时 k=64，让
    // Sampler::pick_topk 多数步只读回候选而不是整行词表。
    const bool sampling = sp.temperature > 0.0f || sp.repetition_penalty != 1.0f;
    vkop::llm::EngineOptions eo;
    eo.model = model_path;
    eo.embed = embed_path;
    eo.tokenizer = tok_path;
    eo.max_kv = max_kv;
    eo.kv_kind = kv_kind_opt;
    eo.kv_kind_strict = false;          // 历史行为：警告后照用
    eo.sample_topk = sampling ? vkop::llm::kDefaultSampleTopK : 1;
    eo.seed = seed;
    eo.rewind_rng_per_round = false;    // 一个会话一条随机流
    eo.tag = "chat";
    std::unique_ptr<vkop::llm::Engine> engp;
    try {
        engp = std::make_unique<vkop::llm::Engine>(eo);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[error] %s\n", e.what());
        return 1;
    }
    vkop::llm::Engine& eng = *engp;
    const auto& arch = eng.arch();
    const bool ring = eng.ring();
    if (sampling)
        std::printf("[sample] temp=%.2f top_k=%d top_p=%.2f rep_pen=%.2f seed=%llu\n",
                    sp.temperature, sp.top_k, sp.top_p, sp.repetition_penalty,
                    static_cast<unsigned long long>(seed));

    // Visual features (multimodal only): one --image arg per image, all
    // encoded once up-front (the same images apply to the whole session).
    // HF concatenates per-image features in prompt order into the single
    // (total_img_tokens, hidden) deepstack/image_features input; the engine
    // scatters each span's rows from these flat buffers.
    bool have_visual = false;
    std::vector<VisualFeatures> vfs;
    if (multimodal) {
        if (!arch.has_deepstack || !arch.has_image_pad_mask) {
            std::fprintf(stderr,
                "[warn] --image/--visual 提供了，但模型没有 deepstack_embeds / "
                "image_pad_mask 输入 —— 纯文本模型不支持多模态输入，忽略 image\n");
        } else {
            vkop::llm::VisualInputs vin;
            int total_img = 0;
            {
                VisualEngine venc(eng.cmdpool(), visual_path);
                for (const auto& p : image_paths) {
                    auto vf = venc.run(p);
                    vin.block_row0.push_back(total_img);
                    vin.image_features.insert(vin.image_features.end(),
                                              vf.image_features.begin(),
                                              vf.image_features.end());
                    for (int d = 0; d < 3; ++d)
                        vin.deepstack[d].insert(vin.deepstack[d].end(),
                                                vf.deepstack[d].begin(),
                                                vf.deepstack[d].end());
                    vin.blocks.push_back({vf.n_img, vf.grid_t, vf.grid_h, vf.grid_w});
                    total_img += vf.n_img;
                    vfs.push_back(std::move(vf));
                }
            }
            std::printf("[visual] %zu images, total_img=%d tokens, "
                        "image_features=%zu elems\n",
                        image_paths.size(), total_img, vin.image_features.size());
            eng.set_visual(std::move(vin));
            have_visual = true;
        }
    }
    if (ring) {
        std::printf("[ctx] KV 滑窗环 W=%d 行：序列可以无限长，最旧的行让位\n", eng.max_kv());
    } else if (max_kv < 8192) {
        std::printf("[ctx] KV 上限 %d 行（图不支持滑窗环：序列不得超出）\n", max_kv);
    }

    // 会话上下文：图片块先登记（视觉塔已跑完），每轮的 user/assistant turn 累积
    // 在 Conversation 里，每轮整段渲染（引擎复用 KV 里已有的公共前缀）。预算 =
    // KV 上界减去本轮最多要生成的 token 数，超预算整对（user+assistant）丢最旧
    // 的；VKOP_MAX_CTX 可覆盖。
    Conversation conv(eng.tok());
    for (const auto& vf : vfs) {
        conv.addBlock({vf.n_img, vf.grid_t, vf.grid_h, vf.grid_w});
    }
    eng.set_stop_ids(conv.stop_ids());
    int max_ctx = max_kv - max_new;
    if (const char* e = std::getenv("VKOP_MAX_CTX")) {
        const int v = std::atoi(e);
        if (v > 0) max_ctx = v;
    }
    // raw 模式（对齐参考 dump）不过 chat template；没有模板时也没法累积历史，
    // 两种情况都退化成「每条输入独立」。
    const char* raw_env = std::getenv("VKOP_RAW_PROMPT");
    const bool raw_mode = raw_env != nullptr && raw_env[0] == '1';
    const bool multi_turn = !raw_mode && conv.has_template();
    if (raw_mode || !multi_turn) {
        std::printf("[ctx] 单轮模式（%s）：不累积历史\n",
                    raw_mode ? "VKOP_RAW_PROMPT" : "tokenizer.bin 无 chat template");
    } else {
        std::printf("[ctx] 多轮上下文已启用，预算 %d tokens（KV 上界 %d）\n",
                    max_ctx, max_kv);
    }
    if (!raw_mode && have_visual && !conv.has_template()) {
        // 图像内容项要靠 chat template 的占位格式渲染，没模板就渲染不出图。
        std::fprintf(stderr,
            "[warn] tokenizer.bin 没有 chat template，无法渲染图像内容 —— 忽略 --image\n");
        have_visual = false;
    }

    // Profiling state (opt-in via VKOP_PROFILE=1).
    const char* prof_env = std::getenv("VKOP_PROFILE");
    const bool profile_mode = prof_env != nullptr && prof_env[0] == '1';
    PerfMetrics session_metrics;

    // REPL loop.
    {
        std::string stops;
        for (uint32_t id : conv.stop_ids()) {
            stops += (stops.empty() ? "" : ",") + std::to_string(id);
        }
        std::printf("\n=== ready (max_new=%d, stop=[%s]). type a prompt, Ctrl-D to quit ===\n\n",
                    max_new, stops.c_str());
    }
    std::string line;
    int turn = 0;
    auto& tok = eng.tok();
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;

        // 本轮的序列描述：会话模式走 Conversation（含历史），raw 模式把这一行
        // 当成独立序列。会话图片属于第一轮，之后的轮不再重复贴图。
        RenderedContext rctx;
        if (raw_mode) {
            rctx = render_raw(tok.encode(line), conv.image_pad_id(), conv.blocks());
        } else {
            if (!multi_turn) conv.clear();
            const int n_img_this_turn =
                (turn == 0 && have_visual && conv.has_template())
                    ? static_cast<int>(vfs.size()) : 0;
            conv.addUserTurn(line, /*block_first=*/0, n_img_this_turn);
            // 环模式下丢轮次是多余的：窗口本身就是那条界，而且丢了轮次会让
            // 下一轮的 ids 对不上 kv_base，跨轮复用直接失效（退化成整段重算）。
            if (!ring && conv.trimToBudget(max_ctx)) {
                std::printf("[ctx] 超出预算 %d，已丢掉最旧的一问一答（当前历史 %d tokens）\n",
                            max_ctx, conv.context_len());
            }
            rctx = conv.render();
        }
        const std::vector<uint32_t>& ids = rctx.ids;
        std::printf("[prompt] %zu tokens, %zu image span(s) (history %d turns)\n",
                    ids.size(), rctx.spans.size(), static_cast<int>(conv.size()));
        std::fflush(stdout);
        if (const char* dbg = std::getenv("VKOP_CHATDBG"); dbg && dbg[0] == '1') {
            // 与 HF/ORT 逐 token 对齐时用
            std::printf("  [ids]");
            for (uint32_t id : ids) std::printf(" %u", id);
            std::printf("\n");
        }
        // 环模式下序列可以无限长：超出的部分丢最旧的若干行（见引擎的 kv_base）。
        // 无环时仍是硬上界 —— buffer 装不下就是装不下。
        if (!ring && static_cast<int>(ids.size()) + max_new > max_kv) {
            std::fprintf(stderr,
                "[error] 序列 %zu tokens + 最多生成 %d 超出 KV 上限 %d —— "
                "调大 --max-kv / 调小 max_new, 或设 VKOP_MAX_CTX\n",
                ids.size(), max_new, max_kv);
            break;
        }
        const int L = static_cast<int>(ids.size());
        std::printf("[prefill] L=%d\n", L); std::fflush(stdout);

        vkop::llm::Prompt prompt;
        prompt.ids = rctx.ids;
        prompt.mm_types = rctx.mm_types;
        prompt.spans = rctx.spans;
        if (!have_visual) prompt.spans.clear();

        vkop::llm::GenHooks hooks;
        hooks.on_prefill = [&](const vkop::llm::PrefillInfo& pi) {
            std::printf("[prefill] %.1fms (wall %.1f)  → token %d  %s\n",
                        pi.run_ms, pi.wall_ms, pi.first,
                        tok.decode({static_cast<uint32_t>(pi.first)}).c_str());
            std::fflush(stdout);
            if (profile_mode) {
                session_metrics.prefill_tokens = L;
                session_metrics.prefill_ms = pi.run_ms;
            }
        };
        hooks.on_step = [&](const vkop::llm::StepInfo& si) {
            std::string piece;
            for (uint32_t t : si.ids) piece += tok.decode({t});
            if (si.mtp)
                std::printf("[r%d] %.1fms (wall %.1f)  past_len=%d mtp +%zu  → %s\n",
                            si.index, si.run_ms, si.wall_ms, si.past_len,
                            si.ids.size(), piece.c_str());
            else
                std::printf("[r%d] %.1fms (wall %.1f)  past_len=%d pos=%lld%s  → %u  %s\n",
                            si.index, si.run_ms, si.wall_ms, si.past_len,
                            static_cast<long long>(si.pos), si.ring ? " ring" : "",
                            si.ids.back(), piece.c_str());
            std::fflush(stdout);
            if (profile_mode) {
                // Per token, so the averages stay comparable with plain decode.
                const double n = static_cast<double>(si.ids.size());
                for (size_t i = 0; i < si.ids.size(); ++i) {
                    session_metrics.decode_steps++;
                    session_metrics.total_decode_ms += si.run_ms / n;
                    session_metrics.per_token_ms.push_back(si.run_ms / n);
                    session_metrics.total_decode_wall_ms += si.wall_ms / n;
                    session_metrics.per_token_wall_ms.push_back(si.wall_ms / n);
                }
            }
        };
        std::vector<uint32_t> out_ids;
        vkop::llm::GenStats st;
        try {
            eng.generate(prompt, max_new, out_ids, sp, hooks, &st);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[error] %s\n", e.what());
            if (!eng.prefix_trusted()) eng.invalidate_prefix_state();
            break;
        }
        if (st.reason == "stop") std::printf("[done] 本轮结束\n");
        if (st.mtp_rounds)
            std::printf("[mtp] drafts=%d rounds=%d tokens=%d (%.2f/round) "
                        "d1 %.1f%% d2|d1 %.1f%%  wall %.2f ms/token\n",
                        st.mtp_drafts, st.mtp_rounds, st.mtp_tokens,
                        static_cast<double>(st.mtp_tokens) / st.mtp_rounds,
                        100.0 * st.mtp_accepted[0] / st.mtp_rounds,
                        st.mtp_accepted[0]
                            ? 100.0 * st.mtp_accepted[1] / st.mtp_accepted[0]
                            : 0.0,
                        st.mtp_wall_ms / st.mtp_tokens);
        // VKOP_SPEC_REF=<ids file>: compare this round's tokens with a
        // reference (plain greedy) -- the check that MTP changes nothing.
        if (const char* rf = std::getenv("VKOP_SPEC_REF")) {
            std::vector<uint32_t> ref;
            std::ifstream in(rf);
            uint32_t v;
            while (in >> v) ref.push_back(v);
            size_t m = 0;
            while (m < out_ids.size() && m < ref.size() && out_ids[m] == ref[m])
                ++m;
            const size_t cmp_n = std::min(out_ids.size(), ref.size());
            std::printf("[spec-ref] match %zu/%zu %s\n", m, cmp_n,
                        m >= cmp_n ? "IDENTICAL" : "DIVERGED");
        }
        if (const char* of = std::getenv("VKOP_SPEC_OUT")) {
            std::ofstream out(of);
            for (auto v : out_ids) out << v << "\n";
        }
        std::printf("\n=== full decode ===\n%s\n\n", tok.decode(out_ids).c_str());

        // Update session-wide metrics.
        if (profile_mode) {
            session_metrics.total_prompt_tokens += L;
            int generated = static_cast<int>(out_ids.size()) - 1;  // first token from prefill
            session_metrics.total_generated_tokens += generated;
            session_metrics.total_rounds++;

            // Per-round summary.
            std::printf("[profile] round %d:\n", turn + 1);
            std::printf("  prefill: %d tokens in %.1fms (%.1f tok/s)\n",
                        session_metrics.prefill_tokens, session_metrics.prefill_ms,
                        session_metrics.prefill_tok_per_sec());
            std::printf("  decode:  %d tokens in %.1fms (%.1f tok/s, avg %.1fms/token)\n",
                        session_metrics.decode_steps, session_metrics.total_decode_ms,
                        session_metrics.decode_tok_per_sec(), session_metrics.avg_decode_ms());
            std::printf("  decode wall: %d tokens in %.1fms (%.1f tok/s, avg %.1fms/token)\n",
                        session_metrics.decode_steps, session_metrics.total_decode_wall_ms,
                        session_metrics.decode_steps > 0
                            ? session_metrics.decode_steps /
                                  (session_metrics.total_decode_wall_ms / 1000.0)
                            : 0.0,
                        session_metrics.decode_steps > 0
                            ? session_metrics.total_decode_wall_ms /
                                  session_metrics.decode_steps
                            : 0.0);
            std::printf("  kv cache: %d/%d (%.1f%%)\n",
                        L + session_metrics.decode_steps, eng.max_kv(),
                        (static_cast<double>(L) + session_metrics.decode_steps) /
                            eng.max_kv() * 100.0);
            std::printf("\n");
            std::fflush(stdout);
        }

        // 回复原样进历史（不重新分词）：下一轮整段渲染时，模型看到的就是它自己
        // 上一轮写下的 token；引擎按最长公共前缀复用 KV。
        if (!raw_mode) {
            conv.addAssistantTurn(out_ids);
            ++turn;
        }
    }

    // Session-wide summary on exit.
    if (profile_mode && session_metrics.total_rounds > 0) {
        std::printf("\n[profile] session summary (%d rounds):\n", session_metrics.total_rounds);
        std::printf("  total prompt tokens: %d\n", session_metrics.total_prompt_tokens);
        std::printf("  total generated tokens: %d\n", session_metrics.total_generated_tokens);
        std::printf("  avg prefill tok/s: %.1f\n",
                    session_metrics.total_prompt_tokens /
                    (session_metrics.prefill_ms / 1000.0 * session_metrics.total_rounds));
        std::printf("  avg decode tok/s: %.1f\n",
                    session_metrics.total_generated_tokens /
                    (session_metrics.total_decode_ms / 1000.0));
        std::printf("  p50 decode latency: %.1fms\n", session_metrics.percentile(50));
        std::printf("  p90 decode latency: %.1fms\n", session_metrics.percentile(90));
        std::printf("  p99 decode latency: %.1fms\n", session_metrics.percentile(99));
        std::printf("\n");
        std::fflush(stdout);
    }

    return 0;
}
