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
// Reuses:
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
#include "kv_cache.hpp"
#include "llm_common.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "include/stb_image.h"

using vkop::VulkanInstance;
using vkop::VulkanDevice;
using vkop::VulkanCommandBuffer;
using vkop::core::ITensor;
using vkop::core::Runtime;
using vkop::core::as_tensor;
using vkop::core::ElemKind;
using vkop::core::elem_name;
using vkop::export_::Conversation;
using vkop::export_::ImageBlock;
using vkop::export_::KVCache;
using vkop::export_::LinearState;
using vkop::export_::RenderedContext;
using vkop::export_::get_rope_index;
using vkop::export_::preprocess_image_noresize;
using qwen::Tokenizer;
using vkop::llm::ModelArch;
using vkop::llm::causal_bias;
using vkop::llm::component_timer_on;
using vkop::llm::embed_lookup;
using vkop::llm::fill_fp16_input;
using vkop::llm::fill_i64_input;
using vkop::llm::fp16_to_f32;
using vkop::llm::half_to_f32;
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

// Fill the ring-head input ([1] int32, host-authoritative — the Attention op
// reads it through has_cpu_data(), so there is nothing to upload).
void fill_i32_input(const std::shared_ptr<Runtime>& rt,
                    const std::string& name, int value) {
    auto t = rt->GetInput(name);
    if (!t) return;
    if (t->getShape() != std::vector<int>{1}) rt->ResizeInput(name, {1u});
    auto tg = as_tensor<int>(rt->GetInput(name));
    if (tg->num_elements() > 0) tg->fillToCPU(&value);
}

// Argmax over the last-position logits: logits is (1, q, vocab) fp16, take
// [0, q-1, *]. Returns the vocab index of the max.
// embed_vocab 是 embed_tokens.bin 的行数：logits 最后一维正常时它和 shape.back()
// 相等（同一张表），只在 shape 记不住时用作兜底，所以不能写死某个模型的词表大小。
int argmax_last_token(const std::shared_ptr<Runtime>& rt,
                      const std::shared_ptr<vkop::VulkanCommandPool>& cmdpool,
                      int embed_vocab) {
    auto logits = rt->GetOutput("logits");
    if (!logits) throw std::runtime_error("no 'logits' output");
    auto lg = as_tensor<uint16_t>(logits);
    // GPU 路径：post-op TopK 的 indices 输出（本轮 Run 末尾已算好，Q 行各
    // 一个 top-1 索引），读回取最后一行。indexs ≤ q*4B，prefill 也不过 ~100B。
    if (auto idx_out = rt->GetOutput("post_TopK1")) {
        auto tg0 = std::chrono::steady_clock::now();
        auto ti = as_tensor<int>(idx_out);
        ti->copyToCPU(cmdpool);
        int best = ti->at(static_cast<int>(ti->num_elements()) - 1);
        if (component_timer_on())
            std::printf("[p1t] argmax_gpu %.3fms\n",
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tg0).count());
        return best;
    }
    auto tc0 = std::chrono::steady_clock::now();
    lg->copyToCPU(cmdpool);
    const uint16_t* p = reinterpret_cast<const uint16_t*>(lg->data().data());
    // logits shape (1, q, vocab): the converter records it; num_elements =
    // q*vocab. We want the last q row → offset (q-1)*vocab. Derive vocab from
    // the tensor shape (last dim).
    auto shape = lg->getShape();
    int vocab = shape.back();
    int q = shape.size() >= 2 ? shape[shape.size() - 2] : 1;
    int total = lg->num_elements();
    // Defensive: if shape is unreliable, assume total = q*vocab and vocab from
    // the known Qwen3-VL size.
    if (vocab <= 0 || q <= 0) {
        vocab = embed_vocab;
        q = total / vocab;
    }
    const uint16_t* row = p + (q - 1) * vocab;
    // fp16 unless the artifact left `logits` bf16 (--act bf16 keeps it fp16).
    const ElemKind lk = lg->elem_kind();
    int best = 0;
    float bestv = -1e30f;
    for (int i = 0; i < vocab; ++i) {
        float v = half_to_f32(row[i], lk);
        if (v > bestv) { bestv = v; best = i; }
    }
    if (component_timer_on())
        std::printf("[p1t] argmax_cpu %.3fms\n",
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tc0).count());
    if (const char* dbg = std::getenv("VKOP_CHATDBG"); dbg && dbg[0] == '1') {
        // top5 for sanity vs ORT.
        std::vector<std::pair<float,int>> tp;
        tp.reserve(vocab);
        for (int i = 0; i < vocab; ++i) tp.push_back({half_to_f32(row[i], lk), i});
        std::partial_sort(tp.begin(), tp.begin()+5, tp.end(),
                          [](auto&a,auto&b){return a.first>b.first;});
        std::printf("  [logits] q=%d vocab=%d top5: ", q, vocab);
        for (int i = 0; i < 5; ++i) std::printf("[%d %.3g] ", tp[i].second, tp[i].first);
        std::printf("\n");
    }
    return best;
}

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
            "[--kv-kind {auto,fp16,bf16,fp8e4m3,fp8e5m2,int4,nf4}]\n",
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
                "[--max-kv N] [--kv-kind {auto,fp16,bf16,fp8e4m3,fp8e5m2,int4,nf4}] "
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

    Logger::getInstance().setLevel(LOG_INFO);
    const auto& phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (phydevs.empty()) { std::printf("no vulkan device\n"); return -1; }
    unsigned device_index = 0;
    if (const char* s = std::getenv("VKOP_DEVICE")) { device_index = (unsigned)atoi(s); }
    if (device_index >= phydevs.size()) {
        std::fprintf(stderr, "VKOP_DEVICE=%u out of range (0..%zu)\n",
                     device_index, phydevs.size() - 1);
        return -1;
    }
    auto dev = std::make_shared<VulkanDevice>(phydevs[device_index]);
    if (dev->getDeviceName().find("llvmpipe") != std::string::npos) {
        std::printf("no valid vulkan device\n"); return -1;
    }
    std::printf("GPU: %s\n", dev->getDeviceName().c_str());
    auto cmdpool = std::make_shared<vkop::VulkanCommandPool>(dev);

    // Tokenizer.
    Tokenizer tok;
    tok.load(tok_path);
    std::printf("[tok] loaded %s\n", tok_path.c_str());

    // Runtime + model. LoadModel 必须在 load_embed_table 之前 —— embed_tokens.bin
    // 的 hidden 必须匹配模型的 HIDDEN（runtime inputs_embeds 的最后一维）。
    // 先 LoadModel → 推断架构参数 → 再 load embed_table。
    auto rt = std::make_shared<Runtime>(cmdpool, model_path, /*precision=*/1);
    rt->set_backend_buffer(true);
    std::printf("=== LoadModel ===\n");
    rt->LoadModel();
    // GPU argmax：图末尾注册 TopK 后处理（VKOP_GPU_ARGMAX=0 跳过）。贪心 k=1；
    // 采样时 k=64，让 Sampler::pick_topk 多数步只读回候选而不是整行词表。
    const bool sampling = sp.temperature > 0.0f || sp.repetition_penalty != 1.0f;
    const int topk_k = vkop::llm::register_gpu_topk(
        rt, "perf", sampling ? vkop::llm::kDefaultSampleTopK : 1);
    vkop::llm::Sampler sampler(seed);
    if (sampling)
        std::printf("[sample] temp=%.2f top_k=%d top_p=%.2f rep_pen=%.2f seed=%llu\n",
                    sp.temperature, sp.top_k, sp.top_p, sp.repetition_penalty,
                    static_cast<unsigned long long>(seed));
    std::printf("=== LoadModel done ===\n");

    // 从 runtime inputs 动态推断架构参数（纯文本 vs 多模态 自动识别）。
    ModelArch arch = vkop::llm::infer_arch(rt, "arch");
    std::printf("[arch] hidden=%d nlayers=%d nkv=%d hd=%d "
                "position_ids=%dD %s %s\n",
                arch.hidden, arch.nlayers, arch.nkv, arch.hd,
                arch.position_ids_dims,
                arch.has_deepstack ? "has_deepstack" : "no_deepstack",
                arch.has_image_pad_mask ? "has_image_pad_mask" : "no_image_pad_mask");

    // --kv-kind：覆盖 KVCache 的元素宽度。默认 auto = 跟随模型的
    // past_key_values_0（见 infer_model_arch）。cache 宽度必须与图的 cache
    // 张量一致 —— 不一致时 vkop 会静默误读，所以这里硬警告。
    if (kv_kind_opt != "auto") {
        const ElemKind pk0_kind = rt->GetInput(arch.kv_in(0))->elem_kind();
        static const std::pair<const char*, ElemKind> kKinds[] = {
            {"fp16", ElemKind::kFloat16},
            {"bf16", ElemKind::kBFloat16},
            {"fp8e4m3", ElemKind::kFloat8E4M3FN},
            {"fp8e5m2", ElemKind::kFloat8E5M2},
            {"int4", ElemKind::kInt4},
            {"nf4", ElemKind::kNF4},
        };
        bool ok = false;
        for (const auto& k : kKinds) {
            if (kv_kind_opt == k.first) { arch.cache_kind = k.second; ok = true; break; }
        }
        if (!ok) {
            std::fprintf(stderr, "[error] --kv-kind %s 未知（auto/fp16/bf16/fp8e4m3/"
                         "fp8e5m2/int4/nf4）\n", kv_kind_opt.c_str());
            return 1;
        }
        if (arch.cache_kind != pk0_kind) {
            std::fprintf(stderr,
                "[warn] --kv-kind %s 覆盖了模型的 cache dtype %s —— 两者不一致会"
                "误读 KV 缓冲，除非模型文件确实按该 dtype 导出\n",
                kv_kind_opt.c_str(), elem_name(pk0_kind));
        }
    }
    std::printf("[arch] kv cache dtype = %s\n", elem_name(arch.cache_kind));

    // Embedding table: vocab inferred from file size，按 arch.hidden 推断。
    auto [embed_table, vocab] = vkop::llm::load_embed_table(embed_path, arch.hidden, "embed");
    std::printf("[embed] loaded %s  vocab=%d  hidden=%d  (~%.0fMB, %zu rows)\n",
                embed_path.c_str(), vocab, arch.hidden,
                static_cast<double>(vocab) * arch.hidden * 2 / 1e6,
                embed_table.size() / arch.hidden);

    // Visual features (multimodal only): one --image arg per image, all
    // encoded once up-front (the same images apply to the whole session).
    // HF concatenates per-image features in prompt order into the single
    // (total_img_tokens, hidden) deepstack/image_features input, so do that
    // here too and keep only the flat buffers + the per-image token counts.
    bool have_visual = false;
    std::vector<VisualFeatures> vfs;
    std::vector<uint16_t> img_feat_cat;          // (total_img, hidden)
    std::vector<uint16_t> ds_cat[3];             // each (total_img, hidden)
    std::vector<int> feat_row0;                  // 每张图在拼接特征里的首行
    int total_img = 0;
    if (multimodal) {
        if (!arch.has_deepstack || !arch.has_image_pad_mask) {
            std::fprintf(stderr,
                "[warn] --image/--visual 提供了，但模型没有 deepstack_embeds / "
                "image_pad_mask 输入 —— 纯文本模型不支持多模态输入，忽略 image\n");
        } else {
            VisualEngine venc(cmdpool, visual_path);
            for (const auto& p : image_paths) {
                auto vf = venc.run(p);
                feat_row0.push_back(total_img);
                img_feat_cat.insert(img_feat_cat.end(), vf.image_features.begin(),
                                    vf.image_features.end());
                for (int d = 0; d < 3; ++d)
                    ds_cat[d].insert(ds_cat[d].end(), vf.deepstack[d].begin(),
                                     vf.deepstack[d].end());
                total_img += vf.n_img;
                vfs.push_back(std::move(vf));
            }
            have_visual = true;
            std::printf("[visual] %zu images, total_img=%d tokens, "
                        "image_features=%zu elems\n",
                        image_paths.size(), total_img, img_feat_cat.size());
        }
    }

    // KV cache：每层 past/present 的 buffer 一次开好（max_kv 上界），之后每轮
    // 只做逻辑 resize + present→past 回填。生命周期见 kv_cache.hpp。
    // --max-kv 可调：它同时是滑窗环的表观容量 W（见 Attention 的 ring）。
    KVCache kv(rt, cmdpool, arch.nlayers, arch.nkv, arch.hd, max_kv,
               arch.cache_kind, arch.kv_layers);
    // 混合解码器（Qwen3.5）的 linear-attention 层不走 KV，而是每层一对定长 fp32
    // 状态（conv_state_<L> / recurrent_state_<L>）。每次 Run 读进旧状态、写出新
    // 状态，advance() 把输出拷回输入。状态只能往前推、不能回退到任意位置 ——
    // 所以前缀复用只在新 prompt 完整覆盖上一轮全部序列时成立（见下面 P 的处理）。
    LinearState lin(rt, cmdpool);
    // Per-q graph segment length, measured (llm_common.hpp SegmentTuner).
    vkop::llm::SegmentTuner seg_tuner;
    if (lin.present()) {
        if (rt->GetInput("kv_ring_head") != nullptr)
            throw std::runtime_error("linear-attention state + KV ring is unsupported");
        lin.reset();
        std::printf("[state] %zu linear-attention state pairs\n", lin.pair_count());
    }

    // ---- 滑窗环（graph 侧带 kv_ring_head 时启用，见 ops/Attention.hpp）----
    // KV 变成 W 行的一个环：逻辑行 j 落在物理槽 (kv_head + j) % W，覆盖的绝对
    // 位置是 [kv_base, kv_base + kv_resident)。三条会话级不变量：
    //   · kv_resident + S <= W —— 本轮 Run **之前**必须成立，否则新行会写进
    //     本轮查询还要读的最旧几行（kernel 是原地写）。这由窗口起点在
    //     prefill 之前就定死来保证（见下面的 ring 分支）：S = L - kv_base 且
    //     kv_base >= L - W，所以 S <= W 恒成立；
    //   · 图的 kv_past 是 kv_resident（cache 的行数），而 position_ids 用的是
    //     绝对位置 kv_base + kv_resident —— 两者在 base 移动后就分岔了；
    //   · 丢行只动 kv_head/kv_base，一个字都不搬，这正是精力在 ring 上而不是
    //     在 shape 推断上的原因。
    const bool ring = rt->GetInput("kv_ring_head") != nullptr;
    const int W = max_kv;
    int kv_resident = 0;   // KV 里现在有几行
    int kv_head = 0;       // 逻辑行 0 所在的物理槽
    int kv_base = 0;       // 逻辑行 0 的绝对位置
    if (ring) {
        std::printf("[ctx] KV 滑窗环 W=%d 行：序列可以无限长，最旧的行让位\n", W);
    } else if (max_kv < 8192) {
        std::printf("[ctx] KV 上限 %d 行（图不支持滑窗环：序列不得超出）\n", max_kv);
    }

    // 会话上下文：图片块先登记（视觉塔已跑完），每轮的 user/assistant turn 累积
    // 在 Conversation 里，每轮整段重新 prefill。预算 = KV 上界减去本轮最多要生成
    // 的 token 数，超预算整对（user+assistant）丢最旧的；VKOP_MAX_CTX 可覆盖。
    Conversation conv(tok);
    for (const auto& vf : vfs) {
        conv.addBlock({vf.n_img, vf.grid_t, vf.grid_h, vf.grid_w});
    }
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

    // Per-round reusable zero buffers (deepstack + decode attention_bias +
    // image_pad_mask). deepstack_embeds_{0,1,2}: (1, hidden) fp16 zeros.
    vkop::llm::DecodeInputs dec_in(rt, dev, cmdpool, arch);
    const std::vector<uint16_t> &ds_zero = dec_in.ds_zero();
    const std::vector<uint32_t> &ds_shape = dec_in.ds_shape();

    // Profiling state (opt-in via VKOP_PROFILE=1).
    const char* prof_env = std::getenv("VKOP_PROFILE");
    const bool profile_mode = prof_env != nullptr && prof_env[0] == '1';
    PerfMetrics session_metrics;

    // ---- 跨轮 KV 前缀复用 ----
    // 上一轮结束时 KV 里装的是哪一段序列（token 级）。下一轮的 render() 只要以
    // 它为前缀，就能从 kv_len=P 接着 prefill，只算新增的那几个 token —— 多轮
    // 对话里省掉的是「把整段历史重新 encode + 重新过一遍 attention」。
    //
    // 为什么数值上成立：解码器自回归，位置 i 的 K/V 只由 ≤i 的 token 决定，
    // 后面再接什么都不影响它（attention 的 mask 决定读出什么，不影响写进去的
    // K/V）。Conversation::addAssistantTurn 特意把「生成停在停止符」那轮的收尾
    // 补齐，就是为了让下一轮序列是上一轮的合法扩展；否则前缀对不上，这里会
    // 直接放弃复用。
    struct KvCoverage {
        std::vector<uint32_t> ids;    // 模型实际吃进去过的 token（prefill 的
                                      // ids + decode 每步喂进去的那个）
        std::vector<int32_t> mm_types;
        std::vector<RenderedContext::Span> spans;
    };
    KvCoverage covered;
    // 默认开（前提检查不通过就自动退回整段 prefill，只会慢不会错）；
    // VKOP_NO_KV_REUSE=1 强制整段，用来 A/B 出「复用是否逐位相同」。
    const char* no_reuse_env = std::getenv("VKOP_NO_KV_REUSE");
    const bool kv_reuse = !(no_reuse_env != nullptr && no_reuse_env[0] == '1');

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
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        // Phase boundary decode→prefill: previous prompt's decode left
        // STABLE shape caches (Reshape/Range/Slice/Expand/Cast/...) keyed to
        // its q_len=1/past_len shapes. A new prompt has a different L, so
        // blind reuse would corrupt the graph — reset every op's cache, and
        // do it BEFORE any input is filled (ResizeInput+fillToCPU).
        rt->invalidate_replay();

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
        const int img_count = rctx.image_tokens();
        std::printf("[prompt] %zu tokens, %zu image span(s) (history %d turns)\n",
                    ids.size(), rctx.spans.size(), static_cast<int>(conv.size()));
        std::fflush(stdout);
        if (const char* dbg = std::getenv("VKOP_CHATDBG"); dbg && dbg[0] == '1') {
            // 与 HF/ORT 逐 token 对齐时用
            std::printf("  [ids]");
            for (uint32_t id : ids) std::printf(" %u", id);
            std::printf("\n");
        }
        // 环模式下序列可以无限长：超出的部分丢最旧的若干行（见 kv_base）。
        // 无环时仍是硬上界 —— buffer 装不下就是装不下。
        if (!ring && static_cast<int>(ids.size()) + max_new > max_kv) {
            std::fprintf(stderr,
                "[error] 序列 %zu tokens + 最多生成 %d 超出 KV 上限 %d —— "
                "调大 --max-kv / 调小 max_new, 或设 VKOP_MAX_CTX\n",
                ids.size(), max_new, max_kv);
            break;
        }

        // ---- Prefill (q_len = L, kv_len = 0) ----
        int L = static_cast<int>(ids.size());
        std::printf("[prefill] L=%d building inputs...\n", L); std::fflush(stdout);

        // ---- 本轮从哪接着算 ----
        // 两个「前缀长度」在这一轮里是不同的东西，环模式下尤其要分开：
        //   P     —— 图里 kv_past 的值，也就是从 cache 读几行 = kv_resident；
        //   P_abs —— 新算的那几个 token 的**绝对**位置起点 = kv_base + P。
        // 无环时 base 恒为 0，两者相等，代码路径与从前逐位一致。
        //
        // 复用的是 ids 与「上一轮 KV 装的那段序列」的公共前缀（环模式仍要求
        // 窗口内整段对上），且前缀里的 mm 类型与图像 span 逐位一致 —— 占位
        // token 相同但配错图，K/V 就是错的，而这种错不会自己暴露。
        int P = 0, P_abs = 0;
        if (ring) {
            // 环：先把窗口推到本轮结束时的位置。本轮算完 KV 只留最后 ≤W 行，
            // 所以比窗口更旧的 token 既不在环里、也不会被任何一个查询看到 ——
            // **根本不必算**。窗口起点 nb = max(kv_base, L-W) 因此必须在算之前
            // 就定下来，而不是让每块按「装不下就丢最旧的」临时丢（那样某几行会
            // 带着已经被丢掉的 token 的上下文，结果就随块长变了）。
            //
            // 起点可以越过 KV 里已经算过的那一段（那时那些行作废，resident 归
            // 零、从头的槽位重写）。「只能丢已经写进 KV 的行」约束的是**槽位
            // 复用**，不是起点：起跳只是让被跳过的 token 不进 KV，没有槽位冲突。
            // 整张图要么留要么整个丢 —— 从图片 span 中间起跳的话，后缀里那几个
            // 占位 token 的 MRoPE 位置就没法从「纯文本序列」重新推出来。
            int nb = std::max(kv_base, L - W);
            for (const auto& sp : rctx.spans) {
                if (sp.start < nb && nb < sp.start + sp.count) nb = sp.start + sp.count;
            }
            if (nb > kv_base + kv_resident) {
                // 起点跨过了 KV 的末尾：中间那些 token 本轮不参与（它们在窗口
                // 之外，没有算好的行可以复用），旧行一并作废。
                kv_resident = 0;
                kv_head = 0;
            } else {
                // 起点落在已有行里：把它们让出去，一个字都不搬。
                const int drop = nb - kv_base;
                kv_head = (kv_head + drop) % W;
                kv_resident -= drop;
            }
            kv_base = nb;
            // KV 里那 kv_resident 行必须逐位就是 ids[kv_base ...) —— 序列只增
            // 不减，但 assistant 轮在模板里会被补收尾串，所以还是要核对一遍。
            bool ok = kv_reuse && kv_resident > 0 &&
                      kv_resident <= L - kv_base &&
                      covered.ids.size() >= static_cast<size_t>(kv_base + kv_resident) &&
                      covered.mm_types.size() >=
                          static_cast<size_t>(kv_base + kv_resident);
            for (int i = 0; ok && i < kv_resident; ++i) {
                ok = covered.ids[kv_base + i] == ids[kv_base + i] &&
                     covered.mm_types[kv_base + i] == rctx.mm_types[kv_base + i];
            }
            size_t j = 0;
            for (const auto& s : covered.spans) {
                if (!ok) break;
                if (j >= rctx.spans.size()) { ok = false; break; }
                if (s.start + s.count <= kv_base) { ++j; continue; }  // 已丢
                if (s.start >= kv_base + kv_resident) break;          // 窗口之后
                ok = rctx.spans[j].start == s.start &&
                     rctx.spans[j].count == s.count &&
                     rctx.spans[j].block == s.block;
                ++j;
            }
            for (; ok && j < rctx.spans.size(); ++j) {
                ok = rctx.spans[j].start >= kv_base + kv_resident;
            }
            if (ok) {
                P = kv_resident;
            } else {
                if (kv_resident > 0) {
                    std::printf("[prefill] 环内前缀对不上（KV 覆盖 %d..%d）"
                                " — 整段重算\n", kv_base, kv_base + kv_resident);
                }
                // 只作废行，不动 base：base 就是窗口起点，重算的是 [base, L)。
                kv_resident = 0;
                P = 0;
            }
            // 本轮要算的绝对区间是 [kv_base + kv_resident, L)：复用成功就接着
            // 已有行往下算，否则从窗口起点整段重算。窗口起点 ≥ L-W，所以
            // S = L - P_abs <= W —— 环里的 prefill 永远装得下。
            P_abs = kv_base + kv_resident;
        } else if (kv_reuse && !covered.ids.empty()) {
            // 无环：最长公共前缀（与 llm_serve 同一个函数）。比「上一轮整段
            // 都是前缀」更宽：历史被 trimToBudget 丢了旧轮、或模板把旧的
            // assistant 轮渲染得不一样时，分岔点之前的行照样能用；分岔点之后
            // 的旧行由本轮 prefill 覆盖（attention 不读 past_len 之后的行）。
            // span 不能被切开，前缀里的每个 span 两边必须是同一张图。
            P = vkop::llm::reusable_prefix(covered.ids, ids, &covered.mm_types,
                                           &rctx.mm_types, &covered.spans,
                                           &rctx.spans);
        }
        // 线性状态里已经折进了上一轮的整段序列：只有 P 覆盖到那一整段时它才
        // 等于「前 P 个 token 之后的状态」，否则只能从零整段重算。
        if (lin.present() && P > 0 &&
            static_cast<size_t>(P) < covered.ids.size()) {
            std::printf("[prefill] prefix %d < previous coverage %zu: linear "
                        "state cannot rewind — full prefill\n", P,
                        covered.ids.size());
            P = 0;
        }
        if (!ring) P_abs = P;
        const int S = L - P_abs;
        // 本轮 decode 实际喂进去的 token（prefill 的 ids 之外的部分）—— 和
        // past_len 一起长，本轮结束后就是 KV 覆盖的完整序列。
        std::vector<uint32_t> consumed_gen;
        consumed_gen.reserve(static_cast<size_t>(max_new));
        if (P > 0) {
            std::printf("[prefill] reusing %d kv positions (base=%d, abs=%d), "
                        "%d to compute (previous kv covered %zu)\n", P, kv_base,
                        P_abs, S, covered.ids.size());
        } else if (kv_reuse && !covered.ids.empty()) {
            std::printf("[prefill] no reusable prefix (previous kv covered %zu "
                        "tokens) — full prefill\n", covered.ids.size());
        }
        // mm_token_type_ids (1, L): 0=text, 1=image. attention_mask all 1.
        // 序列里图片位置的判定由 Conversation/render_raw 一起算好了。
        const std::vector<int32_t>& mtt = rctx.mm_types;
        std::vector<int8_t> amask(L, 1);

        // ---- 分块 prefill ----
        // 窗口起点在上面就定死了，所以 P + S <= W 恒成立，这个 loop 默认只跑
        // 一次；VKOP_PREFILL_CHUNK 把它压小用来 A/B（同一条序列、同一个窗口、
        // 不同块边界必须得到同一个结果 —— 这是「窗口只由 W 决定」的直接检验），
        // 也用来给 lm_head 的 logits buffer 封顶。每块的丢行因此恒为 0，留着
        // 只是兜底。
        // 无环时同样分块（默认块长同 llm_serve）：图的 logits 输出是
        // (1, q, vocab)，一次吃下整段长 prompt 就是 q*vocab*2 字节。
        bool chunked = ring ? P + S > W : S > vkop::llm::kDefaultPrefillChunk;
        int C_max = ring ? std::max(1, W / 2) : vkop::llm::kDefaultPrefillChunk;
        // 调试用：把块长压小并强制分块（W 不变，所以一块行都不会丢）。这样
        // 「分块 vs 单块」能在同一条序列上直接对比 —— 没有窗口损失时两者应当
        // 只差一个 softmax 归约顺序。
        if (const char* e = std::getenv("VKOP_PREFILL_CHUNK")) {
            const int v = std::atoi(e);
            if (v > 0) {
                C_max = v;
                chunked = S > C_max;
            }
        }
        const int n_chunks = chunked ? (S + C_max - 1) / C_max : 1;
        if (chunked) {
            if (ring)
                std::printf("[prefill] 分块 prefill：本轮 %d 个 token，每块 ≤%d，"
                            "共 %d 块（窗口 %d 行，起点 base=%d）\n",
                            S, C_max, n_chunks, W, kv_base);
            else
                std::printf("[prefill] 分块 prefill：本轮 %d 个 token，每块 ≤%d，"
                            "共 %d 块\n", S, C_max, n_chunks);
            std::fflush(stdout);
        }
        double ms = 0, prefill_chunk_ms = 0;
        int64_t rope_delta = 0;   // 每块都算（同值），decode 循环还要用
        for (int blk = 0; blk < n_chunks; ++blk) {
        // 本块的绝对起点 A、长度 C，以及本块能从 cache 读到几行 Pc。
        const int A = chunked ? P_abs + blk * C_max : P_abs;
        const int C = chunked ? std::min(C_max, P_abs + S - A) : S;
        if (chunked && ring) {
            // 丢的只能是已经写进 KV 的最旧那些行。kv_resident + C <= W 是
            // Attention 侧的硬约束：新的 C 行要写进还空着的槽。
            const int drop = std::max(0, kv_resident + C - W);
            kv_head = (kv_head + drop) % W;
            kv_resident -= drop;
            kv_base += drop;
        }
        // 无环分块时 base 恒为 0，cache 里的行数就是本块的绝对起点 A。
        const int Pc = chunked ? (ring ? kv_resident : A) : P;

        // inputs_embeds (1, C, hidden): embed this chunk's tokens, then scatter
        // the visual image_features rows into the image-pad positions (多模态).
        // 取的是 [A, A+C) 与 span 的**交集** —— 图比窗口还大时块边界必然切在
        // 图中间，那时从该图第 i = j - sp.start 行取起。
        const std::vector<uint32_t> chunk_ids(ids.begin() + A, ids.begin() + A + C);
        auto emb = embed_lookup(embed_table, chunk_ids, vocab, arch.hidden);
        std::vector<uint16_t> ds_turn;   // (img_in_chunk, hidden)
        int img_in_chunk = 0;
        for (const auto& sp : rctx.spans) {
            img_in_chunk += std::max(0, std::min(sp.start + sp.count, A + C) -
                                            std::max(sp.start, A));
        }
        if (have_visual && img_in_chunk > 0) {
            ds_turn.assign(static_cast<size_t>(img_in_chunk) * arch.hidden, 0);
            int feat_row = 0;   // running row index into emb / ds_turn
            for (const auto& sp : rctx.spans) {
                const int lo = std::max(sp.start, A);
                const int hi = std::min(sp.start + sp.count, A + C);
                if (hi <= lo) continue;
                const int row0 = feat_row0[sp.block];
                for (int j = lo; j < hi; ++j, ++feat_row) {
                    const int i = j - sp.start;   // 该图内的第几行
                    std::memcpy(&emb[static_cast<size_t>(j - A) * arch.hidden],
                                &img_feat_cat[static_cast<size_t>(row0 + i) * arch.hidden],
                                arch.hidden * sizeof(uint16_t));
                    for (int d = 0; d < 3; ++d)
                        std::memcpy(&ds_turn[static_cast<size_t>(feat_row) * arch.hidden],
                                    &ds_cat[d][static_cast<size_t>(row0 + i) * arch.hidden],
                                    arch.hidden * sizeof(uint16_t));
                }
            }
        }
        fill_fp16_input(rt, "inputs_embeds", {1u, static_cast<uint32_t>(C),
                      static_cast<uint32_t>(arch.hidden)}, emb.data());
        std::printf("  inputs_embeds ok\n"); std::fflush(stdout);

        // position_ids: 纯文本 2D (1, S) 或 多模态 3D (3, 1, S) MRoPE.
        // 纯文本用 arange；多模态走 get_rope_index 拿 rope_delta（decode 时用）。
        // 位置是绝对位置，所以复用前缀时两种形式都要带上 P 的偏移 —— 3D 更是
        // 必须在**整段** ids 上算一次（MRoPE 的位置是顺着序列走出来的），再切
        // 尾部 S 个，才能保证前缀那几行的位置和上一轮算出的一模一样。
        rope_delta = 0;
        if (arch.position_ids_dims == 3) {
            // 本轮实际用到的图（按出现顺序）的 grid_thw，从 ImageBlock 现取。
            std::vector<int> span_grid;
            for (const auto& sp : rctx.spans) {
                const ImageBlock& blk = conv.blocks()[sp.block];
                span_grid.insert(span_grid.end(),
                                 {blk.grid_t, blk.grid_h, blk.grid_w});
            }
            auto ri = get_rope_index(reinterpret_cast<const int64_t*>(ids.data()),
                                     mtt.data(), amask.data(),
                                     have_visual && img_count > 0
                                         ? span_grid.data() : nullptr,
                                     have_visual && img_count > 0
                                         ? static_cast<int>(rctx.spans.size()) : 0,
                                     /*B=*/1, L);
            std::vector<int64_t> pos3(static_cast<size_t>(3) * C);
            for (int c = 0; c < 3; ++c) {
                for (int i = 0; i < C; ++i) {
                    pos3[static_cast<size_t>(c) * C + i] =
                        ri.pos_ids[static_cast<size_t>(c) * L + A + i];
                }
            }
            fill_i64_input(rt, "position_ids", {3u, 1u, static_cast<uint32_t>(C)},
                           pos3.data());
            rope_delta = ri.rope_delta[0];
        } else {
            // 2D 标准 RoPE: (1, S) = arange(P_abs, P_abs+S)。无 rope_delta。
            // 环模式下 P_abs = kv_base + kv_resident，位置仍是绝对位置 ——
            // RoPE 只吃 position_ids，图自己的 kv_past 只是「读几行 cache」。
            std::vector<int64_t> pos(static_cast<size_t>(C));
            for (int i = 0; i < C; ++i) pos[i] = A + i;
            fill_i64_input(rt, "position_ids", {1u, static_cast<uint32_t>(C)},
                           pos.data());
        }
        std::printf("  position_ids ok (%dD, rope_delta=%lld)\n",
                    arch.position_ids_dims, (long long)rope_delta); std::fflush(stdout);

        // attention_bias (1, 1, C, Pc+C) causal: 查询 i 在本块的坐标系里看的是
        // [0, Pc+i]（Pc = cache 的行数）。causal_bias 的 threshold 就是按 kv-q
        // 算的，分块后每块都是同一个式子。绝对位置只通过 position_ids 进 RoPE。
        {
            auto ab = causal_bias(C, Pc + C);
            fill_fp16_input(rt, "attention_bias", {1u, 1u, static_cast<uint32_t>(C),
                          static_cast<uint32_t>(Pc + C)}, ab.data());
        }
        std::printf("  attention_bias ok\n"); std::fflush(stdout);
        // MTP head (if the graph has one): row j's next token is the prompt's
        // own; the last prompt row takes its argmax (the first new token).
        {
            std::vector<int64_t> nx(static_cast<size_t>(C));
            for (int i = 0; i < C; ++i)
                nx[i] = (A + i + 1 < L) ? static_cast<int64_t>(ids[A + i + 1])
                                        : -1;
            vkop::llm::fill_mtp_ids(rt, cmdpool, nx);
        }

        // deepstack_embeds_{0,1,2}: 仅多模态模型有此输入。多图时 HF 把每张
        // 图的 deepstack 按 prompt 顺序拼成 (total_img, hidden) 一个输入。
        if (arch.has_deepstack) {
            if (have_visual && img_in_chunk > 0) {
                for (int d = 0; d < 3; ++d)
                    fill_fp16_input(rt, "deepstack_embeds_" + std::to_string(d),
                                    {static_cast<uint32_t>(img_in_chunk),
                                     static_cast<uint32_t>(arch.hidden)},
                                    ds_turn.data());
            } else {
                for (int d = 0; d < 3; ++d)
                    fill_fp16_input(rt, "deepstack_embeds_" + std::to_string(d),
                                    ds_shape, ds_zero.data());
            }
            std::printf("  deepstack ok\n"); std::fflush(stdout);
        }

        // image_pad_mask (1, S): 仅多模态模型有此输入。
        if (arch.has_image_pad_mask) {
            std::vector<int8_t> mask(C, 0);
            for (int i = 0; i < C; ++i)
                mask[i] = mtt[A + i] ? 1 : 0;
            rt->ResizeInput("image_pad_mask", {1u, static_cast<uint32_t>(C)});
            auto t = rt->GetInput("image_pad_mask");
            auto tg = as_tensor<int8_t>(t);
            if (tg->num_elements() > 0) tg->fillToCPU(mask.data());
            std::printf("  image_pad_mask ok\n"); std::fflush(stdout);
        }

        // past：复用前缀只是把逻辑 kv_len 设成 Pc（buffer 里那 Pc 行是上一轮/
        // 上一块写下的，一个字都不动），只有本轮的**第一块**在整段重算时才需要
        // 归零 + 重新上传。环模式下 Pc 是窗口内的行数，`present==past` 那块
        // buffer 里的行本来就是按时间排的，所以只靠 kv_ring_head 给槽位偏移。
        if (Pc > 0) {
            kv.resume_from(Pc);
        } else if (blk == 0) {
            kv.reset_for_prefill();
            kv.upload();
            if (lin.present()) lin.reset();
        } else {
            kv.resume_from(0);   // 窗口丢空了：buffer 内容无所谓，读 0 行
        }
        // 环头必须在 Run() 之前写进去：它和 kv_len 一样是本轮的调度输入，变了就
        // 得让 replay 失效（PushConstant 的指纹会自己做到）。
        if (ring) fill_i32_input(rt, "kv_ring_head", kv_head);
        std::printf("  past_kv resize ok (kv_len=%d, head=%d)\n", Pc,
                    ring ? kv_head : 0); std::fflush(stdout);

        // Upload all inputs (跳过模型没有的 deepstack / image_pad_mask).
        upload_input(cmdpool, rt->GetInput("inputs_embeds"));
        upload_input(cmdpool, rt->GetInput("position_ids"));
        upload_input(cmdpool, rt->GetInput("attention_bias"));
        if (arch.has_deepstack) {
            for (int d = 0; d < 3; ++d)
                upload_input(cmdpool, rt->GetInput("deepstack_embeds_" + std::to_string(d)));
        }
        if (arch.has_image_pad_mask)
            upload_input(cmdpool, rt->GetInput("image_pad_mask"));
        std::printf("  upload ok, calling Run()...\n"); std::fflush(stdout);

        auto t_prefill_start = std::chrono::steady_clock::now();
        rt->set_graph_segment(0);   // prefill keeps the runtime default
        double run_ms = rt->Run();
        auto t_prefill_end = std::chrono::steady_clock::now();
        ms += run_ms;
        if (profile_mode) {
            prefill_chunk_ms += std::chrono::duration<double, std::milli>(
                t_prefill_end - t_prefill_start).count();
            session_metrics.prefill_tokens = L;
        }
        std::printf("  Run done %.1fms\n", run_ms); std::fflush(stdout);
        // Prefill (q_len=C) and decode (q_len=1) have entirely different
        // shapes; the replay cache from prefill must not bleed into decode —
        // and a following chunk of another length must not reuse it either.
        rt->invalidate_replay();
        // Wait for GPU compute to finish, but do NOT ReadResult() — that would
        // copyToCPU all 28 present_kv outputs (28 sync points) which we don't
        // need: feedback_kv does device→device, and argmax reads only logits.
        cmdpool->getVulkanDevice()->wait_all_done();
        // GPU 空闲后才能交换：本块读的 buffer 就是下一块要写的。
        if (lin.present()) lin.advance();

        if (chunked) {
            if (ring) kv_resident += C;   // 本块的 C 行已经写进环里
            std::printf("[prefill] 第 %d/%d 块: A=%d C=%d Pc=%d → kv=%d "
                        "(base=%d, head=%d) %.1fms\n",
                        blk + 1, n_chunks, A, C, Pc, ring ? kv_resident : A + C,
                        kv_base, kv_head, run_ms);
            std::fflush(stdout);
        }
        }   // for (blk)
        if (profile_mode) session_metrics.prefill_ms = prefill_chunk_ms;

        // Optional named-intermediate dump (mirrors llm_driver's VKOP_DUMP_TENSORS).
        // "*" dumps every fp16 tensor. Output matches ort_stats.py
        // for line-by-line topological diff.
        if (const char *d = std::getenv("VKOP_DUMP_TENSORS")) {
            std::string s(d);
            std::vector<std::pair<std::string, std::shared_ptr<ITensor>>> items;
            if (s == "*") {
                items = rt->ListTensors();
            } else {
                std::stringstream ss(s);
                std::string nm;
                while (std::getline(ss, nm, ',')) {
                    if (nm.empty()) continue;
                    items.push_back({nm, rt->GetTensor(nm)});
                }
            }
            for (auto &it : items) {
                const std::string &nm = it.first;
                auto &tns = it.second;
                if (!tns) { std::printf("[%s] NOT FOUND\n", nm.c_str()); continue; }
                if (tns->dtype() == typeid(int64_t)) {
                    if (!std::getenv("VKOP_DUMP_INT64") ||
                        std::getenv("VKOP_DUMP_INT64")[0] != '1') continue;
                    auto tg = as_tensor<int64_t>(tns);
                    if (!tg->has_gpu_buffer()) continue;
                    tg->copyToCPU(cmdpool);
                    const int64_t *p = tg->data().data();
                    int ne = tg->num_elements();
                    std::printf("[%s] ne=%d int64=[", nm.c_str(), ne);
                    for (int i = 0; i < 16 && i < ne; ++i) std::printf("%lld,", (long long)p[i]);
                    std::printf("]\n");
                    continue;
                }
                if (tns->dtype() == typeid(float)) {
                    auto tg = as_tensor<float>(tns);
                    if (!tg->has_gpu_buffer()) { std::printf("[%s] no GPU buffer\n", nm.c_str()); continue; }
                    tg->copyToCPU(cmdpool);
                    const float *p = tg->data().data();
                    int ne = tg->num_elements();
                    int nan=0,inf=0,zero=0; float mn=1e30f,mx=-1e30f;
                    for(int i=0;i<ne;++i){float v=p[i];
                        if(std::isnan(v))nan++;else if(std::isinf(v))inf++;
                        if(v==0.f)zero++;
                        if(!std::isnan(v)&&!std::isinf(v)){if(v>mx)mx=v;if(v<mn)mn=v;}}
                    std::printf("[%s] ne=%d nan=%d inf=%d zero=%d min=%.4g max=%.4g first=[",
                                nm.c_str(), ne, nan, inf, zero, mn, mx);
                    for(int i=0;i<16&&i<ne;++i)std::printf("%.4g,",p[i]);
                    std::printf("]\n");
                    if (const char *off_env = std::getenv("VKOP_DUMP_OFF")) {
                        std::string oe(off_env);
                        auto colon = oe.find(':');
                        if (colon != std::string::npos && oe.substr(0,colon)==nm) {
                            int off = std::stoi(oe.substr(colon+1));
                            std::printf("[%s@%d] ", nm.c_str(), off);
                            for(int i=0;i<16&&off+i<ne;++i)std::printf("%.4g,",p[off+i]);
                            std::printf("]\n");
                        }
                    }
                    continue;
                }
                if (tns->dtype() != typeid(uint16_t)) continue;
                auto tg = as_tensor<uint16_t>(tns);
                if (!tg->has_gpu_buffer()) { std::printf("[%s] no GPU buffer\n", nm.c_str()); continue; }
                tg->copyToCPU(cmdpool);
                const uint16_t *p = reinterpret_cast<const uint16_t*>(tg->data().data());
                int ne = tg->num_elements();
                int nan=0,inf=0,zero=0; float mn=1e30f,mx=-1e30f;
                for(int i=0;i<ne;++i){float v=ITensor::fp16_to_fp32(p[i]);
                    if(std::isnan(v))nan++;else if(std::isinf(v))inf++;
                    if(v==0.f)zero++;
                    if(!std::isnan(v)&&!std::isinf(v)){if(v>mx)mx=v;if(v<mn)mn=v;}}
                std::printf("[%s] ne=%d nan=%d inf=%d zero=%d min=%.4g max=%.4g first=[",
                            nm.c_str(), ne, nan, inf, zero, mn, mx);
                for(int i=0;i<16&&i<ne;++i)std::printf("%04x,",p[i]);
                std::printf("]\n");
                // DEBUG: dump 16 elements at a configurable offset (VKOP_DUMP_OFF=name:off)
                if (const char *off_env = std::getenv("VKOP_DUMP_OFF")) {
                    std::string oe(off_env);
                    auto colon = oe.find(':');
                    if (colon != std::string::npos && oe.substr(0,colon)==nm) {
                        int off = std::stoi(oe.substr(colon+1));
                        std::printf("[%s@%d] ", nm.c_str(), off);
                        for(int i=0;i<16&&off+i<ne;++i)std::printf("%.4g,",ITensor::fp16_to_fp32(p[off+i]));
                        std::printf("]\n");
                    }
                }
            }
            std::fflush(stdout);
        }

        // 重复惩罚的历史：本轮生成过的 id（去重，首见顺序，与 llm_serve 同）。
        std::vector<uint32_t> penalised;
        std::vector<uint8_t> seen;
        if (sp.repetition_penalty != 1.0f && vocab > 0)
            seen.assign(static_cast<size_t>(vocab), 0);
        const int vocab_n = vocab;  // C++17：lambda 不能捕获结构化绑定
        auto pick = [&, vocab_n]() {
            const int vocab = vocab_n;
            const int id = sampling
                ? vkop::llm::sample_last_token(rt, cmdpool, vocab, topk_k,
                                               sampler, penalised, sp)
                : argmax_last_token(rt, cmdpool, vocab);
            if (!seen.empty() && id >= 0 && static_cast<size_t>(id) < seen.size() &&
                !seen[id]) {
                seen[id] = 1;
                penalised.push_back(static_cast<uint32_t>(id));
            }
            return id;
        };
        int next_id = pick();
        std::printf("[prefill] %.1fms  → token %d  ", ms, next_id);
        std::vector<uint32_t> out_ids = {static_cast<uint32_t>(next_id)};
        std::printf("%s\n", tok.decode({static_cast<uint32_t>(next_id)}).c_str());
        std::fflush(stdout);

        // Feed KV cache back for decode rounds.
        // 无环：feedback() 报的就是 KV 里现在的行数（== L）。环模式下它是
        // 窗口内的行数：单块时就是 P+S；分块时块循环里已经跟着丢行减过了，
        // 行数**不会**超过 W（那些越界的行在块边界上就被丢掉了）。
        int past_len;
        if (ring) {
            if (!chunked) kv_resident = P + S;
            past_len = kv_resident;
        } else {
            past_len = kv.feedback();   // == L，KV 现在装着整段 prompt
        }
        int dec_base = kv_base;   // 本轮 decode 期间逻辑行 0 的绝对位置

        // VKOP_VERIFY_BENCH=1,2,4,8: time a speculative-verify step -- q rows on
        // top of the prompt's KV, all-rows top-1 read back -- at each listed q,
        // then exit. past_len stays fixed so every step replays the same
        // shapes; the linear state is advanced anyway (timing only, the tokens
        // are meaningless). Needs a graph converted with --all-logits-rows.
        if (const char *vb = std::getenv("VKOP_VERIFY_BENCH"); vb && !ring) {
            std::vector<int> qs;
            for (const char *p = vb; *p;) {
                qs.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            const int reps = [] {
                const char *e = std::getenv("VKOP_VERIFY_REPS");
                return e ? std::atoi(e) : 20;
            }();
            // VKOP_VERIFY_HIST=1: also record the per-position state history
            // (what a real verify round needs on a linear-state model).
            if (std::getenv("VKOP_VERIFY_HIST")) rt->set_state_history(true);
            for (int q : qs) {
                if (q <= 0) continue;
                rt->invalidate_replay();
                std::vector<uint32_t> qids(static_cast<size_t>(q),
                                           static_cast<uint32_t>(next_id));
                auto emb = embed_lookup(embed_table, qids, vocab, arch.hidden);
                const bool three = arch.position_ids_dims == 3;
                std::vector<int64_t> pos(static_cast<size_t>(q) * (three ? 3 : 1));
                for (size_t i = 0; i < pos.size(); ++i)
                    pos[i] = past_len + rope_delta + static_cast<int64_t>(i % q);
                const std::vector<uint32_t> pos_shape =
                    three ? std::vector<uint32_t>{3u, 1u, static_cast<uint32_t>(q)}
                          : std::vector<uint32_t>{1u, static_cast<uint32_t>(q)};
                auto ab = causal_bias(q, past_len + q);
                std::vector<double> run_v, wall_v;
                const int warm = 3 + seg_tuner.trials();
                for (int r = 0; r < reps + warm; ++r) {
                    auto tw = std::chrono::steady_clock::now();
                    fill_fp16_input(rt, "inputs_embeds",
                                    {1u, static_cast<uint32_t>(q),
                                     static_cast<uint32_t>(arch.hidden)},
                                    emb.data());
                    fill_i64_input(rt, "position_ids", pos_shape, pos.data());
                    fill_fp16_input(rt, "attention_bias",
                                    {1u, 1u, static_cast<uint32_t>(q),
                                     static_cast<uint32_t>(past_len + q)},
                                    ab.data());
                    kv.resume_from(past_len);
                    vkop::llm::fill_mtp_ids(
                        rt, cmdpool, std::vector<int64_t>(static_cast<size_t>(q), -1));
                    upload_input(cmdpool, rt->GetInput("inputs_embeds"));
                    upload_input(cmdpool, rt->GetInput("position_ids"));
                    upload_input(cmdpool, rt->GetInput("attention_bias"));
                    rt->set_graph_segment(seg_tuner.pick(q));
                    auto t0 = std::chrono::steady_clock::now();
                    rt->Run();
                    int nidx = 0;
                    if (auto io = rt->GetOutput("post_TopK1")) {
                        auto ti = as_tensor<int>(io);
                        ti->copyToCPU(cmdpool);
                        nidx = static_cast<int>(ti->num_elements());
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    seg_tuner.report(q, std::chrono::duration<double, std::milli>(
                                            t1 - t0).count());
                    if (lin.present()) lin.advance();
                    if (r == 0 && nidx != q)
                        std::printf("[vbench] WARN q=%d but %d top-1 rows "
                                    "(graph not --all-logits-rows?)\n", q, nidx);
                    if (r < warm) continue;   // record, warm-up, tuning
                    run_v.push_back(std::chrono::duration<double, std::milli>(
                        t1 - t0).count());
                    wall_v.push_back(std::chrono::duration<double, std::milli>(
                        t1 - tw).count());
                }
                std::sort(run_v.begin(), run_v.end());
                std::sort(wall_v.begin(), wall_v.end());
                std::printf("[vbench] past=%d q=%d seg=%d  run median %.2f ms (min "
                            "%.2f)  wall median %.2f ms  -> %.2f ms/row\n",
                            past_len, q, seg_tuner.pick(q), run_v[run_v.size() / 2], run_v[0],
                            wall_v[wall_v.size() / 2],
                            run_v[run_v.size() / 2] / q);
                std::fflush(stdout);
            }
            std::exit(0);
        }

        // VKOP_SPEC_TEST=K with VKOP_SPEC_REF=<ids file>: speculative decoding
        // with an ORACLE draft, as a correctness test of the verify/rollback
        // path. The reference file holds a plain greedy run's token ids
        // (prefill token first). Each step feeds [cur, d1..d(K-1)] where d are
        // the reference's next tokens, every third step with one draft token
        // deliberately wrong so partial acceptance (KV rows rewound, linear
        // state taken from the per-position history) is exercised. Accept the
        // longest prefix the model agrees with; the emitted ids must equal the
        // reference exactly. Writes them to VKOP_SPEC_OUT (if set), prints
        // acceptance stats, exits. Needs an --all-logits-rows graph.
        if (const char *st = std::getenv("VKOP_SPEC_TEST"); st && !ring) {
            const int K = std::max(2, std::atoi(st));
            std::vector<uint32_t> ref;
            if (const char *rf = std::getenv("VKOP_SPEC_REF")) {
                std::ifstream in(rf);
                uint32_t v;
                while (in >> v) ref.push_back(v);
            }
            if (ref.size() < 2 || ref[0] != static_cast<uint32_t>(next_id)) {
                std::printf("[spec] reference missing or its first id (%u) != "
                            "prefill token %d\n",
                            ref.empty() ? 0u : ref[0], next_id);
                std::exit(2);
            }
            rt->set_state_history(true);
            std::vector<uint32_t> gen = {static_cast<uint32_t>(next_id)};
            int past = past_len, steps = 0, accepted = 0, rejected_steps = 0;
            const bool three = arch.position_ids_dims == 3;
            double wall_ms = 0;
            while (gen.size() + K - 1 < ref.size()) {
                auto tw = std::chrono::steady_clock::now();
                const size_t n = gen.size() - 1;   // index of cur in gen/ref
                std::vector<uint32_t> rows(static_cast<size_t>(K));
                rows[0] = gen.back();
                for (int j = 1; j < K; ++j) rows[j] = ref[n + j];
                if (steps % 3 == 1) {   // inject a wrong draft token
                    const int j = 1 + (steps / 3) % (K - 1);
                    rows[j] = (rows[j] + 1) % static_cast<uint32_t>(vocab);
                }
                auto emb = embed_lookup(embed_table, rows, vocab, arch.hidden);
                std::vector<int64_t> pos(static_cast<size_t>(K) * (three ? 3 : 1));
                for (size_t i = 0; i < pos.size(); ++i)
                    pos[i] = past + rope_delta + static_cast<int64_t>(i % K);
                auto ab = causal_bias(K, past + K);
                fill_fp16_input(rt, "inputs_embeds",
                                {1u, static_cast<uint32_t>(K),
                                 static_cast<uint32_t>(arch.hidden)},
                                emb.data());
                fill_i64_input(rt, "position_ids",
                               three ? std::vector<uint32_t>{3u, 1u,
                                                             static_cast<uint32_t>(K)}
                                     : std::vector<uint32_t>{
                                           1u, static_cast<uint32_t>(K)},
                               pos.data());
                fill_fp16_input(rt, "attention_bias",
                                {1u, 1u, static_cast<uint32_t>(K),
                                 static_cast<uint32_t>(past + K)},
                                ab.data());
                kv.resume_from(past);
                vkop::llm::fill_mtp_ids(
                    rt, cmdpool, std::vector<int64_t>(static_cast<size_t>(K), -1));
                upload_input(cmdpool, rt->GetInput("inputs_embeds"));
                upload_input(cmdpool, rt->GetInput("position_ids"));
                upload_input(cmdpool, rt->GetInput("attention_bias"));
                rt->set_graph_segment(seg_tuner.pick(K));
                auto t0 = std::chrono::steady_clock::now();
                rt->Run();
                std::vector<int> top(static_cast<size_t>(K), -1);
                if (auto io = rt->GetOutput("post_TopK1")) {
                    auto ti = as_tensor<int>(io);
                    ti->copyToCPU(cmdpool);
                    if (static_cast<int>(ti->num_elements()) != K) {
                        std::printf("[spec] %d top-1 rows for q=%d (graph not "
                                    "--all-logits-rows?)\n",
                                    static_cast<int>(ti->num_elements()), K);
                        std::exit(2);
                    }
                    for (int i = 0; i < K; ++i) top[i] = ti->at(i);
                }
                seg_tuner.report(K, std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count());
                int a = 0;   // accepted draft tokens
                while (a < K - 1 &&
                       rows[a + 1] == static_cast<uint32_t>(top[a]))
                    ++a;
                for (int i = 0; i <= a; ++i)
                    gen.push_back(static_cast<uint32_t>(top[i]));
                const int keep = a + 1;
                // VKOP_SPEC_NO_ROLLBACK=1: negative control -- fold every fed
                // token into the linear state; the run must then DIVERGE.
                if (lin.present())
                    lin.advance(std::getenv("VKOP_SPEC_NO_ROLLBACK") ? 0 : keep,
                                K);
                past += keep;
                accepted += a;
                rejected_steps += (a < K - 1);
                ++steps;
                wall_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - tw)
                               .count();
            }
            rt->set_state_history(false);
            size_t match = 0;
            while (match < gen.size() && match < ref.size() &&
                   gen[match] == ref[match])
                ++match;
            std::printf("[spec] K=%d steps=%d tokens=%zu accepted_drafts=%d "
                        "partial_steps=%d tokens/step=%.2f wall %.2f ms/token  "
                        "match %zu/%zu %s\n",
                        K, steps, gen.size() - 1, accepted, rejected_steps,
                        steps ? static_cast<double>(gen.size() - 1) / steps : 0.0,
                        gen.size() > 1 ? wall_ms / (gen.size() - 1) : 0.0,
                        match, gen.size(),
                        match == gen.size() ? "IDENTICAL" : "DIVERGED");
            if (const char *of = std::getenv("VKOP_SPEC_OUT")) {
                std::ofstream out(of);
                for (auto v : gen) out << v << "\n";
            }
            std::fflush(stdout);
            std::exit(match == gen.size() ? 0 : 1);
        }

        // ---- MTP speculative decode (default when the graph has a head) ----
        // A graph converted with VKOP_MTP=1 (hf_builders/qwen3_5.py) carries
        // the checkpoint's multi-token-prediction head: one Run verifies
        // [cur, d1(, d2)] and also yields the next drafts, so a round emits
        // 1..1+D tokens. Greedy output is token-identical to plain decode --
        // drafts only change how many tokens a Run produces. Taken only when
        // it is exact and supported: greedy (no --temp / repetition penalty),
        // no KV ring, an MTP output present, VKOP_MTP != 0. Anything found
        // missing at run time (a graph without all-rows TopK, shaders without
        // linear-state history, a subset head without its ids file, the KV
        // about to fill) drops to the plain loop below before any state was
        // advanced, so that loop resumes exactly where this one stopped.
        // VKOP_MTP_DRAFTS caps the drafts per round; VKOP_MTP_PROF=1 prints
        // the host/GPU split.
        int mtp_steps = 0, mtp_tokens = 0, mtp_acc[2] = {0, 0}, mtp_D = 0;
        double mtp_wall = 0;
        if (!ring && !sampling && [] {
                const char *e = std::getenv("VKOP_MTP");
                return !(e && std::strcmp(e, "0") == 0);
            }()) {
            const bool sub = rt->GetOutput("mtp_next_sub") != nullptr;
            const std::string sfx = sub ? "_sub" : "";
            auto o1 = rt->GetOutput("mtp_next" + sfx);
            auto o2 = rt->GetOutput("mtp2_next" + sfx);
            auto otop = rt->GetOutput("post_TopK1");
            // A subset head emits indices into its draft vocabulary; the ids
            // file it was converted with maps them back: VKOP_MTP_VOCAB, or
            // <model>.mtp_vocab.txt next to the model. Loaded once.
            static std::vector<int> mtp_vocab;
            static bool vocab_tried = false;
            if (o1 && sub && !vocab_tried) {
                vocab_tried = true;
                const char *vf = std::getenv("VKOP_MTP_VOCAB");
                const std::string path =
                    (vf && *vf) ? vf : model_path + ".mtp_vocab.txt";
                std::ifstream in(path);
                int v;
                while (in >> v) mtp_vocab.push_back(v);
                std::sort(mtp_vocab.begin(), mtp_vocab.end());
                if (mtp_vocab.empty())
                    std::printf("[mtp] head emits mtp_next_sub but %s is "
                                "missing: plain decode (set VKOP_MTP_VOCAB)\n",
                                path.c_str());
            }
            int D = o2 ? 2 : 1;
            if (const char *e = std::getenv("VKOP_MTP_DRAFTS"))
                D = std::max(0, std::min(D, std::atoi(e)));
            const bool usable = o1 && otop && D > 0 &&
                                (!sub || !mtp_vocab.empty());
            if (usable) {
                const int K = 1 + D;
                const uint32_t uK = static_cast<uint32_t>(K);
                const bool three = arch.position_ids_dims == 3;
                std::vector<std::shared_ptr<ITensor>> outs = {otop, o1};
                if (D == 2) outs.push_back(o2);
                auto to_tok = [&](int x) {
                    if (!sub) return x;
                    return (x >= 0 && x < static_cast<int>(mtp_vocab.size()))
                               ? mtp_vocab[x] : 0;
                };
                // The prefill's last row holds the first drafts.
                std::vector<int> draft(D);
                {
                    auto rb = vkop::llm::read_int_outputs(
                        cmdpool, {outs.begin() + 1, outs.end()});
                    for (int j = 0; j < D; ++j)
                        draft[j] = rb[j].empty() ? 0 : to_tok(rb[j].back());
                }
                const bool prof = std::getenv("VKOP_MTP_PROF") != nullptr;
                double ph[4] = {0, 0, 0, 0};
                auto lap = [&](std::chrono::steady_clock::time_point &t, int i) {
                    auto n = std::chrono::steady_clock::now();
                    ph[i] += std::chrono::duration<double, std::milli>(n - t)
                                 .count();
                    t = n;
                };
                rt->set_state_history(true);
                bool checked = false;
                int past = past_len;
                while (static_cast<int>(out_ids.size()) < max_new &&
                       !conv.isStop(static_cast<uint32_t>(next_id)) &&
                       past + K <= max_kv) {
                    auto tw = std::chrono::steady_clock::now();
                    auto tp = tw;
                    std::vector<uint32_t> rows = {
                        static_cast<uint32_t>(next_id)};
                    for (int j = 0; j < D; ++j)
                        rows.push_back(static_cast<uint32_t>(draft[j]));
                    auto emb = embed_lookup(embed_table, rows, vocab,
                                            arch.hidden);
                    std::vector<int64_t> pos(static_cast<size_t>(K) *
                                             (three ? 3 : 1));
                    for (size_t i = 0; i < pos.size(); ++i)
                        pos[i] = dec_base + past + rope_delta +
                                 static_cast<int64_t>(i % K);
                    auto ab = causal_bias(K, past + K);
                    fill_fp16_input(rt, "inputs_embeds",
                                    {1u, uK, static_cast<uint32_t>(arch.hidden)},
                                    emb.data());
                    fill_i64_input(rt, "position_ids",
                                   three ? std::vector<uint32_t>{3u, 1u, uK}
                                         : std::vector<uint32_t>{1u, uK},
                                   pos.data());
                    fill_fp16_input(rt, "attention_bias",
                                    {1u, 1u, uK, static_cast<uint32_t>(past + K)},
                                    ab.data());
                    const std::vector<int64_t> neg(K, -1);
                    fill_i64_input(rt, "mtp_ids", {1u, uK}, neg.data());
                    kv.resume_from(past);
                    {
                        // One submit + wait for every input; it also covers
                        // the previous round's state copies.
                        auto batch =
                            std::make_shared<VulkanCommandBuffer>(cmdpool);
                        batch->begin();
                        for (const char *nm : {"mtp_ids", "inputs_embeds",
                                               "position_ids", "attention_bias"})
                            upload_input(cmdpool, rt->GetInput(nm), batch);
                        batch->end();
                        batch->submit(dev->getComputeQueue());
                        batch->wait();
                        if (lin.present()) lin.wait_pending();
                        cmdpool->getStagingBufferPool()->reset();
                    }
                    if (prof) lap(tp, 0);
                    rt->set_graph_segment(seg_tuner.pick(K));
                    auto t0 = std::chrono::steady_clock::now();
                    ms = rt->Run();
                    const double run_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (prof) lap(tp, 1);
                    auto rb = vkop::llm::read_int_outputs(cmdpool, outs);
                    if (prof) lap(tp, 2);
                    if (!checked) {
                        checked = true;
                        const char *why = nullptr;
                        if (static_cast<int>(rb[0].size()) != K)
                            why = "the graph keeps only the last logits row "
                                  "(convert with --all-logits-rows)";
                        else if (lin.present() && !lin.history_ready(1))
                            why = "the linear-state shaders have no per-"
                                  "position history (reconvert)";
                        if (why) {
                            // Nothing advanced yet: rewind the KV and let the
                            // plain loop redo this token.
                            std::printf("[mtp] plain decode: %s\n", why);
                            kv.resume_from(past);
                            break;
                        }
                    }
                    seg_tuner.report(K, run_ms);
                    // Row i's top-1 is the target's token after row i: accept
                    // drafts while they match, then the target's own token.
                    int n = 0;
                    while (n < D && rb[0][n] == draft[n]) ++n;
                    // Same end conditions as the plain loop: a stop token is
                    // emitted but never fed, and at most max_new tokens.
                    for (int i = 0; i <= n; ++i)
                        if (conv.isStop(static_cast<uint32_t>(rb[0][i]))) {
                            n = i;
                            break;
                        }
                    n = std::min(n, max_new - static_cast<int>(out_ids.size()) - 1);
                    for (int i = 0; i < n; ++i) ++mtp_acc[i];
                    // Rows kept in KV/state: the fed token + the n accepted
                    // drafts (they equal the emitted tokens before the last).
                    consumed_gen.push_back(static_cast<uint32_t>(next_id));
                    std::string piece;
                    for (int i = 0; i <= n; ++i) {
                        if (i < n)
                            consumed_gen.push_back(static_cast<uint32_t>(rb[0][i]));
                        out_ids.push_back(static_cast<uint32_t>(rb[0][i]));
                        piece += tok.decode({static_cast<uint32_t>(rb[0][i])});
                    }
                    next_id = rb[0][n];
                    for (int j = 0; j < D; ++j)
                        draft[j] = to_tok(rb[1 + j][rb[1 + j].size() - K + n]);
                    const int keep = n + 1;
                    if (lin.present()) lin.advance(keep, K, /*wait=*/false);
                    past += keep;
                    kv.resume_from(past);
                    if (prof) lap(tp, 3);
                    const double wall_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tw).count();
                    ++mtp_steps;
                    mtp_tokens += keep;
                    mtp_wall += wall_ms;
                    if (profile_mode) {
                        // Per token, so the session averages stay comparable
                        // with plain decode.
                        for (int i = 0; i < keep; ++i) {
                            session_metrics.decode_steps++;
                            session_metrics.total_decode_ms += run_ms / keep;
                            session_metrics.per_token_ms.push_back(run_ms / keep);
                            session_metrics.total_decode_wall_ms += wall_ms / keep;
                            session_metrics.per_token_wall_ms.push_back(wall_ms / keep);
                        }
                    }
                    std::printf("[r%zu] %.1fms (wall %.1f)  past_len=%d mtp +%d"
                                "  → %s\n",
                                out_ids.size() - 1, run_ms, wall_ms, past, keep,
                                piece.c_str());
                    std::fflush(stdout);
                }
                if (lin.present()) lin.wait_pending();
                rt->set_state_history(false);
                past_len = past;
                mtp_D = D;
                if (prof && mtp_steps)
                    std::printf("[mtp-prof] per round ms: upload %.3f run %.3f "
                                "readback %.3f advance %.3f\n",
                                ph[0] / mtp_steps, ph[1] / mtp_steps,
                                ph[2] / mtp_steps, ph[3] / mtp_steps);
            }
        }

        // ---- install host-imported decode inputs for this round ----
        // (each round reinstalls; the next prefill's larger shapes drop the
        // imports and revert to the batched-upload path automatically)
        // 线性状态模型的 zero-copy decode 未逐 token 核对过（与 llm_serve 同），
        // 默认走批量上传；VKOP_DECODE_ZEROCOPY=1 强制打开。
        if (!lin.present() || [] {
                const char* e = std::getenv("VKOP_DECODE_ZEROCOPY");
                return e && std::strcmp(e, "1") == 0;
            }())
            dec_in.install(max_kv);

        // ---- Decode loop (q_len = 1) ----
        // Continues after the MTP rounds (out_ids already holds their tokens);
        // from the prefill alone it starts at 1 as before.
        for (int step = static_cast<int>(out_ids.size()); step < max_new;
             ++step) {
            auto t_wall = std::chrono::steady_clock::now();
            if (conv.isStop(static_cast<uint32_t>(next_id))) {
                std::printf("[done] 本轮结束\n");
                break;
            }
            // cur_emb (1, 1, hidden) from the single next_id.
            auto cur_emb = embed_lookup(embed_table,
                                        {static_cast<uint32_t>(next_id)},
                                        vocab, arch.hidden);
            // 这个 token 马上要被模型吃进 KV，记下来（下一轮判断能否复用前缀）。
            consumed_gen.push_back(static_cast<uint32_t>(next_id));
            // 环：新的一行要进去，就得先给最旧的一行腾槽。丢的是 cache 第 0
            // 行（kv_base 那一行），头上那一格挪一格、行数减一，绝对位置前移
            // —— 一步里只动 host 侧的三个整数。每一步都要把 past 的逻辑
            // kv_len 摆成「本步从 cache 读几行」，非环路径是 feedback() 在做。
            if (ring) {
                if (past_len + 1 > W) {
                    kv_head = (kv_head + 1) % W;
                    past_len -= 1;
                    dec_base += 1;
                }
                kv_resident = past_len;
                kv.resume_from(kv_resident);
                fill_i32_input(rt, "kv_ring_head", kv_head);
            }

            // position_ids: 2D 纯文本 (1, 1) = 绝对位置；3D 多模态 (3, 1, 1)
            // = 绝对位置 + rope_delta（MRoPE delta）。环模式下图的 kv_past 是
            // 窗口内的序号，绝对位置是 dec_base + past_len。
            // 写入走 DecodeInputs（llm_common.hpp）：host-imported 的输入原地
            // 写，其余一次 batch 上传。
            dec_in.step(cur_emb.data(),
                        static_cast<int64_t>(dec_base + past_len) + rope_delta,
                        past_len + 1);

            vkop::llm::fill_mtp_ids(rt, cmdpool, {-1});
            rt->set_graph_segment(seg_tuner.pick(1));
            auto t0 = std::chrono::steady_clock::now();
            ms = rt->Run();
            auto t1 = std::chrono::steady_clock::now();
            seg_tuner.report(1, ms);
            next_id = pick();
            auto t2 = std::chrono::steady_clock::now();
            out_ids.push_back(static_cast<uint32_t>(next_id));
            // argmax 读回了 logits，GPU 已空闲；本步喂进去的 token 折进状态。
            if (lin.present()) lin.advance();
            // VKOP_STEP_PROF=1: where the wall time outside Run() goes.
            static const bool step_prof = std::getenv("VKOP_STEP_PROF") != nullptr;
            if (step_prof) {
                auto t3 = std::chrono::steady_clock::now();
                auto d = [](auto a, auto b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                std::fprintf(stderr,
                             "[stepprof] inputs=%.3fms run=%.3fms pick=%.3fms "
                             "advance=%.3fms\n",
                             d(t_wall, t0), d(t0, t1), d(t1, t2), d(t2, t3));
            }
            // [seg-replay debug] checksum the raw logits row (NOT the TopK
            // output): if the logits checksum is fresh but argmax disagrees,
            // the TopK post-process read a stale row; if the checksum itself
            // repeats, lm_head never recomputed this round.
            if (std::getenv("VKOP_LOGITS_CKSUM")) {
                auto lg = as_tensor<uint16_t>(rt->GetOutput("logits"));
                auto shape = lg->getShape();
                int64_t v = shape.back();
                lg->copyToCPU(cmdpool);
                const uint16_t* row =
                    reinterpret_cast<const uint16_t*>(lg->data().data()) +
                    (lg->num_elements() - v);
                uint64_t ck = 1469598103934665603ull;
                for (int64_t i = 0; i < v; ++i) {
                    ck = (ck ^ row[i]) * 1099511628211ull;
                }
                std::printf("[cksum] row %llx arg=%d\n",
                            (unsigned long long)ck, next_id);
                std::fflush(stdout);
                // Keep the last row's bytes for a cross-round diff (the dup
                // question: does a replayed round re-emit the PREVIOUS
                // round's logits verbatim, or compute fresh-but-wrong?).
                static std::vector<uint16_t> prev_row;
                if (std::getenv("VKOP_LOGITS_CMP") && !prev_row.empty()) {
                    int same = (prev_row.size() ==
                                static_cast<size_t>(v)) &&
                               std::equal(prev_row.begin(), prev_row.end(),
                                          row);
                    std::printf("[cksum] same_as_prev=%d\n", same);
                }
                prev_row.assign(row, row + v);
            }
            double run_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_wall).count();
            if (profile_mode) {
                session_metrics.decode_steps++;
                session_metrics.total_decode_ms += run_ms;
                session_metrics.per_token_ms.push_back(run_ms);
                session_metrics.total_decode_wall_ms += wall_ms;
                session_metrics.per_token_wall_ms.push_back(wall_ms);
            }
            // [seg-replay debug] probe intermediate node outputs AFTER Run()
            // (all segments have been waited by then; the copyToCPU here does
            // not perturb the round). VKOP_PROBE_TENSORS="past_key_values_0,
            // present_key_values_0,..." — fp16/int64 tensors only.
            if (const char *pe = std::getenv("VKOP_PROBE_TENSORS")) {
                std::string body(pe);
                size_t pos = 0;
                while (pos <= body.size()) {
                    size_t comma = body.find(',', pos);
                    if (comma == std::string::npos) comma = body.size();
                    std::string nm = body.substr(pos, comma - pos);
                    pos = comma + 1;
                    if (nm.empty()) continue;
                    auto t = rt->GetOutput(nm);
                    if (!t) t = rt->GetInput(nm);
                    if (!t) { std::printf("[probe] %s: MISSING\n", nm.c_str()); continue; }
                    uint64_t ck = 1469598103934665603ull;
                    size_t nb = 0;
                    if (t->dtype() == typeid(uint16_t)) {
                        auto g = as_tensor<uint16_t>(t);
                        g->copyToCPU(cmdpool);
                        const auto &d = g->data();
                        nb = d.size() * sizeof(uint16_t);
                        for (auto x : d) ck = (ck ^ x) * 1099511628211ull;
                    } else if (t->dtype() == typeid(int64_t)) {
                        auto g = as_tensor<int64_t>(t);
                        g->copyToCPU(cmdpool);
                        const auto &d = g->data();
                        nb = d.size() * sizeof(int64_t);
                        for (auto x : d) ck = (ck ^ (uint64_t)x) * 1099511628211ull;
                    }
                    std::string sh;
                    for (int d : t->getShape()) sh += std::to_string(d) + ",";
                    std::printf("[probe] %s shape=%s bytes=%zu ck=%llx\n",
                                nm.c_str(), sh.c_str(), nb,
                                (unsigned long long)ck);
                }
                std::fflush(stdout);
            }
            // [seg-replay debug] probe intermediate NODE outputs by index
            // (VKOP_NODE_PROBE="i,j,k"): FNV-1a over the post-Run host bytes
            // of each listed node's output(s). Post-Run copyToCPU cannot
            // perturb the round (all segments waited); unlike VKOP_NODE_DUMP
            // it does not fire inside onExecute, so it does not serialize the
            // recording. The node indices are the graph's static numbering.
            if (const char *npe = std::getenv("VKOP_NODE_PROBE")) {
                std::string body(npe);
                size_t pos = 0;
                while (pos <= body.size()) {
                    size_t comma = body.find(',', pos);
                    if (comma == std::string::npos) comma = body.size();
                    std::string nm = body.substr(pos, comma - pos);
                    pos = comma + 1;
                    if (nm.empty()) continue;
                    int idx = std::atoi(nm.c_str());
                    auto infos = rt->node_outputs_checksum(idx);
                    std::printf("[nprobe] node=%d", idx);
                    for (const auto &ni : infos) {
                        std::printf(" %s %s/%zu/%llx", ni.op.c_str(),
                                    ni.dtype.c_str(),
                                    ni.bytes, (unsigned long long)ni.cksum);
                    }
                    std::printf("\n");
                }
                std::fflush(stdout);
            }
            std::printf("[r%d] %.1fms (wall %.1f)  past_len=%d pos=%lld%s  → %d  %s\n",
                        step, run_ms, wall_ms, past_len,
                        (long long)(dec_base + past_len + rope_delta),
                        ring ? " ring" : "",
                        next_id,
                        tok.decode({static_cast<uint32_t>(next_id)}).c_str());
            std::fflush(stdout);

            // 非环：present→past 的逻辑长度跟进（== past_len+1）。环：自己记，
            // 末尾把会话级的三个整数交回去给下一轮。
            if (ring) {
                past_len += 1;
                kv_resident = past_len;
            } else {
                past_len = kv.feedback();
            }
        }
        if (ring) kv_base = dec_base;   // 下一轮接在这里

        if (mtp_steps)
            std::printf("[mtp] drafts=%d rounds=%d tokens=%d (%.2f/round) "
                        "d1 %.1f%% d2|d1 %.1f%%  wall %.2f ms/token\n",
                        mtp_D, mtp_steps, mtp_tokens,
                        static_cast<double>(mtp_tokens) / mtp_steps,
                        100.0 * mtp_acc[0] / mtp_steps,
                        mtp_acc[0] ? 100.0 * mtp_acc[1] / mtp_acc[0] : 0.0,
                        mtp_wall / mtp_tokens);
        // VKOP_SPEC_REF=<ids file>: compare this round's tokens with a
        // reference (plain greedy) -- the check that MTP changes nothing.
        if (const char *rf = std::getenv("VKOP_SPEC_REF")) {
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
        if (const char *of = std::getenv("VKOP_SPEC_OUT")) {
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
                        static_cast<int>(ids.size()) + session_metrics.decode_steps,
                        max_kv,
                        (static_cast<double>(ids.size()) + session_metrics.decode_steps) / max_kv * 100.0);
            std::printf("\n");
            std::fflush(stdout);
        }

        // 回复原样进历史（不重新分词）：下一轮整段重新 prefill 时，模型看到的
        // 就是它自己上一轮写下的 token。
        if (!raw_mode) {
            conv.addAssistantTurn(out_ids);
            ++turn;
        }

        // KV 现在覆盖的序列：prefill 的 ids + decode 每步喂进去的 token（停止符
        // 被生成出来但没喂进去，所以不在其中 —— 与 past_len 一致）。下一轮拿它
        // 做前缀校验；模板补齐收尾串（addAssistantTurn）正是为了让下一轮的 ids
        // 是它的合法扩展。
        covered.ids = ids;
        covered.ids.insert(covered.ids.end(), consumed_gen.begin(),
                           consumed_gen.end());
        covered.mm_types = rctx.mm_types;
        covered.mm_types.resize(covered.ids.size(), 0); // 生成出来的都是文本
        covered.spans = rctx.spans;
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
