// junka @ 2026
// llm_engine.hpp -- the one LLM inference engine behind llm_chat and
// llm_serve.
//
// Both drivers used to carry their own copy of load + prefill + decode (~1900
// lines each); every feature landed in one of them only: MTP speculative
// decoding, the graph-segment tuner and the KV ring in llm_chat, the on-disk
// prefix cache, the KV window budget and weight paging in llm_serve. They are
// now thin front ends (stdin REPL / line-protocol RPC) over this class, which
// owns everything between "token ids in" and "token ids out":
//
//   * load: device, Runtime (+ optional weight paging), GPU TopK, arch, embed
//     table, KV cache (explicit size or `auto` from the model context and the
//     device budget), linear-attention state, decode-input writer;
//   * prefill: longest-common-prefix reuse of the previous round's KV (image
//     spans included), the linear-state rewind rule, chunking (dead logits
//     skipped on all but the last chunk), multimodal scatter + MRoPE, the
//     sliding-window KV ring;
//   * decode: MTP speculative rounds when the graph has a head and decoding is
//     greedy (token-identical to plain decode), then the plain q=1 loop;
//     sampling (GPU top-k), stop tokens, a cooperative stop poll;
//   * the on-disk prefix cache (dump_kv / load_kv).
//
// Front ends decide the text side: chat templates, history, stop-id policy,
// streaming, protocol. See llm_chat.cpp / llm_serve.cpp.

#ifndef LLM_EXPORTER_DRIVER_LLM_ENGINE_HPP_
#define LLM_EXPORTER_DRIVER_LLM_ENGINE_HPP_

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif
#include <fcntl.h>

#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "vulkan/VulkanLib.hpp"
#include "include/logger.hpp"
#include "core/Tensor.hpp"
#include "core/runtime.hpp"
#include "core/WeightPager.hpp"
#include "model/load.hpp"
#include "tokenizer.hpp"
#include "conversation.hpp"
#include "image_preproc.hpp"
#include "kv_cache.hpp"
#include "llm_common.hpp"

namespace vkop {
namespace llm {

// ------------------------------------------------------------- platform ----
// ucrt supplies read/write/open/close but neither fsync nor a rename that
// replaces an existing file, and the KV dump publishes through both.
#ifdef _WIN32
inline int os_fsync(int fd) { return _commit(fd); }
inline int os_open_for_fsync(const char *p) { return _open(p, _O_WRONLY); }
inline int os_replace(const char *from, const char *to) {
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
}
#else
inline int os_fsync(int fd) { return ::fsync(fd); }
inline int os_open_for_fsync(const char *p) { return ::open(p, O_RDONLY); }
inline int os_replace(const char *from, const char *to) {
    return std::rename(from, to);
}
#endif

// ------------------------------------------------------------ the types ----
struct EngineOptions {
    std::string model, embed, tokenizer;
    // KV rows. <= 0: auto (the model context capped by the device budget,
    // see resolve_window_). A graph with a KV ring uses it as the window W.
    int max_kv = 8192;
    int context_length = 0;      // the model's native context (auto / clamp)
    double kv_budget_mb = 0;     // auto: cache memory cap (0 = device-derived)
    std::string kv_kind = "auto";
    // A --kv-kind that disagrees with the artifact: throw (strict) or warn and
    // use it anyway (llm_chat's historical behaviour).
    bool kv_kind_strict = true;
    int prefill_chunk = kDefaultPrefillChunk;
    // k of the GPU TopK post-process: 1 is argmax only (greedy readback of one
    // id), kDefaultSampleTopK serves sampling from candidates.
    int sample_topk = kDefaultSampleTopK;
    uint64_t seed = 0;
    // Restart the sampler's RNG every generate(): a stateless server must give
    // the same reply to the same request; a REPL keeps one stream.
    bool rewind_rng_per_round = true;
    std::string page_policy;     // "", "none", "all", "float:<MiB>"
    std::string kv_warm;         // load this prefix-cache file at startup
    // Draft-vocabulary ids of a subset MTP head; "" -> VKOP_MTP_VOCAB, then
    // <model>.mtp_vocab.txt.
    std::string mtp_vocab;
    std::string tag = "engine";  // log prefix
};

// One prefill's sequence: image placeholders already expanded.
struct Prompt {
    std::vector<uint32_t> ids;
    std::vector<int32_t> mm_types;   // empty: all text
    std::vector<vkop::export_::RenderedContext::Span> spans;
};

// The session's encoded images (the visual tower ran once up front), in the
// order their blocks were registered: rows of image_features and of the three
// deepstack tensors, concatenated, plus each block's first row and grid.
struct VisualInputs {
    std::vector<uint16_t> image_features;
    std::vector<uint16_t> deepstack[3];
    std::vector<int> block_row0;
    std::vector<vkop::export_::ImageBlock> blocks;
};

struct PrefillInfo {
    int L = 0;          // prompt tokens
    int reused = 0;     // KV rows reused from the previous round
    int computed = 0;   // tokens prefilled this round
    int chunks = 0;
    double run_ms = 0;  // sum of the chunks' Run()
    double wall_ms = 0; // host work included
    int first = -1;     // the first generated token
};

struct StepInfo {
    int index = 0;              // tokens generated so far, this step's included
    std::vector<uint32_t> ids;  // tokens this step emitted (MTP: 1..1+D)
    double run_ms = 0, wall_ms = 0;
    int past_len = 0;           // KV rows read by this step
    int64_t pos = 0;            // absolute position of the fed token
    bool mtp = false, ring = false;
};

struct GenStats {
    std::string reason;   // "stop" / "length"
    PrefillInfo prefill;
    int mtp_drafts = 0, mtp_rounds = 0, mtp_tokens = 0;
    int mtp_accepted[2] = {0, 0};
    double mtp_wall_ms = 0;
};

// A snapshot of what the engine holds, for the HTTP layer's dashboard: KV
// cache capacity/occupancy, weight paging, and the device heap budget when
// VK_EXT_memory_budget is available. Everything here is read-only and cheap.
struct EngineStats {
    int max_kv = 0;
    int kv_rows = 0;             // rows the cache currently holds
    size_t kv_row_bytes = 0;     // one row across all cache layers
    size_t kv_total_bytes = 0;   // max_kv * kv_row_bytes
    size_t kv_used_bytes = 0;    // kv_rows * kv_row_bytes
    const char *kv_kind = "";    // elem_name(cache_kind)
    size_t kv_layers = 0;
    int nkv = 0, hd = 0;
    bool ring = false;
    bool linear_state = false;
    size_t linear_pairs = 0;
    size_t artifact_bytes = 0;
    size_t page_calls = 0, page_bytes = 0;
    size_t paged_bands = 0, paged_arena_bytes = 0;
    bool has_budget = false;
    size_t device_heap_bytes = 0, device_budget_bytes = 0,
           device_usage_bytes = 0;
    size_t kv_file_rows = 0;
    int last_reused = 0, last_computed = 0;
    int vocab = 0;
    std::string device_name;
    // Image inputs currently held for the session (0 = text-only model or none
    // attached yet).
    size_t visual_images = 0;
    size_t visual_tokens = 0;
    bool has_deepstack = false;
    bool has_image_pad_mask = false;
    bool supports_images = false;
};

struct GenHooks {
    // Every generated token that is not a stop token, in order (the first,
    // from the prefill, included).
    std::function<void(uint32_t)> on_token;
    // Polled before each decode step; true ends the round with "stop".
    std::function<bool()> should_stop;
    std::function<void(const PrefillInfo &)> on_prefill;
    std::function<void(const StepInfo &)> on_step;
};

// ------------------------------------------------------------ the engine ----
class Engine {
  public:
    explicit Engine(const EngineOptions &o) : opt_(o) {
        sampler_ = Sampler(o.seed);
        Logger::getInstance().setLevel(LOG_INFO);
        const auto &devs =
            VulkanInstance::getVulkanInstance().getPhysicalDevices();
        if (devs.empty()) throw std::runtime_error("no vulkan device");
        unsigned idx = 0;
        if (const char *s = std::getenv("VKOP_DEVICE"))
            idx = static_cast<unsigned>(std::atoi(s));
        if (idx >= devs.size())
            throw std::runtime_error("VKOP_DEVICE out of range");
        dev_ = std::make_shared<VulkanDevice>(devs[idx]);
        if (dev_->getDeviceName().find("llvmpipe") != std::string::npos)
            throw std::runtime_error("no valid vulkan device (llvmpipe)");
        cmdpool_ = std::make_shared<VulkanCommandPool>(dev_);
        log("GPU: %s", dev_->getDeviceName().c_str());

        tok_.load(o.tokenizer);
        rt_ = std::make_shared<core::Runtime>(cmdpool_, o.model,
                                              /*precision=*/1);
        rt_->set_backend_buffer(true);
        plan_paging_();
        // Activation reuse: one shared buffer pool for intermediates so a
        // round's temporaries overlay instead of each allocating its own.
        // Session-wide, so it is set before LoadModel sizes the plan.
        //
        // The runtime now accepts the two together (the seam settles the
        // device before each page-in and reopens a segment behind a full
        // barrier, and with shared arena slots the activation pool never
        // observes a page-in mid-flight). This driver still keeps them apart
        // when the caller asked for both: paging wins and this is skipped with
        // a line saying so -- for an LLM decode round the saving is negligible
        // and keeping one moving part per run makes a slow round easier to
        // attribute. Silently dropping it would leave whoever reads a slow run
        // guessing.
        //
        // What it buys here is small by construction: an LLM decode round's
        // activations are well under 1 MiB (core/runtime.cpp's note says as
        // much), so this is close to free rather than transformative -- the
        // large-intermediate models it was written for are video/VAE. It is
        // still on by default because "close to free" is the right default.
        if (!pager_) {
            rt_->enable_activation_reuse();
            log("activation reuse on");
        } else {
            log("activation reuse off: --page-weights owns the level hook");
        }
        log("=== LoadModel ===");
        rt_->LoadModel();
        log("=== LoadModel done ===");
        attach_paging_();
        topk_k_ = register_gpu_topk(rt_, opt_.tag.c_str(), o.sample_topk);
        arch_ = infer_arch(rt_, opt_.tag.c_str());
        apply_kv_kind_();
        log("arch hidden=%d nlayers=%d nkv=%d hd=%d pos=%dD deepstack=%d "
            "image_mask=%d kv=%s",
            arch_.hidden, arch_.nlayers, arch_.nkv, arch_.hd,
            arch_.position_ids_dims, static_cast<int>(arch_.has_deepstack),
            static_cast<int>(arch_.has_image_pad_mask),
            core::elem_name(arch_.cache_kind));

        auto loaded = load_embed_table(o.embed, arch_.hidden, opt_.tag.c_str());
        embed_table_ = std::move(loaded.first);
        vocab_ = loaded.second;
        log("embed vocab=%d hidden=%d", vocab_, arch_.hidden);

        max_kv_ = resolve_window_(o.max_kv, o.context_length, o.kv_budget_mb);
        kv_ = std::make_unique<export_::KVCache>(
            rt_, cmdpool_, arch_.nlayers, arch_.nkv, arch_.hd, max_kv_,
            arch_.cache_kind, arch_.kv_layers);
        // Hybrid decoders (Qwen3.5): per-layer conv/recurrent state for the
        // linear-attention layers; a dense model has none.
        lin_ = std::make_unique<export_::LinearState>(rt_, cmdpool_);
        ring_ = rt_->GetInput("kv_ring_head") != nullptr;
        if (lin_->present()) {
            if (ring_)
                throw std::runtime_error(
                    "linear-attention state + KV ring is unsupported");
            lin_->reset();
            log("linear-attention state: %zu pair(s)", lin_->pair_count());
        }
        if (ring_)
            log("KV ring W=%d rows: the sequence may grow past it, the oldest "
                "rows give way", max_kv_);
        dec_in_ = std::make_unique<DecodeInputs>(rt_, dev_, cmdpool_, arch_);
        for (int32_t id : tok_.stop_token_ids())
            stop_ids_.push_back(static_cast<uint32_t>(id));
        load_mtp_vocab_();
        if (!o.kv_warm.empty()) {
            try {
                load_kv(o.kv_warm);
            } catch (const std::exception &e) {
                // A cache file is only a shortcut: say it loudly, start cold.
                std::fprintf(stderr, "[%s] %s -- serving cold\n",
                             opt_.tag.c_str(), e.what());
                std::fflush(stderr);
            }
        }
        std::fflush(stdout);
    }

    // ---- accessors ----
    const ModelArch &arch() const { return arch_; }
    int vocab() const { return vocab_; }
    int max_kv() const { return max_kv_; }
    bool ring() const { return ring_; }
    qwen::Tokenizer &tok() { return tok_; }
    const qwen::Tokenizer &tok() const { return tok_; }
    const std::shared_ptr<core::Runtime> &runtime() const { return rt_; }
    std::string device_name() const { return dev_->getDeviceName(); }
    const std::shared_ptr<VulkanCommandPool> &cmdpool() const {
        return cmdpool_;
    }
    const std::vector<uint32_t> &covered_ids() const { return covered_ids_; }
    bool has_linear_state() const { return lin_->present(); }
    int topk_k() const { return topk_k_; }

    // Memory / KV / prefix-reuse snapshot for the HTTP dashboard.
    EngineStats stats() const {
        EngineStats s;
        s.max_kv = max_kv_;
        s.kv_rows = ring_ ? kv_resident_
                          : static_cast<int>(covered_ids_.size());
        s.kv_row_bytes = kv_bytes_per_row_all_layers_();
        const size_t rows =
            static_cast<size_t>(std::max(0, max_kv_));
        const size_t used_rows =
            static_cast<size_t>(std::max(0, s.kv_rows));
        s.kv_total_bytes = s.kv_row_bytes * rows;
        s.kv_used_bytes = s.kv_row_bytes * used_rows;
        s.kv_kind = core::elem_name(arch_.cache_kind);
        s.kv_layers = arch_.kv_layers.empty()
                          ? static_cast<size_t>(arch_.nlayers)
                          : arch_.kv_layers.size();
        s.nkv = arch_.nkv;
        s.hd = arch_.hd;
        s.ring = ring_;
        s.linear_state = lin_ && lin_->present();
        s.linear_pairs = lin_ ? lin_->pair_count() : 0;
        s.artifact_bytes = artifact_bytes_();
        s.page_calls = page_calls_;
        s.page_bytes = page_bytes_;
        s.paged_bands = pager_ ? pager_->groups().size() : 0;
        s.paged_arena_bytes = rt_->paged_arena() ? rt_->paged_arena()->getSize()
                                                 : 0;
        s.kv_file_rows = kv_file_rows_;
        s.last_reused = last_reused_;
        s.last_computed = last_computed_;
        s.vocab = vocab_;
        s.device_name = dev_->getDeviceName();
        s.visual_images = have_visual_
                              ? visual_.blocks.size() : 0;
        s.visual_tokens = 0;
        for (const auto &b : visual_.blocks) s.visual_tokens +=
            static_cast<size_t>(b.n_img);
        s.has_deepstack = arch_.has_deepstack;
        s.has_image_pad_mask = arch_.has_image_pad_mask;
        // Same heap query as kv_memory_budget_bytes_(), but return the raw
        // numbers instead of deriving a 25% cache allowance from them.
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{};
        bp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp{};
        mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        const bool has_budget = dev_->is_support_memory_budget();
        if (has_budget) mp.pNext = &bp;
        VulkanLib::getVulkanLib().vkGetPhysicalDeviceMemoryProperties2(
            dev_->getPhysicalDevice(), &mp);
        const auto &mem = mp.memoryProperties;
        uint32_t heap = 0;
        for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) {
            if ((mem.memoryHeaps[h].flags &
                 VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                mem.memoryHeaps[h].size > mem.memoryHeaps[heap].size)
                heap = h;
        }
        s.device_heap_bytes = mem.memoryHeaps[heap].size;
        s.has_budget = has_budget;
        if (has_budget) {
            s.device_budget_bytes = bp.heapBudget[heap];
            s.device_usage_bytes = bp.heapUsage[heap];
        }
        return s;
    }

    // Stop tokens: the tokenizer's by default; a front end adds its own.
    const std::vector<uint32_t> &stop_ids() const { return stop_ids_; }
    void set_stop_ids(std::vector<uint32_t> ids) { stop_ids_ = std::move(ids); }
    void add_stop_id(uint32_t id) {
        if (!is_stop(id)) stop_ids_.push_back(id);
    }
    bool is_stop(uint32_t id) const {
        return std::find(stop_ids_.begin(), stop_ids_.end(), id) !=
               stop_ids_.end();
    }

    // The session's images; prompts whose spans refer to block b scatter
    // its rows. Without it, spans are rejected.
    void set_visual(VisualInputs v) {
        visual_ = std::move(v);
        have_visual_ = true;
    }
    // Drop every attached image (text-only session after one with images).
    void clear_visual() {
        visual_ = VisualInputs{};
        have_visual_ = false;
    }
    bool has_visual() const { return have_visual_; }
    bool supports_visual() const {
        return arch_.has_deepstack && arch_.has_image_pad_mask;
    }

    // ---- generation ----
    // Prefill `p` (reusing what the KV already holds), then decode up to
    // `max_new` tokens into `out_ids` (the first one from the prefill
    // included; a stop token is recorded but never fed). Returns "stop" or
    // "length". Without a ring the window bounds prompt + generation:
    // max_new is clamped to what fits, and a prompt that fills it throws.
    std::string generate(const Prompt &p, int max_new,
                         std::vector<uint32_t> &out_ids, const SampleParams &sp,
                         const GenHooks &hooks = {}, GenStats *stats = nullptr) {
        GenStats local;
        GenStats &st = stats ? *stats : local;
        st = GenStats{};
        if (opt_.rewind_rng_per_round) sampler_ = Sampler(opt_.seed);
        const int L = static_cast<int>(p.ids.size());
        if (L == 0) throw std::runtime_error("empty prompt");
        if (!p.spans.empty() && !have_visual_)
            throw std::runtime_error("prompt has image spans but no visual "
                                     "inputs were set");
        if (!ring_) {
            // One row of headroom: the last generated token's row would land
            // one past the buffer.
            const int room = max_kv_ - 1 - L;
            if (room <= 0)
                throw std::runtime_error(
                    "context_overflow: prompt is " + std::to_string(L) +
                    " tokens, which fills the " + std::to_string(max_kv_) +
                    "-row KV window; raise --max-kv or shorten the "
                    "conversation");
            if (max_new > room) {
                log("max_new %d clamped to %d (window %d, prompt %d)", max_new,
                    room, max_kv_, L);
                max_new = room;
            }
        }
        // Phase boundary: the previous round left shape caches keyed to its
        // own q; reset them before any input is filled.
        rt_->invalidate_replay();

        prefill_(p, st.prefill);
        last_reused_ = st.prefill.reused;
        last_computed_ = st.prefill.computed;
        out_ids.clear();
        penalised_.clear();
        seen_.clear();
        if (sp.repetition_penalty != 1.0f && vocab_ > 0)
            seen_.assign(static_cast<size_t>(vocab_), 0);
        int next_id = pick_(sp);
        out_ids.push_back(static_cast<uint32_t>(next_id));
        st.prefill.first = next_id;
        if (hooks.on_prefill) hooks.on_prefill(st.prefill);
        auto emit = [&](uint32_t id) {
            if (!is_stop(id) && hooks.on_token) hooks.on_token(id);
        };
        emit(static_cast<uint32_t>(next_id));

        // Each decoder returns with reason "stop" once it emits a stop token
        // or should_stop fires; MTP hands whatever budget is left (it bails
        // out early on a graph it cannot drive) to the plain loop.
        std::string reason =
            is_stop(static_cast<uint32_t>(next_id)) ? "stop" : "length";
        if (reason == "length" && mtp_usable_(sp))
            mtp_decode_(next_id, out_ids, max_new, hooks, st, reason, emit);
        if (reason == "length")
            plain_decode_(next_id, out_ids, max_new, sp, hooks, reason, emit);
        if (ring_) kv_base_ = dec_base_;
        if (sampler_.fast_picks + sampler_.full_picks > 0 &&
            (sp.temperature > 0.0f || sp.repetition_penalty != 1.0f)) {
            log("sampling: %d step(s) from the GPU top-%d, %d needed the "
                "full row", sampler_.fast_picks, topk_k_,
                sampler_.full_picks);
        }
        // What the KV now covers: the prompt plus every token decode fed back
        // (all generated but the last -- a stop token or the one the round
        // ended on was never consumed).
        covered_ids_ = p.ids;
        covered_mm_ = p.mm_types;
        covered_mm_.resize(p.ids.size(), 0);
        covered_spans_ = p.spans;
        const size_t fed = out_ids.empty() ? 0 : out_ids.size() - 1;
        covered_ids_.insert(covered_ids_.end(), out_ids.begin(),
                            out_ids.begin() + static_cast<std::ptrdiff_t>(fed));
        covered_mm_.resize(covered_ids_.size(), 0);
        prefix_trusted_ = true;
        st.reason = reason;
        std::fflush(stdout);
        return reason;
    }

    // Forget the KV prefix (a new, unrelated conversation).
    void invalidate_prefix_state() {
        covered_ids_.clear();
        covered_mm_.clear();
        covered_spans_.clear();
        prefix_trusted_ = true;
        if (ring_) {
            kv_resident_ = 0;
            kv_head_ = 0;
            kv_base_ = 0;
        }
    }
    void reset() {
        invalidate_prefix_state();
        rt_->invalidate_replay();
    }
    // False while a round may have overwritten rows covered_ids() claims; a
    // front end that catches a failed round drops the prefix then.
    bool prefix_trusted() const { return prefix_trusted_; }

    // ---- the prefix cache on disk ------------------------------------------
    // What a finished round leaves in the KV buffer, written so a *new* process
    // can start in the middle of it (an agent's ~11k-token stable prefix). The
    // file carries (model path, model bytes): a reconverted or swapped model
    // is refused rather than answered from another graph's cache.
    static constexpr char kKVMagic[8] = {'V', 'K', 'O', 'P',
                                         'K', 'V', 'C', '1'};

    size_t kv_file_rows() const { return kv_file_rows_; }

    // Write the covered rows to `path` (.tmp + fsync + rename).
    void dump_kv(const std::string &path) {
        const size_t row_bytes = kv_row_bytes_();
        if (row_bytes == 0)
            throw std::runtime_error(
                "--kv-dump: no file layout for a " +
                std::string(core::elem_name(arch_.cache_kind)) + " cache");
        const uint32_t rows = static_cast<uint32_t>(covered_ids_.size());
        if (rows == 0)
            throw std::runtime_error(
                "--kv-dump: the KV window holds nothing yet");
        // load_kv refuses both: don't write a file nobody can read back.
        if (lin_->present())
            throw std::runtime_error(
                "--kv-dump: a linear-attention model's state is not in the "
                "file; the prefix cache is unsupported for it");
        // The file stores rows from position 0 in physical order; a ring
        // that has slid holds a rotated suffix instead.
        if (ring_ && (kv_base_ != 0 || kv_head_ != 0))
            throw std::runtime_error(
                "--kv-dump: the KV ring has slid past position 0 (base " +
                std::to_string(kv_base_) + ")");
        const auto t0 = std::chrono::steady_clock::now();
        const std::string tmp = path + ".tmp";
        TmpFile guard{tmp, opt_.tag};
        std::ofstream out(tmp, std::ios::binary);
        if (!out) throw std::runtime_error("--kv-dump: cannot open " + tmp);
        out.write(kKVMagic, sizeof(kKVMagic));
        const uint32_t hdr[5] = {rows, static_cast<uint32_t>(arch_.nlayers),
                                 static_cast<uint32_t>(arch_.nkv),
                                 static_cast<uint32_t>(arch_.hd),
                                 static_cast<uint32_t>(arch_.cache_kind)};
        const uint64_t model_bytes = static_cast<uint64_t>(artifact_bytes_());
        out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char *>(&model_bytes),
                  sizeof(model_bytes));
        const uint32_t plen = static_cast<uint32_t>(opt_.model.size());
        out.write(reinterpret_cast<const char *>(&plen), sizeof(plen));
        out.write(opt_.model.data(), plen);
        out.write(reinterpret_cast<const char *>(covered_ids_.data()),
                  static_cast<std::streamsize>(rows) * 4);
        const size_t layer_bytes = static_cast<size_t>(rows) * row_bytes;
        auto staging = kv_staging_(layer_bytes);
        const char *mapped =
            static_cast<const char *>(staging->getMappedMemory());
        for (int i = 0; i < arch_.nlayers; ++i) {
            const int pitch = kv_pitch_(i);
            if (static_cast<uint32_t>(pitch) < rows)
                throw std::runtime_error(
                    "--kv-dump: layer " + std::to_string(i) + " holds " +
                    std::to_string(pitch) +
                    " rows but the conversation covered " +
                    std::to_string(rows));
            transfer_rows_(i, rows, pitch, staging, /*to_device=*/false);
            out.write(mapped, static_cast<std::streamsize>(layer_bytes));
        }
        out.flush();
        if (!out) throw std::runtime_error("--kv-dump: write failed: " + tmp);
        out.close();
        // Rename only publishes bytes the OS already has: fsync first.
        const int fd = os_open_for_fsync(tmp.c_str());
        if (fd < 0 || os_fsync(fd) != 0) {
            const int saved = errno;
            if (fd >= 0) ::close(fd);
            throw std::runtime_error(std::string("--kv-dump: fsync failed for ") +
                                     tmp + ": " + std::strerror(saved));
        }
        ::close(fd);
        if (os_replace(tmp.c_str(), path.c_str()) != 0)
            throw std::runtime_error("--kv-dump: cannot move " + tmp +
                                     " onto " + path);
        guard.keep = true;
        // The readbacks flipped each past tensor to host residency; the rows
        // are still on the GPU, untouched.
        kv_->resume_from(static_cast<int>(rows));
        kv_file_rows_ = rows;
        log("--kv-dump %s: %u rows, %.0f MB in %.0f ms", path.c_str(), rows,
            static_cast<double>(layer_bytes) * arch_.nlayers / 1048576.0,
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
    }

    // Load rows written by dump_kv as the next round's history. A missing
    // file is the normal cold start; anything else wrong throws.
    void load_kv(const std::string &path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            log("--kv-warm: no %s, starting cold", path.c_str());
            return;
        }
        const auto fail = [&path](const std::string &why) {
            return std::runtime_error("--kv-warm " + path + ": " + why);
        };
        char magic[sizeof(kKVMagic)];
        in.read(magic, sizeof(magic));
        if (!in || std::memcmp(magic, kKVMagic, sizeof(magic)) != 0)
            throw fail("not a KV cache file");
        uint32_t hdr[5] = {};
        in.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        uint64_t model_bytes = 0;
        in.read(reinterpret_cast<char *>(&model_bytes), sizeof(model_bytes));
        uint32_t plen = 0;
        in.read(reinterpret_cast<char *>(&plen), sizeof(plen));
        if (plen > 4096)
            throw fail("corrupt header: model path length " +
                       std::to_string(plen));
        std::string mpath(plen, '\0');
        if (plen) in.read(&mpath[0], plen);
        const uint32_t rows = hdr[0];
        const int nlayers = static_cast<int>(hdr[1]);
        if (!in) throw fail("truncated header");
        if (rows == 0) throw fail("the file holds no rows");
        if (rows > static_cast<uint32_t>(max_kv_))
            throw fail(std::to_string(rows) + " rows exceed this --max-kv " +
                       std::to_string(max_kv_));
        if (nlayers != arch_.nlayers ||
            hdr[2] != static_cast<uint32_t>(arch_.nkv) ||
            hdr[3] != static_cast<uint32_t>(arch_.hd) ||
            hdr[4] != static_cast<uint32_t>(arch_.cache_kind))
            throw fail("was written for " + std::to_string(nlayers) +
                       " layers / " + std::to_string(hdr[2]) +
                       " kv heads / head " + std::to_string(hdr[3]) +
                       " / cache " +
                       core::elem_name(static_cast<core::ElemKind>(hdr[4])) +
                       ", this graph is different");
        if (mpath != opt_.model || model_bytes != artifact_bytes_())
            throw fail("belongs to " + mpath + " (" +
                       std::to_string(model_bytes) +
                       " bytes); re-dump it, this artifact has changed");
        if (lin_->present())
            throw fail("a linear-attention model's state is not in the file; "
                       "warm start is unsupported for it");
        const size_t row_bytes = kv_row_bytes_();
        if (row_bytes == 0)
            throw fail("no file layout for a " +
                       std::string(core::elem_name(arch_.cache_kind)) +
                       " cache");
        std::vector<uint32_t> ids(rows);
        in.read(reinterpret_cast<char *>(ids.data()),
                static_cast<std::streamsize>(rows) * 4);
        if (!in) throw fail("truncated id stream");
        const size_t layer_bytes = static_cast<size_t>(rows) * row_bytes;
        auto staging = kv_staging_(layer_bytes);
        char *mapped = static_cast<char *>(staging->getMappedMemory());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < nlayers; ++i) {
            in.read(mapped, static_cast<std::streamsize>(layer_bytes));
            if (!in) throw fail("truncated cache payload");
            const int pitch = kv_pitch_(i);
            if (static_cast<uint32_t>(pitch) < rows)
                throw fail("wants " + std::to_string(rows) + " rows but layer " +
                           std::to_string(i) + " has room for " +
                           std::to_string(pitch) + " (--max-kv)");
            transfer_rows_(i, rows, pitch, staging, /*to_device=*/true);
        }
        covered_ids_ = std::move(ids);
        covered_mm_.assign(covered_ids_.size(), 0);
        covered_spans_.clear();
        kv_->resume_from(static_cast<int>(rows));
        if (ring_) {
            // The rows landed in physical slots 0..rows-1: logical row j at
            // slot j. Without this the ring prefill sees an empty window and
            // recomputes everything the file just restored.
            kv_base_ = 0;
            kv_head_ = 0;
            kv_resident_ = static_cast<int>(rows);
        }
        kv_file_rows_ = rows;
        log("--kv-warm: %u rows (%.0f MB) resumed in %.0f ms", rows,
            static_cast<double>(layer_bytes) * nlayers / 1048576.0,
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
    }

    // ---- verify bench (llm_bench) -------------------------------------------
    // After a generate(): time a speculative-verify Run of q rows on top of
    // the covered KV, all-rows top-1 read back, for each q. The KV/state are
    // left as they were (the KV is rewound; the linear state is advanced --
    // the tokens are meaningless, only the timing counts). Needs a graph with
    // all-rows TopK (--all-logits-rows).
    void bench_verify(const std::vector<int> &qs, int reps, bool hist) {
        if (ring_) throw std::runtime_error("bench_verify: KV ring graph");
        const int past = static_cast<int>(covered_ids_.size());
        const uint32_t tok_id = covered_ids_.empty() ? 0 : covered_ids_.back();
        if (hist) rt_->set_state_history(true);
        for (int q : qs) {
            if (q <= 0) continue;
            rt_->invalidate_replay();
            const std::vector<uint32_t> qids(static_cast<size_t>(q), tok_id);
            std::vector<double> run_v, wall_v;
            const int warm = 3 + seg_tuner_.trials();
            for (int r = 0; r < reps + warm; ++r) {
                auto tw = std::chrono::steady_clock::now();
                fill_rows_(qids, past + rope_delta_, past);
                kv_->resume_from(past);
                fill_mtp_ids(rt_, cmdpool_,
                             std::vector<int64_t>(static_cast<size_t>(q), -1));
                upload_input(cmdpool_, rt_->GetInput("inputs_embeds"));
                upload_input(cmdpool_, rt_->GetInput("position_ids"));
                upload_input(cmdpool_, rt_->GetInput("attention_bias"));
                rt_->set_graph_segment(seg_tuner_.pick(q));
                auto t0 = std::chrono::steady_clock::now();
                rt_->Run();
                size_t nidx = 0;
                if (auto io = rt_->GetOutput("post_TopK1"))
                    nidx = read_int_outputs(cmdpool_, {io})[0].size();
                auto t1 = std::chrono::steady_clock::now();
                seg_tuner_.report(
                    q, std::chrono::duration<double, std::milli>(t1 - t0)
                           .count());
                if (lin_->present()) lin_->advance();
                if (r == 0 &&
                    nidx != static_cast<size_t>(q) *
                                static_cast<size_t>(std::max(1, topk_k_)))
                    std::printf("[vbench] WARN q=%d but %zu top-k entries "
                                "(graph not --all-logits-rows?)\n", q, nidx);
                if (r < warm) continue;
                run_v.push_back(
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
                wall_v.push_back(
                    std::chrono::duration<double, std::milli>(t1 - tw).count());
            }
            std::sort(run_v.begin(), run_v.end());
            std::sort(wall_v.begin(), wall_v.end());
            std::printf("[vbench] past=%d q=%d seg=%d  run median %.2f ms (min "
                        "%.2f)  wall median %.2f ms  -> %.2f ms/row\n",
                        past, q, seg_tuner_.pick(q), run_v[run_v.size() / 2],
                        run_v[0], wall_v[wall_v.size() / 2],
                        run_v[run_v.size() / 2] / q);
            std::fflush(stdout);
        }
        kv_->resume_from(past);
        if (hist) rt_->set_state_history(false);
    }

  private:
    // ---------------------------------------------------------- logging ----
    template <typename... A>
    void log(const char *fmt, A... a) const {
        std::printf("[%s] ", opt_.tag.c_str());
        if constexpr (sizeof...(A) == 0)
            std::fputs(fmt, stdout);
        else
            std::printf(fmt, a...);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }

    // ---------------------------------------------------------- loading ----
    // Layer paging (`page_policy`): planned before LoadModel from the artifact
    // alone (WeightPager's declaration half needs no runtime), attached after.
    // The bands worth keeping resident are picked LARGEST FIRST: the lm_head
    // band dwarfs a per-layer band, so keeping it costs the arena least.
    void plan_paging_() {
        const std::string &pp = opt_.page_policy;
        if (pp.empty()) return;
        std::shared_ptr<core::Runtime> no_rt;
        auto pager = std::make_unique<core::WeightPager>(no_rt, cmdpool_);
        load::VkModel artifact(opt_.model);
        pager->add_bands_from_graph(artifact, opt_.model);
        auto bands = pager->group_bytes();
        std::sort(bands.begin(), bands.end(),
                  [](const auto &a, const auto &b) {
                      return a.second > b.second;
                  });
        size_t budget = 0;
        bool do_paging = true;
        if (pp.rfind("float:", 0) == 0)
            budget = static_cast<size_t>(std::atof(pp.c_str() + 6) * 1048576.0);
        else if (pp == "all")
            budget = 0;
        else
            do_paging = false;
        if (!do_paging) return;
        size_t kept = 0, kept_n = 0;
        for (const auto &b : bands) {
            if (kept + b.second > budget) break;
            kept += b.second;
            ++kept_n;
            pager->drop_group(b.first);
        }
        if (pager->size() == 0) {
            log("paging: every band fits the %.1f MiB budget, nothing to page",
                budget / 1048576.0);
            return;
        }
        core::PagedArenaPlan plan;
        plan.names = pager->names();
        // Bands share one region; the weights INSIDE a band do not (a band is
        // paged in whole and read by one level).
        plan.share_slots = true;
        plan.slot_of = pager->slot_groups();
        rt_->set_paged_initializers(std::move(plan));
        log("paging: %zu band(s) paged (%zu weight(s)), %zu largest band(s) "
            "(%.1f MiB) kept resident",
            pager->groups().size(), pager->size(), kept_n, kept / 1048576.0);
        pager_ = std::move(pager);
    }

    void attach_paging_() {
        if (!pager_) return;
        // The callback outlives this scope (it lives in the runtime's level
        // hook): capture nothing by reference but `this`.
        pager_->attach_to(rt_, [this](const core::PageStats &s) {
            ++page_calls_;
            page_bytes_ += s.bytes;
            if (std::getenv("VKOP_SERVE_VERBOSE"))
                std::printf("[%s] page-in %zu B (host %.1f + dev %.1f ms)\n",
                            opt_.tag.c_str(), s.bytes, s.host_ms, s.device_ms);
        });
        log("paging attached: %zu band(s), arena %.1f MiB",
            pager_->groups().size(),
            rt_->paged_arena() ? rt_->paged_arena()->getSize() / 1048576.0
                               : 0.0);
    }

    static core::ElemKind parse_kind_(const std::string &s,
                                      core::ElemKind fallback) {
        using core::ElemKind;
        if (s == "fp16") return ElemKind::kFloat16;
        if (s == "bf16") return ElemKind::kBFloat16;
        if (s == "fp8e4m3") return ElemKind::kFloat8E4M3FN;
        if (s == "fp8e5m2") return ElemKind::kFloat8E5M2;
        if (s == "int4") return ElemKind::kInt4;
        if (s == "nf4") return ElemKind::kNF4;
        if (s == "nvfp4") return ElemKind::kFloat4E2M1;
        if (s == "auto") return fallback;
        throw std::runtime_error("unknown --kv-kind " + s);
    }

    // The cache dtype belongs to the artifact (the converter wires Q/DQ
    // around past/present and picks the attention shader from it), so an
    // override can only hand the kernel a differently-sized buffer.
    void apply_kv_kind_() {
        if (opt_.kv_kind == "auto") return;
        const core::ElemKind want = parse_kind_(opt_.kv_kind, arch_.cache_kind);
        if (want == arch_.cache_kind) return;
        std::string msg = "--kv-kind " + opt_.kv_kind + " but " + opt_.model +
                          " declares a " +
                          core::elem_name(arch_.cache_kind) + " cache";
        if (opt_.kv_kind_strict) {
            if (want == core::ElemKind::kFloat8E4M3FN &&
                arch_.cache_kind == core::ElemKind::kFloat16)
                msg += "; export one with llm/exporter/make_kv_variant.py --fp8";
            else
                msg += " (the cache dtype comes from the artifact, not this "
                       "flag)";
            throw std::runtime_error(msg);
        }
        std::fprintf(stderr, "[warn] %s -- using %s anyway; a mismatch misreads "
                     "the KV buffer\n", msg.c_str(), opt_.kv_kind.c_str());
        arch_.cache_kind = want;
    }

    void load_mtp_vocab_() {
        if (!rt_->GetOutput("mtp_next_sub")) return;
        std::string path = opt_.mtp_vocab;
        if (path.empty()) {
            const char *vf = std::getenv("VKOP_MTP_VOCAB");
            path = (vf && *vf) ? vf : opt_.model + ".mtp_vocab.txt";
        }
        std::ifstream in(path);
        int v;
        while (in >> v) mtp_vocab_.push_back(v);
        std::sort(mtp_vocab_.begin(), mtp_vocab_.end());
        if (mtp_vocab_.empty())
            log("MTP head emits mtp_next_sub but %s is missing: plain decode "
                "(set VKOP_MTP_VOCAB)", path.c_str());
    }

    // ---- the KV window ----
    // `requested` <= 0 is "auto": the model's native context capped by what
    // the cache may take of device memory (--kv-budget-mb, else 25% of the
    // device-local heap left after the model loaded, or 30% of the heap). An
    // explicit size is clamped to the native context. Multiples of 1024 rows.
    // `hd` is the cache tensor's last axis, i.e. slots per head-row: the head
    // dim for fp16/bf16/fp8, 9*D/8 4-bit slots for an NVFP4 cache (nibbles
    // plus block scales, see ops/Attention.hpp cache_width).
    size_t kv_row_vals_() const { return 2ull * arch_.nkv * arch_.hd; }
    // Bytes of `vals` cache slots: two per byte for the 4-bit kinds.
    size_t kv_bytes_(size_t vals) const {
        return is_half16(arch_.cache_kind)
                   ? vals * 2
                   : core::elem_bytes(arch_.cache_kind, vals);
    }
    size_t kv_row_bytes_() const {
        if (is_half16(arch_.cache_kind) ||
            arch_.cache_kind == core::ElemKind::kFloat8E4M3FN ||
            arch_.cache_kind == core::ElemKind::kFloat8E5M2 ||
            arch_.cache_kind == core::ElemKind::kFloat4E2M1)
            return kv_bytes_(kv_row_vals_());
        return 0;
    }
    size_t kv_bytes_per_row_all_layers_() const {
        const size_t layers = arch_.kv_layers.empty()
                                  ? static_cast<size_t>(arch_.nlayers)
                                  : arch_.kv_layers.size();
        return kv_bytes_(kv_row_vals_()) * layers;
    }
    double kv_memory_budget_bytes_(double budget_mb) const {
        if (budget_mb > 0) return budget_mb * 1048576.0;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{};
        bp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp{};
        mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        const bool has_budget = dev_->is_support_memory_budget();
        if (has_budget) mp.pNext = &bp;
        VulkanLib::getVulkanLib().vkGetPhysicalDeviceMemoryProperties2(
            dev_->getPhysicalDevice(), &mp);
        const auto &mem = mp.memoryProperties;
        uint32_t heap = 0;
        for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) {
            if ((mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                mem.memoryHeaps[h].size > mem.memoryHeaps[heap].size)
                heap = h;
        }
        const double size = static_cast<double>(mem.memoryHeaps[heap].size);
        if (has_budget && bp.heapBudget[heap] > bp.heapUsage[heap]) {
            const double free_b =
                static_cast<double>(bp.heapBudget[heap] - bp.heapUsage[heap]);
            log("device heap %.1f GB, budget %.1f GB, in use %.1f GB",
                size / 1e9, bp.heapBudget[heap] / 1e9,
                bp.heapUsage[heap] / 1e9);
            return 0.25 * free_b;
        }
        return 0.3 * size;
    }
    int resolve_window_(int requested, int context_length, double budget_mb) {
        constexpr int kAlign = 1024;
        const size_t row_bytes = kv_bytes_per_row_all_layers_();
        int window = requested;
        if (requested <= 0) {
            const double budget = kv_memory_budget_bytes_(budget_mb);
            const double fit =
                row_bytes ? budget / static_cast<double>(row_bytes) : 0;
            int64_t rows = static_cast<int64_t>(fit);
            if (context_length > 0 && rows > context_length)
                rows = context_length;
            rows = (rows / kAlign) * kAlign;
            if (rows < kAlign)
                throw std::runtime_error(
                    "--max-kv auto: the KV budget fits only " +
                    std::to_string(static_cast<int64_t>(fit)) +
                    " rows; pass --max-kv or --kv-budget-mb");
            window = static_cast<int>(rows);
            log("--max-kv auto: %d rows (model context %s, budget fits %lld, "
                "%.2f GB of cache)", window,
                context_length > 0 ? std::to_string(context_length).c_str()
                                   : "unknown",
                static_cast<long long>(fit),
                static_cast<double>(window) * row_bytes / 1e9);
        } else if (context_length > 0 && requested > context_length) {
            window = context_length;
            log("--max-kv %d exceeds the model's %d-token context; clamped to "
                "%d", requested, context_length, window);
        }
        return window;
    }

    // ---- KV rows <-> file ----
    // The kernel addresses cache rows at the bound buffer's pitch (its
    // allocated rows), so a layer's live rows are 2*nkv blocks `pitch` apart.
    int kv_pitch_(int layer) {
        const size_t bytes = kv_buffer_(layer)->getSize();
        const int pitch =
            static_cast<int>(bytes / kv_bytes_(kv_row_vals_()));
        if (pitch < 1)
            throw std::runtime_error("--kv-cache: " + arch_.kv_in(layer) +
                                     " has no cache buffer");
        return pitch;
    }
    std::shared_ptr<VulkanBuffer> kv_buffer_(int layer) {
        auto t = rt_->GetInput(arch_.kv_in(layer));
        if (!t)
            throw std::runtime_error("--kv-cache: no " + arch_.kv_in(layer));
        if (is_half16(arch_.cache_kind))
            return core::as_tensor<uint16_t>(t)->as_storage_buffer(dev_);
        return core::as_tensor<int8_t>(t)->as_storage_buffer(dev_);
    }
    std::shared_ptr<VulkanBuffer> kv_staging_(size_t bytes) {
        auto st = std::make_shared<VulkanBuffer>(
            dev_, bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!st->getMappedMemory())
            throw std::runtime_error("--kv-cache: staging buffer not mappable");
        return st;
    }
    // Only the live rows travel: 2*nkv ranged copies of rows*hd elements.
    void transfer_rows_(int layer, uint32_t rows, int pitch,
                        const std::shared_ptr<VulkanBuffer> &staging,
                        bool to_device) {
        auto buf = kv_buffer_(layer);
        const VkDeviceSize dev_blk = static_cast<VkDeviceSize>(
            kv_bytes_(static_cast<size_t>(pitch) * arch_.hd));
        const VkDeviceSize file_blk = static_cast<VkDeviceSize>(
            kv_bytes_(static_cast<size_t>(rows) * arch_.hd));
        auto cmd = std::make_shared<VulkanCommandBuffer>(cmdpool_);
        cmd->begin();
        if (!to_device) buf->shaderWriteBarrier(cmd->get());
        for (int b = 0; b < 2 * arch_.nkv; ++b) {
            if (to_device)
                buf->copyStageBufferToBuffer(cmd->get(), staging->getBuffer(),
                                             b * file_blk, file_blk,
                                             b * dev_blk);
            else
                buf->copyBufferToStageBuffer(cmd->get(), staging->getBuffer(),
                                             b * file_blk, file_blk,
                                             b * dev_blk);
        }
        if (to_device) buf->readBarrier(cmd->get());
        cmd->end();
        cmd->submit(dev_->getComputeQueue());
        cmd->wait();
    }
    size_t artifact_bytes_() const {
        std::ifstream f(opt_.model, std::ios::ate | std::ios::binary);
        return f ? static_cast<size_t>(f.tellg()) : 0;
    }
    // Deletes the .tmp unless the dump completed.
    struct TmpFile {
        std::string path;
        std::string tag;
        bool keep = false;
        ~TmpFile() {
            if (keep) return;
            if (::remove(path.c_str()) != 0 && errno != ENOENT)
                std::fprintf(stderr, "[%s] could not remove %s\n", tag.c_str(),
                             path.c_str());
        }
    };

    // ---------------------------------------------------------- prefill ----
    void prefill_(const Prompt &p, PrefillInfo &info) {
        const auto &ids = p.ids;
        const int L = static_cast<int>(ids.size());
        std::vector<int32_t> mtt = p.mm_types;
        mtt.resize(ids.size(), 0);
        const auto t_wall = std::chrono::steady_clock::now();
        const bool no_reuse = [] {
            const char *a = std::getenv("VKOP_NO_KV_REUSE");
            const char *b = std::getenv("VKOP_NO_PREFIX_REUSE");
            return (a && a[0] == '1') || (b && b[0] != '\0' && b[0] != '0');
        }();
        const int W = max_kv_;

        // ---- where this round resumes ----
        // P is the graph's kv_past (rows read from the cache); P_abs the
        // absolute position of the first new token. Without a ring base is
        // 0 and they are equal.
        int P = 0, P_abs = 0;
        if (ring_) {
            P = ring_resume_(p, mtt, no_reuse);
            P_abs = kv_base_ + kv_resident_;
        } else if (!no_reuse && !covered_ids_.empty()) {
            // Longest common prefix; image spans may not be cut and must be the
            // same image on both sides.
            P = reusable_prefix(covered_ids_, ids, &covered_mm_, &mtt,
                                &covered_spans_, &p.spans);
            if (const char *pd = std::getenv("VKOP_SERVE_PREFIX_DEBUG");
                pd && pd[0] != '\0' && pd[0] != '0')
                dump_prefix_debug_(ids, static_cast<size_t>(P));
        }
        // A linear state holds the END of the previous sequence, not any
        // position inside it: partial reuse means recomputing from 0.
        if (lin_->present() && P > 0 &&
            static_cast<size_t>(P) < covered_ids_.size()) {
            std::printf("[prefill] prefix %d < previous coverage %zu: linear "
                        "state cannot rewind -- full prefill\n", P,
                        covered_ids_.size());
            P = 0;
        }
        if (!ring_) P_abs = P;
        const int S = L - P_abs;
        // Until the round finishes, rows covered_ids_ claims past P may be
        // overwritten.
        prefix_trusted_ = !ring_ && static_cast<size_t>(P) >= covered_ids_.size();
        if (std::getenv("VKOP_PREFIX_TRACE"))
            std::fprintf(stderr, "[ptrace] covered=%zu incoming=%d -> P=%d S=%d "
                         "state=%d reuse_off=%d\n", covered_ids_.size(), L, P, S,
                         lin_->present() ? 1 : 0, no_reuse ? 1 : 0);
        if (P > 0)
            std::printf("[prefill] reusing %d kv positions (base=%d, abs=%d), "
                        "%d to compute (previous kv covered %zu)\n", P,
                        kv_base_, P_abs, S, covered_ids_.size());
        else if (!no_reuse && !covered_ids_.empty())
            std::printf("[prefill] no reusable prefix (previous kv covered %zu "
                        "tokens) -- full prefill\n", covered_ids_.size());

        // ---- chunks ----
        // Every chunk writes its KV rows; only the last one's logits are read.
        // The ring fixes the window start above, so P+S <= W and the loop is a
        // single pass unless VKOP_PREFILL_CHUNK forces smaller chunks.
        bool chunked = ring_ ? P + S > W : S > std::max(1, opt_.prefill_chunk);
        int C_max = ring_ ? std::max(1, W / 2) : std::max(1, opt_.prefill_chunk);
        if (const char *e = std::getenv("VKOP_PREFILL_CHUNK")) {
            const int v = std::atoi(e);
            if (v > 0) {
                C_max = v;
                chunked = S > C_max;
            }
        }
        const int n_chunks = chunked ? (S + C_max - 1) / C_max : 1;
        if (chunked)
            std::printf("[prefill] chunked: %d token(s), <= %d per chunk, %d "
                        "chunk(s)%s\n", S, C_max, n_chunks,
                        ring_ ? " (ring)" : "");

        // MRoPE positions follow the whole sequence: computed once on all of
        // `ids`, sliced per chunk, so reused rows keep their positions.
        rope_delta_ = 0;
        std::vector<int64_t> pos3_all;
        if (arch_.position_ids_dims == 3) {
            std::vector<int> span_grid;
            for (const auto &s : p.spans) {
                const auto &blk = visual_.blocks.at(static_cast<size_t>(s.block));
                span_grid.insert(span_grid.end(),
                                 {blk.grid_t, blk.grid_h, blk.grid_w});
            }
            std::vector<int8_t> amask(static_cast<size_t>(L), 1);
            const bool imgs = have_visual_ && !p.spans.empty();
            std::vector<int64_t> ids64(ids.begin(), ids.end());
            auto ri = export_::get_rope_index(
                ids64.data(), mtt.data(), amask.data(),
                imgs ? span_grid.data() : nullptr,
                imgs ? static_cast<int>(p.spans.size()) : 0, /*B=*/1, L);
            pos3_all = std::move(ri.pos_ids);
            rope_delta_ = ri.rope_delta[0];
        }

        double run_sum = 0;
        int past_len = P;
        for (int blk = 0; blk < n_chunks; ++blk) {
            const int A = chunked ? P_abs + blk * C_max : P_abs;
            const int C = chunked ? std::min(C_max, P_abs + S - A) : S;
            if (chunked && ring_) {
                // Only rows already in the ring may give way.
                const int drop = std::max(0, kv_resident_ + C - W);
                kv_head_ = (kv_head_ + drop) % W;
                kv_resident_ -= drop;
                kv_base_ += drop;
            }
            const int Pc = ring_ ? kv_resident_ : (chunked ? A : P);
            const uint32_t uC = static_cast<uint32_t>(C);

            // inputs_embeds, with image rows scattered over their placeholders
            // ([A, A+C) intersected with each span).
            const std::vector<uint32_t> chunk_ids(ids.begin() + A,
                                                  ids.begin() + A + C);
            auto emb = embed_lookup(embed_table_, chunk_ids, vocab_,
                                    arch_.hidden);
            std::vector<uint16_t> ds_chunk;
            int img_in_chunk = 0;
            for (const auto &s : p.spans)
                img_in_chunk += std::max(0, std::min(s.start + s.count, A + C) -
                                                std::max(s.start, A));
            const size_t H = static_cast<size_t>(arch_.hidden);
            if (have_visual_ && img_in_chunk > 0) {
                ds_chunk.assign(static_cast<size_t>(img_in_chunk) * H * 3, 0);
                int row = 0;
                for (const auto &s : p.spans) {
                    const int lo = std::max(s.start, A);
                    const int hi = std::min(s.start + s.count, A + C);
                    if (hi <= lo) continue;
                    const int row0 =
                        visual_.block_row0.at(static_cast<size_t>(s.block));
                    for (int j = lo; j < hi; ++j, ++row) {
                        const size_t src = static_cast<size_t>(row0 + j - s.start) * H;
                        std::memcpy(&emb[static_cast<size_t>(j - A) * H],
                                    &visual_.image_features[src],
                                    H * sizeof(uint16_t));
                        for (int d = 0; d < 3; ++d)
                            std::memcpy(
                                &ds_chunk[(static_cast<size_t>(d) * img_in_chunk + row) * H],
                                &visual_.deepstack[d][src], H * sizeof(uint16_t));
                    }
                }
            }
            fill_fp16_input(rt_, "inputs_embeds",
                            {1u, uC, static_cast<uint32_t>(arch_.hidden)},
                            emb.data());
            if (arch_.position_ids_dims == 3) {
                std::vector<int64_t> pos3(static_cast<size_t>(3) * C);
                for (int c = 0; c < 3; ++c)
                    for (int i = 0; i < C; ++i)
                        pos3[static_cast<size_t>(c) * C + i] =
                            pos3_all[static_cast<size_t>(c) * L + A + i];
                fill_i64_input(rt_, "position_ids", {3u, 1u, uC}, pos3.data());
            } else {
                std::vector<int64_t> pos(static_cast<size_t>(C));
                for (int i = 0; i < C; ++i) pos[i] = A + i;
                fill_i64_input(rt_, "position_ids", {1u, uC}, pos.data());
            }
            {
                auto ab = causal_bias(C, Pc + C);
                fill_fp16_input(rt_, "attention_bias",
                                {1u, 1u, uC, static_cast<uint32_t>(Pc + C)},
                                ab.data());
            }
            // MTP head: row j's next token is the prompt's own; the last row
            // takes its argmax (the first new token).
            {
                std::vector<int64_t> nx(static_cast<size_t>(C));
                for (int i = 0; i < C; ++i)
                    nx[i] = (A + i + 1 < L) ? static_cast<int64_t>(ids[A + i + 1])
                                            : -1;
                fill_mtp_ids(rt_, cmdpool_, nx);
            }
            if (arch_.has_deepstack) {
                for (int d = 0; d < 3; ++d) {
                    const std::string nm = "deepstack_embeds_" + std::to_string(d);
                    if (have_visual_ && img_in_chunk > 0)
                        fill_fp16_input(rt_, nm,
                                        {static_cast<uint32_t>(img_in_chunk),
                                         static_cast<uint32_t>(arch_.hidden)},
                                        &ds_chunk[static_cast<size_t>(d) *
                                                  img_in_chunk * H]);
                    else
                        fill_fp16_input(rt_, nm, dec_in_->ds_shape(),
                                        dec_in_->ds_zero().data());
                }
            }
            if (arch_.has_image_pad_mask) {
                std::vector<int8_t> mask(static_cast<size_t>(C), 0);
                for (int i = 0; i < C; ++i) mask[i] = mtt[A + i] ? 1 : 0;
                rt_->ResizeInput("image_pad_mask", {1u, uC});
                auto tg = core::as_tensor<int8_t>(rt_->GetInput("image_pad_mask"));
                if (tg->num_elements() > 0) tg->fillToCPU(mask.data());
            }

            // past: reuse keeps the rows and sets the logical kv_len; only a
            // from-scratch first chunk zeroes and uploads.
            if (Pc > 0) {
                kv_->resume_from(Pc);
            } else if (blk == 0) {
                kv_->reset_for_prefill();
                kv_->upload();
                lin_->reset();
            } else {
                kv_->resume_from(0);
            }
            if (ring_) fill_i32_input_(rt_, "kv_ring_head", kv_head_);

            upload_input(cmdpool_, rt_->GetInput("inputs_embeds"));
            upload_input(cmdpool_, rt_->GetInput("position_ids"));
            upload_input(cmdpool_, rt_->GetInput("attention_bias"));
            if (arch_.has_deepstack)
                for (int d = 0; d < 3; ++d)
                    upload_input(cmdpool_, rt_->GetInput("deepstack_embeds_" +
                                                         std::to_string(d)));
            if (arch_.has_image_pad_mask)
                upload_input(cmdpool_, rt_->GetInput("image_pad_mask"));

            // Only the last chunk's logits are read: earlier chunks drop the
            // LM head and the TopK (dependencies decide; an output a live
            // path still needs stays). VKOP_SKIP_DEAD_LOGITS=0 is the A/B arm.
            static const bool skip_dead_logits = [] {
                const char *e = std::getenv("VKOP_SKIP_DEAD_LOGITS");
                return !(e && e[0] == '0');
            }();
            if (skip_dead_logits && blk + 1 < n_chunks)
                rt_->set_unused_outputs({"logits", "post_TopK0", "post_TopK1"});
            rt_->set_graph_segment(0);   // prefill keeps the runtime default
            const double run_ms = rt_->Run();
            run_sum += run_ms;
            rt_->invalidate_replay();
            dev_->wait_all_done();
            // GPU idle: the buffer this chunk read is the one the next writes.
            if (lin_->present()) lin_->advance();
            if (ring_)
                kv_resident_ += C;
            else
                past_len = kv_->feedback();
            if (chunked)
                std::printf("[prefill] chunk %d/%d: A=%d C=%d Pc=%d -> kv=%d "
                            "(base=%d, head=%d) %.1fms\n", blk + 1, n_chunks, A,
                            C, Pc, ring_ ? kv_resident_ : A + C, kv_base_,
                            kv_head_, run_ms);
        }
        past_len_ = ring_ ? kv_resident_ : past_len;
        dec_base_ = kv_base_;
        info.L = L;
        info.reused = P;
        info.computed = S;
        info.chunks = n_chunks;
        info.run_ms = run_sum;
        info.wall_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_wall).count();
    }

    // KV ring: place this round's window and keep what the ring still holds
    // of it. Returns the rows reused (the graph's kv_past); kv_base_,
    // kv_head_ and kv_resident_ describe the window afterwards.
    //
    // A resident row is reusable only when the prompt repeats the WHOLE
    // sequence it was computed from -- its K/V depends on every earlier
    // token, those that already gave way included -- so the test is the
    // plain longest common prefix against covered_ids_. Without one the
    // window re-anchors from position 0: the old kv_base_ belongs to another
    // sequence, and keeping it would skip computing in-window rows.
    int ring_resume_(const Prompt &p, const std::vector<int32_t> &mtt,
                     bool no_reuse) {
        const int L = static_cast<int>(p.ids.size());
        const int W = max_kv_;
        // Tokens older than L-W are never in the ring nor seen by any query,
        // so they are not computed at all. An image is kept or dropped whole.
        auto window_start = [&](int floor) {
            int nb = std::max(floor, L - W);
            for (const auto &s : p.spans)
                if (s.start < nb && nb < s.start + s.count)
                    nb = s.start + s.count;
            return nb;
        };
        int match = 0;
        if (!no_reuse && kv_resident_ > 0)
            match = reusable_prefix(covered_ids_, p.ids, &covered_mm_, &mtt,
                                    &covered_spans_, &p.spans);
        const int keep_end = std::min(kv_base_ + kv_resident_, match);
        // Rows before kv_base_ are gone: a window that reuses cannot start
        // before it.
        const int nb = window_start(keep_end > kv_base_ ? kv_base_ : 0);
        if (keep_end > nb) {
            kv_head_ = (kv_head_ + (nb - kv_base_)) % W;
            kv_resident_ = keep_end - nb;
            kv_base_ = nb;
            return kv_resident_;
        }
        if (kv_resident_ > 0 && !no_reuse)
            std::printf("[prefill] ring prefix mismatch (KV covered %d..%d, "
                        "common prefix %d) -- full recompute\n", kv_base_,
                        kv_base_ + kv_resident_, match);
        kv_resident_ = 0;
        kv_head_ = 0;
        kv_base_ = window_start(0);
        return 0;
    }

    void dump_prefix_debug_(const std::vector<uint32_t> &ids, size_t match) {
        const size_t lo = match > 40 ? match - 40 : 0;
        const size_t hi =
            std::min(match + 40, std::max(covered_ids_.size(), ids.size()));
        std::fprintf(stderr, "[prefix] covered=%zu incoming=%zu match=%zu\n",
                     covered_ids_.size(), ids.size(), match);
        for (size_t i = lo; i < hi; ++i) {
            const bool ha = i < covered_ids_.size(), hb = i < ids.size();
            const uint32_t a = ha ? covered_ids_[i] : 0, b = hb ? ids[i] : 0;
            const std::string pa = ha ? tok_.id_to_piece(a, false) : "<end>";
            const std::string pb = hb ? tok_.id_to_piece(b, false) : "<end>";
            std::fprintf(stderr, "[prefix] %6zu %s %6u %-28s | %6u %-28s%s\n",
                         i, (ha && hb && a == b) ? "=" : "!", a, pa.c_str(), b,
                         pb.c_str(), i == match ? " <-- diverges" : "");
        }
        std::fflush(stderr);
    }

    // inputs_embeds / position_ids / attention_bias for q = ids.size() rows
    // at positions pos0, pos0+1, ... (every MRoPE axis alike: text rows),
    // attending to `past` cached rows plus themselves.
    void fill_rows_(const std::vector<uint32_t> &ids, int64_t pos0, int past) {
        const int q = static_cast<int>(ids.size());
        const uint32_t uq = static_cast<uint32_t>(q);
        const auto emb = embed_lookup(embed_table_, ids, vocab_, arch_.hidden);
        fill_fp16_input(rt_, "inputs_embeds",
                        {1u, uq, static_cast<uint32_t>(arch_.hidden)},
                        emb.data());
        const bool three = arch_.position_ids_dims == 3;
        std::vector<int64_t> pos(static_cast<size_t>(q) * (three ? 3 : 1));
        for (size_t i = 0; i < pos.size(); ++i)
            pos[i] = pos0 + static_cast<int64_t>(i % ids.size());
        fill_i64_input(rt_, "position_ids",
                       three ? std::vector<uint32_t>{3u, 1u, uq}
                             : std::vector<uint32_t>{1u, uq},
                       pos.data());
        const auto ab = causal_bias(q, past + q);
        fill_fp16_input(rt_, "attention_bias",
                        {1u, 1u, uq, static_cast<uint32_t>(past + q)},
                        ab.data());
    }

    static void fill_i32_input_(const std::shared_ptr<core::Runtime> &rt,
                                const std::string &name, int value) {
        auto t = rt->GetInput(name);
        if (!t) return;
        if (t->getShape() != std::vector<int>{1}) rt->ResizeInput(name, {1u});
        auto tg = core::as_tensor<int>(rt->GetInput(name));
        if (tg->num_elements() > 0) tg->fillToCPU(&value);
    }

    // ----------------------------------------------------------- picking ----
    int pick_(const SampleParams &sp) {
        const int id = sample_last_token(rt_, cmdpool_, vocab_, topk_k_,
                                         sampler_, penalised_, sp);
        if (!seen_.empty() && id >= 0 &&
            static_cast<size_t>(id) < seen_.size() && !seen_[id]) {
            seen_[id] = 1;
            penalised_.push_back(static_cast<uint32_t>(id));
        }
        return id;
    }

    // ------------------------------------------------------ MTP decoding ----
    // A graph converted with VKOP_MTP=1 (hf_builders/qwen3_5.py) carries the
    // checkpoint's multi-token-prediction head: one Run verifies
    // [cur, d1(, d2)] and yields the next drafts, so a round emits 1..1+D
    // tokens. Exact for greedy decoding only (sampling would need rejection
    // sampling); off with a ring and under VKOP_MTP=0. Anything missing at run
    // time (all-rows TopK, per-position linear-state history, the KV about to
    // fill) falls back to plain decode before any state is advanced.
    bool mtp_usable_(const SampleParams &sp) const {
        if (ring_) return false;
        if (sp.temperature > 0.0f || sp.repetition_penalty != 1.0f) return false;
        if (const char *e = std::getenv("VKOP_MTP"); e && std::strcmp(e, "0") == 0)
            return false;
        const bool sub = rt_->GetOutput("mtp_next_sub") != nullptr;
        if (!rt_->GetOutput(sub ? "mtp_next_sub" : "mtp_next")) return false;
        if (sub && mtp_vocab_.empty()) return false;
        return rt_->GetOutput("post_TopK1") != nullptr;
    }

    template <typename Emit>
    void mtp_decode_(int &next_id, std::vector<uint32_t> &out_ids, int max_new,
                     const GenHooks &hooks, GenStats &st, std::string &reason,
                     Emit &emit) {
        const bool sub = rt_->GetOutput("mtp_next_sub") != nullptr;
        const std::string sfx = sub ? "_sub" : "";
        auto o1 = rt_->GetOutput("mtp_next" + sfx);
        auto o2 = rt_->GetOutput("mtp2_next" + sfx);
        int D = o2 ? 2 : 1;
        if (const char *e = std::getenv("VKOP_MTP_DRAFTS"))
            D = std::max(0, std::min(D, std::atoi(e)));
        if (D == 0) return;
        const int K = 1 + D;
        const uint32_t uK = static_cast<uint32_t>(K);
        const int kk = std::max(1, topk_k_);   // top-k entries per row
        const std::vector<int64_t> neg(static_cast<size_t>(K), -1);
        std::vector<std::shared_ptr<core::ITensor>> outs = {
            rt_->GetOutput("post_TopK1"), o1};
        if (D == 2) outs.push_back(o2);
        auto to_tok = [&](int x) {
            if (!sub) return x;
            return (x >= 0 && x < static_cast<int>(mtp_vocab_.size()))
                       ? mtp_vocab_[x] : 0;
        };
        std::vector<int> draft(static_cast<size_t>(D));
        {
            auto rb = read_int_outputs(cmdpool_, {outs.begin() + 1, outs.end()});
            for (int j = 0; j < D; ++j)
                draft[j] = rb[j].empty() ? 0 : to_tok(rb[j].back());
        }
        const bool prof = std::getenv("VKOP_MTP_PROF") != nullptr;
        double ph[4] = {0, 0, 0, 0};
        auto lap = [&](std::chrono::steady_clock::time_point &t, int i) {
            auto n = std::chrono::steady_clock::now();
            ph[i] += std::chrono::duration<double, std::milli>(n - t).count();
            t = n;
        };
        rt_->set_state_history(true);
        bool checked = false;
        int past = past_len_;
        while (static_cast<int>(out_ids.size()) < max_new &&
               past + K <= max_kv_) {
            if (hooks.should_stop && hooks.should_stop()) {
                reason = "stop";
                break;
            }
            auto tw = std::chrono::steady_clock::now();
            auto tp = tw;
            std::vector<uint32_t> rows = {static_cast<uint32_t>(next_id)};
            for (int j = 0; j < D; ++j)
                rows.push_back(static_cast<uint32_t>(draft[j]));
            fill_rows_(rows, dec_base_ + past + rope_delta_, past);
            fill_i64_input(rt_, "mtp_ids", {1u, uK}, neg.data());
            kv_->resume_from(past);
            {
                // One submit + wait for every input; it also covers the
                // previous round's state copies.
                auto batch = std::make_shared<VulkanCommandBuffer>(cmdpool_);
                batch->begin();
                for (const char *nm : {"mtp_ids", "inputs_embeds",
                                       "position_ids", "attention_bias"})
                    upload_input(cmdpool_, rt_->GetInput(nm), batch);
                batch->end();
                batch->submit(dev_->getComputeQueue());
                batch->wait();
                if (lin_->present()) lin_->wait_pending();
                cmdpool_->getStagingBufferPool()->reset();
            }
            if (prof) lap(tp, 0);
            rt_->set_graph_segment(seg_tuner_.pick(K));
            auto t0 = std::chrono::steady_clock::now();
            rt_->Run();
            const double run_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
            if (prof) lap(tp, 1);
            auto rb = read_int_outputs(cmdpool_, outs);
            if (prof) lap(tp, 2);
            if (!checked) {
                checked = true;
                const char *why = nullptr;
                if (rb[0].size() != static_cast<size_t>(K) * kk)
                    why = "the graph keeps only the last logits row (convert "
                          "with --all-logits-rows)";
                else if (lin_->present() && !lin_->history_ready(1))
                    why = "the linear-state shaders have no per-position "
                          "history (reconvert)";
                if (why) {
                    std::printf("[mtp] plain decode: %s\n", why);
                    kv_->resume_from(past);   // nothing advanced yet
                    break;
                }
            }
            seg_tuner_.report(K, run_ms);
            auto top = [&](int r) { return rb[0][static_cast<size_t>(r) * kk]; };
            // Row i's top-1 is the target's token after row i: accept drafts
            // while they match, then the target's own token. A stop token is
            // emitted but never fed; at most max_new tokens.
            int n = 0;
            while (n < D && top(n) == draft[n]) ++n;
            for (int i = 0; i <= n; ++i)
                if (is_stop(static_cast<uint32_t>(top(i)))) {
                    n = i;
                    break;
                }
            n = std::min(n, max_new - static_cast<int>(out_ids.size()) - 1);
            for (int i = 0; i < n; ++i) ++st.mtp_accepted[i];
            StepInfo si;
            for (int i = 0; i <= n; ++i) {
                const uint32_t t = static_cast<uint32_t>(top(i));
                out_ids.push_back(t);
                si.ids.push_back(t);
                emit(t);
            }
            next_id = top(n);
            for (int j = 0; j < D; ++j)
                draft[j] = to_tok(rb[1 + j][rb[1 + j].size() - K + n]);
            const int keep = n + 1;
            if (lin_->present()) lin_->advance(keep, K, /*wait=*/false);
            past += keep;
            kv_->resume_from(past);
            if (prof) lap(tp, 3);
            const double wall_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tw)
                                       .count();
            ++st.mtp_rounds;
            st.mtp_tokens += keep;
            st.mtp_wall_ms += wall_ms;
            si.index = static_cast<int>(out_ids.size()) - 1;
            si.run_ms = run_ms;
            si.wall_ms = wall_ms;
            si.past_len = past;
            si.mtp = true;
            if (hooks.on_step) hooks.on_step(si);
            if (is_stop(static_cast<uint32_t>(next_id))) {
                reason = "stop";
                break;
            }
        }
        if (lin_->present()) lin_->wait_pending();
        rt_->set_state_history(false);
        past_len_ = past;
        st.mtp_drafts = D;
        if (prof && st.mtp_rounds)
            std::printf("[mtp-prof] per round ms: upload %.3f run %.3f readback "
                        "%.3f advance %.3f\n", ph[0] / st.mtp_rounds,
                        ph[1] / st.mtp_rounds, ph[2] / st.mtp_rounds,
                        ph[3] / st.mtp_rounds);
    }

    // ----------------------------------------------------- plain decoding ----
    template <typename Emit>
    void plain_decode_(int &next_id, std::vector<uint32_t> &out_ids,
                       int max_new, const SampleParams &sp,
                       const GenHooks &hooks, std::string &reason, Emit &emit) {
        // Host-imported decode inputs where the device allows (a prefill wider
        // than the import's capacity drops it, hence every round). Hybrid
        // models keep the batched upload; VKOP_DECODE_ZEROCOPY=1 opts in.
        {
            const char *e = std::getenv("VKOP_DECODE_ZEROCOPY");
            if (!lin_->present() || (e && std::strcmp(e, "1") == 0))
                dec_in_->install(max_kv_);
        }
        int past_len = past_len_;
        const int W = max_kv_;
        for (int step = static_cast<int>(out_ids.size()); step < max_new;
             ++step) {
            if (hooks.should_stop && hooks.should_stop()) {
                reason = "stop";
                break;
            }
            const auto t_wall = std::chrono::steady_clock::now();
            auto cur = embed_lookup(embed_table_,
                                    {static_cast<uint32_t>(next_id)}, vocab_,
                                    arch_.hidden);
            // Ring: make room for the new row by dropping the oldest (three
            // host integers move, no bytes).
            if (ring_) {
                if (past_len + 1 > W) {
                    kv_head_ = (kv_head_ + 1) % W;
                    past_len -= 1;
                    dec_base_ += 1;
                }
                kv_resident_ = past_len;
                kv_->resume_from(kv_resident_);
                fill_i32_input_(rt_, "kv_ring_head", kv_head_);
            }
            const int64_t pos =
                static_cast<int64_t>(dec_base_ + past_len) + rope_delta_;
            dec_in_->step(cur.data(), pos, past_len + 1);
            fill_mtp_ids(rt_, cmdpool_, {-1});
            rt_->set_graph_segment(seg_tuner_.pick(1));
            const auto t0 = std::chrono::steady_clock::now();
            const double ms = rt_->Run();
            const auto t1 = std::chrono::steady_clock::now();
            seg_tuner_.report(1, ms);
            next_id = pick_(sp);
            out_ids.push_back(static_cast<uint32_t>(next_id));
            // The pick read back, so the GPU is idle: fold this step's token
            // into the linear state.
            if (lin_->present()) lin_->advance();
            StepInfo si;
            si.index = step;
            si.ids = {static_cast<uint32_t>(next_id)};
            si.run_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            si.wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_wall).count();
            si.past_len = past_len;
            si.pos = pos;
            si.ring = ring_;
            if (ring_) {
                past_len += 1;
                kv_resident_ = past_len;
            } else {
                past_len = kv_->feedback();
            }
            if (hooks.on_step) hooks.on_step(si);
            if (is_stop(static_cast<uint32_t>(next_id))) {
                reason = "stop";
                break;
            }
            emit(static_cast<uint32_t>(next_id));
        }
        past_len_ = past_len;
    }

    // ------------------------------------------------------------- state ----
    EngineOptions opt_;
    std::shared_ptr<VulkanDevice> dev_;
    std::shared_ptr<VulkanCommandPool> cmdpool_;
    std::shared_ptr<core::Runtime> rt_;
    // Declared after rt_: the pager dereferences the runtime on every page-in,
    // so it must be destroyed first.
    std::unique_ptr<core::WeightPager> pager_;
    size_t page_calls_ = 0, page_bytes_ = 0;
    int last_reused_ = 0, last_computed_ = 0;
    qwen::Tokenizer tok_;
    ModelArch arch_;
    std::vector<uint16_t> embed_table_;
    int vocab_ = 0;
    int max_kv_ = 0;
    int topk_k_ = 0;
    Sampler sampler_;
    std::vector<uint32_t> penalised_;
    std::vector<uint8_t> seen_;
    std::unique_ptr<export_::KVCache> kv_;
    std::unique_ptr<export_::LinearState> lin_;
    std::unique_ptr<DecodeInputs> dec_in_;
    SegmentTuner seg_tuner_;
    std::vector<uint32_t> stop_ids_;
    std::vector<int> mtp_vocab_;
    VisualInputs visual_;
    bool have_visual_ = false;
    // What the KV holds: the previous round's prompt + the tokens it fed.
    std::vector<uint32_t> covered_ids_;
    std::vector<int32_t> covered_mm_;
    std::vector<export_::RenderedContext::Span> covered_spans_;
    bool prefix_trusted_ = true;
    size_t kv_file_rows_ = 0;
    // Decode position bookkeeping for the current round.
    int past_len_ = 0;
    int64_t rope_delta_ = 0;
    int dec_base_ = 0;
    // KV ring: logical row j lives in physical slot (kv_head + j) % W and
    // covers absolute positions [kv_base, kv_base + kv_resident).
    bool ring_ = false;
    int kv_resident_ = 0, kv_head_ = 0, kv_base_ = 0;
};

}  // namespace llm
}  // namespace vkop

#endif  // LLM_EXPORTER_DRIVER_LLM_ENGINE_HPP_
