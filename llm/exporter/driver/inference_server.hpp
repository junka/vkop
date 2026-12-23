// junka @ 2026
// inference_server.hpp -- the protocol half shared by llm_serve and the
// Android JNI wrapper: chat-template rendering with the previous round's ids
// spliced back, the extra stop ids an agent needs, which special tokens may
// reach the client, and when the prefix cache file gets written. Inference is
// the Engine's.
//
// Image inputs: a message may be plain text or an ordered list of parts where
// each part is text or an image. Images arrive already encoded (the HTTP layer
// owns base64 decoding); the server runs the visual tower for each image and
// expands the template's image placeholders to `n_img` tokens per image, the
// same expansion llm_chat's Conversation performs, so a multimodal history is
// rendered identically whichever driver asked for it.
#ifndef LLM_EXPORTER_DRIVER_INFERENCE_SERVER_HPP_
#define LLM_EXPORTER_DRIVER_INFERENCE_SERVER_HPP_

#include <algorithm>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "llm_engine.hpp"
#include "visual_engine.hpp"

namespace vkop {
namespace llm {

// One piece of a message. Plain text (type "text") or an image whose bytes
// are the raw encoded file (PNG/JPEG/WebP) to run through the visual tower.
struct MessagePart {
    std::string type;    // "text" | "image"
    std::string text;    // type == "text"
    std::string data;    // type == "image": encoded image bytes
    std::string mime;    // type == "image": informational
};

struct ServerMessage {
    std::string role;               // "system" | "user" | "assistant" | "tool"
    std::vector<MessagePart> parts; // at least one text part for text-only turns

    // Convenience factory for the common role/text case.
    static ServerMessage text(const std::string &role, const std::string &body) {
        ServerMessage m;
        m.role = role;
        m.parts.push_back({/*type=*/"text", /*text=*/body, /*data=*/{},
                           /*mime=*/{}});
        return m;
    }
    bool has_image() const {
        for (const auto &p : parts)
            if (p.type == "image") return true;
        return false;
    }
    std::string joined_text() const {
        std::string out;
        for (const auto &p : parts) {
            if (p.type != "text") continue;
            if (!out.empty()) out += "\n";
            out += p.text;
        }
        return out;
    }
};

// ------------------------------------------------------------- the server ----
class InferenceServer {
  public:
    // `visual_vkopbin` may be empty: images are then rejected at render time
    // (a text-only model keeps working with no visual tower loaded). When it is
    // given the visual tower is loaded lazily on the first image, so a server
    // that never receives an image pays nothing for it.
    InferenceServer(const EngineOptions &o, float repetition_penalty,
                    const std::string &visual_vkopbin = "")
        : eng_(o), visual_path_(visual_vkopbin) {
        defaults_.repetition_penalty = repetition_penalty;
        // Turn boundaries the chat template's own stop list leaves out. A
        // model that writes a new turn header (<|im_start|>), the document
        // end, or a tool *result* has finished its turn: without these the
        // reply carried a literal "<|im_start|>user\n<|im_start|>assistant"
        // text block to Claude Code (seen in a real session), and a
        // hallucinated <tool_response> would be streamed as prose.
        for (const char *lit : {"<|im_start|>", "<|endoftext|>",
                                "<tool_response>", "<|user|>", "<|system|>"}) {
            const int32_t id = tok().special_token_id(lit);
            if (id >= 0) eng_.add_stop_id(static_cast<uint32_t>(id));
        }
        // Special tokens that may reach the client: the markers the HTTP layer
        // parses. Every other special id is dropped from the text (see
        // emits_text()).
        for (const char *lit : {"<tool_call>", "</tool_call>", "<think>",
                                "</think>"}) {
            const int32_t id = tok().special_token_id(lit);
            if (id >= 0) text_specials_.push_back(static_cast<uint32_t>(id));
        }
        if (!tok().chat_template().empty())
            std::printf("[serve] chat template loaded\n");
        else
            std::printf("[serve] WARNING: tokenizer has no chat template\n");
        // A --kv-warm file loaded by the engine counts as already on disk.
        kv_file_rows_ = eng_.kv_file_rows();
        std::fflush(stdout);
    }

    int max_kv() const { return eng_.max_kv(); }
    std::string device_name() const { return eng_.device_name(); }
    // Live memory / KV / prefix-reuse snapshot for the line-protocol STATS
    // command (the HTTP dashboard reads it).
    EngineStats stats() const {
        EngineStats s = eng_.stats();
        s.supports_images = supports_images();
        return s;
    }
    qwen::Tokenizer &tok() { return eng_.tok(); }
    const qwen::Tokenizer &tok() const { return eng_.tok(); }

    // Whether this server can accept images at all: a visual tower artifact
    // was configured, the tokenizer has image content placeholders, and the
    // graph declares the multimodal inputs (deepstack + image_pad_mask).
    bool supports_images() const {
        return !visual_path_.empty() &&
               tok().chat_template().content_types.count("image") != 0 &&
               eng_.supports_visual();
    }
    // Whether a visual tower artifact path was configured at all (used to
    // report the capability even before the tower is lazily loaded).
    bool visual_configured() const { return !visual_path_.empty(); }

    static bool turn_eq(const qwen::ChatMessage &a, const qwen::ChatMessage &b) {
        if (a.role != b.role || a.contents.size() != b.contents.size())
            return false;
        for (std::size_t i = 0; i < a.contents.size(); ++i) {
            if (a.contents[i].type != b.contents[i].type ||
                a.contents[i].content != b.contents[i].content)
                return false;
        }
        return true;
    }

    // A rendered round: the full prompt ids, the multimodal side of them, and
    // the turn list the next request splices onto.
    struct Round {
        std::vector<uint32_t> ids;
        std::vector<int32_t> mm_types;
        std::vector<export_::RenderedContext::Span> spans;
        std::vector<qwen::ChatMessage> turns;
    };

    // ---- text-only compatibility overloads (Android JNI) ----
    std::vector<uint32_t> render(
        const std::vector<std::pair<std::string, std::string>> &msgs) {
        return render(wrap_text(msgs));
    }
    std::vector<uint32_t> begin_round(
        const std::vector<std::pair<std::string, std::string>> &msgs) {
        return begin_round(wrap_text(msgs));
    }

    // Render the request's messages through the tokenizer's chat template and
    // return the token ids. The callers pass assistant turns as their literal
    // text (the HTTP layer flattens tool_use into the <tool_call> text the
    // template itself would emit), so nothing here has to know about tools.
    //
    // Why the previous round's ids are spliced back instead of re-tokenizing:
    // BBPE decode -> encode is not an identity. The word-start space marker is
    // dropped by decode, so re-encoding an assistant reply yields ids that
    // differ from the ones the model actually wrote. That is not a correctness
    // problem on its own (the text is the same), but it makes the prefix
    // comparison fail every round, and every round then re-prefills the whole
    // 11k-token system prompt. llm_chat sidesteps this by keeping token ids in
    // Conversation; a stateless HTTP API cannot, so the ids of the last round
    // are kept here and only the appended turns are encoded.
    //
    // Pure with respect to the splice cache: `begin_round()` is what records
    // the turn list, so a COUNT request between two GENs cannot disturb it.
    // A history containing images always renders whole (the splice cache keeps
    // text turns only); its KV prefix reuse happens in the engine instead.
    std::vector<uint32_t> render(const std::vector<ServerMessage> &msgs) {
        return build_round(msgs, /*keep_state=*/false, false).ids;
    }

    // Render and remember the turn list, so the next request can splice.
    std::vector<uint32_t> begin_round(const std::vector<ServerMessage> &msgs) {
        Round r = build_round(msgs, /*keep_state=*/true, false);
        last_render_turns_ = r.turns;
        return r.ids;
    }

    // The last rendered round (begin_round): generate_round() reads its
    // mm_types/spans so image prompts reach the engine.
    const Round &last_round() const { return last_round_; }

    // Host-only exact token count for a COUNT round: images are decoded and
    // smart-resized in host memory to learn their n_img, but the visual tower
    // is NOT run and no engine/session state is touched.
    std::vector<uint32_t> count_round(const std::vector<ServerMessage> &msgs) {
        return build_round(msgs, /*keep_state=*/false, /*dry=*/true).ids;
    }

    // Capture what the next request will splice onto. Called after generation,
    // once the engine's covered ids hold the prompt plus every token decode
    // fed back.
    //
    // `assistant_text` is the reply exactly as it was streamed to the client:
    // the client echoes that text back as the assistant turn, so it is the key
    // the next render compares against. It deliberately does not take part in
    // re-tokenization -- the ids come from prev_prefix_ids_.
    //
    // The template closes an assistant turn with the turn terminator
    // (<|im_end|>\n), which the generation loop never consumed -- it stops *on*
    // the stop token. Appending the terminator's ids therefore reproduces the
    // template's rendering of this turn exactly (both sides are special-token
    // boundaries, so no BPE merge can cross the seam).
    //
    // covered_ids() ends one token short of the reply: the round's last
    // token was never fed back. When that token is a stop token the
    // terminator below stands in for it; when the round ended on the length
    // cap or a client STOP it is ordinary reply text the client saw and will
    // echo back, so it goes into the id stream here.
    void record_turn(const std::string &assistant_text,
                     const std::vector<uint32_t> &out_ids) {
        if (last_render_turns_.empty()) return;
        prev_turns_ = last_render_turns_;
        prev_turns_.push_back(
            {"assistant", {{/*type=*/"text", assistant_text}}});
        prev_prefix_ids_ = eng_.covered_ids();
        if (!out_ids.empty() && !eng_.is_stop(out_ids.back()))
            prev_prefix_ids_.push_back(out_ids.back());
        const std::vector<uint32_t> tail = tok().encode(tok().turn_tail_literal());
        prev_prefix_ids_.insert(prev_prefix_ids_.end(), tail.begin(),
                                tail.end());
    }

    // ---- when the prefix cache file gets written ----
    // The dump only pays for its I/O when it captures work a *future* process
    // would redo, so it fires twice: after the first completed round (an
    // agent's ~11k token stable prefix) and once more at shutdown if this
    // conversation reached further than the file does. Neither may fail a
    // request: the caller catches, and dump_kv writes .tmp and renames.
    void dump_after_first_round() {
        if (!kv_dump_pending_) return;
        dump_if_longer_();
        kv_dump_pending_ = false;
    }
    void dump_on_exit() { dump_if_longer_(); }
    void set_kv_dump_path(const std::string &path) { kv_dump_path_ = path; }

    // Backend-wide defaults; a request overrides temperature/top_k/top_p only
    // when the client actually sent them.
    const SampleParams &default_params() const { return defaults_; }
    const vkop::llm::GenStats &last_stats() const { return last_stats_; }
    double last_decode_ms() const { return last_decode_ms_; }

    // Generate from an already rendered prompt. `out_ids` receives every
    // generated token. on_token fires only for tokens that belong to the text
    // (a stop token is recorded but never handed to the decoder), so the
    // caller can decode with skip_special=false and still not see <|im_end|>:
    // <tool_call> / </tool_call> are registered special tokens, and skipping
    // them would strip the markers the HTTP layer parses. `should_stop` is
    // polled between decode steps: a client that already parsed a usable tool
    // call must not pay for the rest of max_new.
    std::string generate(const std::vector<uint32_t> &ids, int max_new,
                         std::vector<uint32_t> &out_ids,
                         const std::function<void(uint32_t)> &on_token,
                         const SampleParams &sp,
                         const std::function<bool()> &should_stop = nullptr) {
        return generate_impl(ids, {}, {}, max_new, out_ids, on_token, sp,
                             should_stop);
    }

    // As generate(), using the multimodal part of the round begin_round() just
    // rendered (image spans + mm types). Callers that sent images must use
    // this one; text-only rounds have empty vectors anyway.
    std::string generate_round(const std::vector<uint32_t> &ids, int max_new,
                               std::vector<uint32_t> &out_ids,
                               const std::function<void(uint32_t)> &on_token,
                               const SampleParams &sp,
                               const std::function<bool()> &should_stop = nullptr) {
        const Round &r = last_round_;
        return generate_impl(ids, r.mm_types, r.spans, max_new, out_ids,
                             on_token, sp, should_stop);
    }

    void reset() {
        eng_.reset();
        invalidate_prefix_state();
    }

    // A round that threw after its prefill started leaves cache rows that
    // belong to neither the old stream nor the new one; the whole prefix claim
    // goes, and the next round re-prefills from row 0. The cache FILE is not
    // touched -- its rows still are what its own id stream produced.
    void invalidate_prefix_state() {
        eng_.invalidate_prefix_state();
        prev_turns_.clear();
        prev_prefix_ids_.clear();
        last_render_turns_.clear();
    }
    bool prefix_trusted() const { return eng_.prefix_trusted(); }

    // Whether a generated (non-stop) token belongs in the reply text. Decoding
    // runs with skip_special=false so the tool-call markers survive, which
    // also let every other control token (<|vision_start|>, <|image_pad|>,
    // ...) through as literal text. Only the allow-listed markers pass.
    bool emits_text(uint32_t id) const {
        if (!tok().id_to_piece(id, /*skip_special=*/true).empty()) return true;
        if (!tok().id_to_piece(id, /*skip_special=*/false).empty()) return true;
        return std::find(text_specials_.begin(), text_specials_.end(), id) !=
               text_specials_.end();
    }

  private:
    static std::vector<ServerMessage> wrap_text(
        const std::vector<std::pair<std::string, std::string>> &msgs) {
        std::vector<ServerMessage> out;
        out.reserve(msgs.size());
        for (const auto &m : msgs) out.push_back(ServerMessage::text(m.first, m.second));
        return out;
    }

    std::string generate_impl(
        const std::vector<uint32_t> &ids, const std::vector<int32_t> &mm_types,
        const std::vector<export_::RenderedContext::Span> &spans, int max_new,
        std::vector<uint32_t> &out_ids,
        const std::function<void(uint32_t)> &on_token, const SampleParams &sp,
        const std::function<bool()> &should_stop) {
        vkop::llm::Prompt p;
        p.ids = ids;
        p.mm_types = mm_types;
        p.spans = spans;
        vkop::llm::GenHooks hooks;
        hooks.on_token = on_token;
        hooks.should_stop = should_stop;
        static const bool verbose = std::getenv("VKOP_SERVE_VERBOSE") != nullptr;
        if (verbose)
            hooks.on_step = [](const vkop::llm::StepInfo &si) {
                std::printf("[serve] r%d %.0fms past=%d -> %u%s\n", si.index,
                            si.run_ms, si.past_len, si.ids.back(),
                            si.mtp ? " (mtp)" : "");
                std::fflush(stdout);
            };
        vkop::llm::GenStats st;
        const auto t_wall = std::chrono::steady_clock::now();
        const std::string reason = eng_.generate(p, max_new, out_ids, sp, hooks, &st);
        last_stats_ = st;
        const double wall_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_wall)
                                   .count();
        last_decode_ms_ = wall_ms > st.prefill.wall_ms
                              ? wall_ms - st.prefill.wall_ms
                              : 0.0;
        std::printf("[serve] prefill L=%d (reuse %d, %d chunk(s)) %.0fms total, "
                    "run %.0fms -> %d\n", st.prefill.L, st.prefill.reused,
                    st.prefill.chunks, st.prefill.wall_ms, st.prefill.run_ms,
                    st.prefill.first);
        if (st.mtp_rounds)
            std::printf("[serve] mtp: drafts=%d rounds=%d tokens=%d (%.2f/round) "
                        "%.2f ms/token\n", st.mtp_drafts, st.mtp_rounds,
                        st.mtp_tokens,
                        static_cast<double>(st.mtp_tokens) / st.mtp_rounds,
                        st.mtp_wall_ms / st.mtp_tokens);
        std::fflush(stdout);
        return reason;
    }

    // The full render path. Text-only histories can splice on the previous
    // round's ids (see render()'s comment); a history with any image renders
    // through the chat template with image placeholders expanded to n_img
    // tokens, producing spans + mm_types alongside the ids.
    Round build_round(const std::vector<ServerMessage> &msgs, bool keep_state,
                      bool dry) {
        Round r;
        for (const auto &m : msgs)
            for (const auto &p : m.parts)
                if (p.type != "text" && p.type != "image")
                    throw std::runtime_error("unsupported message part type: " +
                                             p.type);

        const bool any_image = std::any_of(
            msgs.begin(), msgs.end(),
            [](const ServerMessage &m) { return m.has_image(); });
        if (any_image) {
            if (!supports_images())
                throw std::runtime_error(
                    "this server has no vision tower (start it with --visual "
                    "pointing at visual.vkopbin) or the model is text-only");
            build_image_round(msgs, r, dry);
            if (dry) return r;
            // Image histories are always rendered whole; do not let a stale
            // text splice state splice around the image turn.
            last_render_turns_.clear();
            last_round_ = r;
            return r;
        }
        // Text-only: the image features of an earlier image session are no
        // longer referenced by this prompt; drop them so the next image does
        // not mix rows from two sessions.
        if (!dry && eng_.has_visual()) eng_.clear_visual();

        auto chat = to_chat(msgs);
        r.turns = chat;
        // Splice only when every previous turn is still present unchanged:
        // then the previous round's id stream (prompt + generated tokens + the
        // turn terminator) is a literal prefix of this prompt. Anything else --
        // an edited or trimmed history -- must be rendered whole, because the
        // ids past the divergence point are not derivable from the text.
        if (keep_state && !prev_turns_.empty() &&
            prev_turns_.size() <= chat.size()) {
            bool same = true;
            for (std::size_t i = 0; i < prev_turns_.size() && same; ++i)
                same = turn_eq(prev_turns_[i], chat[i]);
            if (same) {
                r.ids = prev_prefix_ids_;
                const std::vector<qwen::ChatMessage> rest(
                    chat.begin() + static_cast<std::ptrdiff_t>(prev_turns_.size()),
                    chat.end());
                const std::vector<uint32_t> more = tok().encode(
                    tok().apply_chat_template(rest, /*add_generation_prompt=*/true));
                r.ids.insert(r.ids.end(), more.begin(), more.end());
                if (!dry) last_round_ = r;
                return r;
            }
        }
        const std::string text =
            tok().apply_chat_template(chat, /*add_generation_prompt=*/true);
        if (text.empty())
            throw std::runtime_error(
                "chat template produced an empty prompt (tokenizer.bin has no "
                "template?)");
        r.ids = tok().encode(text);
        if (!dry) last_round_ = r;
        return r;
    }

    // Render a history that contains images: encode each image part through
    // the visual tower (session cache by content hash), register every image
    // as an ImageBlock in message order, render the whole history through the
    // chat template (image parts become the template's placeholder), then
    // expand each placeholder token to the block's n_img tokens, exactly as
    // HF's processor and llm_chat's Conversation do.
    void build_image_round(const std::vector<ServerMessage> &msgs, Round &r,
                           bool dry) {
        if (!dry && !visual_)
            visual_ = std::make_unique<VisualEngine>(eng_.cmdpool(), visual_path_);
        vkop::llm::VisualInputs vin;
        int total_img = 0;
        std::vector<export_::ImageBlock> blocks;
        for (const auto &m : msgs) {
            if (m.role != "user") continue;
            for (const auto &p : m.parts) {
                if (p.type != "image") continue;
                if (dry) {
                    // Count only: host decode + smart_resize tells us the grid
                    // and n_img without running the visual tower.
                    auto pr = export_::preprocess_image_bytes(p.data);
                    if (pr.pixel_values_fp16.empty())
                        throw std::runtime_error(
                            "image could not be preprocessed (bad aspect ratio "
                            "or size)");
                    const int n_img =
                        pr.seq_len / (export_::kMerge * export_::kMerge);
                    blocks.push_back({n_img, pr.grid_t, pr.grid_h, pr.grid_w,
                                      fnv1a64(p.data)});
                    total_img += n_img;
                    continue;
                }
                const VisualFeatures vf = encode_cached(p);
                vin.block_row0.push_back(total_img);
                vin.image_features.insert(vin.image_features.end(),
                                          vf.image_features.begin(),
                                          vf.image_features.end());
                for (int d = 0; d < 3; ++d)
                    vin.deepstack[d].insert(vin.deepstack[d].end(),
                                            vf.deepstack[d].begin(),
                                            vf.deepstack[d].end());
                blocks.push_back({vf.n_img, vf.grid_t, vf.grid_h, vf.grid_w,
                                  fnv1a64(p.data)});
                total_img += vf.n_img;
            }
        }
        if (!dry) {
            // The blocks are part of the visual inputs the engine scatters
            // from, and the spans below carry the block index + content hash.
            vin.blocks = blocks;
            eng_.set_visual(std::move(vin));
            // The text-splice cache cannot describe an image history: drop it
            // so a later text-only request never splices onto pre-image ids.
            prev_turns_.clear();
            prev_prefix_ids_.clear();
        }

        auto chat = to_chat(msgs);
        const std::string text =
            tok().apply_chat_template(chat, /*add_generation_prompt=*/true);
        if (text.empty())
            throw std::runtime_error(
                "chat template produced an empty prompt (tokenizer.bin has no "
                "template?)");
        const std::vector<uint32_t> raw = tok().encode(text);
        const int32_t pad = tok().image_pad_token_id();
        const uint32_t pad_id = pad < 0 ? 0u : static_cast<uint32_t>(pad);
        int placeholders = 0;
        for (uint32_t id : raw)
            if (pad_id && id == pad_id) ++placeholders;
        if (placeholders != static_cast<int>(blocks.size()))
            throw std::runtime_error(
                "chat template rendered " + std::to_string(placeholders) +
                " image placeholder(s) for a prompt carrying " +
                std::to_string(blocks.size()) + " image(s)");

        r.ids.reserve(raw.size() + static_cast<size_t>(total_img));
        size_t next_block = 0;
        for (uint32_t id : raw) {
            if (pad_id && id == pad_id && next_block < blocks.size()) {
                const export_::ImageBlock &b = blocks[next_block];
                r.spans.push_back({static_cast<int>(r.ids.size()), b.n_img,
                                   static_cast<int>(next_block), b.hash});
                for (int k = 0; k < b.n_img; ++k) r.ids.push_back(pad_id);
                ++next_block;
            } else {
                r.ids.push_back(id);
            }
        }
        r.mm_types.assign(r.ids.size(), 0);
        for (const auto &s : r.spans)
            for (int i = 0; i < s.count; ++i) r.mm_types[s.start + i] = 1;
        r.turns.clear();
    }

    static std::vector<qwen::ChatMessage> to_chat(
        const std::vector<ServerMessage> &msgs) {
        std::vector<qwen::ChatMessage> chat;
        chat.reserve(msgs.size());
        for (const auto &m : msgs) {
            qwen::ChatMessage cm;
            cm.role = m.role;
            for (const auto &p : m.parts) {
                if (p.type == "text")
                    cm.contents.push_back({/*type=*/"text", p.text});
                else if (p.type == "image")
                    cm.contents.push_back({/*type=*/"image", ""});
            }
            chat.push_back(std::move(cm));
        }
        return chat;
    }

    // Encode one image, reusing features when the same bytes were already
    // encoded in this session (a client resends the whole history every round,
    // so only a new image pays the tower). The cache is bounded: a long
    // session that keeps changing images must not grow host memory forever.
    VisualFeatures encode_cached(const MessagePart &p) {
        const uint64_t hash = fnv1a64(p.data);
        for (const auto &e : image_cache_)
            if (e.hash == hash) return e.features;
        VisualFeatures vf = visual_->run_encoded(
            p.data, p.mime.empty() ? "image" : p.mime);
        static const size_t kMaxCachedImages = 16;
        while (image_cache_.size() >= kMaxCachedImages)
            image_cache_.erase(image_cache_.begin());
        image_cache_.push_back({hash, vf});
        return vf;
    }

    static uint64_t fnv1a64(const std::string &s) {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ull;
        }
        return h;
    }

    // Skip the write when the KV does not cover more than the file already
    // does: a round served entirely from --kv-warm leaves both equal.
    void dump_if_longer_() {
        if (kv_dump_path_.empty()) return;
        if (eng_.covered_ids().size() <= kv_file_rows_) return;
        eng_.dump_kv(kv_dump_path_);
        kv_file_rows_ = eng_.kv_file_rows();
    }

    Engine eng_;
    SampleParams defaults_;
    vkop::llm::GenStats last_stats_;
    double last_decode_ms_ = 0.0;
    std::vector<uint32_t> text_specials_;
    std::string kv_dump_path_;
    size_t kv_file_rows_ = 0;
    bool kv_dump_pending_ = true;
    // The turn list of the last request and the exact id stream its KV holds
    // (prompt + the tokens decode fed back + the assistant turn's terminator).
    std::vector<qwen::ChatMessage> prev_turns_;
    std::vector<uint32_t> prev_prefix_ids_;
    std::vector<qwen::ChatMessage> last_render_turns_;
    Round last_round_;
    // Vision tower, loaded lazily on the first image request.
    std::string visual_path_;
    std::unique_ptr<VisualEngine> visual_;
    struct CachedImage {
        uint64_t hash = 0;
        VisualFeatures features;
    };
    std::vector<CachedImage> image_cache_;
};


}  // namespace llm
}  // namespace vkop

#endif  // LLM_EXPORTER_DRIVER_INFERENCE_SERVER_HPP_
