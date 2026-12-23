// junka @ 2026
// inference_server.hpp -- the protocol half shared by llm_serve and the
// Android JNI wrapper: chat-template rendering with the previous round's ids
// spliced back, the extra stop ids an agent needs, which special tokens may
// reach the client, and when the prefix cache file gets written. Inference is
// the Engine's.
#ifndef LLM_EXPORTER_DRIVER_INFERENCE_SERVER_HPP_
#define LLM_EXPORTER_DRIVER_INFERENCE_SERVER_HPP_

#include <algorithm>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "llm_engine.hpp"

namespace vkop {
namespace llm {

// ------------------------------------------------------------- the server ----
// The protocol half: chat-template rendering with the previous round's ids
// spliced back, the extra stop ids an agent needs, which special tokens may
// reach the client, and when the prefix cache file gets written. Inference is
// the Engine's.
class InferenceServer {
  public:
    InferenceServer(const EngineOptions &o, float repetition_penalty)
        : eng_(o) {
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
    EngineStats stats() const { return eng_.stats(); }
    qwen::Tokenizer &tok() { return eng_.tok(); }
    const qwen::Tokenizer &tok() const { return eng_.tok(); }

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

    static std::vector<qwen::ChatMessage> to_chat(
        const std::vector<std::pair<std::string, std::string>> &msgs) {
        std::vector<qwen::ChatMessage> chat;
        chat.reserve(msgs.size());
        for (const auto &m : msgs) {
            qwen::ChatMessage cm;
            cm.role = m.first;
            cm.contents.push_back({/*type=*/"text", m.second});
            chat.push_back(std::move(cm));
        }
        return chat;
    }

    // Render the request's role/text pairs through the tokenizer's chat
    // template and return the token ids. The callers pass assistant turns as
    // their literal text (the HTTP layer flattens tool_use into the
    // <tool_call> text the template itself would emit), so nothing here has to
    // know about tools.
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
    std::vector<uint32_t> render(
        const std::vector<std::pair<std::string, std::string>> &msgs) const {
        std::vector<qwen::ChatMessage> chat = to_chat(msgs);
        // Splice only when every previous turn is still present unchanged:
        // then the previous round's id stream (prompt + generated tokens + the
        // turn terminator) is a literal prefix of this prompt. Anything else --
        // an edited or trimmed history -- must be rendered whole, because the
        // ids past the divergence point are not derivable from the text.
        if (!prev_turns_.empty() && prev_turns_.size() <= chat.size()) {
            bool same = true;
            for (std::size_t i = 0; i < prev_turns_.size() && same; ++i)
                same = turn_eq(prev_turns_[i], chat[i]);
            if (same) {
                std::vector<uint32_t> ids = prev_prefix_ids_;
                const std::vector<qwen::ChatMessage> rest(
                    chat.begin() + static_cast<std::ptrdiff_t>(prev_turns_.size()),
                    chat.end());
                const std::vector<uint32_t> more = tok().encode(
                    tok().apply_chat_template(rest, /*add_generation_prompt=*/true));
                ids.insert(ids.end(), more.begin(), more.end());
                return ids;
            }
        }
        const std::string text =
            tok().apply_chat_template(chat, /*add_generation_prompt=*/true);
        if (text.empty())
            throw std::runtime_error(
                "chat template produced an empty prompt (tokenizer.bin has no "
                "template?)");
        return tok().encode(text);
    }

    // Render and remember the turn list, so the next request can splice.
    std::vector<uint32_t> begin_round(
        const std::vector<std::pair<std::string, std::string>> &msgs) {
        last_render_turns_ = to_chat(msgs);
        return render(msgs);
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
        vkop::llm::Prompt p;
        p.ids = ids;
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
        if (tok().id_to_piece(id, /*skip_special=*/false).empty()) return true;
        return std::find(text_specials_.begin(), text_specials_.end(), id) !=
               text_specials_.end();
    }

  private:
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
};


}  // namespace llm
}  // namespace vkop

#endif  // LLM_EXPORTER_DRIVER_INFERENCE_SERVER_HPP_
