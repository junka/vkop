// junka @ 2026
// llm_serve —— llm.vkopbin 的行协议推理服务端（供 Python 的 HTTP 层驱动）。
//
// 为什么是行协议而不是 HTTP：JSON、Anthropic schema、SSE、tool_use 解析都在
// Python 侧做（那里有标准库，改起来不用重编）。这里只负责「一段 ChatML 文本进，
// 一段 token 出」，于是协议只需要 role/text 对，text 用 base64 传，彻底避开
// 转义与编码问题。
//
// 协议（每行一帧，从 --rpc-in 读，往 --rpc-out 写）：
//   请求                                    响应
//   HELLO                              →  READY <abi> <max_kv>
//   COUNT <id> <nmsg>                    → COUNTED <id> <tokens>
//     <role>\n<text-b64>\n  × nmsg
//   GEN <id> <max_new> <nmsg>            → TOKENS_IN <id> <n>
//     <role>\n<text-b64>\n  × nmsg       → DELTA <id> <text-b64>   (0..N 次)
//     [temperature top_k top_p]          → DONE <id> <stop_reason> <n_out>
//       三个采样参数可省略；负值＝客户端没传，用后端默认（贪心）。
//   出错                                 → ERROR <id> <msg-b64>
//   STOP <id>                          → （无独立响应；本轮以 DONE 收尾）
//     生成期间唯一可发的行：客户端已从流里解析出可用的 tool call，
//     不必再为剩下的 max_new 付 GPU 时间。decode 每步之间轮询一次。
//     只认本轮 id（或不带 id）的 STOP；轮次已结束后才到的 STOP 静默丢弃，
//     不回 ERROR —— 否则那条 ERROR 会被客户端当成下一个请求的回复。
//   RESET                              → OK
//   BYE                                → BYE
//
// stop_reason: "stop"（命中停止符或收到 STOP）/ "length"（max_new 用尽）。
//
// 与 llm_chat 的关系：推理全部在 llm_engine.hpp 的 vkop::llm::Engine 里（加载、
// 前缀复用、分块 prefill、MTP 投机解码、采样、线性状态、KV 窗口、磁盘前缀缓存、
// 权重分页），两个驱动只是前端。这里只剩协议：渲染/拼接 chat template、流式
// UTF-8 delta、STOP 轮询、缓存文件的写入时机。仍不带滑窗环（环图照样能跑，
// 但服务端的前缀拼接假设 KV 从 0 行开始）。
//
// Chunked prefill (--prefill-chunk) and the on-disk prefix cache (--kv-warm /
// --kv-dump, see dump_kv()) are the two performance layers that did get wired
// up here, because without them an agent's ~11k token prompt is unusable: the
// chunk keeps one dispatch's logits buffer inside VRAM, the file keeps the
// prefix it produced across processes.
//
// Build: `make llm_serve`（ENABLE_LLM_CHAT 打开时一起构建）。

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
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#include <poll.h>
#endif

#include <fcntl.h>

#include "llm_engine.hpp"

using qwen::Tokenizer;
using vkop::llm::Engine;
using vkop::llm::EngineOptions;
using vkop::llm::SampleParams;

namespace {

// ---------------------------------------------------------- platform I/O ----
// ucrt's _read/_write take an unsigned count where POSIX takes size_t;
// keep each platform's own type so a transfer is never narrowed.
#ifdef _WIN32
using io_count_t = unsigned;
// True when a read would not block. The CRT has no non-blocking read on a pipe
// fd, but PeekNamedPipe reports the bytes waiting in the anonymous pipe the
// parent handed us.
inline bool os_readable(int fd) {
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    DWORD avail = 0;
    if (h == INVALID_HANDLE_VALUE) return false;
    return PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr) && avail > 0;
}
#else
using io_count_t = std::size_t;
inline bool os_readable(int fd) {
    struct pollfd p = {fd, POLLIN, 0};
    return ::poll(&p, 1, 0) > 0 && (p.revents & POLLIN) != 0;
}
#endif

// ---------------------------------------------------------------- base64 ----
const char kB64[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string b64_encode(const std::string &in) {
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    std::size_t i = 0;
    while (i + 2 < in.size()) {
        uint32_t v = (static_cast<uint8_t>(in[i]) << 16) |
                     (static_cast<uint8_t>(in[i + 1]) << 8) |
                     static_cast<uint8_t>(in[i + 2]);
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(kB64[(v >> 6) & 63]);
        out.push_back(kB64[v & 63]);
        i += 3;
    }
    const std::size_t left = in.size() - i;
    if (left == 1) {
        uint32_t v = static_cast<uint8_t>(in[i]) << 16;
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back('=');
        out.push_back('=');
    } else if (left == 2) {
        uint32_t v = (static_cast<uint8_t>(in[i]) << 16) |
                     (static_cast<uint8_t>(in[i + 1]) << 8);
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(kB64[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

std::string b64_decode(const std::string &in) {
    static int8_t rev[256];
    static bool init = false;
    if (!init) {
        std::memset(rev, -1, sizeof(rev));
        for (int i = 0; i < 64; ++i) rev[static_cast<uint8_t>(kB64[i])] = i;
        init = true;
    }
    std::string out;
    out.reserve(in.size() / 4 * 3);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : in) {
        const int v = rev[ch];
        if (v < 0) break;  // '=' or garbage terminates the group
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

// ----------------------------------------------------------- line reader ----
// Buffered read() over a raw fd: the protocol is line based and the responses
// must not interleave with the model's chatty stdout, so we never mix FILE*.
class LineReader {
  public:
    explicit LineReader(int fd) : fd_(fd) {}
    bool getline(std::string &out) {
        out.clear();
        for (;;) {
            const std::size_t nl = buf_.find('\n', pos_);
            if (nl != std::string::npos) {
                out.assign(buf_, pos_, nl - pos_);
                pos_ = nl + 1;
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            if (pos_ > 0) {
                buf_.erase(0, pos_);
                pos_ = 0;
            }
            char tmp[65536];
            const auto n = ::read(fd_, tmp, static_cast<io_count_t>(sizeof(tmp)));
            if (n <= 0) return false;
            buf_.append(tmp, static_cast<std::size_t>(n));
        }
    }

    // True once a STOP for request `id` (or a bare STOP) has arrived, without
    // blocking. A STOP naming another request is stale -- the client sent it
    // as that round was already finishing -- and is dropped. Any other line
    // is left buffered for getline(): the main loop still has to see it.
    // Called between decode steps, where a blocking read would stall the
    // round until the client sent something it has no reason to send.
    bool poll_stop(const std::string &id) {
        for (;;) {
            const std::size_t nl = buf_.find('\n', pos_);
            if (nl != std::string::npos) {
                std::string line(buf_, pos_, nl - pos_);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!is_stop_line(line)) return false;
                pos_ = nl + 1;
                if (line == "STOP" || line.compare(5, std::string::npos, id) == 0)
                    return true;
                continue;   // a stale STOP for an earlier request
            }
            if (pos_ > 0) {
                buf_.erase(0, pos_);
                pos_ = 0;
            }
            if (!os_readable(fd_)) return false;
            char tmp[4096];
            const auto n = ::read(fd_, tmp, static_cast<io_count_t>(sizeof(tmp)));
            if (n <= 0) return false;
            buf_.append(tmp, static_cast<std::size_t>(n));
        }
    }

    static bool is_stop_line(const std::string &line) {
        return line == "STOP" || line.compare(0, 5, "STOP ") == 0;
    }

  private:
    int fd_;
    std::string buf_;
    std::size_t pos_ = 0;
};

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
    Tokenizer &tok() { return eng_.tok(); }
    const Tokenizer &tok() const { return eng_.tok(); }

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
        const std::string reason = eng_.generate(p, max_new, out_ids, sp, hooks, &st);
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

void emit(int fd, const std::string &line) {
    std::string s = line;
    s.push_back('\n');
    const char *p = s.data();
    size_t left = s.size();
    while (left > 0) {
        const auto n = ::write(fd, p, static_cast<io_count_t>(left));
        if (n <= 0) return;
        p += n;
        left -= static_cast<size_t>(n);
    }
}

const char *kUsage =
    "usage: %s <llm.vkopbin> <embed_tokens.bin> <tokenizer.bin> "
    "[--max-kv N|auto] [--context-length N] [--kv-budget-mb MB] [--kv-kind {auto,fp16,fp8e4m3,fp8e5m2,int4,nf4,nvfp4}] "
    "[--prefill-chunk N] [--kv-warm FILE] [--kv-dump FILE] "
    "[--page-weights {all|float:MiB|none}] "
    "[--repetition-penalty F] [--seed N] [--sample-topk K] "
    "[--rpc-in FD] [--rpc-out FD]\n"
    "\n"
    "  --page-weights  stream the single-consuming-level weights from the\n"
    "                  artifact through one shared VRAM arena instead of\n"
    "                  keeping them all resident. It buys VRAM with speed:\n"
    "                  every paged band is re-read on every token, and a\n"
    "                  shared slot settles the device before each page-in\n"
    "                  (measured on 2B: 5174 -> 2494 MiB resident, prefill\n"
    "                  103 -> 2733 ms). Prefer float:MiB with a budget that\n"
    "                  keeps most of the model resident over `all`.\n"
    "                  all        page every pageable weight (smallest VRAM)\n"
    "                  float:MiB  keep the largest bands resident up to this\n"
    "                             budget, page the rest\n"
    "                  none       off (default: every weight resident)\n";

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, kUsage, argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string embed_path = argv[2];
    const std::string tok_path = argv[3];
    int max_kv = 8192;   // 0 = auto (see resolve_window_)
    int context_length = 0;
    double kv_budget_mb = 0;
    int prefill_chunk = vkop::llm::kDefaultPrefillChunk;
    int sample_topk = vkop::llm::kDefaultSampleTopK;
    if (const char *e = std::getenv("VKOP_SAMPLE_TOPK")) sample_topk = std::atoi(e);
    int rpc_in = 3, rpc_out = 4;
    std::string kv_kind = "auto";
    std::string kv_warm, kv_dump;
    // "" = paging off (the historical behaviour, every weight resident).
    std::string page_policy;
    float repetition_penalty = 1.0f;
    uint64_t seed = 0;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--max-kv" && i + 1 < argc) {
            const std::string v = argv[++i];
            max_kv = (v == "auto") ? 0 : std::atoi(v.c_str());
            if (v != "auto" && max_kv <= 0) {
                std::fprintf(stderr, "[serve] --max-kv must be > 0 or auto\n");
                return 1;
            }
        }
        else if (a == "--context-length" && i + 1 < argc)
            context_length = std::atoi(argv[++i]);
        else if (a == "--kv-budget-mb" && i + 1 < argc)
            kv_budget_mb = std::atof(argv[++i]);
        else if (a == "--kv-kind" && i + 1 < argc) kv_kind = argv[++i];
        else if (a == "--page-weights" && i + 1 < argc) page_policy = argv[++i];
        else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::atoi(argv[++i]);
        else if (a == "--kv-warm" && i + 1 < argc) kv_warm = argv[++i];
        else if (a == "--kv-dump" && i + 1 < argc) kv_dump = argv[++i];
        else if (a == "--repetition-penalty" && i + 1 < argc)
            repetition_penalty = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--sample-topk" && i + 1 < argc)
            sample_topk = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc)
            seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--rpc-in" && i + 1 < argc) rpc_in = std::atoi(argv[++i]);
        else if (a == "--rpc-out" && i + 1 < argc) rpc_out = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            std::fprintf(stderr, kUsage, argv[0]);
            return 1;
        }
    }

#ifdef _WIN32
    // The parent passes HANDLE values here, not CRT fds: Windows has no
    // pass_fds, so it marks the pipe ends inheritable and sends the handles.
    rpc_in = _open_osfhandle(static_cast<intptr_t>(rpc_in), _O_RDONLY);
    rpc_out = _open_osfhandle(static_cast<intptr_t>(rpc_out), _O_WRONLY);
    if (rpc_in < 0 || rpc_out < 0) {
        std::fprintf(stderr, "[serve] cannot wrap the inherited RPC handles\n");
        return 1;
    }
#endif

    // The fds may be anything the parent handed us; the loop is synchronous,
    // so a single request at a time is the contract.
    std::unique_ptr<InferenceServer> srv;
    try {
        EngineOptions eo;
        eo.model = model_path;
        eo.embed = embed_path;
        eo.tokenizer = tok_path;
        eo.max_kv = max_kv;
        eo.context_length = context_length;
        eo.kv_budget_mb = kv_budget_mb;
        eo.kv_kind = kv_kind;
        eo.kv_kind_strict = true;
        eo.prefill_chunk = prefill_chunk;
        eo.sample_topk = sample_topk;
        eo.seed = seed;
        eo.rewind_rng_per_round = true;
        eo.page_policy = page_policy;
        eo.kv_warm = kv_warm;
        eo.tag = "serve";
        srv = std::make_unique<InferenceServer>(eo, repetition_penalty);
        srv->set_kv_dump_path(kv_dump);
    } catch (const std::exception &e) {
        emit(rpc_out, std::string("FATAL ") + b64_encode(e.what()));
        std::fprintf(stderr, "[serve] startup failed: %s\n", e.what());
        return 1;
    }
    // READY <abi> <window>: the second field is the KV window actually held
    // (after --max-kv auto / clamping); older HTTP layers read only the first.
    const std::string ready = "READY 3 " + std::to_string(srv->max_kv());
    emit(rpc_out, ready);

    LineReader in(rpc_in);
    std::string line;
    while (in.getline(line)) {
        if (line.empty()) continue;
        // Command word is everything up to the first space.
        const size_t sp = line.find(' ');
        const std::string cmd = line.substr(0, sp);
        std::vector<std::string> args;
        {
            size_t pos = sp == std::string::npos ? line.size() : sp + 1;
            while (pos < line.size()) {
                const size_t nx = line.find(' ', pos);
                args.push_back(line.substr(pos, nx == std::string::npos
                                                    ? std::string::npos
                                                    : nx - pos));
                if (nx == std::string::npos) break;
                pos = nx + 1;
            }
        }
        if (cmd == "BYE") {
            // One last write if this conversation got further than the file:
            // cheap here, and the next session starts that much deeper into its
            // own prefix.
            try {
                srv->dump_on_exit();
            } catch (const std::exception &e) {
                std::fprintf(stderr, "[serve] %s\n", e.what());
                std::fflush(stderr);
            }
            emit(rpc_out, "BYE");
            break;
        }
        if (cmd == "HELLO") { emit(rpc_out, ready); continue; }
        // STOP has no response of its own. One read here arrived after its
        // round had already ended (the client's stop() raced the DONE):
        // answering it with an ERROR would be read as the reply to the
        // client's NEXT request and fail that one instead.
        if (cmd == "STOP") continue;
        if (cmd == "RESET") {
            try { srv->reset(); emit(rpc_out, "OK"); }
            catch (const std::exception &e) {
                emit(rpc_out, "ERROR 0 " + b64_encode(e.what()));
            }
            continue;
        }
        if (cmd != "GEN" && cmd != "COUNT") {
            emit(rpc_out, "ERROR 0 " + b64_encode("unknown command: " + cmd));
            continue;
        }
        // args: <id> [max_new] <nmsg> [temperature top_k top_p]
        const std::string id = args.empty() ? "0" : args[0];
        int max_new = 64;
        size_t nmsg = 0;
        // Negative means the client never sent the parameter, so the backend
        // default stands -- which is greedy.
        float req_temp = -1.0f, req_top_p = -1.0f;
        int req_top_k = -1;
        if (cmd == "GEN") {
            if (args.size() < 3) {
                emit(rpc_out, "ERROR " + id + " " +
                                  b64_encode("GEN needs <id> <max_new> <nmsg>"));
                continue;
            }
            max_new = std::atoi(args[1].c_str());
            nmsg = static_cast<size_t>(std::atoi(args[2].c_str()));
            if (args.size() > 3)
                req_temp = static_cast<float>(std::atof(args[3].c_str()));
            if (args.size() > 4) req_top_k = std::atoi(args[4].c_str());
            if (args.size() > 5)
                req_top_p = static_cast<float>(std::atof(args[5].c_str()));
        } else {
            if (args.size() < 2) {
                emit(rpc_out, "ERROR " + id + " " +
                                  b64_encode("COUNT needs <id> <nmsg>"));
                continue;
            }
            nmsg = static_cast<size_t>(std::atoi(args[1].c_str()));
        }

        std::vector<std::pair<std::string, std::string>> msgs;
        msgs.reserve(nmsg);
        bool framing_ok = true;
        for (size_t k = 0; k < nmsg; ++k) {
            std::string role, text;
            if (!in.getline(role) || !in.getline(text)) {
                framing_ok = false;
                break;
            }
            msgs.emplace_back(std::move(role), b64_decode(text));
        }
        if (!framing_ok) {
            emit(rpc_out, "ERROR " + id + " " + b64_encode("truncated message block"));
            break;  // the stream is desynchronised; nothing can be trusted after
        }

        try {
            // begin_round, not render: it also remembers the turn list, which
            // is what record_turn() below splices from. COUNT must not touch
            // that state (it is a different request that never generates).
            std::vector<uint32_t> ids =
                cmd == "GEN" ? srv->begin_round(msgs) : srv->render(msgs);
            if (cmd == "COUNT") {
                emit(rpc_out, "COUNTED " + id + " " + std::to_string(ids.size()));
                continue;
            }
            emit(rpc_out, "TOKENS_IN " + id + " " + std::to_string(ids.size()));

            // Streaming deltas: emit_delta turns the accumulated id list into
            // well-formed UTF-8 increments, holding a split codepoint back
            // until its remaining bytes arrive. The callback owns the id
            // stream it feeds the decoder, so generate() only has to say which
            // token it produced.
            std::vector<uint32_t> out_ids;
            std::vector<uint32_t> emitted_ids;
            std::string streamed;   // exactly what the client saw
            qwen::StreamState st;
            auto cb = [&](uint32_t tok) {
                if (!srv->emits_text(tok)) return;
                emitted_ids.push_back(tok);
                // skip_special=false: <tool_call> / </tool_call> are registered
                // special tokens, and they are how the client sees a tool call
                // at all. Stop tokens never reach this callback.
                const std::string d =
                    srv->tok().emit_delta(st, emitted_ids, /*skip_special=*/false);
                if (!d.empty()) {
                    streamed += d;
                    emit(rpc_out, "DELTA " + id + " " + b64_encode(d));
                }
            };
            SampleParams sp = srv->default_params();
            if (req_temp >= 0.0f) sp.temperature = req_temp;
            if (req_top_k >= 0) sp.top_k = req_top_k;
            if (req_top_p >= 0.0f) sp.top_p = req_top_p;
            const std::string reason =
                srv->generate(ids, max_new, out_ids, cb, sp,
                              [&in, &id]() { return in.poll_stop(id); });
            const std::string tail = srv->tok().emit_delta_flush(st);
            if (!tail.empty()) {
                streamed += tail;
                emit(rpc_out, "DELTA " + id + " " + b64_encode(tail));
            }
            // Only a completed round leaves a spliceable state: the client
            // will echo this text back as the assistant turn.
            srv->record_turn(streamed, out_ids);
            emit(rpc_out, "DONE " + id + " " + reason + " " +
                              std::to_string(out_ids.size()));
            // The expensive stable prefix is now in the KV buffer, so this is
            // the round worth writing out (no-op after the first one). Done
            // after DONE: the reply is delivered, and a cache write that fails
            // -- disk full, wrong path -- must not be reported as a generation
            // error.
            try {
                srv->dump_after_first_round();
            } catch (const std::exception &e) {
                std::fprintf(stderr, "[serve] %s\n", e.what());
                std::fflush(stderr);
            }
        } catch (const std::exception &e) {
            emit(rpc_out, "ERROR " + id + " " + b64_encode(e.what()));
            // A round that threw midway may already have rewritten cache rows
            // that covered_ids_ still claims to hold (the divergence point cut
            // the reuse short, and the new ids were not recorded yet). Forgetting
            // the prefix costs the next round a re-prefill; trusting it would
            // answer from rows the model overwrote.
            if (!srv->prefix_trusted()) srv->invalidate_prefix_state();
            // A lost GPU is terminal for this VkDevice: every later request
            // fails the same way while the parent still believes it owns a
            // live backend. Exit instead of answering 500 forever -- the
            // front end then sees a dead child it can report or respawn.
            if (std::strstr(e.what(), "VK_ERROR_DEVICE_LOST") != nullptr) {
                std::fprintf(stderr,
                             "[serve] GPU device lost mid-request; exiting. "
                             "Restart to recover (a wide --prefill-chunk is "
                             "the known trigger on this driver).\n");
                std::fflush(stdout);
                return 4;
            }
        }
        std::fflush(stdout);
    }
    return 0;
}
