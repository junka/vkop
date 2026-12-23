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
//     [temperature top_k top_p]          → DONE <id> <stop_reason> <n_out> <reused> <computed>
//       三个采样参数可省略；负值＝客户端没传，用后端默认（贪心）。
//       reused/computed 是这一轮 prefill 的前缀复用（abi ≥ 4 才有）。
//   GENM / COUNTM：带图/分片的同款命令（abi ≥ 5，需 --visual）：
//     <id> [<max_new>] <nmsg> [temp top_k top_p]
//     每条消息：<role>\n<npart>\n 然后把每个 part 按原顺序写：
//       T\n<text-b64>\n                 （文本段）
//       I\n<mime-b64>\n<data-b64>\n    （图片段，原始编码文件字节 PNG/JPEG/…）
//     part 顺序就是模板渲染顺序（HF: content 列表原样渲染）。
//     文本命令（GEN/COUNT）保持不变，旧客户端照常发。
//   STATS [<id>]                       → STATS <id> <json-b64>
//       内存 / KV 占用 / 前缀缓存的只读快照。只在后端空闲（两轮之间）时发，
//       生成期间它会被排在 GEN 后面等本轮结束。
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
#include "inference_server.hpp"

using qwen::Tokenizer;
using vkop::llm::Engine;
using vkop::llm::EngineOptions;
using vkop::llm::InferenceServer;
using vkop::llm::ServerMessage;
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

// Minimal JSON string literal quoting for the STATS frames: the only string
// fields are names that cannot carry control bytes, but escaping keeps the
// line a valid JSON document if one ever does.
std::string json_quote(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string stats_json(const InferenceServer &srv) {
    const vkop::llm::EngineStats s = srv.stats();
    std::string j = "{";
    bool first = true;
    auto key = [&j, &first](const char *k) {
        if (!first) j += ",";
        first = false;
        j += "\"";
        j += k;
        j += "\":";
    };
    auto num = [&key, &j](const char *k, auto v) {
        key(k);
        j += std::to_string(v);
    };
    auto str = [&key, &j](const char *k, const std::string &v) {
        key(k);
        j += json_quote(v);
    };
    auto boolean = [&key, &j](const char *k, bool v) {
        key(k);
        j += v ? "true" : "false";
    };
    num("max_kv", s.max_kv);
    num("kv_rows", s.kv_rows);
    num("kv_row_bytes", s.kv_row_bytes);
    num("kv_total_bytes", s.kv_total_bytes);
    num("kv_used_bytes", s.kv_used_bytes);
    str("kv_kind", s.kv_kind ? s.kv_kind : "");
    num("kv_layers", s.kv_layers);
    num("nkv", s.nkv);
    num("hd", s.hd);
    boolean("ring", s.ring);
    boolean("linear_state", s.linear_state);
    num("linear_pairs", s.linear_pairs);
    num("artifact_bytes", s.artifact_bytes);
    num("page_calls", s.page_calls);
    num("page_bytes", s.page_bytes);
    num("paged_bands", s.paged_bands);
    num("paged_arena_bytes", s.paged_arena_bytes);
    boolean("has_budget", s.has_budget);
    num("device_heap_bytes", s.device_heap_bytes);
    num("device_budget_bytes", s.device_budget_bytes);
    num("device_usage_bytes", s.device_usage_bytes);
    num("kv_file_rows", s.kv_file_rows);
    num("last_reused", s.last_reused);
    num("last_computed", s.last_computed);
    num("vocab", s.vocab);
    str("device_name", s.device_name);
    num("visual_images", s.visual_images);
    num("visual_tokens", s.visual_tokens);
    boolean("supports_images", s.supports_images);
    j += "}";
    return j;
}

const char *kUsage =
    "usage: %s <llm.vkopbin> <embed_tokens.bin> <tokenizer.bin> "
    "[--max-kv N|auto] [--context-length N] [--kv-budget-mb MB] [--kv-kind {auto,fp16,fp8e4m3,fp8e5m2,int4,nf4,nvfp4}] "
    "[--prefill-chunk N] [--kv-warm FILE] [--kv-dump FILE] "
    "[--page-weights {all|float:MiB|none}] "
    "[--visual visual.vkopbin] "
    "[--repetition-penalty F] [--seed N] [--sample-topk K] "
    "[--rpc-in FD] [--rpc-out FD]\n"
    "\n"
    "  --visual FILE   Qwen3-VL visual tower graph (vision.vkopbin): enables\n"
    "                  GENM/COUNTM image prompts. Loaded lazily on the first\n"
    "                  image; text-only traffic never touches it.\n"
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
    std::string visual_path;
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
        else if (a == "--visual" && i + 1 < argc) visual_path = argv[++i];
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
        srv = std::make_unique<InferenceServer>(eo, repetition_penalty, visual_path);
        srv->set_kv_dump_path(kv_dump);
    } catch (const std::exception &e) {
        emit(rpc_out, std::string("FATAL ") + b64_encode(e.what()));
        std::fprintf(stderr, "[serve] startup failed: %s\n", e.what());
        return 1;
    }
    // READY <abi> <window>: the second field is the KV window actually held
    // (after --max-kv auto / clamping); older HTTP layers read only the first.
    // abi 4 adds the STATS command and reused/computed on DONE.
    const std::string ready = "READY 5 " + std::to_string(srv->max_kv()) +
                              " " + (srv->supports_images() ? "1" : "0");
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
        if (cmd == "STATS") {
            const std::string id = args.empty() ? "0" : args[0];
            try {
                emit(rpc_out, "STATS " + id + " " + b64_encode(stats_json(*srv)));
            } catch (const std::exception &e) {
                emit(rpc_out, "ERROR " + id + " " + b64_encode(e.what()));
            }
            continue;
        }
        const bool multimodal = cmd == "GENM" || cmd == "COUNTM";
        if (cmd != "GEN" && cmd != "COUNT" && !multimodal) {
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
        if (cmd == "GEN" || cmd == "GENM") {
            if (args.size() < 3) {
                emit(rpc_out, "ERROR " + id + " " +
                                  b64_encode(cmd + " needs <id> <max_new> <nmsg>"));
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
                                  b64_encode(cmd + " needs <id> <nmsg>"));
                continue;
            }
            nmsg = static_cast<size_t>(std::atoi(args[1].c_str()));
        }

        std::vector<ServerMessage> msgs;
        msgs.reserve(nmsg);
        bool framing_ok = true;
        for (size_t k = 0; k < nmsg && framing_ok; ++k) {
            ServerMessage m;
            if (!in.getline(m.role)) {
                framing_ok = false;
                break;
            }
            if (!multimodal) {
                std::string text;
                if (!in.getline(text)) {
                    framing_ok = false;
                    break;
                }
                m.parts.push_back({/*type=*/"text", /*text=*/b64_decode(text),
                                   /*data=*/{}, /*mime=*/{}});
                msgs.push_back(std::move(m));
                continue;
            }
            std::string npart_line;
            if (!in.getline(npart_line)) {
                framing_ok = false;
                break;
            }
            const int n_part = std::atoi(npart_line.c_str());
            if (n_part < 0 || n_part > 128) {
                framing_ok = false;
                break;
            }
            for (int j = 0; j < n_part; ++j) {
                std::string kind;
                if (!in.getline(kind)) {
                    framing_ok = false;
                    break;
                }
                if (kind == "T") {
                    std::string text;
                    if (!in.getline(text)) {
                        framing_ok = false;
                        break;
                    }
                    m.parts.push_back({/*type=*/"text",
                                       /*text=*/b64_decode(text), /*data=*/{},
                                       /*mime=*/{}});
                } else if (kind == "I") {
                    std::string mime_b64, data_b64;
                    if (!in.getline(mime_b64) || !in.getline(data_b64)) {
                        framing_ok = false;
                        break;
                    }
                    m.parts.push_back({/*type=*/"image", /*text=*/{},
                                       /*data=*/b64_decode(data_b64),
                                       /*mime=*/b64_decode(mime_b64)});
                } else {
                    framing_ok = false;
                    break;
                }
            }
            if (framing_ok) msgs.push_back(std::move(m));
        }
        if (!framing_ok) {
            emit(rpc_out, "ERROR " + id + " " + b64_encode("truncated message block"));
            break;  // the stream is desynchronised; nothing can be trusted after
        }

        try {
            // begin_round, not render: it also remembers the turn list, which
            // is what record_turn() below splices from. COUNT must not touch
            // that state (it is a different request that never generates).
            std::vector<uint32_t> ids;
            if (cmd == "GEN" || cmd == "GENM") ids = srv->begin_round(msgs);
            else if (cmd == "COUNTM") ids = srv->count_round(msgs);
            else ids = srv->render(msgs);
            if (cmd == "COUNT" || cmd == "COUNTM") {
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
                srv->generate_round(ids, max_new, out_ids, cb, sp,
                                    [&in, &id]() { return in.poll_stop(id); });
            const std::string tail = srv->tok().emit_delta_flush(st);
            if (!tail.empty()) {
                streamed += tail;
                emit(rpc_out, "DELTA " + id + " " + b64_encode(tail));
            }
            // Only a completed round leaves a spliceable state: the client
            // will echo this text back as the assistant turn.
            srv->record_turn(streamed, out_ids);
            const vkop::llm::PrefillInfo &pf = srv->last_stats().prefill;
            emit(rpc_out, "DONE " + id + " " + reason + " " +
                              std::to_string(out_ids.size()) + " " +
                              std::to_string(pf.reused) + " " +
                              std::to_string(pf.computed));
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
            // An exception can also leave the runtime's multiformat shape
            // check unbalanced (e.g. a rejected ResizeInput on a changed image
            // size after a cached image of another size). Dropping replay and
            // the splice state makes the next round re-record cleanly.
            srv->invalidate_prefix_state();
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
