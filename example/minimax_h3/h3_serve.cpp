// h3_serve -- MiniMax-H3 FL2VA (text -> video + audio) as a resident line-protocol
// server, driven by the gateway (llm/server/video_backend.py). Same conventions
// as image_serve / llm_serve: one frame per line, read from --rpc-in and written
// to --rpc-out, text always base64; the model's own logs stay on stdout/stderr
// and never mix into the protocol.
//
// Protocol (abi 1):
//   request                                        response
//   HELLO                                     ->  READY 1 <max_prompt_tokens> <default_steps>
//   COUNT <id> <prompt-b64>                   ->  COUNTED <id> <tokens> <max_prompt_tokens>
//   GEN <id> <width> <height> <frames> <steps> <seed> <prompt-b64>
//                                             ->  STAGE <id> <text|load|denoise|audio|vae> <seconds>
//                                             ->  STEP <id> <step> <steps>     (after every step)
//                                             ->  VIDEO <id> <mp4-path-b64>
//                                             ->  DONE <id> <done|stop> <metrics-json-b64>
//   on failure                                ->  ERROR <id> <msg-b64>
//   STOP <id>                                 ->  (no reply of its own; the request ends with
//                                                  DONE stop and no VIDEO.) Polled between
//                                                  denoising steps.
//   UNLOAD                                    ->  OK   release every resident graph
//   BYE                                       ->  BYE
// steps 0 = the server's --steps. frames are at 24 fps and snap up to 17k+5.
// The STAGE line is sent when the stage starts; <seconds> is the time since
// the request arrived.
//
// Residency. The text tower (13.7 GB), the DiT (10.8 GB) and the decoders
// (2.7 GB) do not all fit the 36 GB machine this was built on, so:
//   * the text tower is loaded per prompt and released at once; its output
//     (the layer-50 states, ~1 MB) is cached per prompt in host memory, so a
//     repeated prompt (new seed, size or length) never touches it;
//   * the DiT and both decoders stay loaded between requests (--keep dit, the
//     default) and are released before the text tower runs, and on UNLOAD;
//   * the Vulkan device, pipelines' shader archive and the tokenizer are set
//     up once per process.
// The mp4 is muxed by ffmpeg (frames piped in as rgb24, audio as a float wav).
//
// Build: make h3_serve (needs the tokenizer target, i.e. ENABLE_LLM_CHAT).
#include "fl2va_core.hpp"

#include <cerrno>
#include <list>
#include <sstream>

#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tokenizer.hpp"

namespace {

// ------------------------------------------------------------------ I/O ----
const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string b64_encode(const std::string &in) {
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) |
                           (static_cast<uint8_t>(in[i + 1]) << 8) | static_cast<uint8_t>(in[i + 2]);
        out += kB64[(v >> 18) & 63];
        out += kB64[(v >> 12) & 63];
        out += kB64[(v >> 6) & 63];
        out += kB64[v & 63];
    }
    const size_t left = in.size() - i;
    if (left) {
        uint32_t v = static_cast<uint8_t>(in[i]) << 16;
        if (left == 2) v |= static_cast<uint8_t>(in[i + 1]) << 8;
        out += kB64[(v >> 18) & 63];
        out += kB64[(v >> 12) & 63];
        out += left == 2 ? kB64[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

std::string b64_decode(const std::string &in) {
    int8_t rev[256];
    std::memset(rev, -1, sizeof(rev));
    for (int i = 0; i < 64; ++i) rev[static_cast<uint8_t>(kB64[i])] = static_cast<int8_t>(i);
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : in) {
        const int v = rev[ch];
        if (v < 0) break;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

void emit(int fd, const std::string &line) {
    const std::string s = line + "\n";
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::write(fd, s.data() + off, s.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return;  // the parent went away; the read side notices too
        }
        off += static_cast<size_t>(n);
    }
}

// Buffered read() over a raw fd (as in image_serve): getline blocks,
// poll_stop never does and only consumes a STOP line.
class LineReader {
  public:
    explicit LineReader(int fd) : fd_(fd) {}
    bool getline(std::string &out) {
        for (;;) {
            const size_t nl = buf_.find('\n', pos_);
            if (nl != std::string::npos) {
                out.assign(buf_, pos_, nl - pos_);
                pos_ = nl + 1;
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            compact();
            if (!fill(true)) return false;
        }
    }
    bool poll_stop() {
        for (;;) {
            const size_t nl = buf_.find('\n', pos_);
            if (nl != std::string::npos) {
                std::string line(buf_, pos_, nl - pos_);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line != "STOP" && line.compare(0, 5, "STOP ") != 0) return false;
                pos_ = nl + 1;
                return true;
            }
            compact();
            if (!fill(false)) return false;
        }
    }

  private:
    void compact() {
        if (pos_ > 0) {
            buf_.erase(0, pos_);
            pos_ = 0;
        }
    }
    bool fill(bool block) {
        if (!block) {
            struct pollfd p = {fd_, POLLIN, 0};
            if (::poll(&p, 1, 0) <= 0 || !(p.revents & POLLIN)) return false;
        }
        char tmp[8192];
        const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
        if (n <= 0) return false;
        buf_.append(tmp, static_cast<size_t>(n));
        return true;
    }
    int fd_;
    std::string buf_;
    size_t pos_ = 0;
};

double secs_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// A request rejected before the GPU is touched: the resident graphs stay.
struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

bool safe_id(const std::string &id) {
    if (id.empty() || id.size() > 64) return false;
    for (char c : id)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_')) return false;
    return true;
}

std::string shell_quote(const std::string &s) {
    std::string q = "'";
    for (char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

// --------------------------------------------------------------- server ----
struct Paths {
    std::string dit, host_dir, te, embed, tok, vae, audio_vae, out_dir = ".", ffmpeg = "ffmpeg";
};

struct GenRequest {
    std::string id, prompt;
    int width = 0, height = 0, frames = 0, steps = 0;
    uint32_t seed = 0;
};

struct GenEvents {
    std::function<void(const char *)> stage;
    std::function<void(int, int)> step;
    std::function<void(const std::string &)> video;
    std::function<bool()> stop;
};

class H3Server {
  public:
    H3Server(const Paths &p, bool keep, int cache_cap, int max_tokens)
        : p_(p), keep_(keep), cache_cap_(cache_cap), max_tokens_(max_tokens) {
        tok_.load(p_.tok);
        dev_ = pick_device();
        if (!dev_) throw std::runtime_error("no usable Vulkan device");
        std::printf("gpu: %s\n", dev_->getDeviceName().c_str());
        pool_ = std::make_shared<VulkanCommandPool>(dev_);
        // The environment's graph segmentation, restored for short rounds.
        for (const char *k : {"VKOP_GRAPH_SEGMENT", "VKOP_GRAPH_MAX_INFLIGHT"}) {
            const char *v = std::getenv(k);
            env_[k] = v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        }
    }

    int max_tokens() const { return max_tokens_; }

    int count(const std::string &prompt) const {
        return static_cast<int>(tok_.encode(prompt).size());
    }

    void unload() {
        dit_.reset();
        vae_.reset();
        avae_.reset();
    }
    // after a failed request: nothing resident is trusted
    void recover() { unload(); }

    // "done" or "stop"; fills `metrics` (JSON)
    std::string generate(const GenRequest &r, const GenEvents &ev, std::string &metrics) {
        const auto t0 = std::chrono::steady_clock::now();
        std::ostringstream m;
        m.setf(std::ios::fixed);
        m.precision(3);

        // -- text: tokenize, then the per-prompt cache or the tower
        const auto ids32 = tok_.encode(r.prompt);
        if (ids32.empty()) throw BadRequest("the prompt has no tokens");
        if (static_cast<int>(ids32.size()) > max_tokens_)
            throw BadRequest("prompt is " + std::to_string(ids32.size()) +
                             " tokens; the limit is " + std::to_string(max_tokens_));
        ev.stage("text");
        const std::vector<float> *text = lookup(r.prompt);
        const bool hit = text != nullptr;
        double text_s = 0;
        if (!hit) {
            unload();  // the tower does not fit beside the DiT
            const auto tt = std::chrono::steady_clock::now();
            std::vector<int64_t> ids(ids32.begin(), ids32.end());
            auto states = run_text_tower(pool_, p_.te, p_.embed, ids);
            text_s = secs_since(tt);
            text = insert(r.prompt, std::move(states));
        }
        const int text_len = static_cast<int>(text->size() / kTextDim);

        // -- denoise
        Options o;
        o.dit = p_.dit;
        o.host_dir = p_.host_dir;
        o.width = r.width;
        o.height = r.height;
        o.length = r.frames;
        o.steps = r.steps;
        o.seed = r.seed;
        const Geometry g = geometry(o);
        const std::vector<int64_t> tags(text_len, 1);
        const int seq = build_layout(text_len, g.latent_t, g.lat_h, g.lat_w, g.audio_t, {}).seq;
        set_segmentation(seq);
        ev.stage("load");
        double load_s = 0;
        if (!dit_) {
            const auto tl = std::chrono::steady_clock::now();
            dit_ = std::make_shared<Runtime>(pool_, p_.dit, /*precision=*/0);
            dit_->set_backend_buffer(true);
            dit_->LoadModel();
            load_s = secs_since(tl);
        }
        ev.stage("denoise");
        const auto td = std::chrono::steady_clock::now();
        std::vector<float> xv, xa;
        DenoiseHooks hooks;
        hooks.stop = ev.stop;
        int steps_done = 0;
        hooks.step = [&](int k, int n, double) {
            steps_done = k;
            ev.step(k, n);
        };
        const int rc = denoise(o, g, *text, text_len, tags, {}, {}, dit_, pool_, xv, xa, &hooks);
        const double denoise_s = secs_since(td);
        m << "{\"prompt_cache_hit\": " << (hit ? "true" : "false") << ", \"text_s\": " << text_s
          << ", \"load_s\": " << load_s << ", \"denoise_s\": " << denoise_s
          << ", \"s_per_step\": " << denoise_s / std::max(1, steps_done) << ", \"tokens\": "
          << text_len << ", \"seq\": " << seq << ", \"frames\": " << g.frames
          << ", \"width\": " << r.width << ", \"height\": " << r.height << ", \"steps\": "
          << r.steps << ", \"seed\": " << r.seed;
        if (rc == 4) {
            if (!keep_) unload();
            m << ", \"total_s\": " << secs_since(t0) << "}";
            metrics = m.str();
            return "stop";
        }
        if (rc == 3) throw std::runtime_error("non-finite denoiser output");
        if (rc) throw std::runtime_error("denoise failed (" + std::to_string(rc) + ")");

        // -- decoders: audio to a wav, video frames straight into ffmpeg
        const std::string base = p_.out_dir + "/" + r.id;
        std::string wav;
        double audio_s = 0;
        if (!p_.audio_vae.empty()) {
            ev.stage("audio");
            const auto ta = std::chrono::steady_clock::now();
            if (!avae_) avae_ = load(p_.audio_vae);
            const auto wave = audio_wave(avae_, pool_, xa);
            if (stats(wave).nonfinite) throw std::runtime_error("non-finite audio");
            wav = base + ".wav";
            write_wav_f32(wav, wave, 2, kAudioRate);
            audio_s = secs_since(ta);
        }
        ev.stage("vae");
        const auto tv = std::chrono::steady_clock::now();
        if (!vae_) vae_ = load(p_.vae);
        Vae vae;
        vae.pool = pool_;
        vae.rt = vae_;
        const Video video = vae_decode(vae, xv, g.latent_t, g.lat_h, g.lat_w);
        if (stats(video.v).nonfinite) throw std::runtime_error("non-finite VAE output");
        const double vae_s = secs_since(tv);
        const auto te = std::chrono::steady_clock::now();
        const std::string mp4 = base + ".mp4";
        encode_mp4(video, wav, mp4);
        if (!wav.empty()) std::remove(wav.c_str());
        const double encode_s = secs_since(te);
        if (!keep_) unload();
        m << ", \"audio_s\": " << audio_s << ", \"vae_s\": " << vae_s << ", \"vae_calls\": "
          << vae.calls << ", \"encode_s\": " << encode_s << ", \"total_s\": " << secs_since(t0)
          << "}";
        metrics = m.str();
        ev.video(mp4);
        return "done";
    }

  private:
    std::shared_ptr<Runtime> load(const std::string &path) {
        auto rt = std::make_shared<Runtime>(pool_, path, /*precision=*/0);
        rt->set_backend_buffer(true);
        rt->LoadModel();
        return rt;
    }

    // Long rounds (768p and up) need short command buffers and a shallow
    // queue for the GPU watchdog (see fl2va_core.hpp's denoise); short ones
    // keep whatever the environment said. The runtime reads both per Run().
    void set_segmentation(int seq) {
        for (const auto &[k, v] : env_) {
            const bool long_round = seq > 8000;
            if (long_round && !v.first)
                setenv(k.c_str(), k == "VKOP_GRAPH_SEGMENT" ? "8" : "2", 1);
            else if (v.first)
                setenv(k.c_str(), v.second.c_str(), 1);
            else
                unsetenv(k.c_str());
        }
    }

    void encode_mp4(const Video &v, const std::string &wav, const std::string &mp4) {
        std::string cmd = shell_quote(p_.ffmpeg) +
                          " -loglevel error -y -f rawvideo -pix_fmt rgb24 -s " +
                          std::to_string(v.W) + "x" + std::to_string(v.H) + " -r " +
                          std::to_string(kFps) + " -i -";
        if (!wav.empty()) cmd += " -i " + shell_quote(wav);
        cmd += " -c:v libx264 -pix_fmt yuv420p";
        // no -shortest: the audio (T * 800 samples) ends a few ms before the
        // last frame, and -shortest would drop that frame
        if (!wav.empty()) cmd += " -c:a aac -b:a 192k";
        cmd += " " + shell_quote(mp4);
        FILE *f = ::popen(cmd.c_str(), "w");
        if (!f) throw std::runtime_error("cannot start ffmpeg");
        std::vector<uint8_t> frame(static_cast<size_t>(v.W) * v.H * 3);
        bool ok = true;
        for (int fi = 0; fi < v.F && ok; ++fi) {
            for (int y = 0; y < v.H; ++y)
                for (int x = 0; x < v.W; ++x)
                    for (int c = 0; c < 3; ++c)
                        frame[(static_cast<size_t>(y) * v.W + x) * 3 + c] =
                            static_cast<uint8_t>(std::lround(v.at(c, fi, y, x) * 255.f));
            ok = std::fwrite(frame.data(), 1, frame.size(), f) == frame.size();
        }
        const int status = ::pclose(f);
        if (!ok || status != 0)
            throw std::runtime_error("ffmpeg failed (exit " + std::to_string(status) + "): " + cmd);
    }

    const std::vector<float> *lookup(const std::string &prompt) {
        for (auto it = lru_.begin(); it != lru_.end(); ++it)
            if (it->first == prompt) {
                lru_.splice(lru_.begin(), lru_, it);
                return &lru_.front().second;
            }
        return nullptr;
    }
    const std::vector<float> *insert(const std::string &prompt, std::vector<float> states) {
        lru_.emplace_front(prompt, std::move(states));
        while (static_cast<int>(lru_.size()) > std::max(1, cache_cap_)) lru_.pop_back();
        return &lru_.front().second;
    }

    Paths p_;
    bool keep_;
    int cache_cap_, max_tokens_;
    qwen::Tokenizer tok_;
    std::shared_ptr<VulkanDevice> dev_;
    std::shared_ptr<VulkanCommandPool> pool_;
    std::shared_ptr<Runtime> dit_, vae_, avae_;
    std::list<std::pair<std::string, std::vector<float>>> lru_;
    std::map<std::string, std::pair<bool, std::string>> env_;
};

const char kUsage[] =
    "Usage: %s --dit DIT --te TE[,TE2] --embed EMBED --vae VAE --rpc-in FD --rpc-out FD\n"
    "          [--audio-vae AVAE] [--tokenizer qwen3_vl.bin] [--host-dir DIR]\n"
    "          [--out-dir DIR] [--steps N] [--shift-video S] [--keep dit|none]\n"
    "          [--prompt-cache N] [--max-prompt-tokens N] [--ffmpeg PATH]\n"
    "  --keep dit (default) keeps the DiT and the decoders loaded between\n"
    "  requests; none releases everything after each request.\n"
    "  --steps / --shift-video: the DiT's schedule (turbo 4-step: 4 / 6).\n";

}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Paths p;
    p.tok = "llm/tokenizer/qwen3_vl.bin";
    int rpc_in = -1, rpc_out = -1, default_steps = 50, cache = 16, max_tokens = 512;
    bool keep = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--rpc-in") rpc_in = std::atoi(next().c_str());
        else if (a == "--rpc-out") rpc_out = std::atoi(next().c_str());
        else if (a == "--dit") p.dit = next();
        else if (a == "--host-dir") p.host_dir = next();
        else if (a == "--te") p.te = next();
        else if (a == "--embed") p.embed = next();
        else if (a == "--tokenizer") p.tok = next();
        else if (a == "--vae") p.vae = next();
        else if (a == "--audio-vae") p.audio_vae = next();
        else if (a == "--out-dir") p.out_dir = next();
        else if (a == "--ffmpeg") p.ffmpeg = next();
        else if (a == "--steps") default_steps = std::atoi(next().c_str());
        else if (a == "--shift-video") kShiftVideo = std::atof(next().c_str());
        else if (a == "--prompt-cache") cache = std::atoi(next().c_str());
        else if (a == "--max-prompt-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--keep") {
            const std::string v = next();
            if (v != "dit" && v != "none") {
                std::fprintf(stderr, "--keep takes dit or none\n");
                return 1;
            }
            keep = v == "dit";
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            std::fprintf(stderr, kUsage, argv[0]);
            return 1;
        }
    }
    if (rpc_in < 0 || rpc_out < 0 || p.dit.empty() || p.te.empty() || p.embed.empty() ||
        p.vae.empty()) {
        std::fprintf(stderr, kUsage, argv[0]);
        return 1;
    }
    if (p.host_dir.empty()) p.host_dir = std::filesystem::path(p.dit).parent_path().string();

    std::unique_ptr<H3Server> srv;
    try {
        srv = std::make_unique<H3Server>(p, keep, cache, max_tokens);
    } catch (const std::exception &e) {
        emit(rpc_out, std::string("FATAL ") + b64_encode(e.what()));
        std::fprintf(stderr, "[serve] startup failed: %s\n", e.what());
        return 1;
    }
    const std::string ready =
        "READY 1 " + std::to_string(srv->max_tokens()) + " " + std::to_string(default_steps);
    emit(rpc_out, ready);

    LineReader in(rpc_in);
    std::string line;
    while (in.getline(line)) {
        if (line.empty()) continue;
        std::vector<std::string> a;
        for (size_t pos = 0; pos <= line.size();) {
            const size_t nx = line.find(' ', pos);
            a.push_back(line.substr(pos, nx == std::string::npos ? std::string::npos : nx - pos));
            if (nx == std::string::npos) break;
            pos = nx + 1;
        }
        const std::string &cmd = a[0];
        const std::string id = a.size() > 1 ? a[1] : "0";
        if (cmd == "BYE") {
            emit(rpc_out, "BYE");
            break;
        }
        if (cmd == "HELLO") {
            emit(rpc_out, ready);
            continue;
        }
        if (cmd == "STOP") continue;  // arrived after its request ended
        const auto t0 = std::chrono::steady_clock::now();
        try {
            if (cmd == "UNLOAD") {
                srv->unload();
                emit(rpc_out, "OK");
            } else if (cmd == "COUNT") {
                if (a.size() < 3) throw BadRequest("COUNT needs <id> <prompt-b64>");
                emit(rpc_out, "COUNTED " + id + " " + std::to_string(srv->count(b64_decode(a[2]))) +
                                  " " + std::to_string(srv->max_tokens()));
            } else if (cmd == "GEN") {
                if (a.size() < 8)
                    throw BadRequest(
                        "GEN needs <id> <width> <height> <frames> <steps> <seed> <prompt-b64>");
                if (!safe_id(id)) throw BadRequest("id must be 1-64 chars of [A-Za-z0-9_-]");
                GenRequest r;
                r.id = id;
                r.width = std::atoi(a[2].c_str());
                r.height = std::atoi(a[3].c_str());
                r.frames = std::atoi(a[4].c_str());
                r.steps = std::atoi(a[5].c_str());
                if (r.steps <= 0) r.steps = default_steps;
                r.seed = static_cast<uint32_t>(std::strtoul(a[6].c_str(), nullptr, 10));
                r.prompt = b64_decode(a[7]);
                if (r.width < 256 || r.width > 1920 || r.height < 256 || r.height > 1920 ||
                    r.width % 32 || r.height % 32)
                    throw BadRequest("width/height must be multiples of 32 in 256..1920");
                if (r.frames < 5 || r.frames > 241) throw BadRequest("frames must be 5..241");
                if (r.steps > 100) throw BadRequest("steps must be 1..100");
                if (r.prompt.empty()) throw BadRequest("empty prompt");
                GenEvents ev;
                ev.stage = [&](const char *s) {
                    char b[32];
                    std::snprintf(b, sizeof(b), "%.2f", secs_since(t0));
                    emit(rpc_out, "STAGE " + id + " " + s + " " + b);
                };
                ev.step = [&](int k, int n) {
                    emit(rpc_out, "STEP " + id + " " + std::to_string(k) + " " + std::to_string(n));
                };
                ev.video = [&](const std::string &path) {
                    emit(rpc_out, "VIDEO " + id + " " + b64_encode(path));
                };
                ev.stop = [&]() { return in.poll_stop(); };
                std::string metrics;
                const std::string reason = srv->generate(r, ev, metrics);
                emit(rpc_out, "DONE " + id + " " + reason + " " + b64_encode(metrics));
            } else {
                throw BadRequest("unknown command: " + cmd);
            }
        } catch (const BadRequest &e) {
            emit(rpc_out, "ERROR " + id + " " + b64_encode(e.what()));
        } catch (const std::exception &e) {
            emit(rpc_out, "ERROR " + id + " " + b64_encode(e.what()));
            std::fprintf(stderr, "[serve] %s\n", e.what());
            if (std::strstr(e.what(), "VK_ERROR_DEVICE_LOST")) {
                std::fprintf(stderr, "[serve] GPU device lost; exiting\n");
                return 4;
            }
            srv->recover();
        }
        std::fflush(stdout);
    }
    return 0;
}
