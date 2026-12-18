// junka @ 2026
// minimax_h3 -- run the MiniMax-H3 denoiser's graph contract on vkop.
//
// MiniMax-H3 is a joint video+audio *diffusion* model, not an LLM. The sampler
// stays on the host; what the vkop artifacts carry is one denoising step
// (`transformer`), the video VAE decoder (`vae_decoder`), and the Qwen3-VL text
// tower (`text_encoder`). This driver owns the host half of that contract so
// the .vkopbin files can be exercised for real:
//
//   * build the packed `[text | video | audio]`-style layout the denoiser reads
//     by index (token_tags / timestep_indices / position_ids / the three row
//     vectors / pack_order),
//   * compute `temb` -- the timestep MLP is deliberately NOT in the graph
//     (see model/exporter/minimax_h3/README.md),
//   * run the graph N times as a sampler would, with an Euler step in between,
//   * build the VAE decoder's rotary position grid,
//
// and then report what came back. Without --prompt, conditioning is synthetic
// and the run is only a graph smoke/soak test. With --prompt, the tokenizer and
// text tower provide encoder_hidden_states before the denoiser is loaded.
//
// Usage:
//   minimax_h3 --transformer TF.vkopbin [options]
//   minimax_h3 --vae VAE.vkopbin [options]
//   minimax_h3 --transformer TF.vkopbin --vae VAE.vkopbin [options]
//
//   --steps N            denoising steps to run (default 2)
//   --text-tokens N      packed text rows (default 8)
//   --latent-frames N    video latent frames (default 2)
//   --latent-h N         latent height, patch 2 -> rows = h/2 (default 4)
//   --latent-w N         latent width,  patch 2 -> rows = w/2 (default 4)
//   --audio-latents N    audio latents; rows = N * 2 channels (default 4)
//   --no-audio           drive the video-only graph variant
//   --save DIR           write samples plus `video.f16`, `.bf16`, or `.f32`
//
// Build: cmake -DENABLE_EXAMPLE=ON .. && make minimax_h3
//
// Why these numbers: the denoiser's `hidden_states` feature count is
// `in_channels * pt*ph*pw` (24 * 1*2*2 = 96) and `audio_hidden_states` is
// `audio_in_channels` (32). Both are weight shapes and are static in the graph,
// which is why they are compile-time constants here and the interesting knobs
// are the ROW counts.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/Tensor.hpp"
#include "core/WeightPager.hpp"
#include "core/runtime.hpp"
#include "h3_host.hpp"
#include "include/logger.hpp"
#include "model/load.hpp"

#if defined(H3_HAVE_TOKENIZER)
#include "tokenizer.hpp"
#endif
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

using vkop::VulkanCommandPool;
using vkop::VulkanDevice;
using vkop::VulkanInstance;
using vkop::core::as_tensor;
using vkop::core::ITensor;
using vkop::core::Runtime;

namespace {

// ---------------------------------------------------------------------------
// MiniMax-H3 constants the host owns
// ---------------------------------------------------------------------------

// Modality tags, from diffusers' MINIMAX_H3_{VIDEO,TEXT,AUDIO}_TAG. The AdaLN
// table is addressed as timestep_indices * MODALITY_NUM + token_tags.
constexpr int64_t kVideoTag = 0;
constexpr int64_t kTextTag = 1;
constexpr int64_t kAudioTag = 2;
constexpr int64_t kModalityNum = 3;

// Weight shapes: `in_channels * pt*ph*pw`, `audio_in_channels`, and the text
// tower's hidden width (`text_dim` in the transformer config).
constexpr int kVideoFeatureDim = 96;
constexpr int kAudioFeatureDim = 32;
constexpr int kTextFeatureDim = 5120;
// `time_embed_dim` -- the WIDTH of the temb graph input.
constexpr int kTembDim = 2688;
// The denoiser's residual width (`hidden_size`). One AdaLN row is
// `6 * kHidden` wide (shift/scale/gate for msa and mlp) and a timestep
// occupies MINIMAX_H3_MODALITY_NUM of them -- video, text, audio.
constexpr int kHidden = 5376;
// VAE latent channels, and its (patch_size_t, patch_size) = (4, 16).
constexpr int kVaeLatentChannels = 24;
constexpr int kVaePatchT = 4;
constexpr int kVaePatch = 16;
// Register tokens (4) + the single all-zero CLS row the ViT appends.
constexpr int kVaeSuffixTokens = 5;
// `AutoencoderKLMiniMaxH3`'s temporal-chunking and spatial-tiling geometry,
// straight from the checkpoint's config.json. `clip_length` pixel frames are
// encoded at a time (not a multiple of the temporal ratio), so the decoder
// re-derives the leading pad (`frame_pre_padding`), the latent chunk
// (`tokens_chunk_size`), the overlap `token_drop` leaves behind, and the
// pixel-space cross-fade (`frame_overlap`). Tiling is on by default
// (`use_tiling = True`): tiles are 256 px with at least a 64 px overlap,
// slack distributed in 16-px steps, and the released frames are the blended
// tiles. Decoding the whole latent in one call instead (the old driver path)
// both mis-counts frames (`T*4` instead of `temporal_frames(T)`) and, past
// ~3-4k tokens, materialises unfused O(N^2) attention scores that overflow a
// 32-bit element count.
constexpr int kVaeClipLength = 17;
constexpr int kVaeTokenDrop = 3;
constexpr int kVaeTokensChunk = (kVaeClipLength + kVaePatchT - 1) / kVaePatchT;
constexpr int kVaeFramePrePad = ((-kVaeClipLength) % kVaePatchT + kVaePatchT) % kVaePatchT;
constexpr int kVaeTokenOverlap = ((-kVaeTokenDrop) % kVaeTokensChunk + kVaeTokensChunk) % kVaeTokensChunk;
constexpr int kVaeFrameOverlap =
    std::max(kVaeTokenOverlap * kVaePatchT - kVaeFramePrePad, 0);
constexpr int kVaeTileSize = 256;
constexpr int kVaeTileOverlapMin = 64;

struct Options {
    std::string transformer_path;
    std::string vae_path;
    std::string text_encoder_path;
    // The REAL conditioning path. `prompt` + tokenizer + text encoder replace
    // the synthetic ids/embeds; `checkpoint` supplies the timestep MLP the
    // graph deliberately omits.
    std::string prompt;
    std::string tokenizer_path;
    std::string checkpoint_dir;
    // The adaln "prelude" graph. When the denoiser was sliced by
    // `h3_split_adaln.py`, its 50 `adaln_proj.linear` weights (6.5 GB, 35% of
    // the artifact) are gone from the body and each block reads a precomputed
    // `adaln_table_<b>` input instead. This graph is `temb -> adaln_table_b`
    // for all b, so the tables are built once for every distinct timestep the
    // sampler will visit, before the body is loaded.
    std::string prelude_path;
    // The VAE's `config.json`, for `latents_mean`/`latents_std`.
    std::string vae_config;
    // The audio VAE decoder (BigVGAN) graph and its own config.json
    // (`latents_mean`/`latents_std`, 32 channels). Optional: without it the
    // sampler still saves the raw audio latent rows as `audio.f32`.
    std::string audio_vae_path;
    std::string audio_vae_config;
    int steps = 2;
    int text_tokens = 8;
    int latent_frames = 2;
    int latent_h = 4;
    int latent_w = 4;
    int audio_latents = 4;
    bool with_audio = true;
    std::string save_dir;
    // Body weight layer paging (option 2): "none" (default), "all", or
    // "float:<MiB>". The paged block weights are read into host RAM once at
    // startup (`WeightPager::preload_all`) and copied host -> device one
    // transformer block at a time, so the ~10.5 GiB of block weights occupy a
    // single-block arena (~207 MiB) on the GPU instead of the whole body.
    std::string page_weights;
};

void usage(const char *argv0) {
    std::fprintf(
        stderr,
        "Usage: %s [--transformer TF.vkopbin] [--vae VAE.vkopbin]\n"
        "          [--text-encoder TE.vkopbin] [options]\n"
        "  --prompt TEXT      prompt to tokenize as-is (needs --tokenizer and\n"
        "                     --text-encoder); no chat template is added\n"
        "  --tokenizer BIN    tokenizer .bin (qwen3_vl.bin works: H3's is the\n"
        "                     same Qwen2 tokenizer, byte-identical)\n"
        "  --checkpoint DIR   H3 checkpoint dir (supplies the timestep MLP)\n"
        "  --prelude PRE.vkopbin\n"
        "                     adaln prelude graph, for a denoiser sliced by\n"
        "                     h3_split_adaln.py: builds every adaln table once\n"
        "                     instead of keeping 6.5 GB of adaln weights\n"
        "                     resident during denoising\n"
        "  --vae-config JSON  the VAE's config.json (latents_mean/std); with it\n"
        "                     the decoder receives de-normalized latents\n"
        "  --audio-vae PATH   audio VAE decoder graph: the FL2VA BigVGAN export\n"
        "                     (z [2,32,1,T] -> wave [2,1,1,T*800], denorm folded)\n"
        "                     or a diffusers-layout graph (latents [2,32,T] ->\n"
        "                     waveform [2,1,T*800])\n"
        "  --audio-vae-config JSON  latents_mean/std, needed only for the\n"
        "                     diffusers-layout graph\n"
        "  --steps N          denoising steps (default 2)\n"
        "  --text-tokens N    synthetic text rows when no --prompt (default 8)\n"
        "  --latent-frames N  video latent frames (default 2)\n"
        "  --latent-h N       latent height, multiple of 2 (default 4)\n"
        "  --latent-w N       latent width, multiple of 2 (default 4)\n"
        "  --audio-latents N  audio latents; rows = N*2 (default 4)\n"
        "  --no-audio         run the video-only denoiser variant\n"
        "  --page-weights W   page the transformer body's per-block weights\n"
        "                     through one shared VRAM arena instead of holding\n"
        "                     all 52 blocks (~10.5 GiB) resident. The paged\n"
        "                     weights are kept in host RAM and copied host ->\n"
        "                     device one block at a time each step.\n"
        "                       all        page every block band (smallest VRAM)\n"
        "                       float:MiB  keep the largest bands resident up\n"
        "                                  to this budget, page the rest\n"
        "                       none       off (default: every weight resident)\n"
        "  --save DIR         write outputs to DIR\n"
        "\nAt least one of --transformer / --vae / --text-encoder is required.\n",
        argv0);
}

bool next_int(int argc, char **argv, int &i, int &out) {
    if (i + 1 >= argc) return false;
    out = std::atoi(argv[++i]);
    return true;
}

bool parse_args(int argc, char **argv, Options &o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return false;
        } else if (a == "--transformer" && i + 1 < argc) {
            o.transformer_path = argv[++i];
        } else if (a == "--vae" && i + 1 < argc) {
            o.vae_path = argv[++i];
        } else if (a == "--text-encoder" && i + 1 < argc) {
            o.text_encoder_path = argv[++i];
        } else if (a == "--prompt" && i + 1 < argc) {
            o.prompt = argv[++i];
        } else if (a == "--tokenizer" && i + 1 < argc) {
            o.tokenizer_path = argv[++i];
        } else if (a == "--checkpoint" && i + 1 < argc) {
            o.checkpoint_dir = argv[++i];
        } else if (a == "--prelude" && i + 1 < argc) {
            o.prelude_path = argv[++i];
        } else if (a == "--vae-config" && i + 1 < argc) {
            o.vae_config = argv[++i];
        } else if (a == "--audio-vae" && i + 1 < argc) {
            o.audio_vae_path = argv[++i];
        } else if (a == "--audio-vae-config" && i + 1 < argc) {
            o.audio_vae_config = argv[++i];
        } else if (a == "--steps" && next_int(argc, argv, i, o.steps)) {
        } else if (a == "--text-tokens" && next_int(argc, argv, i, o.text_tokens)) {
        } else if (a == "--latent-frames" &&
                   next_int(argc, argv, i, o.latent_frames)) {
        } else if (a == "--latent-h" && next_int(argc, argv, i, o.latent_h)) {
        } else if (a == "--latent-w" && next_int(argc, argv, i, o.latent_w)) {
        } else if (a == "--audio-latents" &&
                   next_int(argc, argv, i, o.audio_latents)) {
        } else if (a == "--no-audio") {
            o.with_audio = false;
        } else if (a == "--page-weights" && i + 1 < argc) {
            o.page_weights = argv[++i];
            if (o.page_weights != "none" && o.page_weights != "all" &&
                o.page_weights.rfind("float:", 0) != 0) {
                std::fprintf(stderr,
                             "--page-weights expects none, all, or "
                             "float:<MiB>, got '%s'\n",
                             o.page_weights.c_str());
                return false;
            }
        } else if (a == "--save" && i + 1 < argc) {
            o.save_dir = argv[++i];
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return false;
        }
    }
    if (o.transformer_path.empty() && o.vae_path.empty() &&
        o.text_encoder_path.empty()) {
        std::fprintf(stderr,
                     "error: give --transformer and/or --vae and/or "
                     "--text-encoder\n");
        usage(argv[0]);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// host-side tensor filling
// ---------------------------------------------------------------------------

// Upload one input from host bytes. The dtype dispatch mirrors every other
// driver in this tree: an unknown type falls back to uint16, which is vkop's
// fp16 storage.
template <typename T>
void upload(const std::shared_ptr<Runtime> &rt,
            const std::shared_ptr<VulkanCommandPool> &pool,
            const std::string &name, const std::vector<T> &host,
            const std::vector<uint32_t> &dims) {
    rt->ResizeInput(name, dims);
    auto t = rt->GetInput(name);
    if (!t) {
        throw std::runtime_error("no such graph input: " + name);
    }
    auto typed = as_tensor<T>(t);
    if (!typed) {
        throw std::runtime_error("graph input " + name +
                                 " does not have the expected storage type");
    }
    typed->fillToCPU(host.data());
    typed->copyToGPU(pool);
}

std::vector<uint16_t> f32_to_f16(const std::vector<float> &src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        out[i] = vkop::core::ITensor::fp32_to_fp16(src[i]);
    }
    return out;
}

// Upload `host` as fp32 or fp16 depending on what the graph declared. A
// converted fp16 graph records every activation input as float16, but a
// fp32 conversion records float32, and this driver is used with both.
void upload_float(const std::shared_ptr<Runtime> &rt,
                  const std::shared_ptr<VulkanCommandPool> &pool,
                  const std::string &name, const std::vector<float> &host,
                  const std::vector<uint32_t> &dims) {
    auto probe = rt->GetInput(name);
    if (!probe) {
        throw std::runtime_error("no such graph input: " + name);
    }
    if (probe->dtype() == typeid(float)) {
        upload<float>(rt, pool, name, host, dims);
    } else if (probe->elem_kind() == vkop::core::ElemKind::kBFloat16) {
        // bf16 rides the same uint16_t container as fp16, so `dtype()` alone
        // cannot tell them apart -- and f32_to_f16 on a bf16-declared input
        // hands the graph fp16 bytes under a bf16 label. The graph then reads
        // them with bf16's decode and every activation is garbage (measured:
        // Add nodes in a bf16 artifact receiving mixed 14/2 elem kinds).
        std::vector<uint16_t> bits(host.size());
        for (size_t i = 0; i < host.size(); ++i) {
            bits[i] = static_cast<uint16_t>(
                vkop::core::float_to_bf16(host[i]));
        }
        upload<uint16_t>(rt, pool, name, bits, dims);
    } else {
        upload<uint16_t>(rt, pool, name, f32_to_f16(host), dims);
    }
}

std::vector<float> tensor_to_float(
    const std::shared_ptr<ITensor> &tensor,
    const std::shared_ptr<VulkanCommandPool> &pool = {}) {
    if (!tensor) {
        throw std::runtime_error("cannot decode a null tensor");
    }
    if (tensor->dtype() == typeid(float)) {
        auto typed = as_tensor<float>(tensor);
        if (pool) typed->copyToCPU(pool);
        return {typed->data().begin(), typed->data().end()};
    }
    if (tensor->dtype() == typeid(uint16_t)) {
        auto typed = as_tensor<uint16_t>(tensor);
        if (pool) typed->copyToCPU(pool);
        std::vector<float> out(typed->num_elements());
        const auto kind = tensor->elem_kind();
        if (kind != vkop::core::ElemKind::kBFloat16 &&
            kind != vkop::core::ElemKind::kFloat16) {
            throw std::runtime_error(
                "16-bit tensor is neither fp16 nor bfloat16");
        }
        const bool bf16 = kind == vkop::core::ElemKind::kBFloat16;
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = bf16 ? vkop::core::bf16_to_float((*typed)[i])
                          : ITensor::fp16_to_fp32((*typed)[i]);
        }
        return out;
    }
    throw std::runtime_error("unsupported floating tensor storage type");
}

void upload_i64(const std::shared_ptr<Runtime> &rt,
                const std::shared_ptr<VulkanCommandPool> &pool,
                const std::string &name, const std::vector<int64_t> &host,
                const std::vector<uint32_t> &dims) {
    upload<int64_t>(rt, pool, name, host, dims);
}

std::vector<float> random_f32(size_t n, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (auto &v : out) v = dist(rng);
    return out;
}

// `randn_tensor`: the initial noise of both streams is standard normal, drawn
// video-latents-first then audio-rows (the order is part of what the reference
// generator reproduces, though a single request only needs it self-consistent).
std::vector<float> randn_f32(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> out(n);
    for (auto &v : out) v = dist(rng);
    return out;
}

// IEEE float WAV (32-bit, interleaved from planar channels). Same layout as
// `fl2va_core.hpp`'s write_wav_f32; kept here because this driver does not
// include that header.
inline void write_wav_f32(const std::string &path, const std::vector<float> &planar,
                          int channels, int rate) {
    const uint32_t n = static_cast<uint32_t>(planar.size() / channels);
    std::vector<float> inter(planar.size());
    for (uint32_t i = 0; i < n; ++i)
        for (int c = 0; c < channels; ++c)
            inter[static_cast<size_t>(i) * channels + c] =
                planar[static_cast<size_t>(c) * n + i];
    const uint32_t data = static_cast<uint32_t>(inter.size() * 4);
    std::ofstream f(path, std::ios::binary);
    if (!f) return;
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); };
    auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char *>(&v), 2); };
    f.write("RIFF", 4); u32(36 + data); f.write("WAVE", 4);
    f.write("fmt ", 4); u32(16); u16(3 /* IEEE float */);
    u16(static_cast<uint16_t>(channels));
    u32(static_cast<uint32_t>(rate));
    u32(static_cast<uint32_t>(rate * channels * 4));
    u16(static_cast<uint16_t>(channels * 4)); u16(32);
    f.write("data", 4); u32(data);
    f.write(reinterpret_cast<const char *>(inter.data()), data);
}

// ---------------------------------------------------------------------------
// a minimal PNG writer (RGB8, no interlace) -- the only output format the
// board can show without a codec
// ---------------------------------------------------------------------------

namespace png {

inline uint32_t crc32(const uint8_t *data, size_t n) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        ready = true;
    }
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
        c = table[(c ^ data[i]) & 0xffu] ^ (c >> 8);
    }
    return c ^ 0xffffffffu;
}

inline void put_u32(std::vector<uint8_t> &v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x >> 24));
    v.push_back(static_cast<uint8_t>(x >> 16));
    v.push_back(static_cast<uint8_t>(x >> 8));
    v.push_back(static_cast<uint8_t>(x));
}

inline void chunk(std::vector<uint8_t> &out, const char tag[5],
                  const std::vector<uint8_t> &body) {
    put_u32(out, static_cast<uint32_t>(body.size()));
    const size_t crc_start = out.size();
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>(tag[i]));
    }
    out.insert(out.end(), body.begin(), body.end());
    const uint32_t c = crc32(out.data() + crc_start, 4 + body.size());
    put_u32(out, c);
}

// `rgb` is width*height*3 bytes. Row-major, top-left origin.
inline bool write_rgb(const std::string &path, int width, int height,
                      const std::vector<uint8_t> &rgb) {
    if (rgb.size() != static_cast<size_t>(width) * height * 3) {
        return false;
    }
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::vector<uint8_t> ihdr;
    put_u32(ihdr, static_cast<uint32_t>(width));
    put_u32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // colour type: truecolour
    ihdr.push_back(0);  // deflate
    ihdr.push_back(0);  // adaptive filtering
    ihdr.push_back(0);  // no interlace
    chunk(out, "IHDR", ihdr);

    // Raw scanlines with filter byte 0, wrapped in zlib "stored" blocks. No
    // compression: these frames are a few hundred KB and this keeps the writer
    // dependency-free.
    std::vector<uint8_t> raw;
    raw.reserve((static_cast<size_t>(width) * 3 + 1) * height);
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);
        const uint8_t *row = rgb.data() + static_cast<size_t>(y) * width * 3;
        raw.insert(raw.end(), row, row + static_cast<size_t>(width) * 3);
    }
    std::vector<uint8_t> z;
    z.push_back(0x78);
    z.push_back(0x01);
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t n = std::min<size_t>(65535, raw.size() - pos);
        z.push_back(pos + n == raw.size() ? 1 : 0);
        z.push_back(static_cast<uint8_t>(n));
        z.push_back(static_cast<uint8_t>(n >> 8));
        z.push_back(static_cast<uint8_t>(~n));
        z.push_back(static_cast<uint8_t>((~n) >> 8));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos),
                 raw.begin() + static_cast<std::ptrdiff_t>(pos + n));
        pos += n;
    }
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) {
        a = (a + c) % 65521u;
        b = (b + a) % 65521u;
    }
    put_u32(z, (b << 16) | a);
    chunk(out, "IDAT", z);
    chunk(out, "IEND", {});

    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
    return true;
}

}  // namespace png

// ---------------------------------------------------------------------------
// the packed layout the denoiser reads by index
// ---------------------------------------------------------------------------

// One packed sequence, built exactly as the reference's
// `MiniMaxH3PrepareLayoutStep.build_packed_sequence` does for the t2va task
// with no keyframe anchors: text rows first, then the audio rows, then the
// video rows. `pack_order` is the permutation from that concat order to the
// packed order, because the wrapper concatenates `[text | video | audio]` and
// then gathers:
//
//     packed = cat([text_embeds, video_embeds, audio_embeds], dim=1)
//              .index_select(1, pack_order)
//
// so `pack_order[packed_row] = row in cat([text | video | audio])`.
struct Layout {
    int n_text = 0;
    int n_audio = 0;
    int n_video = 0;
    int seq = 0;
    std::vector<int64_t> token_tags;
    std::vector<int64_t> timestep_indices;
    std::vector<float> position_ids;   // seq * 3
    std::vector<int64_t> video_indices;
    std::vector<int64_t> audio_indices;
    std::vector<int64_t> text_indices;
    std::vector<int64_t> pack_order;
};

Layout build_layout(const Options &o) {
    Layout l;
    l.n_text = o.text_tokens;
    l.n_video = o.latent_frames * (o.latent_h / 2) * (o.latent_w / 2);
    l.n_audio = o.with_audio ? o.audio_latents * 2 : 0;
    l.seq = l.n_text + l.n_audio + l.n_video;

    const int audio_start = l.n_text;
    const int video_start = audio_start + l.n_audio;

    l.token_tags.assign(l.seq, kVideoTag);
    l.timestep_indices.assign(l.seq, 0);

    // position_ids: text rows walk the time axis at their row index; the media
    // rows continue that clock. Only the T axis advances here because a smoke
    // run does not need the reference's exact (t,h,w) spiral -- but the
    // SHAPE (seq, 3) and the per-row-timestep contract are the graph's.
    l.position_ids.assign(static_cast<size_t>(l.seq) * 3, 0.0F);
    for (int r = 0; r < l.seq; ++r) {
        l.position_ids[r * 3 + 0] = static_cast<float>(r);
        l.position_ids[r * 3 + 1] = 0.0F;
        l.position_ids[r * 3 + 2] = 0.0F;
    }

    for (int r = 0; r < l.n_text; ++r) {
        l.token_tags[r] = kTextTag;
        l.text_indices.push_back(r);
    }
    for (int r = 0; r < l.n_audio; ++r) {
        l.token_tags[audio_start + r] = kAudioTag;
        l.audio_indices.push_back(audio_start + r);
    }
    for (int r = 0; r < l.n_video; ++r) {
        l.token_tags[video_start + r] = kVideoTag;
        l.video_indices.push_back(video_start + r);
    }

    // video_indices / audio_indices / text_indices are positions in the PACKED
    // sequence; with the concat order already [text | audio | video] and the
    // packed order [text | audio | video], they are the same numbers. Build
    // pack_order as the identity of the concat order so the contract is
    // explicit rather than accidental:
    //   cat order   = [text(0..) | video(..) | audio(..)]
    //   packed order= [text | audio | video]
    // pack_order[packed_row] = concat_row
    std::vector<int> concat_of(l.seq);
    for (int r = 0; r < l.n_text; ++r) concat_of[r] = r;
    {
        int c = l.n_text;
        for (int r = 0; r < l.n_video; ++r) concat_of[video_start + r] = c++;
        for (int r = 0; r < l.n_audio; ++r) concat_of[audio_start + r] = c++;
    }
    l.pack_order.assign(l.seq, 0);
    for (int packed_row = 0; packed_row < l.seq; ++packed_row) {
        l.pack_order[packed_row] = concat_of[packed_row];
    }
    return l;
}

// ---------------------------------------------------------------------------
// the timestep MLP (host-side by design)
// ---------------------------------------------------------------------------

// `diffusers.get_timestep_embedding(t, freq_dim=256, flip_sin_to_cos, downscale)
// -> time_proj -> time_embedder`. The graph takes the POST-MLP `temb`
// `(num_timesteps, 2688)` because `arange` on a meta build cannot fold; see the
// exporter README, "Host vs device split".
//
// With `--checkpoint` the real `time_embedder.linear_{1,2}` weights drive this
// (see `h3::TimestepMLP`). Without them this emits a deterministic, finite temb
// of the right SHAPE, which is what the graph contract needs and all a
// weights-free smoke run can check.
std::vector<float> make_temb(int num_timesteps, uint32_t seed) {
    return random_f32(static_cast<size_t>(num_timesteps) * kTembDim,
                      -0.05F, 0.05F, seed);
}

// ---------------------------------------------------------------------------
// the video VAE decoder's rotary grid
// ---------------------------------------------------------------------------

// `MiniMaxH3VideoViTDecoder3d.forward`'s grid, hoisted by the exporter into
// `build_position_grid`: each axis normalized to [-1, 1) as `2*(i+0.5)/size-1`,
// stacked as (t,h,w) over the latent voxels, then `num_register_tokens + 1`
// zero rows appended (all at position 0).
std::vector<float> build_vae_position_grid(int frames, int height, int width) {
    const int tokens = frames * height * width;
    std::vector<float> grid(static_cast<size_t>(tokens + kVaeSuffixTokens) * 3,
                            0.0F);
    auto coord = [](int i, int size) {
        return 2.0F * ((static_cast<float>(i) + 0.5F) / static_cast<float>(size)) - 1.0F;
    };
    int row = 0;
    for (int f = 0; f < frames; ++f) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                grid[static_cast<size_t>(row) * 3 + 0] = coord(f, frames);
                grid[static_cast<size_t>(row) * 3 + 1] = coord(h, height);
                grid[static_cast<size_t>(row) * 3 + 2] = coord(w, width);
                ++row;
            }
        }
    }
    return grid;
}

// ---------------------------------------------------------------------------
// video VAE decoder: temporal chunking + spatial tiling
// ---------------------------------------------------------------------------

// `AutoencoderKLMiniMaxH3` treats the latent volume [C, T, H, W] as a
// C-major, then T/H/W array; this is the same layout the graph's `video`
// output uses ([1, 3, F*4, H*16, W*16]).
struct VaeVolume {
    int C = 3, F = 0, H = 0, W = 0;
    std::vector<float> v;
    VaeVolume() = default;
    VaeVolume(int c, int f, int h, int w)
        : C(c), F(f), H(h), W(w), v(static_cast<size_t>(c) * f * h * w, 0.0F) {}
    float &at(int c, int f, int y, int x) {
        return v[((static_cast<size_t>(c) * F + f) * H + y) * W + x];
    }
    float at(int c, int f, int y, int x) const {
        return v[((static_cast<size_t>(c) * F + f) * H + y) * W + x];
    }
    bool empty() const { return v.empty(); }
};

VaeVolume vae_crop(const VaeVolume &a, int f0, int nf, int h0, int nh, int w0,
                   int nw) {
    VaeVolume o(a.C, nf, nh, nw);
    for (int c = 0; c < a.C; ++c) {
        for (int f = 0; f < nf; ++f) {
            for (int y = 0; y < nh; ++y) {
                const float *src =
                    &a.v[((static_cast<size_t>(c) * a.F + (f0 + f)) * a.H +
                          (h0 + y)) *
                         a.W + w0];
                float *dst =
                    &o.v[((static_cast<size_t>(c) * o.F + f) * o.H + y) * o.W];
                std::copy_n(src, nw, dst);
            }
        }
    }
    return o;
}

// `_blend(a, b, blend_extent, dim)`: the first `extent` slices of b fade in
// from the last `extent` slices of a, with weight (1 - p/extent) and
// (p/extent). `dim`: 1 = frames, 2 = height, 3 = width.
VaeVolume vae_blend(const VaeVolume &a, const VaeVolume &b, int blend_extent,
                    int dim) {
    const int asize = dim == 1 ? a.F : dim == 2 ? a.H : a.W;
    const int bsize = dim == 1 ? b.F : dim == 2 ? b.H : b.W;
    const int extent = std::min({asize, bsize, blend_extent});
    VaeVolume out = b;
    if (extent <= 0) {
        return out;
    }
    for (int c = 0; c < out.C; ++c) {
        for (int f = 0; f < out.F; ++f) {
            for (int y = 0; y < out.H; ++y) {
                for (int x = 0; x < out.W; ++x) {
                    const int p = dim == 1 ? f : dim == 2 ? y : x;
                    if (p >= extent) {
                        continue;
                    }
                    const int af = dim == 1 ? a.F - extent + p : f;
                    const int ay = dim == 2 ? a.H - extent + p : y;
                    const int ax = dim == 3 ? a.W - extent + p : x;
                    const float wb = static_cast<float>(p) /
                                     static_cast<float>(extent);
                    out.at(c, f, y, x) = a.at(c, af, ay, ax) * (1.0F - wb) +
                                         b.at(c, f, y, x) * wb;
                }
            }
        }
    }
    return out;
}

VaeVolume vae_concat(const std::vector<VaeVolume> &parts, int dim) {
    if (parts.empty()) {
        return {};
    }
    const VaeVolume &first = parts.front();
    int total = 0;
    for (const auto &p : parts) {
        total += dim == 1 ? p.F : dim == 2 ? p.H : p.W;
    }
    VaeVolume o(first.C, dim == 1 ? total : first.F, dim == 2 ? total : first.H,
                dim == 3 ? total : first.W);
    int off = 0;
    for (const auto &p : parts) {
        const int len = dim == 1 ? p.F : dim == 2 ? p.H : p.W;
        for (int c = 0; c < o.C; ++c) {
            for (int f = 0; f < p.F; ++f) {
                for (int y = 0; y < p.H; ++y) {
                    const int of = dim == 1 ? off + f : f;
                    const int oy = dim == 2 ? off + y : y;
                    const int ox = dim == 3 ? off : 0;
                    const float *src =
                        &p.v[((static_cast<size_t>(c) * p.F + f) * p.H + y) *
                             p.W];
                    float *dst =
                        &o.v[((static_cast<size_t>(c) * o.F + of) * o.H + oy) *
                             o.W + ox];
                    std::copy_n(src, p.W, dst);
                }
            }
        }
        off += len;
    }
    return o;
}

// `_split_tiles(length, tile_size, min_overlap)`: lay `tile_size`-wide tiles
// over `length` pixels; the number of tiles is the smallest one whose union
// covers `length` with every overlap >= min_overlap; slack is distributed
// round-robin in `spatial_compression_ratio` steps so boundaries stay
// latent-aligned.
struct VaeTiles {
    std::vector<int> idx;      // tile start positions (pixels)
    std::vector<int> len;      // tile lengths (pixels)
    std::vector<int> overlap;  // overlap of tile i with tile i+1 (pixels)
};

VaeTiles vae_split_tiles(int length, int tile_size, int min_overlap) {
    VaeTiles t;
    if (tile_size >= length) {
        t.idx = {0};
        t.len = {length};
        return t;
    }
    int n = (length + tile_size - 1) / tile_size;
    while (tile_size * n - min_overlap * (n - 1) - length < 0) {
        ++n;
    }
    t.overlap.assign(static_cast<size_t>(n - 1), min_overlap);
    const int remaining = tile_size * n - min_overlap * (n - 1) - length;
    for (int i = 0; i < remaining / kVaePatch; ++i) {
        t.overlap[static_cast<size_t>(i % (n - 1))] += kVaePatch;
    }
    t.idx = {0};
    for (int i = 0; i < n - 1; ++i) {
        t.idx.push_back(t.idx.back() + tile_size -
                        t.overlap[static_cast<size_t>(i)]);
    }
    t.len.assign(static_cast<size_t>(n), tile_size);
    return t;
}

// temporal_chunks(vae) / temporal_frames(vae): the chunk geometry from
// `AutoencoderKLMiniMaxH3._decode`, including the `fl2va_core` fallback for
// T = 2 (diffusers' own formula yields zero chunks there; the fallback pads
// one chunk and trims it back to 5 frames).
void vae_temporal_chunks(int z_len, int &pad, int &num) {
    int pseudo = z_len + kVaeTokenDrop;
    pad = ((-pseudo) % kVaeTokensChunk + kVaeTokensChunk) % kVaeTokensChunk;
    pseudo += pad;
    num = pseudo / kVaeTokensChunk - (kVaeTokenDrop > 0 ? 1 : 0);
    if (num < 1) {
        pad += kVaeTokensChunk;
        num += 1;
    }
}

int vae_temporal_frames(int z_len) {
    int pad = 0, num = 0;
    vae_temporal_chunks(z_len, pad, num);
    const int zl = z_len + pad;
    const int chunk_dec = kVaeTokensChunk * kVaePatchT;
    int total = 0, final_overlap = 0;
    for (int i = 0; i < num; ++i) {
        const int t0 = i * kVaeTokensChunk;
        const int t1 = t0 + kVaeTokensChunk + kVaeTokenOverlap;
        const int clip_frames =
            std::max(0, std::min(t1, zl) - std::min(t0, zl)) * kVaePatchT;
        for (int j = 0; j < 2; ++j) {
            const int fs = j * chunk_dec;
            const int fe = std::min(fs + chunk_dec, clip_frames);
            const int cf = std::max(0, fe - fs - kVaeFramePrePad);
            if (j == 0) {
                total += cf;
            } else {
                final_overlap = cf;
            }
        }
    }
    total += final_overlap;
    int pad_frames = 0;
    const int intra_tail = kVaeClipLength % kVaePatchT;
    for (int k = 0; k < pad; ++k) {
        pad_frames += (intra_tail == 0)
                          ? kVaePatchT
                          : ((z_len + k) % kVaeTokensChunk == 0 ? intra_tail
                                                             : kVaePatchT);
    }
    return total - pad_frames;
}

// ---------------------------------------------------------------------------
// reporting
// ---------------------------------------------------------------------------

struct Stats {
    size_t n = 0;
    size_t nonfinite = 0;
    float min = 0.0F;
    float max = 0.0F;
    double mean = 0.0;
};

// Read one output back and summarize it using the tensor's declared element
// kind, since fp16 and bf16 share the same uint16_t host container.
Stats summarize(const std::shared_ptr<Runtime> &rt,
                const std::shared_ptr<VulkanCommandPool> &pool,
                const std::string &name) {
    Stats s;
    auto t = rt->GetOutput(name);
    if (!t) {
        std::printf("  %-16s <no such graph output>\n", name.c_str());
        return s;
    }
    const std::vector<float> host = tensor_to_float(t, pool);
    s.n = host.size();
    if (host.empty()) {
        std::printf("  %-16s empty\n", name.c_str());
        return s;
    }
    s.min = s.max = host[0];
    for (float v : host) {
        if (!std::isfinite(v)) ++s.nonfinite;
        s.min = std::min(s.min, v);
        s.max = std::max(s.max, v);
        s.mean += v;
    }
    s.mean /= static_cast<double>(host.size());
    std::printf("  %-16s n=%-8zu finite=%-5s min=%.4g max=%.4g mean=%.4g\n",
                name.c_str(), s.n, s.nonfinite == 0 ? "yes" : "NO", s.min,
                s.max, s.mean);
    return s;
}

// One Euler step in H3's convention: the transformer predicts a DATA-WARD
// velocity, so the clean estimate is `x0 = x_t + sigma * v` (the `+` is the
// opposite of diffusers' usual flow-match sign). The update is then the
// `x_t`/`x0` blend at the next sigma, `x_next = r*x_t + (1-r)*x0` with
// `r = sigma_next / sigma`. This is `MiniMaxH3Scheduler.step`'s "blend" form
// (euler_update_form="blend", the checkpoint's default) for the video schedule.
void euler_step(std::vector<float> &x, const std::vector<float> &v,
                float sigma, float sigma_next) {
    const float ratio = sigma_next / sigma;
    const size_t n = std::min(x.size(), v.size());
    for (size_t i = 0; i < n; ++i) {
        const float x0 = x[i] + sigma * v[i];
        x[i] = ratio * x[i] + (1.0F - ratio) * x0;
    }
}

// ---------------------------------------------------------------------------
// body weight layer paging (--page-weights)
// ---------------------------------------------------------------------------
//
// The H3 body holds 50 `model.transformer_blocks.N` and 2
// `model.token_refiner.refiner_blocks.N`, each 16 initializers / ~206.7 MiB.
// Every block weight is read by exactly ONE concurrent level, and each block's
// reading levels form a contiguous window that does not overlap the next
// block's window (measured on h3_body_ropefix3.vkopbin: the windows are
// disjoint even after activation reuse's ALAP level rewrite, and the minimum
// reading level of every block is unchanged by it). So the 52 blocks become 52
// page bands named after the level that opens them (`level:<N>`), all 52 share
// ONE arena region sized to the largest block (the weights inside a block get
// disjoint slots inside it), and the ~32 MiB of non-block weights
// (context_embedder, proj_in, norm_out, small shared constants) stay resident.
//
// With the pager's host preload, the paged bytes are read from the file into
// host RAM once at startup; each step then copies block bytes RAM -> pinned
// staging -> the shared VRAM slot at the level seam (a host memcpy plus one
// device copy per block instead of re-reading the 11 GiB artifact every step).

struct BodyPager {
    std::unique_ptr<vkop::core::WeightPager> pager;
    // band name -> level the hook fires at
    std::unordered_map<std::string, size_t> band_level;
    std::vector<std::pair<std::string, size_t>> bands_by_level;
    size_t paged_bytes = 0;
    size_t host_bytes = 0;
    size_t resident_bytes = 0;
    size_t resident_weights = 0;
    size_t n_weights = 0;
    double preload_ms = 0.0;
    double preload_gbps = 0.0;
};

// "model.transformer_blocks.7.attn.to_q.weight" -> "model.transformer_blocks.7"
std::string h3_block_key(const std::string &name) {
    const size_t p = name.find("_blocks.");
    if (p == std::string::npos) return std::string();
    size_t e = p + 8; // "_blocks."
    const size_t digits = e;
    while (e < name.size() && name[e] >= '0' && name[e] <= '9') ++e;
    if (e == digits || e >= name.size() || name[e] != '.') return std::string();
    return name.substr(0, e);
}

// Build the paging plan from the artifact alone (before LoadModel), preload
// the paged weights into host RAM, and register the shared arena plan on `rt`.
// Returns an empty BodyPager when paging is off or nothing is paged.
BodyPager plan_body_paging(const Options &opt,
                           const std::shared_ptr<VulkanCommandPool> &pool,
                           std::shared_ptr<Runtime> &rt) {
    BodyPager out;
    if (opt.page_weights.empty() || opt.page_weights == "none") return out;

    vkop::load::VkModel model(opt.transformer_path);
    std::unordered_map<std::string, size_t> level_of_node;
    level_of_node.reserve(model.nodes.size() * 2);
    for (size_t li = 0; li < model.concurrent_execution_levels.size(); ++li) {
        for (const auto &n : model.concurrent_execution_levels[li]) {
            level_of_node[n] = li;
        }
    }
    // weight name -> the set of levels that read it
    std::unordered_map<std::string, std::vector<size_t>> readers;
    for (const auto &n : model.nodes) {
        auto it = level_of_node.find(n.name);
        if (it == level_of_node.end()) continue;
        for (const auto &in : n.inputs) {
            if (model.initializers.count(in.name) == 0) continue;
            auto &v = readers[in.name];
            if (std::find(v.begin(), v.end(), it->second) == v.end()) {
                v.push_back(it->second);
            }
        }
    }

    // Group block weights by block. A weight read by more than one level
    // (or read by none) cannot belong to a single-shot band: keep it resident.
    std::unordered_map<std::string, std::vector<std::string>> blocks;
    std::vector<std::string> block_order;
    for (const auto &kv : model.initializers) {
        const std::string key = h3_block_key(kv.first);
        auto rit = readers.find(kv.first);
        if (key.empty() || rit == readers.end() || rit->second.size() != 1) {
            out.resident_bytes += static_cast<size_t>(kv.second.size);
            ++out.resident_weights;
            continue;
        }
        if (blocks.find(key) == blocks.end()) block_order.push_back(key);
        blocks[key].push_back(kv.first);
    }
    if (blocks.empty()) {
        std::printf("  paging: no single-level block weights found; "
                    "nothing to page\n");
        return out;
    }

    // Block -> band "level:<min reader level>". Two blocks opening at the same
    // level would share one hook trigger and overwrite each other's slot;
    // refuse rather than guess.
    auto pager = std::make_unique<vkop::core::WeightPager>(rt, pool);
    std::unordered_map<std::string, std::string> group_of_block;
    std::unordered_map<size_t, std::string> block_of_level;
    for (const auto &key : block_order) {
        size_t trig = std::numeric_limits<size_t>::max();
        for (const auto &w : blocks[key]) {
            trig = std::min(trig, readers.at(w).front());
        }
        const std::string g = "level:" + std::to_string(trig);
        if (block_of_level.count(trig) != 0) {
            throw std::runtime_error(
                "paging: blocks " + block_of_level[trig] + " and " + key +
                " both open at level " + std::to_string(trig) +
                "; the level-seam schedule cannot page both");
        }
        block_of_level[trig] = key;
        group_of_block[key] = g;
    }
    // Declare in ascending trigger order so declaration order = file/schedule
    // order and the band list is deterministic.
    std::vector<std::pair<size_t, std::string>> ordered_blocks;
    ordered_blocks.reserve(block_order.size());
    for (const auto &kv : block_of_level) ordered_blocks.emplace_back(kv.first, kv.second);
    std::sort(ordered_blocks.begin(), ordered_blocks.end());
    for (const auto &[trig, key] : ordered_blocks) {
        const std::string &g = group_of_block[key];
        for (const auto &w : blocks[key]) {
            const auto &init = model.initializers.at(w);
            vkop::core::PagedSource s;
            s.name = w;
            s.path = opt.transformer_path;
            s.offset = model.initializer_file_offset +
                       model.initializer_offsets.at(w);
            s.size = init.size;
            s.group = g;
            pager->add(std::move(s));
        }
        out.band_level[g] = trig;
    }

    // --page-weights float:MiB keeps the largest bands resident up to budget;
    // "all" keeps none.
    size_t budget = 0;
    if (opt.page_weights.rfind("float:", 0) == 0) {
        const double mb = std::atof(opt.page_weights.c_str() + 6);
        budget = mb > 0.0 ? static_cast<size_t>(mb * 1048576.0) : 0;
    }
    if (budget > 0) {
        auto bands = pager->group_bytes();
        std::sort(bands.begin(), bands.end(),
                  [](const auto &a, const auto &b) {
                      return a.second > b.second;
                  });
        size_t kept = 0, kept_n = 0;
        for (const auto &b : bands) {
            if (kept + b.second > budget) break;
            kept += b.second;
            ++kept_n;
            pager->drop_group(b.first);
            out.band_level.erase(b.first);
        }
        if (kept_n > 0) {
            out.resident_bytes += kept;
            out.resident_weights += kept_n;
            std::printf("  paging: %zu largest band(s) (%.1f MiB) kept "
                        "resident under a %.1f MiB budget\n",
                        kept_n, kept / 1048576.0, budget / 1048576.0);
        }
    }
    if (pager->size() == 0) {
        std::printf("  paging: every block band fits the budget; nothing "
                    "paged\n");
        return out;
    }

    out.paged_bytes = 0;
    for (const auto &b : pager->band_bytes()) out.paged_bytes += b.second;
    out.n_weights = pager->size();
    out.bands_by_level.clear();
    for (const auto &kv : out.band_level) {
        out.bands_by_level.emplace_back(kv.first, kv.second);
    }
    std::sort(out.bands_by_level.begin(), out.bands_by_level.end(),
              [](const auto &a, const auto &b) { return a.second < b.second; });

    // Keep the paged weights in host RAM so each step's page-in is a copy out
    // of RAM instead of a pread from the 11 GiB file. The host-visible
    // VkBuffer form lets the device copy straight from system memory, so a
    // step pays the bus transfer only (no per-band host memcpy into staging).
    // VKOP_H3_PAGING_HOST_MEM=1 keeps the plain malloc home instead (memcpy
    // into pinned staging per band), e.g. when the driver's host-visible
    // allocation falls in a BAR window instead of a host heap.
    const bool plain_host =
        std::getenv("VKOP_H3_PAGING_HOST_MEM") != nullptr &&
        std::getenv("VKOP_H3_PAGING_HOST_MEM")[0] == '1';
    const auto t0 = std::chrono::steady_clock::now();
    out.host_bytes = plain_host ? pager->preload_all()
                                : pager->preload_host_visible();
    const auto t1 = std::chrono::steady_clock::now();
    out.preload_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.preload_gbps =
        out.preload_ms > 0.0
            ? (static_cast<double>(out.host_bytes) / 1e9) /
                  (out.preload_ms / 1e3)
            : 0.0;

    vkop::core::PagedArenaPlan plan;
    plan.names = pager->names();
    // All bands reuse ONE region; the weights INSIDE a band get disjoint
    // offsets (they are live together).
    plan.share_slots = true;
    plan.slot_of = pager->slot_groups();
    rt->set_paged_initializers(std::move(plan));
    out.pager = std::move(pager);
    return out;
}

// After LoadModel: bind the pager to the runtime's level seam and check the
// plan against the schedule the runtime will actually run (with activation
// reuse's ALAP rewrite already applied). Fail-closed: a band whose weights
// are read outside [trigger, next trigger) would read stale bytes silently.
void attach_body_paging(BodyPager &bp, std::shared_ptr<Runtime> &rt,
                        size_t &calls, size_t &bytes, double &host_ms,
                        double &dev_ms) {
    if (!bp.pager) return;
    bp.pager->attach_to(rt, [&](const vkop::core::PageStats &s) {
        ++calls;
        bytes += s.bytes;
        host_ms += s.host_ms;
        dev_ms += s.device_ms;
        static const bool verbose =
            std::getenv("VKOP_H3_PAGING_VERBOSE") != nullptr;
        if (verbose) {
            std::printf("    page-in %zu B (%.1f MiB, host %.1f + dev %.1f "
                        "ms)\n",
                        s.bytes, s.bytes / 1048576.0, s.host_ms, s.device_ms);
        }
    });
    const auto paged = rt->unloaded_initializers();
    if (paged.size() != bp.n_weights) {
        throw std::runtime_error(
            "paging: LoadModel routed " + std::to_string(paged.size()) +
            " of " + std::to_string(bp.n_weights) +
            " paged weight(s) into the arena");
    }
    // Validate band windows against the runtime's (post-ALAP) schedule.
    const auto first_read = rt->initializer_first_read_levels();
    const auto &bands = bp.bands_by_level; // ascending level
    const auto slot_of = bp.pager->slot_groups();
    for (const auto &kv : slot_of) {
        auto bit = bp.band_level.find(kv.second);
        if (bit == bp.band_level.end()) {
            throw std::runtime_error("paging: weight '" + kv.first +
                                     "' has unknown band '" + kv.second + "'");
        }
        auto fit = first_read.find(kv.first);
        if (fit == first_read.end()) {
            throw std::runtime_error(
                "paging: weight '" + kv.first + "' is not read by any level");
        }
        size_t hi = std::numeric_limits<size_t>::max();
        for (const auto &b : bands) {
            if (b.second > bit->second) {
                hi = b.second;
                break;
            }
        }
        if (fit->second < bit->second || fit->second >= hi) {
            throw std::runtime_error(
                "paging: weight '" + kv.first + "' first read at level " +
                std::to_string(fit->second) + " is outside its band's window [" +
                std::to_string(bit->second) + ", " +
                std::to_string(hi) +
                "); activation-reuse ALAP moved a reader across a band "
                "boundary -- the paging plan does not match this schedule");
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
    // Line-buffer stdout even when redirected: a run is tens of GPU-seconds per
    // step, and block buffering hides progress until the process exits.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);

    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 2;
    }

    Logger::getInstance().setLevel(LOG_ERROR);

    // A missing `--save` directory would silently drop every output (the
    // writers just fail to open their file), which reads as "the run produced
    // nothing". Create it up front.
    if (!opt.save_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(opt.save_dir, ec);
        if (ec) {
            std::fprintf(stderr, "cannot create %s: %s\n", opt.save_dir.c_str(),
                         ec.message().c_str());
            return 2;
        }
    }

    std::shared_ptr<VulkanDevice> dev;
    try {
        const auto &phys = VulkanInstance::getVulkanInstance().getPhysicalDevices();
        for (auto *pdev : phys) {
            auto candidate = std::make_shared<VulkanDevice>(pdev);
            // llvmpipe is a software device; picking it would time a CPU
            // rasterizer and prove nothing about the target GPU.
            if (candidate->getDeviceName().find("llvmpipe") != std::string::npos) {
                continue;
            }
            dev = candidate;
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "vulkan init failed: %s\n", e.what());
        return 1;
    }
    if (!dev) {
        std::fprintf(stderr, "no usable Vulkan device\n");
        return 1;
    }
    std::printf("gpu: %s\n", dev->getDeviceName().c_str());
    auto pool = std::make_shared<VulkanCommandPool>(dev);

    int failures = 0;

    // -----------------------------------------------------------------
    // REAL conditioning, computed before the sampler runs
    // -----------------------------------------------------------------
    //
    // Three host-side pieces the graphs deliberately omit:
    //   tokenizer      -> input_ids          (Qwen2 BPE, same as the LLM's)
    //   text_encoder   -> prompt_embeds      (Qwen3-VL tower, hidden_states[50])
    //   checkpoint MLP -> temb               (time_proj + time_embedder)
    // When any is missing the denoiser falls back to synthetic inputs, which
    // still exercises the graph but produces noise.
    std::vector<float> prompt_embeds;      // [n_text, 5120]
    std::vector<float> real_temb;          // [num_timesteps, 2688]
    int n_text_tokens = 0;
    // The denoiser's last `sample`, as `[C, F, H, W]` latents: the VAE's input.
    // Empty when the transformer did not run.
    std::vector<float> video_latents;


    // The sigma grids the sampler below walks. They are built here, before the
    // timestep MLP, because `temb` needs rows for every DISTINCT timestep (the
    // AdaLN modulation is a function of t).
    //
    // Video and audio run their own schedules -- `scheduler/` has shift 12 and
    // `audio_scheduler/` shift 3 -- so one step sees two different timesteps and
    // `timestep_indices` is what tells the graph which row each packed row
    // wants. `MiniMaxH3Scheduler.set_timesteps`: `t = 1 - sigma` over
    // `shift*base/(1+(shift-1)*base)` for `base = linspace(1, 0, steps+1)`.
    const int steps = std::max(1, opt.steps);
    auto build_grid = [steps](float shift) {
        std::vector<float> g(static_cast<size_t>(steps) + 1);
        for (int i = 0; i <= steps; ++i) {
            const float base =
                1.0F - static_cast<float>(i) / static_cast<float>(steps);
            g[static_cast<size_t>(i)] = shift * base / (1.0F + (shift - 1.0F) * base);
        }
        return g;
    };
    const std::vector<float> sigmas = build_grid(12.0F);       // video
    const std::vector<float> audio_sigmas = build_grid(3.0F);  // audio

    const bool want_text = !opt.text_encoder_path.empty() && !opt.prompt.empty();
    if (want_text) {
        if (opt.tokenizer_path.empty()) {
            throw std::runtime_error(
                "--prompt needs --tokenizer <bin> (qwen3_vl.bin works: H3's "
                "tokenizer is byte-identical)");
        }
#if defined(H3_HAVE_TOKENIZER)
        qwen::Tokenizer tok;
        tok.load(opt.tokenizer_path);
        const std::vector<uint32_t> ids = tok.encode(opt.prompt);
        if (ids.empty()) {
            throw std::runtime_error("--prompt produced no input tokens");
        }
        n_text_tokens = static_cast<int>(ids.size());
        std::printf("\n[text] prompt -> %d token(s)\n", n_text_tokens);

        auto rt_te = std::make_shared<Runtime>(pool, opt.text_encoder_path,
                                               /*precision=*/1);
        rt_te->set_backend_buffer(true);
        rt_te->LoadModel();

        std::vector<int64_t> id64(ids.begin(), ids.end());
        upload_i64(rt_te, pool, "input_ids", id64,
                          {1, static_cast<uint32_t>(n_text_tokens)});

        // Strictly-causal additive mask, in the graph's own dtype.
        auto bias_t = rt_te->GetInput("attention_bias");
        if (!bias_t) throw std::runtime_error("text encoder has no attention_bias");
        const bool bias_fp32 = bias_t->dtype() == typeid(float);
        const float neg = bias_fp32 ? -1.0e4F : -65504.0F;
        std::vector<float> bias(static_cast<size_t>(n_text_tokens) * n_text_tokens,
                                0.0F);
        for (int r = 0; r < n_text_tokens; ++r) {
            for (int c = r + 1; c < n_text_tokens; ++c) {
                bias[static_cast<size_t>(r) * n_text_tokens + c] = neg;
            }
        }
        upload_float(rt_te, pool, "attention_bias", bias,
                     {1, 1, static_cast<uint32_t>(n_text_tokens),
                      static_cast<uint32_t>(n_text_tokens)});

        auto ms = rt_te->Run();
        rt_te->ReadResult();
        auto pe = rt_te->GetOutput("prompt_embeds");
        if (!pe) throw std::runtime_error("text encoder produced no prompt_embeds");
        const std::vector<int> pe_shape = pe->getShape();
        if (pe_shape.size() != 3 || pe_shape[0] != 1 ||
            pe_shape[1] != n_text_tokens ||
            pe_shape[2] != kTextFeatureDim) {
            throw std::runtime_error(
                "text encoder prompt_embeds shape must be [1, seq, 5120]");
        }
        prompt_embeds = tensor_to_float(pe);
        // Diagnostic: `VKOP_H3_TEXT_SCALE=<f>` multiplies prompt_embeds before
        // it reaches the denoiser. Qwen3-VL's `hidden_states[50]` is
        // pre-final-norm and carries outlier channels (absmax ~1.5e4 against a
        // mean near 0.4), so this isolates "the conditioner's scale" from "the
        // denoiser's math" when a run goes non-finite.
        if (const char *ts = std::getenv("VKOP_H3_TEXT_SCALE")) {
            const float f = std::strtof(ts, nullptr);
            if (f != 1.0F && std::isfinite(f) && f != 0.0F) {
                for (float &x : prompt_embeds) x *= f;
                std::printf("[text] prompt_embeds scaled by %.6g\n", f);
            }
        }
        double sum = 0.0F, amax = 0.0F;
        size_t nonfinite = 0;
        for (float x : prompt_embeds) {
            if (!std::isfinite(x)) {
                ++nonfinite;
                continue;
            }
            sum += x;
            amax = std::max(amax, static_cast<double>(std::fabs(x)));
        }
        std::printf("[text] prompt_embeds [%d, %d] in %.0f ms  nonfinite=%zu "
                    "absmax=%.3f mean=%.4f\n",
                    n_text_tokens, kTextFeatureDim, ms, nonfinite, amax,
                    sum / static_cast<double>(prompt_embeds.size()));
        if (nonfinite != 0) ++failures;
#else
        throw std::runtime_error(
            "built without the tokenizer (ENABLE_LLM_CHAT off and "
            "llm/tokenizer unavailable); rebuild with the tokenizer");
#endif
    }

    // Per step, the DISTINCT timesteps of the packed sequence, `sorted`
    // ascending, plus each modality's index into them -- exactly
    // `MiniMaxH3PrepareLayoutStep.build_row_timesteps`'s
    // `torch.unique(row_timesteps, sorted=True, return_inverse=True)`.
    // Video and audio run different shifts, so a step usually has two rows; at
    // step 0 both sigmas are 1 and they collapse to one. Text rows inherit the
    // video timestep (they never reach an output head), so they share its row.
    std::vector<int> step_row_offset(static_cast<size_t>(steps) + 1, 0);
    std::vector<int> step_row_count(static_cast<size_t>(steps), 1);
    std::vector<int> audio_row_index(static_cast<size_t>(steps), 0);
    std::vector<float> temb_times;

    for (int i = 0; i < steps; ++i) {
        const float vt = 1.0F - sigmas[static_cast<size_t>(i)];
        const float at = 1.0F - audio_sigmas[static_cast<size_t>(i)];
        step_row_offset[static_cast<size_t>(i)] =
            static_cast<int>(temb_times.size());
        if (at > vt) {
            // sigma_video > sigma_audio for every interior base, so the video t
            // is the smaller of the two.
            temb_times.push_back(vt);
            temb_times.push_back(at);
            step_row_count[static_cast<size_t>(i)] = 2;
            audio_row_index[static_cast<size_t>(i)] = 1;
        } else {
            temb_times.push_back(vt);
            step_row_count[static_cast<size_t>(i)] = 1;
            audio_row_index[static_cast<size_t>(i)] = 0;
        }
    }
    step_row_offset[static_cast<size_t>(steps)] =
        static_cast<int>(temb_times.size());

    if (!opt.checkpoint_dir.empty()) {
        h3::TimestepMLP mlp(opt.checkpoint_dir);
        real_temb = mlp.run(temb_times);
        if (mlp.out_dim() != kTembDim) {
            throw std::runtime_error("timestep MLP out_dim " +
                                     std::to_string(mlp.out_dim()) +
                                     " != the graph's 2688");
        }
        std::printf("[temb] checkpoint timestep MLP loaded (%d -> %d), %zu row(s), "
                    "t = %.4f .. %.4f, %d row(s) on the busiest step\n",
                    mlp.hidden(), mlp.out_dim(), temb_times.size(),
                    temb_times.front(), temb_times.back(),
                    *std::max_element(step_row_count.begin(),
                                      step_row_count.end()));
    }

    // -----------------------------------------------------------------
    // adaln prelude: build every timestep's modulation table up front
    // -----------------------------------------------------------------
    //
    // A denoiser sliced by `h3_split_adaln.py` carries no `adaln_proj.linear`
    // weights; each block reads a graph input `adaln_table_<b>` of shape
    // `[T, 6, 5376]` instead. Those are a pure function of the timestep
    // (`linear(silu(temb))`), and `temb_times` already enumerates every
    // distinct timestep the whole sampler will visit, so ONE prelude pass
    // computes them for all steps.
    //
    // The phase swap is what makes a 20 GB card hold the released canvas: the
    // adaln weights are 6.5 GB (35% of the artifact), so peak is
    // max(prelude, body) instead of their sum. The prelude Runtime is
    // destroyed before the body is loaded, and the tables travel through host
    // memory like `prompt_embeds` does.
    //
    // Row order is `temb_times`, i.e. the same order `real_temb` is packed in,
    // so a step's rows are `step_row_offset[step] .. +step_row_count[step]` --
    // exactly the slice the per-step `temb` upload already uses.
    std::vector<std::vector<float>> adaln_tables;  // [block][3T * 6 * 5376]
    // Rows per block table. The prelude emits [T, 96768] where the second axis
    // is 6 * hidden * MINIMAX_H3_MODALITY_NUM (three modalities), and the row
    // count the body indexes is T * 3 -- `adaln_indices = timestep_indices * 3
    // + token_tags` reaches 3T-1. Deriving this as `elements / shape.back()`
    // gives T, i.e. one third of the table, and the upload then drops the two
    // modality variants for every timestep. Measured cost of getting this
    // wrong is not a crash: the video rows read text-modality modulation.
    int adaln_rows = 0;
    int adaln_modalities = 3;
    if (!opt.prelude_path.empty()) {
        try {
            if (real_temb.empty()) {
                throw std::runtime_error(
                    "--prelude needs --checkpoint: the tables are a function\n"
                    "of temb, which the checkpoint's timestep MLP produces");
            }
            auto rt_pre = std::make_shared<Runtime>(pool, opt.prelude_path,
                                                    /*precision=*/0);
            rt_pre->set_backend_buffer(true);
            rt_pre->LoadModel();
            upload_float(rt_pre, pool, "temb", real_temb,
                         {static_cast<uint32_t>(real_temb.size() / kTembDim),
                          static_cast<uint32_t>(kTembDim)});
            const auto t0 = std::chrono::steady_clock::now();
            rt_pre->Run();
            rt_pre->ReadResult();
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();

            // The prelude declares `adaln_table_<b>` for b = 0..N-1 and
            // nothing else; its count must match the body's inputs or a block
            // would read a table nobody built.
            for (int b = 0;; ++b) {
                auto t = rt_pre->GetOutput("adaln_table_" + std::to_string(b));
                if (!t) break;
                std::vector<float> host = tensor_to_float(t);
                // The prelude emits [T, 6 * hidden * 3], so one timestep is
                // THREE rows -- [t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...] -- the
                // layout `timestep_indices * 3 + token_tags` addresses.
                //
                // The row WIDTH therefore is not `shape.back()`: that is the
                // whole 96768-wide modulation vector for one timestep, not one
                // row. Dividing by it yields T and silently uploads a third of
                // the table.
                const auto shape = t->getShape();
                const int hidden = kHidden;  // 5376, the body's residual width
                const int per_row = 6 * hidden;
                if (shape.empty() || shape.back() % per_row != 0) {
                    throw std::runtime_error(
                        "adaln_table_" + std::to_string(b) + " has last dim " +
                        std::to_string(shape.empty() ? 0 : shape.back()) +
                        ", not a multiple of 6 * hidden = " +
                        std::to_string(per_row));
                }
                adaln_modalities =
                    static_cast<int>(shape.back() / per_row);
                const size_t row = static_cast<size_t>(per_row);
                if (row == 0 || host.size() % row != 0) {
                    throw std::runtime_error(
                        "adaln_table_" + std::to_string(b) + " has " +
                        std::to_string(host.size()) +
                        " elements, not a multiple of its row width " +
                        std::to_string(per_row));
                }
                const int rows_here = static_cast<int>(host.size() / row);
                if (adaln_rows == 0) {
                    adaln_rows = rows_here;
                } else if (rows_here != adaln_rows) {
                    throw std::runtime_error(
                        "adaln_table_" + std::to_string(b) +
                        " has a different row count than adaln_table_0");
                }
                adaln_tables.push_back(std::move(host));
            }
            if (adaln_tables.empty()) {
                throw std::runtime_error("prelude produced no adaln_table_*");
            }
            std::printf(
                "[prelude] %s\n  %zu block table(s) x [%d, %d] (%d timestep(s) "
                "x %d modalities x %d) in %.0f ms\n",
                opt.prelude_path.c_str(), adaln_tables.size(), adaln_rows,
                6 * kHidden, adaln_rows / adaln_modalities, adaln_modalities,
                6 * kHidden, ms);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "prelude: %s\n", e.what());
            return 1;
        }
        // The prelude Runtime dies here, taking its 6.5 GB with it.
    }

    // -----------------------------------------------------------------
    // denoiser: one graph forward per denoising step
    // -----------------------------------------------------------------
    if (!opt.transformer_path.empty()) {
        try {
            // The layout uses the REAL prompt length when one was encoded.
            Layout l;
            if (n_text_tokens > 0) {
                h3::LayoutSpec spec;
                spec.num_text_tokens = n_text_tokens;
                spec.num_latent_frames = opt.latent_frames;
                spec.latent_height = opt.latent_h;
                spec.latent_width = opt.latent_w;
                spec.num_audio_latents = opt.audio_latents;
                spec.audio_channels = 2;
                spec.patch_t = 1; spec.patch_h = 2; spec.patch_w = 2;
                const h3::PackedLayout pl = h3::build_packed_layout(spec);
                l.n_text = pl.n_text; l.n_audio = pl.n_audio;
                l.n_video = pl.n_video; l.seq = pl.seq;
                l.token_tags = pl.token_tags;
                l.timestep_indices = pl.timestep_indices;
                l.position_ids = pl.position_ids;
                l.video_indices = pl.video_indices;
                l.audio_indices = pl.audio_indices;
                l.text_indices = pl.text_indices;
                l.pack_order = pl.pack_order;
                if (!l.audio_indices.empty() && !opt.with_audio) {
                    // video-only graph has no audio rows
                    l.n_audio = 0; l.seq = l.n_text + l.n_video;
                }
            } else {
                l = build_layout(opt);
            }
            std::printf(
                "\n[transformer] %s\n  layout: text=%d audio=%d video=%d "
                "seq=%d steps=%d%s\n",
                opt.transformer_path.c_str(), l.n_text, l.n_audio, l.n_video,
                l.seq, opt.steps,
                n_text_tokens > 0 ? " (real text conditioning)" : "");

            // precision=1: the artifacts are converted -q fp16, and the fp16
            // shader family is what they embed.
            auto rt = std::make_shared<Runtime>(pool, opt.transformer_path,
                                                /*precision=*/1);
            // Conv3d/MatMul/all the vector ops below live on the buffer
            // backend; the image backend has no 5-D conv.
            rt->set_backend_buffer(true);
            // Layer paging: plan before LoadModel (the arena is allocated
            // there), attach the per-level hook after. Off by default.
            BodyPager bp =
                plan_body_paging(opt, pool, rt);
            rt->LoadModel();
            size_t page_calls = 0, page_bytes = 0;
            double page_host_ms = 0.0, page_dev_ms = 0.0;
            if (bp.pager) {
                attach_body_paging(bp, rt, page_calls, page_bytes, page_host_ms,
                                   page_dev_ms);
                std::printf(
                    "  paging: %zu band(s), %zu weight(s), %.1f MiB paged, "
                    "arena %.1f MiB, host preload %.1f MiB in %.0f ms "
                    "(%.1f GB/s); %zu weight(s) %.1f MiB resident\n",
                    bp.band_level.size(), bp.n_weights,
                    bp.paged_bytes / 1048576.0,
                    rt->paged_arena() ? rt->paged_arena()->getSize() / 1048576.0
                                      : 0.0,
                    bp.host_bytes / 1048576.0, bp.preload_ms,
                    bp.preload_gbps,
                    bp.resident_weights, bp.resident_bytes / 1048576.0);
            }

            const size_t n_vid =
                static_cast<size_t>(l.n_video) * kVideoFeatureDim;
            const size_t n_aud =
                static_cast<size_t>(l.n_audio) * kAudioFeatureDim;
            const size_t n_txt =
                static_cast<size_t>(l.n_text) * kTextFeatureDim;

            // The noisy rows. The host owns the sampler; the graph only sees
            // the current x_t. When a prompt was encoded, `text` is the real
            // conditioner output; otherwise it is noise (a graph smoke test).
            std::vector<float> video = randn_f32(n_vid, 0x1234u);
            std::vector<float> audio = randn_f32(n_aud, 0x5678u);
            const std::vector<float> text =
                prompt_embeds.empty()
                    ? random_f32(n_txt, -1.0F, 1.0F, 0x9abcu)
                    : prompt_embeds;
            upload_float(rt, pool, "hidden_states", video,
                         {1, static_cast<uint32_t>(l.n_video), kVideoFeatureDim});
            upload_float(rt, pool, "encoder_hidden_states", text,
                         {1, static_cast<uint32_t>(l.n_text),
                          static_cast<uint32_t>(kTextFeatureDim)});
            // With a real checkpoint, `temb` and the adaln tables are sliced
            // and uploaded per step (see the step loop): each step only reads
            // the 1-2 distinct timesteps it visits. The synthetic path has a
            // single row and uploads it once here.
            if (real_temb.empty()) {
                const std::vector<float> temb = make_temb(1, 0xdef0u);
                upload_float(rt, pool, "temb", temb, {1, kTembDim});
                upload_i64(rt, pool, "timestep_indices", l.timestep_indices,
                           {static_cast<uint32_t>(l.seq)});
            }
            upload_i64(rt, pool, "token_tags", l.token_tags,
                       {static_cast<uint32_t>(l.seq)});
            upload_float(rt, pool, "position_ids", l.position_ids,
                         {static_cast<uint32_t>(l.seq), 3});
            upload_i64(rt, pool, "video_indices", l.video_indices,
                       {static_cast<uint32_t>(l.n_video)});
            upload_i64(rt, pool, "text_indices", l.text_indices,
                       {static_cast<uint32_t>(l.n_text)});

            // The sliced denoiser's adaln tables. Uploaded PER STEP: each
            // step reads only its 1-2 distinct timesteps (3-6 rows), so the
            // device buffers stay at that size instead of holding all 99
            // timesteps x 3 modalities x 50 blocks (~0.9 GB of bf16). The
            // host tables shrink to bf16 too (~1.8 GiB -> ~0.9 GiB).
            //
            // A body that expects a table the prelude did not build reads
            // whatever the runtime left in the buffer -- measured all zeros,
            // which zeroes AdaLN's shift/scale/gate and silently removes both
            // the timestep and the conditioning from every block. That is not
            // a crash, so it has to be checked here.
            bool adaln_bf16 = false;
            std::vector<std::vector<uint16_t>> adaln_tables_bf16; // [block]
            std::vector<std::vector<uint32_t>> adaln_dims;        // [block]
            int adaln_step_rows_max = 0;
            if (!adaln_tables.empty()) {
                // The sampler's row count is the number of DISTINCT timesteps it
                // visits. The tables hold one timestep per modality block, so
                // the two counts differ by `adaln_modalities` -- compare the
                // timestep counts, not the row counts.
                const int table_timesteps = adaln_rows / adaln_modalities;
                if (table_timesteps !=
                    step_row_offset[static_cast<size_t>(steps)]) {
                    throw std::runtime_error(
                        "prelude built " + std::to_string(table_timesteps) +
                        " distinct timestep(s) (" + std::to_string(adaln_rows) +
                        " row(s) / " + std::to_string(adaln_modalities) +
                        " modalities) but the sampler visits " +
                        std::to_string(
                            step_row_offset[static_cast<size_t>(steps)]) +
                        "; the two disagree on the timestep grid");
                }
                auto probe0 = rt->GetInput("adaln_table_0");
                if (!probe0) {
                    throw std::runtime_error(
                        "prelude built " + std::to_string(adaln_tables.size()) +
                        " table(s) but this denoiser has no graph input "
                        "`adaln_table_0`; the prelude and the body come from "
                        "different splits");
                }
                adaln_bf16 =
                    probe0->elem_kind() == vkop::core::ElemKind::kBFloat16;
                const size_t per_row = static_cast<size_t>(6 * kHidden);
                for (size_t b = 0; b < adaln_tables.size(); ++b) {
                    const std::string name = "adaln_table_" + std::to_string(b);
                    auto probe = rt->GetInput(name);
                    if (!probe) {
                        throw std::runtime_error(
                            "prelude built " + std::to_string(adaln_tables.size()) +
                            " table(s) but this denoiser has no graph input `" +
                            name +
                            "`; the prelude and the body come from different "
                            "splits");
                    }
                    // Shape each step's upload like the body declares it
                    // ([rows, 6, h]), not like the prelude emits it
                    // ([rows, 6*h]): the element count is identical and the
                    // body's own dims are what its `Shape(adaln_table_b)`
                    // slice arithmetic reads.
                    std::vector<uint32_t> dims;
                    const auto in_shape = probe->getShape();
                    dims.push_back(0); // rows, filled in per step
                    for (size_t d = 1; d < in_shape.size(); ++d) {
                        dims.push_back(static_cast<uint32_t>(in_shape[d]));
                    }
                    adaln_dims.push_back(dims);
                    // Preallocate to the widest step so ResizeInput never
                    // churns a VkBuffer between 3-row and 6-row steps.
                    adaln_step_rows_max =
                        std::max(adaln_step_rows_max,
                                 *std::max_element(step_row_count.begin(),
                                                   step_row_count.end()) *
                                     adaln_modalities);
                    // Convert to bf16 once here and free the fp32 copy so the
                    // host tables take half the memory (~1.8 GiB -> ~0.9 GiB).
                    if (adaln_bf16) {
                        std::vector<uint16_t> bits(adaln_tables[b].size());
                        for (size_t i = 0; i < bits.size(); ++i) {
                            bits[i] = static_cast<uint16_t>(
                                vkop::core::float_to_bf16(adaln_tables[b][i]));
                        }
                        adaln_tables_bf16.push_back(std::move(bits));
                        std::vector<float>().swap(adaln_tables[b]);
                    }
                }
                std::printf(
                    "  adaln: %zu table(s) per step, max %d row(s) x %d "
                    "wide (%s)\n",
                    adaln_tables.size(), adaln_step_rows_max,
                    static_cast<int>(per_row), adaln_bf16 ? "bf16" : "fp32");
            } else if (rt->GetInput("adaln_table_0")) {
                // The body was sliced but no prelude was given. Every block's
                // modulation would be whatever the buffer happened to hold.
                throw std::runtime_error(
                    "this denoiser takes `adaln_table_*` inputs (it was sliced "
                    "by h3_split_adaln.py) but --prelude was not given; its\n"
                    "AdaLN modulation would be uninitialized");
            }

            // `pack_order` is NOT audio-only. The body's row-to-source mapping
            // gathers through it whether or not audio rows exist: with
            // `n_audio == 0` it is still a `[seq]` permutation (text then
            // video), and leaving it unuploaded made the graph gather through
            // whatever the buffer happened to hold -- measured as a 5376-wide
            // adaln operand at +-3.4e10 and a scalar at 2.2e17 in a run that
            // otherwise produced finite output. Uploading it unconditionally
            // is what `build_packed_layout` already computes.
            upload_i64(rt, pool, "pack_order", l.pack_order,
                       {static_cast<uint32_t>(l.seq)});

            const bool joint = l.n_audio > 0;
            if (joint) {
                upload_float(rt, pool, "audio_hidden_states", audio,
                             {1, static_cast<uint32_t>(l.n_audio),
                              kAudioFeatureDim});
                upload_i64(rt, pool, "audio_indices", l.audio_indices,
                           {static_cast<uint32_t>(l.n_audio)});
            }

            const bool real_mlp = !real_temb.empty();

            for (int step = 0; step < steps; ++step) {
                if (real_mlp) {
                    // Slice this step's rows out of the prelude tables and
                    // `temb`: the distinct timesteps of step `step` are
                    // `step_row_offset[step] .. +step_row_count[step]`, and
                    // each timestep owns `adaln_modalities` table rows. Index
                    // `timestep_indices` is local to this step's slice: video/
                    // text select row 0, audio selects `audio_row_index[step]`
                    // (0 or 1). The per-step `temb` slice feeds the norm_out
                    // head the same way.
                    const int off = step_row_offset[static_cast<size_t>(step)];
                    const int cnt = step_row_count[static_cast<size_t>(step)];
                    std::vector<int64_t> idx = l.timestep_indices;
                    for (int r : l.audio_indices) {
                        idx[static_cast<size_t>(r)] =
                            audio_row_index[static_cast<size_t>(step)];
                    }
                    upload_i64(rt, pool, "timestep_indices", idx,
                               {static_cast<uint32_t>(l.seq)});

                    const size_t n_rows =
                        static_cast<size_t>(cnt) * kTembDim;
                    const size_t temb_off = static_cast<size_t>(off) * kTembDim;
                    std::vector<float> temb_step(
                        real_temb.begin() + static_cast<std::ptrdiff_t>(temb_off),
                        real_temb.begin() +
                            static_cast<std::ptrdiff_t>(temb_off + n_rows));
                    upload_float(rt, pool, "temb", temb_step,
                                 {static_cast<uint32_t>(cnt),
                                  static_cast<uint32_t>(kTembDim)});

                    if (!adaln_tables.empty()) {
                        // Tables are stored row-major at the prelude's row
                        // width `6 * kHidden` (one row per modality): a
                        // timestep owns `adaln_modalities` consecutive rows.
                        const size_t per_row = static_cast<size_t>(6 * kHidden);
                        const size_t elem_off =
                            static_cast<size_t>(off) * adaln_modalities * per_row;
                        const size_t elem_cnt =
                            static_cast<size_t>(cnt) * adaln_modalities * per_row;
                        const uint32_t rows_here =
                            static_cast<uint32_t>(cnt * adaln_modalities);
                        if (adaln_bf16) {
                            for (size_t b = 0; b < adaln_tables_bf16.size();
                                 ++b) {
                                const std::string name =
                                    "adaln_table_" + std::to_string(b);
                                std::vector<uint32_t> dims = adaln_dims[b];
                                dims[0] = rows_here;
                                upload<uint16_t>(
                                    rt, pool, name,
                                    std::vector<uint16_t>(
                                        adaln_tables_bf16[b].begin() +
                                            static_cast<std::ptrdiff_t>(elem_off),
                                        adaln_tables_bf16[b].begin() +
                                            static_cast<std::ptrdiff_t>(
                                                elem_off + elem_cnt)),
                                    dims);
                            }
                        } else {
                            for (size_t b = 0; b < adaln_tables.size(); ++b) {
                                const std::string name =
                                    "adaln_table_" + std::to_string(b);
                                std::vector<uint32_t> dims = adaln_dims[b];
                                dims[0] = rows_here;
                                upload<float>(
                                    rt, pool, name,
                                    std::vector<float>(
                                        adaln_tables[b].begin() +
                                            static_cast<std::ptrdiff_t>(elem_off),
                                        adaln_tables[b].begin() +
                                            static_cast<std::ptrdiff_t>(
                                                elem_off + elem_cnt)),
                                    dims);
                            }
                        }
                    }
                }
                const size_t pc0 = page_calls, pb0 = page_bytes;
                const double ph0 = page_host_ms, pd0 = page_dev_ms;
                auto ms = rt->Run();
                std::printf("  step %d/%d  t=%.4f sigma=%.4f->%.4f  run %.1f ms\n",
                            step + 1, steps, 1.0F - sigmas[static_cast<size_t>(step)],
                            sigmas[static_cast<size_t>(step)],
                            sigmas[static_cast<size_t>(step) + 1], ms);
                if (page_calls != pc0) {
                    std::printf("    paged %zu band(s), %.1f MiB in %.1f ms "
                                "(host %.1f + dev %.1f)\n",
                                page_calls - pc0,
                                (page_bytes - pb0) / 1048576.0,
                                (page_host_ms - ph0) + (page_dev_ms - pd0),
                                page_host_ms - ph0, page_dev_ms - pd0);
                }

                auto s = rt->GetOutput("sample");
                if (!s) {
                    std::fprintf(stderr, "  no `sample` output on this graph\n");
                    ++failures;
                    break;
                }
                rt->ReadResult();
                // Feed the velocity back through one Euler step, then upload
                // the next x_t. Readback is a host->device round trip, which is
                // exactly what a sampler does between steps.
                Stats st = summarize(rt, pool, "sample");
                if (st.nonfinite != 0) ++failures;
                if (joint) {
                    Stats at = summarize(rt, pool, "audio_sample");
                    if (at.nonfinite != 0) ++failures;
                }
                if (st.n == 0) break;

                // Reuse the last step's velocity rather than re-reading it: a
                // real sampler reads `sample` and applies the scheduler, which
                // is the same shape the graph wrote.
                const std::vector<float> vel = tensor_to_float(s);
                euler_step(video, vel, sigmas[step], sigmas[step + 1]);
                upload_float(rt, pool, "hidden_states", video,
                             {1, static_cast<uint32_t>(l.n_video),
                              kVideoFeatureDim});
                if (joint && !audio.empty()) {
                    auto a = rt->GetOutput("audio_sample");
                    if (a) {
                        const std::vector<float> avel = tensor_to_float(a);
                        // The audio rows step down their OWN schedule
                        // (`audio_scheduler/`, shift 3), not the video one.
                        euler_step(audio, avel, audio_sigmas[step],
                                   audio_sigmas[step + 1]);
                        upload_float(rt, pool, "audio_hidden_states", audio,
                                     {1, static_cast<uint32_t>(l.n_audio),
                                      kAudioFeatureDim});
                    }
                }
            }

            // The denoiser speaks patch rows; the VAE speaks volumes. Undo
            // `patchify` here, exactly as `MiniMaxH3AfterDenoiseStep` does
            // (frame-major row order, patch axes innermost).
            video_latents = h3::unpatchify(
                video, kVideoFeatureDim / (1 * 2 * 2), opt.latent_frames,
                opt.latent_h, opt.latent_w, /*pt=*/1, /*ph=*/2, /*pw=*/2);
            std::printf("  latents [%d, %d, %d, %d]\n", kVaeLatentChannels,
                        opt.latent_frames, opt.latent_h, opt.latent_w);

            if (!opt.save_dir.empty()) {
                std::string path = opt.save_dir + "/sample.f32";
                std::FILE *f = std::fopen(path.c_str(), "wb");
                if (!f) {
                    std::fprintf(stderr, "  cannot write %s\n", path.c_str());
                    ++failures;
                } else {
                    std::fwrite(video.data(), sizeof(float), video.size(), f);
                    std::fclose(f);
                    std::printf("  saved %s (%zu floats)\n", path.c_str(),
                                video.size());
                }
                if (joint) {
                    // Audio rows are channel-major: row c*T + t, 32 features
                    // (MiniMaxH3AfterDenoiseStep reshapes (2, T, 32) and
                    // permutes to (2, 32, T)).
                    std::string apath = opt.save_dir + "/audio.f32";
                    std::FILE *af = std::fopen(apath.c_str(), "wb");
                    if (!af) {
                        std::fprintf(stderr, "  cannot write %s\n",
                                     apath.c_str());
                        ++failures;
                    } else {
                        std::fwrite(audio.data(), sizeof(float), audio.size(),
                                    af);
                        std::fclose(af);
                        std::printf("  saved %s (%zu floats)\n", apath.c_str(),
                                    audio.size());
                    }
                }
            }
            if (joint && !opt.audio_vae_path.empty()) {
                try {
                    const int T = opt.audio_latents;
                    if (audio.size() !=
                        static_cast<size_t>(2 * T * kAudioFeatureDim)) {
                        throw std::runtime_error(
                            "audio latent rows are not [2, T, 32]");
                    }
                    // Reference: audio_rows.reshape(2, T, 32).permute(0,2,1)
                    // -> z in normalized latent space, [2, 32, T].
                    std::vector<float> zn(static_cast<size_t>(2) *
                                          kAudioFeatureDim * T);
                    for (int c = 0; c < 2; ++c) {
                        for (int t = 0; t < T; ++t) {
                            const size_t row =
                                static_cast<size_t>(c * T + t) *
                                kAudioFeatureDim;
                            for (int f = 0; f < kAudioFeatureDim; ++f) {
                                zn[(static_cast<size_t>(c) *
                                        kAudioFeatureDim +
                                    f) *
                                       T +
                                   t] =
                                    audio[row + static_cast<size_t>(f)];
                            }
                        }
                    }
                    std::printf("\n[audio_vae] %s\n  latents [2, %d, %d]\n",
                                opt.audio_vae_path.c_str(), kAudioFeatureDim,
                                T);
                    auto art = std::make_shared<Runtime>(
                        pool, opt.audio_vae_path, /*precision=*/0);
                    art->set_backend_buffer(true);
                    art->LoadModel();
                    // Two exporter contracts exist:
                    //   * `h3_export_fl2va_audio_vae.py`: input `z` [2,32,1,T]
                    //     with the `z*std+mean` denormalization folded into
                    //     dec_in_proj, output `wave` [2,1,1,T*800];
                    //   * the diffusers-layout exporter: input `latents`
                    //     [2,32,T] expecting denormalized latents (host applies
                    //     latents_mean/std from --audio-vae-config), output
                    //     `waveform` [2,1,T*800].
                    std::string in_name, out_name = "waveform";
                    std::vector<float> feed = zn;
                    auto zin = art->GetInput("z");
                    if (zin) {
                        in_name = "z";
                        if (art->GetOutput("wave")) out_name = "wave";
                        std::printf(
                            "  exporter z [2,32,1,T]: denormalization folded "
                            "into dec_in_proj\n");
                    } else {
                        in_name = "latents";
                        std::vector<float> mean, stdv;
                        if (!opt.audio_vae_config.empty()) {
                            std::ifstream cf(opt.audio_vae_config);
                            const std::string json(
                                (std::istreambuf_iterator<char>(cf)),
                                std::istreambuf_iterator<char>());
                            mean = h3::read_float_array(json, "latents_mean");
                            stdv = h3::read_float_array(json, "latents_std");
                        }
                        if (mean.size() !=
                                static_cast<size_t>(kAudioFeatureDim) ||
                            stdv.size() !=
                                static_cast<size_t>(kAudioFeatureDim)) {
                            throw std::runtime_error(
                                "audio VAE config needs 32 latents_mean/std "
                                "(pass --audio-vae-config)");
                        }
                        for (int c = 0; c < 2; ++c) {
                            for (int f = 0; f < kAudioFeatureDim; ++f) {
                                const size_t plane =
                                    static_cast<size_t>(c) *
                                        kAudioFeatureDim * T +
                                    static_cast<size_t>(f) * T;
                                for (int t = 0; t < T; ++t) {
                                    feed[plane + static_cast<size_t>(t)] =
                                        zn[plane + static_cast<size_t>(t)] *
                                            stdv[static_cast<size_t>(f)] +
                                        mean[static_cast<size_t>(f)];
                                }
                            }
                        }
                    }
                    std::vector<uint32_t> idims;
                    const auto ishape = art->GetInput(in_name)->getShape();
                    if (ishape.size() >= 4) {
                        idims = {2, static_cast<uint32_t>(kAudioFeatureDim), 1,
                                 static_cast<uint32_t>(T)};
                    } else {
                        idims = {2, static_cast<uint32_t>(kAudioFeatureDim),
                                 static_cast<uint32_t>(T)};
                    }
                    upload_float(art, pool, in_name, feed, idims);
                    auto ams = art->Run();
                    std::printf("  run %.1f ms\n", ams);
                    art->ReadResult();
                    auto wout = art->GetOutput(out_name);
                    Stats wst = summarize(art, pool, out_name);
                    if (wst.nonfinite != 0) ++failures;
                    const std::vector<float> wave = tensor_to_float(wout);
                    const size_t per_ch =
                        static_cast<size_t>(T) * 800;
                    if (wave.size() == static_cast<size_t>(2) * per_ch) {
                        if (!opt.save_dir.empty()) {
                            std::string wpath =
                                opt.save_dir + "/audio_wave.f32";
                            std::FILE *wf = std::fopen(wpath.c_str(), "wb");
                            if (wf) {
                                std::fwrite(wave.data(), sizeof(float),
                                            wave.size(), wf);
                                std::fclose(wf);
                            }
                            const std::string wav =
                                opt.save_dir + "/audio.wav";
                            write_wav_f32(wav, wave, 2, 32000);
                            std::printf("  wrote %s (%zu samples/ch)\n",
                                        wav.c_str(), per_ch);
                        }
                    } else {
                        std::printf(
                            "  (waveform has %zu floats, expected %zu for "
                            "2x1x%d; no WAV)\n",
                            wave.size(), 2 * per_ch, static_cast<int>(per_ch));
                        ++failures;
                    }
                } catch (const std::exception &e) {
                    std::fprintf(stderr, "audio_vae: %s\n", e.what());
                    ++failures;
                }
            }
        } catch (const std::exception &e) {
            std::fprintf(stderr, "transformer: %s\n", e.what());
            ++failures;
        }
    }

    // -----------------------------------------------------------------
    // text encoder: input_ids -> prompt_embeds
    // -----------------------------------------------------------------
    // Skip this synthetic pass when `--prompt` already ran the tower above: the
    // real conditioning is the one the denoiser saw, so re-encoding random ids
    // would only cost a load.
    if (!opt.text_encoder_path.empty() && !want_text) {
        try {
            const int seq = std::max(1, opt.text_tokens);
            std::printf("\n[text_encoder] %s\n  seq=%d\n",
                        opt.text_encoder_path.c_str(), seq);

            auto rt = std::make_shared<Runtime>(pool, opt.text_encoder_path,
                                                /*precision=*/1);
            rt->set_backend_buffer(true);
            rt->LoadModel();

            // A real run tokenizes the prompt. This smoke driver has no
            // tokenizer, so it feeds in-vocabulary ids 1..seq and a strictly
            // causal additive mask in the graph's own dtype.
            std::vector<int64_t> ids(static_cast<size_t>(seq));
            for (int i = 0; i < seq; ++i) {
                ids[static_cast<size_t>(i)] = 1 + (i % 100);
            }
            upload_i64(rt, pool, "input_ids", ids,
                       {1, static_cast<uint32_t>(seq)});

            // The mask's dtype is whatever the graph declares (fp16 now that
            // the exporter builds the tower coherently; fp32 would mean an
            // older artifact). The runtime requires it to MATCH Q's dtype.
            auto bias_t = rt->GetInput("attention_bias");
            if (!bias_t) {
                throw std::runtime_error("no `attention_bias` input");
            }
            const bool bias_fp32 = bias_t->dtype() == typeid(float);
            const float neg = bias_fp32 ? -1.0e4F : -65504.0F;
            std::vector<float> bias(static_cast<size_t>(seq) * seq, 0.0F);
            for (int r = 0; r < seq; ++r) {
                for (int c = r + 1; c < seq; ++c) {
                    bias[static_cast<size_t>(r) * seq + c] = neg;
                }
            }
            upload_float(rt, pool, "attention_bias", bias,
                         {1, 1, static_cast<uint32_t>(seq),
                          static_cast<uint32_t>(seq)});

            auto ms = rt->Run();
            std::printf("  run %.1f ms\n", ms);
            rt->ReadResult();

            auto pe = rt->GetOutput("prompt_embeds");
            Stats st = summarize(rt, pool, "prompt_embeds");
            if (st.nonfinite != 0) ++failures;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "text_encoder: %s\n", e.what());
            ++failures;
        }
    }

    // -----------------------------------------------------------------
    // video VAE decoder: latents -> pixels
    // -----------------------------------------------------------------
    if (!opt.vae_path.empty()) {
        try {
            const int frames = opt.latent_frames;
            const int height = opt.latent_h;
            const int width = opt.latent_w;
            const int tokens = frames * height * width;
            const int out_frames = vae_temporal_frames(frames);
            const int ph_px = height * kVaePatch;
            const int pw_px = width * kVaePatch;
            std::printf(
                "\n[vae] %s\n  latents: 1x%d(frames)x%d(h)x%d(w) -> %d tokens "
                "+ %d suffix\n",
                opt.vae_path.c_str(), frames, height, width, tokens,
                kVaeSuffixTokens);
            std::printf(
                "  decode: temporal chunk %d latents (clip %d), overlap %d, "
                "pre-pad %d px; %d -> %d frames (%dx%d px)\n",
                kVaeTokensChunk, kVaeTokensChunk + kVaeTokenOverlap,
                kVaeFrameOverlap, kVaeFramePrePad, frames, out_frames, pw_px,
                ph_px);

            auto rt = std::make_shared<Runtime>(pool, opt.vae_path,
                                                /*precision=*/1);
            rt->set_backend_buffer(true);
            // The decoder's intermediates scale with the token count (one
            // 3*4*16*16 pixel tile per token), so at 1080p they dwarf the
            // 1.3-2.4 GB of weights: without reuse a 24x24 latent already
            // peaks at 15 GB and 1080p cannot allocate. With it the same
            // decode peaks at ~2.8 GB and 1080p fits in 20 GB.
            rt->enable_activation_reuse();
            rt->LoadModel();

            // `MiniMaxH3VideoDecodeStep`: the sampler produces NORMALIZED
            // latents, and the graph starts at `decode`, so the de-normalization
            // `latents * std + mean` (per channel) happens here.
            std::vector<float> latents;
            const bool real_latents =
                video_latents.size() ==
                static_cast<size_t>(kVaeLatentChannels) * frames * height * width;
            if (real_latents) {
                latents = video_latents;
                const std::string cfg_path =
                    opt.vae_config.empty() ? std::string() : opt.vae_config;
                std::vector<float> mean, stdv;
                if (!cfg_path.empty()) {
                    std::ifstream cf(cfg_path);
                    const std::string json((std::istreambuf_iterator<char>(cf)),
                                           std::istreambuf_iterator<char>());
                    mean = h3::read_float_array(json, "latents_mean");
                    stdv = h3::read_float_array(json, "latents_std");
                }
                if (mean.size() == static_cast<size_t>(kVaeLatentChannels) &&
                    stdv.size() == static_cast<size_t>(kVaeLatentChannels)) {
                    const size_t plane =
                        static_cast<size_t>(frames) * height * width;
                    for (int c = 0; c < kVaeLatentChannels; ++c) {
                        const float m = mean[static_cast<size_t>(c)];
                        const float sd = stdv[static_cast<size_t>(c)];
                        for (size_t i = 0; i < plane; ++i) {
                            float &v = latents[static_cast<size_t>(c) * plane + i];
                            v = v * sd + m;
                        }
                    }
                    std::printf("  latents de-normalized from %s\n",
                                cfg_path.c_str());
                } else {
                    std::printf(
                        "  WARNING: no latents_mean/std (pass --vae-config); the "
                        "decoder sees un-normalized latents\n");
                }
            } else {
                std::printf(
                    "  WARNING: no denoised latents; decoding seeded noise\n");
                latents = randn_f32(
                    static_cast<size_t>(kVaeLatentChannels) * frames * height *
                        width,
                    0xc0deu);
            }

            if (!opt.save_dir.empty()) {
                // The exact de-normalized latents the graph sees, for
                // reference comparison (`AutoencoderKLMiniMaxH3._decode`).
                std::string path = opt.save_dir + "/latents.f32";
                std::FILE *f = std::fopen(path.c_str(), "wb");
                if (f) {
                    std::fwrite(latents.data(), sizeof(float),
                                latents.size(), f);
                    std::fclose(f);
                    std::printf("  saved %s (%zu floats)\n", path.c_str(),
                                latents.size());
                }
            }

            // One decoder call: a latent clip [24][T][h][w] -> raw pixels
            // [3][T*4][h*16][w*16] (ImageNet-normalized, as the model emits).
            int decoder_calls = 0;
            double decoder_ms = 0.0;
            auto decode_tile = [&](const std::vector<float> &z, int T, int h,
                                   int w) -> VaeVolume {
                const int tok = T * h * w;
                upload_float(
                    rt, pool, "latents", z,
                    {1, kVaeLatentChannels, static_cast<uint32_t>(T),
                     static_cast<uint32_t>(h), static_cast<uint32_t>(w)});
                upload_float(
                    rt, pool, "position_ids",
                    build_vae_position_grid(T, h, w),
                    {1, static_cast<uint32_t>(tok + kVaeSuffixTokens), 3});
                decoder_ms += rt->Run();
                ++decoder_calls;
                rt->ReadResult();
                auto v = rt->GetOutput("video");
                if (!v) {
                    throw std::runtime_error("no `video` output on the VAE graph");
                }
                std::vector<float> px = tensor_to_float(v);
                const int vf = T * kVaePatchT;
                const int vh = h * kVaePatch;
                const int vw = w * kVaePatch;
                const size_t need = static_cast<size_t>(3) * vf * vh * vw;
                if (px.size() != need) {
                    throw std::runtime_error(
                        "VAE tile output has " + std::to_string(px.size()) +
                        " values, expected " + std::to_string(need) + " for "
                        "3x" + std::to_string(vf) + "x" + std::to_string(vh) +
                        "x" + std::to_string(vw));
                }
                VaeVolume out(3, vf, vh, vw);
                out.v = std::move(px);
                return out;
            };

            // `_decode_clip`: spatial tiles in pixel space (256 px, overlap
            // >= 64 px, latent-aligned), each decoded by its own call, then
            // stitched with linear cross-fades exactly as `_stitch_tiles`.
            auto decode_clip = [&](const std::vector<float> &z, int Tc,
                                   int Hl, int Wl) -> VaeVolume {
                const int hp = Hl * kVaePatch;
                const int wp = Wl * kVaePatch;
                const VaeTiles yt = vae_split_tiles(hp, kVaeTileSize,
                                                    kVaeTileOverlapMin);
                const VaeTiles xt = vae_split_tiles(wp, kVaeTileSize,
                                                    kVaeTileOverlapMin);
                std::vector<std::vector<VaeVolume>> rows;
                rows.reserve(yt.idx.size());
                for (size_t i = 0; i < yt.idx.size(); ++i) {
                    std::vector<VaeVolume> row;
                    row.reserve(xt.idx.size());
                    const int zi = yt.idx[i] / kVaePatch;
                    const int zl = yt.len[i] / kVaePatch;
                    for (size_t j = 0; j < xt.idx.size(); ++j) {
                        const int zj = xt.idx[j] / kVaePatch;
                        const int zw = xt.len[j] / kVaePatch;
                        std::vector<float> zt(
                            static_cast<size_t>(kVaeLatentChannels) * Tc * zl *
                            zw);
                        for (int c = 0; c < kVaeLatentChannels; ++c) {
                            for (int t = 0; t < Tc; ++t) {
                                for (int y = 0; y < zl; ++y) {
                                    const float *src =
                                        &z[((static_cast<size_t>(c) * Tc + t) *
                                                Hl + (zi + y)) *
                                               Wl + zj];
                                    float *dst =
                                        &zt[((static_cast<size_t>(c) * Tc + t) *
                                                 zl + y) *
                                                zw];
                                    std::copy_n(src, zw, dst);
                                }
                            }
                        }
                        row.push_back(decode_tile(zt, Tc, zl, zw));
                    }
                    rows.push_back(std::move(row));
                }
                // `_stitch_tiles`: blend with the previous row's/column's
                // ORIGINAL tile over the overlap, then crop the end that the
                // next tile will cover.
                std::vector<VaeVolume> result_rows;
                result_rows.reserve(rows.size());
                for (size_t i = 0; i < rows.size(); ++i) {
                    std::vector<VaeVolume> result_row;
                    result_row.reserve(rows[i].size());
                    for (size_t j = 0; j < rows[i].size(); ++j) {
                        VaeVolume tile = rows[i][j];
                        if (i > 0) {
                            tile = vae_blend(rows[i - 1][j], tile,
                                             yt.overlap[i - 1], 2);
                        }
                        if (j > 0) {
                            tile = vae_blend(rows[i][j - 1], tile,
                                             xt.overlap[j - 1], 3);
                        }
                        if (i + 1 < rows.size()) {
                            tile = vae_crop(
                                tile, 0, tile.F, 0,
                                tile.H - yt.overlap[i], 0, tile.W);
                        }
                        if (j + 1 < rows[i].size()) {
                            tile = vae_crop(
                                tile, 0, tile.F, 0, tile.H, 0,
                                tile.W - xt.overlap[j]);
                        }
                        result_row.push_back(std::move(tile));
                    }
                    result_rows.push_back(vae_concat(result_row, 3));
                }
                return vae_concat(result_rows, 2);
            };

            // `_decode`: temporal chunking. Each chunk decodes
            // tokens_chunk_size + token_overlap = 7 latent frames; the clip's
            // first 20 pixel frames lose the 3 pre-pad frames (17 kept), the
            // next 20 lose the same 3 (5 overlap frames), and consecutive
            // chunks cross-fade those 5 frames. Padded latent frames repeat
            // the last frame and their trailing pixels are trimmed again.
            int pad = 0, num_chunks = 0;
            vae_temporal_chunks(frames, pad, num_chunks);
            const int Tp = frames + pad;
            const size_t plane = static_cast<size_t>(height) * width;
            std::vector<float> z(static_cast<size_t>(kVaeLatentChannels) * Tp *
                                 plane);
            for (int c = 0; c < kVaeLatentChannels; ++c) {
                for (int t = 0; t < Tp; ++t) {
                    const int ts = std::min(t, frames - 1);
                    const float *src = &latents[(static_cast<size_t>(c) * frames +
                                                 ts) * plane];
                    float *dst =
                        &z[(static_cast<size_t>(c) * Tp + t) * plane];
                    std::copy_n(src, plane, dst);
                }
            }

            int pad_frames = 0;
            if (pad > 0) {
                const int intra_tail = kVaeClipLength % kVaePatchT;
                for (int k = 0; k < pad; ++k) {
                    pad_frames += (intra_tail != 0 &&
                                   (frames + k) % kVaeTokensChunk == 0)
                                      ? intra_tail
                                      : kVaePatchT;
                }
            }

            VaeVolume dec(3, out_frames, ph_px, pw_px);
            int write_pos = 0;
            auto write_part = [&](const VaeVolume &part) {
                const int n = std::min(part.F, out_frames - write_pos);
                for (int c = 0; c < 3; ++c) {
                    for (int f = 0; f < n; ++f) {
                        const float *src =
                            &part.v[((static_cast<size_t>(c) * part.F + f) *
                                         part.H) *
                                    part.W];
                        float *dst =
                            &dec.v[((static_cast<size_t>(c) * out_frames +
                                     (write_pos + f)) *
                                        ph_px) *
                                   pw_px];
                        std::copy_n(src, static_cast<size_t>(ph_px) * pw_px,
                                    dst);
                    }
                }
                write_pos += std::max(0, n);
            };

            VaeVolume overlap;
            const int chunk_dec = kVaeTokensChunk * kVaePatchT;
            for (int i = 0; i < num_chunks; ++i) {
                const int t0 = i * kVaeTokensChunk;
                const int tl =
                    std::min(kVaeTokensChunk + kVaeTokenOverlap, Tp - t0);
                std::vector<float> clip(
                    static_cast<size_t>(kVaeLatentChannels) * tl * plane);
                for (int c = 0; c < kVaeLatentChannels; ++c) {
                    std::copy_n(
                        &z[(static_cast<size_t>(c) * Tp + t0) * plane],
                        static_cast<size_t>(tl) * plane,
                        &clip[static_cast<size_t>(c) * tl * plane]);
                }
                const VaeVolume cd = decode_clip(clip, tl, height, width);
                for (int j = 0; j < 2; ++j) {
                    const int fs = j * chunk_dec;
                    const int fe = std::min(fs + chunk_dec, cd.F);
                    const int nf = fe - fs - kVaeFramePrePad;
                    if (nf <= 0) {
                        continue;
                    }
                    VaeVolume part = vae_crop(
                        cd, fs + kVaeFramePrePad, nf, 0, cd.H, 0, cd.W);
                    if (j == 0) {
                        if (!overlap.empty()) {
                            part = vae_blend(overlap, part, kVaeFrameOverlap, 1);
                            overlap = VaeVolume();
                        }
                        write_part(part);
                    } else {
                        overlap = std::move(part);
                    }
                }
                std::printf(
                    "  [vae] clip %d/%d done (%d decoder call(s), %.1f s)\n",
                    i + 1, num_chunks, decoder_calls, decoder_ms / 1000.0);
            }
            if (!overlap.empty()) {
                write_part(overlap);
            }
            std::printf("  run %.1f ms (%d decoder call(s))\n", decoder_ms,
                        decoder_calls);
            if (write_pos != out_frames) {
                std::fprintf(stderr,
                             "  vae: wrote %d frames, expected %d\n", write_pos,
                             out_frames);
                ++failures;
            }

            if (!opt.save_dir.empty()) {
                // Raw decoder output (ImageNet-normalized) in the graph's
                // 16-bit storage dtype when it emitted 16-bit, else fp32.
                auto v = rt->GetOutput("video");
                const bool packed16 = v && v->dtype() == typeid(uint16_t);
                const bool bf16 =
                    v && v->elem_kind() == vkop::core::ElemKind::kBFloat16;
                const std::string suffix =
                    packed16 ? (bf16 ? ".bf16" : ".f16") : ".f32";
                std::string path = opt.save_dir + "/video" + suffix;
                std::FILE *f = std::fopen(path.c_str(), "wb");
                if (f) {
                    const size_t n = dec.v.size();
                    if (packed16) {
                        std::vector<uint16_t> bits(n);
                        for (size_t i = 0; i < n; ++i) {
                            bits[i] =
                                bf16 ? static_cast<uint16_t>(
                                           vkop::core::float_to_bf16(dec.v[i]))
                                     : vkop::core::ITensor::fp32_to_fp16(
                                           dec.v[i]);
                        }
                        std::fwrite(bits.data(), sizeof(uint16_t), n, f);
                        std::printf("  saved %s (%zu 16-bit values)\n",
                                    path.c_str(), n);
                    } else {
                        std::fwrite(dec.v.data(), sizeof(float), n, f);
                        std::printf("  saved %s (%zu floats)\n", path.c_str(),
                                    n);
                    }
                    std::fclose(f);
                }

                // `MiniMaxH3VideoDecodeStep`: the decoder emits ImageNet-
                // normalized RGB, so `v * std + mean`, then clamp to [0,1].
                size_t bad = 0;
                for (float x : dec.v) {
                    if (!std::isfinite(x)) ++bad;
                }
                if (bad != 0) {
                    std::fprintf(stderr,
                                 "  vae: %zu/%zu decoded values are not "
                                 "finite -- the PNGs below are clamped, not "
                                 "the model's output\n",
                                 bad, dec.v.size());
                    ++failures;
                }
                const float im_mean[3] = {0.485F, 0.456F, 0.406F};
                const float im_std[3] = {0.229F, 0.224F, 0.225F};
                const size_t fplane = static_cast<size_t>(ph_px) * pw_px;
                int written = 0;
                for (int t = 0; t < out_frames; ++t) {
                    std::vector<uint8_t> rgb(fplane * 3);
                    for (int c = 0; c < 3; ++c) {
                        const size_t off =
                            (static_cast<size_t>(c) * out_frames + t) * fplane;
                        for (size_t i = 0; i < fplane; ++i) {
                            float x = dec.v[off + i] * im_std[c] + im_mean[c];
                            x = std::min(1.0F, std::max(0.0F, x));
                            rgb[i * 3 + static_cast<size_t>(c)] =
                                static_cast<uint8_t>(x * 255.0F + 0.5F);
                        }
                    }
                    char name[64];
                    std::snprintf(name, sizeof(name), "/frame_%03d.png", t);
                    if (png::write_rgb(opt.save_dir + name, pw_px, ph_px, rgb)) {
                        ++written;
                    }
                }
                std::printf("  wrote %d PNG frame(s) %dx%d\n", written, pw_px,
                            ph_px);
            }
        } catch (const std::exception &e) {
            std::fprintf(stderr, "vae: %s\n", e.what());
            ++failures;
        }
    }

    if (failures) {
        std::printf("\nFAILED (%d problem(s))\n", failures);
        return 1;
    }
    std::printf("\nOK\n");
    return 0;
}
