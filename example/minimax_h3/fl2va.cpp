// MiniMax-H3 FL2VA / Ref2VA command-line driver. The pipeline pieces (text
// tower, sampler, VAEs) live in fl2va_core.hpp, shared with h3_serve.cpp.
#include "fl2va_core.hpp"

namespace {

void usage(const char *argv0) {
    std::fprintf(stderr,
                 "usage: %s --dit dit.vkopbin [--host-dir DIR] [--width W] "
                 "[--height H]\n"
                 "          [--length FRAMES] [--steps N] [--seed S] "
                 "[--shift-video 12] [--shift-audio 3] [--vae-tile 0=auto|px] "
                 "[--text-len L | --text-states F.f32]\n"
                 "          [--save DIR]\n"
                 "  --host-dir   rope_inv_freq.f32 + adaln_t_table.f32 "
                 "(default: the DiT's directory)\n"
                 "  --length     frames at 24 fps, snapped up to 17k+5\n"
                 "  --text-states raw fp32 [L, 5120] Qwen3-VL layer-50 states\n"
                 "  --te te.vkopbin --embed embed_tokens.bf16 --prompt-ids ids.i64\n"
                 "               run the text tower on the prompt instead\n"
                 "  --vae vae.vkopbin --frames DIR   decode to DIR/frame_%%04d.ppm\n"
                 "  --audio-vae avae.vkopbin --wav OUT.wav   decode the audio latent\n"
                 "               (float32 stereo, 32 kHz)\n"
                 "  --audio-latent F.f32  decode a saved [32, 2, T] audio latent only\n"
                 "  --ref-latent F.f32:HL:WL  ref2va reference image latent "
                 "[24, 1, HL, WL] (repeatable)\n"
                 "  --ref-image F.f32:TH:TW --vae-enc enc.vkopbin  reference image "
                 "pixels [3, TH, TW]\n"
                 "  --qwen DIR --vision vision.vkopbin  ref2va prompt from "
                 "h3_ref2va_prep.py qwen (with --te/--embed)\n"
                 "  --text-tags F.i64  per-token adaLN tags (1 text, 0 vision pad)\n"
                 "  --cond-aug 0.999   reference timestep / noise augmentation\n"
                 "  --steps 0          stop after the text tower / reference encoding\n"
                 "  --sampler euler|res_multistep  (default euler)\n"
                 "  --dump-layout DIR  write position/pack/mod of step 1 and exit\n",
                 argv0);
}

bool parse(int argc, char **argv, Options &o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char *what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                return nullptr;
            }
            return argv[++i];
        };
        const char *v = nullptr;
        if (a == "--dit" && (v = next("--dit"))) o.dit = v;
        else if (a == "--host-dir" && (v = next("--host-dir"))) o.host_dir = v;
        else if (a == "--text-states" && (v = next("--text-states"))) o.text_states = v;
        else if (a == "--save" && (v = next("--save"))) o.save_dir = v;
        else if (a == "--te" && (v = next("--te"))) o.te = v;
        else if (a == "--embed" && (v = next("--embed"))) o.embed = v;
        else if (a == "--prompt-ids" && (v = next("--prompt-ids"))) o.prompt_ids = v;
        else if (a == "--vae" && (v = next("--vae"))) o.vae = v;
        else if (a == "--frames" && (v = next("--frames"))) o.frames_dir = v;
        else if (a == "--latent" && (v = next("--latent"))) o.latent = v;
        else if (a == "--text-out" && (v = next("--text-out"))) o.text_out = v;
        else if (a == "--audio-vae" && (v = next("--audio-vae"))) o.audio_vae = v;
        else if (a == "--wav" && (v = next("--wav"))) o.wav = v;
        else if (a == "--audio-latent" && (v = next("--audio-latent"))) o.audio_latent = v;
        else if (a == "--ref-latent" && (v = next("--ref-latent"))) o.ref_latents.push_back(v);
        else if (a == "--text-tags" && (v = next("--text-tags"))) o.text_tags = v;
        else if (a == "--ref-image" && (v = next("--ref-image"))) o.ref_images.push_back(v);
        else if (a == "--vae-enc" && (v = next("--vae-enc"))) o.vae_enc = v;
        else if (a == "--qwen" && (v = next("--qwen"))) o.qwen_dir = v;
        else if (a == "--vision" && (v = next("--vision"))) o.vision = v;
        else if (a == "--dump-layout" && (v = next("--dump-layout"))) o.dump_layout = v;
        else if (a == "--cond-aug" && (v = next("--cond-aug"))) o.cond_aug = std::atof(v);
        else if (a == "--sampler" && (v = next("--sampler"))) o.sampler = v;
        else if (a == "--width" && (v = next("--width"))) o.width = std::atoi(v);
        else if (a == "--height" && (v = next("--height"))) o.height = std::atoi(v);
        else if (a == "--length" && (v = next("--length"))) o.length = std::atoi(v);
        else if (a == "--steps" && (v = next("--steps"))) o.steps = std::atoi(v);
        else if (a == "--text-len" && (v = next("--text-len"))) o.text_len = std::atoi(v);
        else if (a == "--seed" && (v = next("--seed"))) o.seed = static_cast<uint32_t>(std::atoll(v));
        else if (a == "--shift-video" && (v = next("--shift-video"))) kShiftVideo = std::atof(v);
        else if (a == "--shift-audio" && (v = next("--shift-audio"))) kShiftAudio = std::atof(v);
        else if (a == "--vae-tile" && (v = next("--vae-tile"))) {
            kTileSize = std::max(0, std::atoi(v));
        }
        else return false;
        if (v == nullptr) return false;
    }
    return !o.dit.empty() || !o.latent.empty() || !o.audio_latent.empty();
}

}  // namespace

int main(int argc, char **argv) {
    // Line-buffered even into a log file, so per-step progress shows as it
    // happens (a full buffer held 30 steps back on a long run).
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Options o;
    if (!parse(argc, argv, o)) {
        usage(argv[0]);
        return 2;
    }
    if (o.host_dir.empty())
        o.host_dir = std::filesystem::path(o.dit).parent_path().string();
    if (o.width % 32 || o.height % 32) {
        std::fprintf(stderr, "width/height must be multiples of 32\n");
        return 2;
    }

    // temporal shape (comfy nodes_minimax_h3.temporal_shape)
    int frames = std::max(5, o.length);
    while (frames % 17 != 5) ++frames;
    const int latent_t = frames <= 5 ? 2 : ((frames - 5) / 17) * 5 + 2;
    const int audio_t = static_cast<int>(
        std::lround(static_cast<double>(frames) / kFps * kAudioLatentFps));
    const int lat_h = o.height / 16, lat_w = o.width / 16;

    if (!o.audio_latent.empty()) {
        const auto xa = read_f32(o.audio_latent);
        if (xa.empty() || xa.size() % (kAudioC * 2)) {
            std::fprintf(stderr, "%s is not [32, 2, T]\n", o.audio_latent.c_str());
            return 2;
        }
        auto dev = pick_device();
        if (!dev) return 1;
        auto pool = std::make_shared<VulkanCommandPool>(dev);
        const int rc = decode_audio(o, pool, xa);
        if (rc || o.latent.empty()) return rc;
    }

    if (!o.latent.empty()) {
        // decode only: --width/--height/--length give the latent's shape
        const auto xv = read_f32(o.latent);
        if (xv.size() != static_cast<size_t>(kVideoC) * latent_t * lat_h * lat_w) {
            std::fprintf(stderr, "%s is not [24, %d, %d, %d]\n", o.latent.c_str(),
                         latent_t, lat_h, lat_w);
            return 2;
        }
        auto dev = pick_device();
        if (!dev) return 1;
        auto pool = std::make_shared<VulkanCommandPool>(dev);
        return decode_and_write(o, pool, xv, latent_t, lat_h, lat_w);
    }

    std::vector<float> text;
    int text_len = o.text_len;
    std::vector<int64_t> prompt_ids;
    if (!o.te.empty()) {
        const std::string ids_path = o.qwen_dir.empty() ? o.prompt_ids : o.qwen_dir + "/ids.i64";
        if (o.embed.empty() || ids_path.empty() || (!o.qwen_dir.empty() && o.vision.empty())) {
            std::fprintf(stderr, "--te needs --embed and --prompt-ids (or --qwen DIR --vision V)\n");
            return 2;
        }
        prompt_ids = read_i64(ids_path);
        text_len = static_cast<int>(prompt_ids.size());
    } else if (!o.text_states.empty()) {
        text = read_f32(o.text_states);
        text_len = static_cast<int>(text.size() / kTextDim);
    } else {
        std::mt19937 rng(o.seed ^ 0x5eedU);
        std::normal_distribution<float> nd(0.f, 1.f);
        text.resize(static_cast<size_t>(text_len) * kTextDim);
        for (auto &v : text) v = nd(rng);
    }

    // ref2va reference images: normalized latents [24, 1, HL, WL] -> rows,
    // condition-noise-augmented once (comfy _cond_video_rows: aug * r +
    // (1 - aug) * noise with one fixed seed for the whole run; our RNG, not
    // torch's -- the noise is 0.1% of the row)
    std::vector<std::pair<int, int>> ref_hw;
    std::vector<float> ref_rows;
    for (const auto &spec : o.ref_latents) {
        const size_t c2 = spec.rfind(':'), c1 = spec.rfind(':', c2 - 1);
        if (c1 == std::string::npos || c2 == std::string::npos || c1 == 0) {
            std::fprintf(stderr, "--ref-latent wants PATH:HL:WL, got %s\n", spec.c_str());
            return 2;
        }
        const int rh = std::atoi(spec.c_str() + c1 + 1), rw = std::atoi(spec.c_str() + c2 + 1);
        const auto z = read_f32(spec.substr(0, c1));
        if (rh % 2 || rw % 2 || z.size() != static_cast<size_t>(kVideoC) * rh * rw) {
            std::fprintf(stderr, "%s: %zu floats, want [24, 1, %d, %d] with even HL/WL\n",
                         spec.c_str(), z.size(), rh, rw);
            return 2;
        }
        auto r = patchify_thw(z, 1, rh, rw);
        ref_rows.insert(ref_rows.end(), r.begin(), r.end());
        ref_hw.emplace_back(rh, rw);
    }
    // reference images: sizes now (the layout needs them), encoded once the
    // GPU is up
    std::vector<std::pair<std::string, std::pair<int, int>>> ref_px;
    for (const auto &spec : o.ref_images) {
        const size_t c2 = spec.rfind(':'), c1 = spec.rfind(':', c2 - 1);
        if (o.vae_enc.empty() || c1 == std::string::npos || c2 == std::string::npos || c1 == 0) {
            std::fprintf(stderr, "--ref-image wants PATH:TH:TW and --vae-enc, got %s\n",
                         spec.c_str());
            return 2;
        }
        const int th = std::atoi(spec.c_str() + c1 + 1), tw = std::atoi(spec.c_str() + c2 + 1);
        if (th % 32 || tw % 32 || th <= 0 || tw <= 0) {
            std::fprintf(stderr, "%s: TH/TW must be positive multiples of 32\n", spec.c_str());
            return 2;
        }
        ref_px.push_back({spec.substr(0, c1), {th, tw}});
        ref_hw.emplace_back(th / kEncRatio, tw / kEncRatio);
    }
    // comfy _cond_video_rows: aug * r + (1 - aug) * noise, one fixed seed
    const auto augment = [&](std::vector<float> &rows) {
        if (o.cond_aug >= 1.0) return;
        std::mt19937 arng(o.seed ^ 0xa11ceU);
        std::normal_distribution<float> an(0.f, 1.f);
        const float a = static_cast<float>(o.cond_aug);
        for (auto &v : rows) v = a * v + (1.f - a) * an(arng);
    };
    if (ref_px.empty()) augment(ref_rows);
    std::vector<int64_t> text_tags(text_len, 1);
    const std::string tags_path = !o.text_tags.empty() ? o.text_tags
                                  : !o.qwen_dir.empty() ? o.qwen_dir + "/tags.i64" : "";
    if (!tags_path.empty()) {
        text_tags = read_i64(tags_path);
        if (static_cast<int>(text_tags.size()) != text_len) {
            std::fprintf(stderr, "--text-tags has %zu entries, text has %d tokens\n",
                         text_tags.size(), text_len);
            return 2;
        }
    }

    const Geometry g{frames, latent_t, audio_t, lat_h, lat_w};
    if (!o.dump_layout.empty()) {
        std::vector<float> xv, xa;
        return denoise(o, g, text, text_len, text_tags, ref_rows, ref_hw, nullptr, nullptr, xv,
                       xa);
    }

    std::shared_ptr<VulkanDevice> dev;
    try {
        for (auto *pdev : VulkanInstance::getVulkanInstance().getPhysicalDevices()) {
            auto cand = std::make_shared<VulkanDevice>(pdev);
            if (cand->getDeviceName().find("llvmpipe") != std::string::npos) continue;
            dev = cand;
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

    if (!o.te.empty()) {
        if (!o.qwen_dir.empty()) {
            const VisionRows vr = run_vision(pool, o.vision, o.qwen_dir, text_len);
            text = run_text_tower(pool, o.te, o.embed, prompt_ids, &vr);
        } else {
            text = run_text_tower(pool, o.te, o.embed, prompt_ids);
        }
    }
    if (!ref_px.empty() && o.text_out.empty()) {
        auto te0 = std::chrono::steady_clock::now();
        auto enc = std::make_shared<Runtime>(pool, o.vae_enc, /*precision=*/0);
        enc->set_backend_buffer(true);
        enc->LoadModel();
        double ems = 0;
        int ri = 0;
        for (const auto &[path, hw] : ref_px) {
            const auto px = read_f32(path);
            if (px.size() != static_cast<size_t>(3) * hw.first * hw.second) {
                std::fprintf(stderr, "%s: %zu floats, want [3, %d, %d]\n", path.c_str(),
                             px.size(), hw.first, hw.second);
                return 2;
            }
            const auto z = vae_encode_image(enc, pool, px, hw.first, hw.second, ems);
            const Stats zs = stats(z);
            std::printf("[vae-enc] %s %dx%d -> latent %dx%d, rms %.3f%s\n", path.c_str(),
                        hw.second, hw.first, hw.first / kEncRatio, hw.second / kEncRatio,
                        zs.rms, zs.nonfinite ? " NONFINITE" : "");
            if (zs.nonfinite) return 3;
            if (!o.save_dir.empty()) {
                std::filesystem::create_directories(o.save_dir);
                write_f32(o.save_dir + "/ref_latent_" + std::to_string(ri) + ".f32", z);
            }
            const auto r = patchify_thw(z, 1, hw.first / kEncRatio, hw.second / kEncRatio);
            ref_rows.insert(ref_rows.end(), r.begin(), r.end());
            ++ri;
        }
        augment(ref_rows);
        std::printf("[vae-enc] %zu image(s) in %.1fs (gpu %.0f ms)\n", ref_px.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count(),
                    ems);
    }  // the encoder is released before the DiT loads
    if (o.steps <= 0) return 0;  // --steps 0: prepare (text / refs) only
    if (!o.text_out.empty()) {
        write_f32(o.text_out, text);
        std::printf("[te] wrote %s [%d, %d]\n", o.text_out.c_str(), text_len, kTextDim);
        return 0;
    }

    // Long rounds (768p and up): short command buffers and a shallow queue.
    // Each graph segment waits on the previous one's signal and Metal counts
    // that wait as execution time, so 64-level segments queued back to back
    // hit the GPU watchdog at 1080p (kIOGPUCommandBufferCallbackErrorTimeout).
    // An explicit environment setting wins.
    auto t0 = std::chrono::steady_clock::now();
    auto rt = std::make_shared<Runtime>(pool, o.dit, /*precision=*/0);
    rt->set_backend_buffer(true);
    rt->LoadModel();
    const double load_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("[load] %s in %.1fs\n", o.dit.c_str(), load_s);

    std::vector<float> xv, xa;
    if (const int rc = denoise(o, g, text, text_len, text_tags, ref_rows, ref_hw, rt, pool, xv, xa))
        return rc;
    rt.reset();  // the 20 GB DiT goes before the decoders load
    if (const int rc = decode_audio(o, pool, xa)) return rc;
    return decode_and_write(o, pool, xv, latent_t, lat_h, lat_w);
}

