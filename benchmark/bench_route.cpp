// Route sweep (MatMul, Attention): for each shape, every distinct route the selector can be
// steered to, timed the way a decode step runs, checked against a CPU
// reference, and compared with what the selector picks on its own.
//
//   bench_route [--weight fp16|int8|int4] [--m M] [--shapes LIST]
//               [--qs auto,4,8,...] [--rounds R] [--target-ms T] [--ws-mb W]
//               [--csv FILE] [--dev N]
//
//   --shapes  KxN[,KxN...] or a preset: qwen3-2b (default; the decode
//             projections of Qwen3/Qwen3-VL-2B with the converter's fused
//             gate/up), or a mix of both.
//   --qs      the column-group counts per block to try on top of the
//             selector's own (default auto,4,8,16,32,64,128,256).
//
//   bench_route attention [--shapes qwen3-2b|S:PAST,...] [--heads H:Hkv:D]
//               [--wgs auto,64,...] [common options]
//
//   Attention in the LLM driver's KV-cache form (see run_attention): S query
//   rows against PAST cached positions; the preset covers decode at 256..16k,
//   small chunks and 256-row prefill chunks of Qwen3-2B (16/8 heads, D=128).
//
// Candidates. The process-wide MatMul knobs (core::matmul_knobs) are the
// steering wheel: the sweep crosses VKOP_KSPLIT_Q, VKOP_KSPLIT_WIDE (auto /
// off / on) and VKOP_KSPLIT512, plus VKOP_NO_TILE when m > 1, starting from
// whatever the environment set -- so "auto" is exactly what a run with this
// environment would take. Each combination builds a fresh op under
// core::set_matmul_knobs_override, and combinations that land on the same
// recorded route (tag, q, wide, grid) collapse into one candidate. A route the
// driver refuses falls back inside the op, which the dedup then shows as the
// fallback, never as a phantom win.
//
// Timing. A candidate is recorded as a CHAIN: the op n times back to back in
// one command buffer, a pipeline barrier between copies (what the graph
// runtime puts between levels), one timestamp pair around the whole chain.
// Two effects make anything shorter lie on a discrete MoltenVK part (560X):
//   - An isolated dispatch measured a ~0.38 ms floor for a kernel the model
//     runs in 0.12 ms: the GPU drops its clock while it idles between
//     submits. A chain is sized so one sample is >= --target-ms (default 40)
//     of continuous work; at 32 dispatches (~5 ms) the same 2 MB GEMV still
//     read 0.21-0.24 ms, at 256+ it settled at 0.071 ms (+-3%).
//   - A chain over ONE weight re-reads it from L2 once it fits. The chain
//     cycles through enough weight copies (separate ops, like separate graph
//     nodes) to keep the working set >= --ws-mb (default 64).
// Candidates are sampled round-robin, order reversed every other round, so a
// clock or thermal drift lands on all of them; the median over --rounds
// (default 5) is reported, with the spread.
//
// Correctness. A single dispatch of each candidate on weight copy 0 is read
// back and compared with an fp32 CPU reference (A and the weight dequantized
// exactly as the kernels see them). A candidate past the tolerance is marked
// WRONG and never reported as the best.
//
// Known noise source (560X / MoltenVK, 2026-11-30): in roughly one process in
// eight, ONE small int4 GEMV pipeline (K=2048, N<=2048) runs ~3x slower for
// the whole process (77-81 us vs 238-242 us for the same route, 0.4% spread
// inside either run), while every other shape in that process is normal. The
// cause is not known. A shape whose numbers sit 2-3x off the model's own
// VKOP_SUBMIT_PROF time should be rerun before it is read as a ranking.
//
// Build: CMake target bench_route. Run on the 560X:
//   VKOP_NO_COOP=1 ./build/benchmark/bench_route --weight int8
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <memory>
#include <string>
#include <vector>

#include "core/CudaBridge.hpp"
#include "core/KernelSelect.hpp"
#include "core/Tensor.hpp"
#include "include/dev_shaders.hpp"
#include "include/logger.hpp"
#include "ops/OperatorFactory.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "vulkan/VulkanQueryPool.hpp"

using namespace vkop;


// ---------------------------------------------------------------------------
// KV-cache quantized formats
//
// The attention kernels read an fp8 / NVFP4 cache through their own branch in
// attention.comp (cache_fp8 / cache_nv), so a route measured on an fp16 cache
// says nothing about it: the row layout, the per-value decode and the number
// of bytes each workgroup walks all change. These helpers build a cache the
// way the op expects to find one, and a CPU reference that decodes the bytes
// the same way the shader does, so the correctness column still means
// something for the quantized kinds.
// ---------------------------------------------------------------------------
namespace kvc {
float e4m3_dec(uint32_t b) {
    uint32_t m = b & 0x7Fu;
    float v;
    if (m > 7u) {
        uint32_t bits = (m + 960u) << 20u;
        std::memcpy(&v, &bits, 4);
    } else {
        v = float(m) * 0.001953125f;
    }
    return (b & 0x80u) ? -v : v;
}
// Mirrors attention.comp's e4m3_encode (RNE, saturating at 0x7e).
uint32_t e4m3_enc(float x) {
    uint32_t sign = (x < 0.0f) ? 0x80u : 0u;
    float a = std::fabs(x);
    uint32_t code = 0;
    if (a >= 0.015625f) {
        uint32_t bits;
        std::memcpy(&bits, &a, 4);
        int e32 = int((bits >> 23u) & 0xFFu) - 127;
        float p2 = std::ldexp(1.0f, e32);
        float frac = a / p2 - 1.0f;
        int m_i = int(std::nearbyint(frac * 8.0f));
        if (m_i >= 8) { m_i = 0; e32 += 1; }
        int e_code = e32 + 7;
        code = (e_code > 15) ? 0x7Eu
                             : ((uint32_t(e_code) << 3u) | uint32_t(m_i));
    } else {
        code = uint32_t(std::nearbyint(a / 0.001953125f));
    }
    return sign | std::min(code, 0x7Eu);
}
float e2m1_dec(uint32_t q) {
    static const float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = mag[q & 7u];
    return (q & 8u) ? -v : v;
}
uint32_t e2m1_enc(float x, float s) {
    uint32_t sign = std::signbit(x) ? 8u : 0u;
    float a = std::fabs(x);
    uint32_t m = a <= .25f * s ? 0 : a < .75f * s ? 1 : a <= 1.25f * s ? 2
               : a < 1.75f * s ? 3 : a <= 2.5f * s ? 4 : a < 3.5f * s ? 5
               : a <= 5.f * s ? 6 : 7;
    return sign | m;
}
// One head-row of D values -> its 9*D/16 NVFP4 bytes, and the values those
// bytes decode to.
void nvfp4_row(const float *x, int D, float g, uint8_t *bytes, float *deq) {
    for (int b = 0; b < D / 16; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 16; ++i)
            amax = std::max(amax, std::fabs(x[b * 16 + i]));
        uint32_t sc = e4m3_enc(amax / (6.0f * g));
        float sdec = e4m3_dec(sc) * g;
        float sq = sdec > 0.f ? sdec : 1e30f;
        bytes[D / 2 + b] = uint8_t(sc);
        for (int i = 0; i < 16; i += 2) {
            uint32_t q0 = e2m1_enc(x[b * 16 + i], sq);
            uint32_t q1 = e2m1_enc(x[b * 16 + i + 1], sq);
            bytes[(b * 16 + i) / 2] = uint8_t(q0 | (q1 << 4u));
            deq[b * 16 + i] = e2m1_dec(q0) * sdec;
            deq[b * 16 + i + 1] = e2m1_dec(q1) * sdec;
        }
    }
}
// What the shader's readers see for those bytes. `g` is the quantization
// grain (folded into the block scale at encode time) and `cache_scale` is the
// op's per-tensor factor, applied at decode -- attention_flash's kvq_word
// computes e2m1(..) * nv_block_scale(..) * uA.cache_scale, so both belong here
// and only the grain belongs in nvfp4_row's encoder.
void nvfp4_decode_row(const uint8_t *bytes, int D, float g, float cache_scale,
                      float *out) {
    for (int d = 0; d < D; ++d) {
        uint32_t q = (bytes[d / 2] >> ((d & 1) * 4)) & 0xFu;
        out[d] = e2m1_dec(q) * e4m3_dec(bytes[D / 2 + d / 16]) * g *
                 cache_scale;
    }
}
// One head-row of D values -> D E4M3 bytes at a per-tensor scale, and the
// values those decode to.
void fp8_row(const float *x, int D, float scale, uint8_t *bytes, float *deq) {
    const float inv = scale > 0.f ? 1.0f / scale : 0.f;
    for (int d = 0; d < D; ++d) {
        bytes[d] = uint8_t(e4m3_enc(x[d] * inv));
        deq[d] = e4m3_dec(bytes[d]) * scale;
    }
}
} // namespace kvc

// See bench_matmul.cpp: GCC-14 at -O2 references this libc++ ABI symbol and
// the system libc++ predates it.
extern "C" void __cxa_call_terminate(void *) { abort(); }

namespace {

enum class WFmt { kFp16, kInt8, kInt4 };

struct Shape {
    int K, N;
    std::string name;
};

struct AttnShape {
    int S, past;  // query rows this round, positions already in the cache
    std::string name;
};

// How a candidate's samples collapse to one number. Median is the default and
// the right one on a quiet part; MIN is the robust one on a shared machine,
// where a background task only ever adds time to a round -- the floor is the
// GPU's own cost. Thor (load average 4-5 from other sessions) turned a
// 3.1% ordering into a 10.9% one between runs until this existed.
bool g_use_min = false;

struct Args {
    bool attention = false; // subcommand: matmul (default) | attention
    WFmt fmt = WFmt::kInt8;
    int m = 1;
    std::vector<Shape> shapes;
    std::vector<int> qs = {0, 4, 8, 16, 32, 64, 128, 256}; // 0 = auto
    // attention
    std::vector<AttnShape> attn_shapes;
    int heads = 16, kv_heads = 8, head_dim = 128;
    std::vector<int> wgs = {0, 64, 128, 256, 1024, 2048}; // 0 = op default
    // Whether the list above came from --wgs (vs. this default). The sweep
    // narrows to the split route's launch shape only for an explicit --wgs;
    // keying that off "wgs is non-empty" made every run take the narrow path,
    // because the default list is non-empty too, so flash/row were never
    // measured at all.
    bool wgs_given = false;
    int rounds = 5;
    double target_ms = 40.0;
    double ws_mb = 64.0;
    std::string csv;
    int dev = 0;
    // --archives A,B: two shader archives measured against each other in ONE
    // process, alternating pair by pair.
    //
    // The obvious A/B -- two processes, one archive each -- cannot resolve a
    // small effect on this class of shared card. b3 sits at P5/1500 MHz (max
    // 3105) and a fresh process lands in a different clock state from the last:
    // the cuda_f16 route, which reads no SPIR-V at all, measured 540.6 vs 317.4
    // us between two adjacent processes, and an A/A null (the SAME archive on
    // both sides) produced a +27% pair. With no passwordless sudo the clocks
    // cannot be pinned, so the pair has to be adjacent in time instead -- a few
    // milliseconds apart, inside one process, where the clock state is shared.
    //
    // Every candidate is built twice, once per archive, and the ops are pinned
    // with set_shader_archive() (the hook Runtime uses) so the two sets stay
    // distinguishable at dispatch time even though the SPIR-V differs only
    // inside one key.
    std::vector<std::string> archives;
    // W8A8 A/B: build the contract the --w8a8 converter emits -- an int8 A
    // (per-tensor scale) plus the pre-quantization fp16 A as a trailing input --
    // so the prefill tile can be compared against the fp16-A fallback in one
    // run. Only meaningful with --weight int8.
    bool w8a8 = false;
    // --transb: build B as [N, K] and set transB=1, the layout the checkpoint
    // exports and the only one the coopvec shared-matrix route reads (it needs
    // K-contiguous rows). Without this the sweep's [K, N] weights keep the
    // coopvec candidate on a shape its gate rejects, so it would always dedup
    // into the auto route and the sweep could not rank it.
    bool transb = false;
    // KV cache format for the attention sweep. Each is a different reader in
    // attention.comp (cache_fp8 / cache_nv branches), with its own row layout,
    // so a route's ranking does not carry over between them -- the six
    // attention commits of 2026-12 were measured on an fp16 cache only, which
    // is why a quantized sweep is not optional.
    //   fp16  : 2 bytes/value, the shipped default
    //   fp8   : E4M3 bytes in an int8 container, one per-tensor cache_scale
    //   nvfp4 : E2M1 nibbles + an E4M3 block scale per 16 values (9*D/8 slots)
    enum class KVFmt { kFp16, kFp8, kNvfp4 };
    KVFmt kv = KVFmt::kFp16;
    // The per-tensor scale for the quantized kinds (the op's `cache_scale`).
    float kv_scale = 0.1f;
};

const char *fmt_name(WFmt f) {
    return f == WFmt::kFp16 ? "fp16" : f == WFmt::kInt8 ? "int8" : "int4";
}

double weight_bytes(WFmt f, int K, int N) {
    const double e = static_cast<double>(K) * N;
    return f == WFmt::kFp16 ? 2 * e : f == WFmt::kInt8 ? e : e / 2;
}

std::vector<Shape> preset(const std::string &p) {
    if (p == "qwen3-2b") {
        return {{2048, 1024, "k/v"},     {2048, 2048, "q/o"},
                {2048, 12288, "gate_up"}, {6144, 2048, "down"},
                {2048, 151936, "lm_head"}};
    }
    return {};
}

// Qwen3/Qwen3-VL-2B attention (16 q heads, 8 kv heads, D=128) in the cache
// form the LLM driver runs: decode at four context lengths, a small chunk /
// speculative-verify block, and full prefill chunks against a history.
std::vector<AttnShape> attn_preset(const std::string &p) {
    if (p == "qwen3-2b") {
        return {{1, 256, "dec@256"},     {1, 1024, "dec@1k"},
                {1, 4096, "dec@4k"},     {1, 16384, "dec@16k"},
                {16, 1024, "s16@1k"},    {64, 1024, "s64@1k"},
                {256, 0, "pre256@0"},    {256, 1024, "pre256@1k"},
                {256, 4096, "pre256@4k"}};
    }
    return {};
}

std::vector<std::string> split(const std::string &s, char d) {
    std::vector<std::string> out;
    size_t b = 0;
    while (b <= s.size()) {
        size_t e = s.find(d, b);
        if (e == std::string::npos) e = s.size();
        if (e > b) out.push_back(s.substr(b, e - b));
        b = e + 1;
    }
    return out;
}

bool parse_args(int argc, char **argv, Args &a) {
    std::string shapes = "qwen3-2b";
    int first = 1;
    if (argc > 1 && (std::string(argv[1]) == "attention" ||
                     std::string(argv[1]) == "matmul")) {
        a.attention = std::string(argv[1]) == "attention";
        first = 2;
    }
    for (int i = first; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", k.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--weight") {
            const std::string v = val();
            if (v == "fp16") a.fmt = WFmt::kFp16;
            else if (v == "int8") a.fmt = WFmt::kInt8;
            else if (v == "int4") a.fmt = WFmt::kInt4;
            else { std::fprintf(stderr, "unknown --weight %s\n", v.c_str()); return false; }
        } else if (k == "--m") {
            a.m = std::max(1, std::atoi(val().c_str()));
        } else if (k == "--shapes") {
            shapes = val();
        } else if (k == "--qs") {
            a.qs.clear();
            for (const auto &t : split(val(), ',')) {
                a.qs.push_back(t == "auto" ? 0 : std::atoi(t.c_str()));
            }
        } else if (k == "--heads") {
            const auto t = split(val(), ':');
            if (t.size() != 3) { std::fprintf(stderr, "--heads H:Hkv:D\n"); return false; }
            a.heads = std::atoi(t[0].c_str());
            a.kv_heads = std::atoi(t[1].c_str());
            a.head_dim = std::atoi(t[2].c_str());
        } else if (k == "--wgs") {
            a.wgs.clear();
            a.wgs_given = true;
            for (const auto &t : split(val(), ',')) {
                a.wgs.push_back(t == "auto" ? 0 : std::atoi(t.c_str()));
            }
        } else if (k == "--rounds") {
            a.rounds = std::max(1, std::atoi(val().c_str()));
        } else if (k == "--target-ms") {
            a.target_ms = std::atof(val().c_str());
        } else if (k == "--ws-mb") {
            a.ws_mb = std::atof(val().c_str());
        } else if (k == "--csv") {
            a.csv = val();
        } else if (k == "--kv-kind") {
            const std::string v = val();
            if (v == "fp16") a.kv = Args::KVFmt::kFp16;
            else if (v == "fp8" || v == "fp8e4m3") a.kv = Args::KVFmt::kFp8;
            else if (v == "nvfp4") a.kv = Args::KVFmt::kNvfp4;
            else {
                std::fprintf(stderr, "unknown --kv-kind %s "
                             "(fp16|fp8|nvfp4)\n", v.c_str());
                return false;
            }
        } else if (k == "--kv-scale") {
            a.kv_scale = std::atof(val().c_str());
        } else if (k == "--stat") {
            const std::string v = val();
            if (v == "min") g_use_min = true;
            else if (v == "median") g_use_min = false;
            else {
                std::fprintf(stderr, "--stat min|median\n");
                return false;
            }
        } else if (k == "--dev") {
            a.dev = std::atoi(val().c_str());
        } else if (k == "--archives") {
            a.archives = split(val(), ',');
            if (a.archives.size() != 2) {
                std::fprintf(stderr, "--archives wants exactly two files A,B\n");
                return false;
            }
        } else if (k == "--w8a8") {
            a.w8a8 = true;
        } else if (k == "--transb") {
            a.transb = true;
        } else {
            std::fprintf(stderr,
                         "usage: %s [matmul] [--weight fp16|int8|int4] [--m M] "
                         "[--w8a8] [--transb] [--shapes qwen3-2b|KxN,...] "
                         "[--qs auto,4,8,...] "
                         "[--rounds R] [--target-ms T] [--ws-mb W] "
                         "[--csv FILE] [--dev N] [--archives A.bin,B.bin]\n"
                         "       %s attention [--shapes qwen3-2b|S:PAST,...] "
                         "[--heads H:Hkv:D] [--wgs auto,64,...] [common opts]\n",
                         argv[0], argv[0]);
            return false;
        }
    }
    if (a.attention) {
        for (const auto &t : split(shapes, ',')) {
            auto p = attn_preset(t);
            if (!p.empty()) {
                a.attn_shapes.insert(a.attn_shapes.end(), p.begin(), p.end());
                continue;
            }
            const size_t c = t.find(':');
            if (c == std::string::npos) {
                std::fprintf(stderr, "bad attention shape %s (want S:PAST or a preset)\n",
                             t.c_str());
                return false;
            }
            a.attn_shapes.push_back({std::atoi(t.substr(0, c).c_str()),
                                     std::atoi(t.substr(c + 1).c_str()), t});
        }
        a.wgs.erase(std::remove(a.wgs.begin(), a.wgs.end(), 0), a.wgs.end());
        a.wgs.insert(a.wgs.begin(), 0);
        return !a.attn_shapes.empty();
    }
    for (const auto &t : split(shapes, ',')) {
        auto p = preset(t);
        if (!p.empty()) {
            a.shapes.insert(a.shapes.end(), p.begin(), p.end());
            continue;
        }
        const size_t x = t.find('x');
        if (x == std::string::npos) {
            std::fprintf(stderr, "bad shape %s (want KxN or a preset)\n", t.c_str());
            return false;
        }
        a.shapes.push_back({std::atoi(t.substr(0, x).c_str()),
                            std::atoi(t.substr(x + 1).c_str()), t});
    }
    // The selector's own choice is always candidate 0.
    a.qs.erase(std::remove(a.qs.begin(), a.qs.end(), 0), a.qs.end());
    a.qs.insert(a.qs.begin(), 0);
    return !a.shapes.empty();
}

uint32_t lcg(uint32_t &st) {
    st = st * 1664525u + 1013904223u;
    return st >> 8;
}

// Scales are one constant: the reference then does not depend on which
// scale layout a kernel reads, and every value stays well inside fp16.
constexpr float kInt8Scale = 1.0f / 64.0f;
constexpr float kInt4Scale = 1.0f / 8.0f;
constexpr int kInt4Group = 64;

// One weight copy: the device tensors plus the dequantized values the CPU
// reference needs (copy 0 only).
struct Weight {
    std::vector<std::shared_ptr<core::ITensor>> tensors; // B (+ scale)
};

Weight make_weight(WFmt fmt, int K, int N, uint32_t seed,
                   std::vector<float> *deq,
                   std::shared_ptr<VulkanDevice> dev,
                   std::shared_ptr<VulkanCommandPool> pool,
                   bool transb = false) {
    Weight w;
    uint32_t st = seed;
    const size_t elems = static_cast<size_t>(K) * N;
    if (deq) deq->assign(elems, 0.0f);
    // transB=1 stores B as [N, K] (row n's K values contiguous): the transposed
    // SOURCE of the same logical weight W[n, k]. deq stays [K, N] indexed
    // (deq[k*N + n]) so the fp32 reference and the correctness check below are
    // unchanged -- only the bytes on the GPU move.
    auto store = [&](auto &tensor, size_t k, size_t n, auto val, float fval) {
        const size_t dst = transb ? (n * static_cast<size_t>(K) + k)
                                  : (k * static_cast<size_t>(N) + n);
        tensor[dst] = val;
        if (deq) (*deq)[k * static_cast<size_t>(N) + n] = fval;
    };
    if (fmt == WFmt::kFp16) {
        auto B = std::make_shared<core::Tensor<uint16_t>>(
            transb ? std::vector<int>{N, K} : std::vector<int>{K, N});
        B->reserveOnCPU();
        for (size_t k = 0; k < static_cast<size_t>(K); ++k) {
            for (size_t n = 0; n < static_cast<size_t>(N); ++n) {
                const uint32_t r = lcg(st);
                // Normal values in +-[1, 2): random bits would be mostly
                // NaN/denormal.
                const uint16_t h = static_cast<uint16_t>(
                    0x3C00 | (r & 0x03FF) | ((r >> 10 & 1) << 15));
                store(B->data(), k, n, h, core::ITensor::fp16_to_fp32(h));
            }
        }
        B->as_storage_buffer(dev);
        B->copyToGPU(pool);
        w.tensors = {B};
    } else if (fmt == WFmt::kInt8) {
        // Honor --transb like the fp16 branch: the CUDA bridge's int8 x int8
        // arm reads B as [N, K] (transB=1 is its operand contract), and an
        // earlier version kept [K, N] here while the op carried transB=1 -- so
        // the A/B measured a wrong answer. deq stays [K, N] indexed (the
        // lambda's fval handles that).
        auto B = std::make_shared<core::Tensor<int8_t>>(
            transb ? std::vector<int>{N, K} : std::vector<int>{K, N});
        B->reserveOnCPU();
        for (size_t k = 0; k < static_cast<size_t>(K); ++k) {
            for (size_t n = 0; n < static_cast<size_t>(N); ++n) {
                const int8_t v = static_cast<int8_t>(lcg(st) & 0xFF);
                store(B->data(), k, n, v, v * kInt8Scale);
            }
        }
        auto S = std::make_shared<core::Tensor<float>>(std::vector<int>{N});
        S->reserveOnCPU();
        std::fill(S->data().begin(), S->data().end(), kInt8Scale);
        B->as_storage_buffer(dev);
        S->as_storage_buffer(dev);
        B->copyToGPU(pool);
        S->copyToGPU(pool);
        w.tensors = {B, S};
    } else {
        // Signed int4, two consecutive [K, N] row-major elements per byte, low
        // nibble first; group-64 fp32 scales.
        auto B = std::make_shared<core::Tensor<int8_t>>(std::vector<int>{K, N});
        B->set_elem_kind(core::ElemKind::kInt4);
        const size_t nbytes = elems / 2;
        B->set_payload_bytes(static_cast<int>(nbytes));
        std::vector<int8_t> wb(nbytes);
        for (size_t i = 0; i < nbytes; ++i) {
            const uint8_t byte = static_cast<uint8_t>(lcg(st) & 0xFF);
            wb[i] = static_cast<int8_t>(byte);
            if (deq) {
                const int lo = byte & 15, hi = byte >> 4;
                (*deq)[2 * i] = (lo >= 8 ? lo - 16 : lo) * kInt4Scale;
                (*deq)[2 * i + 1] = (hi >= 8 ? hi - 16 : hi) * kInt4Scale;
            }
        }
        B->fillToCPU(wb);
        auto S = std::make_shared<core::Tensor<float>>(
            std::vector<int>{K / kInt4Group * N});
        S->fillToCPU(std::vector<float>(static_cast<size_t>(K / kInt4Group) * N,
                                        kInt4Scale));
        B->as_storage_buffer(dev);
        S->as_storage_buffer(dev);
        B->copyToGPU(pool);
        S->copyToGPU(pool);
        w.tensors = {B, S};
    }
    return w;
}

struct Candidate {
    std::string grid_id;                        // grid cell, before dedup suffixes
    std::string knobs_desc;                     // how it was steered
    std::unique_ptr<core::MatmulKnobs> knobs;   // MatMul: stable address for
                                                // the override; null = none
    std::vector<std::shared_ptr<ops::Operator>> ops; // one per weight copy
    std::shared_ptr<core::Tensor<uint16_t>> out;  // copy 0's (checked) output
    std::vector<std::vector<std::shared_ptr<core::ITensor>>> outs; // per copy
    std::string route;                          // route_info() of copy 0
    std::string tag;
    double err = 0.0;
    bool wrong = false;
    // Libcuda foreign-queue route (`cuda_*_wg`/`_wgs`/`_tc`/`_fb`): the op runs
    // through VulkanCommandBuffer::foreign_queue_hook, so it must be timed in
    // graph mode (re-recorded per sample, segments chained through timeline
    // semaphores) -- a plain recorded chain only contains an empty timestamp
    // pair. See run_graph_sample.
    bool foreign = false;
    int chain = 0;
    std::shared_ptr<VulkanCommandBuffer> cmd;
    std::vector<std::shared_ptr<VulkanCommandBuffer>> graph_segs;
    int graph_chain = 0;
    std::unique_ptr<VulkanQueryPool> ts;
    std::vector<double> samples_ms;             // per-dispatch
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

double stat_of(const std::vector<double> &v) {
    if (v.empty()) return 0.0;
    if (g_use_min) return *std::min_element(v.begin(), v.end());
    return median(v);
}

// Record `chain` dispatches cycling over the candidate's ops (weight copies).
void record_chain(Candidate &c, int chain,
                  const std::vector<std::vector<std::shared_ptr<core::ITensor>>> &ins,
                  const std::shared_ptr<VulkanCommandPool> &pool,
                  const std::shared_ptr<VulkanDevice> &dev) {
    if (c.knobs) core::set_matmul_knobs_override(c.knobs.get());
    if (!c.cmd) {
        c.cmd = std::make_shared<VulkanCommandBuffer>(pool, 0);
        c.cmd->set_replayable(true); // submitted once per sample
        c.ts = std::make_unique<VulkanQueryPool>(dev->getLogicalDevice(), 2);
    }
    c.cmd->begin();
    c.ts->begin(c.cmd->get());
    for (int i = 0; i < chain; ++i) {
        auto &op = c.ops[i % c.ops.size()];
        op->set_graph_cmd(c.cmd);
        op->onExecute(ins[i % c.ops.size()], c.outs[i % c.ops.size()], 0);
        op->set_graph_cmd(nullptr);
        c.cmd->pipelineBarrier();
    }
    c.ts->end(c.cmd->get());
    c.cmd->end();
    c.chain = chain;
    if (c.knobs) core::set_matmul_knobs_override(nullptr);
}

// One submit + wait; returns ms per dispatch (0 on an unusable sample).
double run_chain(Candidate &c, const std::shared_ptr<VulkanQueue> &queue,
                 const std::shared_ptr<VulkanDevice> &dev) {
    c.cmd->submit(queue);
    dev->wait_all_done();
    auto tk = c.ts->getResults();
    if (tk.size() < 2 || tk[1] <= tk[0]) return 0.0;
    return static_cast<double>(tk[1] - tk[0]) *
           static_cast<double>(dev->getTimestampPeriod()) * 1e-6 / c.chain;
}

std::string route_tag_of(const std::string &info) {
    return info.substr(0, info.find(' '));
}

// "ksplit_w8wide batch=1 m=1 n=.. k=.. transB=0 rep=1 mid=0 q=16 wide=1 gx=8 gy=1"
// -> "ksplit_w8wide q=16 wide=1 gx=8"
std::string route_short(const std::string &info) {
    std::string out = route_tag_of(info);
    for (const char *key : {" q=", " wide=", " gx=", " splits="}) {
        const size_t p = info.find(key);
        if (p == std::string::npos) continue;
        const size_t e = info.find(' ', p + 1);
        out += info.substr(p, e == std::string::npos ? std::string::npos : e - p);
    }
    return out;
}

// Route tags whose work runs on the libcuda stream through foreign_queue_hook
// rather than being recorded into the Vulkan command buffer: wgmma (`_wg` /
// `_wgs`), tcgen05 (`_tc`) and the cp.async fallback (`_fb`). The plain chain
// path cannot time them -- onExecute completes the CUDA launch during
// recording and the replayed command buffer has no work in it.
bool is_foreign_tag(const std::string &tag) {
    auto ends = [&](const char *suf) {
        const size_t n = std::strlen(suf);
        return tag.size() >= n &&
               tag.compare(tag.size() - n, n, suf) == 0;
    };
    return ends("_wg") || ends("_wgs") || ends("_tc") || ends("_fb");
}

using Inputs = std::vector<std::vector<std::shared_ptr<core::ITensor>>>;

// One graph-mode sample of a foreign-route candidate: record `chain`
// dispatches into segments split by foreign_queue_hook (mirroring
// Runtime::Run()'s graph submit: close+submit the open segment, call
// encode(after, after_val, &done_sem, &done_val), open a fresh segment that
// waits on the returned timeline and repoint the current op at it). Timestamps
// span the first segment's start to the last segment's end, so the host-side
// import/enqueue gap between segments (which the next segment waits on) is
// included. Re-recorded every sample because a foreign op is host work.
double run_graph_sample(Candidate &c, int chain, const Inputs &ins,
                        const std::shared_ptr<VulkanQueue> &queue,
                        const std::shared_ptr<VulkanCommandPool> &pool,
                        const std::shared_ptr<VulkanDevice> &dev) {
    if (!c.ts) c.ts = std::make_unique<VulkanQueryPool>(dev->getLogicalDevice(), 2);
    while (static_cast<int>(c.graph_segs.size()) < chain + 1) {
        auto seg = std::make_shared<VulkanCommandBuffer>(pool, 0);
        seg->set_replayable(true);
        c.graph_segs.push_back(seg);
    }
    auto &segs = c.graph_segs;
    int si = 0;
    ops::Operator *cur_op = nullptr;
    segs[0]->clearWaits();
    segs[0]->begin();
    c.ts->begin(segs[0]->get());
    if (c.knobs) core::set_matmul_knobs_override(c.knobs.get());
    VulkanCommandBuffer::foreign_queue_hook =
        [&](const VulkanCommandBuffer::ForeignEncode &encode) {
            auto &cur = segs[si];
            cur->end();
            const VkSemaphore after = cur->getSignalSemaphore();
            const uint64_t after_val = cur->submit(queue);
            VkSemaphore done_sem = VK_NULL_HANDLE;
            uint64_t done_val = 0;
            encode(after, after_val, &done_sem, &done_val);
            ++si;
            auto &nxt = segs[si];
            nxt->clearWaits();
            nxt->begin();
            if (done_sem != VK_NULL_HANDLE && done_val != 0)
                nxt->addWait(done_sem, done_val,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            if (cur_op) cur_op->repoint_graph_cmd(nxt);
        };
    try {
        for (int i = 0; i < chain; ++i) {
            auto &op = c.ops[i % c.ops.size()];
            cur_op = op.get();
            op->set_graph_cmd(segs[si]);
            op->onExecute(ins[i % c.ops.size()], c.outs[i % c.ops.size()], 0);
            op->set_graph_cmd(nullptr);
            cur_op = nullptr;
            segs[si]->pipelineBarrier();
        }
    } catch (...) {
        VulkanCommandBuffer::foreign_queue_hook = nullptr;
        if (c.knobs) core::set_matmul_knobs_override(nullptr);
        throw;
    }
    if (c.knobs) core::set_matmul_knobs_override(nullptr);
    VulkanCommandBuffer::foreign_queue_hook = nullptr;
    auto &last = segs[si];
    c.ts->end(last->get());
    last->end();
    last->submit(queue);
    dev->wait_all_done();
    cuda::reclaim_async(dev.get(), true);
    auto tk = c.ts->getResults();
    if (tk.size() < 2 || tk[1] <= tk[0]) return 0.0;
    return static_cast<double>(tk[1] - tk[0]) *
           static_cast<double>(dev->getTimestampPeriod()) * 1e-6 / chain;
}

// Size every candidate's chain from a warm estimate, then sample all of them
// round-robin (odd rounds reversed). Round -1 is discarded: whoever goes first
// otherwise pays the clock ramp the chain-length probes may have let decay.
//
// Takes pointers so a caller can measure candidates that live in different
// containers -- the --archives A/B keeps one vector per arm.
void measure(const std::vector<Candidate *> &cands, int rounds, double target_ms,
             const Inputs &ins, const std::shared_ptr<VulkanQueue> &queue,
             const std::shared_ptr<VulkanCommandPool> &pool,
             const std::shared_ptr<VulkanDevice> &dev) {
    for (auto *cp : cands) {
        auto &c = *cp;
        if (c.foreign) {
            for (int w = 0; w < 3; ++w)
                run_graph_sample(c, 16, ins, queue, pool, dev); // clock up
            double est = 0.0;
            for (int w = 0; w < 2; ++w)
                est = std::max(est, run_graph_sample(c, 16, ins, queue, pool, dev));
            const int chain = std::clamp(
                static_cast<int>(std::ceil(target_ms / std::max(est, 1e-3))),
                16, 4096);
            c.graph_chain = chain;
            run_graph_sample(c, chain, ins, queue, pool, dev); // warm long once
            continue;
        }
        record_chain(c, 16, ins, pool, dev);
        for (int w = 0; w < 3; ++w) run_chain(c, queue, dev); // clock up
        double est = 0.0;
        for (int w = 0; w < 2; ++w) est = std::max(est, run_chain(c, queue, dev));
        const int chain = std::clamp(
            static_cast<int>(std::ceil(target_ms / std::max(est, 1e-3))), 16,
            4096);
        record_chain(c, chain, ins, pool, dev);
        run_chain(c, queue, dev); // warm the long recording once
    }
    for (int r = -1; r < rounds; ++r) {
        for (size_t i = 0; i < cands.size(); ++i) {
            auto &c = *cands[(r & 1) ? cands.size() - 1 - i : i];
            const double ms =
                c.foreign ? run_graph_sample(c, c.graph_chain, ins, queue, pool,
                                             dev)
                          : run_chain(c, queue, dev);
            if (ms > 0 && r >= 0) c.samples_ms.push_back(ms);
        }
    }
}

std::vector<Candidate *> ptrs(std::vector<Candidate> &v) {
    std::vector<Candidate *> out;
    out.reserve(v.size());
    for (auto &c : v) out.push_back(&c);
    return out;
}

// Paired A/B over two archives measured in the same process.
//
// The unit of evidence is a PAIR: the same grid cell built from archive A and
// from archive B, sampled adjacently by `measure`. Per-pair deltas cancel the
// clock state that makes cross-process runs on this card unusable (see the
// --archives comment in struct Args), so the report is a distribution of
// (B/A - 1), not two independent medians.
//
// Rows whose route does not depend on the archive are the null control: if the
// modules are byte-identical (or the route never reads the archive, like
// cuda_f16) the delta must be 0 and its spread is the harness's own noise.
struct AbStat {
    std::string route;
    double delta = 0.0;   // median of the per-pair (B/A - 1)
    double mean_abs = 0.0; // harness resolution on this shape
    size_t pairs = 0;
};

void report_ab(const std::string &head, const std::string &key,
               const std::vector<std::pair<const Candidate *, const Candidate *>>
                   &pairs,
               FILE *csv, const std::string &device,
               const char *aname, const char *bname, AbStat *out) {
    std::printf("\n== %s\n", head.c_str());
    std::printf("   A=%s\n   B=%s\n", aname, bname);
    std::printf("  %-38s %10s %10s %8s %12s %9s  %s\n", "route", "A us", "B us",
                "delta", "samples", "err", "steered by");
    std::vector<double> deltas;   // per cell: median of its per-round deltas
    std::vector<double> all_rd;   // every per-round delta, pooled for the tail
    for (const auto &pr : pairs) {
        const Candidate &ca = *pr.first, &cb = *pr.second;
        const double ma = stat_of(ca.samples_ms), mb = stat_of(cb.samples_ms);
        if (ma <= 0 || mb <= 0) continue;
        const double d = (mb / ma - 1) * 100;
        double lo = 1e9, hi = 0;
        for (double v : ca.samples_ms) { lo = std::min(lo, v); hi = std::max(hi, v); }
        for (double v : cb.samples_ms) { lo = std::min(lo, v); hi = std::max(hi, v); }
        const double spread = ma > 0 ? (hi - lo) / ma * 100 : 0;
        // Per-round deltas, not just one delta of the two medians: `measure`
        // samples the interleaved list in one pass per round, so A_i[r] and
        // B_i[r] were taken one chain-length apart. That is the pair the whole
        // method rests on, and it yields `rounds` observations per grid cell
        // instead of one.
        const size_t nr = std::min(ca.samples_ms.size(), cb.samples_ms.size());
        std::vector<double> rd;
        for (size_t r = 0; r < nr; ++r) {
            const double x = ca.samples_ms[r], y = cb.samples_ms[r];
            if (x > 0 && y > 0) rd.push_back((y / x - 1) * 100);
        }
        const double dmed = rd.empty() ? d : median(rd);
        all_rd.insert(all_rd.end(), rd.begin(), rd.end());
        // Routes can legitimately differ when the archive lacks the module the
        // selector wants; printing both makes that visible instead of looking
        // like a pure timing delta.
        const std::string ra = route_short(ca.route), rb = route_short(cb.route);
        char spread_s[32];
        std::snprintf(spread_s, sizeof(spread_s), "%zu rounds", rd.size());
        std::printf("  %-38s %10.1f %10.1f %+7.1f%% %10s %9.1e  %s%s\n",
                    ra.c_str(), ma * 1e3, mb * 1e3, dmed, spread_s,
                    std::max(ca.err, cb.err), ca.grid_id.c_str(),
                    ra != rb ? "  [route differs]" : "");
        if (ca.wrong || cb.wrong) std::printf("      !! WRONG: A=%d B=%d\n", ca.wrong, cb.wrong);
        deltas.push_back(dmed);
        if (csv) {
            std::fprintf(csv,
                         "\"%s\",%s,\"%s\",\"%s\",%.2f,%.2f,%.2f,%.1f,%.3e,%d,%d\n",
                         device.c_str(), key.c_str(), ca.grid_id.c_str(),
                         ra.c_str(), ma * 1e3, mb * 1e3, dmed, spread,
                         std::max(ca.err, cb.err), ca.wrong ? 1 : 0,
                         cb.wrong ? 1 : 0);
        }
    }
    if (!deltas.empty()) {
        // Two aggregation levels on purpose. `deltas` (one median per grid
        // cell) is what the summary prints: cells are the independent
        // configurations. `all_rd` (every per-round delta) is the pooled tail,
        // which says how well the harness resolves a single measurement -- a
        // 2% cell median sitting on a 15% per-round spread is not a result.
        double sum = 0;
        for (double d : deltas) sum += std::fabs(d);
        double sum_all = 0;
        for (double d : all_rd) sum_all += std::fabs(d);
        std::printf("  --- %zu cells, %zu round-pairs   median %+.2f%%   "
                    "cell mean|d| %.2f%%   per-round mean|d| %.2f%%\n",
                    deltas.size(), all_rd.size(), median(all_rd), sum / deltas.size(),
                    all_rd.empty() ? 0.0 : sum_all / all_rd.size());
        if (out) {
            out->route = pairs.empty() ? "" : route_short(pairs[0].first->route);
            out->delta = median(all_rd);
            out->mean_abs = all_rd.empty() ? 0.0 : sum_all / all_rd.size();
            out->pairs = all_rd.size();
        }
    }
}

// Per-shape table, fastest first. cands[0] is the selector's own route.
// `bytes` is what one dispatch must read (for the GB/s column); `key` is the
// CSV row prefix. Returns the fastest correct candidate (null if none).
const Candidate *report(const std::string &head, const std::string &key,
                        const std::vector<Candidate> &cands, double bytes,
                        FILE *csv, const std::string &device) {
    std::printf("\n== %s\n", head.c_str());
    const Candidate *autoc = cands.empty() ? nullptr : &cands[0];
    const Candidate *best = nullptr;
    for (const auto &c : cands) {
        if (c.wrong || c.samples_ms.empty()) continue;
        if (!best || stat_of(c.samples_ms) < stat_of(best->samples_ms)) best = &c;
    }
    std::vector<const Candidate *> order;
    for (const auto &c : cands) order.push_back(&c);
    std::sort(order.begin(), order.end(), [](auto *x, auto *y) {
        return stat_of(x->samples_ms) < stat_of(y->samples_ms);
    });
    std::printf("  %-36s %10s %7s %7s %8s %9s  %s\n", "route", "us", "GB/s",
                "spread", "vs auto", "err", "steered by");
    const double auto_ms = autoc ? median(autoc->samples_ms) : 0.0;
    for (const Candidate *c : order) {
        const double ms = median(c->samples_ms);
        double lo = 0, hi = 0;
        if (!c->samples_ms.empty()) {
            lo = *std::min_element(c->samples_ms.begin(), c->samples_ms.end());
            hi = *std::max_element(c->samples_ms.begin(), c->samples_ms.end());
        }
        const double spread = ms > 0 ? (hi - lo) / ms * 100 : 0;
        const double gbs = ms > 0 ? bytes / ms / 1e6 : 0.0;
        const char mark = c == autoc ? '*' : c == best ? '+' : ' ';
        std::printf("%c %-36s %10.1f %7.1f %6.1f%% %+7.1f%% %9.1e  %s%s\n", mark,
                    route_short(c->route).c_str(), ms * 1e3, gbs, spread,
                    auto_ms > 0 ? (ms / auto_ms - 1) * 100 : 0.0, c->err,
                    c->knobs_desc.c_str(), c->wrong ? "  WRONG" : "");
        if (csv) {
            std::fprintf(csv, "\"%s\",%s,\"%s\",\"%s\",%.2f,%.2f,%.1f,%.3e,%d,%d,%d\n",
                         device.c_str(), key.c_str(), c->knobs_desc.c_str(),
                         route_short(c->route).c_str(), ms * 1e3, gbs, spread,
                         c->err, c->wrong ? 1 : 0, c == autoc, c == best);
        }
    }
    if (autoc && autoc->wrong) {
        std::printf("  !! the selector's own route is WRONG on this shape\n");
    }
    return (autoc && best) ? best : nullptr;
}

// Random fp16 in +-amp; `host` gets the exact fp16 values.
std::shared_ptr<core::Tensor<uint16_t>>
rand_f16(const std::vector<int> &shape, float amp, uint32_t seed,
         std::vector<float> &host) {
    auto t = std::make_shared<core::Tensor<uint16_t>>(shape);
    t->reserveOnCPU();
    host.resize(static_cast<size_t>(t->num_elements()));
    uint32_t st = seed;
    for (size_t i = 0; i < host.size(); ++i) {
        const float f = (static_cast<float>(lcg(st) & 0xFFFF) / 65536.0f * 2 - 1) * amp;
        const uint16_t h = core::ITensor::fp32_to_fp16(f);
        t->data()[i] = h;
        host[i] = core::ITensor::fp16_to_fp32(h);
    }
    return t;
}

// Attention in the LLM driver's KV-cache form: Q [1,H,S,D], K/V_new
// [1,Hkv,S,D], cache_in [1,2,Hkv,past,D] in a buffer preallocated to the full
// kv_len, and `present` aliasing that same buffer (Tensor::alias_gpu_buffer)
// -- the in-place form, where the split kernel writes only the fresh rows.
// Candidates steer the op through its own attributes: flash (default/0/1;
// 1 also drops flash_min_rows / flash_min_wgs to 1, so it is a real force),
// kv_split (default/0/1) and kv_split_wgs (the split route's workgroup
// target), deduplicated on route_info() (tag + split count).
int run_attention(const Args &args, std::shared_ptr<VulkanDevice> dev,
                  std::shared_ptr<VulkanCommandPool> pool,
                  const std::shared_ptr<VulkanQueue> &queue, FILE *csv) {
    const int H = args.heads, Hkv = args.kv_heads, D = args.head_dim;
    std::printf("attention H=%d Hkv=%d D=%d (KV-cache form, present aliases the cache)\n",
                H, Hkv, D);
    struct Summary {
        std::string shape, auto_route, best_route, best_knobs;
        double auto_us, best_us;
    };
    std::vector<Summary> summary;
    for (const auto &sh : args.attn_shapes) {
        const int S = sh.S, past = sh.past, kv_len = past + S;
        // Slots per head-row and bytes per head-row, per cache format: fp16
        // holds D halves, fp8 D bytes, NVFP4 D/2 nibble bytes plus D/16 block
        // scale bytes (the op widens this to 9*D/8 slots).
        const int kv_slots = args.kv == Args::KVFmt::kNvfp4 ? D * 9 / 8 : D;
        const bool kv_quant = args.kv != Args::KVFmt::kFp16;
        // BYTES one cache head-row occupies: fp16 spends 2 per value, fp8 1,
        // NVFP4 9/16 (a nibble plus its 1/16 share of a block-scale byte).
        // This drives both the working-set copy count and the GB/s column, so
        // it has to be the storage width, not the slot count -- using D for
        // NVFP4 overestimated the traffic by 16/9 and, at 1k+, made the sweep
        // allocate enough copies to thrash.
        const double kv_row_bytes =
            args.kv == Args::KVFmt::kFp16
                ? 2.0 * D
                : args.kv == Args::KVFmt::kNvfp4 ? D * 9.0 / 16.0 : double(D);
        // What one dispatch must read: the whole K/V history plus the fresh
        // rows, in the cache's own width.
        const double bytes = 2.0 * Hkv * kv_len * kv_row_bytes;
        const int copies = std::clamp(
            static_cast<int>(std::ceil(args.ws_mb * 1e6 / bytes)), 1, 28);
        Inputs ins;
        std::vector<std::shared_ptr<core::Tensor<uint16_t>>> ys;
        // The cache is fp16 or a byte container depending on --kv-kind, so
        // `present` is held by the ITensor base (same as Inputs).
        std::vector<std::shared_ptr<core::ITensor>> ps;
        std::vector<float> hq, hk, hv, hc; // copy 0's host values (decoded)
        for (int i = 0; i < copies; ++i) {
            std::vector<float> q, k, v, c;
            const uint32_t seed = 0x51u + 7919u * i;
            auto Q = rand_f16({1, H, S, D}, 2.0f, seed, q);
            auto K = rand_f16({1, Hkv, S, D}, 2.0f, seed + 1, k);
            auto V = rand_f16({1, Hkv, S, D}, 1.0f, seed + 2, v);
            // Cache: K rows amp 2, V rows amp 1, uploaded at full capacity
            // (kv_len rows per head), then narrowed to the `past` rows the
            // op treats as history. The buffer keeps the kv_len pitch.
            const size_t half = static_cast<size_t>(Hkv) * kv_len * D;
            // Two concrete shapes (fp16 cache, byte/E2M1 container); the
            // typed pointer does the setup and the base one is what the op
            // and `present` see.
            std::shared_ptr<core::Tensor<uint16_t>> C16;
            std::shared_ptr<core::Tensor<int8_t>> C8;
            std::shared_ptr<core::ITensor> C;
            if (!kv_quant) {
                C16 = rand_f16({1, 2, Hkv, kv_len, D}, 2.0f, seed + 3, c);
                for (size_t j = half; j < 2 * half; ++j) {
                    c[j] = core::ITensor::fp16_to_fp32(
                        core::ITensor::fp32_to_fp16(c[j] * 0.5f));
                    C16->data()[j] = core::ITensor::fp32_to_fp16(c[j]);
                }
                C = C16;
            } else {
                // Quantized cache: build the fp16 values, encode each head-row
                // into its container, then hand the bytes to a tensor whose
                // dtype (int8 for fp8, E2M1 for NVFP4) is what the op reads
                // to pick its cache_fp8 / cache_nv branch.
                std::vector<float> raw(2 * half);
                uint32_t st = seed + 3;
                for (size_t j = 0; j < 2 * half; ++j) {
                    const float f =
                        (static_cast<float>(lcg(st) & 0xFFFF) / 65536.0f * 2 - 1);
                    raw[j] = core::ITensor::fp16_to_fp32(
                        core::ITensor::fp32_to_fp16(f * (j < half ? 2.0f : 1.0f)));
                }
                C8 = std::make_shared<core::Tensor<int8_t>>(
                    std::vector<int>{1, 2, Hkv, kv_len, kv_slots});
                if (args.kv == Args::KVFmt::kNvfp4) {
                    // NVFP4's dims stay the logical 9*D/8 slots while the
                    // payload is half that many bytes; set_payload_bytes has
                    // to run before as_storage_buffer() or the SSBO is sized
                    // from the slot count (2x) and the op's row-capacity
                    // arithmetic reads a pitch nobody wrote at.
                    C8->set_elem_kind(core::ElemKind::kFloat4E2M1);
                    size_t elems = 1;
                    for (int d : {1, 2, Hkv, kv_len, kv_slots})
                        elems *= static_cast<size_t>(d);
                    C8->set_payload_bytes(
                        static_cast<int>(core::elem_bytes(
                            core::ElemKind::kFloat4E2M1, elems)));
                }
                C8->reserveOnCPU();
                c.resize(2 * half);
                auto &dst = C8->data();
                C = C8;
                std::vector<float> deq(D);
                for (int comp = 0; comp < 2; ++comp) {
                    for (int h = 0; h < Hkv; ++h) {
                        for (int r = 0; r < kv_len; ++r) {
                            const float *row =
                                &raw[(static_cast<size_t>(comp) * Hkv + h) *
                                         kv_len * D +
                                     static_cast<size_t>(r) * D];
                            // BYTE offset of this head-row. NVFP4's 9*D/8 is
                            // a slot count (4-bit), so the byte stride is
                            // 9*D/16 -- using kv_slots there addressed every
                            // row twice as far out as it should be, which is
                            // what made every NVFP4 route read the same wrong
                            // history.
                            const size_t row_bytes =
                                args.kv == Args::KVFmt::kNvfp4
                                    ? static_cast<size_t>(D) * 9 / 16
                                    : static_cast<size_t>(D);
                            const size_t base =
                                ((static_cast<size_t>(comp) * Hkv + h) * kv_len +
                                 r) * row_bytes;
                            if (args.kv == Args::KVFmt::kNvfp4) {
                                kvc::nvfp4_row(row, D, args.kv_scale,
                                               reinterpret_cast<uint8_t *>(
                                                   dst.data() + base),
                                               deq.data());
                            } else {
                                kvc::fp8_row(row, D, args.kv_scale,
                                             reinterpret_cast<uint8_t *>(
                                                 dst.data() + base),
                                         deq.data());
                            }
                            std::memcpy(
                                &c[(static_cast<size_t>(comp) * Hkv + h) *
                                       kv_len * D +
                                   static_cast<size_t>(r) * D],
                                deq.data(), sizeof(float) * D);
                        }
                    }
                }
            }
            for (auto t : {Q, K, V}) {
                t->as_storage_buffer(dev);
                t->copyToGPU(pool);
            }
            if (!kv_quant) {
                // Elements, for a half tensor: the full K+V pitch of one
                // kv_len (the op reads the row capacity back out of the buffer
                // size, so this has to be exactly 2*Hkv*kv_len rows).
                C16->preallocate_buffer(dev, 2 * half);
                C16->copyToGPU(pool);
                C16->resize(std::vector<int>{1, 2, Hkv, past, D});
                C16->toGPU();
                auto P16 = std::make_shared<core::Tensor<uint16_t>>(
                    std::vector<int>{1, 2, Hkv, kv_len, D});
                P16->alias_gpu_buffer(*C16);
                ps.push_back(P16);
            } else {
                // Preallocate the whole kv_len pitch: `present` aliases this
                // buffer at the full capacity while the history view is only
                // `past` rows, and a shape-sized allocation is too small.
                // Sizes are in BYTES of the container: fp8 spends D per
                // head-row, NVFP4 9*D/16 (nibble bytes plus the block
                // scales), and the op derives the row pitch from exactly that
                // (ops/Attention.hpp row_capacity / cache_row_bytes).
                const size_t row_bytes = args.kv == Args::KVFmt::kNvfp4
                                             ? static_cast<size_t>(D) * 9 / 16
                                             : static_cast<size_t>(D);
                C8->preallocate_buffer(
                    dev, static_cast<VkDeviceSize>(2) * Hkv * kv_len * row_bytes);
                C8->copyToGPU(pool);
                C8->resize(std::vector<int>{1, 2, Hkv, past, kv_slots});
                C8->toGPU();
                // Same container/dtype as the cache; `present` aliases it, and
                // the op reads the dtype to decide how to write the fresh rows.
                auto P8 = std::make_shared<core::Tensor<int8_t>>(
                    std::vector<int>{1, 2, Hkv, kv_len, kv_slots});
                if (args.kv == Args::KVFmt::kNvfp4)
                    P8->set_elem_kind(core::ElemKind::kFloat4E2M1);
                P8->alias_gpu_buffer(*C8);
                ps.push_back(P8);
            }
            auto Y = std::make_shared<core::Tensor<uint16_t>>(
                std::vector<int>{1, H, S, D});
            Y->as_storage_buffer(dev);
            // The additive causal bias, as the graph form carries it:
            // [1, S, kv] in Q's element type, 0 or -inf, indexed
            // (b*S+s)*kv + j. The row kernel derives causality itself, but the
            // tiled flash kernel reads this bias when the op reports one --
            // without it a flash candidate is scored against a reference that
            // also has no bias and still disagrees, which is what the WRONG
            // column was showing before this was wired in.
            auto Msk = std::make_shared<core::Tensor<uint16_t>>(
                std::vector<int>{1, S, kv_len});
            Msk->reserveOnCPU();
            for (int s = 0; s < S; ++s) {
                for (int j = 0; j < kv_len; ++j) {
                    const bool visible = j <= past + s;
                    Msk->data()[static_cast<size_t>(s) * kv_len + j] =
                        core::ITensor::fp32_to_fp16(visible ? 0.0f : -65504.0f);
                }
            }
            Msk->as_storage_buffer(dev);
            Msk->copyToGPU(pool);
            ins.push_back({Q, K, V, C, Msk});
            ys.push_back(Y);
            if (i == 0) { hq = q; hk = k; hv = v; hc = c; }
        }

        // fp32 reference: heads 0 and H-1, up to 16 rows each.
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int rep = H / Hkv;
        const int row_step = std::max(1, S / 16);
        struct RefRow { int h, s; std::vector<double> y; };
        std::vector<RefRow> ref;
        double ref_max = 1e-30;
        std::vector<double> sc(kv_len);
        for (int h : {0, H - 1}) {
            const int hk_ = h / rep;
            for (int s = 0; s < S; s += row_step) {
                auto krow = [&](int j, int d) -> double {
                    return j < past ? hc[((0 * Hkv + hk_) * static_cast<size_t>(kv_len) + j) * D + d]
                                    : hk[(static_cast<size_t>(hk_) * S + (j - past)) * D + d];
                };
                auto vrow = [&](int j, int d) -> double {
                    return j < past ? hc[((1 * Hkv + hk_) * static_cast<size_t>(kv_len) + j) * D + d]
                                    : hv[(static_cast<size_t>(hk_) * S + (j - past)) * D + d];
                };
                const int last = past + s; // causal: rows <= past + s
                double mx = -1e300;
                for (int j = 0; j <= last; ++j) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d)
                        dot += hq[(static_cast<size_t>(h) * S + s) * D + d] * krow(j, d);
                    sc[j] = dot * scale;
                    mx = std::max(mx, sc[j]);
                }
                double l = 0;
                for (int j = 0; j <= last; ++j) { sc[j] = std::exp(sc[j] - mx); l += sc[j]; }
                RefRow r{h, s, std::vector<double>(D, 0.0)};
                for (int d = 0; d < D; ++d) {
                    for (int j = 0; j <= last; ++j) r.y[d] += sc[j] * vrow(j, d);
                    r.y[d] /= l;
                    ref_max = std::max(ref_max, std::fabs(r.y[d]));
                }
                ref.push_back(std::move(r));
            }
        }

        std::unordered_map<std::string, std::string> base{
            {"scale", std::to_string(scale)},
            {"num_heads", std::to_string(H)},
            {"num_kv_heads", std::to_string(Hkv)},
            {"causal", S > 1 ? "1" : "0"},
            {"has_mask", "1"},
            {"mask_causal", "1"},
            {"has_cache", "1"}};
        if (kv_quant) {
            // The op rejects a quantized cache without a positive scale; the
            // kernels multiply the decoded value by it.
            base["cache_scale"] = std::to_string(args.kv_scale);
        }
        std::vector<Candidate> cands;
        std::map<std::string, size_t> seen;
        // When the caller asks for explicit wgs values they are probing the
        // split route's launch shape. Cross them with every flash/kv_split
        // combination (3 x 3 x N candidates, each building a pipeline and a
        // timed chain) and the sweep takes minutes per shape on an integrated
        // part and starts timing out on the larger caches. Pin flash off and
        // kv_split on in that mode: the question being asked is "which slice
        // count", and the other routes are already covered by a run without
        // --wgs.
        const bool wgs_only = args.wgs_given;
        for (int fl : (wgs_only ? std::vector<int>{0} : std::vector<int>{-1, 0, 1}))
        for (int sp : (wgs_only ? std::vector<int>{1} : std::vector<int>{-1, 0, 1}))
        for (int w : args.wgs) {
            if (w && sp == 0) continue;    // wgs only steers the split route
            auto at = base;
            std::string desc;
            if (fl >= 0) { at["flash"] = std::to_string(fl); desc += " flash=" + at["flash"]; }
            if (fl == 1) { // forced: past the row / workgroup thresholds too
                at["flash_min_rows"] = "1";
                at["flash_min_wgs"] = "1";
            }
            if (sp >= 0) { at["kv_split"] = std::to_string(sp); desc += " kv_split=" + at["kv_split"]; }
            if (w) { at["kv_split_wgs"] = std::to_string(w); desc += " wgs=" + std::to_string(w); }
            if (desc.empty()) desc = " auto";
            Candidate c;
            c.knobs_desc = desc.substr(1);
            c.out = ys[0];
            for (int i = 0; i < copies; ++i) c.outs.push_back({ys[i], ps[i]});
            auto make_op = [&]() {
                auto op = ops::create_from_type(ops::OpType::ATTENTION, 1, 0, true);
                op->set_name(sh.name);
                op->set_runtime_device(dev, pool);
                op->setAttribute(at);
                return std::shared_ptr<ops::Operator>(std::move(op));
            };
            // Probe on copy 0 alone; the other copies only for a new route.
            c.ops.push_back(make_op());
            try {
                record_chain(c, 1, ins, pool, dev);
                run_chain(c, queue, dev);
            } catch (const std::exception &e) {
                std::printf("  [%s] %s: %s\n", sh.name.c_str(), c.knobs_desc.c_str(), e.what());
                continue;
            }
            c.route = c.ops[0]->route_info();
            c.tag = route_tag_of(c.route);
            c.foreign = is_foreign_tag(c.tag);
            const std::string key = route_short(c.route);
            if (seen.count(key)) {
                cands[seen[key]].knobs_desc += " | " + c.knobs_desc;
                continue;
            }
            c.out->reserveOnCPU();
            c.out->copyToCPU(pool);
            double err = 0;
            for (const auto &r : ref) {
                for (int d = 0; d < D; ++d) {
                    const double g = core::ITensor::fp16_to_fp32(
                        c.out->data()[(static_cast<size_t>(r.h) * S + r.s) * D + d]);
                    err = std::max(err, std::isfinite(g) ? std::fabs(g - r.y[d]) : 1e30);
                }
            }
            c.err = err / ref_max;
            c.wrong = c.err > 2e-2;
            for (int i = 1; i < copies; ++i) c.ops.push_back(make_op());
            seen[key] = cands.size();
            cands.push_back(std::move(c));
        }
        if (cands.empty()) continue;
        measure(ptrs(cands), args.rounds, args.target_ms, ins, queue, pool, dev);
        char head[256];
        std::snprintf(head, sizeof(head),
                      "%s  S=%d past=%d kv=%d  (%.1f MB K/V, %d cop%s, %zu routes)",
                      sh.name.c_str(), S, past, kv_len, bytes / 1e6, copies,
                      copies == 1 ? "y" : "ies", cands.size());
        char key[128];
        std::snprintf(key, sizeof(key), "attention,%d,%d,%d,%s", S, past, kv_len,
                      sh.name.c_str());
        const Candidate *autoc = &cands[0];
        if (const Candidate *best = report(head, key, cands, bytes, csv,
                                           dev->getDeviceName())) {
            summary.push_back({sh.name, route_short(autoc->route),
                               route_short(best->route), best->knobs_desc,
                               median(autoc->samples_ms) * 1e3,
                               stat_of(best->samples_ms) * 1e3});
        }
    }
    std::printf("\n== summary (attention H=%d Hkv=%d D=%d): * = selector, + = fastest correct\n",
                H, Hkv, D);
    std::printf("  %-10s %-24s %9s   %-24s %9s %8s\n", "shape", "selector route",
                "us", "best route", "us", "gain");
    for (const auto &r : summary) {
        const double gain = (1 - r.best_us / r.auto_us) * 100;
        std::printf("  %-10s %-24s %9.1f   %-24s %9.1f %7.1f%%%s  [%s]\n",
                    r.shape.c_str(), r.auto_route.c_str(), r.auto_us,
                    r.best_route.c_str(), r.best_us, gain,
                    gain > 5 ? "  <- retune" : "",
                    r.best_knobs.substr(0, r.best_knobs.find(" | ")).c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    Args args;
    if (!parse_args(argc, argv, args)) return 2;
    if (args.w8a8 && !args.attention && args.fmt != WFmt::kInt8) {
        std::fprintf(stderr, "--w8a8 needs --weight int8\n");
        return 2;
    }
    Logger::getInstance().setLevel(LOG_ERROR);
    // b3 cannot read the CMake-baked local path (/home/gwm is unreadable by
    // the wjj account), so allow an explicit archive like the probes do.
    // --archives opens both mapped copies here and pins each op to one, which
    // is what makes the paired A/B resolvable (struct Args explains why).
    std::unique_ptr<vkop::core::ShaderArchive> ab_a, ab_b;
    if (args.archives.empty()) {
        if (const char *archive = std::getenv("VKOP_ADA_ARCHIVE")) {
            vkop::core::ShaderArchive::set_process_default(archive);
        } else {
            vkop::dev::seed_shader_archive_from_build_tree();
        }
    } else {
        ab_a = vkop::core::ShaderArchive::open(args.archives[0]);
        ab_b = vkop::core::ShaderArchive::open(args.archives[1]);
        if (!ab_a || !ab_b) {
            std::fprintf(stderr, "cannot open %s as a VKSP archive\n",
                         (!ab_a ? args.archives[0] : args.archives[1]).c_str());
            return 1;
        }
        std::printf("A/B: %s (%zu entries) vs %s (%zu entries)\n",
                    args.archives[0].c_str(), ab_a->entry_count(),
                    args.archives[1].c_str(), ab_b->entry_count());
    }
    const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (args.dev < 0 || args.dev >= static_cast<int>(phydevs.size())) {
        std::printf("no vulkan device %d\n", args.dev);
        return 1;
    }
    auto dev = std::make_shared<VulkanDevice>(phydevs[args.dev]);
    auto pool = std::make_shared<VulkanCommandPool>(dev);
    auto queue = dev->getComputeQueue(0);
    if (args.attention) {
        std::printf("GPU: %s\n", dev->getDeviceName().c_str());
        FILE *acsv = args.csv.empty() ? nullptr : std::fopen(args.csv.c_str(), "w");
        if (acsv) {
            std::fprintf(acsv, "device,op,s,past,kv,shape,candidate,route,us,gbs,"
                               "spread_pct,err,wrong,is_auto,is_best\n");
        }
        const int rc = run_attention(args, dev, pool, queue, acsv);
        if (acsv) std::fclose(acsv);
        return rc;
    }
    const core::MatmulKnobs env_knobs = core::matmul_knobs_from_env();
    std::printf("GPU: %s  profile: %s  weight: %s%s  m=%d\n",
                dev->getDeviceName().c_str(),
                core::device_profile_for(dev->device_traits()).name.c_str(),
                fmt_name(args.fmt), args.w8a8 ? " (w8a8)" : "", args.m);

    FILE *csv = args.csv.empty() ? nullptr : std::fopen(args.csv.c_str(), "w");
    if (csv) {
        if (args.archives.empty()) {
            std::fprintf(csv, "device,weight,m,k,n,shape,candidate,route,us,gbs,"
                              "spread_pct,err,wrong,is_auto,is_best\n");
        } else {
            // Paired rows: one per (grid cell, shape), A and B side by side.
            std::fprintf(csv, "device,weight,m,k,n,shape,candidate,route,"
                              "a_us,b_us,delta_pct,spread_pct,err,wrong_a,wrong_b\n");
        }
    }
    struct Summary {
        std::string shape, auto_route, best_route, best_knobs;
        double auto_us, best_us;
    };
    std::vector<Summary> summary;
    struct AbSummary {
        std::string shape;
        AbStat st;
    };
    std::vector<AbSummary> ab_summary;

    for (const auto &s : args.shapes) {
        if (args.fmt == WFmt::kInt4 && s.K % kInt4Group != 0) {
            std::printf("skip %s: K %% %d != 0\n", s.name.c_str(), kInt4Group);
            continue;
        }
        const double wbytes = weight_bytes(args.fmt, s.K, s.N);
        const int copies = std::clamp(
            static_cast<int>(std::ceil(args.ws_mb * 1e6 / wbytes)), 1, 16);

        // A: random +-[0.5, 1) fp16 rows, shared by every op.
        auto A = std::make_shared<core::Tensor<uint16_t>>(
            std::vector<int>{args.m, s.K});
        A->reserveOnCPU();
        std::vector<float> a_f(static_cast<size_t>(args.m) * s.K);
        uint32_t st = 0xA5A5u;
        for (size_t i = 0; i < a_f.size(); ++i) {
            const uint32_t r = lcg(st);
            const uint16_t h = static_cast<uint16_t>(0x3800 | (r & 0x03FF) |
                                                     ((r >> 10 & 1) << 15));
            A->data()[i] = h;
            a_f[i] = core::ITensor::fp16_to_fp32(h);
        }
        A->as_storage_buffer(dev);
        A->copyToGPU(pool);

        // W8A8: the int8 A the graph's QuantizeLinear would produce (symmetric,
        // one scale for the whole tensor) plus that fp16 tensor as the trailing
        // fallback, which is exactly the [int8 A, W, scale, fp16 A] contract
        // ops/MatMul.hpp admits for a --w8a8 node.
        std::shared_ptr<core::Tensor<int8_t>> Aq;
        float a_scale = 1.0f;
        if (args.w8a8) {
            float amax = 0.0f;
            for (float v : a_f) amax = std::max(amax, std::fabs(v));
            a_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
            Aq = std::make_shared<core::Tensor<int8_t>>(
                std::vector<int>{args.m, s.K});
            Aq->reserveOnCPU();
            for (size_t i = 0; i < a_f.size(); ++i) {
                const float q = std::round(a_f[i] / a_scale);
                Aq->data()[i] =
                    static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
            }
            Aq->as_storage_buffer(dev);
            Aq->copyToGPU(pool);
        }

        std::vector<float> deq0;
        std::vector<Weight> weights;
        std::vector<std::vector<std::shared_ptr<core::ITensor>>> ins;
        for (int i = 0; i < copies; ++i) {
            weights.push_back(make_weight(args.fmt, s.K, s.N, 0x1234u + 977u * i,
                                          i == 0 ? &deq0 : nullptr, dev, pool,
                                          args.transb));
            std::vector<std::shared_ptr<core::ITensor>> in;
            in.push_back(args.w8a8 ? std::static_pointer_cast<core::ITensor>(Aq)
                                   : std::static_pointer_cast<core::ITensor>(A));
            in.insert(in.end(), weights.back().tensors.begin(),
                      weights.back().tensors.end());
            // The pre-quantization fp16 A, for the rounds the DP4A gate cannot
            // serve (here: dp4a off, or a shape the tiled gate rejects).
            if (args.w8a8) in.push_back(A);
            ins.push_back(in);
        }
        // fp32 reference on copy 0.
        std::vector<double> ref(static_cast<size_t>(args.m) * s.N, 0.0);
        for (int r = 0; r < args.m; ++r) {
            for (int k = 0; k < s.K; ++k) {
                const double av = a_f[static_cast<size_t>(r) * s.K + k];
                const float *wr = &deq0[static_cast<size_t>(k) * s.N];
                double *o = &ref[static_cast<size_t>(r) * s.N];
                for (int j = 0; j < s.N; ++j) o[j] += av * wr[j];
            }
        }
        double ref_max = 1e-30;
        for (double v : ref) ref_max = std::max(ref_max, std::fabs(v));

        // ---- candidates: knob grid, deduplicated on the recorded route ----
        //
        // One arm normally; two under --archives, in which case the whole grid
        // is built once per archive and every op is pinned with
        // set_shader_archive() (the hook Runtime uses) so the arm survives into
        // dispatch. Both archives must be mapped at the same time: an op holds
        // a raw pointer into the SPIR-V it resolved.
        std::vector<const core::ShaderArchive *> arms;
        if (args.archives.empty()) {
            arms.push_back(core::ShaderArchive::process_default());
        } else {
            arms.push_back(ab_a.get());
            arms.push_back(ab_b.get());
        }
        std::vector<std::vector<Candidate>> arm_cands(arms.size());
        for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<Candidate> &cands = arm_cands[ai];
        std::map<std::string, size_t> seen;
        const std::vector<int> wides = {0, -1, 1};
        const std::vector<int> ks512s = {0, 1};
        const std::vector<int> notile = args.m > 1 ? std::vector<int>{0, 1}
                                                   : std::vector<int>{0};
        // --w8a8 also crosses the DP4A switch, so the tiled int8 route and the
        // fp16-A fallback are measured in the same run (dp4a off is the
        // shipped default). -1 = leave the environment's value alone.
        const std::vector<int> dpas =
            args.w8a8 ? std::vector<int>{0, 1} : std::vector<int>{-1};
        // coopvec shared-matrix VMM: auto-selected by device capability + shape
        // gate, so cross "on" (the shipped default) against an explicit kill
        // switch to measure it head-to-head with the engine's own route on the
        // same shape. A shape the route's gate rejects dedups into the auto
        // candidate, so crossing it costs nothing where it cannot apply.
        const std::vector<int> cvs = {0, 1};
        // With dp4a on, also cross the 128-row double-buffered tile
        // (VKOP_DP4A_TILE2), so the fp16 fallback, the 64-row dp4a tile and
        // the 128-row form all measure in one run. When dp4a is off the two
        // collapse into the same candidate and dedup.
        const std::vector<int> t2s =
            args.w8a8 ? std::vector<int>{0, 1} : std::vector<int>{-1};
        for (int nt : notile)
        for (int wf : wides)
        for (int k5 : ks512s)
        for (int dpa : dpas)
        for (int cv : cvs)
        for (int t2 : t2s)
        for (int q : args.qs) {
            auto kn = std::make_unique<core::MatmulKnobs>(env_knobs);
            std::string desc;
            if (q) { kn->ksplit_q = q; desc += " q=" + std::to_string(q); }
            if (wf) { kn->wide_force = wf; desc += wf > 0 ? " wide=on" : " wide=off"; }
            if (k5) { kn->ksplit512_enabled = true; desc += " ks512"; }
            if (nt) { kn->tile_disabled = true; desc += " no_tile"; }
            if (cv) { kn->coopvec_disabled = true; desc += " no_coopvec"; }
            if (dpa >= 0) {
                kn->dp4a_enabled = dpa != 0;
                desc += dpa ? " dp4a" : " no_dp4a";
            }
            if (t2 >= 0) {
                kn->dp4a_tile2 = t2 != 0;
                desc += t2 ? " tile2" : " tile1";
            }
            if (desc.empty()) desc = " auto";
            Candidate c;
            c.grid_id = desc;
            c.knobs_desc = desc.substr(1);
            c.knobs = std::move(kn);
            c.out = std::make_shared<core::Tensor<uint16_t>>(
                std::vector<int>{args.m, s.N});
            c.out->as_storage_buffer(dev);
            c.outs.assign(copies, {c.out});
            core::set_matmul_knobs_override(c.knobs.get());
            for (int i = 0; i < copies; ++i) {
                auto op = ops::create_from_type(ops::OpType::MATMUL, 1, 0, true);
                op->set_name(s.name);
                if (args.w8a8) {
                    char s9[32];
                    std::snprintf(s9, sizeof(s9), "%.9g", a_scale);
                    op->setAttribute({{"a_scale", s9}});
                }
                if (args.transb) {
                    op->setAttribute({{"transB", "1"}});
                }
                // Must precede set_runtime_device: that is where the op
                // resolves its primary module and builds every secondary coop
                // pipeline, and it reads whatever archive is installed here.
                op->set_shader_archive(arms[ai]);
                op->set_runtime_device(dev, pool);
                c.ops.push_back(std::move(op));
            }
            core::set_matmul_knobs_override(nullptr);
            // Probe: one dispatch on copy 0 -> route + correctness.
            record_chain(c, 1, ins, pool, dev);
            run_chain(c, queue, dev);
            c.route = c.ops[0]->route_info();
            c.tag = route_tag_of(c.route);
            c.foreign = is_foreign_tag(c.tag);
            const std::string key = route_short(c.route);
            if (seen.count(key)) {
                cands[seen[key]].knobs_desc += " | " + c.knobs_desc;
                continue;
            }
            c.out->reserveOnCPU();
            c.out->copyToCPU(pool);
            double err = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double g = core::ITensor::fp16_to_fp32(c.out->data()[i]);
                const double d = std::isfinite(g) ? std::fabs(g - ref[i]) : 1e30;
                err = std::max(err, d);
            }
            c.err = err / ref_max;
            // fp16 output of a K-long fp32/fp16 accumulation: ~1e-3 relative
            // to the row max is the honest bar; 2e-2 leaves room for fp16
            // partial sums and still catches a wrong column or group.
            c.wrong = c.err > 2e-2;
            seen[key] = cands.size();
            cands.push_back(std::move(c));
        }
        } // arm

        char head[256];
        std::snprintf(head, sizeof(head),
                      "%s  K=%d N=%d  (%.1f MB %s, %d weight cop%s, %zu routes)",
                      s.name.c_str(), s.K, s.N, wbytes / 1e6, fmt_name(args.fmt),
                      copies, copies == 1 ? "y" : "ies",
                      arm_cands[0].size());
        char key[128];
        std::snprintf(key, sizeof(key), "%s,%d,%d,%d,%s", fmt_name(args.fmt),
                      args.m, s.K, s.N, s.name.c_str());

        if (arm_cands.size() == 2) {
            // Pair by grid cell, not by index: a dedup on route_short() can
            // drop a cell from one arm (an archive that lacks a module takes a
            // different route, and two knob settings that differed under A may
            // collapse under B). Index pairing would then compare unrelated
            // configurations.
            std::map<std::string, Candidate *> in_b;
            for (auto &c : arm_cands[1]) {
                in_b.emplace(c.grid_id, &c);
            }
            std::vector<std::pair<const Candidate *, const Candidate *>> pairs;
            std::vector<Candidate *> ordered;
            for (auto &c : arm_cands[0]) {
                auto it = in_b.find(c.grid_id);
                if (it == in_b.end()) continue;
                pairs.push_back({&c, it->second});
                ordered.push_back(&c);
                ordered.push_back(it->second);
            }
            // Interleave A0,B0,A1,B1: measure()'s odd-round reversal flips the
            // whole list, so each couple stays adjacent (B0 before A0, never
            // separated).
            measure(ordered, args.rounds, args.target_ms, ins, queue, pool, dev);
            AbStat st;
            report_ab(head, key, pairs, csv, dev->getDeviceName(),
                      args.archives[0].c_str(), args.archives[1].c_str(), &st);
            ab_summary.push_back({s.name, st});
            continue;
        }

        std::vector<Candidate> &cands = arm_cands[0];
        measure(ptrs(cands), args.rounds, args.target_ms, ins, queue, pool, dev);
        const Candidate *autoc = cands.empty() ? nullptr : &cands[0];
        if (const Candidate *best = report(head, key, cands, wbytes, csv,
                                           dev->getDeviceName())) {
            summary.push_back({s.name, route_short(autoc->route),
                               route_short(best->route), best->knobs_desc,
                               median(autoc->samples_ms) * 1e3,
                               stat_of(best->samples_ms) * 1e3});
        }
    }

    if (!ab_summary.empty()) {
        std::printf("\n== A/B summary (B vs A, negative = B faster)\n");
        std::printf("  %-10s %-34s %8s %10s %7s\n", "shape", "route", "pairs",
                    "median", "mean|d|");
        for (const auto &r : ab_summary) {
            std::printf("  %-10s %-34s %8zu %+9.2f%% %6.2f%%%s\n",
                        r.shape.c_str(), r.st.route.c_str(), r.st.pairs,
                        r.st.delta, r.st.mean_abs,
                        std::fabs(r.st.delta) < r.st.mean_abs
                            ? "  <- inside the noise" : "");
        }
        if (csv) std::fclose(csv);
        return 0;
    }

    std::printf("\n== summary (%s, m=%d): * = selector, + = fastest correct\n",
                fmt_name(args.fmt), args.m);
    std::printf("  %-10s %-34s %9s   %-34s %9s %8s\n", "shape", "selector route",
                "us", "best route", "us", "gain");
    for (const auto &r : summary) {
        const double gain = (1 - r.best_us / r.auto_us) * 100;
        std::printf("  %-10s %-34s %9.1f   %-34s %9.1f %7.1f%%%s\n",
                    r.shape.c_str(), r.auto_route.c_str(), r.auto_us,
                    r.best_route.c_str(), r.best_us, gain,
                    gain > 5 ? "  <- retune" : "");
    }
    if (csv) std::fclose(csv);
    return 0;
}
