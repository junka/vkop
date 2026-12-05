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
    int rounds = 5;
    double target_ms = 40.0;
    double ws_mb = 64.0;
    std::string csv;
    int dev = 0;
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
        } else if (k == "--dev") {
            a.dev = std::atoi(val().c_str());
        } else {
            std::fprintf(stderr,
                         "usage: %s [matmul] [--weight fp16|int8|int4] [--m M] "
                         "[--shapes qwen3-2b|KxN,...] [--qs auto,4,8,...] "
                         "[--rounds R] [--target-ms T] [--ws-mb W] "
                         "[--csv FILE] [--dev N]\n"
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
                   std::shared_ptr<VulkanCommandPool> pool) {
    Weight w;
    uint32_t st = seed;
    const size_t elems = static_cast<size_t>(K) * N;
    if (deq) deq->assign(elems, 0.0f);
    if (fmt == WFmt::kFp16) {
        auto B = std::make_shared<core::Tensor<uint16_t>>(std::vector<int>{K, N});
        B->reserveOnCPU();
        for (size_t i = 0; i < elems; ++i) {
            const uint32_t r = lcg(st);
            // Normal values in +-[1, 2): random bits would be mostly NaN/denormal.
            const uint16_t h = static_cast<uint16_t>(0x3C00 | (r & 0x03FF) |
                                                     ((r >> 10 & 1) << 15));
            B->data()[i] = h;
            if (deq) (*deq)[i] = core::ITensor::fp16_to_fp32(h);
        }
        B->as_storage_buffer(dev);
        B->copyToGPU(pool);
        w.tensors = {B};
    } else if (fmt == WFmt::kInt8) {
        auto B = std::make_shared<core::Tensor<int8_t>>(std::vector<int>{K, N});
        B->reserveOnCPU();
        for (size_t i = 0; i < elems; ++i) {
            const int8_t v = static_cast<int8_t>(lcg(st) & 0xFF);
            B->data()[i] = v;
            if (deq) (*deq)[i] = v * kInt8Scale;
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
    int chain = 0;
    std::shared_ptr<VulkanCommandBuffer> cmd;
    std::unique_ptr<VulkanQueryPool> ts;
    std::vector<double> samples_ms;             // per-dispatch
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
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

using Inputs = std::vector<std::vector<std::shared_ptr<core::ITensor>>>;

// Size every candidate's chain from a warm estimate, then sample all of them
// round-robin (odd rounds reversed). Round -1 is discarded: whoever goes first
// otherwise pays the clock ramp the chain-length probes may have let decay.
void measure(std::vector<Candidate> &cands, int rounds, double target_ms,
             const Inputs &ins, const std::shared_ptr<VulkanQueue> &queue,
             const std::shared_ptr<VulkanCommandPool> &pool,
             const std::shared_ptr<VulkanDevice> &dev) {
    for (auto &c : cands) {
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
            auto &c = cands[(r & 1) ? cands.size() - 1 - i : i];
            const double ms = run_chain(c, queue, dev);
            if (ms > 0 && r >= 0) c.samples_ms.push_back(ms);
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
        if (!best || median(c.samples_ms) < median(best->samples_ms)) best = &c;
    }
    std::vector<const Candidate *> order;
    for (const auto &c : cands) order.push_back(&c);
    std::sort(order.begin(), order.end(), [](auto *x, auto *y) {
        return median(x->samples_ms) < median(y->samples_ms);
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
        // What one dispatch must read: the whole K/V history plus the fresh rows.
        const double bytes = 2.0 * Hkv * kv_len * D * 2;
        const int copies = std::clamp(
            static_cast<int>(std::ceil(args.ws_mb * 1e6 / bytes)), 1, 28);
        Inputs ins;
        std::vector<std::shared_ptr<core::Tensor<uint16_t>>> ys, ps;
        std::vector<float> hq, hk, hv, hc; // copy 0's host values
        for (int i = 0; i < copies; ++i) {
            std::vector<float> q, k, v, c;
            const uint32_t seed = 0x51u + 7919u * i;
            auto Q = rand_f16({1, H, S, D}, 2.0f, seed, q);
            auto K = rand_f16({1, Hkv, S, D}, 2.0f, seed + 1, k);
            auto V = rand_f16({1, Hkv, S, D}, 1.0f, seed + 2, v);
            // Cache: K rows amp 2, V rows amp 1, uploaded at full capacity
            // (kv_len rows per head), then narrowed to the `past` rows the
            // op treats as history. The buffer keeps the kv_len pitch.
            auto C = rand_f16({1, 2, Hkv, kv_len, D}, 2.0f, seed + 3, c);
            const size_t half = static_cast<size_t>(Hkv) * kv_len * D;
            for (size_t j = half; j < 2 * half; ++j) {
                c[j] = core::ITensor::fp16_to_fp32(
                    core::ITensor::fp32_to_fp16(c[j] * 0.5f));
                C->data()[j] = core::ITensor::fp32_to_fp16(c[j]);
            }
            for (auto t : {Q, K, V}) {
                t->as_storage_buffer(dev);
                t->copyToGPU(pool);
            }
            C->preallocate_buffer(dev, 2 * half);
            C->copyToGPU(pool);
            C->resize(std::vector<int>{1, 2, Hkv, past, D});
            C->toGPU();
            auto P = std::make_shared<core::Tensor<uint16_t>>(
                std::vector<int>{1, 2, Hkv, kv_len, D});
            P->alias_gpu_buffer(*C);
            auto Y = std::make_shared<core::Tensor<uint16_t>>(
                std::vector<int>{1, H, S, D});
            Y->as_storage_buffer(dev);
            ins.push_back({Q, K, V, C});
            ys.push_back(Y);
            ps.push_back(P);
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
            {"has_cache", "1"}};
        std::vector<Candidate> cands;
        std::map<std::string, size_t> seen;
        for (int fl : {-1, 0, 1})          // -1 = op default
        for (int sp : {-1, 0, 1})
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
        measure(cands, args.rounds, args.target_ms, ins, queue, pool, dev);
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
                               median(best->samples_ms) * 1e3});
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
    Logger::getInstance().setLevel(LOG_ERROR);
    vkop::dev::seed_shader_archive_from_build_tree();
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
    std::printf("GPU: %s  profile: %s  weight: %s  m=%d\n",
                dev->getDeviceName().c_str(),
                core::device_profile_for(dev->device_traits()).name.c_str(),
                fmt_name(args.fmt), args.m);

    FILE *csv = args.csv.empty() ? nullptr : std::fopen(args.csv.c_str(), "w");
    if (csv) {
        std::fprintf(csv, "device,weight,m,k,n,shape,candidate,route,us,gbs,"
                          "spread_pct,err,wrong,is_auto,is_best\n");
    }
    struct Summary {
        std::string shape, auto_route, best_route, best_knobs;
        double auto_us, best_us;
    };
    std::vector<Summary> summary;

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

        std::vector<float> deq0;
        std::vector<Weight> weights;
        std::vector<std::vector<std::shared_ptr<core::ITensor>>> ins;
        for (int i = 0; i < copies; ++i) {
            weights.push_back(make_weight(args.fmt, s.K, s.N, 0x1234u + 977u * i,
                                          i == 0 ? &deq0 : nullptr, dev, pool));
            std::vector<std::shared_ptr<core::ITensor>> in = {A};
            in.insert(in.end(), weights.back().tensors.begin(),
                      weights.back().tensors.end());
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
        std::vector<Candidate> cands;
        std::map<std::string, size_t> seen;
        const std::vector<int> wides = {0, -1, 1};
        const std::vector<int> ks512s = {0, 1};
        const std::vector<int> notile = args.m > 1 ? std::vector<int>{0, 1}
                                                   : std::vector<int>{0};
        for (int nt : notile)
        for (int wf : wides)
        for (int k5 : ks512s)
        for (int q : args.qs) {
            auto kn = std::make_unique<core::MatmulKnobs>(env_knobs);
            std::string desc;
            if (q) { kn->ksplit_q = q; desc += " q=" + std::to_string(q); }
            if (wf) { kn->wide_force = wf; desc += wf > 0 ? " wide=on" : " wide=off"; }
            if (k5) { kn->ksplit512_enabled = true; desc += " ks512"; }
            if (nt) { kn->tile_disabled = true; desc += " no_tile"; }
            if (desc.empty()) desc = " auto";
            Candidate c;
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
                op->set_runtime_device(dev, pool);
                c.ops.push_back(std::move(op));
            }
            core::set_matmul_knobs_override(nullptr);
            // Probe: one dispatch on copy 0 -> route + correctness.
            record_chain(c, 1, ins, pool, dev);
            run_chain(c, queue, dev);
            c.route = c.ops[0]->route_info();
            c.tag = route_tag_of(c.route);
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

        measure(cands, args.rounds, args.target_ms, ins, queue, pool, dev);
        char head[256];
        std::snprintf(head, sizeof(head),
                      "%s  K=%d N=%d  (%.1f MB %s, %d weight cop%s, %zu routes)",
                      s.name.c_str(), s.K, s.N, wbytes / 1e6, fmt_name(args.fmt),
                      copies, copies == 1 ? "y" : "ies", cands.size());
        char key[128];
        std::snprintf(key, sizeof(key), "%s,%d,%d,%d,%s", fmt_name(args.fmt),
                      args.m, s.K, s.N, s.name.c_str());
        const Candidate *autoc = cands.empty() ? nullptr : &cands[0];
        if (const Candidate *best = report(head, key, cands, wbytes, csv,
                                           dev->getDeviceName())) {
            summary.push_back({s.name, route_short(autoc->route),
                               route_short(best->route), best->knobs_desc,
                               median(autoc->samples_ms) * 1e3,
                               median(best->samples_ms) * 1e3});
        }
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
