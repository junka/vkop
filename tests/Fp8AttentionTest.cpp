// Copyright 2026 @junka
// The fp8 (E4M3) activation domain for Attention -- the attention half of the
// fp8a8 route.
//
// What this pins, and why each half is here:
//
//   * ROUTE: Q/K/V all E4M3 selects the fp8 cooperative-matrix flash module
//     (buffer_attention_flash_fp8_coop[_bf16]) on a device that reports the fp8
//     MMA, and the route tag names it. On a device without the extension the op
//     must REFUSE rather than dispatch an fp16 kernel onto byte operands, which
//     would read every element at the wrong width.
//   * DTYPE CONTRACT: the additive mask keeps the activation dtype (fp16, or
//     bf16) beside E4M3 Q/K/V. That is the one pairing ops/Attention.hpp admits
//     on purpose; every other mix still throws.
//   * NUMBERS: against an fp64 reference built from the DECODED bytes, so the
//     tolerance measures the kernel, not the quantization its inputs already
//     carry. The E4M3 OPERAND cost is measured separately (see the python
//     simulation in docs; it is 5-12% max relative, cosine >= 0.9988).
//
// The shape cases cover what changes the kernel's arithmetic: a single KV tile
// vs several, the accumulator's segment flush at ATTN_O_SEG (kv > 8 tiles), a
// causal tail, GQA (Hkv < H) and a mask.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/CudaBridge.hpp"
#include "core/DType.hpp"
#include "ops/OperatorFactory.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

namespace fp8_attn_ns {

using vkop::core::ElemKind;
using vkop::core::ITensor;
using vkop::core::Tensor;
using vkop::ops::OpType;
using Attrs = std::unordered_map<std::string, std::string>;

struct Fp8Env {
    std::shared_ptr<vkop::VulkanDevice> dev;
    std::shared_ptr<vkop::VulkanCommandPool> cmdpool;
    Fp8Env() {
        if (!vkop::tests::TestEnv::is_initialized())
            vkop::tests::TestEnv::initialize();
        dev = vkop::tests::TestEnv::get_device();
        cmdpool = vkop::tests::TestEnv::get_command_pool();
    }
};

size_t f8numel(const std::vector<int> &shape) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    return n;
}

// ---- E4M3 encode / decode, independent of the shader's own code -------------
// Round to the nearest representable E4M3 magnitude (3 mantissa bits, saturating
// at 448), which is what a QuantizeLinear with a per-tensor scale produces.
unsigned char f8_e4m3_encode(float x) {
    const int sign = (x < 0.0F || (x == 0.0F && std::signbit(x))) ? 0x80 : 0;
    float a = std::fabs(x);
    if (a == 0.0F) return static_cast<unsigned char>(sign);
    if (a >= 448.0F) return static_cast<unsigned char>(sign | 0x7E);
    int e = static_cast<int>(std::floor(std::log2(a)));
    e = std::max(-6, std::min(8, e));
    double step = std::ldexp(1.0, e - 3 > -6 ? e - 3 : -9);
    double q = std::round(double(a) / step) * step;
    if (q >= 448.0) return static_cast<unsigned char>(sign | 0x7E);
    int ef, mant;
    if (q < std::ldexp(1.0, -6)) {
        ef = 0;
        mant = static_cast<int>(std::round(q / std::ldexp(1.0, -9)));
        if (mant > 7) { ef = 1; mant = 0; }
    } else {
        ef = e + 7;
        mant = static_cast<int>(std::round((q / std::ldexp(1.0, e) - 1.0) * 8.0));
        if (mant > 7) { ef++; mant = 0; }
    }
    return static_cast<unsigned char>(sign | ((ef & 0xf) << 3) | (mant & 7));
}

double f8_e4m3_decode(unsigned char c) {
    const int e = (c >> 3) & 0xf, m = c & 7;
    double v = e == 0 ? std::ldexp(double(m) / 8.0, -6)
                      : std::ldexp(1.0 + m / 8.0, e - 7);
    return (c & 0x80) ? -v : v;
}

std::vector<float> f8values(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = static_cast<float>(s >> 8) / 16777216.0F * 2.0F - 1.0F;
    }
    return v;
}

// An fp8 (E4M3) input tensor: int8_t storage, elem_kind pinned. `scale` is the
// per-tensor dequant factor the converter would have folded into the node.
struct F8Tensor {
    std::shared_ptr<Tensor<int8_t>> t;
    std::vector<double> decoded; // value of each element after * scale
};

F8Tensor fp8_in(Fp8Env &e, const std::vector<int> &shape,
          const std::vector<float> &vals, float scale) {
    F8Tensor r;
    r.t = std::make_shared<Tensor<int8_t>>(shape);
    r.t->set_elem_kind(ElemKind::kFloat8E4M3FN);
    std::vector<int8_t> bytes(vals.size());
    r.decoded.resize(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        const unsigned char c = f8_e4m3_encode(vals[i] / scale);
        bytes[i] = static_cast<int8_t>(c);
        r.decoded[i] = f8_e4m3_decode(c) * double(scale);
    }
    r.t->fillToCPU(bytes);
    r.t->as_storage_buffer(e.dev);
    r.t->copyToGPU(e.cmdpool);
    return r;
}

std::shared_ptr<Tensor<uint16_t>> f8_fp16_in(Fp8Env &e, const std::vector<int> &shape,
                                          const std::vector<float> &vals) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->set_elem_kind(ElemKind::kFloat16);
    std::vector<uint16_t> bits(vals.size());
    for (size_t i = 0; i < vals.size(); ++i)
        bits[i] = ITensor::fp32_to_fp16(vals[i]);
    t->fillToCPU(bits);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::shared_ptr<Tensor<uint16_t>> f8_fp16_out(Fp8Env &e, const std::vector<int> &shape) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->set_elem_kind(ElemKind::kFloat16);
    t->as_storage_buffer(e.dev);
    t->toGPU();
    return t;
}

std::unique_ptr<vkop::ops::Operator> f8_make_op(Fp8Env &e, int fp16, const Attrs &attrs) {
    const int tc = e.dev->is_support_nv_tensor_core()      ? 2
                   : e.dev->is_support_cooperate_matrix() ? 1
                                                          : 0;
    auto op = vkop::ops::create_from_type(OpType::ATTENTION, fp16, tc,
                                         /*backend_buffer=*/true);
    op->set_runtime_device(e.dev, e.cmdpool);
    if (!attrs.empty()) op->setAttribute(attrs);
    return op;
}

void f8_submit(Fp8Env &e, vkop::ops::Operator *op) {
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(e.dev->getComputeQueue(), info);
    cmd->wait();
    e.dev->wait_all_done();
}

// The device gate, written the way ops/Attention.hpp's flash_fp8_device_ok
// spells it, so a skip here is the same condition the op sees.
bool fp8attn_supported(Fp8Env &e) {
    if (!e.dev->is_support_cooperate_matrix()) return false;
    const auto &sc = e.dev->shader_caps();
    return sc.shader_float8_coopmat.enabled &&
           e.dev->device_traits().shader_float8_coopmat &&
           sc.vulkan_memory_model.enabled &&
           e.dev->device_traits().subgroup_size == 32 &&
           e.dev->supports_coopmat_fp8_e4m3_tile(16, 16, 32);
}

// fp64 reference over the DECODED operands: exactly what the kernel computes,
// so the tolerance below measures the kernel rather than the input rounding.
std::vector<double> f8_attn_ref(const F8Tensor &q, const F8Tensor &k, const F8Tensor &v,
                             const std::vector<float> *mask, int H, int Hkv,
                             int S, int kv, int D, float scale, bool causal) {
    const int rep = H / Hkv;
    std::vector<double> y(size_t(H) * S * D, 0.0);
    for (int h = 0; h < H; ++h) {
        const int hkv = h / rep;
        for (int i = 0; i < S; ++i) {
            // A causal miss must be -inf, NOT left at the 0.0 the vector was
            // initialised with: 0 beats every real (negative) score, so a
            // skipped column wins the softmax instead of being excluded. The
            // 16-tile causal case is the one that exposes it -- a two-tile
            // shape masks too few columns for the error to clear the
            // tolerance. Same defect the int8 suite's reference had.
            std::vector<double> p(kv, -std::numeric_limits<double>::infinity());
            double mx = -1e300;
            for (int j = 0; j < kv; ++j) {
                if (causal && j > (kv - S) + i) continue;
                double acc = 0.0;
                for (int d = 0; d < D; ++d) {
                    acc += q.decoded[(size_t(h) * S + i) * D + d] *
                           k.decoded[(size_t(hkv) * kv + j) * D + d];
                }
                double s = acc * scale;
                if (mask) s += (*mask)[(size_t(i)) * kv + j];
                p[j] = s;
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (int j = 0; j < kv; ++j) {
                p[j] = (mx <= -1e299 || !std::isfinite(p[j]))
                           ? 0.0
                           : std::exp(p[j] - mx);
                sum += p[j];
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j < kv; ++j) {
                    acc += p[j] * v.decoded[(size_t(hkv) * kv + j) * D + d];
                }
                y[(size_t(h) * S + i) * D + d] = sum > 0.0 ? acc / sum : 0.0;
            }
        }
    }
    return y;
}

// Kernel on this device (declared at file scope so the tests can skip).
struct F8Case {
    int H, Hkv, S, kv, D;
    bool causal, mask;
    const char *why;
};

} // namespace fp8_attn_ns

// No `using namespace fp8_attn_ns` here: tests/CMakeLists.txt may compile several
// test sources into ONE translation unit, and a file-scope using-directive in
// this file then makes every other test's `Env` / `numel` ambiguous (measured).
// The tests below spell the qualification out.

TEST(Fp8Attention, RouteAndNumbers) {
    using namespace fp8_attn_ns;
    Fp8Env e;
    if (!fp8attn_supported(e)) {
        GTEST_SKIP() << "device does not report the fp8 E4M3 16x16x32 "
                        "cooperative matrix (VK_EXT_shader_float8)";
    }
    const F8Case cases[] = {
        {8, 8, 64, 64, 64, false, false, "one KV tile"},
        {8, 8, 128, 128, 128, false, false, "four tiles, D ceiling"},
        {8, 8, 128, 512, 128, true, false, "causal, past ATTN_O_SEG"},
        {8, 2, 128, 256, 128, false, false, "GQA"},
        {8, 8, 128, 128, 128, false, true, "additive mask"},
        {4, 4, 96, 128, 64, false, false, "S not a multiple of BR"},
    };
    for (const F8Case &c : cases) {
        const float q_scale = 0.02F, k_scale = 0.02F, v_scale = 0.05F;
        const float scale = 1.0F / std::sqrt(float(c.D));
        const auto qv = f8values(f8numel({1, c.H, c.S, c.D}), 11);
        const auto kvv = f8values(f8numel({1, c.Hkv, c.kv, c.D}), 12);
        const auto vv = f8values(f8numel({1, c.Hkv, c.kv, c.D}), 13);
        F8Tensor q = fp8_in(e, {1, c.H, c.S, c.D}, qv, q_scale);
        F8Tensor k = fp8_in(e, {1, c.Hkv, c.kv, c.D}, kvv, k_scale);
        F8Tensor v = fp8_in(e, {1, c.Hkv, c.kv, c.D}, vv, v_scale);

        std::vector<float> mask;
        std::shared_ptr<Tensor<uint16_t>> mt;
        if (c.mask) {
            mask.assign(f8numel({1, c.S, c.kv}), 0.0F);
            for (int s = 0; s < c.S; ++s) {
                for (int j = 0; j < c.kv; ++j) {
                    if (s < c.S / 2 && j >= c.kv - 8) {
                        mask[size_t(s) * c.kv + j] = -65504.0F;
                    }
                }
            }
            mt = f8_fp16_in(e, {1, c.S, c.kv}, mask);
        }

        auto y = f8_fp16_out(e, {1, c.H, c.S, c.D});
        char ss[32];
        std::snprintf(ss, sizeof(ss), "%.9g", scale);
        char qs[32], ks[32], vs[32];
        std::snprintf(qs, sizeof(qs), "%.9g", q_scale);
        std::snprintf(ks, sizeof(ks), "%.9g", k_scale);
        std::snprintf(vs, sizeof(vs), "%.9g", v_scale);
        Attrs attrs{{"scale", ss},
                    {"num_heads", std::to_string(c.H)},
                    {"num_kv_heads", std::to_string(c.Hkv)},
                    {"q_scale", qs},
                    {"k_scale", ks},
                    {"v_scale", vs},
                    {"causal", c.causal ? "1" : "0"}};
        auto op = f8_make_op(e, 1, attrs);
        std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v.t};
        if (c.mask) ins.push_back(mt);
        op->onExecute(ins, {y}, 0);
        f8_submit(e, op.get());

        // The route must name the fp8 module, not a fallback.
        EXPECT_EQ(op->route_tag(), std::string("flash_fp8_coop"))
            << "shape: " << c.why;

        y->copyToCPU(e.cmdpool);
        std::vector<float> got(y->num_elements());
        for (size_t i = 0; i < got.size(); ++i)
            got[i] = ITensor::fp16_to_fp32((*y)[i]);
        const auto ref =
            f8_attn_ref(q, k, v, c.mask ? &mask : nullptr, c.H, c.Hkv, c.S, c.kv,
                     c.D, scale, c.causal);

        double worst = 0.0, peak = 0.0;
        int bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            peak = std::max(peak, std::fabs(ref[i]));
            const double d = std::fabs(double(got[i]) - ref[i]);
            if (std::isfinite(d)) worst = std::max(worst, d);
            // 12% of the reference's peak. The kernel works from the SAME bytes
            // as the reference, so what is left is fp8 P quantization (4
            // significant bits: up to 2^-4 = 6.25% on one probability, diluted
            // by the row sum) plus the fp16 output rounding. Measured 0.6-11%
            // on b3 across these shapes.
            if (!(d <= 0.12 * std::max(1e-3, peak))) ++bad;
        }
        EXPECT_EQ(bad, 0) << "shape: " << c.why << "  worst=" << worst
                          << "  peak=" << peak;
    }
}

// The dtype contract: E4M3 Q/K/V takes the fp8 module, and the op REFUSES a
// K/V at another width rather than binding a null buffer.
TEST(Fp8Attention, OperandDtypesAreEnforced) {
    using namespace fp8_attn_ns;
    Fp8Env e;
    if (!fp8attn_supported(e)) {
        GTEST_SKIP() << "no fp8 E4M3 cooperative matrix on this device";
    }
    const int H = 2, S = 64, kv = 64, D = 64;
    F8Tensor q = fp8_in(e, {1, H, S, D}, f8values(f8numel({1, H, S, D}), 21), 0.02F);
    F8Tensor k = fp8_in(e, {1, H, kv, D}, f8values(f8numel({1, H, kv, D}), 22), 0.02F);
    auto v16 = f8_fp16_in(e, {1, H, kv, D}, f8values(f8numel({1, H, kv, D}), 23));
    auto y = f8_fp16_out(e, {1, H, S, D});
    Attrs attrs{{"scale", "0.125"},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)}};
    auto op = f8_make_op(e, 1, attrs);
    std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v16};
    // A K/V at another width would bind a null buffer; the op must say so.
    try {
        op->onExecute(ins, {y}, 0);
        ADD_FAILURE() << "an fp8 Q with an fp16 V was accepted";
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find("must have Q's element type"),
                  std::string::npos)
            << "message was: " << err.what();
    }
}

// An fp8 Q/K/V with NO fp8 module available must throw, never fall back to a
// kernel that would read the bytes at the wrong width.
TEST(Fp8Attention, NoModuleIsARefusal) {
    using namespace fp8_attn_ns;
    Fp8Env e;
    if (!fp8attn_supported(e)) {
        GTEST_SKIP() << "no fp8 E4M3 cooperative matrix on this device";
    }
    // Pin the route off: the operands are still E4M3, so no kernel can serve
    // them and the op has to say which build is missing.
    setenv("VKOP_ATTN_FP8_COOP", "0", 1);
    const int H = 2, S = 64, kv = 64, D = 64;
    F8Tensor q = fp8_in(e, {1, H, S, D}, f8values(f8numel({1, H, S, D}), 31), 0.02F);
    F8Tensor k = fp8_in(e, {1, H, kv, D}, f8values(f8numel({1, H, kv, D}), 32), 0.02F);
    F8Tensor v = fp8_in(e, {1, H, kv, D}, f8values(f8numel({1, H, kv, D}), 33), 0.02F);
    auto y = f8_fp16_out(e, {1, H, S, D});
    Attrs attrs{{"scale", "0.125"},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)}};
    auto op = f8_make_op(e, 1, attrs);
    std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v.t};
    try {
        op->onExecute(ins, {y}, 0);
        ADD_FAILURE() << "an fp8 Q/K/V ran without the fp8 module";
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find("fp8"), std::string::npos)
            << "message was: " << err.what();
    }
    unsetenv("VKOP_ATTN_FP8_COOP");
}

// A byte operand set with a KV cache must be REFUSED (the same shared check
// the int8 suite pins from its side). The byte dispatch binds dummy buffers for
// both cache slots, so without it an fp8 Q/K/V beside a cache would compute
// against the K/V inputs and never touch the cache. Needs no fp8 MMA: the
// refusal is checked before the route is planned.
TEST(Fp8Attention, ACacheBesideByteOperandsIsRefused) {
    using namespace fp8_attn_ns;
    Fp8Env e; // initializes the device; no fp8 tile is required
    const int H = 2, S = 32, kv = 32, D = 64;
    F8Tensor q = fp8_in(e, {1, H, S, D}, f8values(f8numel({1, H, S, D}), 41), 0.02F);
    F8Tensor k = fp8_in(e, {1, H, kv, D}, f8values(f8numel({1, H, kv, D}), 42), 0.02F);
    F8Tensor v = fp8_in(e, {1, H, kv, D}, f8values(f8numel({1, H, kv, D}), 43), 0.02F);
    auto mk = [&] {
        auto t = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{1, 2, H, kv, D});
        t->as_storage_buffer(e.dev);
        t->toGPU();
        return t;
    };
    auto past = mk(), pres = mk();
    auto y = f8_fp16_out(e, {1, H, S, D});
    Attrs attrs{{"scale", "0.125"},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)},
                {"has_cache", "1"},
                {"cache_scale", "0.02"}};
    auto op = f8_make_op(e, 1, attrs);
    std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v.t, past};
    try {
        op->onExecute(ins, {y, pres}, 0);
        ADD_FAILURE() << "an fp8 Q/K/V was accepted beside a KV cache";
    } catch (const std::runtime_error &err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("cannot be combined with a KV cache"),
                  std::string::npos)
            << "message was: " << msg;
        EXPECT_NE(msg.find("fp8"), std::string::npos)
            << "message was: " << msg;
    }
}

// Decode (S == 1) over E4M3 Q/K/V operands: when the device has
// VK_NV_cuda_kernel_launch and this build embedded the fp8 decode-attention
// entry, the CUDA kernel serves the one-row decode shape (D == 128, GQA group
// matching the compiled ATTN_REP) and the route tag names it. Every other
// shape keeps the fp8 cooperative-matrix module.
TEST(Fp8Attention, DecodeTakesCudaWhenAvailable) {
    using namespace fp8_attn_ns;
    Fp8Env e;
    const int H = 16, Hkv = 8, D = 128;
    const bool cuda_ok = vkop::cuda::attn_decode_fp8_available(e.dev.get()) &&
                         vkop::cuda::attn_decode_eligible(e.dev.get(), H, Hkv,
                                                          1, D);
    if (!cuda_ok && !fp8attn_supported(e)) {
        GTEST_SKIP() << "neither the fp8 CUDA decode entry nor the fp8 "
                        "cooperative matrix is available on this device";
    }
    const float q_scale = 0.02F, k_scale = 0.02F, v_scale = 0.05F;
    const float scale = 1.0F / std::sqrt(float(D));
    F8Tensor q = fp8_in(e, {1, H, 1, D}, f8values(f8numel({1, H, 1, D}), 51),
                        q_scale);
    F8Tensor k = fp8_in(e, {1, Hkv, 1, D}, f8values(f8numel({1, Hkv, 1, D}), 52),
                        k_scale);
    F8Tensor v = fp8_in(e, {1, Hkv, 1, D}, f8values(f8numel({1, Hkv, 1, D}), 53),
                        v_scale);
    auto y = f8_fp16_out(e, {1, H, 1, D});
    char ss[32], qs[32], ks[32], vs[32];
    std::snprintf(ss, sizeof(ss), "%.9g", scale);
    std::snprintf(qs, sizeof(qs), "%.9g", q_scale);
    std::snprintf(ks, sizeof(ks), "%.9g", k_scale);
    std::snprintf(vs, sizeof(vs), "%.9g", v_scale);
    Attrs attrs{{"scale", ss},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(Hkv)},
                {"q_scale", qs},
                {"k_scale", ks},
                {"v_scale", vs}};
    auto op = f8_make_op(e, 1, attrs);
    op->onExecute({q.t, k.t, v.t}, {y}, 0);
    f8_submit(e, op.get());
    EXPECT_EQ(op->route_tag(), cuda_ok ? "cuda_decode_fp8" : "flash_fp8_coop");

    y->copyToCPU(e.cmdpool);
    const auto ref = f8_attn_ref(q, k, v, nullptr, H, Hkv, 1, 1, D, scale, false);
    double worst = 0.0;
    for (int i = 0; i < y->num_elements(); ++i) {
        const float got = ITensor::fp16_to_fp32((*y)[i]);
        worst = std::max(worst, std::fabs(double(got) - ref[i]));
    }
    // One KV row: softmax is 1, so the reference is the decoded V element * v_scale
    // and the only error left is fp16 output rounding.
    EXPECT_LT(worst, cuda_ok ? 2e-3 : 0.05) << "worst=" << worst;
}
