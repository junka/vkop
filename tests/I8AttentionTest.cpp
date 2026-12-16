// Copyright 2026 @junka
// The int8 (SINT8) activation domain for Attention -- the attention half of the
// w8a8 route.
//
// The sibling of Fp8AttentionTest.cpp. Where that one measures a floating-point
// operand grid, this one measures an INTEGER one, and the two design questions
// it can actually fail on are:
//
//   * ROUTE: Q/K/V all SINT8 selects the int8 cooperative-matrix flash module
//     (buffer_attention_flash_i8_coop[_bf16]) on a device that lists the
//     16x16x32 SINT8 tile, and the route tag says so. The gate is the TILE, not
//     the module's OpCapability set -- glslang stamps
//     Float8CooperativeMatrixEXT into every 8-bit cooperative-matrix module,
//     including a pure-int8 one, so scanning the SPIR-V cannot tell the two
//     apart (measured; see flash_i8_device_ok in ops/Attention.hpp). On a device
//     without the tile the op must REFUSE rather than dispatch a kernel that
//     would read the bytes at the wrong width.
//   * NUMBERS: against an fp64 reference built from the DECODED int8 values, so
//     the tolerance measures the kernel and not the quantization its inputs
//     already carry. What the kernel adds is P quantization, and it is the whole
//     reason this route exists: a per-tile absmax on a 1/127 grid over [0,1]
//     holds ~1.5-1.9% max relative error at every KV length tested, against the
//     fp8 kernel's 4.6-14% at the same shapes. The tolerance below is the
//     simulated figure plus room for the fp16 output rounding.
//
// The shape cases cover what changes the kernel's arithmetic: a single KV tile
// vs several (the per-tile P rescale is the interesting part), a causal tail, a
// DHT case at the D ceiling, GQA, and an additive mask. Because this kernel
// flushes the int32 accumulator EVERY tile -- its scale is per-tile -- the
// KV length is the axis under test rather than ATTN_O_SEG, which this route
// does not have.
//
// This suite SKIPS on any device without a 16x16x32 SINT8 cooperative matrix,
// which includes the ARL dev box (8x8x32 only). It is meant for b3 / Ada.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/DType.hpp"
#include "ops/OperatorFactory.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

namespace i8_attn_ns {

using vkop::core::ElemKind;
using vkop::core::ITensor;
using vkop::core::Tensor;
using vkop::ops::OpType;
using Attrs = std::unordered_map<std::string, std::string>;

struct I8Env {
    std::shared_ptr<vkop::VulkanDevice> dev;
    std::shared_ptr<vkop::VulkanCommandPool> cmdpool;
    I8Env() {
        if (!vkop::tests::TestEnv::is_initialized())
            vkop::tests::TestEnv::initialize();
        dev = vkop::tests::TestEnv::get_device();
        cmdpool = vkop::tests::TestEnv::get_command_pool();
    }
};

size_t i8numel(const std::vector<int> &shape) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    return n;
}

// The tile this device lists, written the way ops/Attention.hpp's
// flash_i8_tile() spells it, so a skip here is the same condition the op sees.
// 0 means the route is unavailable; 16 (Ada) and 8 (ARL) are both supported.
int i8attn_tile(I8Env &e) {
    if (!e.dev->is_support_cooperate_matrix()) return 0;
    const auto &sc = e.dev->shader_caps();
    if (!(sc.shader_int8.enabled && sc.vulkan_memory_model.enabled) ||
        e.dev->device_traits().subgroup_size != 32) {
        return 0;
    }
    if (e.dev->supports_coopmat_sint8_tile(16, 16, 32)) return 16;
    if (e.dev->supports_coopmat_sint8_tile(8, 8, 32)) return 8;
    return 0;
}

// Uniform [-1, 1), same generator as the fp8 suite so the two are comparable.
std::vector<float> i8values(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = static_cast<float>(s >> 8) / 16777216.0F * 2.0F - 1.0F;
    }
    return v;
}

// One int8 operand: signed bytes with a per-tensor dequant factor, exactly the
// Q/DQ pair the converter folds. `decoded` is the value the kernel's MMA sees
// (byte * scale), which is what the reference must use.
struct I8Tensor {
    std::shared_ptr<Tensor<int8_t>> t;
    std::vector<double> decoded;
};

I8Tensor i8_in(I8Env &e, const std::vector<int> &shape,
               const std::vector<float> &vals, float scale) {
    I8Tensor r;
    r.t = std::make_shared<Tensor<int8_t>>(shape);
    // kInt8, NOT kFloat8E4M3FN: the op branches on elem_kind, and the whole
    // point of the test is that an int8 container means signed integers here.
    r.t->set_elem_kind(ElemKind::kInt8);
    std::vector<int8_t> bytes(vals.size());
    r.decoded.resize(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        // Symmetric round-to-nearest, clamped to the signed range -- what a
        // QuantizeLinear with zero_point 0 emits.
        const double q = std::max(-127.0, std::min(127.0,
                                  std::round(double(vals[i]) / scale)));
        bytes[i] = static_cast<int8_t>(q);
        r.decoded[i] = q * double(scale);
    }
    r.t->fillToCPU(bytes);
    r.t->as_storage_buffer(e.dev);
    r.t->copyToGPU(e.cmdpool);
    return r;
}

std::shared_ptr<Tensor<uint16_t>> i8_fp16_in(I8Env &e, const std::vector<int> &shape,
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

std::shared_ptr<Tensor<uint16_t>> i8_fp16_out(I8Env &e, const std::vector<int> &shape) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->set_elem_kind(ElemKind::kFloat16);
    // Poison with a known pattern: if the kernel writes nothing the readback is
    // this value, not uninitialised device memory (which reads back as NaN and
    // hides "never dispatched" behind "arithmetic is NaN").
    std::vector<uint16_t> seed(i8numel(shape),
                               ITensor::fp32_to_fp16(123.0F));
    t->fillToCPU(seed);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

// A bf16 output placeholder. Only the refusal path binds one today (see
// Bf16ActivationIsRefused); it is still poisoned, so if the bf16 domain ever
// opens for this op a kernel that writes nothing shows up as +inf rather than
// uninitialised memory.
std::shared_ptr<Tensor<uint16_t>> i8_bf16_out(I8Env &e,
                                              const std::vector<int> &shape) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->set_elem_kind(ElemKind::kBFloat16);
    std::vector<uint16_t> seed(i8numel(shape), 0x7F80); // +inf in bf16
    t->fillToCPU(seed);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::unique_ptr<vkop::ops::Operator> i8_make_op(I8Env &e, int fp16, const Attrs &attrs) {
    const int tc = e.dev->is_support_nv_tensor_core()      ? 2
                   : e.dev->is_support_cooperate_matrix() ? 1
                                                          : 0;
    auto op = vkop::ops::create_from_type(OpType::ATTENTION, fp16, tc,
                                          /*backend_buffer=*/true);
    op->set_runtime_device(e.dev, e.cmdpool);
    if (!attrs.empty()) op->setAttribute(attrs);
    return op;
}

void i8_submit(I8Env &e, vkop::ops::Operator *op) {
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(e.dev->getComputeQueue(), info);
    cmd->wait();
    e.dev->wait_all_done();
}

// fp64 reference over the DECODED operands: the softmax and the P.V product are
// exact here, so whatever is left between this and the kernel is the kernel's
// own P quantization. Same structure as the fp8 suite's reference.
std::vector<double> i8_attn_ref(const I8Tensor &q, const I8Tensor &k,
                                const I8Tensor &v, const std::vector<float> *mask,
                                int H, int Hkv, int S, int kv, int D, float scale,
                                bool causal) {
    const int rep = H / Hkv;
    std::vector<double> y(size_t(H) * S * D, 0.0);
    for (int h = 0; h < H; ++h) {
        const int hkv = h / rep;
        for (int i = 0; i < S; ++i) {
            // A causal miss must be -inf, NOT left at the 0.0 the vector was
            // initialised with: 0 is larger than every real (negative) score,
            // so a skipped column would win the softmax and take ~24% of the
            // row. (Measured: that bug alone turns a correct kernel into a
            // 0.996 relative error on the causal 16-tile case.)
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
                if (mask) s += (*mask)[size_t(i) * kv + j];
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

struct I8Case {
    int H, Hkv, S, kv, D;
    bool causal, mask;
    const char *why;
};

} // namespace i8_attn_ns

// No `using namespace` here, for the same reason Fp8AttentionTest.cpp spells it
// out: tests/CMakeLists.txt may merge several sources into ONE TU.

TEST(I8Attention, RouteAndNumbers) {
    using namespace i8_attn_ns;
    I8Env e;
    // Both tiles the kernel is built for are numerically verified here: this
    // suite passes on ARL (8x8x32) and on Ada (16x16x32) from the one source.
    // The cases below are chosen to make the tile-dependent parts fail loudly
    // rather than pass by luck -- in particular the causal 16-tile shape, which
    // is the only one that opens with fully-masked KV tiles.
    if (i8attn_tile(e) == 0) {
        GTEST_SKIP() << "device lists no SINT8 cooperative matrix";
    }
    const I8Case cases[] = {
        {8, 8, 64, 64, 64, false, false, "one KV tile"},
        {8, 8, 64, 128, 128, false, false, "four tiles, D ceiling"},
        // The per-tile P rescale is the thing under test: this is the shape
        // where a constant int8 grid starts to bias (simulated 21.6% at eight
        // tiles vs 1.7% per-tile).
        {8, 8, 128, 512, 128, true, false, "causal, sixteen tiles"},
        {8, 2, 128, 256, 128, false, false, "GQA"},
        {8, 8, 128, 128, 128, false, true, "additive mask"},
        {4, 4, 96, 128, 64, false, false, "S not a multiple of BR"},
    };
    for (const I8Case &c : cases) {
        const float q_scale = 0.02F, k_scale = 0.02F, v_scale = 0.05F;
        const float scale = 1.0F / std::sqrt(float(c.D));
        const auto qv = i8values(i8numel({1, c.H, c.S, c.D}), 11);
        const auto kvv = i8values(i8numel({1, c.Hkv, c.kv, c.D}), 12);
        const auto vv = i8values(i8numel({1, c.Hkv, c.kv, c.D}), 13);
        I8Tensor q = i8_in(e, {1, c.H, c.S, c.D}, qv, q_scale);
        I8Tensor k = i8_in(e, {1, c.Hkv, c.kv, c.D}, kvv, k_scale);
        I8Tensor v = i8_in(e, {1, c.Hkv, c.kv, c.D}, vv, v_scale);

        std::vector<float> mask;
        std::shared_ptr<Tensor<uint16_t>> mt;
        if (c.mask) {
            mask.assign(i8numel({1, c.S, c.kv}), 0.0F);
            for (int s = 0; s < c.S; ++s) {
                for (int j = 0; j < c.kv; ++j) {
                    if (s < c.S / 2 && j >= c.kv - 8) {
                        mask[size_t(s) * c.kv + j] = -65504.0F;
                    }
                }
            }
            mt = i8_fp16_in(e, {1, c.S, c.kv}, mask);
        }

        auto y = i8_fp16_out(e, {1, c.H, c.S, c.D});
        char ss[32], qs[32], ks[32], vs[32];
        std::snprintf(ss, sizeof(ss), "%.9g", scale);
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
        auto op = i8_make_op(e, 1, attrs);
        std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v.t};
        if (c.mask) ins.push_back(mt);
        op->onExecute(ins, {y}, 0);
        i8_submit(e, op.get());

        // The route must name the int8 module, not the fp8 one and not a
        // fallback: the three read the same bytes to different ends.
        EXPECT_EQ(op->route_tag(), std::string("flash_i8_coop"))
            << "shape: " << c.why;

        y->copyToCPU(e.cmdpool);
        std::vector<float> got(y->num_elements());
        for (size_t i = 0; i < got.size(); ++i)
            got[i] = ITensor::fp16_to_fp32((*y)[i]);
        const auto ref = i8_attn_ref(q, k, v, c.mask ? &mask : nullptr, c.H,
                                     c.Hkv, c.S, c.kv, c.D, scale, c.causal);

        double worst = 0.0, peak = 0.0;
        int bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            peak = std::max(peak, std::fabs(ref[i]));
            const double d = std::fabs(double(got[i]) - ref[i]);
            if (std::isfinite(d)) worst = std::max(worst, d);
            // 5% of the reference's peak. The kernel works from the SAME bytes
            // as the reference, so what is left is P's 1/127 per-tile grid
            // (~1.5-1.9% simulated max relative, and this is an absolute
            // tolerance against the peak), plus the fp16 output rounding. Set
            // well below the fp8 suite's 12% on purpose: a regression back to a
            // FIXED int8 scale measures 7-22% here and must fail this.
            if (!(d <= 0.05 * std::max(1e-3, peak))) ++bad;
        }
        EXPECT_EQ(bad, 0) << "shape: " << c.why << "  worst=" << worst
                          << "  peak=" << peak;
    }
}

// An int8 Attention cannot enter the bf16 domain, and the _bf16 archive key is
// therefore unreachable. Pinning that is worth a test because the two halves
// disagree on paper: the shader HAS a MASK_BF16 build (mask via unpackBF16x2,
// Y via packBF16x2) and the host names it, but core/Bf16Gate refuses the
// operand set first -- bf16_int8_weight_slot only exempts MatMul, and
// Attention's int8 Q is an ACTIVATION, not a weight. If that gate is ever
// widened, this test is what says so.
//
// Note the ordering: execute() throws before any dispatch, so nothing is
// written and route_tag() is not to be trusted here.
TEST(I8Attention, Bf16ActivationIsRefused) {
    using namespace i8_attn_ns;
    I8Env e;
    if (i8attn_tile(e) == 0) {
        GTEST_SKIP() << "device lists no SINT8 cooperative matrix";
    }
    const int H = 2, S = 32, kv = 32, D = 32;
    I8Tensor q = i8_in(e, {1, H, S, D}, i8values(i8numel({1, H, S, D}), 61), 0.02F);
    I8Tensor k = i8_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 62), 0.02F);
    I8Tensor v = i8_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 63), 0.02F);
    auto y = i8_bf16_out(e, {1, H, S, D});
    Attrs attrs{{"scale", "0.1767767"},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)}};
    // fp16 = 2 is the bf16 activation domain (core::op_shader_fp16).
    auto op = i8_make_op(e, 2, attrs);
    EXPECT_THROW(op->onExecute({q.t, k.t, v.t}, {y}, 0), std::runtime_error);
}

// The dtype contract: SINT8 Q/K/V takes the int8 module, and the op REFUSES a
// K/V at another width rather than binding a null buffer.
TEST(I8Attention, OperandDtypesAreEnforced) {
    using namespace i8_attn_ns;
    I8Env e;
    if (i8attn_tile(e) == 0) {
        GTEST_SKIP() << "device lists no SINT8 cooperative matrix";
    }
    const int H = 2, S = 64, kv = 64, D = 64;
    I8Tensor q = i8_in(e, {1, H, S, D}, i8values(i8numel({1, H, S, D}), 21), 0.02F);
    I8Tensor k = i8_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 22), 0.02F);
    auto v16 = i8_fp16_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 23));
    auto y = i8_fp16_out(e, {1, H, S, D});
    Attrs attrs{{"scale", "0.125"},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)}};
    auto op = i8_make_op(e, 1, attrs);
    std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v16};
    try {
        op->onExecute(ins, {y}, 0);
        ADD_FAILURE() << "an int8 Q with an fp16 V was accepted";
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find("must have Q's element type"),
                  std::string::npos)
            << "message was: " << err.what();
    }
}

// An int8 Q/K/V with NO int8 module available must throw, never fall back to a
// kernel that would read the bytes as halves.
TEST(I8Attention, NoModuleIsARefusal) {
    using namespace i8_attn_ns;
    I8Env e;
    if (i8attn_tile(e) == 0) {
        GTEST_SKIP() << "device lists no SINT8 cooperative matrix";
    }
    // Pin the route off: the operands are still SINT8, so no kernel can serve
    // them and the op has to name the missing build.
    setenv("VKOP_ATTN_I8_COOP", "0", 1);
    const int H = 2, S = 64, kv = 64, D = 64;
    I8Tensor q = i8_in(e, {1, H, S, D}, i8values(i8numel({1, H, S, D}), 31), 0.02F);
    I8Tensor k = i8_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 32), 0.02F);
    I8Tensor v = i8_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 33), 0.02F);
    auto y = i8_fp16_out(e, {1, H, S, D});
    Attrs attrs{{"scale", "0.125"},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)}};
    auto op = i8_make_op(e, 1, attrs);
    std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v.t};
    try {
        op->onExecute(ins, {y}, 0);
        ADD_FAILURE() << "an int8 Q/K/V ran without the int8 module";
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find("int8"), std::string::npos)
            << "message was: " << err.what();
    }
    unsetenv("VKOP_ATTN_I8_COOP");
}

// A byte operand set with a KV cache must be REFUSED. The byte dispatch binds
// dummy buffers for both cache slots, so without this check an int8 Q/K/V
// beside a cache would compute against the K/V inputs, never read or write the
// cache, and return a plausible-looking wrong answer. This one runs on ANY
// device: the refusal is checked before the route is planned, so it does not
// need the SINT8 tile and does not skip on ARL.
TEST(I8Attention, ACacheBesideByteOperandsIsRefused) {
    using namespace i8_attn_ns;
    I8Env e;
    const int H = 2, S = 32, kv = 32, D = 64;
    I8Tensor q = i8_in(e, {1, H, S, D}, i8values(i8numel({1, H, S, D}), 41), 0.02F);
    I8Tensor k = i8_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 42), 0.02F);
    I8Tensor v = i8_in(e, {1, H, kv, D}, i8values(i8numel({1, H, kv, D}), 43), 0.02F);
    // An int8_t cache with a cache_scale: the shape cache_mode() reads as the
    // fp8 form. That is the mix-up the refusal exists for.
    // The [1, 2, Hkv, kv, D] form the op requires; a rank-4 cache is rejected
    // by the shape check before the byte refusal is reached (so this shape is
    // what makes the test exercise the check it names).
    auto mk = [&] {
        auto t = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{1, 2, H, kv, D});
        t->as_storage_buffer(e.dev);
        t->toGPU();
        return t;
    };
    auto past = mk(), pres = mk();
    auto y = i8_fp16_out(e, {1, H, S, D});
    Attrs attrs{{"scale", "0.125"},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)},
                {"has_cache", "1"},
                {"cache_scale", "0.02"}};
    auto op = i8_make_op(e, 1, attrs);
    std::vector<std::shared_ptr<ITensor>> ins{q.t, k.t, v.t, past};
    try {
        op->onExecute(ins, {y, pres}, 0);
        ADD_FAILURE() << "an int8 Q/K/V was accepted beside a KV cache";
    } catch (const std::runtime_error &err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("cannot be combined with a KV cache"),
                  std::string::npos)
            << "message was: " << msg;
        // It must name the BYTE route, not the generic cache mismatch, so a
        // reader knows which of the two is the blocker.
        EXPECT_NE(msg.find("int8"), std::string::npos)
            << "message was: " << msg;
    }
}
