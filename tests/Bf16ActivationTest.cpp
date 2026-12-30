// Copyright 2026 @junka
// bfloat16 ACTIVATIONS (--act bf16): what runs, and what is refused.
//
// The bf16 activation domain is an allow-list (core/Bf16Gate.hpp) of kernels
// whose _bf16 build was verified to decode and encode bf16 end to end. Every
// other op -- including ones whose archive HAS a _bf16 key that still decodes
// fp16 -- must fail loudly, at LoadModel and again at the op's own execute,
// instead of computing on bf16 words read as fp16.
//
// Two halves:
//   * refusals: an op with no bf16 kernel (AveragePool), an operand-kind
//     mix, the MatMul down_act fold -- both as single ops and as .vkopbin
//     graphs through Runtime::LoadModel (the unary family, Cast,
//     Gather's bf16 output, FusedElemwise, Expand and Concat have bf16
//     kernels: tests/Bf16ElementwiseTest.cpp; Transpose, Pad, Rotary, Resize,
//     pools, reductions, InstanceNorm, PRelu, CumSum, ScatterElements:
//     tests/Bf16DataMoveTest.cpp; Reshape/Slice: the byte movers below);
//   * the allow-listed kernels against an fp32 reference computed from the
//     same bf16 inputs: a binary op, RMSNorm, Softmax, every MatMul route a
//     bf16 activation takes (GEMVs, fused, the 64x64 and 128x128 tiles,
//     tile-split-K, the Apple coop8 GEMM, reduce_pack, the epi_bias and
//     attn_softmax epilogues, the SwiGLU gate/up fold) and Attention's row,
//     flash and split-KV kernels -- with values past fp16's 65504 and masks
//     of finfo(bf16).min / -inf.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/Bf16Gate.hpp"
#include "core/CudaBridge.hpp"
#include "core/DType.hpp"
#include "core/KernelSelect.hpp"
#include "core/runtime.hpp"
#include "ops/OperatorFactory.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

namespace bf16act {

using vkop::core::bf16_to_float;
using vkop::core::ElemKind;
using vkop::core::float_to_bf16;
using vkop::core::ITensor;
using vkop::core::Tensor;
using vkop::ops::OpType;
using Attrs = std::unordered_map<std::string, std::string>;

struct Env {
    std::shared_ptr<vkop::VulkanDevice> dev;
    std::shared_ptr<vkop::VulkanCommandPool> cmdpool;
    Env() {
        if (!vkop::tests::TestEnv::is_initialized())
            vkop::tests::TestEnv::initialize();
        dev = vkop::tests::TestEnv::get_device();
        cmdpool = vkop::tests::TestEnv::get_command_pool();
    }
};

size_t numel(const std::vector<int> &shape) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    return n;
}

// Deterministic values in [-1, 1), rounded to bf16 so the reference and the
// kernel start from identical inputs.
std::vector<float> bf16_values(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(s >> 8) / 16777216.0F; // [0, 1)
        v[i] = bf16_to_float(float_to_bf16(2.0F * u - 1.0F));
    }
    return v;
}

std::shared_ptr<Tensor<uint16_t>> bf16_in(Env &e, const std::vector<int> &shape,
                                          const std::vector<float> &vals) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->set_elem_kind(ElemKind::kBFloat16);
    std::vector<uint16_t> bits(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) bits[i] = float_to_bf16(vals[i]);
    t->fillToCPU(bits);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::shared_ptr<Tensor<uint16_t>> fp16_in(Env &e, const std::vector<int> &shape,
                                          const std::vector<float> &vals) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    std::vector<uint16_t> bits(vals.size());
    for (size_t i = 0; i < vals.size(); ++i)
        bits[i] = ITensor::fp32_to_fp16(vals[i]);
    t->fillToCPU(bits);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

template <typename T>
std::shared_ptr<Tensor<T>> out(Env &e, const std::vector<int> &shape,
                               ElemKind kind) {
    auto t = std::make_shared<Tensor<T>>(shape);
    t->set_elem_kind(kind);
    t->as_storage_buffer(e.dev);
    t->toGPU();
    return t;
}

std::vector<float> read_bf16(Env &e, const std::shared_ptr<Tensor<uint16_t>> &t) {
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_float((*t)[i]);
    return v;
}

// fp16 = 2 is what Runtime hands an op whose data is a bf16 activation
// (core::op_shader_fp16); the op then resolves its _bf16 module.
std::unique_ptr<vkop::ops::Operator> make_op(Env &e, OpType type, int fp16,
                                             const Attrs &attrs = {}) {
    const int tc = e.dev->is_support_nv_tensor_core()      ? 2
                   : e.dev->is_support_cooperate_matrix() ? 1
                                                          : 0;
    auto op = vkop::ops::create_from_type(type, fp16, tc,
                                          /*backend_buffer=*/true);
    op->set_runtime_device(e.dev, e.cmdpool);
    if (!attrs.empty()) op->setAttribute(attrs);
    return op;
}

void submit(Env &e, vkop::ops::Operator *op) {
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(e.dev->getComputeQueue(), info);
    cmd->wait();
    e.dev->wait_all_done();
}

// Runs `fn`, demands a std::runtime_error whose text contains `needle`.
void expect_refused(const std::function<void()> &fn, const std::string &needle) {
    try {
        fn();
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find(needle), std::string::npos)
            << "message was: " << err.what();
        return;
    }
    ADD_FAILURE() << "expected a refusal containing '" << needle << "'";
}

// |got - ref| within bf16's output rounding (2^-8 relative) plus the fp32
// accumulation's slack. Decoding a bf16 word as fp16 is off by orders of
// magnitude, so this cannot pass by accident.
int count_bad(const std::vector<float> &got, const std::vector<double> &ref,
              double rtol, double atol, double *worst) {
    int bad = 0;
    *worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        *worst = std::max(*worst, std::isfinite(d) ? d : 1e30);
        if (!(d <= rtol * std::fabs(ref[i]) + atol)) ++bad;
    }
    return bad;
}

} // namespace bf16act

using namespace bf16act;

// ---------------------------------------------------------------- the table

TEST(Bf16ActivationTest, AllowListIsTheVerifiedKernels) {
    using vkop::core::bf16_activation_op;
    for (OpType t : {OpType::ADD, OpType::SUB, OpType::MUL, OpType::DIV,
                     OpType::POW, OpType::MIN, OpType::MAX, OpType::MOD,
                     OpType::SPLIT, OpType::LAYERNORM, OpType::RMSNORM,
                     OpType::SOFTMAX, OpType::MATMUL, OpType::ATTENTION,
                     // byte movers (ByteMoversKeepBf16Bits below)
                     OpType::SHAPE, OpType::SQUEEZE, OpType::UNSQUEEZE,
                     OpType::RESHAPE, OpType::SLICE,
                     // tests/Bf16ElementwiseTest.cpp
                     OpType::RELU, OpType::SIGMOID, OpType::CLIP,
                     OpType::EXPAND, OpType::CONCAT, OpType::FUSED_ELEMWISE,
                     OpType::CAST, OpType::GATHER,
                     // tests/Bf16DataMoveTest.cpp
                     OpType::TRANSPOSE, OpType::ROTARY_EMBEDDING, OpType::PAD,
                     OpType::RESIZE, OpType::MAXPOOL2D,
                     OpType::GLOBALAVERAGEPOOL, OpType::REDUCE,
                     OpType::REDUCEMEAN, OpType::INSTANCENORM, OpType::PRELU,
                     OpType::CUMSUM, OpType::SCATTER_ELEMENTS,
                     OpType::SCATTER_ROWS_ADD, OpType::SINCOS}) {
        EXPECT_TRUE(bf16_activation_op(t)) << vkop::ops::convert_optype_to_string(t);
    }
    // Each of these has a _bf16 key in the archive (or falls back to the fp32
    // module) and still decodes fp16 somewhere, or has no dual build at all.
    for (OpType t : {OpType::GEMM, OpType::CONV2D, OpType::TOPK,
                     OpType::AVERAGEPOOL, OpType::WHERE}) {
        EXPECT_FALSE(bf16_activation_op(t)) << vkop::ops::convert_optype_to_string(t);
    }
    // bf16 WEIGHT slots are a separate role and stay as they were.
    EXPECT_TRUE(vkop::core::bf16_weight_slot(OpType::MATMUL, 1));
    EXPECT_TRUE(vkop::core::bf16_weight_slot(OpType::GEMM, 1));
    EXPECT_TRUE(vkop::core::bf16_weight_slot(OpType::GATHER, 0));
    EXPECT_FALSE(vkop::core::bf16_weight_slot(OpType::MATMUL, 0));
    EXPECT_FALSE(vkop::core::is_float_elem(ElemKind::kBFloat16));
}

// Every 4-bit weight format shares one operand contract with int8 -- [A, W,
// scale fp32] -- so the gate's quantized-weight slot admits all of them beside
// a bf16 activation. The payload kind only picks the decode, and both the
// native module (w4_at / w4_lut) and the CUDA arms (GemmDType::kUint4/kNf4)
// already carry it. The value of this check is the seam: without it the op
// throws "mixes bfloat16 activations with a nf4 input 1" before any dispatch,
// which is exactly how uint4/nf4 used to be unreachable.
TEST(Bf16ActivationTest, QuantizedWeightSlotsAcceptedBesideBf16) {
    auto a = std::make_shared<Tensor<uint16_t>>(std::vector<int>{4, 64});
    a->set_elem_kind(ElemKind::kBFloat16);
    auto y = std::make_shared<Tensor<uint16_t>>(std::vector<int>{4, 8});
    y->set_elem_kind(ElemKind::kBFloat16);
    for (ElemKind k : {ElemKind::kInt8, ElemKind::kInt4, ElemKind::kUint4,
                       ElemKind::kNF4}) {
        auto w = std::make_shared<Tensor<int8_t>>(std::vector<int>{64, 8});
        w->set_elem_kind(k);
        auto s = std::make_shared<Tensor<float>>(std::vector<int>{8});
        EXPECT_TRUE(vkop::core::check_bf16_activation(
            OpType::MATMUL, "MatMul", "mm", {a, w, s}, {y}, true))
            << vkop::core::elem_name(k);
        // ...but a 16-bit scale beside it is still a mix (the _bf16 module
        // would read the fp16 scale as bf16).
        auto hs = std::make_shared<Tensor<uint16_t>>(std::vector<int>{8});
        hs->set_elem_kind(ElemKind::kFloat16);
        EXPECT_THROW(vkop::core::check_bf16_activation(
                         OpType::MATMUL, "MatMul", "mm", {a, w, hs}, {y}, true),
                     std::runtime_error)
            << vkop::core::elem_name(k);
    }
    // fp8: [A, W, scale fp32] (--matmul-quant fp8row448) and the col_bias
    // form [A, W, bias fp32, scale fp32] (Vulkan bf16 byte route + pack pass).
    for (ElemKind k : {ElemKind::kFloat8E4M3FN, ElemKind::kFloat8E5M2}) {
        auto w = std::make_shared<Tensor<int8_t>>(std::vector<int>{64, 8});
        w->set_elem_kind(k);
        auto s = std::make_shared<Tensor<float>>(std::vector<int>{8});
        auto b = std::make_shared<Tensor<float>>(std::vector<int>{8});
        EXPECT_TRUE(vkop::core::check_bf16_activation(
            OpType::MATMUL, "MatMul", "mm", {a, w, s}, {y}, true))
            << vkop::core::elem_name(k);
        EXPECT_TRUE(vkop::core::check_bf16_activation(
            OpType::MATMUL, "MatMul", "mm", {a, w, b, s}, {y}, true))
            << vkop::core::elem_name(k);
        // A half-float bias or scale is still a mix.
        auto hb = std::make_shared<Tensor<uint16_t>>(std::vector<int>{8});
        hb->set_elem_kind(ElemKind::kFloat16);
        EXPECT_THROW(vkop::core::check_bf16_activation(
                         OpType::MATMUL, "MatMul", "mm", {a, w, hb, s}, {y},
                         true),
                     std::runtime_error)
            << vkop::core::elem_name(k);
        EXPECT_THROW(vkop::core::check_bf16_activation(
                         OpType::MATMUL, "MatMul", "mm", {a, w, b, hb}, {y},
                         true),
                     std::runtime_error)
            << vkop::core::elem_name(k);
    }
}

// ------------------------------------------------------ single-op refusals

TEST(Bf16ActivationTest, GatedOpRefusesBf16) {
    Env e;
    auto x = bf16_in(e, {1, 2, 2, 8}, bf16_values(32, 1));
    auto y = out<uint16_t>(e, {1, 2, 1, 4}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::AVERAGEPOOL, 2,
                      {{"kernel_shape", "[2, 2]"}, {"strides", "[2, 2]"}});
    expect_refused([&] { op->onExecute({x}, {y}, 0); },
                   "vkop: no bf16 activation kernel for AveragePool");
}

TEST(Bf16ActivationTest, PerOperandOpsStillNeedTheirOutputBuild) {
    // FusedElemwise and Gather build for their OUTPUT format: a bf16 output
    // from an op built for fp16 would pack fp16 bits.
    Env e;
    auto table = bf16_in(e, {4, 8}, bf16_values(32, 4));
    auto idx = std::make_shared<Tensor<int64_t>>(std::vector<int>{2});
    idx->fillToCPU(std::vector<int64_t>{3, 1});
    auto keep = idx->data();
    idx->as_storage_buffer(e.dev);
    idx->copyToGPU(e.cmdpool, keep.data());
    auto y = out<uint16_t>(e, {2, 8}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::GATHER, 1, {{"axis", "0"}});
    expect_refused([&] { op->onExecute({table, idx}, {y}, 0); },
                   "built for fp16");
    // ...and an fp16 operand of a NON-per-operand op is still a mix.
    auto x = bf16_in(e, {4, 8}, bf16_values(32, 3));
    auto f = fp16_in(e, {4, 8}, bf16_values(32, 2));
    auto cat = make_op(e, OpType::CONCAT, 2, {{"axis", "0"}});
    auto z2 = out<uint16_t>(e, {8, 8}, ElemKind::kBFloat16);
    expect_refused([&] { cat->onExecute({x, f}, {z2}, 0); },
                   "mixes bfloat16 activations with a float16 input 1");
}

TEST(Bf16ActivationTest, Fp16BesideBf16Refused) {
    // The _bf16 module decodes every 16-bit operand as bf16, so an fp16
    // operand beside a bf16 one is read as noise.
    Env e;
    auto x = bf16_in(e, {4, 8}, bf16_values(32, 5));
    auto b = fp16_in(e, {4, 8}, bf16_values(32, 6));
    auto y = out<uint16_t>(e, {4, 8}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::ADD, 2);
    expect_refused([&] { op->onExecute({x, b}, {y}, 0); },
                   "mixes bfloat16 activations with a float16 input 1");
}

TEST(Bf16ActivationTest, OpBuiltForFp16RefusesBf16) {
    Env e;
    auto x = bf16_in(e, {4, 8}, bf16_values(32, 7));
    auto b = bf16_in(e, {4, 8}, bf16_values(32, 8));
    auto y = out<uint16_t>(e, {4, 8}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::ADD, 1);
    expect_refused([&] { op->onExecute({x, b}, {y}, 0); }, "built for fp16");
}

TEST(Bf16ActivationTest, MatMulWithoutABf16RouteRefused) {
    Env e;
    // The SwiGLU down fold (matmul_down_act.comp) reads fp16 only.
    {
        auto a = bf16_in(e, {1, 64}, bf16_values(64, 9));
        auto b = bf16_in(e, {64, 8}, bf16_values(64 * 8, 10));
        auto y = out<uint16_t>(e, {1, 8}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, 2, {{"down_act", "1"}});
        expect_refused([&] { op->onExecute({a, b}, {y}, 0); },
                       "down_act SwiGLU fold");
    }
    // A quantized/fp16 weight beside a bf16 activation: the _bf16 module
    // would decode the fp16 B as bf16.
    {
        auto a = bf16_in(e, {1, 256}, bf16_values(256, 14));
        auto b = fp16_in(e, {256, 64}, bf16_values(256 * 64, 15));
        auto y = out<uint16_t>(e, {1, 64}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, 2);
        expect_refused([&] { op->onExecute({a, b}, {y}, 0); },
                       "mixes bfloat16 activations with a float16 input 1");
    }
}

// ------------------------------------------ allow-listed ops vs fp32 reference

TEST(Bf16ActivationTest, BinaryAddMatchesFp32) {
    Env e;
    struct Case {
        std::vector<int> a, b, y;
    };
    for (const Case &c : {Case{{3, 70}, {3, 70}, {3, 70}},
                          Case{{3, 70}, {70}, {3, 70}},
                          Case{{2, 3, 5}, {1, 3, 1}, {2, 3, 5}}}) {
        const auto av = bf16_values(numel(c.a), 21);
        const auto bv = bf16_values(numel(c.b), 22);
        auto a = bf16_in(e, c.a, av);
        auto b = bf16_in(e, c.b, bv);
        auto y = out<uint16_t>(e, c.y, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::ADD, 2);
        op->onExecute({a, b}, {y}, 0);
        submit(e, op.get());
        // Right-aligned broadcast, written out for the three cases above.
        std::vector<double> ref(numel(c.y));
        const int rank = static_cast<int>(c.y.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            size_t rem = i, ia = 0, ib = 0, sa = 1, sb = 1;
            std::vector<int> idx(rank);
            for (int d = rank - 1; d >= 0; --d) {
                idx[d] = static_cast<int>(rem % c.y[d]);
                rem /= c.y[d];
            }
            for (int d = rank - 1; d >= 0; --d) {
                const int da = d - (rank - static_cast<int>(c.a.size()));
                if (da >= 0) {
                    ia += (c.a[da] == 1 ? 0 : idx[d]) * sa;
                    sa *= c.a[da];
                }
                const int db = d - (rank - static_cast<int>(c.b.size()));
                if (db >= 0) {
                    ib += (c.b[db] == 1 ? 0 : idx[d]) * sb;
                    sb *= c.b[db];
                }
            }
            ref[i] = static_cast<double>(av[ia]) + bv[ib];
        }
        double worst = 0;
        EXPECT_EQ(count_bad(read_bf16(e, y), ref, 8e-3, 1e-6, &worst), 0)
            << "Add bf16 a=" << c.a.size() << "-D worst " << worst;
    }
}

TEST(Bf16ActivationTest, RMSNormMatchesFp32) {
    Env e;
    const int rows = 6, d = 64;
    auto xv = bf16_values(rows * d, 31);
    for (auto &v : xv) v = bf16_to_float(float_to_bf16(v * 300.0F)); // > fp16's
    const auto wv = bf16_values(d, 32);                              // comfort
    auto x = bf16_in(e, {rows, d}, xv);
    auto w = bf16_in(e, {d}, wv);
    auto y = out<uint16_t>(e, {rows, d}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::RMSNORM, 2, {{"eps", "1e-6"}, {"axis", "-1"}});
    op->onExecute({x, w}, {y}, 0);
    submit(e, op.get());
    std::vector<double> ref(rows * d);
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < d; ++i) ss += double(xv[r * d + i]) * xv[r * d + i];
        const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
        for (int i = 0; i < d; ++i) ref[r * d + i] = xv[r * d + i] * inv * wv[i];
    }
    double worst = 0;
    EXPECT_EQ(count_bad(read_bf16(e, y), ref, 1.2e-2, 1e-3, &worst), 0)
        << "RMSNorm bf16 worst " << worst;
}

// AdaLN modulation (converter pass fuse_adaln_rmsnorm, ops/RMSNorm.hpp):
// out = round(round(x*inv_rms*w) * (1 + scale[row]) + shift[row]); the gate
// mode takes the sublayer output in place of r and forms round(gate*sub)
// before the residual add. Both roundings match the unfused chain's stored
// tensors (RMSNorm -> FusedElemwise; Gather(gate) -> Mul -> Add).
TEST(Bf16ActivationTest, RMSNormAdaLnMatchesFp32) {
    Env e;
    const int rows = 4, d = 528; // inner > 256: the non-short-row AdaLN path
    const int stride = 6 * d, T = 3;
    auto i64 = [&](const std::vector<int64_t> &v) {
        auto t = std::make_shared<Tensor<int64_t>>(
            std::vector<int>{static_cast<int>(v.size())});
        t->fillToCPU(v);
        auto keep = t->data();
        t->as_storage_buffer(e.dev);
        t->copyToGPU(e.cmdpool, keep.data());
        return t;
    };
    auto xv = bf16_values(rows * d, 41);
    auto wv = bf16_values(d, 42);
    auto tv = bf16_values(T * stride, 43);
    auto subv = bf16_values(rows * d, 44);
    auto x = bf16_in(e, {rows, d}, xv);
    auto w = bf16_in(e, {d}, wv);
    auto table = bf16_in(e, {T, stride}, tv);
    auto sub = bf16_in(e, {rows, d}, subv);
    std::vector<int64_t> iv;
    for (int r = 0; r < rows; ++r) iv.push_back((r + 1) % T);
    auto idx = i64(iv);
    const long shift_off = 0, scale_off = d, gate_off = 2 * d;
    std::vector<float> got_bf;
    {
        // Plain modulated norm: out = y * (1 + scale) + shift.
        auto y = out<uint16_t>(e, {rows, d}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::RMSNORM, 2,
                          {{"eps", "1e-6"}, {"axis", "-1"},
                           {"adaln", "1"},
                           {"shift_off", std::to_string(shift_off)},
                           {"scale_off", std::to_string(scale_off)}});
        op->onExecute({x, w, table, idx}, {y}, 0);
        submit(e, op.get());
        got_bf = read_bf16(e, y);
        std::vector<double> ref(rows * d);
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int i = 0; i < d; ++i) ss += double(xv[r * d + i]) * xv[r * d + i];
            const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
            const int tr = static_cast<int>(iv[r]);
            for (int i = 0; i < d; ++i) {
                double yv = xv[r * d + i] * inv * wv[i];
                // round y to bf16 like the unfused chain stored it
                yv = bf16_to_float(float_to_bf16(static_cast<float>(yv)));
                const double sc = tv[tr * stride + scale_off + i];
                const double sh = tv[tr * stride + shift_off + i];
                ref[r * d + i] = yv * (1.0 + sc) + sh;
            }
        }
        double worst = 0;
        EXPECT_EQ(count_bad(got_bf, ref, 1.2e-2, 2e-3, &worst), 0)
            << "RMSNorm adaln bf16 worst " << worst;
    }
    {
        // Gated residual norm: s = x + gate * sub, out = norm(s) modulated.
        auto y = out<uint16_t>(e, {rows, d}, ElemKind::kBFloat16);
        auto s = out<uint16_t>(e, {rows, d}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::RMSNORM, 2,
                          {{"eps", "1e-6"}, {"axis", "-1"},
                           {"residual", "1"}, {"adaln", "1"}, {"gate", "1"},
                           {"shift_off", std::to_string(shift_off)},
                           {"scale_off", std::to_string(scale_off)},
                           {"gate_off", std::to_string(gate_off)}});
        op->onExecute({x, w, sub, table, idx, table, idx}, {y, s}, 0);
        submit(e, op.get());
        got_bf = read_bf16(e, y);
        auto got_s = read_bf16(e, s);
        std::vector<double> ref(rows * d), ref_s(rows * d);
        for (int r = 0; r < rows; ++r) {
            const int tr = static_cast<int>(iv[r]);
            double ss = 0;
            for (int i = 0; i < d; ++i) {
                // r = round(gate * sub); s = round(x + r)
                const double g = tv[tr * stride + gate_off + i];
                const float prod = static_cast<float>(g * subv[r * d + i]);
                const double rv = bf16_to_float(float_to_bf16(prod));
                const float sum = static_cast<float>(xv[r * d + i] + rv);
                const double sv = bf16_to_float(float_to_bf16(sum));
                ref_s[r * d + i] = sv;
                ss += sv * sv;
            }
            const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
            for (int i = 0; i < d; ++i) {
                double yv = ref_s[r * d + i] * inv * wv[i];
                yv = bf16_to_float(float_to_bf16(static_cast<float>(yv)));
                const double sc = tv[tr * stride + scale_off + i];
                const double sh = tv[tr * stride + shift_off + i];
                ref[r * d + i] = yv * (1.0 + sc) + sh;
            }
        }
        double worst = 0;
        // s is the residual the NEXT norm reads: exact rounding only (the
        // kernel and the reference round the same fp32 product and sum).
        EXPECT_EQ(count_bad(got_s, ref_s, 0.0, 0.0, &worst), 0)
            << "RMSNorm gate residual s not exact, worst " << worst;
        worst = 0;
        EXPECT_EQ(count_bad(got_bf, ref, 1.5e-2, 2e-3, &worst), 0)
            << "RMSNorm gate residual mod bf16 worst " << worst;
    }
}

TEST(Bf16ActivationTest, SoftmaxMatchesFp32) {
    Env e;
    struct Case {
        std::vector<int> shape;
        int axis;
    };
    // Innermost even axis (the packed row pass) and a middle axis (the fp32
    // scratch + pack pass).
    for (const Case &c : {Case{{4, 70}, -1}, Case{{2, 6, 4}, 1}}) {
        auto xv = bf16_values(numel(c.shape), 41);
        for (auto &v : xv) v = bf16_to_float(float_to_bf16(v * 8.0F));
        auto x = bf16_in(e, c.shape, xv);
        auto y = out<uint16_t>(e, c.shape, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::SOFTMAX, 2,
                          {{"axis", std::to_string(c.axis)}});
        op->onExecute({x}, {y}, 0);
        submit(e, op.get());
        const int rank = static_cast<int>(c.shape.size());
        const int ax = c.axis < 0 ? c.axis + rank : c.axis;
        int outer = 1, inner = 1;
        for (int i = 0; i < ax; ++i) outer *= c.shape[i];
        for (int i = ax + 1; i < rank; ++i) inner *= c.shape[i];
        const int n = c.shape[ax];
        std::vector<double> ref(xv.size());
        for (int o = 0; o < outer; ++o) {
            for (int in = 0; in < inner; ++in) {
                double mx = -1e30, sum = 0;
                for (int j = 0; j < n; ++j)
                    mx = std::max(mx, double(xv[(o * n + j) * inner + in]));
                for (int j = 0; j < n; ++j)
                    sum += std::exp(xv[(o * n + j) * inner + in] - mx);
                for (int j = 0; j < n; ++j) {
                    const size_t k = (o * n + j) * inner + in;
                    ref[k] = std::exp(xv[k] - mx) / sum;
                }
            }
        }
        double worst = 0;
        EXPECT_EQ(count_bad(read_bf16(e, y), ref, 1.2e-2, 1e-5, &worst), 0)
            << "Softmax bf16 axis " << c.axis << " worst " << worst;
    }
}

// ------------------------------------------ MatMul / Attention bf16 routes
//
// Every MatMul route a bf16 activation takes now runs the same kernel family
// the fp16 graph would (the selector walks the same table; only the KHR
// cooperative-matrix GEMMs and the down_act fold stay fenced), so these tests
// assert two things per shape: the bf16 route EQUALS the fp16 route for the
// same shape, and the bf16 result matches an fp64 reference computed from the
// same bf16-rounded inputs -- including inputs past fp16's 65504, which a
// half-staged kernel would clamp.

namespace bf16act {

// finfo(torch.bfloat16).min and -inf, the two additive-mask values a bf16
// graph carries. Neither exists in fp16.
const float kBf16Min = bf16_to_float(0xFF7Fu);
const float kNegInf = -std::numeric_limits<float>::infinity();

std::shared_ptr<Tensor<uint16_t>> half_in(Env &e, bool bf16,
                                          const std::vector<int> &shape,
                                          const std::vector<float> &vals) {
    return bf16 ? bf16_in(e, shape, vals) : fp16_in(e, shape, vals);
}

std::vector<float> read_half(Env &e, bool bf16,
                             const std::shared_ptr<Tensor<uint16_t>> &t) {
    if (bf16) return read_bf16(e, t);
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = ITensor::fp16_to_fp32((*t)[i]);
    return v;
}

// Runs one MatMul on 16-bit operands: bf16 (the _bf16 module) or fp16.
struct MMRun {
    std::vector<float> y;
    std::string route;
};
MMRun run_matmul(Env &e, bool bf16, const std::vector<int> &ashape,
                 const std::vector<float> &av, const std::vector<int> &bshape,
                 const std::vector<float> &bv, const std::vector<int> &yshape,
                 const Attrs &attrs, const std::vector<int> *biasshape = nullptr,
                 const std::vector<float> *biasv = nullptr) {
    auto a = half_in(e, bf16, ashape, av);
    auto b = half_in(e, bf16, bshape, bv);
    auto y = out<uint16_t>(e, yshape,
                           bf16 ? ElemKind::kBFloat16 : ElemKind::kFloat16);
    std::vector<std::shared_ptr<ITensor>> ins{a, b};
    if (biasshape != nullptr) ins.push_back(half_in(e, bf16, *biasshape, *biasv));
    auto op = make_op(e, OpType::MATMUL, bf16 ? 2 : 1, attrs);
    op->onExecute(ins, {y}, 0);
    submit(e, op.get());
    return {read_half(e, bf16, y), op->route_tag()};
}

// Route tags on the CUDA bridge name the dtype (cuda_f16 / cuda_bf16, with the
// same _tb/_sk/_tc/_fb suffixes). Route-agreement assertions between bf16 and
// fp16 want the same arm, not the same string.
bool same_16bit_route(const std::string &a, const std::string &b) {
    if (a == b) return true;
    auto as_f16 = [](std::string r) {
        static const std::string bf16 = "cuda_bf16";
        if (r.rfind(bf16, 0) == 0) r.replace(0, bf16.size(), "cuda_f16");
        return r;
    };
    return as_f16(a) == as_f16(b);
}

// The route the fp16 graph takes for this shape (same attributes, small
// in-range inputs): the bf16 route must be the same one now.
std::string fp16_route(Env &e, const std::vector<int> &ashape,
                       const std::vector<int> &bshape,
                       const std::vector<int> &yshape, const Attrs &attrs,
                       const std::vector<int> *biasshape = nullptr) {
    std::vector<float> bias;
    if (biasshape != nullptr) bias.assign(numel(*biasshape), 0.0F);
    return run_matmul(e, false, ashape, bf16_values(numel(ashape), 1), bshape,
                      bf16_values(numel(bshape), 2), yshape, attrs, biasshape,
                      biasshape != nullptr ? &bias : nullptr)
        .route;
}

// |got - ref| <= rtol*|ref| + atol_i, atol_i = max(atol, slack*sum_k|a||b|)
// per element: the fp32 accumulation (and, on coop8, the scaled stage's
// subnormal grid) is bounded by the magnitude of the products, not of their
// sum. A clamped 3e5 entry misses by ~2.3e5*|b|, far outside this.
int count_bad_mm(const std::vector<float> &got, const std::vector<double> &ref,
                 const std::vector<double> &mag, double rtol, double atol,
                 double slack, double *worst) {
    int bad = 0;
    *worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        const double tol = rtol * std::fabs(ref[i]) + std::max(atol, slack * mag[i]);
        *worst = std::max(*worst, std::isfinite(d) ? d / tol : 1e30);
        if (!(d <= tol)) ++bad;
    }
    return bad;
}

// Plain [batch, M, K] x [K, N] (or [N, K]) reference with per-element
// magnitude sum_k |a||b|. B is shared over the batch when bbatch == 1.
void mm_ref(int batch, int bbatch, int m, int k, int n, bool transB,
            const std::vector<float> &av, const std::vector<float> &bv,
            std::vector<double> *ref, std::vector<double> *mag) {
    ref->assign(static_cast<size_t>(batch) * m * n, 0.0);
    mag->assign(ref->size(), 0.0);
    for (int bt = 0; bt < batch; ++bt) {
        const size_t boff = static_cast<size_t>(bbatch == 1 ? 0 : bt) * k * n;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double s = 0, g = 0;
                for (int kk = 0; kk < k; ++kk) {
                    const double a = av[(static_cast<size_t>(bt) * m + i) * k + kk];
                    const double b = transB ? bv[boff + static_cast<size_t>(j) * k + kk]
                                            : bv[boff + static_cast<size_t>(kk) * n + j];
                    s += a * b;
                    g += std::fabs(a * b);
                }
                (*ref)[(static_cast<size_t>(bt) * m + i) * n + j] = s;
                (*mag)[(static_cast<size_t>(bt) * m + i) * n + j] = g;
            }
    }
}

// Sprinkles bf16 values past fp16's range: A rows `rows` get one entry each
// (alternating sign, 7e4 .. 3e6), B columns `cols` one each (2e5).
void add_outliers(std::vector<float> *av, int m, int k, const std::vector<int> &rows,
                  std::vector<float> *bv, int n, bool transB,
                  const std::vector<int> &cols, int batch = 1) {
    for (int bt = 0; bt < batch; ++bt)
        for (size_t r = 0; r < rows.size(); ++r) {
            const float v = (r & 1 ? -1.0F : 1.0F) * (7.0e4F * float(1 + 7 * r));
            const int kk = static_cast<int>((r * 37 + 5) % k);
            (*av)[(static_cast<size_t>(bt) * m + rows[r]) * k + kk] =
                bf16_to_float(float_to_bf16(v));
        }
    for (size_t c = 0; c < cols.size(); ++c) {
        const int kk = static_cast<int>((c * 53 + 11) % k);
        const float v = bf16_to_float(float_to_bf16(c & 1 ? -2.0e5F : 2.5e5F));
        if (transB)
            (*bv)[static_cast<size_t>(cols[c]) * k + kk] = v;
        else
            (*bv)[static_cast<size_t>(kk) * n + cols[c]] = v;
    }
}

} // namespace bf16act

TEST(Bf16ActivationTest, MatMulRoutesMatchFp32) {
    Env e;
    // Apple with coop8 left on: the "coop8" shapes must really reach it.
    const char *c8env = std::getenv("VKOP_COOP8");
    const bool apple = vkop::core::device_supports_apple_coop8(
                           e.dev->device_traits()) &&
                       (c8env == nullptr || std::atoi(c8env) != 0);
    struct Case {
        int batch, m, k, n;
        bool transB;
        bool outliers; // A rows / B columns past 65504
        const char *why;
    };
    const std::vector<Case> cases = {
        {1, 1, 512, 256, false, false, "decode: split-K GEMV"},
        {1, 1, 258, 260, false, false, "decode: split-K GEMV, K tail"},
        {1, 1, 512, 4096, false, true, "decode: WIDE split-K GEMV"},
        {1, 3, 64, 12, false, false, "even N, K < 256: fused even-N kernel"},
        {1, 2, 64, 12, true, false, "fused even-N, transB"},
        {2, 3, 32, 10, false, false, "batched A, shared 2-D weight"},
        {1, 20, 128, 96, false, true, "64x64 SIMT tile"},
        {1, 20, 128, 96, true, true, "64x64 SIMT tile, transB"},
        {1, 16, 1024, 64, false, true, "tile split-K"},
        {1, 130, 256, 192, false, true, "tile split-K, M > 128"},
        {1, 512, 256, 1024, false, false, "Apple coop8 GEMM"},
        {1, 512, 256, 1024, false, true, "Apple coop8 GEMM, outliers"},
        {1, 128, 128, 128, true, true, "Apple coop8 GEMM, transB, outliers"},
        {3, 70, 128, 64, false, true, "coop8 shape, batched A, outliers"},
        {1, 256, 64, 2056, false, true, "128x128 tile"},
        {1, 4, 64, 7, false, true, "odd N: reduce + bf16 pack"},
        {2, 5, 96, 33, true, false, "odd N, transB, batched"},
    };
    for (const Case &c : cases) {
        const std::vector<int> ashape =
            c.batch > 1 ? std::vector<int>{c.batch, c.m, c.k}
                        : std::vector<int>{c.m, c.k};
        const std::vector<int> bshape = c.transB ? std::vector<int>{c.n, c.k}
                                                 : std::vector<int>{c.k, c.n};
        const std::vector<int> yshape =
            c.batch > 1 ? std::vector<int>{c.batch, c.m, c.n}
                        : std::vector<int>{c.m, c.n};
        auto av = bf16_values(numel(ashape), 51 + c.m);
        auto bv = bf16_values(numel(bshape), 52 + c.n);
        if (c.outliers) {
            std::vector<int> rows{0};
            if (c.m > 3) rows.push_back(3);
            if (c.m > 70) rows.push_back(70);
            if (c.m > 129) rows.push_back(129);
            if (c.m > 300) rows.push_back(300);
            if (c.m > 500) rows.push_back(511);
            std::vector<int> cols{c.n - 1};
            if (c.n > 5) cols.push_back(5);
            add_outliers(&av, c.m, c.k, rows, &bv, c.n, c.transB, cols, c.batch);
        }
        const Attrs attrs{{"transB", c.transB ? "1" : "0"}};
        const std::string want = fp16_route(e, ashape, bshape, yshape, attrs);
        const MMRun r = run_matmul(e, true, ashape, av, bshape, bv, yshape, attrs);
        // bf16 does NOT have to agree with fp16 here, and asserting that it
        // did was wrong. `matmul_route_takes_bf16_act` gates bf16 to the
        // kernels that actually carry a `-DBF16` / `-DACT_BF16` build, and
        // the KHR-cooperative-matrix family has none: there is no bf16 build
        // of matmul_coop16, matmul_coop16_sklast or matmul_coop_i8_cm2 (only
        // coop8 got `-DACT_BF16`). So fp16 takes `coopmat`/`coopmat_f16_cm2`
        // where bf16 must fall back to the tile family, and "they differ" is
        // the CORRECT outcome. The contract this test pins is therefore that
        // bf16 lands on a route that can decode bf16 words -- never on the
        // coopmat family.
        //
        // (e0bcddf asserted exactly this. 4e950a6 flipped it to route equality
        // when it added the coop8 bf16 build, which made the test assert a
        // property the whitelist contradicts; it fails on any device whose
        // fp16 route is a coopmat one.)
        const bool bf16_route_ok =
            r.route.rfind("coopmat", 0) != 0 &&
            r.route.rfind("coopvec", 0) != 0;
        EXPECT_TRUE(bf16_route_ok)
            << c.why << ": bf16 took a co-operative-matrix route that has no "
            << "bf16 build (got \"" << r.route << "\", fp16 \"" << want
            << "\") b=" << c.batch << " m=" << c.m << " k=" << c.k
            << " n=" << c.n << " transB=" << (c.transB ? 1 : 0);
        // When fp16 stays off the coopmat family too, the two must agree --
        // that part of the old assertion was meaningful and is kept.
        if (want.rfind("coopmat", 0) != 0) {
            EXPECT_TRUE(same_16bit_route(r.route, want))
                << c.why << ": neither dtype may take a coopmat route, so the "
                << "bf16 and fp16 routes must match (bf16 \"" << r.route
                << "\", fp16 \"" << want << "\")";
        }
        if (apple && std::string(c.why).find("coop8") != std::string::npos) {
            EXPECT_EQ(r.route, "coop8") << c.why;
        }
        std::vector<double> ref, mag;
        mm_ref(c.batch, 1, c.m, c.k, c.n, c.transB, av, bv, &ref, &mag);
        double worst = 0;
        const int bad = count_bad_mm(r.y, ref, mag, 8e-3, 0.03, 2e-3, &worst);
        EXPECT_EQ(bad, 0) << c.why << " (route " << r.route << ") m=" << c.m
                          << " k=" << c.k << " n=" << c.n << " worst/tol "
                          << worst;
        LOG_INFO("bf16 MatMul %s: route %s (fp16 %s), worst err/tol %g", c.why,
                 r.route.c_str(), want.c_str(), worst);
    }
}

// int8 weight-only MatMul under a bf16 activation: [A bf16, W int8, s fp32].
// The byte B is decoded to fp32 (or staged as exact halves on coop8) and the
// per-column scale applied in fp32, so the result must match the fp64
// reference of A @ (q * s) as tightly as the bf16 MatMul above -- including A
// rows past fp16's range, which a half stage would clamp.
TEST(Bf16ActivationTest, MatMulInt8WeightMatchesFp32) {
    Env e;
    struct Case {
        int m, k, n;
        bool transB, outliers;
        const char *why;
    };
    const std::vector<Case> cases = {
        {1, 512, 256, false, false, "decode: split-K GEMV"},
        {1, 1024, 4096, false, true, "decode: WIDE split-K GEMV"},
        {1, 512, 256, true, false, "decode GEMV, transB"},
        {3, 64, 12, false, false, "even N, K < 256"},
        {2, 64, 12, true, false, "even N, transB"},
        {20, 128, 96, false, true, "64x64 SIMT tile"},
        {20, 128, 96, true, true, "64x64 SIMT tile, transB"},
        {32, 512, 256, true, true, "text rows, transB"},
        {130, 256, 192, false, true, "M > 128"},
        {512, 256, 1024, false, true, "GEMM, outliers"},
        {256, 512, 1024, true, true, "GEMM, transB, outliers"},
        {4, 64, 7, false, false, "odd N"},
    };
    // VKOP_TEST_INT8_FP16=1: the same cases with fp16 activations (control).
    const bool ctl = std::getenv("VKOP_TEST_INT8_FP16") != nullptr;
    const char *c8env = std::getenv("VKOP_COOP8");
    const bool apple = vkop::core::device_supports_apple_coop8(
                           e.dev->device_traits()) &&
                       (c8env == nullptr || std::atoi(c8env) != 0);
    for (const Case &c : cases) {
        const std::vector<int> ashape{c.m, c.k};
        const std::vector<int> bshape =
            c.transB ? std::vector<int>{c.n, c.k} : std::vector<int>{c.k, c.n};
        auto av = bf16_values(numel(ashape), 71 + c.m);
        if (c.outliers && !ctl) {
            for (int r : {0, 3, 70, 129, 300, 511}) {
                if (r >= c.m) continue;
                const float v = (r & 1 ? -1.0F : 1.0F) * 9.0e4F * float(1 + r % 7);
                av[static_cast<size_t>(r) * c.k + (r * 37 + 5) % c.k] =
                    bf16_to_float(float_to_bf16(v));
            }
        }
        // int8 codes over the whole range and a per-column scale spread over
        // two decades, so a scale applied to the wrong column shows.
        std::vector<int8_t> q(numel(bshape));
        uint32_t st = 977u + static_cast<uint32_t>(c.n);
        for (auto &v : q) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<int8_t>(static_cast<int>(st >> 24) % 255 - 127);
        }
        std::vector<float> sc(c.n);
        for (int j = 0; j < c.n; ++j)
            sc[j] = 1e-3F * std::pow(10.0F, 2.0F * float(j % 17) / 16.0F);
        std::vector<float> bv(q.size());
        for (int kk = 0; kk < c.k; ++kk)
            for (int j = 0; j < c.n; ++j) {
                const size_t idx = c.transB ? static_cast<size_t>(j) * c.k + kk
                                            : static_cast<size_t>(kk) * c.n + j;
                bv[idx] = float(q[idx]) * sc[j];
            }

        auto a = half_in(e, !ctl, ashape, av);
        auto w = std::make_shared<Tensor<int8_t>>(bshape);
        w->fillToCPU(q);
        w->as_storage_buffer(e.dev);
        w->copyToGPU(e.cmdpool);
        auto s = std::make_shared<Tensor<float>>(std::vector<int>{c.n});
        s->fillToCPU(sc);
        s->as_storage_buffer(e.dev);
        s->copyToGPU(e.cmdpool);
        auto y = out<uint16_t>(e, {c.m, c.n},
                               ctl ? ElemKind::kFloat16 : ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, ctl ? 1 : 2,
                          {{"transB", c.transB ? "1" : "0"}});
        op->onExecute({a, w, s}, {y}, 0);
        submit(e, op.get());
        const auto got = read_half(e, !ctl, y);

        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, c.n, c.transB, av, bv, &ref, &mag);
        double worst = 0;
        const int bad = count_bad_mm(got, ref, mag, 8e-3, 0.03, 2e-3, &worst);
        EXPECT_EQ(bad, 0) << c.why << " (route " << op->route_tag() << ") m="
                          << c.m << " k=" << c.k << " n=" << c.n
                          << " worst/tol " << worst;
        // Apple: a [K, N] int8 B of a coop8 shape must really reach coop8
        // under a bf16 activation (its int8 stage is what this covers).
        if (apple && !ctl && !c.transB && c.m >= 64 && c.n % 64 == 0 &&
            c.k % 16 == 0) {
            EXPECT_EQ(op->route_tag(), "coop8") << c.why;
        }
        LOG_INFO("bf16 x int8 MatMul %s: route %s, worst err/tol %g", c.why,
                 op->route_tag().c_str(), worst);
    }
}

// int4 weight-only MatMul under a bf16 activation: [A bf16, W int4 [K, N]
// (two signed nibbles per byte, low first), s fp32 [K/group, N]].
TEST(Bf16ActivationTest, MatMulInt4WeightMatchesFp32) {
    Env e;
    const bool ctl = std::getenv("VKOP_TEST_INT8_FP16") != nullptr;
    const char *c8env = std::getenv("VKOP_COOP8");
    const bool apple = vkop::core::device_supports_apple_coop8(
                           e.dev->device_traits()) &&
                       (c8env == nullptr || std::atoi(c8env) != 0);
    struct Case {
        int m, k, n, group;
        bool outliers;
        const char *why;
    };
    const std::vector<Case> cases = {
        {1, 512, 256, 128, false, "decode GEMV"},
        {1, 1024, 4096, 128, true, "decode WIDE GEMV"},
        {3, 256, 64, 64, false, "few rows"},
        {9, 64, 40, 64, true, "native coop ragged row and column"},
        {33, 192, 72, 64, true, "native coop multiple groups and tiles"},
        {32, 512, 256, 128, true, "text rows"},
        {130, 256, 192, 128, true, "M > 128"},
        {512, 512, 1024, 128, true, "GEMM, outliers"},
        {256, 1024, 512, 64, true, "GEMM, group 64"},
    };
    for (const Case &c : cases) {
        auto av = bf16_values(static_cast<size_t>(c.m) * c.k, 91 + c.m);
        if (c.outliers && !ctl) {
            for (int r : {0, 3, 70, 129, 300, 511}) {
                if (r >= c.m) continue;
                av[static_cast<size_t>(r) * c.k + (r * 37 + 5) % c.k] =
                    bf16_to_float(float_to_bf16((r & 1 ? -1.0F : 1.0F) * 9.0e4F));
            }
        }
        const int ng = c.k / c.group;
        std::vector<int> code(static_cast<size_t>(c.k) * c.n);
        uint32_t st = 1234u + static_cast<uint32_t>(c.n);
        for (auto &v : code) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<int>(st >> 24) % 16 - 8;  // [-8, 7]
        }
        std::vector<float> sc(static_cast<size_t>(ng) * c.n);
        for (size_t i = 0; i < sc.size(); ++i)
            sc[i] = 1e-3F * std::pow(10.0F, float(i % 13) / 12.0F);
        std::vector<float> bv(code.size());
        for (int kk = 0; kk < c.k; ++kk)
            for (int j = 0; j < c.n; ++j)
                bv[static_cast<size_t>(kk) * c.n + j] =
                    float(code[static_cast<size_t>(kk) * c.n + j]) *
                    sc[static_cast<size_t>(kk / c.group) * c.n + j];
        std::vector<int8_t> bytes(code.size() / 2);
        for (size_t i = 0; i < code.size(); i += 2)
            bytes[i / 2] = static_cast<int8_t>((code[i] & 0xF) | ((code[i + 1] & 0xF) << 4));

        auto a = half_in(e, !ctl, {c.m, c.k}, av);
        auto w = std::make_shared<Tensor<int8_t>>(std::vector<int>{c.k, c.n});
        w->set_elem_kind(ElemKind::kInt4);
        w->set_payload_bytes(static_cast<int>(bytes.size()));
        w->fillToCPU(bytes);
        w->as_storage_buffer(e.dev);
        w->copyToGPU(e.cmdpool);
        auto s = std::make_shared<Tensor<float>>(std::vector<int>{ng * c.n});
        s->fillToCPU(sc);
        s->as_storage_buffer(e.dev);
        s->copyToGPU(e.cmdpool);
        auto y = out<uint16_t>(e, {c.m, c.n},
                               ctl ? ElemKind::kFloat16 : ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, ctl ? 1 : 2, {{"transB", "0"}});
        op->onExecute({a, w, s}, {y}, 0);
        submit(e, op.get());
        const auto got = read_half(e, !ctl, y);
        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, c.n, false, av, bv, &ref, &mag);
        double worst = 0;
        const int bad = count_bad_mm(got, ref, mag, 8e-3, 0.03, 2e-3, &worst);
        EXPECT_EQ(bad, 0) << c.why << " (route " << op->route_tag() << ") m="
                          << c.m << " k=" << c.k << " n=" << c.n
                          << " worst/tol " << worst;
        if (apple && !ctl && c.m >= 64 && c.n % 64 == 0 && c.k % 16 == 0) {
            EXPECT_EQ(op->route_tag(), "coop8") << c.why;
        }
        if (!ctl && c.group == 64 && c.m > 8 &&
            std::getenv("VKOP_TEST_BF16_COOP_REQUIRED") != nullptr) {
            EXPECT_EQ(op->route_tag(), "bf16_w4_coop") << c.why;
        }
        LOG_INFO("bf16 x int4 MatMul %s: route %s, worst err/tol %g", c.why,
                 op->route_tag().c_str(), worst);
    }
}

// uint4 and nf4 weight-only MatMul under a bf16 activation, same contract as
// the int4 test above: [A bf16, W [K, N] (two nibbles per byte, low first),
// s fp32 [K/group, N]]. Only the decode differs -- uint4 reads the nibble as
// an unsigned [0, 15] value, nf4 as an index into the 16-value codebook -- and
// matmul.comp tags the format itself (w4_at / w4_lut / W4_WIDE_GROUPS) while
// the CUDA arms pick GemmDType::kUint4 / kNf4, so the gate's allow-list is the
// only thing that decides whether they run at all.
static const float kNf4Codebook[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
    0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
    0.7229568362236023f, 1.0f};

void run_bf16_w4_nibble(ElemKind kind, const char *name) {
    Env e;
    const bool ctl = std::getenv("VKOP_TEST_INT8_FP16") != nullptr;
    struct Case {
        int m, k, n, group;
        bool outliers;
        const char *why;
    };
    const std::vector<Case> cases = {
        {1, 512, 256, 128, false, "decode GEMV"},
        {1, 1024, 4096, 128, true, "decode WIDE GEMV"},
        {3, 256, 64, 64, false, "few rows"},
        {9, 64, 40, 64, true, "ragged row and column"},
        {33, 192, 72, 64, true, "multiple groups and tiles"},
        {32, 512, 256, 128, true, "text rows"},
        {130, 256, 192, 128, true, "M > 128"},
        {512, 512, 1024, 128, true, "GEMM, outliers"},
        {256, 1024, 512, 64, true, "GEMM, group 64"},
    };
    for (const Case &c : cases) {
        auto av = bf16_values(static_cast<size_t>(c.m) * c.k, 91 + c.m);
        if (c.outliers && !ctl) {
            for (int r : {0, 3, 70, 129, 300, 511}) {
                if (r >= c.m) continue;
                av[static_cast<size_t>(r) * c.k + (r * 37 + 5) % c.k] =
                    bf16_to_float(float_to_bf16((r & 1 ? -1.0F : 1.0F) * 9.0e4F));
            }
        }
        const int ng = c.k / c.group;
        // Codes in code space; both formats use all 16 levels (uint4 as a
        // value in [0, 15], nf4 as a codebook index).
        std::vector<int> code(static_cast<size_t>(c.k) * c.n);
        uint32_t st = 1234u + static_cast<uint32_t>(c.n);
        for (auto &v : code) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<int>(st >> 24) % 16;
        }
        std::vector<float> sc(static_cast<size_t>(ng) * c.n);
        for (size_t i = 0; i < sc.size(); ++i)
            sc[i] = 1e-3F * std::pow(10.0F, float(i % 13) / 12.0F);
        auto dequant = [&](int q) {
            return kind == ElemKind::kNF4 ? kNf4Codebook[q] : float(q);
        };
        std::vector<float> bv(code.size());
        for (int kk = 0; kk < c.k; ++kk)
            for (int j = 0; j < c.n; ++j) {
                const size_t i = static_cast<size_t>(kk) * c.n + j;
                bv[i] = dequant(code[i]) * sc[static_cast<size_t>(kk / c.group) * c.n + j];
            }
        std::vector<int8_t> bytes(code.size() / 2);
        for (size_t i = 0; i < code.size(); i += 2)
            bytes[i / 2] = static_cast<int8_t>((code[i] & 0xF) | ((code[i + 1] & 0xF) << 4));

        auto a = half_in(e, !ctl, {c.m, c.k}, av);
        auto w = std::make_shared<Tensor<int8_t>>(std::vector<int>{c.k, c.n});
        w->set_elem_kind(kind);
        w->set_payload_bytes(static_cast<int>(bytes.size()));
        w->fillToCPU(bytes);
        w->as_storage_buffer(e.dev);
        w->copyToGPU(e.cmdpool);
        auto s = std::make_shared<Tensor<float>>(std::vector<int>{ng * c.n});
        s->fillToCPU(sc);
        s->as_storage_buffer(e.dev);
        s->copyToGPU(e.cmdpool);
        auto y = out<uint16_t>(e, {c.m, c.n},
                               ctl ? ElemKind::kFloat16 : ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, ctl ? 1 : 2, {{"transB", "0"}});
        op->onExecute({a, w, s}, {y}, 0);
        submit(e, op.get());
        const auto got = read_half(e, !ctl, y);
        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, c.n, false, av, bv, &ref, &mag);
        double worst = 0;
        const int bad = count_bad_mm(got, ref, mag, 8e-3, 0.03, 2e-3, &worst);
        EXPECT_EQ(bad, 0) << c.why << " (route " << op->route_tag() << ") m="
                          << c.m << " k=" << c.k << " n=" << c.n
                          << " worst/tol " << worst;
        LOG_INFO("bf16 x %s MatMul %s: route %s, worst err/tol %g", name, c.why,
                 op->route_tag().c_str(), worst);
    }
}

TEST(Bf16ActivationTest, MatMulNf4WeightMatchesFp32) {
    run_bf16_w4_nibble(ElemKind::kNF4, "nf4");
}

TEST(Bf16ActivationTest, MatMulUint4WeightMatchesFp32) {
    run_bf16_w4_nibble(ElemKind::kUint4, "uint4");
}

// The SwiGLU fold on a 4-bit [K, 2*N_up] weight (group scale) beside a bf16
// activation: the MiniMax-H3 fc1 form (its weight rows pre-interleaved by the
// exporter). The B stage is the same format-aware decode as the plain product,
// so all three nibble formats ride it; only int4 has a coop8 arm (coop8_eligible
// excludes nf4/uint4), the others take the SIMT tile.
void run_bf16_w4_swiglu(ElemKind kind, const char *name) {
    Env e;
    struct Case {
        int m, k, nup;
        const char *why;
    } cases[] = {{256, 512, 512, "coop8 epilogue"},
                 {1, 1024, 2048, "decode WIDE GEMV epilogue"},
                 {20, 256, 48, "tile + swiglu_pack"}};
    const int group = 128;
    for (const Case &c : cases) {
        const int n = 2 * c.nup, ng = c.k / group;
        auto av = bf16_values(static_cast<size_t>(c.m) * c.k, 191 + c.m);
        std::vector<int> code(static_cast<size_t>(c.k) * n);
        uint32_t st = 4321u + static_cast<uint32_t>(n);
        for (auto &v : code) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<int>(st >> 24) % 16;
        }
        std::vector<float> sc(static_cast<size_t>(ng) * n);
        for (size_t i = 0; i < sc.size(); ++i)
            sc[i] = 2e-3F * std::pow(10.0F, float(i % 11) / 10.0F);
        auto dequant = [&](int q) {
            // int4's nibble is a two's-complement value; uint4 reads it as an
            // unsigned [0, 15] level; nf4 as a codebook index.
            if (kind == ElemKind::kNF4) return kNf4Codebook[q];
            if (kind == ElemKind::kInt4) return float(q >= 8 ? q - 16 : q);
            return float(q);
        };
        std::vector<float> bv(code.size());
        for (int kk = 0; kk < c.k; ++kk)
            for (int j = 0; j < n; ++j) {
                const size_t i = static_cast<size_t>(kk) * n + j;
                bv[i] = dequant(code[i]) * sc[static_cast<size_t>(kk / group) * n + j];
            }
        std::vector<int8_t> bytes(code.size() / 2);
        for (size_t i = 0; i < code.size(); i += 2)
            bytes[i / 2] = static_cast<int8_t>((code[i] & 0xF) | ((code[i + 1] & 0xF) << 4));
        auto a = half_in(e, true, {c.m, c.k}, av);
        auto w = std::make_shared<Tensor<int8_t>>(std::vector<int>{c.k, n});
        w->set_elem_kind(kind);
        w->set_payload_bytes(static_cast<int>(bytes.size()));
        w->fillToCPU(bytes);
        w->as_storage_buffer(e.dev);
        w->copyToGPU(e.cmdpool);
        auto s = std::make_shared<Tensor<float>>(std::vector<int>{ng * n});
        s->fillToCPU(sc);
        s->as_storage_buffer(e.dev);
        s->copyToGPU(e.cmdpool);
        auto y = out<uint16_t>(e, {c.m, c.nup}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, 2, {{"transB", "0"}, {"swiglu", "1"}});
        op->onExecute({a, w, s}, {y}, 0);
        submit(e, op.get());
        const auto got = read_half(e, true, y);
        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, n, false, av, bv, &ref, &mag);
        std::vector<double> h(static_cast<size_t>(c.m) * c.nup);
        for (int i = 0; i < c.m; ++i)
            for (int j = 0; j < c.nup; ++j) {
                const int oct = j / 4, q = j % 4;
                const double g = ref[static_cast<size_t>(i) * n + oct * 8 + q];
                const double u = ref[static_cast<size_t>(i) * n + oct * 8 + 4 + q];
                h[static_cast<size_t>(i) * c.nup + j] = g / (1.0 + std::exp(-g)) * u;
            }
        double worst = 0;
        EXPECT_EQ(count_bad(got, h, 2.5e-2, 0.05, &worst), 0)
            << c.why << " (route " << op->route_tag() << ") worst " << worst;
        LOG_INFO("bf16 x %s SwiGLU %s: route %s, worst %g", name, c.why,
                 op->route_tag().c_str(), worst);
    }
}

TEST(Bf16ActivationTest, MatMulInt4SwigluMatchesFp32) {
    run_bf16_w4_swiglu(ElemKind::kInt4, "int4");
}

TEST(Bf16ActivationTest, MatMulNf4SwigluMatchesFp32) {
    run_bf16_w4_swiglu(ElemKind::kNF4, "nf4");
}

TEST(Bf16ActivationTest, MatMulUint4SwigluMatchesFp32) {
    run_bf16_w4_swiglu(ElemKind::kUint4, "uint4");
}

// The CUDA bridge's 4-bit SwiGLU epilogue (vkop_gemm_int4_bf16_swiglu_swz):
// a large m reaches the cp.async nibble kernel, whose store applies
// silu(g)*u on the gate/up octets and writes the folded [m, N/2] output.
// The kernel's split-K path keeps accumulating the full product plane and
// applies the activation once in the last split.
TEST(Bf16ActivationTest, MatMulInt4SwigluCudaRoute) {
    Env e;
    if (!vkop::cuda::gemm_swiglu_available(e.dev.get(),
                                           vkop::cuda::GemmDType::kInt4,
                                           /*act_bf16=*/true)) {
        GTEST_SKIP() << "CUDA 4-bit swiglu entry not available";
    }
    struct Case {
        int m, k, nup;
        const char *why;
    } cases[] = {{256, 512, 256, "cuda nibble swiglu"},
                 {20, 1024, 128, "cuda nibble swiglu small M"}};
    const int group = 64;
    for (const Case &c : cases) {
        const int n = 2 * c.nup, ng = c.k / group;
        auto av = bf16_values(static_cast<size_t>(c.m) * c.k, 291 + c.m);
        std::vector<int> code(static_cast<size_t>(c.k) * n);
        uint32_t st = 5321u + static_cast<uint32_t>(n);
        for (auto &v : code) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<int>(st >> 24) % 16;
        }
        std::vector<float> sc(static_cast<size_t>(ng) * n);
        for (size_t i = 0; i < sc.size(); ++i)
            sc[i] = 2e-3F * std::pow(10.0F, float(i % 11) / 10.0F);
        auto dequant = [&](int q) {
            return float(q >= 8 ? q - 16 : q);
        };
        std::vector<float> bv(code.size());
        for (int kk = 0; kk < c.k; ++kk)
            for (int j = 0; j < n; ++j) {
                const size_t i = static_cast<size_t>(kk) * n + j;
                bv[i] = dequant(code[i]) * sc[static_cast<size_t>(kk / group) * n + j];
            }
        std::vector<int8_t> bytes(code.size() / 2);
        for (size_t i = 0; i < code.size(); i += 2)
            bytes[i / 2] = static_cast<int8_t>((code[i] & 0xF) | ((code[i + 1] & 0xF) << 4));
        auto a = half_in(e, true, {c.m, c.k}, av);
        auto w = std::make_shared<Tensor<int8_t>>(std::vector<int>{c.k, n});
        w->set_elem_kind(ElemKind::kInt4);
        w->set_payload_bytes(static_cast<int>(bytes.size()));
        w->fillToCPU(bytes);
        w->as_storage_buffer(e.dev);
        w->copyToGPU(e.cmdpool);
        auto s = std::make_shared<Tensor<float>>(std::vector<int>{ng * n});
        s->fillToCPU(sc);
        s->as_storage_buffer(e.dev);
        s->copyToGPU(e.cmdpool);
        auto y = out<uint16_t>(e, {c.m, c.nup}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, 2, {{"transB", "0"}, {"swiglu", "1"}});
        op->onExecute({a, w, s}, {y}, 0);
        submit(e, op.get());
        const auto got = read_half(e, true, y);
        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, n, false, av, bv, &ref, &mag);
        std::vector<double> h(static_cast<size_t>(c.m) * c.nup);
        for (int i = 0; i < c.m; ++i)
            for (int j = 0; j < c.nup; ++j) {
                const int oct = j / 4, q = j % 4;
                // The unfused H3 graph writes the fc1 product as bf16 and the
                // FusedElemwise reads the bf16 gate/up; the CUDA epilogue
                // rounds both the same way before silu.
                double g = ref[static_cast<size_t>(i) * n + oct * 8 + q];
                double u = ref[static_cast<size_t>(i) * n + oct * 8 + 4 + q];
                g = static_cast<double>(vkop::core::bf16_to_float(
                    static_cast<uint16_t>(vkop::core::float_to_bf16(
                        static_cast<float>(g)))));
                u = static_cast<double>(vkop::core::bf16_to_float(
                    static_cast<uint16_t>(vkop::core::float_to_bf16(
                        static_cast<float>(u)))));
                h[static_cast<size_t>(i) * c.nup + j] = g / (1.0 + std::exp(-g)) * u;
            }
        double worst = 0;
        // Round the reference's final result to bf16 as well (the output
        // type): the remaining difference is the last-bit rounding of the
        // bf16 store plus fp32 vs double exp.
        for (double &v : h)
            v = static_cast<double>(bf16_to_float(float_to_bf16(
                static_cast<float>(v))));
        EXPECT_EQ(count_bad(got, h, 2.5e-2, 0.05, &worst), 0)
            << c.why << " (route " << op->route_tag() << ") worst " << worst;
        EXPECT_EQ(op->route_tag().rfind("cuda_int4_sw", 0), 0)
            << c.why << ": expected the CUDA swiglu route, got "
            << op->route_tag();
        LOG_INFO("bf16 x int4 SwiGLU CUDA %s: route %s, worst %g", c.why,
                 op->route_tag().c_str(), worst);
    }
}

// MatMul(x [rows, 256], H) with hadamard=256 (the converter's tag for a B
// that IS the normalized regular Hadamard, MiniMax-H3 ConvRot) runs the fast
// transform hadamard256.comp; it must equal the GEMM it replaces.
TEST(Bf16ActivationTest, MatMulHadamard256MatchesGemm) {
    Env e;
    const float h4[4][4] = {{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}};
    std::vector<float> H(256 * 256);
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 256; ++j) {
            float v = 1.0F / 16.0F;
            for (int d = 0; d < 4; ++d)
                v *= h4[(i >> (2 * d)) & 3][(j >> (2 * d)) & 3];
            H[static_cast<size_t>(i) * 256 + j] = v;
        }
    for (int rows : {1, 3, 1000}) {
        auto av = bf16_values(static_cast<size_t>(rows) * 256, 301 + rows);
        for (size_t i = 5; i < av.size(); i += 97)
            av[i] = bf16_to_float(float_to_bf16(av[i] * 3.0e4F));
        std::vector<double> ref(static_cast<size_t>(rows) * 256, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < 256; ++i) {
                const double x = av[static_cast<size_t>(r) * 256 + i];
                for (int j = 0; j < 256; ++j)
                    ref[static_cast<size_t>(r) * 256 + j] += x * H[static_cast<size_t>(i) * 256 + j];
            }
        auto run = [&](bool tag) {
            auto a = half_in(e, true, {rows, 256}, av);
            auto b = half_in(e, true, {256, 256}, H);
            auto y = out<uint16_t>(e, {rows, 256}, ElemKind::kBFloat16);
            Attrs at{{"transB", "0"}};
            if (tag) at["hadamard"] = "256";
            auto op = make_op(e, OpType::MATMUL, 2, at);
            op->onExecute({a, b}, {y}, 0);
            submit(e, op.get());
            return std::make_pair(read_half(e, true, y), op->route_tag());
        };
        const auto fast = run(true);
        const auto gemm = run(false);
        EXPECT_EQ(fast.second, "hadamard") << rows;
        double worst = 0;
        EXPECT_EQ(count_bad(fast.first, ref, 1e-2, 1e-2, &worst), 0)
            << "rows " << rows << " worst " << worst;
        std::vector<double> g(gemm.first.begin(), gemm.first.end());
        EXPECT_EQ(count_bad(fast.first, g, 1.6e-2, 1e-2, &worst), 0)
            << "rows " << rows << " vs GEMM (" << gemm.second << ") worst " << worst;
    }
}

// NVFP4 weight-only MatMul under a bf16 activation: [A bf16, W e2m1 [K, N]
// (low nibble first), s e4m3 [K/16, N], g fp32 [1]] -- the form
// PreQuantizedWeights folds a ModelOpt/ComfyUI NVFP4 Linear into.
TEST(Bf16ActivationTest, MatMulNvfp4WeightMatchesFp32) {
    Env e;
    const bool ctl = std::getenv("VKOP_TEST_INT8_FP16") != nullptr;
    static const float kE2M1[16] = {0.f,  0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    auto e4m3 = [](uint8_t b) {
        const int sgn = b >> 7, ex = (b >> 3) & 15, man = b & 7;
        const float v = ex == 0 ? std::ldexp(man / 8.0F, -6)
                                : std::ldexp(1.0F + man / 8.0F, ex - 7);
        return sgn ? -v : v;
    };
    struct Case {
        int m, k, n;
        bool outliers;
        const char *why;
    };
    const std::vector<Case> cases = {
        {1, 512, 256, false, "decode GEMV"},
        {1, 1024, 4096, true, "decode WIDE GEMV"},
        {11, 512, 256, true, "text rows"},
        {53, 1024, 512, true, "prompt rows"},
        {130, 256, 192, true, "M > 128"},
    };
    for (const Case &c : cases) {
        auto av = bf16_values(static_cast<size_t>(c.m) * c.k, 111 + c.m);
        if (c.outliers && !ctl) {
            for (int r : {0, 3, 70, 129}) {
                if (r >= c.m) continue;
                av[static_cast<size_t>(r) * c.k + (r * 37 + 5) % c.k] =
                    bf16_to_float(float_to_bf16((r & 1 ? -1.0F : 1.0F) * 9.0e4F));
            }
        }
        const int nb = c.k / 16;
        std::vector<uint8_t> code(static_cast<size_t>(c.k) * c.n), sb(static_cast<size_t>(nb) * c.n);
        uint32_t st = 4321u + static_cast<uint32_t>(c.n);
        for (auto &v : code) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<uint8_t>(st >> 28);
        }
        for (auto &v : sb) {  // positive normal e4m3, exponents 3..10
            st = st * 1664525u + 1013904223u;
            v = static_cast<uint8_t>(((3 + (st >> 29)) << 3) | ((st >> 24) & 7));
        }
        const float g = 1.0F / 2048.0F;
        std::vector<float> bv(code.size());
        for (int kk = 0; kk < c.k; ++kk)
            for (int j = 0; j < c.n; ++j) {
                const size_t i = static_cast<size_t>(kk) * c.n + j;
                bv[i] = kE2M1[code[i]] * e4m3(sb[static_cast<size_t>(kk / 16) * c.n + j]) * g;
            }
        std::vector<int8_t> bytes(code.size() / 2);
        for (size_t i = 0; i < code.size(); i += 2)
            bytes[i / 2] = static_cast<int8_t>(code[i] | (code[i + 1] << 4));

        auto a = half_in(e, !ctl, {c.m, c.k}, av);
        auto w = std::make_shared<Tensor<int8_t>>(std::vector<int>{c.k, c.n});
        w->set_elem_kind(ElemKind::kFloat4E2M1);
        w->set_payload_bytes(static_cast<int>(bytes.size()));
        w->fillToCPU(bytes);
        w->as_storage_buffer(e.dev);
        w->copyToGPU(e.cmdpool);
        auto s = std::make_shared<Tensor<int8_t>>(std::vector<int>{nb * c.n});
        s->set_elem_kind(ElemKind::kFloat8E4M3FN);
        s->fillToCPU(std::vector<int8_t>(sb.begin(), sb.end()));
        s->as_storage_buffer(e.dev);
        s->copyToGPU(e.cmdpool);
        auto gt = std::make_shared<Tensor<float>>(std::vector<int>{1});
        gt->fillToCPU(std::vector<float>{g});
        gt->as_storage_buffer(e.dev);
        gt->copyToGPU(e.cmdpool);
        auto y = out<uint16_t>(e, {c.m, c.n},
                               ctl ? ElemKind::kFloat16 : ElemKind::kBFloat16);
        auto op = make_op(e, OpType::MATMUL, ctl ? 1 : 2, {{"transB", "0"}});
        op->onExecute({a, w, s, gt}, {y}, 0);
        submit(e, op.get());
        const auto got = read_half(e, !ctl, y);
        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, c.n, false, av, bv, &ref, &mag);
        double worst = 0;
        const int bad = count_bad_mm(got, ref, mag, 8e-3, 0.03, 2e-3, &worst);
        EXPECT_EQ(bad, 0) << c.why << " (route " << op->route_tag() << ") m="
                          << c.m << " k=" << c.k << " n=" << c.n
                          << " worst/tol " << worst;
        LOG_INFO("bf16 x nvfp4 MatMul %s: route %s, worst err/tol %g", c.why,
                 op->route_tag().c_str(), worst);
    }
}

// The 512-lane split-K builds are opt-in (VKOP_KSPLIT512=1, read once per
// process), so this only runs in a process started with it.
TEST(Bf16ActivationTest, MatMulKsplit512MatchesFp32) {
    if (!vkop::core::matmul_knobs().ksplit512_enabled) {
        GTEST_SKIP() << "run with VKOP_KSPLIT512=1";
    }
    Env e;
    struct Case {
        int m, k, n;
    } cases[] = {{1, 2048, 256}, {1, 2048, 4096}, {2, 1024, 512}};
    for (const Case &c : cases) {
        auto av = bf16_values(c.m * c.k, 61);
        auto bv = bf16_values(c.k * c.n, 62);
        add_outliers(&av, c.m, c.k, {0}, &bv, c.n, false, {3});
        const MMRun r = run_matmul(e, true, {c.m, c.k}, av, {c.k, c.n}, bv,
                                   {c.m, c.n}, {});
        EXPECT_NE(r.route.find("512"), std::string::npos) << r.route;
        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, c.n, false, av, bv, &ref, &mag);
        double worst = 0;
        EXPECT_EQ(count_bad_mm(r.y, ref, mag, 8e-3, 0.03, 2e-3, &worst), 0)
            << "route " << r.route << " worst/tol " << worst;
    }
}

// The attention QK^T epilogue: out = acc * scale + bias, with a bf16 bias
// carrying finfo(bf16).min and -inf. The fp16 decode of the bias read those as
// NaN; now -inf stays -inf and finfo.min stays finite.
TEST(Bf16ActivationTest, MatMulEpiBiasBf16Mask) {
    Env e;
    struct Case {
        int heads, m, k, n;
        bool transB;
    } cases[] = {{2, 4, 64, 8, true},    {2, 20, 128, 96, true},
                 {2, 3, 64, 7, true},    {4, 1, 512, 64, true},
                 {2, 70, 64, 128, false}};
    for (const Case &c : cases) {
        const int B = 1;
        const int batch = B * c.heads;
        const std::vector<int> ashape{batch, c.m, c.k};
        const std::vector<int> bshape = c.transB
                                            ? std::vector<int>{batch, c.n, c.k}
                                            : std::vector<int>{batch, c.k, c.n};
        const std::vector<int> yshape{batch, c.m, c.n};
        const std::vector<int> biasshape{B, c.m, c.n};
        auto av = bf16_values(numel(ashape), 71);
        auto bv = bf16_values(numel(bshape), 72);
        std::vector<float> bias = bf16_values(numel(biasshape), 73);
        for (int i = 0; i < c.m; ++i)
            for (int j = 0; j < c.n; ++j) {
                float &v = bias[static_cast<size_t>(i) * c.n + j];
                if (j > i + c.n / 2) v = kBf16Min;      // causal-style
                if (i == c.m - 1 && j % 3 == 0) v = kNegInf;
            }
        const float scale = 0.125F;
        const Attrs attrs{{"transB", c.transB ? "1" : "0"},
                          {"epi_bias", "1"},
                          {"epi_scale", std::to_string(scale)}};
        const std::string want = fp16_route(e, ashape, bshape, yshape, attrs, &biasshape);
        const MMRun r = run_matmul(e, true, ashape, av, bshape, bv, yshape,
                                   attrs, &biasshape, &bias);
        EXPECT_EQ(r.route, want);
        std::vector<double> ref, mag;
        // B is per-batch here (bbatch = batch).
        mm_ref(batch, batch, c.m, c.k, c.n, c.transB, av, bv, &ref, &mag);
        int bad = 0;
        for (int bt = 0; bt < batch; ++bt)
            for (int i = 0; i < c.m; ++i)
                for (int j = 0; j < c.n; ++j) {
                    const size_t o = (static_cast<size_t>(bt) * c.m + i) * c.n + j;
                    const double bb = bias[static_cast<size_t>(i) * c.n + j];
                    const double want_v = ref[o] * scale + bb;
                    const float got = r.y[o];
                    bool ok;
                    if (std::isinf(want_v)) {
                        ok = std::isinf(got) && got < 0;
                    } else {
                        ok = std::fabs(got - want_v) <=
                             8e-3 * std::fabs(want_v) + 0.02 + 2e-3 * mag[o] * scale;
                    }
                    if (!ok && bad++ < 5)
                        ADD_FAILURE() << "epi_bias (route " << r.route << ") at "
                                      << bt << "," << i << "," << j << ": got "
                                      << got << " want " << want_v;
                }
        EXPECT_EQ(bad, 0) << "route " << r.route << " m=" << c.m << " n=" << c.n;
        LOG_INFO("bf16 MatMul epi_bias m=%d n=%d: route %s", c.m, c.n,
                 r.route.c_str());
    }
}

// The fused QK^T + scale + bias + softmax row kernel (attn_softmax). Head 0's
// rows mix real scores, finfo(bf16).min and -inf; head 1's bias masks every
// column with finfo.min, whose reference softmax is uniform (all scores equal
// once the mask swamps them) -- the old -1e30 running max gave zeros there.
TEST(Bf16ActivationTest, MatMulAttnSoftmaxBf16Mask) {
    Env e;
    const int B = 2, H = 2, m = 1, k = 64, n = 128;
    const int batch = B * H;
    const std::vector<int> ashape{batch, m, k};
    const std::vector<int> bshape{batch, n, k};
    const std::vector<int> yshape{batch, m, n};
    const std::vector<int> biasshape{B, m, n};
    auto av = bf16_values(numel(ashape), 81);
    auto bv = bf16_values(numel(bshape), 82);
    std::vector<float> bias(numel(biasshape), 0.0F);
    for (int j = 0; j < n; ++j) {
        bias[j] = j < 40 ? 0.0F : (j % 2 ? kBf16Min : kNegInf);
        bias[n + j] = kBf16Min;
    }
    const float scale = 0.125F;
    const Attrs attrs{{"transB", "1"},
                      {"epi_bias", "1"},
                      {"epi_scale", std::to_string(scale)},
                      {"attn_softmax", "1"}};
    const std::string want = fp16_route(e, ashape, bshape, yshape, attrs, &biasshape);
    const MMRun r = run_matmul(e, true, ashape, av, bshape, bv, yshape, attrs,
                               &biasshape, &bias);
    EXPECT_EQ(r.route, want);
    EXPECT_EQ(r.route, "attn_softmax");
    std::vector<double> ref, mag;
    mm_ref(batch, batch, m, k, n, true, av, bv, &ref, &mag);
    std::vector<double> sm(ref.size());
    for (int bt = 0; bt < batch; ++bt) {
        const int bb = bt / H;
        std::vector<double> x(n);
        double mx = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < n; ++j) {
            x[j] = ref[static_cast<size_t>(bt) * n + j] * scale +
                   double(bias[static_cast<size_t>(bb) * n + j]);
            // fp32 cannot tell finfo.min + O(1) apart: neither can the GPU.
            x[j] = double(static_cast<float>(x[j]));
            mx = std::max(mx, x[j]);
        }
        double s = 0;
        for (int j = 0; j < n; ++j) s += std::exp(x[j] - mx);
        for (int j = 0; j < n; ++j)
            sm[static_cast<size_t>(bt) * n + j] = std::exp(x[j] - mx) / s;
    }
    double worst = 0;
    EXPECT_EQ(count_bad(r.y, sm, 1.2e-2, 1e-4, &worst), 0)
        << "attn_softmax worst " << worst;
    // The fully masked head: uniform 1/n.
    EXPECT_NEAR(r.y[static_cast<size_t>(2) * n + 5], 1.0 / n, 1e-4);
}

// The SwiGLU gate/up fold: B interleaves Wg and Wu four columns at a time and
// the result is silu(x.Wg) * (x.Wu), [M, N_up]. Each shape reaches a
// different epilogue: the WIDE GEMV's, coop8's, and the scratch +
// matmul_swiglu_pack pass behind the tile.
TEST(Bf16ActivationTest, MatMulSwigluFoldMatchesFp32) {
    Env e;
    struct Case {
        int m, k, nup;
        const char *why;
    } cases[] = {{1, 256, 512, "decode GEMV + swiglu_pack"},
                 {1, 256, 2048, "decode WIDE GEMV epilogue"},
                 {64, 64, 64, "coop8 epilogue"},
                 {20, 128, 48, "tile + swiglu_pack"},
                 {3, 64, 16, "fused + swiglu_pack"}};
    for (const Case &c : cases) {
        const int n = 2 * c.nup;
        auto av = bf16_values(static_cast<size_t>(c.m) * c.k, 91);
        auto bv = bf16_values(static_cast<size_t>(c.k) * n, 92);
        const Attrs attrs{{"swiglu", "1"}};
        const std::string want =
            fp16_route(e, {c.m, c.k}, {c.k, n}, {c.m, c.nup}, attrs);
        const MMRun r = run_matmul(e, true, {c.m, c.k}, av, {c.k, n}, bv,
                                   {c.m, c.nup}, attrs);
        // Same contract as MatMulRoutesMatchFp32: bf16 must not land on a
        // co-operative-matrix route (none of them has a bf16 build), but it
        // does not have to match fp16's route -- fp16 may take coopmat where
        // bf16 takes the tile family.
        EXPECT_TRUE(r.route.rfind("coopmat", 0) != 0 &&
                    r.route.rfind("coopvec", 0) != 0)
            << c.why << ": bf16 took a co-operative-matrix route that has no "
            << "bf16 build (got \"" << r.route << "\", fp16 \"" << want
            << "\") m=" << c.m << " k=" << c.k << " n=" << c.nup;
        if (want.rfind("coopmat", 0) != 0) {
            EXPECT_TRUE(same_16bit_route(r.route, want))
                << c.why << " (bf16 got \"" << r.route << "\", fp16 \"" << want
                << "\") m=" << c.m << " k=" << c.k << " n=" << c.nup;
        }
        std::vector<double> ref, mag;
        mm_ref(1, 1, c.m, c.k, n, false, av, bv, &ref, &mag);
        std::vector<double> h(static_cast<size_t>(c.m) * c.nup);
        for (int i = 0; i < c.m; ++i)
            for (int j = 0; j < c.nup; ++j) {
                const int oct = j / 4, q = j % 4;
                // The kernel rounds the plain product to the output width
                // before the pack pass applies silu on the routes without an
                // epilogue; the reference uses exact products, so allow for it.
                const double g = ref[static_cast<size_t>(i) * n + oct * 8 + q];
                const double u = ref[static_cast<size_t>(i) * n + oct * 8 + 4 + q];
                h[static_cast<size_t>(i) * c.nup + j] = g / (1.0 + std::exp(-g)) * u;
            }
        double worst = 0;
        EXPECT_EQ(count_bad(r.y, h, 2.5e-2, 0.03, &worst), 0)
            << c.why << " (route " << r.route << ") worst " << worst;
        LOG_INFO("bf16 SwiGLU fold %s: route %s", c.why, r.route.c_str());
    }
}

// ----------------------------------------------------------- Attention

namespace bf16act {

// Q [1,H,S,D], K/V [1,Hkv,kv,D], optional mask [1,1,S,kv]; fp64 reference.
// A row whose scores are all -inf has no reference softmax (0/0); the kernels
// store zeros for it, which is what is checked there.
std::vector<double> attn_ref(int H, int Hkv, int S, int D, int kv,
                             const std::vector<float> &q, const std::vector<float> &k,
                             const std::vector<float> &v,
                             const std::vector<float> *mask, float scale,
                             bool causal) {
    const int rep = H / Hkv;
    std::vector<double> y(static_cast<size_t>(H) * S * D, 0.0);
    for (int h = 0; h < H; ++h)
        for (int s = 0; s < S; ++s) {
            std::vector<double> x(kv);
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < kv; ++j) {
                double dot = 0;
                for (int d = 0; d < D; ++d)
                    dot += double(q[(static_cast<size_t>(h) * S + s) * D + d]) *
                           k[(static_cast<size_t>(h / rep) * kv + j) * D + d];
                double sc = dot * scale;
                if (mask) sc += (*mask)[static_cast<size_t>(s) * kv + j];
                sc = double(static_cast<float>(sc)); // the kernels' fp32 sum
                if (causal && j > kv - S + s) sc = -std::numeric_limits<double>::infinity();
                x[j] = sc;
                mx = std::max(mx, sc);
            }
            if (std::isinf(mx)) continue; // all -inf: zeros
            double l = 0;
            for (int j = 0; j < kv; ++j) l += std::exp(x[j] - mx);
            for (int j = 0; j < kv; ++j) {
                const double p = std::exp(x[j] - mx) / l;
                for (int d = 0; d < D; ++d)
                    y[(static_cast<size_t>(h) * S + s) * D + d] +=
                        p * v[(static_cast<size_t>(h / rep) * kv + j) * D + d];
            }
        }
    return y;
}

// A bf16 mask exercising every form: real values, finfo(bf16).min columns,
// -inf columns, one row fully finfo.min (uniform reference) and, when
// `neg_inf_row`, one row fully -inf (zeros).
std::vector<float> attn_mask(int S, int kv, bool neg_inf_row) {
    std::vector<float> m = bf16_values(static_cast<size_t>(S) * kv, 99);
    for (int s = 0; s < S; ++s)
        for (int j = 0; j < kv; ++j) {
            float &x = m[static_cast<size_t>(s) * kv + j];
            if ((j + s) % 7 == 3) x = kBf16Min;
            if ((j + 2 * s) % 11 == 5) x = kNegInf;
            if (s == 1) x = kBf16Min;
            if (neg_inf_row && s == S - 1) x = kNegInf;
        }
    return m;
}

struct AttnRun {
    std::vector<float> y;
    std::string route;
};

} // namespace bf16act

// Row kernel and the tiled (flash) kernel, bf16 Q/K/V/mask/Y. V carries
// entries past fp16's range (outlier channel), so a half stage would clamp
// them; the output then sits past 65504 as well. Each shape is run against the
// fp16 graph's route for the same shape: bf16 takes the same route, including
// the Apple coop8 flash build (-DACT_BF16), which range-scales Q/K/V by powers
// of two before its fp16 staging. `big_qk` also puts Q and K past 65504 (the
// scale shrinks to match, so the scores are unchanged).
TEST(Bf16ActivationTest, AttentionRoutesMatchFp32) {
    Env e;
    struct Case {
        int H, Hkv, S, D, kv;
        bool mask, causal;
        const char *why;
        bool big_qk = false;
    } cases[] = {
        {4, 2, 3, 64, 300, true, false, "row kernel, multi-tile kv"},
        {4, 4, 1, 128, 77, true, false, "row kernel, decode"},
        {16, 8, 128, 64, 128, true, false, "flash"},
        {16, 8, 130, 128, 200, false, true, "flash, causal with a history"},
        {16, 16, 96, 64, 131, true, false, "flash, odd kv mask"},
        {8, 8, 200, 128, 200, false, false, "flash, Q/K past fp16", true},
    };
    for (const Case &c : cases) {
        const float big = c.big_qk ? 4.0e4F : 1.0F;
        const float scale = 1.0F / std::sqrt(static_cast<float>(c.D)) / (big * big);
        auto q = bf16_values(static_cast<size_t>(c.H) * c.S * c.D, 101);
        auto k = bf16_values(static_cast<size_t>(c.Hkv) * c.kv * c.D, 102);
        for (float &x : q) x = bf16_to_float(float_to_bf16(x * big));
        for (float &x : k) x = bf16_to_float(float_to_bf16(x * big));
        auto v = bf16_values(static_cast<size_t>(c.Hkv) * c.kv * c.D, 103);
        for (size_t i = 7; i < v.size(); i += static_cast<size_t>(c.D) * 5)
            v[i] = bf16_to_float(float_to_bf16(1.5e5F));
        std::vector<float> mask = attn_mask(c.S, c.kv, c.S > 2);
        char scale_s[32];
        std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);
        // cuda_attn=0 pins the fp16 run to the Vulkan route so the bf16
        // route comparison below ("bf16 takes the same route as fp16") is not
        // confounded by the CUDA row/flash path that only fp16 can take.
        const Attrs attrs{{"scale", scale_s},
                          {"num_heads", std::to_string(c.H)},
                          {"num_kv_heads", std::to_string(c.Hkv)},
                          {"causal", c.causal ? "1" : "0"},
                          {"cuda_attn", "0"}};
        auto run = [&](bool bf16) {
            std::vector<float> qv = q, kvv = k, vv = v, mv = mask;
            if (!bf16) { // in-range data: only the route matters here
                vv = bf16_values(v.size(), 3);
                qv = bf16_values(q.size(), 101);
                kvv = bf16_values(k.size(), 102);
                for (float &x : mv) x = std::max(x, -65504.0F);
            }
            std::vector<std::shared_ptr<ITensor>> ins{
                half_in(e, bf16, {1, c.H, c.S, c.D}, qv),
                half_in(e, bf16, {1, c.Hkv, c.kv, c.D}, kvv),
                half_in(e, bf16, {1, c.Hkv, c.kv, c.D}, vv)};
            if (c.mask) ins.push_back(half_in(e, bf16, {1, 1, c.S, c.kv}, mv));
            auto y = out<uint16_t>(e, {1, c.H, c.S, c.D},
                                   bf16 ? ElemKind::kBFloat16 : ElemKind::kFloat16);
            auto op = make_op(e, OpType::ATTENTION, bf16 ? 2 : 1, attrs);
            op->onExecute(ins, {y}, 0);
            submit(e, op.get());
            return AttnRun{read_half(e, bf16, y), op->route_tag()};
        };
        const AttnRun f16 = run(false);
        const AttnRun r = run(true);
        if (!c.big_qk) {
            // A bf16 activation takes the same route as fp16 EXCEPT on a device
            // that resolves the native BF16 coopmat flash build, where bf16
            // diverges to "flash_bf16_frag" (the in-fragment softmax build is
            // now the default; fp16 keeps the SIMT tile). Both are
            // bf16-correct; only the route name differs.
            const auto &sc = e.dev->shader_caps();
            const bool coop_ok =
                e.dev->is_support_cooperate_matrix() &&
                sc.shader_bfloat16.enabled && sc.shader_bfloat16_coopmat.enabled &&
                sc.vulkan_memory_model.enabled &&
                e.dev->device_traits().subgroup_size == 32 &&
                e.dev->supports_coopmat_bf16_tile(16, 16, 16) &&
                f16.route == "flash";
            if (coop_ok) {
                // Two valid bf16 coopmat route tags: the fragment build is the
                // default; the shared build is what a device without
                // maintenance1 fragments falls back to.
                EXPECT_TRUE(r.route == "flash_bf16_frag" ||
                            r.route == "flash_bf16_coop")
                    << c.why << " route " << r.route;
            } else {
                EXPECT_EQ(r.route, f16.route) << c.why;
            }
        }
        const auto ref = attn_ref(c.H, c.Hkv, c.S, c.D, c.kv, q, k, v,
                                  c.mask ? &mask : nullptr, scale, c.causal);
        double worst = 0;
        // rtol: bf16 output; atol: P (fp16 in the flash stage) times the
        // 1.5e5 outlier channel.
        EXPECT_EQ(count_bad(r.y, ref, 1.2e-2, 0.02 + 1.5e5 * 2e-3, &worst), 0)
            << c.why << " (route " << r.route << ") worst " << worst;
        LOG_INFO("bf16 Attention %s: route %s (fp16 %s), worst |err| %g", c.why,
                 r.route.c_str(), f16.route.c_str(), worst);
    }
}

// H3's unfused graph materializes BF16 QK and BF16 softmax; the experimental
// fold transposes its already-scaled K back and uses online attention instead.
TEST(Bf16ActivationTest, H3AttentionMatchesUnfusedBf16) {
    Env e;
    // The coop8 flash kernel is Apple-only (attention_flash_coop8.comp); every
    // other device falls back to the SIMT -DBF16 flash kernel by design (see
    // ops/Attention.hpp flash_route). The route assertion below only holds
    // where coop8 exists; the numeric checks run everywhere.
    const char *c8env = std::getenv("VKOP_COOP8");
    const bool apple = vkop::core::device_supports_apple_coop8(
                           e.dev->device_traits()) &&
                       (c8env == nullptr || std::atoi(c8env) != 0);
    for (const auto &c : std::vector<std::pair<int, int>>{{56, 1018}, {2, 1019}}) {
        const int H = c.first, S = c.second, D = 128;
        const std::vector<int> shape{1, H, S, D};
        const std::vector<int> kt_shape{1, H, D, S};
        const std::vector<int> score_shape{1, H, S, S};
        auto qv = bf16_values(numel(shape), 201);
        auto kv = bf16_values(numel(shape), 202);
        auto vv = bf16_values(numel(shape), 203);
        std::vector<float> ktv(kv.size());
        for (int h = 0; h < H; ++h)
            for (int s = 0; s < S; ++s)
                for (int d = 0; d < D; ++d)
                    ktv[(static_cast<size_t>(h) * D + d) * S + s] =
                        kv[(static_cast<size_t>(h) * S + s) * D + d];

        auto q = bf16_in(e, shape, qv);
        auto kt = bf16_in(e, kt_shape, ktv);
        auto v = bf16_in(e, shape, vv);
        auto score = out<uint16_t>(e, score_shape, ElemKind::kBFloat16);
        auto prob = out<uint16_t>(e, score_shape, ElemKind::kBFloat16);
        auto baseline = out<uint16_t>(e, shape, ElemKind::kBFloat16);
        auto qk = make_op(e, OpType::MATMUL, 2);
        qk->onExecute({q, kt}, {score}, 0);
        submit(e, qk.get());
        auto sx = make_op(e, OpType::SOFTMAX, 2, {{"axis", "-1"}});
        sx->onExecute({score}, {prob}, 0);
        submit(e, sx.get());
        auto pv = make_op(e, OpType::MATMUL, 2);
        pv->onExecute({prob, v}, {baseline}, 0);
        submit(e, pv.get());

        auto k = out<uint16_t>(e, shape, ElemKind::kBFloat16);
        auto tp = make_op(e, OpType::TRANSPOSE, 2, {{"perm", "[0, 1, 3, 2]"}});
        tp->onExecute({kt}, {k}, 0);
        submit(e, tp.get());
        auto fused = out<uint16_t>(e, shape, ElemKind::kBFloat16);
        auto attention = make_op(e, OpType::ATTENTION, 2,
                                 {{"h3_self_attention", "1"}});
        attention->onExecute({q, k, v}, {fused}, 0);
        submit(e, attention.get());
        // Apple takes the coop8 flash kernel; every other device the SIMT
        // flash kernel. Both are bf16-correct, so only pin the route where the
        // coop8 module exists.
        if (apple) {
            EXPECT_EQ(attention->route_tag(), "flash_coop8");
        } else {
            EXPECT_FALSE(attention->route_tag().empty());
        }

        const auto ref = read_bf16(e, baseline);
        const auto got = read_bf16(e, fused);
        double max_abs = 0.0, sum_abs = 0.0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
                ++nonfinite;
                continue;
            }
            const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
            max_abs = std::max(max_abs, err);
            sum_abs += err;
        }
        // Independent CPU references on rows distributed across heads and
        // sequence: one rounds both intermediates to BF16, one does not.
        double baseline_cpu_max = 0.0, fused_cpu_max = 0.0;
        double expected_rounding_max = 0.0;
        int baseline_bad = 0, fused_bad = 0;
        constexpr int kSamples = 8;
        std::vector<float> scores(S), probs(S), bf16_probs(S);
        for (int sample = 0; sample < kSamples; ++sample) {
            const int h = (H - 1) * sample / (kSamples - 1);
            const int row = (S - 1) * sample / (kSamples - 1);
            const size_t qbase = (static_cast<size_t>(h) * S + row) * D;
            float full_max = -std::numeric_limits<float>::infinity();
            float rounded_max = full_max;
            for (int j = 0; j < S; ++j) {
                const size_t kbase = (static_cast<size_t>(h) * S + j) * D;
                float dot = 0.0F;
                for (int d = 0; d < D; ++d)
                    dot += qv[qbase + d] * kv[kbase + d];
                scores[j] = dot;
                full_max = std::max(full_max, dot);
                rounded_max = std::max(
                    rounded_max, bf16_to_float(float_to_bf16(dot)));
            }
            float full_sum = 0.0F, rounded_sum = 0.0F;
            for (int j = 0; j < S; ++j) {
                probs[j] = std::exp(scores[j] - full_max);
                bf16_probs[j] = std::exp(
                    bf16_to_float(float_to_bf16(scores[j])) - rounded_max);
                full_sum += probs[j];
                rounded_sum += bf16_probs[j];
            }
            for (int j = 0; j < S; ++j) {
                probs[j] /= full_sum;
                bf16_probs[j] =
                    bf16_to_float(float_to_bf16(bf16_probs[j] / rounded_sum));
            }
            for (int d = 0; d < D; ++d) {
                float full = 0.0F, rounded = 0.0F;
                for (int j = 0; j < S; ++j) {
                    const float value = vv[(static_cast<size_t>(h) * S + j) * D + d];
                    full += probs[j] * value;
                    rounded += bf16_probs[j] * value;
                }
                full = bf16_to_float(float_to_bf16(full));
                rounded = bf16_to_float(float_to_bf16(rounded));
                const double be = std::fabs(ref[qbase + d] - rounded);
                const double fe = std::fabs(got[qbase + d] - full);
                baseline_cpu_max = std::max(baseline_cpu_max, be);
                fused_cpu_max = std::max(fused_cpu_max, fe);
                expected_rounding_max = std::max(
                    expected_rounding_max, double(std::fabs(full - rounded)));
                if (!(be <= 0.004 + 0.01 * std::fabs(rounded))) ++baseline_bad;
                if (!(fe <= 0.004 + 0.01 * std::fabs(full))) ++fused_bad;
            }
        }
        std::fprintf(stderr,
                     "H3 attention H=%d S=%d route=%s max_abs=%g mean_abs=%g "
                     "nonfinite=%zu sampled_cpu_baseline=%g sampled_cpu_fused=%g "
                     "sampled_rounding_difference=%g\n",
                     H, S, attention->route_tag().c_str(), max_abs,
                     sum_abs / got.size(), nonfinite, baseline_cpu_max,
                     fused_cpu_max, expected_rounding_max);
        EXPECT_EQ(nonfinite, 0u);
        EXPECT_EQ(baseline_bad, 0);
        EXPECT_EQ(fused_bad, 0);
    }
}

// Multi-batch attention: nothing else in this file uses batch > 1, and the
// shader indexes every operand through `b = bh / H` while the host plans the
// grid as batches * heads * row-tiles. A wrong split reads one batch's K with
// another's Q -- silent, and in the same error band as a bad softmax, so it
// needs its own case rather than being folded into a single-batch shape.
//
// bf16 and D = 128 so this exercises the shipped H3 kernel, not the VAE one.
TEST(Bf16ActivationTest, AttentionWithMultipleBatches) {
    Env e;
    const int B = 3, H = 4, S = 96, D = 128;
    const std::vector<int> shape{B, H, S, D};
    const size_t n = static_cast<size_t>(B) * H * S * D;
    auto qv = bf16_values(n, 701);
    auto kvv = bf16_values(n, 702);
    auto vv = bf16_values(n, 703);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);

    auto q = bf16_in(e, shape, qv);
    auto k = bf16_in(e, shape, kvv);
    auto v = bf16_in(e, shape, vv);
    auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
    Attrs a{{"scale", scale_s},
            {"num_heads", std::to_string(H)},
            {"num_kv_heads", std::to_string(H)},
            {"causal", "0"}};
    auto op = make_op(e, OpType::ATTENTION, 2, a);
    op->onExecute({q, k, v}, {y}, 0);
    submit(e, op.get());
    const auto got = read_bf16(e, y);

    double worst = 0.0, peak = 0.0;
    size_t nonfinite = 0;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int s = 0; s < S; ++s) {
                std::vector<double> sc(S, 0.0);
                double mx = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const size_t qi =
                            ((static_cast<size_t>(b) * H + h) * S + s) * D + d;
                        const size_t ki =
                            ((static_cast<size_t>(b) * H + h) * S + j) * D + d;
                        dot += static_cast<double>(qv[qi]) * kvv[ki];
                    }
                    sc[j] = dot * static_cast<double>(scale);
                    mx = std::max(mx, sc[j]);
                }
                double l = 0.0;
                for (int j = 0; j < S; ++j) l += std::exp(sc[j] - mx);
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < S; ++j) {
                        const size_t vi =
                            ((static_cast<size_t>(b) * H + h) * S + j) * D + d;
                        acc += std::exp(sc[j] - mx) * static_cast<double>(vv[vi]);
                    }
                    const double r = acc / l;
                    const size_t idx =
                        ((static_cast<size_t>(b) * H + h) * S + s) * D + d;
                    peak = std::max(peak, std::fabs(r));
                    if (!std::isfinite(got[idx])) { ++nonfinite; continue; }
                    worst = std::max(worst, std::fabs(double(got[idx]) - r));
                }
            }
        }
    }
    EXPECT_EQ(nonfinite, 0u);
    EXPECT_LT(worst, 0.02 * std::max(1e-3, peak)) << "worst=" << worst;
    std::fprintf(stderr, "multi-batch B=%d H=%d S=%d route=%s worst=%g peak=%g\n",
                 B, H, S, op->route_tag().c_str(), worst, peak);
}

// KV lengths that are not a multiple of the kernel's 32-column tile.
//
// The kernel stages BC = 32 KV rows per iteration and zero-fills `j >= kv`
// while the score loop masks those columns with -inf. Two independent things
// can go wrong at a ragged tail: the zero fill can leak a real score into a
// padding column (scores are computed for all 32 lanes of the tile), and the
// causal bound `j > lim` must still exclude the padding even when lim lands
// inside it. Both show up only when kv % 32 != 0, which no other case here
// covers -- every shape so far uses 64, 96, 128, 256 or 512.
TEST(Bf16ActivationTest, AttentionRaggedKvTail) {
    Env e;
    // S >= flash_min_rows (48) so the FLASH kernel takes these, not the row
    // kernel: the two stage KV differently and it is the tiled one whose
    // zero-fill is under test. Row-kernel ragged tails are already covered
    // elsewhere.
    // H*row_tiles must clear flash_min_wgs (16) as well as S clearing
    // flash_min_rows (48), or the planner sends these to the row kernel and the
    // tiled zero-fill never runs.
    const int H = 16, S = 48, D = 128;
    const int kvs[] = {33, 47, 65, 100};
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);

    for (int kv : kvs) {
        for (int causal = 0; causal < 2; ++causal) {
            const size_t qn = static_cast<size_t>(H) * S * D;
            const size_t kn = static_cast<size_t>(H) * kv * D;
            const auto qv = bf16_values(qn, 811);
            const auto kvv = bf16_values(kn, 812);
            const auto vv = bf16_values(kn, 813);
            auto q = bf16_in(e, {1, H, S, D}, qv);
            auto k = bf16_in(e, {1, H, kv, D}, kvv);
            auto v = bf16_in(e, {1, H, kv, D}, vv);
            auto y = out<uint16_t>(e, {1, H, S, D}, ElemKind::kBFloat16);
            Attrs a{{"scale", scale_s},
                    {"num_heads", std::to_string(H)},
                    {"num_kv_heads", std::to_string(H)},
                    {"causal", causal ? "1" : "0"}};
            auto op = make_op(e, OpType::ATTENTION, 2, a);
            op->onExecute({q, k, v}, {y}, 0);
            submit(e, op.get());
            const auto got = read_bf16(e, y);

            const int past = kv - S;
            double worst = 0.0, peak = 0.0;
            size_t nonfinite = 0;
            for (int h = 0; h < H; ++h) {
                for (int s = 0; s < S; ++s) {
                    const int lim = causal ? (past + s) : 0x7fffffff;
                    std::vector<double> sc(kv, 0.0);
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int j = 0; j < kv; ++j) {
                        if (j > lim) continue;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) {
                            dot += static_cast<double>(
                                       qv[(static_cast<size_t>(h) * S + s) * D + d]) *
                                   kvv[(static_cast<size_t>(h) * kv + j) * D + d];
                        }
                        sc[j] = dot * static_cast<double>(scale);
                        mx = std::max(mx, sc[j]);
                    }
                    double l = 0.0;
                    for (int j = 0; j < kv; ++j) {
                        sc[j] = (j > lim) ? 0.0 : std::exp(sc[j] - mx);
                        l += sc[j];
                    }
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < kv; ++j) {
                            if (sc[j] == 0.0) continue;
                            acc += sc[j] * static_cast<double>(
                                              vv[(static_cast<size_t>(h) * kv + j) *
                                                     D +
                                                 d]);
                        }
                        const double r = acc / l;
                        const size_t idx =
                            ((static_cast<size_t>(h) * S + s) * D + d);
                        peak = std::max(peak, std::fabs(r));
                        if (!std::isfinite(got[idx])) { ++nonfinite; continue; }
                        worst = std::max(worst, std::fabs(double(got[idx]) - r));
                    }
                }
            }
            EXPECT_EQ(nonfinite, 0u) << "kv=" << kv << " causal=" << causal;
            EXPECT_LT(worst, 0.02 * std::max(1e-3, peak))
                << "kv=" << kv << " causal=" << causal << " worst=" << worst;
            std::fprintf(stderr,
                         "ragged kv=%d causal=%d route=%s worst=%g peak=%g\n", kv,
                         causal, op->route_tag().c_str(), worst, peak);
        }
    }
}

// bf16 V read as one component of the vision tower's rank-4 qkv tensor.
//
// `v_component` moves V's row base by c*Hkv*D and its step by (C-1)*Hkv*D, and
// the shader adds both PC fields; K is NOT a component (it arrives rank-3 from
// its RotaryEmbedding), so a wrong component leaves the scores untouched and
// only the P.V operand wrong -- a silent "V happened to be another slice".
// BufferRankTest covers the fp32/fp16 modules; the bf16 build decodes with
// different intrinsics (unpackBF16x2), so it needs its own arm.
TEST(Bf16ActivationTest, AttentionVComponentBf16) {
    Env e;
    const int S = 196, H = 16, D = 64, C = 3;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);
    const size_t qn = static_cast<size_t>(S) * H * D;
    const size_t vn = static_cast<size_t>(S) * C * H * D;
    const auto qv = bf16_values(qn, 801);
    const auto kvv = bf16_values(qn, 802);
    const auto vv = bf16_values(vn, 803); // [S, C, Hkv, D]

    for (int comp = 0; comp < C; ++comp) {
        // Q and K are the rank-3 [S,H,D] seq_major form; V keeps its C axis.
        auto q = bf16_in(e, {S, H, D}, qv);
        auto k = bf16_in(e, {S, H, D}, kvv);
        auto v = bf16_in(e, {S, C, H, D}, vv);
        auto y = out<uint16_t>(e, {1, S, H, D}, ElemKind::kBFloat16);
        Attrs a{{"scale", scale_s},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)},
                {"causal", "0"},
                {"seq_major", "1"},
                {"v_component", std::to_string(comp)}};
        auto op = make_op(e, OpType::ATTENTION, 2, a);
        op->onExecute({q, k, v}, {y}, 0);
        submit(e, op.get());
        const auto got = read_bf16(e, y);

        double worst = 0.0, peak = 0.0;
        size_t nonfinite = 0;
        for (int h = 0; h < H; ++h) {
            for (int s = 0; s < S; ++s) {
                std::vector<double> sc(S, 0.0);
                double mx = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(
                                   qv[(static_cast<size_t>(s) * H + h) * D + d]) *
                               kvv[(static_cast<size_t>(j) * H + h) * D + d];
                    }
                    sc[j] = dot * static_cast<double>(scale);
                    mx = std::max(mx, sc[j]);
                }
                double l = 0.0;
                for (int j = 0; j < S; ++j) l += std::exp(sc[j] - mx);
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < S; ++j) {
                        // V[s][comp][h][d], the slice the Split used to hand over.
                        const size_t vi =
                            ((static_cast<size_t>(j) * C + comp) * H + h) * D + d;
                        acc += std::exp(sc[j] - mx) * static_cast<double>(vv[vi]);
                    }
                    const double r = acc / l;
                    const size_t idx =
                        (static_cast<size_t>(s) * H + h) * D + d;
                    peak = std::max(peak, std::fabs(r));
                    if (!std::isfinite(got[idx])) { ++nonfinite; continue; }
                    worst = std::max(worst, std::fabs(double(got[idx]) - r));
                }
            }
        }
        EXPECT_EQ(nonfinite, 0u) << "comp " << comp;
        EXPECT_LT(worst, 0.02 * std::max(1e-3, peak))
            << "comp " << comp << " worst=" << worst;
        std::fprintf(stderr, "v_component bf16 comp=%d S=%d H=%d route=%s worst=%g\n",
                     comp, S, H, op->route_tag().c_str(), worst);
    }
}

// seq_major with a long enough sequence to take the FLASH route.
//
// Every existing seq_major case lives in BufferRankTest at S = 4..9, which the
// route planner sends to the row kernel (flash_min_rows). The tiled kernel
// computes its row base and KV step from `seq_major` with a different
// arithmetic path -- q_rstep becomes H*D instead of D, and kv_step becomes
// kv_heads*D -- so the two never overlap in coverage. Handing the same numbers
// twice, once [B,H,S,D] and once [B,S,H,D], is what makes a wrong stride show
// up: the flash kernel must produce the same result for both.
TEST(Bf16ActivationTest, AttentionSeqMajorMatchesHeadsMajor) {
    Env e;
    const int B = 2, H = 4, S = 96, D = 128;
    const size_t n = static_cast<size_t>(B) * H * S * D;
    const auto qv = bf16_values(n, 711);
    const auto kvv = bf16_values(n, 712);
    const auto vv = bf16_values(n, 713);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);

    // Reorder [B,H,S,D] -> [B,S,H,D] for the seq-major arm. Same bytes, moved.
    auto to_seq = [&](const std::vector<float> &src) {
        std::vector<float> dst(n);
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < H; ++h)
                for (int s = 0; s < S; ++s)
                    for (int d = 0; d < D; ++d)
                        dst[((static_cast<size_t>(b) * S + s) * H + h) * D + d] =
                            src[((static_cast<size_t>(b) * H + h) * S + s) * D + d];
        return dst;
    };
    auto run = [&](bool seq_major) {
        const std::vector<int> shape = seq_major
                                           ? std::vector<int>{B, S, H, D}
                                           : std::vector<int>{B, H, S, D};
        auto q = bf16_in(e, shape, seq_major ? to_seq(qv) : qv);
        auto k = bf16_in(e, shape, seq_major ? to_seq(kvv) : kvv);
        auto v = bf16_in(e, shape, seq_major ? to_seq(vv) : vv);
        // Y follows the operand layout, as the op documents.
        auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
        Attrs a{{"scale", scale_s},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)},
                {"causal", "0"},
                {"seq_major", seq_major ? "1" : "0"}};
        auto op = make_op(e, OpType::ATTENTION, 2, a);
        op->onExecute({q, k, v}, {y}, 0);
        submit(e, op.get());
        return std::make_pair(read_bf16(e, y), op->route_tag());
    };
    const auto hm = run(false);
    const auto sm = run(true);
    const std::string tag = sm.second;

    double worst = 0.0, peak = 0.0;
    size_t nonfinite = 0;
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h)
            for (int s = 0; s < S; ++s)
                for (int d = 0; d < D; ++d) {
                    // seq-major Y is [B,S,H,D]: read each at its own index.
                    const size_t hi =
                        ((static_cast<size_t>(b) * H + h) * S + s) * D + d;
                    const size_t si =
                        ((static_cast<size_t>(b) * S + s) * H + h) * D + d;
                    const double a = hm.first[hi], c = sm.first[si];
                    peak = std::max(peak, std::fabs(a));
                    if (!std::isfinite(a) || !std::isfinite(c)) {
                        ++nonfinite;
                        continue;
                    }
                    worst = std::max(worst, std::fabs(a - c));
                }
    EXPECT_EQ(nonfinite, 0u);
    EXPECT_LT(worst, 0.01 * std::max(1e-3, peak))
        << "seq_major vs heads_major worst=" << worst;
    std::fprintf(stderr,
                 "seq_major B=%d H=%d S=%d routes %s/%s worst=%g peak=%g\n", B, H,
                 S, hm.second.c_str(), tag.c_str(), worst, peak);
}

// The converter's full H3 fold (h3_attention.py): Q/K scalar scales folded
// into the Attention `scale` attribute and the Q/K/V/Y head-reorder transposes
// folded into per-operand seq_major=1. The op now reads/writes [B,S,H,D]
// instead of [B,H,S,D]; the math is identical, so the same data in the two
// layouts must give the same answer. B=1 reaches the CUDA bf16 flash route
// (which must honor the seq_major strides); B=2 takes the Vulkan bf16 coopmat
// route.
TEST(Bf16ActivationTest, H3AttentionFoldedSeqMajorMatchesNative) {
    Env e;
    const int H = 4, S = 96, D = 128;
    // The folded scale of H3's two bf16 0.296875 scalars (0x3e98^2).
    const float h3_scale = 0.296875F * 0.296875F;
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", h3_scale);
    for (int B : {1, 2}) {
        const size_t n = static_cast<size_t>(B) * H * S * D;
        const auto qv = bf16_values(n, 761);
        const auto kvv = bf16_values(n, 762);
        const auto vv = bf16_values(n, 763);
        auto to_seq = [&](const std::vector<float> &src) {
            std::vector<float> dst(n);
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < H; ++h)
                    for (int s = 0; s < S; ++s)
                        for (int d = 0; d < D; ++d)
                            dst[((static_cast<size_t>(b) * S + s) * H + h) * D + d] =
                                src[((static_cast<size_t>(b) * H + h) * S + s) * D + d];
            return dst;
        };
        auto run = [&](bool seq_major) {
            const std::vector<int> shape = seq_major
                                               ? std::vector<int>{B, S, H, D}
                                               : std::vector<int>{B, H, S, D};
            auto q = bf16_in(e, shape, seq_major ? to_seq(qv) : qv);
            auto k = bf16_in(e, shape, seq_major ? to_seq(kvv) : kvv);
            auto v = bf16_in(e, shape, seq_major ? to_seq(vv) : vv);
            auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
            Attrs a{{"scale", scale_s},
                    {"causal", "0"},
                    {"h3_self_attention", "1"},
                    {"seq_major", seq_major ? "1" : "0"}};
            auto op = make_op(e, OpType::ATTENTION, 2, a);
            op->onExecute({q, k, v}, {y}, 0);
            submit(e, op.get());
            return std::make_pair(read_bf16(e, y), op->route_tag());
        };
        const auto native = run(false);
        const auto folded = run(true);
        double worst = 0.0, peak = 0.0;
        size_t nonfinite = 0;
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < H; ++h)
                for (int s = 0; s < S; ++s)
                    for (int d = 0; d < D; ++d) {
                        const size_t hi =
                            ((static_cast<size_t>(b) * H + h) * S + s) * D + d;
                        const size_t si =
                            ((static_cast<size_t>(b) * S + s) * H + h) * D + d;
                        const double a = native.first[hi], c = folded.first[si];
                        peak = std::max(peak, std::fabs(a));
                        if (!std::isfinite(a) || !std::isfinite(c)) {
                            ++nonfinite;
                            continue;
                        }
                        worst = std::max(worst, std::fabs(a - c));
                    }
        EXPECT_EQ(nonfinite, 0u) << "B=" << B;
        EXPECT_LT(worst, 0.01 * std::max(1e-3, peak))
            << "B=" << B << " folded seq_major vs native worst=" << worst;
        std::fprintf(stderr,
                     "H3 folded seq_major B=%d routes %s/%s worst=%g peak=%g\n",
                     B, native.second.c_str(), folded.second.c_str(), worst,
                     peak);
    }
    // A partial seq_major mask mixes layouts on one H3 chain and must be
    // refused rather than addressed in two orders.
    {
        const std::vector<int> shape{1, S, H, D};
        auto q = bf16_in(e, shape, bf16_values(numel(shape), 764));
        auto k = bf16_in(e, shape, bf16_values(numel(shape), 765));
        auto v = bf16_in(e, shape, bf16_values(numel(shape), 766));
        auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
        Attrs a{{"scale", scale_s},
                {"causal", "0"},
                {"h3_self_attention", "1"},
                {"seq_major", "3"}};
        auto op = make_op(e, OpType::ATTENTION, 2, a);
        expect_refused([&] { op->onExecute({q, k, v}, {y}, 0); },
                       "H3 self-attention");
    }
}

// The H3 VAE's attention shape: head_dim 16, 2 heads, bf16. This is the
// smallest head_dim the SIMT flash kernel serves (flash_route asks for
// head_dim % 16 == 0) and it is the ONLY shape a measured cos-vs-reference of
// ~0.005 came from, so it needs its own case: every other attention test here
// uses D = 128, where two 64-wide vector groups per row are exercised and
// NC2 = 2. At D = 16 there is a single 16-way group (HW = 8 words, NC2 = 0
// via ATTN_HD_MAX), so the output-store loop `for c < 2*NC2` and the
// `w < HW` guard take completely different paths.
//
// The assertion is against an fp32 CPU reference rather than against another
// kernel, because on this Intel part there is only one bf16 module (no
// bf16 coopmat tile), so an A/B would compare the kernel with itself.
TEST(Bf16ActivationTest, VaeAttentionShapeMatchesReference) {
    Env e;
    // num_attention_heads / attention_head_dim from the H3 VAE decoder config.
    const int H = 2, D = 16;
    struct Case {
        int S, kv;
        const char *why;
    } cases[] = {
        {64, 64, "as in the VAE latent grid"},
        {1, 1, "single query, single key"},
        {7, 7, "odd length (S not a multiple of the tile)"},
        {33, 65, "crosses a 32-row block, kv != S"},
    };
    for (const Case &c : cases) {
        const int S = c.S, kv = c.kv;
        const std::vector<int> qshape{1, H, S, D};
        const std::vector<int> kvshape{1, H, kv, D};
        const size_t qn = static_cast<size_t>(H) * S * D;
        const size_t kn = static_cast<size_t>(H) * kv * D;
        const auto qv = bf16_values(qn, 901);
        const auto kvv = bf16_values(kn, 902);
        const auto vv = bf16_values(kn, 903);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        char scale_s[32];
        std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);

        auto q = bf16_in(e, qshape, qv);
        auto k = bf16_in(e, kvshape, kvv);
        auto v = bf16_in(e, kvshape, vv);
        auto y = out<uint16_t>(e, qshape, ElemKind::kBFloat16);
        Attrs a{{"scale", scale_s},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)},
                {"causal", "0"},
                {"flash", "1"}};
        auto op = make_op(e, OpType::ATTENTION, 2, a);
        op->onExecute({q, k, v}, {y}, 0);
        submit(e, op.get());
        const auto got = read_bf16(e, y);

        // fp32 reference over the same bf16-rounded inputs.
        double worst = 0.0, peak = 0.0;
        size_t nonfinite = 0;
        for (int h = 0; h < H; ++h) {
            for (int s = 0; s < S; ++s) {
                std::vector<double> sc(kv, 0.0);
                double mx = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < kv; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += static_cast<double>(
                                   qv[(static_cast<size_t>(h) * S + s) * D + d]) *
                               kvv[(static_cast<size_t>(h) * kv + j) * D + d];
                    sc[j] = dot * static_cast<double>(scale);
                    mx = std::max(mx, sc[j]);
                }
                double l = 0.0;
                for (int j = 0; j < kv; ++j) l += std::exp(sc[j] - mx);
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < kv; ++j)
                        acc += std::exp(sc[j] - mx) *
                               static_cast<double>(
                                   vv[(static_cast<size_t>(h) * kv + j) * D + d]);
                    const double r = acc / l;
                    const size_t idx =
                        (static_cast<size_t>(h) * S + s) * D + d;
                    peak = std::max(peak, std::fabs(r));
                    if (!std::isfinite(got[idx])) { ++nonfinite; continue; }
                    worst = std::max(worst, std::fabs(double(got[idx]) - r));
                }
            }
        }
        EXPECT_EQ(nonfinite, 0u) << c.why;
        // bf16 output rounding alone is 2^-8 relative, and the P stage is bf16
        // too, so allow a few percent of the peak. A layout error at this D is
        // not subtle: a permuted row measures >100% of the peak.
        EXPECT_LT(worst, 0.02 * std::max(1e-3, peak))
            << c.why << " worst=" << worst << " peak=" << peak;
        std::fprintf(stderr, "vae attn D=%d H=%d S=%d kv=%d route=%s worst=%g peak=%g\n",
                     D, H, S, kv, op->route_tag().c_str(), worst, peak);
    }
}

// Native BF16 cooperative-matrix flash attention (attention_flash_bf16_coop.
// comp, NVIDIA). Where the device passes the same gate matmul_bf16_w4_coop
// uses, the tiled route resolves the new module (route tag "flash_bf16_frag",
// or "flash_bf16_coop" for the shared-memory softmax build on devices without
// maintenance1 fragments); its output is compared against the SIMT flash
// kernel (VKOP_ATTN_BF16_COOP=0 pins it) at H3's 56-head shape and at 4x its
// query length. L2 is checked relative to the SIMT result (the numerics
// reference the task names) and both are checked against an fp32 CPU
// reference on sampled rows. On a device that does not support the tile the
// route stays "flash" and the A/B is a no-op.
TEST(Bf16ActivationTest, H3AttentionBf16CoopMatchesSimt) {
    Env e;
    // The gate the host uses (ops/Attention.hpp bf16_coop_device_ok).
    const auto &caps = e.dev->shader_caps();
    const bool coop_ok =
        e.dev->is_support_cooperate_matrix() &&
        caps.shader_bfloat16.enabled && caps.shader_bfloat16_coopmat.enabled &&
        caps.vulkan_memory_model.enabled &&
        e.dev->device_traits().subgroup_size == 32 &&
        e.dev->supports_coopmat_bf16_tile(16, 16, 16);
    struct Case {
        int H, S;
        const char *why;
    } cases[] = {
        {56, 1018, "H3 canvas (56 heads)"},
        {56, 4072, "4x query length"},
    };
    const int D = 128;
    for (const Case &c : cases) {
        const int H = c.H, S = c.S;
        const std::vector<int> shape{1, H, S, D};
        const size_t n = static_cast<size_t>(H) * S * D;
        // Values past fp16's 65504 (a couple of channels), the whole point of
        // the bf16 domain: a range-scaled fp16 stage would clamp them.
        auto qv = bf16_values(n, 301);
        auto kv = bf16_values(n, 302);
        auto vv = bf16_values(n, 303);
        for (size_t i = 5; i < vv.size(); i += static_cast<size_t>(D) * 997)
            vv[i] = bf16_to_float(float_to_bf16(2.0e5F));
        for (size_t i = 3; i < qv.size(); i += static_cast<size_t>(D) * 811)
            qv[i] = bf16_to_float(float_to_bf16(-1.4e5F));
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        char scale_s[32];
        std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);
        auto run = [&](bool coop) {
            auto q = bf16_in(e, shape, qv);
            auto k = bf16_in(e, shape, kv);
            auto v = bf16_in(e, shape, vv);
            auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
            Attrs a{{"scale", scale_s},
                    {"num_heads", std::to_string(H)},
                    {"num_kv_heads", std::to_string(H)},
                    {"causal", "0"},
                    {"flash", "1"},
                    {"bf16_coop", coop ? "1" : "0"}};
            auto op = make_op(e, OpType::ATTENTION, 2, a);
            op->onExecute({q, k, v}, {y}, 0);
            submit(e, op.get());
            return std::make_pair(read_bf16(e, y), op->route_tag());
        };
        const auto ref = run(/*coop=*/false);
        const auto got = run(/*coop=*/true);
        if (coop_ok) {
            EXPECT_EQ(ref.second, std::string("flash")) << c.why;
            // Default bf16 route is the fragment softmax build; the shared
            // build is its fallback on devices without maintenance1.
            EXPECT_TRUE(got.second == "flash_bf16_frag" ||
                        got.second == "flash_bf16_coop")
                << c.why << " route " << got.second;
        } else {
            EXPECT_EQ(got.second, ref.second) << c.why;
        }
        // Relative L2 against the SIMT result: the two kernels differ only in
        // accumulation order and the unavoidably bf16 P stage, so a few %.
        double num = 0.0, den = 0.0, max_rel = 0.0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < ref.first.size(); ++i) {
            const double a = ref.first[i], b = got.first[i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++nonfinite;
                continue;
            }
            num += (a - b) * (a - b);
            den += a * a;
            if (std::fabs(a) > 1e-3)
                max_rel = std::max(max_rel, std::fabs(a - b) / std::fabs(a));
        }
        EXPECT_EQ(nonfinite, 0u) << c.why;
        const double rel_l2 = std::sqrt(num / std::max(den, 1.0));
        EXPECT_LT(rel_l2, 0.03) << c.why << " rel L2 " << rel_l2;
        // And an independent fp32 CPU reference on a few sampled rows, so both
        // kernels are anchored to the truth and not merely to each other. The
        // full S^2 reference is O(S^2 D) per row: at 4072 rows one head, one
        // row is already 2 GFLOP, so sample one head and two rows.
        auto row_ref = [&](int h, int s) {
            const int rep = H / H;
            (void)rep;
            std::vector<double> sc(S);
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < S; ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += static_cast<double>(qv[(static_cast<size_t>(h) * S + s) * D + d]) *
                           kv[(static_cast<size_t>(h) * S + j) * D + d];
                sc[j] = dot * static_cast<double>(scale);
                mx = std::max(mx, sc[j]);
            }
            double l = 0.0;
            for (int j = 0; j < S; ++j) l += std::exp(sc[j] - mx);
            std::vector<double> y(D, 0.0);
            for (int j = 0; j < S; ++j) {
                const double p = std::exp(sc[j] - mx) / l;
                for (int d = 0; d < D; ++d)
                    y[d] += p * static_cast<double>(
                                    vv[(static_cast<size_t>(h) * S + j) * D + d]);
            }
            return y;
        };
        double coop_cpu = 0.0, simt_cpu = 0.0;
        for (int h : {0, H - 1}) {
            for (int s : {0, S - 1}) {
                const auto y = row_ref(h, s);
                const size_t base = (static_cast<size_t>(h) * S + s) * D;
                for (int d = 0; d < D; ++d) {
                    coop_cpu = std::max(coop_cpu,
                                        std::fabs(got.first[base + d] - y[d]));
                    simt_cpu = std::max(simt_cpu,
                                        std::fabs(ref.first[base + d] - y[d]));
                }
            }
        }
        std::fprintf(stderr,
                     "bf16 coop attention H=%d S=%d routes %s/%s rel_l2=%g "
                     "max_rel=%g coop_cpu_max=%g simt_cpu_max=%g\n",
                     H, S, ref.second.c_str(), got.second.c_str(), rel_l2,
                     max_rel, coop_cpu, simt_cpu);
        // Both are anchored to the fp32 truth, and the coop kernel may sit
        // somewhat further because it stages P as BF16 (8 significand bits vs
        // fp16's 11) -- that is the measured trade the rel-L2 bar above prices
        // in. The absolute error here is dominated by the outlier channels, so
        // the tolerance is a small multiple of the SIMT arm's own error.
        EXPECT_LT(coop_cpu, 5.0 * simt_cpu + 0.05)
            << c.why << " (coop " << coop_cpu << " vs SIMT " << simt_cpu << ")";
    }
}

// The new module also serves the causal and additive-mask forms (flash_route
// does not exclude them), so pin those against the SIMT flash too: a causal
// block bound and a mask with finfo(bf16).min / -inf columns exercise the
// score-side masking and the tile skipping the DiT path never takes.
TEST(Bf16ActivationTest, H3AttentionBf16CoopCausalMasked) {
    Env e;
    const auto &caps = e.dev->shader_caps();
    const bool coop_ok =
        e.dev->is_support_cooperate_matrix() &&
        caps.shader_bfloat16.enabled && caps.shader_bfloat16_coopmat.enabled &&
        caps.vulkan_memory_model.enabled &&
        e.dev->device_traits().subgroup_size == 32 &&
        e.dev->supports_coopmat_bf16_tile(16, 16, 16);
    const int H = 16, S = 320, D = 128;
    const std::vector<int> shape{1, H, S, D};
    const size_t n = static_cast<size_t>(H) * S * D;
    auto qv = bf16_values(n, 401);
    auto kv = bf16_values(n, 402);
    auto vv = bf16_values(n, 403);
    auto mask = attn_mask(S, S, /*neg_inf_row=*/true);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);
    for (int mode = 0; mode < 2; ++mode) {
        const bool causal = mode == 1;
        auto run = [&](bool coop) {
            std::vector<std::shared_ptr<ITensor>> ins{
                bf16_in(e, shape, qv), bf16_in(e, shape, kv),
                bf16_in(e, shape, vv),
                bf16_in(e, {1, 1, S, S}, mask)};
            auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
            Attrs a{{"scale", scale_s},
                    {"num_heads", std::to_string(H)},
                    {"num_kv_heads", std::to_string(H)},
                    {"causal", "0"},
                    {"flash", "1"},
                    {"bf16_coop", coop ? "1" : "0"}};
            auto op = make_op(e, OpType::ATTENTION, 2, a);
            op->onExecute(ins, {y}, 0);
            submit(e, op.get());
            return std::make_pair(read_bf16(e, y), op->route_tag());
        };
        (void)causal;  // the mask itself carries the causal shape here
        const auto ref = run(false);
        const auto got = run(true);
        if (coop_ok) {
            EXPECT_TRUE(got.second == "flash_bf16_frag" ||
                        got.second == "flash_bf16_coop")
                << "mode " << mode << " route " << got.second;
        }
        double num = 0.0, den = 0.0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < ref.first.size(); ++i) {
            const double a = ref.first[i], b = got.first[i];
            if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfinite; continue; }
            num += (a - b) * (a - b);
            den += a * a;
        }
        EXPECT_EQ(nonfinite, 0u) << "mode " << mode;
        const double rel_l2 = std::sqrt(num / std::max(den, 1.0));
        std::fprintf(stderr, "bf16 coop attention masked mode=%d rel_l2=%g\n",
                     mode, rel_l2);
        EXPECT_LT(rel_l2, 0.03) << "mode " << mode << " rel L2 " << rel_l2;
    }
    // Pure-causal form (the causal attribute, no mask tensor) as its own case,
    // since it drives the block-level tile skip.
    auto run_causal = [&](bool coop) {
        std::vector<std::shared_ptr<ITensor>> ins{
            bf16_in(e, shape, qv), bf16_in(e, shape, kv),
            bf16_in(e, shape, vv)};
        auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
        Attrs a{{"scale", scale_s},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)},
                {"causal", "1"},
                {"flash", "1"},
                {"bf16_coop", coop ? "1" : "0"}};
        auto op = make_op(e, OpType::ATTENTION, 2, a);
        op->onExecute(ins, {y}, 0);
        submit(e, op.get());
        return std::make_pair(read_bf16(e, y), op->route_tag());
    };
    const auto cref = run_causal(false);
    const auto cgot = run_causal(true);
    // Braced so a following `else` could not bind to this EXPECT's own
    // implicit statement: -Werror=dangling-else rejects the bare form.
    if (coop_ok) {
        EXPECT_TRUE(cgot.second == "flash_bf16_frag" ||
                    cgot.second == "flash_bf16_coop")
            << "route " << cgot.second;
    }
    {
        double num = 0.0, den = 0.0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < cref.first.size(); ++i) {
            const double a = cref.first[i], b = cgot.first[i];
            if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfinite; continue; }
            num += (a - b) * (a - b);
            den += a * a;
        }
        EXPECT_EQ(nonfinite, 0u);
        const double rel_l2 = std::sqrt(num / std::max(den, 1.0));
        std::fprintf(stderr, "bf16 coop attention causal rel_l2=%g\n", rel_l2);
        EXPECT_LT(rel_l2, 0.03) << "causal rel L2 " << rel_l2;
    }
}

// The in-fragment softmax build (attention_flash_bf16_coop.comp with
// -DATTN_FRAG_SOFTMAX) against the shared-memory build of the SAME kernel. The
// two compute the same softmax by different means (cooperative-matrix
// primitives vs an S spill / indexed read / P pack), so they must agree on
// masked, unmasked and causal forms. The masked form is the one that caught a
// real bug: the per-element functor indexed the mask by the BLOCK-LOCAL column
// instead of the global one, so every tile past its first 16 positions read the
// wrong mask columns and the output diverged to err 1.8 while the unmasked form
// looked fine.
TEST(Bf16ActivationTest, H3AttentionBf16FragMatchesShared) {
    Env e;
    const auto &caps = e.dev->shader_caps();
    const bool coop_ok =
        e.dev->is_support_cooperate_matrix() &&
        caps.shader_bfloat16.enabled && caps.shader_bfloat16_coopmat.enabled &&
        caps.vulkan_memory_model.enabled &&
        e.dev->device_traits().subgroup_size == 32 &&
        e.dev->supports_coopmat_bf16_tile(16, 16, 16);
    // The fragment build needs maintenance1's three bits on top. If the device
    // lacks them the route is never taken and the A/B is a no-op, which the
    // tag checks below express.
    const bool frag_ok = coop_ok && e.dev->device_traits().coopmat1_fragments;
    const int H = 16, S = 384, D = 128;
    const std::vector<int> shape{1, H, S, D};
    const size_t n = static_cast<size_t>(H) * S * D;
    auto qv = bf16_values(n, 501);
    auto kv = bf16_values(n, 502);
    auto vv = bf16_values(n, 503);
    auto mask = attn_mask(S, S, /*neg_inf_row=*/true);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);
    struct Case {
        const char *why;
        bool masked;
        bool causal;
    } cases[] = {
        {"unmasked", false, false},
        {"additive mask", true, false},
        {"causal attribute", false, true},
    };
    for (const Case &c : cases) {
        auto run = [&](const char *frag) {
            std::vector<std::shared_ptr<ITensor>> ins{
                bf16_in(e, shape, qv), bf16_in(e, shape, kv),
                bf16_in(e, shape, vv)};
            if (c.masked) ins.push_back(bf16_in(e, {1, 1, S, S}, mask));
            auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
            Attrs a{{"scale", scale_s},
                    {"num_heads", std::to_string(H)},
                    {"num_kv_heads", std::to_string(H)},
                    {"causal", c.causal ? "1" : "0"},
                    {"flash", "1"},
                    {"flash_min_rows", "1"},
                    {"flash_min_wgs", "1"},
                    {"bf16_coop", "1"},
                    {"bf16_frag", frag},
                    // This test is about numerical agreement between the two
                    // builds, not about the selection policy; the gate is
                    // already off by default and forced off here so the A/B
                    // cannot be affected by a future gate default change.
                    {"bf16_frag_shape_gate", "0"}};
            auto op = make_op(e, OpType::ATTENTION, 2, a);
            op->onExecute(ins, {y}, 0);
            submit(e, op.get());
            return std::make_pair(read_bf16(e, y), op->route_tag());
        };
        const auto ref = run("0");   // shared-memory build
        const auto got = run("1");   // in-fragment build
        if (frag_ok) {
            EXPECT_EQ(ref.second, std::string("flash_bf16_coop")) << c.why;
            EXPECT_EQ(got.second, std::string("flash_bf16_frag")) << c.why;
        } else {
            // No maintenance1: the frag arm falls back to the same module.
            EXPECT_EQ(got.second, ref.second) << c.why;
        }
        // The two agree to P-stage precision: both round P to bf16, so the
        // difference is the accumulation order, not the algorithm. A relative
        // L2 well under the 3% the SIMT-vs-coop test allows is the bar.
        double num = 0.0, den = 0.0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < ref.first.size(); ++i) {
            const double a = ref.first[i], b = got.first[i];
            if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfinite; continue; }
            num += (a - b) * (a - b);
            den += a * a;
        }
        EXPECT_EQ(nonfinite, 0u) << c.why;
        const double rel_l2 = std::sqrt(num / std::max(den, 1.0));
        std::fprintf(stderr, "bf16 frag-vs-shared %-16s rel_l2=%g\n", c.why,
                     rel_l2);
        EXPECT_LT(rel_l2, 1e-2) << c.why << " rel L2 " << rel_l2;
    }
}

// The BC=64 KV tile (bf16_bc=64, -DATTN_BC=64): the same fragment kernel
// walks each staged 64-position tile in two 32-column sub-steps, so the output
// must be BIT-IDENTICAL to the shipped BC=32 build (same arithmetic, only the
// barrier/staging granularity changes), with route tag "flash_bf16_frag_bc64".
// Masked and causal forms go through the same sub-step path.
TEST(Bf16ActivationTest, H3AttentionBf16Bc64MatchesBc32) {
    Env e;
    const auto &caps = e.dev->shader_caps();
    const bool coop_ok =
        e.dev->is_support_cooperate_matrix() &&
        caps.shader_bfloat16.enabled && caps.shader_bfloat16_coopmat.enabled &&
        caps.vulkan_memory_model.enabled &&
        e.dev->device_traits().subgroup_size == 32 &&
        e.dev->supports_coopmat_bf16_tile(16, 16, 16);
    const bool frag_ok = coop_ok && e.dev->device_traits().coopmat1_fragments;
    const int H = 16, S = 320, D = 128;
    const std::vector<int> shape{1, H, S, D};
    const size_t n = static_cast<size_t>(H) * S * D;
    auto qv = bf16_values(n, 701);
    auto kv = bf16_values(n, 702);
    auto vv = bf16_values(n, 703);
    auto mask = attn_mask(S, S, /*neg_inf_row=*/true);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);
    struct Case {
        const char *why;
        bool masked;
        bool causal;
    } cases[] = {
        {"unmasked", false, false},
        {"additive mask", true, false},
        {"causal attribute", false, true},
    };
    for (const Case &c : cases) {
        auto run = [&](const char *bc) {
            std::vector<std::shared_ptr<ITensor>> ins{
                bf16_in(e, shape, qv), bf16_in(e, shape, kv),
                bf16_in(e, shape, vv)};
            if (c.masked) ins.push_back(bf16_in(e, {1, 1, S, S}, mask));
            auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
            Attrs a{{"scale", scale_s},
                    {"num_heads", std::to_string(H)},
                    {"num_kv_heads", std::to_string(H)},
                    {"causal", c.causal ? "1" : "0"},
                    {"flash", "1"},
                    {"flash_min_rows", "1"},
                    {"flash_min_wgs", "1"},
                    {"bf16_coop", "1"},
                    {"bf16_frag", "1"},
                    {"bf16_frag_shape_gate", "0"},
                    {"bf16_bc", bc}};
            auto op = make_op(e, OpType::ATTENTION, 2, a);
            op->onExecute(ins, {y}, 0);
            submit(e, op.get());
            return std::make_pair(read_bf16(e, y), op->route_tag());
        };
        const auto ref = run("32");
        const auto got = run("64");
        if (frag_ok) {
            EXPECT_EQ(ref.second, std::string("flash_bf16_frag")) << c.why;
            EXPECT_EQ(got.second, std::string("flash_bf16_frag_bc64")) << c.why;
        }
        EXPECT_EQ(ref.first, got.first)
            << c.why << ": BC=64 must be bit-identical to BC=32";
    }
}

TEST(Bf16ActivationTest, H3AttentionRejectsMismatchedDynamicShapes) {
    Env e;
    auto q = bf16_in(e, {1, 2, 4, 128}, bf16_values(2 * 4 * 128, 211));
    auto k = bf16_in(e, {1, 1, 4, 128}, bf16_values(4 * 128, 212));
    auto v = bf16_in(e, {1, 2, 4, 128}, bf16_values(2 * 4 * 128, 213));
    auto y = out<uint16_t>(e, {1, 2, 4, 128}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::ATTENTION, 2, {{"h3_self_attention", "1"}});
    expect_refused([&] { op->onExecute({q, k, v}, {y}, 0); },
                   "H3 self-attention");
}

// Split-KV decode on a bf16 KV cache: the -DBF16 build of attention.comp's
// KV_SPLIT pair, with the history in the cache and one fresh row.
TEST(Bf16ActivationTest, AttentionSplitKvDecodeBf16) {
    Env e;
    const int H = 16, Hkv = 8, D = 128, past = 2000, S = 1, kv = past + S;
    const float scale = 1.0F / std::sqrt(static_cast<float>(D));
    auto q = bf16_values(static_cast<size_t>(H) * D, 111);
    auto kall = bf16_values(static_cast<size_t>(Hkv) * kv * D, 112);
    auto vall = bf16_values(static_cast<size_t>(Hkv) * kv * D, 113);
    for (size_t i = 3; i < vall.size(); i += static_cast<size_t>(D) * 9)
        vall[i] = bf16_to_float(float_to_bf16(-1.2e5F));
    std::vector<float> mask(kv, 0.0F);
    for (int j = 0; j < kv; ++j)
        if (j % 5 == 1) mask[j] = (j % 2) ? kBf16Min : kNegInf;
    // past: [1,2,Hkv,past,D] (K then V); fresh K/V: [1,Hkv,1,D].
    std::vector<float> cache(static_cast<size_t>(2) * Hkv * past * D);
    std::vector<float> kn(static_cast<size_t>(Hkv) * D), vn(kn.size());
    for (int h = 0; h < Hkv; ++h)
        for (int j = 0; j < kv; ++j)
            for (int d = 0; d < D; ++d) {
                const size_t src = (static_cast<size_t>(h) * kv + j) * D + d;
                if (j < past) {
                    cache[(static_cast<size_t>(h) * past + j) * D + d] = kall[src];
                    cache[(static_cast<size_t>(Hkv + h) * past + j) * D + d] = vall[src];
                } else {
                    kn[static_cast<size_t>(h) * D + d] = kall[src];
                    vn[static_cast<size_t>(h) * D + d] = vall[src];
                }
            }
    auto pastt = bf16_in(e, {1, 2, Hkv, past, D}, cache);
    auto pres = out<uint16_t>(e, {1, 2, Hkv, kv, D}, ElemKind::kBFloat16);
    auto y = out<uint16_t>(e, {1, H, S, D}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::ATTENTION, 2,
                      {{"scale", std::to_string(scale)},
                       {"num_heads", std::to_string(H)},
                       {"num_kv_heads", std::to_string(Hkv)},
                       {"causal", "1"},
                       {"has_cache", "1"}});
    op->onExecute({bf16_in(e, {1, H, S, D}, q), bf16_in(e, {1, Hkv, S, D}, kn),
                   bf16_in(e, {1, Hkv, S, D}, vn), pastt,
                   bf16_in(e, {1, 1, S, kv}, mask)},
                  {y, pres}, 0);
    submit(e, op.get());
    const char *split_env = std::getenv("VKOP_ATTN_SPLIT");
    if (split_env == nullptr || split_env[0] != '0') {
        EXPECT_EQ(op->route_tag(), "split_kv");
    }
    const auto ref =
        attn_ref(H, Hkv, S, D, kv, q, kall, vall, &mask, scale, true);
    double worst = 0;
    EXPECT_EQ(count_bad(read_bf16(e, y), ref, 1.2e-2, 0.02 + 1.2e5 * 1e-3, &worst), 0)
        << "split-KV worst " << worst;
    // present = history + the fresh row, bit-exact (a word copy).
    const auto pv = read_bf16(e, pres);
    int bad = 0;
    for (int c2 = 0; c2 < 2; ++c2)
        for (int h = 0; h < Hkv; ++h)
            for (int j = 0; j < kv; ++j)
                for (int d = 0; d < D; ++d) {
                    const size_t src = (static_cast<size_t>(h) * kv + j) * D + d;
                    const float want = c2 == 0 ? kall[src] : vall[src];
                    const float got =
                        pv[((static_cast<size_t>(c2) * Hkv + h) * kv + j) * D + d];
                    if (got != want) ++bad;
                }
    EXPECT_EQ(bad, 0) << "present cache";
}

// Softmax over a bf16 row that is entirely finfo(bf16).min (uniform) or
// entirely -inf (zeros, not NaN), beside an ordinary row.
TEST(Bf16ActivationTest, SoftmaxFullyMaskedBf16Rows) {
    Env e;
    const int rows = 3, n = 64;
    std::vector<float> x = bf16_values(static_cast<size_t>(rows) * n, 121);
    for (int j = 0; j < n; ++j) {
        x[n + j] = kBf16Min;
        x[2 * n + j] = kNegInf;
    }
    auto xi = bf16_in(e, {rows, n}, x);
    auto y = out<uint16_t>(e, {rows, n}, ElemKind::kBFloat16);
    auto op = make_op(e, OpType::SOFTMAX, 2, {{"axis", "-1"}});
    op->onExecute({xi}, {y}, 0);
    submit(e, op.get());
    const auto got = read_bf16(e, y);
    double mx = -1e300, s = 0;
    for (int j = 0; j < n; ++j) mx = std::max(mx, double(x[j]));
    for (int j = 0; j < n; ++j) s += std::exp(x[j] - mx);
    for (int j = 0; j < n; ++j) {
        EXPECT_NEAR(got[j], std::exp(x[j] - mx) / s, 1e-2 * std::exp(x[j] - mx) / s + 1e-5);
        EXPECT_NEAR(got[n + j], 1.0 / n, 1e-4) << "finfo.min row, col " << j;
        EXPECT_EQ(got[2 * n + j], 0.0F) << "-inf row, col " << j;
    }
}

// ------------------------------------------------------- LoadModel (graphs)

namespace bf16act {
std::shared_ptr<vkop::core::Runtime> load(const std::string &file) {
    auto rt = std::make_shared<vkop::core::Runtime>(
        vkop::tests::TestEnv::get_command_pool(),
        std::string(BF16_GATE_DATA) + "/" + file, 0);
    rt->set_backend_buffer(true);
    rt->LoadModel();
    return rt;
}
} // namespace bf16act

TEST(Bf16ActivationTest, LoadModelRunsAnAllowListedGraph) {
    Env e;
    auto rt = load("bf16_gate_add.vkopbin");
    auto x = vkop::core::as_tensor<uint16_t>(rt->GetInput("x"));
    auto y = vkop::core::as_tensor<uint16_t>(rt->GetOutput("y"));
    ASSERT_TRUE(x && y);
    EXPECT_EQ(x->elem_kind(), ElemKind::kBFloat16);
    // A bf16 graph output used to be born fp16 (no bf16 branch in the output
    // loop), so the producer resolved its _fp16 module.
    EXPECT_EQ(y->elem_kind(), ElemKind::kBFloat16);
    std::vector<float> xv(16);
    std::vector<uint16_t> bits(16);
    for (int i = 0; i < 16; ++i) {
        // Exact in bf16 (its step is 2 in [256, 512)); x + b then rounds,
        // and the kernel's round-to-nearest-even pack must land on the same
        // bf16 as the host mirror (core::float_to_bf16), bit for bit.
        xv[i] = 256.0F + 2.0F * i;
        bits[i] = float_to_bf16(xv[i]);
    }
    x->fillToCPU(bits);
    x->copyToGPU(e.cmdpool);
    rt->Run();
    rt->ReadResult();
    const auto got = read_bf16(e, y);
    for (int i = 0; i < 16; ++i) {
        const float b = (static_cast<float>(i) - 7.0F) / 8.0F;
        const float want = bf16_to_float(float_to_bf16(xv[i] + b));
        EXPECT_EQ(got[i], want) << "element " << i;
    }
}

TEST(Bf16ActivationTest, LoadModelRefusesGatedGraphs) {
    expect_refused([] { load("bf16_gate_avgpool.vkopbin"); },
                   "vkop: no bf16 activation kernel for AveragePool "
                   "'pool0'");
    expect_refused([] { load("bf16_gate_mixed.vkopbin"); },
                   "vkop: Add 'add_mixed' mixes bfloat16 activations with a "
                   "float16 input 1");
}

// The graphs the gate used to refuse, run through LoadModel: the loader's
// dtype inference (Cast to=16, Gather's recorded bf16 output) and
// op_shader_fp16 have to land each node on its bf16 route.
TEST(Bf16ActivationTest, LoadModelRunsTheNewBf16Graphs) {
    Env e;
    // Relu(x bf16) -> y bf16. x holds values past fp16's range.
    {
        auto rt = load("bf16_gate_relu.vkopbin");
        auto x = vkop::core::as_tensor<uint16_t>(rt->GetInput("x"));
        auto y = vkop::core::as_tensor<uint16_t>(rt->GetOutput("y"));
        ASSERT_TRUE(x && y);
        EXPECT_EQ(y->elem_kind(), ElemKind::kBFloat16);
        std::vector<uint16_t> bits(16);
        for (int i = 0; i < 16; ++i)
            bits[i] = float_to_bf16((i - 8) * 70000.0F);
        x->fillToCPU(bits);
        x->copyToGPU(e.cmdpool);
        rt->Run();
        rt->ReadResult();
        const auto got = read_bf16(e, y);
        for (int i = 0; i < 16; ++i)
            EXPECT_EQ(got[i], bf16_to_float(bits[i]) > 0
                                  ? bf16_to_float(bits[i])
                                  : 0.0F)
                << "relu element " << i;
    }
    // Cast(x bf16, to=FLOAT) -> y fp32: exact widening.
    {
        auto rt = load("bf16_gate_cast.vkopbin");
        auto x = vkop::core::as_tensor<uint16_t>(rt->GetInput("x"));
        auto y = vkop::core::as_tensor<float>(rt->GetOutput("y"));
        ASSERT_TRUE(x && y);
        std::vector<uint16_t> bits(16);
        for (int i = 0; i < 16; ++i)
            bits[i] = float_to_bf16((i - 8) * 12345.0F);
        x->fillToCPU(bits);
        x->copyToGPU(e.cmdpool);
        rt->Run();
        rt->ReadResult();
        y->copyToCPU(e.cmdpool);
        for (int i = 0; i < 16; ++i)
            EXPECT_EQ((*y)[i], bf16_to_float(bits[i])) << "cast element " << i;
    }
    // Cast(x fp32, to=BFLOAT16) -> y bf16: the loader's to=16 output.
    {
        auto rt = load("bf16_gate_cast16.vkopbin");
        auto x = vkop::core::as_tensor<float>(rt->GetInput("x"));
        auto y = vkop::core::as_tensor<uint16_t>(rt->GetOutput("y"));
        ASSERT_TRUE(x && y);
        EXPECT_EQ(y->elem_kind(), ElemKind::kBFloat16);
        std::vector<float> xv(16);
        for (int i = 0; i < 16; ++i) xv[i] = (i - 8) * 10001.37F;
        x->fillToCPU(xv);
        x->copyToGPU(e.cmdpool);
        rt->Run();
        rt->ReadResult();
        y->copyToCPU(e.cmdpool);
        for (int i = 0; i < 16; ++i)
            EXPECT_EQ((*y)[i], float_to_bf16(xv[i])) << "cast16 element " << i;
    }
    // Gather(table bf16, idx) -> y bf16: a bit copy of rows 3 and 1.
    {
        auto rt = load("bf16_gate_gather.vkopbin");
        auto idx = vkop::core::as_tensor<int64_t>(rt->GetInput("idx"));
        auto y = vkop::core::as_tensor<uint16_t>(rt->GetOutput("y"));
        ASSERT_TRUE(idx && y);
        EXPECT_EQ(y->elem_kind(), ElemKind::kBFloat16);
        std::vector<int64_t> iv{3, 1};
        idx->fillToCPU(iv);
        idx->copyToGPU(e.cmdpool, iv.data());
        rt->Run();
        rt->ReadResult();
        const auto got = read_bf16(e, y);
        for (int c = 0; c < 8; ++c) {
            EXPECT_EQ(got[c], float(3 * 8 + c));
            EXPECT_EQ(got[8 + c], float(1 * 8 + c));
        }
    }
}

// ------------------------------------------------------------ byte movers

// Reshape and Slice never decode an element: a bf16 tensor must come out bit
// for bit, and with its bf16 KIND (the next op's gate keys on it).
TEST(Bf16ActivationTest, ByteMoversKeepBf16Bits) {
    Env e;
    // A non-trivial pattern, including NaN/-inf/-0 words that an fp16
    // decode/encode would canonicalize or round.
    std::vector<uint16_t> bits(48);
    for (size_t i = 0; i < bits.size(); ++i)
        bits[i] = static_cast<uint16_t>(0x3F80u + 37u * i);
    bits[3] = 0x7FC1; // NaN with payload
    bits[4] = 0xFF80; // -inf
    bits[5] = 0x8000; // -0
    auto make = [&](const std::vector<int> &shape) {
        auto t = std::make_shared<Tensor<uint16_t>>(shape);
        t->set_elem_kind(ElemKind::kBFloat16);
        t->fillToCPU(bits);
        t->as_storage_buffer(e.dev);
        t->copyToGPU(e.cmdpool);
        return t;
    };
    auto i64 = [&](const std::vector<int64_t> &v) {
        auto t = std::make_shared<Tensor<int64_t>>(
            std::vector<int>{static_cast<int>(v.size())});
        t->fillToCPU(v);
        auto keep = t->data();
        t->as_storage_buffer(e.dev);
        t->copyToGPU(e.cmdpool, keep.data());
        return t;
    };
    // Slice on the inner axis of [6, 8]: columns 1..6 step 2 -> [6, 3]. Not
    // contiguous, so it runs slice.comp's _bf16 module (an odd row length
    // also exercises the half-word split).
    {
        auto x = make({6, 8});
        auto y = out<uint16_t>(e, {6, 3}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::SLICE, 2);
        op->onExecute({x, i64({1}), i64({7}), i64({1}), i64({2})}, {y}, 0);
        submit(e, op.get());
        y->copyToCPU(e.cmdpool);
        EXPECT_EQ(y->elem_kind(), ElemKind::kBFloat16);
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 3; ++c)
                EXPECT_EQ((*y)[r * 3 + c], bits[r * 8 + 1 + 2 * c])
                    << "Slice r=" << r << " c=" << c;
    }
    // Reshape [6, 8] -> [4, 12]: an alias of the input buffer.
    {
        auto x = make({6, 8});
        auto y = out<uint16_t>(e, {4, 12}, ElemKind::kBFloat16);
        auto op = make_op(e, OpType::RESHAPE, 2);
        op->onExecute({x, i64({4, 12})}, {y}, 0);
        submit(e, op.get());
        y->copyToCPU(e.cmdpool);
        EXPECT_EQ(y->elem_kind(), ElemKind::kBFloat16);
        ASSERT_EQ(y->num_elements(), 48);
        for (int i = 0; i < 48; ++i)
            EXPECT_EQ((*y)[i], bits[i]) << "Reshape element " << i;
    }
}

// The same movers inside a loaded graph: Reshape -> Slice -> (output s, and
// Add -> y). LoadModel's gate admits them, the runtime gives their outputs
// the bf16 kind, and the Add after them runs (it would refuse an fp16-kind
// input beside its bf16 bias).
TEST(Bf16ActivationTest, LoadModelMovesBf16BitsThroughByteMovers) {
    Env e;
    auto rt = load("bf16_gate_movers.vkopbin");
    auto x = vkop::core::as_tensor<uint16_t>(rt->GetInput("x"));
    auto s = vkop::core::as_tensor<uint16_t>(rt->GetOutput("s"));
    auto y = vkop::core::as_tensor<uint16_t>(rt->GetOutput("y"));
    ASSERT_TRUE(x && s && y);
    EXPECT_EQ(s->elem_kind(), ElemKind::kBFloat16);
    EXPECT_EQ(y->elem_kind(), ElemKind::kBFloat16);
    std::vector<uint16_t> bits(16);
    for (int i = 0; i < 16; ++i) bits[i] = float_to_bf16(256.0F + 2.0F * i);
    x->fillToCPU(bits);
    x->copyToGPU(e.cmdpool);
    rt->Run();
    rt->ReadResult();
    s->copyToCPU(e.cmdpool);
    const auto got = read_bf16(e, y);
    // x viewed as [4, 4], columns 1..2.
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 2; ++c) {
            const uint16_t src = bits[r * 4 + 1 + c];
            EXPECT_EQ((*s)[r * 2 + c], src) << "s r=" << r << " c=" << c;
            const float b = (static_cast<float>(r * 2 + c) - 3.0F) / 8.0F;
            EXPECT_EQ(got[r * 2 + c],
                      bf16_to_float(float_to_bf16(bf16_to_float(src) + b)))
                << "y r=" << r << " c=" << c;
        }
    }
}

// The fragment build is now the DEFAULT bf16 route and the workgroup-count
// shape gate is off by default: after the STR=17 shared-stride padding it is
// >= the shared build on every measured shape, including the under-filled
// grids (s16..s64) where it used to lose 8%. This pins the new policy:
//   - default attributes -> fragment build even on an under-filled grid;
//   - `bf16_frag=0` still pins the shared-memory build;
//   - `bf16_frag_shape_gate=1` restores the old grid>=32 gate (under-filled
//     falls back to shared, well-filled takes fragment).
TEST(Bf16ActivationTest, H3AttentionBf16FragShapeGate) {
    Env e;
    const auto &caps = e.dev->shader_caps();
    const bool coop_ok =
        e.dev->is_support_cooperate_matrix() &&
        caps.shader_bfloat16.enabled && caps.shader_bfloat16_coopmat.enabled &&
        caps.vulkan_memory_model.enabled &&
        e.dev->device_traits().subgroup_size == 32 &&
        e.dev->supports_coopmat_bf16_tile(16, 16, 16) &&
        e.dev->device_traits().coopmat1_fragments;
    if (!coop_ok) GTEST_SKIP() << "no maintenance1 fragment support";
    const int D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(static_cast<double>(D)));
    char scale_s[32];
    std::snprintf(scale_s, sizeof(scale_s), "%.9g", scale);

    // BR is 64 for this envelope, so one head of S rows is ceil(S/64)
    // workgroups. H heads multiplies it. The old gate's threshold was 32.
    auto tag_for = [&](int H, int S, const char *frag, const char *gate) {
        const std::vector<int> shape{1, H, S, D};
        const size_t n = static_cast<size_t>(H) * S * D;
        std::vector<std::shared_ptr<ITensor>> ins{
            bf16_in(e, shape, bf16_values(n, 601)),
            bf16_in(e, shape, bf16_values(n, 602)),
            bf16_in(e, shape, bf16_values(n, 603))};
        auto y = out<uint16_t>(e, shape, ElemKind::kBFloat16);
        Attrs a{{"scale", scale_s},
                {"num_heads", std::to_string(H)},
                {"num_kv_heads", std::to_string(H)},
                {"causal", "0"},
                {"flash", "1"},
                {"flash_min_rows", "1"},
                {"flash_min_wgs", "1"},
                {"bf16_coop", "1"}};
        if (frag != nullptr) a["bf16_frag"] = frag;
        if (gate != nullptr) a["bf16_frag_shape_gate"] = gate;
        auto op = make_op(e, OpType::ATTENTION, 2, a);
        op->onExecute(ins, {y}, 0);
        submit(e, op.get());
        return op->route_tag();
    };

    // Default attributes: the fragment build is the default and the gate is
    // off, so even an under-filled grid (H=4, S=64 -> 4 workgroups) takes it.
    EXPECT_EQ(tag_for(4, 64, nullptr, nullptr), std::string("flash_bf16_frag"))
        << "default bf16 route must be the fragment build";
    // The A/B pin still reaches the shared-memory build.
    EXPECT_EQ(tag_for(4, 64, "0", nullptr), std::string("flash_bf16_coop"))
        << "bf16_frag=0 must pin the shared-memory build";
    // The old policy is still available on request: grid gate on, under-filled
    // (4 workgroups < 32) falls back to shared, well-filled admits fragment.
    EXPECT_EQ(tag_for(4, 64, "1", "1"), std::string("flash_bf16_coop"))
        << "bf16_frag_shape_gate=1 must exclude under-filled grids";
    EXPECT_EQ(tag_for(16, 384, "1", "1"), std::string("flash_bf16_frag"))
        << "well-filled grid must take the fragment build";
}
