// Copyright 2026 @junka
// SinCos: the dual-output buffer op behind the duplicate-Concat + Cos/Sin
// fold. Two modes:
//   phase  (1 input):  in [..., L] -> cos/sin [..., L * repeat]
//   table  (2 inputs): int64 positions [S, B, S'] x fp32 M [S, half]
//                      -> cos/sin [B, S', half * repeat]
// Checked in fp32, fp16 (packed half2) and bf16 (_bf16 module), including
// the shape-change / replay bookkeeping the runtime relies on.

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/Bf16Gate.hpp"
#include "core/DType.hpp"
#include "core/runtime.hpp"
#include "ops/OperatorFactory.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

namespace sincos_test {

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

std::unique_ptr<vkop::ops::Operator> make_op(Env &e, int fp16,
                                             const Attrs &attrs = {}) {
    auto op = vkop::ops::create_from_type(OpType::SINCOS, fp16, 0,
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

std::shared_ptr<Tensor<float>> f32_in(Env &e, const std::vector<int> &shape,
                                      const std::vector<float> &v) {
    auto t = std::make_shared<Tensor<float>>(shape);
    t->fillToCPU(v);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::shared_ptr<Tensor<uint16_t>> f16_in(Env &e, const std::vector<int> &shape,
                                         const std::vector<float> &v) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    std::vector<uint16_t> bits(v.size());
    for (size_t i = 0; i < v.size(); ++i) bits[i] = ITensor::fp32_to_fp16(v[i]);
    t->fillToCPU(bits);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::shared_ptr<Tensor<uint16_t>> bf16_in(Env &e, const std::vector<int> &shape,
                                          const std::vector<float> &v) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->set_elem_kind(ElemKind::kBFloat16);
    std::vector<uint16_t> bits(v.size());
    for (size_t i = 0; i < v.size(); ++i) bits[i] = float_to_bf16(v[i]);
    t->fillToCPU(bits);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::shared_ptr<Tensor<int64_t>> i64_in(Env &e, const std::vector<int> &shape,
                                        const std::vector<int64_t> &v) {
    auto t = std::make_shared<Tensor<int64_t>>(shape);
    t->fillToCPU(v);
    auto keep = t->data();
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool, keep.data());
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

std::vector<float> read_f32(Env &e, const std::shared_ptr<Tensor<float>> &t) {
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i) v[i] = (*t)[i];
    return v;
}

std::vector<float> read_bf16(Env &e,
                             const std::shared_ptr<Tensor<uint16_t>> &t) {
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = bf16_to_float((*t)[i]);
    return v;
}

std::vector<float> read_f16(Env &e,
                            const std::shared_ptr<Tensor<uint16_t>> &t) {
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = ITensor::fp16_to_fp32((*t)[i]);
    return v;
}

// Reference phase for a linear output index o in phase mode.
std::vector<float> ref_phase(const std::vector<float> &x, int in_last,
                             int repeat, std::vector<float> *sin_out) {
    const int cols = in_last * repeat;
    const int rows = static_cast<int>(x.size()) / in_last;
    std::vector<float> c(static_cast<size_t>(rows) * cols);
    std::vector<float> s(c.size());
    for (int o = 0; o < rows * cols; ++o) {
        int row = o / cols;
        int f = (o % cols) % in_last;
        float p = x[static_cast<size_t>(row) * in_last + f];
        c[o] = std::cos(p);
        s[o] = std::sin(p);
    }
    if (sin_out) *sin_out = s;
    return c;
}

std::vector<float> ref_table(const std::vector<int64_t> &pos,
                             const std::vector<float> &m, int sections,
                             int bs, int half, int repeat,
                             std::vector<float> *sin_out) {
    const int cols = half * repeat;
    std::vector<float> c(static_cast<size_t>(bs) * cols);
    std::vector<float> s(c.size());
    for (int o = 0; o < bs * cols; ++o) {
        int row = o / cols;
        int f = (o % cols) % half;
        float phase = 0.0F;
        for (int k = 0; k < sections; ++k) {
            float p = static_cast<float>(
                pos[static_cast<size_t>(k) * bs + row]);
            phase += p * m[static_cast<size_t>(k) * half + f];
        }
        c[o] = std::cos(phase);
        s[o] = std::sin(phase);
    }
    if (sin_out) *sin_out = s;
    return c;
}

void expect_close(const std::vector<float> &got,
                  const std::vector<float> &want, float tol, const char *tag) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], want[i], tol) << tag << " at " << i;
    }
}

TEST(SinCosTest, PhaseFp32Repeat2) {
    Env e;
    std::vector<int> shape{3, 5};
    std::vector<float> x(15);
    for (int i = 0; i < 15; ++i) x[i] = -3.0F + 0.43F * i;
    auto tin = f32_in(e, shape, x);
    auto op = make_op(e, 0, {{"repeat", "2"}});
    auto oc = out<float>(e, {3, 5}, ElemKind::kFloat32);
    auto os = out<float>(e, {3, 5}, ElemKind::kFloat32);
    op->onExecute({tin}, {oc, os}, 0);
    submit(e, op.get());
    std::vector<float> rs;
    auto rc = ref_phase(x, 5, 2, &rs);
    EXPECT_EQ(oc->getShape(), std::vector<int>({3, 10}));
    EXPECT_EQ(os->getShape(), std::vector<int>({3, 10}));
    expect_close(read_f32(e, oc), rc, 1e-4F, "cos");
    expect_close(read_f32(e, os), rs, 1e-4F, "sin");
}

TEST(SinCosTest, PhaseFp16AndBf16OddTotal) {
    Env e;
    // Total 5*3 = 15 -> repeated 2 = 30 output elements; odd last row too:
    // [2, 3] repeat 1 = 6 (even), and [2, 5] repeat 1 = 10. Use an odd output
    // count to exercise the high-lane guard: [1, 3] repeat 3 = 9.
    std::vector<int> shape{1, 3};
    std::vector<float> x{-1.0F, 0.0F, 2.5F};
    std::vector<float> rs;
    auto rc = ref_phase(x, 3, 3, &rs);

    auto tin16 = f16_in(e, shape, x);
    auto op16 = make_op(e, 1, {{"repeat", "3"}});
    auto oc16 = out<uint16_t>(e, {1, 3}, ElemKind::kFloat16);
    auto os16 = out<uint16_t>(e, {1, 3}, ElemKind::kFloat16);
    op16->onExecute({tin16}, {oc16, os16}, 0);
    submit(e, op16.get());
    expect_close(read_f16(e, oc16), rc, 2e-3F, "fp16 cos");
    expect_close(read_f16(e, os16), rs, 2e-3F, "fp16 sin");

    auto tinb = bf16_in(e, shape, x);
    auto opb = make_op(e, 2, {{"repeat", "3"}});
    auto ocb = out<uint16_t>(e, {1, 3}, ElemKind::kBFloat16);
    auto osb = out<uint16_t>(e, {1, 3}, ElemKind::kBFloat16);
    opb->onExecute({tinb}, {ocb, osb}, 0);
    submit(e, opb.get());
    expect_close(read_bf16(e, ocb), rc, 2e-2F, "bf16 cos");
    expect_close(read_bf16(e, osb), rs, 2e-2F, "bf16 sin");
}

TEST(SinCosTest, TableFp32Fp16Bf16) {
    Env e;
    const int sections = 3, b = 2, s = 4, half = 5;
    const int bs = b * s;
    std::vector<int64_t> pos(static_cast<size_t>(sections) * bs);
    for (int k = 0; k < sections; ++k)
        for (int r = 0; r < bs; ++r)
            pos[static_cast<size_t>(k) * bs + r] = k * 7 + r * 3 - 2 + (r & 1);
    std::vector<float> m(static_cast<size_t>(sections) * half);
    for (int i = 0; i < sections * half; ++i)
        m[i] = 0.013F * (i + 1) * ((i & 1) ? -1.0F : 1.0F);
    // Non-dyadic positions exercise sign handling in the low-32-bit decode.
    pos[bs] = -17;
    auto tpos = i64_in(e, {sections, b, s}, pos);
    auto tm = f32_in(e, {sections, half}, m);
    std::vector<float> rs;
    auto rc = ref_table(pos, m, sections, bs, half, 2, &rs);

    // fp32
    {
        auto op = make_op(e, 0, {{"repeat", "2"}});
        auto oc = out<float>(e, {b, s, half * 2}, ElemKind::kFloat32);
        auto os_ = out<float>(e, {b, s, half * 2}, ElemKind::kFloat32);
        op->onExecute({tpos, tm}, {oc, os_}, 0);
        submit(e, op.get());
        EXPECT_EQ(oc->getShape(), std::vector<int>({b, s, half * 2}));
        expect_close(read_f32(e, oc), rc, 1e-4F, "table fp32 cos");
        expect_close(read_f32(e, os_), rs, 1e-4F, "table fp32 sin");
    }
    // fp16
    {
        auto op = make_op(e, 1, {{"repeat", "2"}});
        auto oc = out<uint16_t>(e, {b, s, half * 2}, ElemKind::kFloat16);
        auto os_ = out<uint16_t>(e, {b, s, half * 2}, ElemKind::kFloat16);
        op->onExecute({tpos, tm}, {oc, os_}, 0);
        submit(e, op.get());
        expect_close(read_f16(e, oc), rc, 3e-3F, "table fp16 cos");
        expect_close(read_f16(e, os_), rs, 3e-3F, "table fp16 sin");
    }
    // bf16
    {
        auto op = make_op(e, 2, {{"repeat", "2"}});
        auto oc = out<uint16_t>(e, {b, s, half * 2}, ElemKind::kBFloat16);
        auto os_ = out<uint16_t>(e, {b, s, half * 2}, ElemKind::kBFloat16);
        op->onExecute({tpos, tm}, {oc, os_}, 0);
        submit(e, op.get());
        expect_close(read_bf16(e, oc), rc, 2e-2F, "table bf16 cos");
        expect_close(read_bf16(e, os_), rs, 2e-2F, "table bf16 sin");
    }
}

TEST(SinCosTest, ShapeChangeIsReported) {
    Env e;
    auto op = make_op(e, 0, {{"repeat", "2"}});
    auto oc = out<float>(e, {1, 2}, ElemKind::kFloat32);
    auto os_ = out<float>(e, {1, 2}, ElemKind::kFloat32);
    std::vector<float> x1{1.0F, 2.0F};
    auto t1 = f32_in(e, {1, 2}, x1);
    op->onExecute({t1}, {oc, os_}, 0);
    submit(e, op.get());
    EXPECT_TRUE(op->recording_changes_per_round());
    EXPECT_FALSE(op->did_host_work_last_round());
    EXPECT_EQ(oc->getShape(), std::vector<int>({1, 4}));

    // Same shape again: no change.
    std::vector<float> x2{0.5F, -0.5F};
    auto t2 = f32_in(e, {1, 2}, x2);
    op->onExecute({t2}, {oc, os_}, 0);
    submit(e, op.get());
    EXPECT_FALSE(op->recording_changes_per_round());

    // Prefill -> decode shape move.
    std::vector<float> x3(12, 1.0F);
    auto t3 = f32_in(e, {3, 4}, x3);
    op->onExecute({t3}, {oc, os_}, 0);
    submit(e, op.get());
    EXPECT_TRUE(op->recording_changes_per_round());
    EXPECT_EQ(oc->getShape(), std::vector<int>({3, 8}));
    EXPECT_EQ(os_->getShape(), std::vector<int>({3, 8}));
    std::vector<float> rs;
    auto rc = ref_phase(x3, 4, 2, &rs);
    expect_close(read_f32(e, oc), rc, 1e-4F, "cos after resize");
    expect_close(read_f32(e, os_), rs, 1e-4F, "sin after resize");
}

TEST(SinCosTest, InvalidInputsThrow) {
    Env e;
    // repeat <= 0 rejected at setAttribute.
    EXPECT_THROW(make_op(e, 0, {{"repeat", "0"}}), std::runtime_error);
    EXPECT_THROW(make_op(e, 0, {{"repeat", "-2"}}), std::runtime_error);
    EXPECT_THROW(make_op(e, 0, {{"repeat", "abc"}}), std::runtime_error);

    auto op = make_op(e, 0, {{"repeat", "2"}});
    auto tin = f32_in(e, {2, 3}, std::vector<float>(6, 0.1F));
    auto oc = out<float>(e, {2, 3}, ElemKind::kFloat32);
    auto os_ = out<float>(e, {2, 3}, ElemKind::kFloat32);
    // Wrong output arity.
    EXPECT_THROW(op->onExecute({tin}, {oc}, 0), std::runtime_error);
    // Wrong input arity.
    EXPECT_THROW(op->onExecute({}, {oc, os_}, 0), std::runtime_error);
    EXPECT_THROW(op->onExecute({tin, tin, tin}, {oc, os_}, 0),
                 std::runtime_error);
    // Phase mode dtype mismatch between input and outputs.
    auto tm = f32_in(e, {3, 4}, std::vector<float>(12, 0.0F));
    auto oc16 = out<uint16_t>(e, {2, 3}, ElemKind::kFloat16);
    auto os16 = out<uint16_t>(e, {2, 3}, ElemKind::kFloat16);
    EXPECT_THROW(op->onExecute({tin}, {oc16, os16}, 0), std::runtime_error);
    // Table mode non-int64 positions / non-fp32 M.
    EXPECT_THROW(op->onExecute({tin, tm}, {oc, os_}, 0), std::runtime_error);
    auto tpos = i64_in(e, {3, 2, 2}, std::vector<int64_t>(12, 1));
    EXPECT_THROW(op->onExecute({tpos, tin}, {oc, os_}, 0), std::runtime_error);
    // Table mode M rows != sections.
    auto tm2 = f32_in(e, {4, 2}, std::vector<float>(8, 0.0F));
    EXPECT_THROW(op->onExecute({tpos, tm2}, {oc, os_}, 0), std::runtime_error);
}

TEST(SinCosTest, Bf16GateAllowsSinCosAndItsFp32M) {
    using vkop::core::bf16_activation_op;
    using vkop::core::bf16_other_float_ok;
    EXPECT_TRUE(bf16_activation_op(OpType::SINCOS));
    EXPECT_TRUE(bf16_other_float_ok(OpType::SINCOS, false, 1,
                                    ElemKind::kFloat32));
    EXPECT_FALSE(bf16_other_float_ok(OpType::SINCOS, false, 0,
                                     ElemKind::kFloat32));
    EXPECT_FALSE(bf16_other_float_ok(OpType::SINCOS, true, 1,
                                     ElemKind::kFloat32));
}

TEST(SinCosTest, ShaderDtypeFollowsOutput) {
    using vkop::core::op_shader_fp16;
    Env e;
    auto tpos = i64_in(e, {3, 1, 1}, std::vector<int64_t>(3, 1));
    auto tm = f32_in(e, {3, 4}, std::vector<float>(12, 0.0F));
    auto f32_out = out<float>(e, {1, 1, 4}, ElemKind::kFloat32);
    auto f16_out = out<uint16_t>(e, {1, 1, 4}, ElemKind::kFloat16);
    auto bf16_out = out<uint16_t>(e, {1, 1, 4}, ElemKind::kBFloat16);
    EXPECT_EQ(op_shader_fp16(OpType::SINCOS, tpos.get(), f32_out.get(), 1), 0);
    EXPECT_EQ(op_shader_fp16(OpType::SINCOS, tpos.get(), f16_out.get(), 0), 1);
    EXPECT_EQ(op_shader_fp16(OpType::SINCOS, tpos.get(), bf16_out.get(), 0), 2);
    EXPECT_EQ(op_shader_fp16(OpType::SINCOS, tm.get(), bf16_out.get(), 0), 2);
}

} // namespace sincos_test
