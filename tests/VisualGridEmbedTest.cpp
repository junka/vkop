// Copyright 2026 @junka
// VisualGridEmbed: the host-only op behind fold_visual_grid_embed. Evaluates
// the visual tower's grid-index / bilinear-embed / RoPE-phase chain directly
// on the host and caches it on the grid_thw fingerprint.
//
// Checked against a reference implementation of the exporter math (see
// llm/exporter/export/qwen3vl_visual_dynamic.py) in fp32, fp16 and bf16, plus
// grid reuse, grid change, shape reporting and the bf16-gate answers.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/Bf16Gate.hpp"
#include "core/DType.hpp"
#include "core/Tensor.hpp"
#include "core/runtime.hpp"
#include "ops/OperatorFactory.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

namespace visual_grid_embed_test {

using vkop::core::bf16_to_float;
using vkop::core::ElemKind;
using vkop::core::float_to_bf16;
using vkop::core::ITensor;
using vkop::core::Tensor;
using vkop::ops::OpType;
using Attrs = std::unordered_map<std::string, std::string>;

namespace {
constexpr int kM = 2;
constexpr int kN = 4;
constexpr int kMaxGrid = 8;
constexpr int kHidden = 8;
constexpr int kHalf = 4;
constexpr int kRows = kMaxGrid / 2 + 1;
constexpr int kTableLen = kRows * kMaxGrid;
} // namespace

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
    auto op = vkop::ops::create_from_type(OpType::VISUAL_GRID_EMBED, fp16, 0,
                                          /*backend_buffer=*/true);
    op->set_runtime_device(e.dev, e.cmdpool);
    Attrs a = {{"spatial_merge", std::to_string(kM)},
               {"num_grid_per_side", std::to_string(kN)},
               {"max_grid", std::to_string(kMaxGrid)}};
    for (const auto &kv : attrs) a[kv.first] = kv.second;
    op->setAttribute(a);
    return op;
}

void submit(Env &e, vkop::ops::Operator *op) {
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(e.dev->getComputeQueue(), info);
    cmd->wait();
    e.dev->wait_all_done();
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

std::shared_ptr<Tensor<float>> f32_in(Env &e, const std::vector<int> &shape,
                                      const std::vector<float> &v) {
    auto t = std::make_shared<Tensor<float>>(shape);
    t->fillToCPU(v);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::shared_ptr<Tensor<uint16_t>>
f16_in(Env &e, const std::vector<int> &shape, const std::vector<float> &v) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    std::vector<uint16_t> bits(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        bits[i] = ITensor::fp32_to_fp16(v[i]);
    t->fillToCPU(bits);
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
    return t;
}

std::shared_ptr<Tensor<uint16_t>>
bf16_in(Env &e, const std::vector<int> &shape, const std::vector<float> &v) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->set_elem_kind(ElemKind::kBFloat16);
    std::vector<uint16_t> bits(v.size());
    for (size_t i = 0; i < v.size(); ++i) bits[i] = float_to_bf16(v[i]);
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

std::vector<float> read_f32(Env &e, const std::shared_ptr<Tensor<float>> &t) {
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i) v[i] = (*t)[i];
    return v;
}

std::vector<float> read_f16(Env &e, const std::shared_ptr<Tensor<uint16_t>> &t) {
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = ITensor::fp16_to_fp32((*t)[i]);
    return v;
}

std::vector<float> read_bf16(Env &e, const std::shared_ptr<Tensor<uint16_t>> &t) {
    t->copyToCPU(e.cmdpool);
    std::vector<float> v(t->num_elements());
    for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_float((*t)[i]);
    return v;
}

// ---- tables matching qwen3vl_visual_dynamic.VisualDynamic ----
float r16(float x) {
    return ITensor::fp16_to_fp32(ITensor::fp32_to_fp16(x));
}
float rbf(float x) { return bf16_to_float(float_to_bf16(x)); }

struct Tables {
    std::vector<int64_t> lin_fl;
    std::vector<float> lin_dh;
    std::vector<float> pos_embed;
    std::vector<float> inv_hi;
    std::vector<float> inv_lo;
};

Tables make_tables() {
    Tables t;
    t.lin_fl.assign(kTableLen, 0);
    t.lin_dh.assign(kTableLen, 0.0F);
    for (int h = 2; h <= kMaxGrid; h += 2) {
        for (int i = 0; i < h; ++i) {
            float lin = (i == 0) ? 0.0F
                          : (i == h - 1)
                              ? static_cast<float>(kN - 1)
                              : static_cast<float>(kN - 1) * i / (h - 1);
            int f = static_cast<int>(std::floor(lin));
            t.lin_dh[h / 2 * kMaxGrid + i] = lin - static_cast<float>(f);
            t.lin_fl[h / 2 * kMaxGrid + i] = f;
        }
    }
    const int pe_rows = kN * kN + kN + 1;
    t.pos_embed.resize(static_cast<size_t>(pe_rows) * kHidden);
    // The export stores the table as fp16 (pos_embed_padded dtype 10) and the
    // Gather node reads it at fp16, so every artifact sees these values
    // rounded to fp16 even when the blend itself runs in fp32.
    for (int r = 0; r < pe_rows; ++r)
        for (int c = 0; c < kHidden; ++c)
            t.pos_embed[static_cast<size_t>(r) * kHidden + c] =
                r16(std::sin(0.37F * r + 0.11F * c));
    t.inv_hi.assign(kHalf, 0.0F);
    t.inv_lo.assign(kHalf, 0.0F);
    for (int k = 0; k < kHalf / 2; ++k) {
        t.inv_hi[k] = 0.5F * (k + 1);
        t.inv_lo[k + kHalf / 2] = 0.5F * (k + 1);
    }
    return t;
}


// Reference: the exporter's per-node arithmetic (weights rounded each node,
// blend in the advertised order, phase = row*hi + col*lo in fp32).
void ref_outputs(const Tables &t, int h, int w, ElemKind wkind,
                 std::vector<float> &out0, std::vector<float> &out1) {
    const int S = h * w;
    out0.assign(static_cast<size_t>(S) * kHidden, 0.0F);
    out1.assign(static_cast<size_t>(S) * kHalf, 0.0F);
    auto rd = [&](float x) {
        return wkind == ElemKind::kFloat16 ? r16(x)
             : wkind == ElemKind::kBFloat16 ? rbf(x) : x;
    };
    int tok = 0;
    for (int rb = 0; rb < h / kM; ++rb)
        for (int cb = 0; cb < w / kM; ++cb)
            for (int ir = 0; ir < kM; ++ir)
                for (int ic = 0; ic < kM; ++ic) {
                    const int hi = rb * kM + ir;
                    const int wi = cb * kM + ic;
                    const int hrow = (h / kM) * kMaxGrid;
                    const int wrow = (w / kM) * kMaxGrid;
                    const int64_t hf = t.lin_fl[hrow + hi];
                    const int64_t wf = t.lin_fl[wrow + wi];
                    const float dh = rd(t.lin_dh[hrow + hi]);
                    const float dw = rd(t.lin_dh[wrow + wi]);
                    const float odh = rd(1.0F - dh);
                    const float odw = rd(1.0F - dw);
                    float wt[4] = {rd(odh * odw), rd(odh * dw),
                                   rd(dh * odw), rd(dh * dw)};
                    // Cast(to=10 fp16) of the weight before the blend (a
                    // no-op in the fp16 artifact, where it was removed)
                    for (float &x : wt) x = r16(x);
                    const int64_t base = hf * kN + wf;
                    const int64_t idx[4] = {base, base + 1, base + kN,
                                            base + kN + 1};
                    const int pe_rows = kN * kN + kN + 1;
                    for (int c = 0; c < kHidden; ++c) {
                        float acc = 0.0F;
                        for (int k = 0; k < 4; ++k) {
                            float g = 0.0F;
                            if (idx[k] >= 0 && idx[k] < pe_rows) {
                                g = t.pos_embed[static_cast<size_t>(idx[k]) *
                                                kHidden + c];
                                if (wkind == ElemKind::kBFloat16) g = rbf(g);
                            }
                            acc = (k == 0) ? g * wt[k] : acc + g * wt[k];
                        }
                        out0[static_cast<size_t>(tok) * kHidden + c] = acc;
                    }
                    for (int k = 0; k < kHalf; ++k) {
                        out1[static_cast<size_t>(tok) * kHalf + k] =
                            static_cast<float>(hi) * t.inv_hi[k] +
                            static_cast<float>(wi) * t.inv_lo[k];
                    }
                    ++tok;
                }
}

void expect_close(const std::vector<float> &got,
                  const std::vector<float> &want, float tol, const char *tag) {
    ASSERT_EQ(got.size(), want.size()) << tag;
    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], want[i], tol) << tag << " at " << i;
    }
}

struct Fixture {
    Env e;
    Tables tbl = make_tables();
    std::vector<std::shared_ptr<ITensor>> inputs;
    Fixture() {
        inputs = {i64_in(e, {1, 3}, std::vector<int64_t>{1, 4, 6}),
                  i64_in(e, {kTableLen}, tbl.lin_fl),
                  f32_in(e, {kTableLen}, tbl.lin_dh),
                  f32_in(e, {kN * kN + kN + 1, kHidden}, tbl.pos_embed),
                  f32_in(e, {kHalf}, tbl.inv_hi),
                  f32_in(e, {kHalf}, tbl.inv_lo)};
    }
};

TEST(VisualGridEmbedTest, Fp32MatchesReferenceAndReportsShape) {
    Fixture f;
    auto op = make_op(f.e, 0);
    auto o0 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    auto o1 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    op->onExecute(f.inputs, {o0, o1}, 0);
    submit(f.e, op.get());
    EXPECT_EQ(o0->getShape(), std::vector<int>({24, kHidden}));
    EXPECT_EQ(o1->getShape(), std::vector<int>({24, kHalf}));
    std::vector<float> e0, e1;
    ref_outputs(f.tbl, 4, 6, ElemKind::kFloat32, e0, e1);
    expect_close(read_f32(f.e, o0), e0, 1e-5F, "fp32 embed");
    expect_close(read_f32(f.e, o1), e1, 1e-6F, "fp32 phase");
}

TEST(VisualGridEmbedTest, Fp16WeightsRoundAndBlendAtFp16) {
    Fixture f;
    // fp16 artifact: lin_dh is fp16, pos_embed table fp16, output fp16.
    std::vector<float> dh16(f.tbl.lin_dh.size());
    for (size_t i = 0; i < dh16.size(); ++i) dh16[i] = r16(f.tbl.lin_dh[i]);
    std::vector<float> pe16(f.tbl.pos_embed.size());
    for (size_t i = 0; i < pe16.size(); ++i) pe16[i] = r16(f.tbl.pos_embed[i]);
    auto inputs = f.inputs;
    inputs[2] = f16_in(f.e, {kTableLen}, dh16);
    inputs[3] = f16_in(f.e, {kN * kN + kN + 1, kHidden}, pe16);
    auto op = make_op(f.e, 1);
    auto o0 = out<uint16_t>(f.e, {1, 1}, ElemKind::kFloat16);
    auto o1 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    op->onExecute(inputs, {o0, o1}, 0);
    submit(f.e, op.get());
    Tables t = f.tbl;
    t.lin_dh = dh16;
    t.pos_embed = pe16;
    std::vector<float> e0, e1;
    ref_outputs(t, 4, 6, ElemKind::kFloat16, e0, e1);
    for (float &x : e0) x = r16(x);
    expect_close(read_f16(f.e, o0), e0, 1e-4F, "fp16 embed");
    expect_close(read_f32(f.e, o1), e1, 1e-6F, "fp16 phase");
}

TEST(VisualGridEmbedTest, Bf16OutputRoundsGatherAndBlend) {
    Fixture f;
    // bf16 artifact: lin_dh stays fp32, pos_embed table fp16, the weight chain
    // is bf16, the Gather output is bf16, Cast(to=10 fp16) repacks it, the blend
    // accumulates in bf16, and the phase output stays fp32.
    std::vector<float> pe16(f.tbl.pos_embed.size());
    for (size_t i = 0; i < pe16.size(); ++i) pe16[i] = r16(f.tbl.pos_embed[i]);
    auto inputs = f.inputs;
    inputs[3] = f16_in(f.e, {kN * kN + kN + 1, kHidden}, pe16);
    auto op = make_op(f.e, 2);
    auto o0 = out<uint16_t>(f.e, {1, 1}, ElemKind::kBFloat16);
    auto o1 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    op->onExecute(inputs, {o0, o1}, 0);
    submit(f.e, op.get());
    Tables t = f.tbl;
    t.pos_embed = pe16;
    std::vector<float> e0, e1;
    ref_outputs(t, 4, 6, ElemKind::kBFloat16, e0, e1);
    expect_close(read_bf16(f.e, o0), e0, 1e-2F, "bf16 embed");
    expect_close(read_f32(f.e, o1), e1, 1e-6F, "bf16 phase");
}

TEST(VisualGridEmbedTest, GridReuseAndChange) {
    Fixture f;
    auto op = make_op(f.e, 0);
    auto o0 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    auto o1 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    op->onExecute(f.inputs, {o0, o1}, 0);
    submit(f.e, op.get());
    std::vector<float> e0, e1, got0, got1;
    ref_outputs(f.tbl, 4, 6, ElemKind::kFloat32, e0, e1);
    got0 = read_f32(f.e, o0);
    expect_close(got0, e0, 1e-5F, "first grid");
    // Same grid: the cached bytes come back (no host work reported).
    op->onExecute(f.inputs, {o0, o1}, 0);
    submit(f.e, op.get());
    EXPECT_TRUE(op->refresh_dynamic_params(f.inputs, {o0, o1}));
    expect_close(read_f32(f.e, o0), e0, 1e-5F, "reused grid");
    // Different grid resizes and recomputes.
    f.inputs[0] = i64_in(f.e, {1, 3}, std::vector<int64_t>{1, 2, 8});
    op->onExecute(f.inputs, {o0, o1}, 0);
    submit(f.e, op.get());
    EXPECT_EQ(o0->getShape(), std::vector<int>({16, kHidden}));
    ref_outputs(f.tbl, 2, 8, ElemKind::kFloat32, e0, e1);
    expect_close(read_f32(f.e, o0), e0, 1e-5F, "changed grid embed");
    expect_close(read_f32(f.e, o1), e1, 1e-6F, "changed grid phase");
    // A grid with the SAME token count but different h/w (4x6 -> 6x4) keeps
    // the buffer and shape, so the payload generation must still re-upload
    // the new bytes rather than reuse the old buffer contents.
    f.inputs[0] = i64_in(f.e, {1, 3}, std::vector<int64_t>{1, 6, 4});
    op->onExecute(f.inputs, {o0, o1}, 0);
    submit(f.e, op.get());
    EXPECT_EQ(o0->getShape(), std::vector<int>({24, kHidden}));
    ref_outputs(f.tbl, 6, 4, ElemKind::kFloat32, e0, e1);
    std::vector<float> got0b = read_f32(f.e, o0);
    std::vector<float> got1b = read_f32(f.e, o1);
    std::vector<float> ref0_same, ref1_same;
    ref_outputs(f.tbl, 4, 6, ElemKind::kFloat32, ref0_same, ref1_same);
    bool differs = false;
    for (size_t i = 0; i < e0.size(); ++i)
        if (std::fabs(e0[i] - ref0_same[i]) > 1e-4F) differs = true;
    ASSERT_TRUE(differs);  // the two grids really produce different bytes
    expect_close(got0b, e0, 1e-5F, "same-count grid embed");
    expect_close(got1b, e1, 1e-6F, "same-count grid phase");
}

TEST(VisualGridEmbedTest, InvalidInputsThrow) {
    Fixture f;
    auto op = make_op(f.e, 0);
    auto o0 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    auto o1 = out<float>(f.e, {1, 1}, ElemKind::kFloat32);
    // Odd grid edge is not a multiple of spatial_merge.
    auto bad = f.inputs;
    bad[0] = i64_in(f.e, {1, 3}, std::vector<int64_t>{1, 3, 4});
    EXPECT_THROW(op->onExecute(bad, {o0, o1}, 0), std::runtime_error);
    // grid_t != 1.
    bad[0] = i64_in(f.e, {1, 3}, std::vector<int64_t>{2, 4, 4});
    EXPECT_THROW(op->onExecute(bad, {o0, o1}, 0), std::runtime_error);
    // Missing inputs.
    EXPECT_THROW(op->onExecute({f.inputs[0]}, {o0, o1}, 0),
                 std::runtime_error);
    // Not int64 grid.
    bad = f.inputs;
    bad[0] = f32_in(f.e, {1, 3}, {1, 4, 4});
    EXPECT_THROW(op->onExecute(bad, {o0, o1}, 0), std::runtime_error);
}

TEST(VisualGridEmbedTest, Bf16GateAllowsVisualGridEmbed) {
    using vkop::core::bf16_activation_op;
    using vkop::core::bf16_other_float_ok;
    EXPECT_TRUE(bf16_activation_op(OpType::VISUAL_GRID_EMBED));
    // Table slots 2..5 (lin_dh, pos_embed, inv_hi, inv_lo) are leaves at any
    // width; grid_thw (0) and lin_fl (1) are int64, not float.
    for (int idx : {2, 3, 4, 5}) {
        EXPECT_TRUE(bf16_other_float_ok(OpType::VISUAL_GRID_EMBED, false, idx,
                                        ElemKind::kFloat32));
    }
    EXPECT_TRUE(bf16_other_float_ok(OpType::VISUAL_GRID_EMBED, true, 1,
                                    ElemKind::kFloat32));
    EXPECT_FALSE(bf16_other_float_ok(OpType::VISUAL_GRID_EMBED, true, 0,
                                     ElemKind::kFloat32));
}

TEST(VisualGridEmbedTest, ShaderDtypeFollowsOutput) {
    using vkop::core::op_shader_fp16;
    Env e;
    auto grid = i64_in(e, {1, 3}, std::vector<int64_t>{1, 4, 4});
    auto f32_out = out<float>(e, {1, 1}, ElemKind::kFloat32);
    auto f16_out = out<uint16_t>(e, {1, 1}, ElemKind::kFloat16);
    auto bf16_out = out<uint16_t>(e, {1, 1}, ElemKind::kBFloat16);
    EXPECT_EQ(op_shader_fp16(OpType::VISUAL_GRID_EMBED, grid.get(),
                             f32_out.get(), 1), 0);
    EXPECT_EQ(op_shader_fp16(OpType::VISUAL_GRID_EMBED, grid.get(),
                             f16_out.get(), 0), 1);
    EXPECT_EQ(op_shader_fp16(OpType::VISUAL_GRID_EMBED, grid.get(),
                             bf16_out.get(), 0), 2);
}

} // namespace visual_grid_embed_test
