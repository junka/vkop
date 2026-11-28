// Copyright 2025 @junka
//
// MoeExpertPager on a converted model: the slot a MatMul reads takes another
// expert's checkpoint bytes, and the next Run() computes with that expert.
//
// The fixture (make_moe_pager_fixture.py) goes through the real converter:
// one gated expert MLP, y = ((x Wg^T) * (x Wu^T)) Wd^T, top_k 1, three experts
// in a bf16 "checkpoint" laid out in name order with gaps, so a lookup by
// (layer, proj, expert) -- not `first + e * size` -- is what finds them. The
// reference recomputes y on the host from the same catalog bytes; what is
// under test is that the pager puts them in the buffer the graph reads, in
// the layout it reads them in, converted bf16 -> fp16.
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/DType.hpp"
#include "core/MoeExpertPager.hpp"
#include "core/WeightPager.hpp"
#include "core/runtime.hpp"
#include "model/load.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

namespace {

using vkop::core::bf16_to_float;
using vkop::core::ITensor;
using vkop::core::MoeExpertPager;
using vkop::core::WeightPager;

constexpr int kH = 8;
constexpr int kI = 4;
constexpr int kE = 3;

const std::string kModel =
    std::string(MOE_PAGER_DATA) + "/moe_pager.vkopbin";

std::shared_ptr<vkop::core::Runtime> load() {
    if (!vkop::tests::TestEnv::is_initialized())
        vkop::tests::TestEnv::initialize();
    auto rt = std::make_shared<vkop::core::Runtime>(
        vkop::tests::TestEnv::get_command_pool(), kModel, 1);
    rt->set_backend_buffer(true);
    rt->LoadModel();
    return rt;
}

std::vector<float> x_values() {
    std::vector<float> x(kH);
    for (int i = 0; i < kH; ++i) x[i] = 0.25F * static_cast<float>(i - 3);
    return x;
}

// Expert e's (proj) matrix, (out, in), decoded from the catalog's bytes.
std::vector<float> expert(const vkop::load::VkModel &m, const std::string &proj,
                          int e) {
    for (const auto &r : m.moe_experts) {
        if (r.proj != proj || r.expert_id != e) continue;
        std::ifstream f(std::string(MOE_PAGER_DATA) + "/" + r.source,
                        std::ios::binary);
        f.seekg(static_cast<std::streamoff>(r.offset));
        std::vector<uint16_t> bits(r.size / 2);
        f.read(reinterpret_cast<char *>(bits.data()),
               static_cast<std::streamsize>(r.size));
        std::vector<float> out(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) out[i] = bf16_to_float(bits[i]);
        return out;
    }
    ADD_FAILURE() << "no catalog row for " << proj << " expert " << e;
    return {};
}

std::vector<float> reference(const vkop::load::VkModel &m, int e) {
    const auto x = x_values();
    const auto wg = expert(m, "gate_proj", e);
    const auto wu = expert(m, "up_proj", e);
    const auto wd = expert(m, "down_proj", e);
    std::vector<float> h(kI), y(kH, 0.0F);
    for (int n = 0; n < kI; ++n) {
        float g = 0, u = 0;
        for (int k = 0; k < kH; ++k) {
            g += x[k] * wg[n * kH + k];
            u += x[k] * wu[n * kH + k];
        }
        h[n] = g * u;
    }
    for (int n = 0; n < kH; ++n)
        for (int k = 0; k < kI; ++k) y[n] += h[k] * wd[n * kI + k];
    return y;
}

std::vector<float> run(const std::shared_ptr<vkop::core::Runtime> &rt) {
    auto pool = vkop::tests::TestEnv::get_command_pool();
    auto x = vkop::core::as_tensor<uint16_t>(rt->GetInput("x"));
    auto y = vkop::core::as_tensor<uint16_t>(rt->GetOutput("y"));
    EXPECT_TRUE(x && y);
    if (!x || !y) return {};
    std::vector<uint16_t> xv;
    for (float v : x_values()) xv.push_back(ITensor::fp32_to_fp16(v));
    x->fillToCPU(xv);
    x->copyToGPU(pool, xv.data());
    rt->Run();
    rt->ReadResult();
    y->copyToCPU(pool);
    std::vector<float> out(kH);
    for (int i = 0; i < kH; ++i) out[i] = ITensor::fp16_to_fp32((*y)[i]);
    return out;
}

void expect_near(const std::vector<float> &got, const std::vector<float> &want,
                 const std::string &what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    for (size_t i = 0; i < got.size(); ++i)
        EXPECT_NEAR(got[i], want[i], 2e-3F + 2e-3F * std::fabs(want[i]))
            << what << " y[" << i << "]";
}

TEST(MoeExpertPagerTest, TablesDescribeTheSlots) {
    vkop::load::VkModel m(kModel);
    EXPECT_EQ(m.moe_top_k, 1);
    EXPECT_EQ(m.moe_num_experts, kE);
    ASSERT_EQ(m.moe_router_outputs.size(), 1U);
    EXPECT_EQ(m.moe_experts.size(), 3U * kE);
    ASSERT_EQ(m.moe_slots.size(), 3U);
    for (const auto &s : m.moe_slots) {
        EXPECT_EQ(s.expert_id, 0);
        // A slot is an ordinary weight with a payload, in (out, in) layout.
        const auto &init = m.initializers.at(s.name);
        EXPECT_EQ(init.dtype, "float16") << s.name;
        EXPECT_EQ(init.size, static_cast<size_t>(kH * kI * 2)) << s.name;
        EXPECT_EQ(init.dims, (s.proj == "down_proj"
                                  ? std::vector<uint32_t>{kH, kI}
                                  : std::vector<uint32_t>{kI, kH}))
            << s.name;
    }
    MoeExpertPager moe(m, kModel);
    EXPECT_EQ(moe.layers(), 1);
    EXPECT_EQ(moe.resident(0, 0), 0);
}

TEST(MoeExpertPagerTest, PagedExpertIsWhatTheNextRunComputesWith) {
    auto rt = load();
    vkop::load::VkModel m(kModel);
    // The experts must be told apart by y, or a pager that moved nothing
    // (or moved the wrong expert) would pass.
    for (int a = 0; a < kE; ++a) {
        for (int b = a + 1; b < kE; ++b) {
            const auto ya = reference(m, a), yb = reference(m, b);
            float d = 0;
            for (int i = 0; i < kH; ++i) d = std::fmax(d, std::fabs(ya[i] - yb[i]));
            ASSERT_GT(d, 0.05F) << "experts " << a << " and " << b;
        }
    }
    expect_near(run(rt), reference(m, 0), "as loaded (expert 0)");

    MoeExpertPager moe(m, kModel);
    WeightPager pager(rt, vkop::tests::TestEnv::get_command_pool());
    for (int e : {2, 1, 0, 2}) {
        auto st = moe.page(pager, 0, 0, e);
        EXPECT_EQ(st.weights, 3U) << "expert " << e;
        EXPECT_EQ(moe.resident(0, 0), e);
        expect_near(run(rt), reference(m, e),
                    "after paging expert " + std::to_string(e));
    }
    // Already resident: nothing moves.
    EXPECT_EQ(moe.page(pager, 0, 0, 2).bytes, 0U);
}

TEST(MoeExpertPagerTest, OutOfRangeIsRefusedAndChangesNothing) {
    auto rt = load();
    vkop::load::VkModel m(kModel);
    MoeExpertPager moe(m, kModel);
    WeightPager pager(rt, vkop::tests::TestEnv::get_command_pool());
    EXPECT_THROW(moe.page(pager, 0, 0, kE), std::runtime_error);
    EXPECT_THROW(moe.page(pager, 0, 1, 0), std::runtime_error);
    EXPECT_THROW(moe.page(pager, 1, 0, 0), std::runtime_error);
    EXPECT_EQ(moe.resident(0, 0), 0);
    expect_near(run(rt), reference(m, 0), "after refused page-ins");
}

TEST(MoeExpertPagerTest, DenseModelHasNoPagingPlan) {
    vkop::load::VkModel m(std::string(BF16_GATE_DATA) +
                          "/bf16_gate_gather.vkopbin");
    EXPECT_TRUE(m.moe_slots.empty());
    EXPECT_THROW(MoeExpertPager(m, "x.vkopbin"), std::runtime_error);
}

} // namespace
