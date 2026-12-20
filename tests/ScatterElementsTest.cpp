// Copyright 2025 @junka
#include "setup.hpp"
#include "core/Tensor.hpp"
#include "ops/OperatorFactory.hpp"
#include "ops/Ops.hpp"
#include <gtest/gtest.h>

using vkop::core::Tensor;
using vkop::tests::TestCase;
namespace ops = vkop::ops;

// ScatterElements has an in-place semantic (data is both input and output),
// and the reduction='add' path needs the initial data on the GPU. These
// don't fit TestCase::run_test's "create fresh output from expected shape"
// model. We use the direct construction pattern instead, mirroring the
// setup.hpp run_test flow but with the data tensor passed as both input
// and output.

namespace {

static void run_scatter(
    const std::string &reduction,
    const std::vector<std::shared_ptr<vkop::core::ITensor>> &inputs,
    const std::vector<std::shared_ptr<vkop::core::ITensor>> &outputs,
    const std::string &axis = "0") {
    auto dev = vkop::tests::TestEnv::get_device();
    auto cmdpool = vkop::tests::TestEnv::get_command_pool();
    auto op = ops::create_from_type(ops::OpType::SCATTER_ELEMENTS, 0, 0, true);
    op->set_runtime_device(dev, cmdpool);
    op->setAttribute({{"axis", axis}, {"reduction", reduction}});

    // Upload all tensors (data/indices/updates) — data is also the output.
    for (auto &t : inputs) {
        if (!t) continue;
        if (t->dtype() == typeid(int)) {
            vkop::core::as_tensor<int>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<int>(t)->copyToGPU(cmdpool);
        } else if (t->dtype() == typeid(int64_t)) {
            vkop::core::as_tensor<int64_t>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<int64_t>(t)->copyToGPU(cmdpool);
        } else if (t->dtype() == typeid(float)) {
            vkop::core::as_tensor<float>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<float>(t)->copyToGPU(cmdpool);
        }
    }
    for (auto &t : outputs) {
        if (t->dtype() == typeid(float)) {
            vkop::core::as_tensor<float>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<float>(t)->copyToGPU(cmdpool);
        }
    }

    op->onExecute(inputs, outputs, 0);
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(dev->getComputeQueue(), info);
    cmd->wait();
    dev->wait_all_done();
    for (auto &t : outputs) {
        if (t->dtype() == typeid(float)) {
            vkop::core::as_tensor<float>(t)->copyToCPU(cmdpool);
        }
    }
}

static void fill_float(std::shared_ptr<Tensor<float>> &t, const torch::Tensor &tt) {
    auto flat = tt.cpu().contiguous().flatten();
    const float *p = flat.data_ptr<float>();
    t->fillToCPU(std::vector<float>(p, p + flat.numel()));
}

// ONNX requires indices and updates to share a shape, so 1-D row targets are
// expanded across the update width (exactly what torch's scatter_ does).
static std::vector<int64_t> expand_rows(const std::vector<int64_t> &rows,
                                         int cols) {
    std::vector<int64_t> out;
    for (auto r : rows)
        for (int c = 0; c < cols; ++c) out.push_back(r);
    return out;
}

TEST(ScatterElementsTest, Overwrite) {
    auto data = torch::zeros({4, 3});
    auto indices = torch::tensor({0, 2, 1}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {70.0f, 80.0f, 90.0f}});
    auto ref = data.clone();
    ref.scatter_(0, indices.unsqueeze(1).expand({3, 3}), updates);

    auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 3});
    auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
    fill_float(tout, data);
    tidx->fillToCPU(expand_rows({0, 2, 1}, 3));
    fill_float(tupd, updates);

    run_scatter("none", {tout, tidx, tupd}, {tout});

    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR((*tout)[i], ref.flatten()[i].item<float>(), 0.01f)
            << "mismatch at " << i;
    }
}

TEST(ScatterElementsTest, AddReduction) {
    auto data = torch::tensor({{1.0f, 1.0f, 1.0f},
                                {2.0f, 2.0f, 2.0f},
                                {3.0f, 3.0f, 3.0f},
                                {4.0f, 4.0f, 4.0f}});
    auto indices = torch::tensor({0, 2, 0}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {100.0f, 200.0f, 300.0f}});
    auto ref = data.clone();
    ref.scatter_(0, indices.unsqueeze(1).expand({3, 3}), updates, "add");

    auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 3});
    auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
    fill_float(tout, data);
    tidx->fillToCPU(expand_rows({0, 2, 0}, 3));
    fill_float(tupd, updates);

    run_scatter("add", {tout, tidx, tupd}, {tout});

    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR((*tout)[i], ref.flatten()[i].item<float>(), 0.01f)
            << "mismatch at " << i;
    }
}

// fp16 variant of the AddReduction test. Exercises the word-level CAS shader
// path (buffer_scatter_elements_fp16). cols=3 is ODD, so update-slot
// (gid&1) and target-slot (target&1) DIVERGE for some threads — this is the
// case that breaks a naive "same slot" assumption.
static void run_scatter_fp16(
    const std::string &reduction,
    const std::vector<std::shared_ptr<vkop::core::ITensor>> &inputs,
    const std::vector<std::shared_ptr<vkop::core::ITensor>> &outputs,
    const std::string &axis = "0") {
    auto dev = vkop::tests::TestEnv::get_device();
    auto cmdpool = vkop::tests::TestEnv::get_command_pool();
    auto op = ops::create_from_type(ops::OpType::SCATTER_ELEMENTS, 1, 0, true);
    op->set_runtime_device(dev, cmdpool);
    op->setAttribute({{"axis", axis}, {"reduction", reduction}});

    for (auto &t : inputs) {
        if (!t) continue;
        if (t->dtype() == typeid(int64_t)) {
            vkop::core::as_tensor<int64_t>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<int64_t>(t)->copyToGPU(cmdpool);
        } else if (t->dtype() == typeid(uint16_t)) {
            vkop::core::as_tensor<uint16_t>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<uint16_t>(t)->copyToGPU(cmdpool);
        }
    }
    for (auto &t : outputs) {
        if (t->dtype() == typeid(uint16_t)) {
            auto ot = vkop::core::as_tensor<uint16_t>(t);
            ot->as_storage_buffer(dev);
            // Only upload if the output carries host data (in-place case where
            // output==data input). A fresh distinct output has no data — the op
            // GPU-copies data into it via as_storage_buffer + vkCmdCopyBuffer.
            if (ot->has_cpu_data()) {
                ot->copyToGPU(cmdpool);
            }
        }
    }

    op->onExecute(inputs, outputs, 0);
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(dev->getComputeQueue(), info);
    cmd->wait();
    dev->wait_all_done();
    for (auto &t : outputs) {
        if (t->dtype() == typeid(uint16_t)) {
            vkop::core::as_tensor<uint16_t>(t)->copyToCPU(cmdpool);
        }
    }
}

TEST(ScatterElementsTest, AddReductionFp16) {
    // cols=3 (ODD) to stress the divergent-slot fp16 CAS path.
    auto data = torch::tensor({{1.0f, 1.0f, 1.0f},
                                {2.0f, 2.0f, 2.0f},
                                {3.0f, 3.0f, 3.0f},
                                {4.0f, 4.0f, 4.0f}});
    auto indices = torch::tensor({0, 2, 0}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {100.0f, 200.0f, 300.0f}});
    auto ref = data.clone();
    ref.scatter_(0, indices.unsqueeze(1).expand({3, 3}), updates, "add");

    auto tout = std::make_shared<Tensor<uint16_t>>(std::vector<int>{4, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 3});
    auto tupd = std::make_shared<Tensor<uint16_t>>(std::vector<int>{3, 3});
    std::vector<float> data_vec(data.data_ptr<float>(),
                                data.data_ptr<float>() + data.numel());
    std::vector<float> upd_vec(updates.data_ptr<float>(),
                               updates.data_ptr<float>() + updates.numel());
    tout->fillFP32ToCPU(data_vec);
    tidx->fillToCPU(expand_rows({0, 2, 0}, 3));
    tupd->fillFP32ToCPU(upd_vec);

    run_scatter_fp16("add", {tout, tidx, tupd}, {tout});

    for (int i = 0; i < 12; ++i) {
        float got = vkop::core::ITensor::fp16_to_fp32((*tout)[i]);
        EXPECT_NEAR(got, ref.flatten()[i].item<float>(), 1.0f)
            << "mismatch at " << i << " got=" << got;
    }
}

TEST(ScatterElementsTest, OverwriteFp16EvenCols) {
    // cols=4 (EVEN) — the real LLM shape parity (2048). update-slot and
    // target-slot always match here, but 'none' reduction still needs the
    // word-level CAS (a sibling thread may own the other half).
    auto data = torch::zeros({4, 4});
    auto indices = torch::tensor({0, 2, 1}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f, 40.0f},
                                   {50.0f, 60.0f, 70.0f, 80.0f},
                                   {90.0f, 100.0f, 110.0f, 120.0f}});
    auto ref = data.clone();
    ref.scatter_(0, indices.unsqueeze(1).expand({3, 4}), updates);

    auto tout = std::make_shared<Tensor<uint16_t>>(std::vector<int>{4, 4});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 4});
    auto tupd = std::make_shared<Tensor<uint16_t>>(std::vector<int>{3, 4});
    std::vector<float> data_vec(data.data_ptr<float>(),
                                data.data_ptr<float>() + data.numel());
    std::vector<float> upd_vec(updates.data_ptr<float>(),
                               updates.data_ptr<float>() + updates.numel());
    tout->fillFP32ToCPU(data_vec);
    tidx->fillToCPU(expand_rows({0, 2, 1}, 4));
    tupd->fillFP32ToCPU(upd_vec);

    run_scatter_fp16("none", {tout, tidx, tupd}, {tout});

    for (int i = 0; i < 16; ++i) {
        float got = vkop::core::ITensor::fp16_to_fp32((*tout)[i]);
        EXPECT_NEAR(got, ref.flatten()[i].item<float>(), 1.0f)
            << "mismatch at " << i << " got=" << got;
    }
}

// Distinct-output variant: the runtime allocates a FRESH output tensor per
// node (output != data input). The GPU path must seed the output with a
// device->device copy of the data buffer before scattering, else non-scattered
// positions read as zero. This mirrors the real LLM model wiring.
TEST(ScatterElementsTest, AddReductionFp16DistinctOutput) {
    auto data = torch::tensor({{1.0f, 1.0f, 1.0f},
                                {2.0f, 2.0f, 2.0f},
                                {3.0f, 3.0f, 3.0f},
                                {4.0f, 4.0f, 4.0f}});
    auto indices = torch::tensor({0, 2, 0}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {100.0f, 200.0f, 300.0f}});
    auto ref = data.clone();
    ref.scatter_(0, indices.unsqueeze(1).expand({3, 3}), updates, "add");

    // data input tensor (stays unmodified — distinct from output)
    auto tdata = std::make_shared<Tensor<uint16_t>>(std::vector<int>{4, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 3});
    auto tupd = std::make_shared<Tensor<uint16_t>>(std::vector<int>{3, 3});
    // FRESH output tensor (never seeded on host — the op must GPU-copy data in)
    auto tout = std::make_shared<Tensor<uint16_t>>(std::vector<int>{4, 3});
    std::vector<float> data_vec(data.data_ptr<float>(),
                                data.data_ptr<float>() + data.numel());
    std::vector<float> upd_vec(updates.data_ptr<float>(),
                               updates.data_ptr<float>() + updates.numel());
    tdata->fillFP32ToCPU(data_vec);
    tidx->fillToCPU(expand_rows({0, 2, 0}, 3));
    tupd->fillFP32ToCPU(upd_vec);

    run_scatter_fp16("add", {tdata, tidx, tupd}, {tout});
    // tdata was uploaded (host data cleared); read it back to verify it wasn't
    // clobbered by the distinct-output GPU copy.
    tdata->copyToCPU(vkop::tests::TestEnv::get_command_pool());

    for (int i = 0; i < 12; ++i) {
        float got = vkop::core::ITensor::fp16_to_fp32((*tout)[i]);
        EXPECT_NEAR(got, ref.flatten()[i].item<float>(), 1.0f)
            << "mismatch at " << i << " got=" << got;
    }
    // The data input must be UNMODIFIED (distinct output → no in-place write).
    for (int i = 0; i < 12; ++i) {
        float got = vkop::core::ITensor::fp16_to_fp32((*tdata)[i]);
        EXPECT_NEAR(got, data.flatten()[i].item<float>(), 1.0f)
            << "data input clobbered at " << i << " got=" << got;
    }
}

// axis=1: the index picks the COLUMN, so dst = (row * data_axis + idx) with
// inner == 1. The old kernel hardcoded axis=0 (dst = row*cols+col), so this
// case came out as a silently wrong scatter.
TEST(ScatterElementsTest, Axis1Overwrite) {
    auto data = torch::zeros({3, 3});
    auto indices =
        torch::tensor({{2, 0, 1}, {0, 2, 1}, {1, 0, 2}}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {70.0f, 80.0f, 90.0f}});
    auto ref = data.clone();
    ref.scatter_(1, indices, updates);

    auto tout = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 3});
    auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
    fill_float(tout, data);
    tidx->fillToCPU(std::vector<int64_t>(indices.data_ptr<int64_t>(),
                                         indices.data_ptr<int64_t>() + 9));
    fill_float(tupd, updates);

    run_scatter("none", {tout, tidx, tupd}, {tout}, "1");

    for (int i = 0; i < 9; ++i) {
        EXPECT_NEAR((*tout)[i], ref.flatten()[i].item<float>(), 0.01f)
            << "mismatch at " << i;
    }
}

// mul / max / min reductions. The old setAttribute only recognised "add" and
// silently left every other string at the default 0 == "none", so mul/max/min
// overwrote instead of combining. Distinct target rows here, so the expected
// values are unambiguous regardless of thread order.
static void run_reduction_case(const std::string &reduction,
                               const std::vector<float> &expected) {
    auto data = torch::tensor({{1.0f, 1.0f, 1.0f},
                                {2.0f, 2.0f, 2.0f},
                                {3.0f, 3.0f, 3.0f},
                                {4.0f, 4.0f, 4.0f}});
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {70.0f, 80.0f, 90.0f}});

    auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 3});
    auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
    fill_float(tout, data);
    tidx->fillToCPU(expand_rows({0, 2, 1}, 3)); // rows 0, 2, 1
    fill_float(tupd, updates);

    run_scatter(reduction, {tout, tidx, tupd}, {tout});

    ASSERT_EQ(expected.size(), 12u);
    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR((*tout)[i], expected[i], 0.01f)
            << reduction << " mismatch at " << i;
    }
}

TEST(ScatterElementsTest, MulReduction) {
    // row0 *={10,20,30}; row2 *={40,50,60}; row1 *={70,80,90}; row3 untouched
    run_reduction_case("mul", {10, 20, 30, 140, 160, 180, 120, 150, 180, 4, 4,
                               4});
}

TEST(ScatterElementsTest, MaxReduction) {
    run_reduction_case("max", {10, 20, 30, 70, 80, 90, 40, 50, 60, 4, 4, 4});
}

TEST(ScatterElementsTest, MinReduction) {
    run_reduction_case("min", {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4});
}

TEST(ScatterElementsTest, UnknownReductionThrows) {
    auto dev = vkop::tests::TestEnv::get_device();
    auto cmdpool = vkop::tests::TestEnv::get_command_pool();
    auto op = ops::create_from_type(ops::OpType::SCATTER_ELEMENTS, 0, 0, true);
    op->set_runtime_device(dev, cmdpool);
    EXPECT_THROW(
        op->setAttribute({{"axis", "0"}, {"reduction", "sum"}}),
        std::runtime_error);
}

TEST(ScatterElementsTest, AxisOutOfRangeThrows) {
    auto data = torch::zeros({4, 3});
    auto updates = torch::zeros({3, 3});
    auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3, 3});
    auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
    fill_float(tout, data);
    tidx->fillToCPU(expand_rows({0, 2, 1}, 3));
    fill_float(tupd, updates);
    // rank 2 → axis 2 (and its negative form -3) is out of range.
    EXPECT_THROW(run_scatter("none", {tout, tidx, tupd}, {tout}, "2"),
                 std::runtime_error);
}


// ---- ScatterRowsAdd: the 1-D-index row-scatter op ----
static void run_scatter_rows(
    const std::string &reduction,
    const std::vector<std::shared_ptr<vkop::core::ITensor>> &inputs,
    const std::vector<std::shared_ptr<vkop::core::ITensor>> &outputs,
    int inner,
    bool in_place = false,
    int fp16 = 0) {
    auto dev = vkop::tests::TestEnv::get_device();
    auto cmdpool = vkop::tests::TestEnv::get_command_pool();
    auto op = ops::create_from_type(ops::OpType::SCATTER_ROWS_ADD, fp16, 0, true);
    op->set_runtime_device(dev, cmdpool);
    std::unordered_map<std::string, std::string> attrs{
        {"inner", std::to_string(inner)}, {"reduction", reduction}};
    if (in_place) attrs["in_place"] = "1";
    op->setAttribute(attrs);

    for (auto &t : inputs) {
        if (!t) continue;
        if (t->dtype() == typeid(int64_t)) {
            vkop::core::as_tensor<int64_t>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<int64_t>(t)->copyToGPU(cmdpool);
        } else if (t->dtype() == typeid(float)) {
            vkop::core::as_tensor<float>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<float>(t)->copyToGPU(cmdpool);
        } else if (t->dtype() == typeid(uint16_t)) {
            vkop::core::as_tensor<uint16_t>(t)->as_storage_buffer(dev);
            vkop::core::as_tensor<uint16_t>(t)->copyToGPU(cmdpool);
        }
    }
    for (auto &t : outputs) {
        if (!t) continue;
        if (t->dtype() == typeid(float)) {
            auto ot = vkop::core::as_tensor<float>(t);
            ot->as_storage_buffer(dev);
            if (ot->has_cpu_data()) ot->copyToGPU(cmdpool);
        } else if (t->dtype() == typeid(uint16_t)) {
            auto ot = vkop::core::as_tensor<uint16_t>(t);
            ot->as_storage_buffer(dev);
            if (ot->has_cpu_data()) ot->copyToGPU(cmdpool);
        }
    }
    op->onExecute(inputs, outputs, 0);
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(dev->getComputeQueue(), info);
    cmd->wait();
    dev->wait_all_done();
    for (auto &t : outputs) {
        if (!t) continue;
        if (t->dtype() == typeid(float))
            vkop::core::as_tensor<float>(t)->copyToCPU(cmdpool);
        else if (t->dtype() == typeid(uint16_t))
            vkop::core::as_tensor<uint16_t>(t)->copyToCPU(cmdpool);
    }
}

TEST(ScatterRowsAddTest, AddInPlaceAndDistinct) {
    auto data = torch::tensor({{1.0f, 2.0f, 3.0f},
                                {4.0f, 5.0f, 6.0f},
                                {7.0f, 8.0f, 9.0f},
                                {10.0f, 11.0f, 12.0f}});
    auto indices = torch::tensor({0, 2, 0}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {100.0f, 200.0f, 300.0f}});
    auto ref = data.clone();
    ref.scatter_(0, indices.unsqueeze(1).expand({3, 3}), updates, "add");

    // In-place alias: output is a fresh tensor object, in_place attr aliases
    // it onto the data buffer (no copy).
    {
        auto tdata = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
        auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3});
        auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
        auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
        fill_float(tdata, data);
        tidx->fillToCPU({0, 2, 0});
        fill_float(tupd, updates);
        run_scatter_rows("add", {tdata, tidx, tupd}, {tout}, 3, true);
        for (int i = 0; i < 12; ++i) {
            EXPECT_NEAR((*tout)[i], ref.flatten()[i].item<float>(), 0.01f)
                << "in-place row mismatch at " << i;
        }
        EXPECT_EQ(tout->getShape(), tdata->getShape());
        tdata->copyToCPU(vkop::tests::TestEnv::get_command_pool());
        for (int i = 0; i < 12; ++i) {
            EXPECT_NEAR((*tdata)[i], ref.flatten()[i].item<float>(), 0.01f)
                << "aliased data mismatch at " << i;
        }
    }
    // Distinct output: data stays intact and is seeded by a GPU copy.
    {
        auto tdata = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
        auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3});
        auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
        auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
        fill_float(tdata, data);
        tidx->fillToCPU({0, 2, 0});
        fill_float(tupd, updates);
        run_scatter_rows("add", {tdata, tidx, tupd}, {tout}, 3, false);
        tdata->copyToCPU(vkop::tests::TestEnv::get_command_pool());
        for (int i = 0; i < 12; ++i) {
            EXPECT_NEAR((*tout)[i], ref.flatten()[i].item<float>(), 0.01f)
                << "distinct mismatch at " << i;
            EXPECT_NEAR((*tdata)[i], data.flatten()[i].item<float>(), 0.01f)
                << "distinct data clobbered at " << i;
        }
    }
}

TEST(ScatterRowsAddTest, Rank3Fp16OddInner) {
    // [2,2,3] data (inner=3, ODD, so the fp16 word CAS must swap halves),
    // rank-3 shape preserved (the folded post-Reshape used to restore it).
    auto data = torch::arange(1, 13, torch::kFloat32).reshape({2, 2, 3});
    auto indices = torch::tensor({0, 3}).to(torch::kInt64);
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f}});
    auto ref = data.clone().reshape({4, 3});
    ref.scatter_(0, indices.unsqueeze(1).expand({2, 3}), updates, "add");
    ref = ref.reshape({2, 2, 3});

    auto tdata = std::make_shared<Tensor<uint16_t>>(std::vector<int>{2, 2, 3});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{2});
    auto tupd = std::make_shared<Tensor<uint16_t>>(std::vector<int>{2, 3});
    auto tout = std::make_shared<Tensor<uint16_t>>(std::vector<int>{2, 2, 3});
    std::vector<float> dv(data.data_ptr<float>(),
                          data.data_ptr<float>() + data.numel());
    std::vector<float> uv(updates.data_ptr<float>(),
                          updates.data_ptr<float>() + updates.numel());
    tdata->fillFP32ToCPU(dv);
    tidx->fillToCPU({0, 3});
    tupd->fillFP32ToCPU(uv);
    run_scatter_rows("add", {tdata, tidx, tupd}, {tout}, 3, true, 1);
    EXPECT_EQ(tout->getShape(), std::vector<int>({2, 2, 3}));
    for (int i = 0; i < 12; ++i) {
        float got = vkop::core::ITensor::fp16_to_fp32((*tout)[i]);
        EXPECT_NEAR(got, ref.flatten()[i].item<float>(), 1.0f)
            << "fp16 rank3 mismatch at " << i << " got=" << got;
    }
}

TEST(ScatterRowsAddTest, MultiRowCountAndZeroCount) {
    // Two scatters share the index vector; zero-count still seeds/copies.
    auto data = torch::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}});
    auto indices = torch::tensor({2, 0}).to(torch::kInt64);
    auto updates = torch::tensor({{7.0f, 8.0f}, {9.0f, 10.0f}});
    auto ref = data.clone();
    ref.scatter_(0, indices.unsqueeze(1).expand({2, 2}), updates, "add");

    auto tdata = std::make_shared<Tensor<float>>(std::vector<int>{3, 2});
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{2});
    auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{2, 2});
    auto tout = std::make_shared<Tensor<float>>(std::vector<int>{3, 2});
    fill_float(tdata, data);
    tidx->fillToCPU({2, 0});
    fill_float(tupd, updates);
    run_scatter_rows("add", {tdata, tidx, tupd}, {tout}, 2, false);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR((*tout)[i], ref.flatten()[i].item<float>(), 0.01f);
    }

    // count == 0: distinct output must still equal data. The real LLM driver
    // hands a [1, inner] zero-row deepstack update with a zero-length index
    // vector, so a non-empty updates shape must be accepted when count is 0.
    for (int upd_rows : {0, 1}) {
        auto tdata0 = std::make_shared<Tensor<float>>(std::vector<int>{3, 2});
        auto tidx0 = std::make_shared<Tensor<int64_t>>(std::vector<int>{0});
        auto tupd0 = std::make_shared<Tensor<float>>(
            std::vector<int>{upd_rows, 2});
        auto tout0 = std::make_shared<Tensor<float>>(std::vector<int>{3, 2});
        fill_float(tdata0, data);
        vkop::core::as_tensor<int64_t>(tidx0)->fillToCPU(
            std::vector<int64_t>{});
        vkop::core::as_tensor<float>(tupd0)->fillToCPU(
            std::vector<float>(upd_rows * 2, 0.0f));
        run_scatter_rows("add", {tdata0, tidx0, tupd0}, {tout0}, 2, false);
        for (int i = 0; i < 6; ++i) {
            EXPECT_NEAR((*tout0)[i], data.flatten()[i].item<float>(), 0.01f)
                << "zero-count updates rows=" << upd_rows << " at " << i;
        }
    }
}

TEST(ScatterRowsAddTest, Reductions) {
    auto data = torch::tensor({{1.0f, 1.0f, 1.0f},
                                {2.0f, 2.0f, 2.0f},
                                {3.0f, 3.0f, 3.0f},
                                {4.0f, 4.0f, 4.0f}});
    auto updates = torch::tensor({{10.0f, 20.0f, 30.0f},
                                   {40.0f, 50.0f, 60.0f},
                                   {70.0f, 80.0f, 90.0f}});
    struct Case {
        const char *red;
        std::vector<float> expected;
    };
    std::vector<Case> cases = {
        {"none", {10, 20, 30, 70, 80, 90, 40, 50, 60, 4, 4, 4}},
        {"mul", {10, 20, 30, 140, 160, 180, 120, 150, 180, 4, 4, 4}},
        {"max", {10, 20, 30, 70, 80, 90, 40, 50, 60, 4, 4, 4}},
        {"min", {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}},
    };
    for (auto &c : cases) {
        auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
        auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{3});
        auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{3, 3});
        fill_float(tout, data);
        tidx->fillToCPU({0, 2, 1});
        fill_float(tupd, updates);
        run_scatter_rows(c.red, {tout, tidx, tupd}, {tout}, 3, true);
        for (int i = 0; i < 12; ++i) {
            EXPECT_NEAR((*tout)[i], c.expected[i], 0.01f)
                << c.red << " mismatch at " << i;
        }
    }
}

TEST(ScatterRowsAddTest, InvalidInputsThrow) {
    auto dev = vkop::tests::TestEnv::get_device();
    auto cmdpool = vkop::tests::TestEnv::get_command_pool();
    auto make = [&](int fp16) {
        auto op = ops::create_from_type(ops::OpType::SCATTER_ROWS_ADD, fp16,
                                        0, true);
        op->set_runtime_device(dev, cmdpool);
        return op;
    };
    auto op = make(0);
    EXPECT_THROW(op->setAttribute({{"inner", "3"}, {"reduction", "sum"}}),
                 std::runtime_error);

    auto data = torch::zeros({4, 3});
    auto upd = torch::zeros({2, 3});
    auto tdata = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
    auto tupd = std::make_shared<Tensor<float>>(std::vector<int>{2, 3});
    auto tout = std::make_shared<Tensor<float>>(std::vector<int>{4, 3});
    fill_float(tdata, data);
    fill_float(tupd, upd);
    // rank-2 indices rejected
    auto tidx2 = std::make_shared<Tensor<int64_t>>(std::vector<int>{2, 1});
    tidx2->fillToCPU({0, 1});
    {
        auto o = make(0);
        o->setAttribute({{"inner", "3"}, {"reduction", "add"}});
        EXPECT_THROW(o->onExecute({tdata, tidx2, tupd}, {tout}, 0),
                     std::runtime_error);
    }
    // inner mismatch rejected (updates last dim differs / data last dim)
    auto tidx = std::make_shared<Tensor<int64_t>>(std::vector<int>{2});
    tidx->fillToCPU({0, 1});
    {
        auto o = make(0);
        o->setAttribute({{"inner", "2"}, {"reduction", "add"}});
        EXPECT_THROW(o->onExecute({tdata, tidx, tupd}, {tout}, 0),
                     std::runtime_error);
    }
    // updates count mismatch rejected
    auto tupd1 = std::make_shared<Tensor<float>>(std::vector<int>{1, 3});
    fill_float(tupd1, torch::zeros({1, 3}));
    {
        auto o = make(0);
        o->setAttribute({{"inner", "3"}, {"reduction", "add"}});
        EXPECT_THROW(o->onExecute({tdata, tidx, tupd1}, {tout}, 0),
                     std::runtime_error);
    }
    // missing inner rejected
    {
        auto o = make(0);
        o->setAttribute({{"reduction", "add"}});
        EXPECT_THROW(o->onExecute({tdata, tidx, tupd}, {tout}, 0),
                     std::runtime_error);
    }
    // fp16 build on fp32 data rejected via dtype mismatch in updates
    {
        auto o = make(1);
        o->setAttribute({{"inner", "3"}, {"reduction", "add"}});
        auto tupd16 = std::make_shared<Tensor<uint16_t>>(std::vector<int>{2, 3});
        EXPECT_THROW(o->onExecute({tdata, tidx, tupd16}, {tout}, 0),
                     std::runtime_error);
    }
}

} // namespace
