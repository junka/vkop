// Copyright 2026 @junka
// All-rank buffer (SSBO) backend tests. Drives each shape-critical buffer op
// through ranks 0..max (per op) against a libtorch reference, under
// create_from_type(..., backend_buffer=true) — no env var needed. Covers the
// scalar (rank-0) and empty (0-dim) edge cases that the LLM (Qwen3-VL) hits:
//   - 56 Gather nodes with 5-D data [1,2,8,kv,128] + scalar index (KV-cache
//     slice). gather.comp is hard 4-D (ivec4) → these document the cap.
//   - Concat_5 mixes an empty (kv_len=0) input with a real one.
//   - Expand right-aligned broadcast to 5-D (rotary).
//   - Reshape to/from 5-D and to a rank-0 scalar.
//
// fp16 is exercised only for ops that ship an fp16 buffer shader (Reshape,
// Reduce, Expand, Range, Gather). Concat/Slice/Transpose/Cast are fp32-only
// structural shaders (see shaders/common/buffer_common.comp) → fp16 rows are
// skipped for them.

#include <algorithm>
#include <regex>
#include <fstream>
#include <iterator>
#include <filesystem>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#include "setup.hpp"
#include "core/Tensor.hpp"
#include "include/logger.hpp"
#include "core/CudaBridge.hpp"
#include "ops/OperatorFactory.hpp"
#include "ops/Ops.hpp"

#include <gtest/gtest.h>

using vkop::core::Tensor;

namespace {

// ---- generic brt_fill / compare (fp32 + fp16) -------------------------------

// `tt` must already be at the element dtype T (a raw Half* is read when T is
// uint16_t); brt_torch_opt<T>() produces the matching tag. Convert before the
// call and the T==uint16_t branch works on either an fp16 or an fp32 source.
template <typename T>
void brt_fill(std::shared_ptr<Tensor<T>> &t, const torch::Tensor &tt) {
    auto flat = tt.cpu().contiguous().flatten();
    std::vector<T> v;
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (flat.scalar_type() != at::kHalf)
            flat = flat.to(at::kHalf);
        const auto *p =
            reinterpret_cast<const uint16_t *>(flat.data_ptr<at::Half>());
        v.assign(p, p + flat.numel());
    } else if constexpr (std::is_same_v<T, int8_t>) {
        // A weight-only quantized B: the tensor's storage is one signed byte
        // per element (core::ElemKind::kInt8), never a float.
        if (flat.scalar_type() != at::kChar)
            flat = flat.to(at::kChar);
        auto a = flat.accessor<int8_t, 1>();
        v.assign(a.data(), a.data() + flat.numel());
    } else {
        if (flat.scalar_type() != at::kFloat)
            throw std::invalid_argument(
                "brt_fill: fp32 element torch tensor required");
        auto a = flat.accessor<T, 1>();
        v.assign(a.data(), a.data() + flat.numel());
    }
    t->fillToCPU(v);
}

template <typename T>
bool brt_close_to_torch(const std::shared_ptr<Tensor<T>> &out,
                    const torch::Tensor &ref, float rtol = 0.02f,
                    float atol = 0.02f) {
    auto flat = ref.cpu().contiguous().flatten();
    // fp16 reads the reference through data_ptr<at::Half>(); an fp32 reference
    // would fail libtorch's check_type here (see brt_fused_ref_tensor), and
    // rounding the fp32 reference into fp16 up front is what makes the
    // tolerance meaningful: both sides then carry the same single rounding.
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (flat.scalar_type() != at::kHalf)
            flat = flat.to(at::kHalf);
    }
    int n = out->num_elements();
    if (n != flat.numel()) {
        LOG_ERROR("size mismatch: out=%d ref=%lld", n,
                  (long long)flat.numel());
        return false;
    }
    for (int i = 0; i < n; ++i) {
        float got, exp;
        if constexpr (std::is_same_v<T, uint16_t>) {
            got = vkop::core::ITensor::fp16_to_fp32((*out)[i]);
            exp = vkop::core::ITensor::fp16_to_fp32(
                reinterpret_cast<const uint16_t *>(flat.data_ptr<at::Half>())[i]);
        } else {
            got = float((*out)[i]);
            exp = float(flat[i].template item<T>());
        }
        float thr = std::max(std::abs(exp) * rtol, atol);
        if (std::abs(got - exp) > thr) {
            LOG_ERROR("mismatch %d: got=%f exp=%f (thr=%f)", i, got, exp, thr);
            return false;
        }
    }
    return true;
}

torch::TensorOptions brt_opt(bool fp16) {
    return torch::TensorOptions().dtype(fp16 ? torch::kFloat16 : torch::kFloat32);
}

template <typename T> torch::TensorOptions brt_torch_opt();
template <> torch::TensorOptions brt_torch_opt<float>() { return brt_opt(false); }
template <> torch::TensorOptions brt_torch_opt<uint16_t>() { return brt_opt(true); }

std::vector<int> brt_to_int_shape(const torch::Tensor &t) {
    std::vector<int> s;
    for (auto d : t.sizes())
        s.push_back(static_cast<int>(d));
    return s;
}

// Build an int64 tensor of the given shape from values.
std::shared_ptr<Tensor<int64_t>>
brt_make_i64(const std::vector<int64_t> &vals, const std::vector<int> &shape) {
    auto t = std::make_shared<Tensor<int64_t>>(shape);
    t->fillToCPU(vals);
    return t;
}

// Device + cmdpool handles (lazily-initialized via TestEnv).
struct Dev {
    std::shared_ptr<vkop::VulkanDevice> dev;
    std::shared_ptr<vkop::VulkanCommandPool> cmdpool;
    Dev() {
        if (!vkop::tests::TestEnv::is_initialized())
            vkop::tests::TestEnv::initialize();
        dev = vkop::tests::TestEnv::get_device();
        cmdpool = vkop::tests::TestEnv::get_command_pool();
    }
};

// Upload an fp32/fp16 data tensor as an SSBO (CPU copy discarded).
template <typename T>
void brt_upload(std::shared_ptr<Tensor<T>> &t, Dev &d) {
    t->as_storage_buffer(d.dev);
    t->copyToGPU(d.cmdpool);
}

// Upload an int64 tensor as an SSBO, keeping its CPU copy (downstream host
// reads — Gather/Slice/Expand shape meta-chain — need data_ alive).
void brt_upload_i64(std::shared_ptr<Tensor<int64_t>> &t, Dev &d) {
    auto keep = t->data();
    t->as_storage_buffer(d.dev);
    t->copyToGPU(d.cmdpool, keep.data());
}

// Allocate an output SSBO pre-sized to `shape` (off-GPU ctor → SSBO + mark
// on-GPU so copyToCPU later reads the shader-written buffer back).
template <typename T>
std::shared_ptr<Tensor<T>> brt_make_out(const std::vector<int> &shape, Dev &d) {
    auto t = std::make_shared<Tensor<T>>(shape);
    t->as_storage_buffer(d.dev);
    t->toGPU();
    return t;
}

// Create + setRuntimeDevice + (optional) attributes.
std::unique_ptr<vkop::ops::Operator>
brt_make_op(vkop::ops::OpType type, bool fp16,
        const std::unordered_map<std::string, std::string> &attrs, Dev &d) {
    auto op = vkop::ops::create_from_type(type, fp16 ? 1 : 0, 0,
                                          /*backend_buffer=*/true);
    if (!op) {
        LOG_ERROR("create_from_type returned null");
        return nullptr;
    }
    op->set_runtime_device(d.dev, d.cmdpool);
    if (!attrs.empty())
        op->setAttribute(attrs);
    return op;
}

void brt_run_op(vkop::ops::Operator *op, Dev &d) {
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(d.dev->getComputeQueue(), info);
    cmd->wait();
    d.dev->wait_all_done();
}

// =========================================================================
// Gather
// =========================================================================

// ONNX Gather via torch indexing: data.index([... indices at axis ...]).
torch::Tensor brt_ref_gather(const torch::Tensor &data, const torch::Tensor &idx,
                         int axis) {
    if (axis < 0)
        axis += data.dim();
    std::vector<torch::indexing::TensorIndex> ix;
    ix.reserve(data.dim());
    for (int i = 0; i < axis; ++i)
        ix.emplace_back(torch::indexing::Slice());
    ix.emplace_back(idx);
    for (int i = axis + 1; i < data.dim(); ++i)
        ix.emplace_back(torch::indexing::Slice());
    return data.index(ix);
}

template <typename T>
bool brt_gather_case(const std::vector<int> &data_shape,
                 const std::vector<int> &idx_shape,
                 const std::vector<int64_t> &idx_vals, int axis, bool fp16) {
    Dev d;
    auto torch_data = torch::randn(
        std::vector<int64_t>(data_shape.begin(), data_shape.end()),
        brt_torch_opt<T>());
    auto torch_idx =
        torch::tensor(idx_vals, torch::TensorOptions().dtype(torch::kInt64))
            .reshape(std::vector<int64_t>(idx_shape.begin(), idx_shape.end()));
    auto torch_out = brt_ref_gather(torch_data, torch_idx, axis);

    auto input = std::make_shared<Tensor<T>>(data_shape);
    brt_fill(input, torch_data);
    brt_upload(input, d);

    auto indices = brt_make_i64(idx_vals, idx_shape);
    brt_upload_i64(indices, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::GATHER, fp16,
                      {{"axis", std::to_string(axis)}}, d);
    if (!op)
        return false;
    op->onExecute({input, indices}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, GatherScalarIndexRank0) {
    // 3-D data, scalar [] index at axis 0 → rank-2 output.
    EXPECT_TRUE(brt_gather_case<float>({2, 3, 4}, {}, {1}, 0, false));
    EXPECT_TRUE(brt_gather_case<uint16_t>({2, 3, 4}, {}, {1}, 0, true));
    // scalar index at axis 1 → rank-2 output (drops axis 1).
    EXPECT_TRUE(brt_gather_case<float>({2, 3, 4}, {}, {2}, 1, false));
    // scalar index at last axis → rank-2 output.
    EXPECT_TRUE(brt_gather_case<float>({2, 3, 4}, {}, {0}, 2, false));
}

TEST(BufferRankTest, GatherEmptyData) {
    // 5-D data with a 0 dim (kv_len=0), scalar idx axis 1 → [1,8,0,128] (ne=0).
    // Exercises the re-resize fix: output must be empty, not stale 1024 elems.
    EXPECT_TRUE(brt_gather_case<float>({1, 2, 8, 0, 128}, {}, {0}, 1, false));
}

TEST(BufferRankTest, Gather5D_DataRankExceedsIvec4Cap) {
    // The 56 LLM KV-cache gathers: 5-D data [1,2,8,kv,128], scalar idx axis 1.
    // gather.comp was ivec4 (4-D); inShape[4] overflowed into indicesShape.
    // Now migrated to IArr8 (rank ≤ 8) so 5-D data works.
    EXPECT_TRUE(brt_gather_case<float>({1, 2, 8, 3, 128}, {}, {0}, 1, false));
    EXPECT_TRUE(brt_gather_case<float>({1, 2, 8, 3, 128}, {1}, {1}, 1, false));
    // fp16 path (fp16 gather spv variant) on 5-D data.
    EXPECT_TRUE(brt_gather_case<uint16_t>({1, 2, 8, 3, 128}, {1}, {1}, 1, true));
}

TEST(BufferRankTest, GatherRank1IndexOn4D) {
    // 4-D data, 1-D index [1] axis 1 → rank-4 output (axis dim replaced by 1).
    EXPECT_TRUE(brt_gather_case<float>({1, 3, 4, 5}, {1}, {1}, 1, false));
    EXPECT_TRUE(brt_gather_case<uint16_t>({1, 3, 4, 5}, {1}, {2}, 1, true));
}

TEST(BufferRankTest, GatherMultiElementIndex) {
    // 3-D data, 2-elem 1-D index axis 2 → output [...,2,...].
    EXPECT_TRUE(brt_gather_case<float>({2, 3, 4}, {2}, {0, 3}, 2, false));
}

// =========================================================================
// Concat (fp32-only shader)
// =========================================================================

template <typename T>
bool brt_concat_case(const std::vector<std::vector<int>> &shapes, int axis,
                 bool /*fp16*/) {
    Dev d;
    std::vector<torch::Tensor> torch_in;
    std::vector<std::shared_ptr<vkop::core::ITensor>> inputs;
    for (const auto &s : shapes) {
        auto t = torch::randn(
            std::vector<int64_t>(s.begin(), s.end()), brt_torch_opt<T>());
        torch_in.push_back(t);
        auto in = std::make_shared<Tensor<T>>(s);
        brt_fill(in, t);
        brt_upload(in, d);
        inputs.push_back(in);
    }
    auto torch_out = torch::cat(torch_in, axis);
    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);

    auto op = brt_make_op(vkop::ops::OpType::CONCAT, false,
                      {{"axis", std::to_string(axis)}}, d);
    if (!op)
        return false;
    op->onExecute(inputs, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, ConcatRank5WithEmptyInput) {
    // The Concat_5 reproducer: empty (kv_len=0) + real, axis 2.
    // Result must equal the non-empty input.
    EXPECT_TRUE(brt_concat_case<float>({{1, 8, 0, 128}, {1, 8, 1, 128}}, 2, false));
    // Empty first then real along axis 1.
    EXPECT_TRUE(brt_concat_case<float>({{1, 0, 4}, {1, 3, 4}}, 1, false));
}

TEST(BufferRankTest, ConcatRank5AllAxes) {
    // For concat along axis `ax`, all non-axis dims must match between inputs.
    // Base shape [1,2,3,4,2]; the second input varies only the axis dim.
    std::vector<int> base = {1, 2, 3, 4, 2};
    for (int ax = 0; ax < 5; ++ax) {
        auto b = base;
        b[ax] = base[ax] + 1; // only the concat axis differs
        EXPECT_TRUE(brt_concat_case<float>({base, b}, ax, false));
    }
}

TEST(BufferRankTest, ConcatRank4AxisEachPosition) {
    // Base [2,3,4,5]; second input varies only the axis dim.
    std::vector<int> base = {2, 3, 4, 5};
    for (int ax = 0; ax < 4; ++ax) {
        auto b = base;
        b[ax] = base[ax] + 2;
        EXPECT_TRUE(brt_concat_case<float>({base, b}, ax, false));
    }
}

TEST(BufferRankTest, ConcatThreeInputsRank3) {
    EXPECT_TRUE(brt_concat_case<float>({{3, 2, 4}, {1, 2, 4}, {4, 2, 4}}, 0, false));
    EXPECT_TRUE(brt_concat_case<float>({{1, 4, 6}, {1, 4, 3}}, 2, false));
}

// =========================================================================
// Expand (fp16 via PC flag set from input dtype)
// =========================================================================

// ONNX Expand reference: output dim = max(in_dim, target_dim) right-aligned;
// an input dim of 1 broadcasts to the output dim; an input dim larger than the
// target dim is kept (torch.expand would reject this, so build it manually).
torch::Tensor ref_expand(const torch::Tensor &in,
                         const std::vector<int> &target_shape) {
    auto in_shape = in.sizes();
    int rank = static_cast<int>(std::max(in_shape.size(), target_shape.size()));
    std::vector<int64_t> out_shape(rank);
    std::vector<int64_t> in_padded(rank, 1);
    for (int i = 0; i < rank; ++i) {
        int ii = static_cast<int>(in_shape.size()) - 1 - i;
        int ti = static_cast<int>(target_shape.size()) - 1 - i;
        int id = (ii >= 0) ? static_cast<int>(in_shape[ii]) : 1;
        int td = (ti >= 0) ? target_shape[ti] : 1;
        int v = std::max(id, td);
        if (td == 0 || id == 0)
            v = 0;
        out_shape[rank - 1 - i] = v;
        in_padded[rank - 1 - i] = id;
    }
    // Reshape input to the right-aligned padded shape (1s in the new leading
    // dims), then expand to out_shape (now every in dim is 1 or == out dim).
    auto reshaped = in.reshape(in_padded);
    return reshaped.expand(out_shape).contiguous();
}

template <typename T>
bool brt_expand_case(const std::vector<int> &in_shape,
                 const std::vector<int> &target_shape, bool fp16) {
    Dev d;
    auto torch_in = torch::randn(
        std::vector<int64_t>(in_shape.begin(), in_shape.end()), brt_torch_opt<T>());
    auto torch_out = ref_expand(torch_in, target_shape);

    auto input = std::make_shared<Tensor<T>>(in_shape);
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto shape_t = brt_make_i64(
        std::vector<int64_t>(target_shape.begin(), target_shape.end()),
        {static_cast<int>(target_shape.size())});
    brt_upload_i64(shape_t, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::EXPAND, fp16, {}, d);
    if (!op)
        return false;
    op->onExecute({input, shape_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, ExpandRightAlignedBroadcastTo5D) {
    // Rotary Expand: [8,1,128] -> [1,8,2,1,128] (right-aligned broadcast).
    EXPECT_TRUE(brt_expand_case<float>({8, 1, 128}, {1, 8, 2, 1, 128}, false));
    EXPECT_TRUE(brt_expand_case<uint16_t>({8, 1, 128}, {1, 8, 2, 1, 128}, true));
}

TEST(BufferRankTest, ExpandInputDimLargerThanTargetKept) {
    // ONNX Expand: output dim = max(in, target). An input dim larger than the
    // target dim is KEPT (not broadcast away).
    EXPECT_TRUE(brt_expand_case<float>({3, 9, 1}, {3, 9, 3}, false));
    EXPECT_TRUE(brt_expand_case<float>({3, 8}, {2, 3, 8}, false));
}

TEST(BufferRankTest, ExpandScalarBroadcast) {
    // rank-0 input (scalar) -> target [4].
    EXPECT_TRUE(brt_expand_case<float>({}, {4}, false));
}

// =========================================================================
// Reshape (fp16 buffer shader exists)
// =========================================================================

template <typename T>
bool brt_reshape_case(const std::vector<int> &in_shape,
                  const std::vector<int> &out_shape, bool fp16) {
    Dev d;
    auto torch_in = torch::randn(
        std::vector<int64_t>(in_shape.begin(), in_shape.end()), brt_torch_opt<T>());
    auto torch_out = torch_in.reshape(
        std::vector<int64_t>(out_shape.begin(), out_shape.end()));

    auto input = std::make_shared<Tensor<T>>(in_shape);
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto shape_t = brt_make_i64(
        std::vector<int64_t>(out_shape.begin(), out_shape.end()),
        {static_cast<int>(out_shape.size())});
    brt_upload_i64(shape_t, d);

    auto output = brt_make_out<T>(out_shape, d);
    auto op = brt_make_op(vkop::ops::OpType::RESHAPE, fp16, {}, d);
    if (!op)
        return false;
    op->onExecute({input, shape_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, Reshape5DToFlatAndBack) {
    EXPECT_TRUE(brt_reshape_case<float>({1, 2, 8, 3, 128}, {6144}, false));
    EXPECT_TRUE(brt_reshape_case<float>({6144}, {1, 2, 8, 3, 128}, false));
}

TEST(BufferRankTest, ReshapeToScalar) {
    // [1] -> [] (rank-0 scalar). Exercises the 1-elem-scalar Tensor fix.
    EXPECT_TRUE(brt_reshape_case<float>({1}, {}, false));
}

TEST(BufferRankTest, ReshapeRank3To2) {
    EXPECT_TRUE(brt_reshape_case<float>({2, 3, 4}, {6, 4}, false));
    EXPECT_TRUE(brt_reshape_case<uint16_t>({2, 3, 4}, {6, 4}, true));
}

// =========================================================================
// Slice (fp32 + fp16 shader builds; starts/ends/[axes]/[steps] as int64 inputs)
// =========================================================================

template <typename T>
bool brt_slice_case(const std::vector<int> &in_shape,
                const std::vector<int64_t> &starts,
                const std::vector<int64_t> &ends,
                const std::vector<int64_t> &axes,
                const std::vector<int64_t> &steps, bool fp16) {
    Dev d;
    auto torch_in = torch::randn(
        std::vector<int64_t>(in_shape.begin(), in_shape.end()), brt_torch_opt<T>());
    int rank = in_shape.size();

    std::vector<torch::indexing::TensorIndex> ix;
    for (int dd = 0; dd < rank; ++dd) {
        auto ait = std::find(axes.begin(), axes.end(), dd);
        if (ait == axes.end()) {
            ix.emplace_back(torch::indexing::Slice());
            continue;
        }
        int k = static_cast<int>(std::distance(axes.begin(), ait));
        int64_t step = (steps.size() > static_cast<size_t>(k)) ? steps[k] : 1;
        ix.emplace_back(torch::indexing::Slice(
            static_cast<int64_t>(starts[k]), static_cast<int64_t>(ends[k]),
            step));
    }
    auto torch_out = torch_in.index(ix);

    auto input = std::make_shared<Tensor<T>>(in_shape);
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto st = brt_make_i64(starts, {static_cast<int>(starts.size())});
    auto en = brt_make_i64(ends, {static_cast<int>(ends.size())});
    brt_upload_i64(st, d);
    brt_upload_i64(en, d);
    std::shared_ptr<Tensor<int64_t>> ax, sp;
    if (!axes.empty()) {
        ax = brt_make_i64(axes, {static_cast<int>(axes.size())});
        brt_upload_i64(ax, d);
    }
    if (!steps.empty()) {
        sp = brt_make_i64(steps, {static_cast<int>(steps.size())});
        brt_upload_i64(sp, d);
    }

    std::vector<std::shared_ptr<vkop::core::ITensor>> ins = {input, st, en};
    if (ax)
        ins.push_back(ax);
    if (sp)
        ins.push_back(sp);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::SLICE, fp16, {}, d);
    if (!op)
        return false;
    op->onExecute(ins, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    // Slice only moves bits, so the fp16 case must reproduce the packed halves
    // exactly — a word-packing off-by-one then fails loudly instead of hiding
    // inside a percentage tolerance.
    if (fp16)
        return brt_close_to_torch(output, torch_out, 0.0f, 0.0f);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, SliceRank4PerAxis) {
    // 4-D, slice axis 1 and 3 with steps.
    EXPECT_TRUE(brt_slice_case<float>({2, 6, 4, 8}, {1, 0}, {5, 8}, {1, 3},
                                  {1, 2}, false));
}

TEST(BufferRankTest, SliceRank3NegativeEnd) {
    // end beyond dim clamps; negative start.
    EXPECT_TRUE(
        brt_slice_case<float>({3, 7, 5}, {1, -2}, {2, 7}, {0, 1}, {}, false));
}

TEST(BufferRankTest, SliceEmptyResult) {
    // start==end → empty output along that axis.
    EXPECT_TRUE(brt_slice_case<float>({2, 4, 5}, {0}, {0}, {1}, {1}, false));
}

TEST(BufferRankTest, SliceFp16Contiguous) {
    // The rotary cos/sin case: 4-D fp16, slice the last dim in half.
    EXPECT_TRUE(brt_slice_case<uint16_t>({1, 16, 1, 128}, {0}, {64}, {3}, {1},
                                         true));
}

TEST(BufferRankTest, SliceFp16SteppedAndOddTotal) {
    // Odd element count (3*7=21): the last output word's high half is past the
    // tensor and must be zeroed rather than wrapping to a valid coordinate.
    EXPECT_TRUE(brt_slice_case<uint16_t>({3, 9}, {1}, {8}, {1}, {1}, true));
    // Strided fp16 slice: output words span non-contiguous input words.
    EXPECT_TRUE(brt_slice_case<uint16_t>({2, 6, 4, 8}, {1, 0}, {5, 8}, {1, 3},
                                         {1, 2}, true));
}

// =========================================================================
// LayerNorm (fp32 + fp16 shader builds; weight/bias 1-D over inner_size)
// =========================================================================

template <typename T>
bool brt_layernorm_case(const std::vector<int> &in_shape, int inner_size,
                        bool fp16) {
    Dev d;
    std::vector<int64_t> shape64(in_shape.begin(), in_shape.end());
    // The shader computes in fp32 from the stored (possibly half-rounded)
    // inputs, so the reference must see those same rounded inputs: quantise
    // first, then normalise in fp32.
    auto x = torch::randn(shape64).to(brt_torch_opt<T>());
    auto w = torch::randn({static_cast<int64_t>(inner_size)})
                 .to(brt_torch_opt<T>());
    auto b = torch::randn({static_cast<int64_t>(inner_size)})
                 .to(brt_torch_opt<T>());
    auto ref = torch::layer_norm(x.to(torch::kFloat32),
                                 {static_cast<int64_t>(inner_size)},
                                 w.to(torch::kFloat32), b.to(torch::kFloat32),
                                 1e-5)
                   .to(brt_torch_opt<T>());

    auto input = std::make_shared<Tensor<T>>(in_shape);
    brt_fill(input, x);
    brt_upload(input, d);
    auto weight = std::make_shared<Tensor<T>>(std::vector<int>{inner_size});
    brt_fill(weight, w);
    brt_upload(weight, d);
    auto bias = std::make_shared<Tensor<T>>(std::vector<int>{inner_size});
    brt_fill(bias, b);
    brt_upload(bias, d);

    auto output = brt_make_out<T>(in_shape, d);
    const std::string norm_attr = "[" + std::to_string(inner_size) + "]";
    auto op = brt_make_op(vkop::ops::OpType::LAYERNORM, fp16,
                          {{"eps", "1e-5"}, {"normalized_shape", norm_attr}}, d);
    if (!op)
        return false;
    op->onExecute({input, weight, bias}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, ref);
}

TEST(BufferRankTest, LayerNormFp32LastDim) {
    EXPECT_TRUE(brt_layernorm_case<float>({2, 5, 4, 4}, 4, false));
}

TEST(BufferRankTest, LayerNormFp16LastDim) {
    // inner_size even (the host rejects an odd one: it would straddle words).
    EXPECT_TRUE(brt_layernorm_case<uint16_t>({2, 5, 4, 4}, 4, true));
    // Wide normalized row: 256 workgroups per slice loop over several words.
    EXPECT_TRUE(brt_layernorm_case<uint16_t>({3, 1024}, 1024, true));
}

// =========================================================================
// Transpose (fp32-only shader; perm attribute; up to 8-D)
// =========================================================================

template <typename T>
bool brt_transpose_case(const std::vector<int> &in_shape,
                    const std::vector<int> &perm, bool fp16) {
    Dev d;
    auto torch_in = torch::randn(
        std::vector<int64_t>(in_shape.begin(), in_shape.end()), brt_torch_opt<T>());
    std::vector<int64_t> perm64(perm.begin(), perm.end());
    auto torch_out = torch_in.permute(perm64).contiguous();

    auto input = std::make_shared<Tensor<T>>(in_shape);
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    // vkopbin serializes INTS attrs as "[a, b, c]" (bracketed, ", "-separated)
    // and Operator::parse_attr_list requires the brackets — a bare "0,3,2,1"
    // parses to an empty vector, which would leave perm_ empty and segfault.
    std::string perms = "[";
    for (size_t i = 0; i < perm.size(); ++i) {
        if (i)
            perms += ", ";
        perms += std::to_string(perm[i]);
    }
    perms += "]";
    auto op = brt_make_op(vkop::ops::OpType::TRANSPOSE, fp16, {{"perm", perms}}, d);
    if (!op)
        return false;
    op->onExecute({input}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, TransposeRank4Perms) {
    EXPECT_TRUE(brt_transpose_case<float>({2, 3, 4, 5}, {0, 3, 2, 1}, false));
    EXPECT_TRUE(brt_transpose_case<float>({2, 3, 4, 5}, {3, 2, 1, 0}, false));
    EXPECT_TRUE(brt_transpose_case<float>({1, 8, 2, 128}, {0, 2, 1, 3}, false));
}

TEST(BufferRankTest, TransposeRank2) {
    EXPECT_TRUE(brt_transpose_case<float>({4, 7}, {1, 0}, false));
}

// fp16 transpose: word-per-thread packed-half path. Reproduces the visual
// encoder's qkv Transpose ([196,3,16,64] fp16, perm [1,0,2,3] -> [3,196,16,64]).
TEST(BufferRankTest, TransposeFp16) {
    EXPECT_TRUE(brt_transpose_case<uint16_t>({2, 3, 4, 5}, {0, 3, 2, 1}, true));
    EXPECT_TRUE(brt_transpose_case<uint16_t>({2, 3, 4, 5}, {3, 2, 1, 0}, true));
    EXPECT_TRUE(brt_transpose_case<uint16_t>({1, 8, 2, 128}, {0, 2, 1, 3}, true));
    // The exact visual shape: total = 602112 elems = 301056 fp16 words.
    EXPECT_TRUE(brt_transpose_case<uint16_t>({196, 3, 16, 64}, {1, 0, 2, 3}, true));
    // Odd total (one tail word) exercises the e1 >= out_total branch.
    EXPECT_TRUE(brt_transpose_case<uint16_t>({3, 5}, {1, 0}, true));
}

// =========================================================================
// Reduce (fp16 buffer shader exists; reduce_op is lowercase)
// =========================================================================

template <typename T>
bool brt_reduce_case(const std::vector<int> &in_shape,
                 const std::string &reduce_op, const std::vector<int> &axes,
                 int keepdims, bool fp16) {
    Dev d;
    auto torch_in = torch::randn(
        std::vector<int64_t>(in_shape.begin(), in_shape.end()), brt_torch_opt<T>());
    std::vector<int64_t> axes64(axes.begin(), axes.end());

    torch::Tensor torch_out;
    if (reduce_op == "mean") {
        torch_out = torch_in.mean(axes64, /*keepdim=*/keepdims != 0);
    } else if (reduce_op == "sum") {
        torch_out = torch_in.sum(axes64, /*keepdim=*/keepdims != 0);
    } else if (reduce_op == "max") {
        // Tensor::max takes a single dim; use the free function for a
        // multi-axis max reduction.
        torch_out = torch::amax(torch_in, axes64, /*keepdim=*/keepdims != 0);
    } else if (reduce_op == "min") {
        torch_out = torch::amin(torch_in, axes64, /*keepdim=*/keepdims != 0);
    } else {
        return false;
    }
    torch_out = torch_out.contiguous();

    auto input = std::make_shared<Tensor<T>>(in_shape);
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    // axes is an INTS attr → must be bracketed "[a, b]" for parse_attr_list.
    std::string axes_str = "[";
    for (size_t i = 0; i < axes.size(); ++i) {
        if (i)
            axes_str += ", ";
        axes_str += std::to_string(axes[i]);
    }
    axes_str += "]";
    auto op = brt_make_op(vkop::ops::OpType::REDUCE, fp16,
                      {{"reduce_op", reduce_op},
                       {"axes", axes_str},
                       {"keepdims", std::to_string(keepdims)}}, d);
    if (!op)
        return false;
    op->onExecute({input}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out, /*rtol=*/0.03, /*atol=*/0.03);
}

TEST(BufferRankTest, ReduceMeanRank4Keepdims) {
    EXPECT_TRUE(brt_reduce_case<float>({2, 3, 4, 5}, "mean", {1, 2}, 1, false));
    EXPECT_TRUE(brt_reduce_case<uint16_t>({2, 3, 4, 5}, "mean", {1, 2}, 1, true));
}

TEST(BufferRankTest, ReduceSumRank3NoKeepdims) {
    EXPECT_TRUE(brt_reduce_case<float>({3, 4, 5}, "sum", {0, 2}, 0, false));
}

TEST(BufferRankTest, ReduceMaxRank1) {
    EXPECT_TRUE(brt_reduce_case<float>({17}, "max", {0}, 1, false));
    EXPECT_TRUE(brt_reduce_case<float>({17}, "min", {0}, 0, false));
}

// =========================================================================
// Cast (fp32 <-> fp16; fp32-only shader, mode from dtype)
// =========================================================================

TEST(BufferRankTest, CastFp32ToFp16Rank4) {
    Dev d;
    auto torch_in = torch::randn({2, 3, 4, 5}, brt_opt(false));
    auto torch_out = torch_in.to(torch::kFloat16);

    auto input = std::make_shared<Tensor<float>>(std::vector<int>{2, 3, 4, 5});
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto output = brt_make_out<uint16_t>({2, 3, 4, 5}, d);
    auto op = brt_make_op(vkop::ops::OpType::CAST, /*fp16=*/false,
                      {{"to", "10"}}, d); // 10 = FLOAT16
    ASSERT_TRUE(op);
    op->onExecute({input}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    EXPECT_TRUE(brt_close_to_torch(output, torch_out));
}

TEST(BufferRankTest, CastFp16ToFp32Rank2) {
    Dev d;
    auto torch_in = torch::randn({4, 7}, brt_opt(true));
    auto torch_out = torch_in.to(torch::kFloat32);

    auto input = std::make_shared<Tensor<uint16_t>>(std::vector<int>{4, 7});
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto output = brt_make_out<float>({4, 7}, d);
    auto op = brt_make_op(vkop::ops::OpType::CAST, /*fp16=*/false,
                      {{"to", "1"}}, d); // 1 = FLOAT
    ASSERT_TRUE(op);
    op->onExecute({input}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    EXPECT_TRUE(brt_close_to_torch(output, torch_out));
}

// =========================================================================
// Range (scalar int64 start/limit/delta → CPU path)
// =========================================================================

TEST(BufferRankTest, RangeScalarStartLimitDelta) {
    Dev d;
    // start=0, limit=5, delta=1 → [0,1,2,3,4]
    auto start = brt_make_i64({0}, {});
    auto limit = brt_make_i64({5}, {});
    auto delta = brt_make_i64({1}, {});
    brt_upload_i64(start, d);
    brt_upload_i64(limit, d);
    brt_upload_i64(delta, d);

    auto output = brt_make_out<int64_t>({5}, d);
    auto op = brt_make_op(vkop::ops::OpType::RANGE, /*fp16=*/false, {}, d);
    ASSERT_TRUE(op);
    op->onExecute({start, limit, delta}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);

    auto ref = torch::arange(0, 5, 1,
                             torch::TensorOptions().dtype(torch::kInt64));
    EXPECT_TRUE(brt_close_to_torch(output, ref, /*rtol=*/0.0, /*atol=*/0.0));
}

// =========================================================================
// Shape (CPU op; outputs int64 dims of the input)
// =========================================================================

TEST(BufferRankTest, ShapeRank4) {
    Dev d;
    auto torch_in = torch::randn({2, 3, 4, 5}, brt_opt(false));
    auto input = std::make_shared<Tensor<float>>(std::vector<int>{2, 3, 4, 5});
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto output = brt_make_out<int64_t>({4}, d);
    auto op = brt_make_op(vkop::ops::OpType::SHAPE, /*fp16=*/false, {}, d);
    ASSERT_TRUE(op);
    op->onExecute({input}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);

    auto v = output->data();
    ASSERT_EQ(v.size(), 4u);
    EXPECT_EQ(v[0], 2);
    EXPECT_EQ(v[1], 3);
    EXPECT_EQ(v[2], 4);
    EXPECT_EQ(v[3], 5);
}

// =========================================================================
// RotaryEmbedding
// =========================================================================

// HF-style rotate_half reference (half-split, non-interleaved). cos/sin are
// [B, 1, S, head_dim] (half-repeated: cat(half, half)), broadcast over heads.
//   rotate_half(x) = concat(-x[half:], x[:half], dim=-1)
//   q_rot = x * cos + rotate_half(x) * sin
torch::Tensor brt_ref_rotary(const torch::Tensor &x, const torch::Tensor &cos,
                             const torch::Tensor &sin) {
    int d = (int)x.size(-1);
    int half = d / 2;
    auto x1 = x.index({torch::indexing::Slice(), torch::indexing::Slice(),
                       torch::indexing::Slice(),
                       torch::indexing::Slice(0, half)});
    auto x2 = x.index({torch::indexing::Slice(), torch::indexing::Slice(),
                       torch::indexing::Slice(),
                       torch::indexing::Slice(half, d)});
    auto rot = torch::cat({-x2, x1}, -1);
    return x * cos + rot * sin;
}

template <typename T>
bool brt_rotary_case(const std::vector<int> &xshape, bool fp16) {
    Dev d;
    int head_dim = xshape.back();
    int seq = xshape[xshape.size() - 2];
    int heads = xshape[xshape.size() - 3];
    int batch = xshape[0];
    // cos/sin: [B, 1, S, head_dim], half-repeated (cat(half, half)).
    int half = head_dim / 2;
    auto torch_x = torch::randn(
        std::vector<int64_t>(xshape.begin(), xshape.end()), brt_torch_opt<T>());
    auto cos_half = torch::randn({batch, 1, seq, half}, brt_torch_opt<T>());
    auto sin_half = torch::randn({batch, 1, seq, half}, brt_torch_opt<T>());
    auto torch_cos = torch::cat({cos_half, cos_half}, -1);
    auto torch_sin = torch::cat({sin_half, sin_half}, -1);
    auto torch_out = brt_ref_rotary(torch_x, torch_cos, torch_sin);

    auto input = std::make_shared<Tensor<T>>(xshape);
    brt_fill(input, torch_x);
    brt_upload(input, d);
    auto cos_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_cos));
    brt_fill(cos_t, torch_cos);
    brt_upload(cos_t, d);
    auto sin_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_sin));
    brt_fill(sin_t, torch_sin);
    brt_upload(sin_t, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, fp16, {}, d);
    if (!op)
        return false;
    op->onExecute({input, cos_t, sin_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);

    return brt_close_to_torch(output, torch_out, 0.02f, 0.02f);
}

TEST(BufferRankTest, RotaryEmbeddingPrefillAndDecode) {
    // Prefill shape: B=1, heads=16, S=5, head_dim=128 (q-heads).
    EXPECT_TRUE(brt_rotary_case<float>({1, 16, 5, 128}, false));
    EXPECT_TRUE(brt_rotary_case<uint16_t>({1, 16, 5, 128}, true));
    // Decode shape: B=1, heads=16, S=1, head_dim=128.
    EXPECT_TRUE(brt_rotary_case<float>({1, 16, 1, 128}, false));
    EXPECT_TRUE(brt_rotary_case<uint16_t>({1, 16, 1, 128}, true));
    // K-heads (8) — cos/sin still broadcast over heads.
    EXPECT_TRUE(brt_rotary_case<float>({1, 8, 3, 128}, false));
    EXPECT_TRUE(brt_rotary_case<uint16_t>({1, 8, 3, 128}, true));
}

// The vision tower's folded form: fp16 X and Y, but the exporter's fp32 cos/sin
// (RotaryEmbedding.cs_fp32=1 — the graph computes RoPE in fp32 while everything
// around it is fp16, and fold_cast_into_rotary deletes the Cast pair that used
// to carry X across that boundary). The shader must therefore load cos/sin at
// the fp32 stride while reading X at the half2 one; getting that wrong reads a
// half2 word as an fp32 bit pattern (~1e-5, not ~1), so the tolerance is sharp.
bool brt_rotary_mixed_dtype_case(const std::vector<int> &xshape) {
    Dev d;
    int head_dim = xshape.back();
    int seq = xshape[xshape.size() - 2];
    int batch = xshape[0];
    int half = head_dim / 2;
    auto torch_x =
        torch::randn(std::vector<int64_t>(xshape.begin(), xshape.end()),
                     brt_torch_opt<uint16_t>());
    auto cos_half = torch::randn({batch, 1, seq, half}, brt_torch_opt<float>());
    auto sin_half = torch::randn({batch, 1, seq, half}, brt_torch_opt<float>());
    auto torch_cos = torch::cat({cos_half, cos_half}, -1); // fp32, half-repeated
    auto torch_sin = torch::cat({sin_half, sin_half}, -1);
    // Reference = exactly what the deleted Cast pair did: promote X to fp32
    // (exact — every half is a float), rotate in fp32 against fp32 cos/sin, then
    // round once to fp16.
    auto torch_out = brt_ref_rotary(torch_x.to(torch::kFloat32), torch_cos,
                                    torch_sin)
                         .to(torch::kFloat16);

    auto input = std::make_shared<Tensor<uint16_t>>(xshape);
    brt_fill(input, torch_x);
    brt_upload(input, d);
    auto cos_t = std::make_shared<Tensor<float>>(brt_to_int_shape(torch_cos));
    brt_fill(cos_t, torch_cos);
    brt_upload(cos_t, d);
    auto sin_t = std::make_shared<Tensor<float>>(brt_to_int_shape(torch_sin));
    brt_fill(sin_t, torch_sin);
    brt_upload(sin_t, d);

    auto output = brt_make_out<uint16_t>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, /*fp16=*/true, {},
                          d);
    if (!op)
        return false;
    op->onExecute({input, cos_t, sin_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);

    // rtol/atol of one fp16 ulp in either direction: the only difference left
    // is fp32 contraction inside the multiply-add.
    return brt_close_to_torch(output, torch_out, 0.005f, 0.005f);
}

TEST(BufferRankTest, RotaryEmbeddingFp16WithFp32CosSin) {
    // 16 q-heads (prefill + decode) and 8 k-heads, mirroring the test above.
    EXPECT_TRUE(brt_rotary_mixed_dtype_case({1, 16, 5, 128}));
    EXPECT_TRUE(brt_rotary_mixed_dtype_case({1, 16, 1, 128}));
    EXPECT_TRUE(brt_rotary_mixed_dtype_case({1, 8, 3, 128}));
}

// Sanity: cos=1, sin=0 -> q_rot = x*1 + rotate_half(x)*0 = x. Isolates
// indexing/binding from the rotate-half arithmetic.
template <typename T>
bool brt_rotary_identity_case(const std::vector<int> &xshape, bool fp16) {
    Dev d;
    auto torch_x = torch::randn(
        std::vector<int64_t>(xshape.begin(), xshape.end()), brt_torch_opt<T>());
    // Build cos/sin as [B,1,S,head_dim] of 1.0 / 0.0.
    int B = xshape[0], S = xshape[2], hd = xshape[3];
    auto cos_t = torch::ones({B, 1, S, hd}, brt_torch_opt<T>());
    auto sin_t = torch::zeros({B, 1, S, hd}, brt_torch_opt<T>());
    auto torch_out = torch_x; // cos=1, sin=0 => identity

    auto input = std::make_shared<Tensor<T>>(xshape);
    brt_fill(input, torch_x);
    brt_upload(input, d);
    auto cos_tt = std::make_shared<Tensor<T>>(brt_to_int_shape(cos_t));
    brt_fill(cos_tt, cos_t);
    brt_upload(cos_tt, d);
    auto sin_tt = std::make_shared<Tensor<T>>(brt_to_int_shape(sin_t));
    brt_fill(sin_tt, sin_t);
    brt_upload(sin_tt, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, fp16, {}, d);
    if (!op)
        return false;
    op->onExecute({input, cos_tt, sin_tt}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out, 0.001f, 0.001f);
}

TEST(BufferRankTest, RotaryEmbeddingIdentity) {
    EXPECT_TRUE(brt_rotary_identity_case<float>({1, 4, 2, 8}, false));
}

// Folded-Transpose variant: when input_untransposed=1, X is laid out as
// [B, seq, heads, head_dim] (a Transpose(perm=[0,2,1,3]) feeding RE was folded
// away). The output is still [B, heads, seq, head_dim]. The result must match
// running RE on the pre-transposed [B, heads, seq, head_dim] input.
template <typename T>
bool brt_rotary_untransposed_case(const std::vector<int> &xshape_transposed,
                                  bool fp16) {
    // xshape_transposed is [B, heads, seq, head_dim] (the "logical" RE input).
    // The untransposed physical layout is [B, seq, heads, head_dim].
    Dev d;
    int B = xshape_transposed[0];
    int heads = xshape_transposed[1];
    int seq = xshape_transposed[2];
    int head_dim = xshape_transposed[3];
    int half = head_dim / 2;

    auto torch_x_t = torch::randn({B, heads, seq, head_dim}, brt_torch_opt<T>());
    auto cos_half = torch::randn({B, 1, seq, half}, brt_torch_opt<T>());
    auto sin_half = torch::randn({B, 1, seq, half}, brt_torch_opt<T>());
    auto torch_cos = torch::cat({cos_half, cos_half}, -1);
    auto torch_sin = torch::cat({sin_half, sin_half}, -1);
    // Reference: RE on the transposed-layout input.
    auto torch_out = brt_ref_rotary(torch_x_t, torch_cos, torch_sin);

    // Physical input: [B, seq, heads, head_dim] (the Transpose's INPUT, which
    // is what RE sees after the fold — RE reads it as untransposed).
    auto torch_x_untrans = torch_x_t.transpose(1, 2).contiguous();
    std::vector<int> xshape_untrans = {B, seq, heads, head_dim};
    auto input = std::make_shared<Tensor<T>>(xshape_untrans);
    brt_fill(input, torch_x_untrans);
    brt_upload(input, d);
    auto cos_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_cos));
    brt_fill(cos_t, torch_cos);
    brt_upload(cos_t, d);
    auto sin_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_sin));
    brt_fill(sin_t, torch_sin);
    brt_upload(sin_t, d);

    // Output shape is the TRANSPOSED layout [B, heads, seq, head_dim].
    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, fp16,
                          {{"input_untransposed", "1"}}, d);
    if (!op)
        return false;
    op->onExecute({input, cos_t, sin_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    float rtol = fp16 ? 0.02f : 0.001f;
    float atol = fp16 ? 0.02f : 0.001f;
    return brt_close_to_torch(output, torch_out, rtol, atol);
}

TEST(BufferRankTest, RotaryEmbeddingUntransposed) {
    // Q-heads (16), prefill seq=5 + decode seq=1.
    EXPECT_TRUE(brt_rotary_untransposed_case<float>({1, 16, 5, 128}, false));
    EXPECT_TRUE(brt_rotary_untransposed_case<uint16_t>({1, 16, 5, 128}, true));
    EXPECT_TRUE(brt_rotary_untransposed_case<float>({1, 16, 1, 128}, false));
    EXPECT_TRUE(brt_rotary_untransposed_case<uint16_t>({1, 16, 1, 128}, true));
    // K-heads (8).
    EXPECT_TRUE(brt_rotary_untransposed_case<float>({1, 8, 3, 128}, false));
    EXPECT_TRUE(brt_rotary_untransposed_case<uint16_t>({1, 8, 3, 128}, true));
    // LLM-exact prefill shapes (seq=9, the real prefill token count).
    EXPECT_TRUE(brt_rotary_untransposed_case<float>({1, 16, 9, 128}, false));
    EXPECT_TRUE(brt_rotary_untransposed_case<uint16_t>({1, 16, 9, 128}, true));
    EXPECT_TRUE(brt_rotary_untransposed_case<float>({1, 8, 9, 128}, false));
    EXPECT_TRUE(brt_rotary_untransposed_case<uint16_t>({1, 8, 9, 128}, true));
    // Batch>1 (guard).
    EXPECT_TRUE(brt_rotary_untransposed_case<float>({2, 16, 9, 128}, false));
}

// Component read: with input_component set, X is the vision tower's rank-4 qkv
// tensor [seq, C, heads, head_dim] and only component `comp` is rotated; Y is
// the rank-3 [seq, heads, head_dim] the Split+Squeeze chain used to hand over.
// The converter's fuse_qkv_components deletes that chain (a Transpose, a
// Split and C Squeezes per block) by moving this op's read point inside the
// pre-Transpose tensor, so the whole content of the change is one stride term
// — and what this case pins is that it is the RIGHT term: the result has to
// equal RE run on X[:, comp, :, :] alone, for every comp, and Y has to come
// back rank-3 whatever rank the placeholder was declared at.
template <typename T>
bool brt_rotary_component_case(int S, int C, int heads, int head_dim, int comp,
                               bool fp16) {
    using torch::indexing::Slice;
    Dev d;
    auto torch_x = torch::randn({S, C, heads, head_dim}, brt_torch_opt<T>());
    // cos/sin have `seq` rows and no heads axis; the exporter hands them over
    // full-width (cos[d] == cos[d + half], the half-repeat the kernel indexes
    // by bare d).
    auto cos_half = torch::randn({S, head_dim / 2}, brt_torch_opt<T>());
    auto sin_half = torch::randn({S, head_dim / 2}, brt_torch_opt<T>());
    auto torch_cos = torch::cat({cos_half, cos_half}, -1);
    auto torch_sin = torch::cat({sin_half, sin_half}, -1);

    // Reference: the rotation of that one component, on the rank-3 form.
    auto slab = torch_x.index({Slice(), comp, Slice(), Slice()}); // [S,heads,D]
    const int half = head_dim / 2;
    auto x1 = slab.index({Slice(), Slice(), Slice(0, half)});
    auto x2 = slab.index({Slice(), Slice(), Slice(half, head_dim)});
    auto rot = torch::cat({-x2, x1}, -1);
    auto torch_out = slab * torch_cos.unsqueeze(1) + rot * torch_sin.unsqueeze(1);

    auto input =
        std::make_shared<Tensor<T>>(std::vector<int>{S, C, heads, head_dim});
    brt_fill(input, torch_x);
    brt_upload(input, d);
    auto cos_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_cos));
    brt_fill(cos_t, torch_cos);
    brt_upload(cos_t, d);
    auto sin_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_sin));
    brt_fill(sin_t, torch_sin);
    brt_upload(sin_t, d);

    // Rank-4 placeholder with the right element count: without the op's shape
    // resize the tensor would stay rank 4, and the [seq, heads, dim] dims
    // metadata is what the attention op downstream reads.
    auto output = brt_make_out<T>(std::vector<int>{1, S, heads, head_dim}, d);
    auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, fp16,
                          {{"input_component", std::to_string(comp)}}, d);
    if (!op)
        return false;
    op->onExecute({input, cos_t, sin_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    const auto got = output->getShape();
    if (got != std::vector<int>{S, heads, head_dim}) {
        LOG_ERROR("input_component: Y is rank %d, expected rank 3 [%d,%d,%d]",
                  static_cast<int>(got.size()), S, heads, head_dim);
        return false;
    }
    float rtol = fp16 ? 0.02f : 0.001f;
    return brt_close_to_torch(output, torch_out, rtol, rtol);
}

TEST(BufferRankTest, RotaryEmbeddingComponent) {
    // The real tower: 196 tokens, 3 components (q/k/v), 16 heads, head_dim 64.
    for (int c = 0; c < 3; ++c) {
        EXPECT_TRUE(brt_rotary_component_case<uint16_t>(196, 3, 16, 64, c, true));
        EXPECT_TRUE(brt_rotary_component_case<float>(196, 3, 16, 64, c, false));
    }
    // 8 kv heads (GQA's K side) and a different component count, so nothing
    // can accidentally depend on C == 3.
    EXPECT_TRUE(brt_rotary_component_case<uint16_t>(49, 3, 8, 128, 1, true));
    EXPECT_TRUE(brt_rotary_component_case<float>(49, 3, 8, 128, 1, false));
    EXPECT_TRUE(brt_rotary_component_case<uint16_t>(5, 2, 4, 32, 1, true));
    EXPECT_TRUE(brt_rotary_component_case<float>(1, 3, 16, 64, 2, false));
}

// Fused RMSNorm -> RotaryEmbedding (converter pass fuse_rmsnorm_into_rotary):
// input[3] is the 1-D [head_dim] weight and attribute norm_eps turns on the
// per-row normalization inside rotary.comp. The un-fused pair rounds the
// normalized value to the storage dtype before the rotation, so the reference
// does the same and the check is exact.
template <typename T>
bool brt_rotary_norm_case(const std::vector<int> &xshape_t, bool fp16,
                          bool untransposed, float eps) {
    Dev d;
    int B = xshape_t[0];
    int heads = xshape_t[1];
    int seq = xshape_t[2];
    int head_dim = xshape_t[3];
    int half = head_dim / 2;
    auto opt = brt_torch_opt<T>();
    auto torch_x_t = torch::randn({B, heads, seq, head_dim}, opt);
    auto torch_w = torch::randn({head_dim}, opt);
    auto cos_half = torch::randn({B, 1, seq, half}, opt);
    auto sin_half = torch::randn({B, 1, seq, half}, opt);
    auto torch_cos = torch::cat({cos_half, cos_half}, -1);
    auto torch_sin = torch::cat({sin_half, sin_half}, -1);

    auto xf = torch_x_t.to(torch::kFloat32);
    auto wf = torch_w.to(torch::kFloat32);
    auto inv = torch::rsqrt(xf.pow(2).mean(-1, /*keepdim=*/true) + eps);
    auto normed = (xf * inv * wf).to(opt).to(torch::kFloat32);
    auto torch_out = brt_ref_rotary(normed, torch_cos.to(torch::kFloat32),
                                    torch_sin.to(torch::kFloat32));

    torch::Tensor torch_x_phys =
        untransposed ? torch_x_t.transpose(1, 2).contiguous() : torch_x_t;
    std::vector<int> xshape_phys = untransposed
                                       ? std::vector<int>{B, seq, heads, head_dim}
                                       : xshape_t;
    auto input = std::make_shared<Tensor<T>>(xshape_phys);
    brt_fill(input, torch_x_phys);
    brt_upload(input, d);
    auto cos_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_cos));
    brt_fill(cos_t, torch_cos);
    brt_upload(cos_t, d);
    auto sin_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_sin));
    brt_fill(sin_t, torch_sin);
    brt_upload(sin_t, d);
    auto weight_t = std::make_shared<Tensor<T>>(std::vector<int>{head_dim});
    brt_fill(weight_t, torch_w);
    brt_upload(weight_t, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    std::unordered_map<std::string, std::string> attrs = {
        {"norm_eps", std::to_string(eps)}};
    if (untransposed)
        attrs["input_untransposed"] = "1";
    auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, fp16, attrs, d);
    if (!op)
        return false;
    op->onExecute({input, cos_t, sin_t, weight_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    float rtol = fp16 ? 0.02f : 0.001f;
    float atol = fp16 ? 0.02f : 0.001f;
    return brt_close_to_torch(output, torch_out, rtol, atol);
}

TEST(BufferRankTest, RotaryEmbeddingFusedRMSNorm) {
    // LLM prefill/decode shapes (untransposed [B,S,H,D] input).
    EXPECT_TRUE(brt_rotary_norm_case<float>({1, 16, 5, 128}, false, true, 1e-6f));
    EXPECT_TRUE(brt_rotary_norm_case<uint16_t>({1, 16, 5, 128}, true, true, 1e-6f));
    EXPECT_TRUE(brt_rotary_norm_case<float>({1, 8, 1, 128}, false, true, 1e-6f));
    EXPECT_TRUE(brt_rotary_norm_case<uint16_t>({1, 8, 1, 128}, true, true, 1e-6f));
    // Native [B,H,S,D] input, batch > 1, and a shorter head_dim.
    EXPECT_TRUE(brt_rotary_norm_case<float>({2, 8, 3, 64}, false, false, 1e-5f));
    EXPECT_TRUE(brt_rotary_norm_case<uint16_t>({2, 8, 3, 64}, true, false, 1e-5f));
}

// Combined component read (converter pass fuse_parallel_qkv_components): X is
// the merged [B, S, C_total] qkv projection and this op reads the window
// [offset, offset + H*D) out of every row (attribute input_combined =
// "[offset, heads, head_dim, stride]"), writing head-major [B, H, S, D]. The
// reference slices that window, optionally applies the fused RMSNorm per head,
// and rotates the head-major view; the stride/offset check makes this the
// exact same bytes the Split+Reshape handed over before the fold.
template <typename T>
bool brt_rotary_combined_case(int B, int S, int H, int D, int C_total,
                              int offset, bool fp16, bool norm,
                              float eps = 1e-6f) {
    Dev d;
    int half = D / 2;
    auto opt = brt_torch_opt<T>();
    auto torch_x = torch::randn({B, S, C_total}, opt);
    auto torch_w = torch::randn({D}, opt);
    auto cos_half = torch::randn({B, 1, S, half}, opt);
    auto sin_half = torch::randn({B, 1, S, half}, opt);
    auto torch_cos = torch::cat({cos_half, cos_half}, -1);
    auto torch_sin = torch::cat({sin_half, sin_half}, -1);

    // Reference: window -> [B,S,H,D] -> optional norm over D -> [B,H,S,D].
    using torch::indexing::Slice;
    auto comp = torch_x.index(
        {Slice(), Slice(), Slice(offset, offset + H * D)});
    auto bhsd = comp.reshape({B, S, H, D}).transpose(1, 2).contiguous();
    torch::Tensor normed = bhsd;
    if (norm) {
        auto xf = bhsd.to(torch::kFloat32);
        auto wf = torch_w.to(torch::kFloat32);
        auto inv = torch::rsqrt(xf.pow(2).mean(-1, /*keepdim=*/true) + eps);
        normed = (xf * inv * wf).to(opt).to(torch::kFloat32).contiguous();
    }
    auto torch_out = brt_ref_rotary(normed, torch_cos.to(torch::kFloat32),
                                    torch_sin.to(torch::kFloat32));

    auto input = std::make_shared<Tensor<T>>(
        std::vector<int>{B, S, C_total});
    brt_fill(input, torch_x);
    brt_upload(input, d);
    auto cos_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_cos));
    brt_fill(cos_t, torch_cos);
    brt_upload(cos_t, d);
    auto sin_t = std::make_shared<Tensor<T>>(brt_to_int_shape(torch_sin));
    brt_fill(sin_t, torch_sin);
    brt_upload(sin_t, d);
    auto weight_t = std::make_shared<Tensor<T>>(std::vector<int>{D});
    brt_fill(weight_t, torch_w);
    brt_upload(weight_t, d);

    // Rank-3 placeholder with the right element count: the op must resize the
    // output to head-major [B,H,S,D], which is what Attention reads.
    auto output = brt_make_out<T>(std::vector<int>{1, S, H, D}, d);
    std::unordered_map<std::string, std::string> attrs = {
        {"input_combined",
         "[" + std::to_string(offset) + ", " + std::to_string(H) + ", " +
             std::to_string(D) + ", " + std::to_string(C_total) + "]"}};
    if (norm)
        attrs["norm_eps"] = std::to_string(eps);
    auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, fp16, attrs, d);
    if (!op)
        return false;
    if (norm)
        op->onExecute({input, cos_t, sin_t, weight_t}, {output}, 0);
    else
        op->onExecute({input, cos_t, sin_t}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    const auto got = output->getShape();
    if (got != std::vector<int>{B, H, S, D}) {
        LOG_ERROR("input_combined: Y shape rank %d, expected [%d,%d,%d,%d]",
                  static_cast<int>(got.size()), B, H, S, D);
        return false;
    }
    float rtol = fp16 ? 0.03f : 0.002f;
    return brt_close_to_torch(output, torch_out, rtol, rtol);
}

TEST(BufferRankTest, RotaryEmbeddingCombined) {
    // Q at offset 0, K at offset 512 (matching the merged K/Q/V layout).
    EXPECT_TRUE(brt_rotary_combined_case<uint16_t>(2, 5, 16, 128, 4096, 512,
                                                   true, true));
    EXPECT_TRUE(brt_rotary_combined_case<float>(2, 5, 16, 128, 4096, 512,
                                                false, true));
    EXPECT_TRUE(brt_rotary_combined_case<uint16_t>(1, 1, 8, 128, 4096, 0, true,
                                                   true));
    EXPECT_TRUE(brt_rotary_combined_case<float>(3, 4, 4, 64, 512, 128, false,
                                                true));
    // Without the fused norm.
    EXPECT_TRUE(brt_rotary_combined_case<uint16_t>(2, 5, 16, 128, 4096, 512,
                                                   true, false));
    EXPECT_TRUE(brt_rotary_combined_case<float>(2, 5, 8, 64, 512, 0, false,
                                                false));
}

TEST(BufferRankTest, RotaryEmbeddingCombinedRejectsShapeMismatch) {
    Dev d;
    auto x = torch::randn({2, 4, 32}, brt_torch_opt<float>());
    auto cos = torch::randn({2, 1, 4, 8}, brt_torch_opt<float>());
    auto sin = torch::randn({2, 1, 4, 8}, brt_torch_opt<float>());
    auto xi = std::make_shared<Tensor<float>>(brt_to_int_shape(x));
    auto ci = std::make_shared<Tensor<float>>(brt_to_int_shape(cos));
    auto si = std::make_shared<Tensor<float>>(brt_to_int_shape(sin));
    brt_fill(xi, x);
    brt_fill(ci, cos);
    brt_fill(si, sin);
    brt_upload(xi, d);
    brt_upload(ci, d);
    brt_upload(si, d);
    auto out = brt_make_out<float>({2, 2, 4, 8}, d);
    // Wrong stride (row width in the attribute disagrees with X's last axis).
    {
        auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, false,
                              {{"input_combined", "[0, 2, 8, 64]"}}, d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({xi, ci, si}, {out}, 0), std::runtime_error);
    }
    // Window runs off the row.
    {
        auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, false,
                              {{"input_combined", "[24, 2, 8, 32]"}}, d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({xi, ci, si}, {out}, 0), std::runtime_error);
    }
    // Rank-4 X is not the combined form.
    {
        auto x4 = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, 4, 8});
        brt_fill(x4, torch::randn({1, 2, 4, 8}, brt_torch_opt<float>()));
        brt_upload(x4, d);
        auto op = brt_make_op(vkop::ops::OpType::ROTARY_EMBEDDING, false,
                              {{"input_combined", "[0, 2, 8, 32]"}}, d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({x4, ci, si}, {out}, 0), std::runtime_error);
    }
}

// =========================================================================
// RMSNorm — fuses the 9-op Cast->Pow->ReduceMean->Add->Sqrt->Div->Mul->Cast->
// Mul decomposition into one dispatch. Ref: out = x * rsqrt(mean(x^2)+eps) * w
// (normalize over the trailing axis; weight is 1-D over head_dim).
// =========================================================================

template <typename T>
bool brt_rmsnorm_case(const std::vector<int> &xshape, bool fp16, float eps) {
    Dev d;
    auto torch_x = torch::randn(
        std::vector<int64_t>(xshape.begin(), xshape.end()), brt_torch_opt<T>());
    int head_dim = xshape.back();
    auto torch_w = torch::randn({head_dim}, brt_torch_opt<T>());
    // Ref: rms = mean(x^2) over last dim; out = x * rsqrt(rms+eps) * w.
    auto msq = torch_x.pow(2).mean(-1, /*keepdim=*/true);
    auto inv_rms = torch::rsqrt(msq + eps);
    auto torch_out = torch_x * inv_rms * torch_w;

    auto input = std::make_shared<Tensor<T>>(xshape);
    brt_fill(input, torch_x);
    brt_upload(input, d);
    auto weight = std::make_shared<Tensor<T>>(std::vector<int>{head_dim});
    brt_fill(weight, torch_w);
    brt_upload(weight, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::RMSNORM, fp16,
                          {{"eps", std::to_string(eps)}, {"axis", "-1"}}, d);
    if (!op)
        return false;
    op->onExecute({input, weight}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    // fp16 tolerance a touch looser (compute is fp32, but x/w are fp16).
    float rtol = fp16 ? 0.03f : 0.001f;
    float atol = fp16 ? 0.03f : 0.001f;
    return brt_close_to_torch(output, torch_out, rtol, atol);
}

TEST(BufferRankTest, RMSNormFp32AndFp16) {
    // head_dim=128 (the LLM decode shape), outer = B*H*S slices.
    EXPECT_TRUE(brt_rmsnorm_case<float>({1, 16, 1, 128}, false, 1e-6f));
    EXPECT_TRUE(brt_rmsnorm_case<uint16_t>({1, 16, 1, 128}, true, 1e-6f));
    // Multi-slice outer (prefill-ish, S>1) + larger head_dim.
    EXPECT_TRUE(brt_rmsnorm_case<float>({2, 8, 3, 64}, false, 1e-5f));
    EXPECT_TRUE(brt_rmsnorm_case<uint16_t>({2, 8, 3, 64}, true, 1e-5f));
    // head_dim=256 (q_norm/k_norm can be larger).
    EXPECT_TRUE(brt_rmsnorm_case<float>({1, 4, 5, 256}, false, 1e-6f));
    EXPECT_TRUE(brt_rmsnorm_case<uint16_t>({1, 4, 5, 256}, true, 1e-6f));
}

// RMSNorm residual=1 (converter pass fuse_residual_rmsnorm): inputs
// [x, w, r], outputs [y, s] with s = x + r in the activation dtype and
// y = RMSNorm(s). s must equal the separate Add's result exactly (it is the
// next residual), y the plain RMSNorm of that s.
template <typename T>
bool brt_rmsnorm_residual_case(const std::vector<int> &xshape, bool fp16,
                               float eps) {
    Dev d;
    std::vector<int64_t> shp(xshape.begin(), xshape.end());
    auto torch_x = torch::randn(shp, brt_torch_opt<T>());
    auto torch_r = torch::randn(shp, brt_torch_opt<T>()) * 4;
    int head_dim = xshape.back();
    auto torch_w = torch::randn({head_dim}, brt_torch_opt<T>());
    auto torch_s = torch_x + torch_r;            // rounded in T, like Add
    auto sf = torch_s.to(torch::kFloat32);
    auto inv_rms = torch::rsqrt(sf.pow(2).mean(-1, true) + eps);
    auto torch_y = (sf * inv_rms * torch_w.to(torch::kFloat32))
                       .to(torch_s.scalar_type());

    auto x = std::make_shared<Tensor<T>>(xshape);
    brt_fill(x, torch_x);
    brt_upload(x, d);
    auto r = std::make_shared<Tensor<T>>(xshape);
    brt_fill(r, torch_r);
    brt_upload(r, d);
    auto w = std::make_shared<Tensor<T>>(std::vector<int>{head_dim});
    brt_fill(w, torch_w);
    brt_upload(w, d);
    auto y = brt_make_out<T>(xshape, d);
    auto sum = brt_make_out<T>(xshape, d);
    auto op = brt_make_op(vkop::ops::OpType::RMSNORM, fp16,
                          {{"eps", std::to_string(eps)},
                           {"axis", "-1"},
                           {"residual", "1"}},
                          d);
    if (!op)
        return false;
    op->onExecute({x, w, r}, {y, sum}, 0);
    brt_run_op(op.get(), d);
    y->copyToCPU(d.cmdpool);
    sum->copyToCPU(d.cmdpool);
    float tol = fp16 ? 0.03f : 0.001f;
    return brt_close_to_torch(sum, torch_s, 0.0f, 0.0f) &&
           brt_close_to_torch(y, torch_y, tol, tol);
}

TEST(BufferRankTest, RMSNormResidual) {
    EXPECT_TRUE(brt_rmsnorm_residual_case<uint16_t>({1, 1, 2048}, true, 1e-6f));
    EXPECT_TRUE(brt_rmsnorm_residual_case<float>({1, 1, 2048}, false, 1e-6f));
    EXPECT_TRUE(brt_rmsnorm_residual_case<uint16_t>({1, 7, 896}, true, 1e-6f));
    EXPECT_TRUE(brt_rmsnorm_residual_case<float>({2, 3, 64}, false, 1e-5f));
}

// RMSNorm adaln=1 / gate=1 (converter pass fuse_adaln_rmsnorm): out =
// round(round(x*inv_rms*w) * (1 + scale[row]) + shift[row]); gate=1 makes the
// residual slot a sublayer output: r = round(gate * sub), s = round(x + r).
// fp32 here (the bf16 cases are in Bf16ActivationTest).
TEST(BufferRankTest, RMSNormAdaLn) {
    Dev d;
    const int rows = 3, H = 512;  // inner > 256: the AdaLN path
    const int stride = 6 * H, T = 2;
    auto x = torch::randn({rows, H});
    auto w = torch::randn({H});
    auto table = torch::randn({T, stride});
    auto sub = torch::randn({rows, H}) * 3;
    std::vector<int64_t> idx_v = {1, 0, 1};
    auto idx = brt_make_i64(idx_v, {rows});

    auto xi = std::make_shared<Tensor<float>>(std::vector<int>{rows, H});
    brt_fill(xi, x); brt_upload(xi, d);
    auto wi = std::make_shared<Tensor<float>>(std::vector<int>{H});
    brt_fill(wi, w); brt_upload(wi, d);
    auto ti = std::make_shared<Tensor<float>>(
        std::vector<int>{T, stride});
    brt_fill(ti, table); brt_upload(ti, d);
    auto si = std::make_shared<Tensor<float>>(std::vector<int>{rows, H});
    brt_fill(si, sub); brt_upload(si, d);
    brt_upload_i64(idx, d);

    auto scale = table.index_select(0, torch::tensor(idx_v)).narrow(1, H, H);
    auto shift = table.index_select(0, torch::tensor(idx_v)).narrow(1, 0, H);
    auto gate = table.index_select(0, torch::tensor(idx_v)).narrow(1, 2 * H, H);
    auto y0 = x * torch::rsqrt(x.pow(2).mean(-1, true) + 1e-6f) * w;
    auto ref0 = y0 * (1 + scale) + shift;
    {
        auto out0 = brt_make_out<float>({rows, H}, d);
        auto op = brt_make_op(vkop::ops::OpType::RMSNORM, false,
                              {{"eps", "1e-6"}, {"axis", "-1"},
                               {"adaln", "1"},
                               {"shift_off", "0"},
                               {"scale_off", std::to_string(H)}},
                              d);
        ASSERT_TRUE(op);
        op->onExecute({xi, wi, ti, idx}, {out0}, 0);
        brt_run_op(op.get(), d);
        out0->copyToCPU(d.cmdpool);
        EXPECT_TRUE(brt_close_to_torch(out0, ref0, 1e-4f, 1e-4f));
    }
    {
        auto s_ref = x + gate * sub;
        auto y1 = s_ref * torch::rsqrt(s_ref.pow(2).mean(-1, true) + 1e-6f) * w;
        auto ref1 = y1 * (1 + scale) + shift;
        auto out0 = brt_make_out<float>({rows, H}, d);
        auto out1 = brt_make_out<float>({rows, H}, d);
        auto op = brt_make_op(vkop::ops::OpType::RMSNORM, false,
                              {{"eps", "1e-6"}, {"axis", "-1"},
                               {"residual", "1"}, {"adaln", "1"},
                               {"gate", "1"},
                               {"shift_off", "0"},
                               {"scale_off", std::to_string(H)},
                               {"gate_off", std::to_string(2 * H)}},
                              d);
        ASSERT_TRUE(op);
        op->onExecute({xi, wi, si, ti, idx, ti, idx}, {out0, out1}, 0);
        brt_run_op(op.get(), d);
        out0->copyToCPU(d.cmdpool);
        out1->copyToCPU(d.cmdpool);
        EXPECT_TRUE(brt_close_to_torch(out1, s_ref, 1e-5f, 1e-5f));
        EXPECT_TRUE(brt_close_to_torch(out0, ref1, 1e-4f, 1e-4f));
    }
}

// =========================================================================
// MatMul transB — fold Transpose(last-2-swap) into MatMul's B input. The
// shader reads B[j*K+k] instead of B[k*N+j]. Verified by: MatMul(A, B^T) with
// transB=1 must equal torch::matmul(A, B) where B is the UN-transposed matrix
// (i.e. we feed B stored as [batch,N,K] and assert the result matches A@B).
// =========================================================================

template <typename T>
bool brt_matmul_transB_case(const std::vector<int> &ashape,
                            const std::vector<int> &bshape_untrans, bool fp16) {
    // ashape = [B, M, K], bshape_untrans = [B, K, N] (the "logical" B).
    // We store B physically as [B, N, K] (transposed last two) and set transB.
    Dev d;
    auto torch_a = torch::randn(
        std::vector<int64_t>(ashape.begin(), ashape.end()), brt_torch_opt<T>());
    auto torch_b = torch::randn(
        std::vector<int64_t>(bshape_untrans.begin(), bshape_untrans.end()),
        brt_torch_opt<T>());
    // Reference: C = A @ B (B is the logical [B,K,N] matrix).
    auto torch_out = torch::matmul(torch_a, torch_b);

    // Physical B stored transposed: [B, N, K].
    auto torch_b_phys = torch_b.transpose(-1, -2).contiguous();
    int B = bshape_untrans[0], K = bshape_untrans[1], N = bshape_untrans[2];
    std::vector<int> b_phys_shape = {B, N, K};

    auto input_a = std::make_shared<Tensor<T>>(ashape);
    brt_fill(input_a, torch_a);
    brt_upload(input_a, d);
    auto input_b = std::make_shared<Tensor<T>>(b_phys_shape);
    brt_fill(input_b, torch_b_phys);
    brt_upload(input_b, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::MATMUL, fp16,
                          {{"transB", "1"}}, d);
    if (!op)
        return false;
    op->onExecute({input_a, input_b}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    float rtol = fp16 ? 0.03f : 0.001f;
    float atol = fp16 ? 0.03f : 0.001f;
    return brt_close_to_torch(output, torch_out, rtol, atol);
}

TEST(BufferRankTest, MatMulTransB) {
    // [B,M,K] @ [B,K,N], B stored physically as [B,N,K].
    EXPECT_TRUE(brt_matmul_transB_case<float>({1, 8, 16}, {1, 16, 4}, false));
    EXPECT_TRUE(brt_matmul_transB_case<uint16_t>({1, 8, 16}, {1, 16, 4}, true));
    // batched, non-square M != N.
    EXPECT_TRUE(brt_matmul_transB_case<float>({2, 5, 12}, {2, 12, 7}, false));
    EXPECT_TRUE(brt_matmul_transB_case<uint16_t>({2, 5, 12}, {2, 12, 7}, true));
}

// Non-transB MatMul: standard [B,M,K] @ [B,K,N] (B stored row-major K x N).
// Exercises the cooperative-matrix fp16 path on shapes that mirror the LLM:
// M=1 (single-token decode), large K (multi K-tile loop), large N (many
// N-workgroups). transB=0.
template <typename T>
bool brt_matmul_case(const std::vector<int> &ashape,
                     const std::vector<int> &bshape, bool fp16) {
    Dev d;
    auto torch_a = torch::randn(
        std::vector<int64_t>(ashape.begin(), ashape.end()), brt_torch_opt<T>());
    auto torch_b = torch::randn(
        std::vector<int64_t>(bshape.begin(), bshape.end()), brt_torch_opt<T>());
    auto torch_out = torch::matmul(torch_a, torch_b);

    auto input_a = std::make_shared<Tensor<T>>(ashape);
    brt_fill(input_a, torch_a);
    brt_upload(input_a, d);
    auto input_b = std::make_shared<Tensor<T>>(bshape);
    brt_fill(input_b, torch_b);
    brt_upload(input_b, d);

    auto output = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::MATMUL, fp16, {}, d);
    if (!op)
        return false;
    op->onExecute({input_a, input_b}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    float rtol = fp16 ? 0.03f : 0.001f;
    float atol = fp16 ? 0.05f : 0.001f;
    return brt_close_to_torch(output, torch_out, rtol, atol);
}

TEST(BufferRankTest, MatMulCoop) {
    // small, single K-tile (K=16), M = BM = 16 exactly.
    EXPECT_TRUE(brt_matmul_case<float>({1, 16, 16}, {1, 16, 32}, false));
    EXPECT_TRUE(brt_matmul_case<uint16_t>({1, 16, 16}, {1, 16, 32}, true));
    // M=1 (LLM decode shape), multi K-tile (K=64 = 4 tiles).
    EXPECT_TRUE(brt_matmul_case<uint16_t>({1, 1, 64}, {1, 64, 32}, true));
    // M=9 (prefill shape), non-tile-multiple M.
    EXPECT_TRUE(brt_matmul_case<uint16_t>({1, 9, 64}, {1, 64, 48}, true));
    // Large N spanning many N-workgroups, M=1, big K (like q_proj).
    EXPECT_TRUE(brt_matmul_case<uint16_t>({1, 1, 128}, {1, 128, 256}, true));
    // N not a multiple of BN=32 (tests odd-N pack path).
    EXPECT_TRUE(brt_matmul_case<uint16_t>({1, 8, 16}, {1, 16, 17}, true));
}

// =========================================================================
// MatMul down_act — the SwiGLU down_proj fold.
// One MatMul computes silu(x @ Wg) * (x @ Wu) @ Wd, so the M x N_up activation
// tensor is never materialized and the gate/up GEMMs and the elementwise glue
// all disappear. Verified against the four-tensor decomposition — the runtime
// kernels recompute the activations, so the fused form is an exact (not
// approximate) rewrite, and any accumulation-order difference stays inside the
// fp16 tolerance.
// =========================================================================

// ONNX MatMul convention: out = in @ W (W stored [in_features, out_features],
// contraction over W's axis 0), matching the exporter's layout. The matmuls
// run in fp32: the fp16 tensors are exact (the pattern below is a multiple of
// 2^-3), but an fp16 torch matmul rounds each partial sum to fp16, and those
// partial sums are exactly what the pattern is sized to keep small -- the
// final cast to the test's dtype happens in brt_close_to_torch.
torch::Tensor brt_ref_down_act(const torch::Tensor &x, const torch::Tensor &wg,
                               const torch::Tensor &wu, const torch::Tensor &wd) {
    auto f = [](const torch::Tensor &t) { return t.to(torch::kFloat); };
    auto gate = torch::matmul(f(x), f(wg));
    auto up = torch::matmul(f(x), f(wu));
    auto act = gate * torch::sigmoid(gate) * up;
    return torch::matmul(act, f(wd));
}

template <typename T>
bool brt_down_act_case(int m, int k_out, int n_up, int n, bool fp16,
                       float scale = 0.125f) {
    // Deterministic operands. x is identically 1 (each output is then a pure
    // sum over N_up, so any misindexing shows up as a bias). The weights come
    // from the pattern (i*37) % 29 - 14 scaled to +-1.75: 37 and 29 are
    // coprime, so the residues sweep [-14, 14] in a pseudo-random order whose
    // 29-term cycles sum to zero -- every partial sum (gate, up, and their
    // N_up-wide recombination) is then a few residuals wide, far inside fp16
    // range. A raw arange ramp is NOT: its `up` row sums (133120 at
    // k_out=n_up=64) overflow fp16 to inf, and the zero gate turns that into
    // 0 * inf = nan in the reference itself. All three weights carry the
    // pattern (wd=ones would NOT catch a transposed Wd read -- ones is its
    // own transpose), and the comparison runs in fp32 (see brt_ref_down_act).
    // The scale argument drops for the full-width cases: at N_up=6144 the
    // N_up-wide recombination of +-1.75 taps overflows the fp16 output store
    // (the reference's own value would exceed 65504), so the tap height shrinks
    // rather than the shape.
    auto pat = [&](int rows, int cols) {
        auto t = torch::arange(rows * cols,
                               torch::TensorOptions().dtype(torch::kInt));
        return (((t * 37) % 29 - 14).to(torch::kFloat) * scale)
            .to(brt_torch_opt<T>())
            .reshape({rows, cols});
    };
    auto torch_x = torch::ones({m, k_out}, brt_torch_opt<T>());
    auto torch_wg = pat(k_out, n_up);
    auto torch_wu = pat(k_out, n_up);
    auto torch_wd = pat(n_up, n);
    auto torch_out = brt_ref_down_act(torch_x, torch_wg, torch_wu, torch_wd);
    Dev d;

    auto in_x = std::make_shared<Tensor<T>>(std::vector<int>{m, k_out});
    auto in_wd = std::make_shared<Tensor<T>>(std::vector<int>{n_up, n});
    auto in_wg = std::make_shared<Tensor<T>>(std::vector<int>{k_out, n_up});
    auto in_wu = std::make_shared<Tensor<T>>(std::vector<int>{k_out, n_up});
    brt_fill(in_x, torch_x);
    brt_fill(in_wd, torch_wd);
    brt_fill(in_wg, torch_wg);
    brt_fill(in_wu, torch_wu);
    brt_upload(in_x, d);
    brt_upload(in_wd, d);
    brt_upload(in_wg, d);
    brt_upload(in_wu, d);

    auto output = brt_make_out<T>(std::vector<int>{m, n}, d);
    // down_act's operand order is the fused node's: [x, Wd, Wg, Wu].
    auto op = brt_make_op(vkop::ops::OpType::MATMUL, fp16,
                          {{"down_act", "1"}}, d);
    if (!op) {
        std::printf("[down_act m=%d k_out=%d n_up=%d n=%d] op creation "
                    "returned null\n",
                    m, k_out, n_up, n);
        return false;
    }
    op->onExecute({in_x, in_wd, in_wg, in_wu}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    float rtol = fp16 ? 0.03f : 0.001f;
    float atol = fp16 ? 0.05f : 0.001f;
    auto flat = torch_out.cpu().contiguous().flatten();
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (flat.scalar_type() != at::kHalf)
            flat = flat.to(at::kHalf);
    }
    bool ok = true;
    int bad = 0;
    float maxdiff = 0.0f;
    int bad_rows = 0;
    for (int i = 0; i < output->num_elements(); ++i) {
        float got, exp;
        if constexpr (std::is_same_v<T, uint16_t>) {
            got = vkop::core::ITensor::fp16_to_fp32((*output)[i]);
            exp = vkop::core::ITensor::fp16_to_fp32(
                reinterpret_cast<const uint16_t *>(
                    flat.template data_ptr<at::Half>())[i]);
        } else {
            got = float((*output)[i]);
            exp = float(flat[i].template item<T>());
        }
        float thr = std::max(std::abs(exp) * rtol, atol);
        float d = std::abs(got - exp);
        maxdiff = std::max(maxdiff, d);
        if (d > thr) {
            if (bad < 10)
                std::printf("[down_act m=%d n=%d] mismatch %d (r=%d c=%d): "
                            "got=%f exp=%f\n",
                            m, n, i, i / n, i % n, got, exp);
            ++bad;
            ok = false;
        }
    }
    if (!ok) {
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                float got, exp;
                if constexpr (std::is_same_v<T, uint16_t>) {
                    got = vkop::core::ITensor::fp16_to_fp32((*output)[r * n + c]);
                    exp = vkop::core::ITensor::fp16_to_fp32(reinterpret_cast<
                        const uint16_t *>(
                        flat.template data_ptr<at::Half>())[r * n + c]);
                } else {
                    got = float((*output)[r * n + c]);
                    exp = float(flat[r * n + c].template item<T>());
                }
                if (std::abs(got - exp) > std::max(std::abs(exp) * rtol, atol)) {
                    ++bad_rows;
                    break;
                }
            }
        }
        std::printf("[down_act m=%d k_out=%d n_up=%d n=%d] FAIL: %d/%lld "
                    "elements in %d/%d rows, maxdiff=%f\n",
                    m, k_out, n_up, n, bad,
                    static_cast<long long>(output->num_elements()), bad_rows, m,
                    maxdiff);
    }
    return ok;
}

// The int8-weight fold: all three weights byte-quantized, and the three
// per-column scales concatenated into ONE fp32 table as [Sd (n) | Sg (n_up) |
// Su (n_up)] (binding 4). The comparison uses the DEQUANTIZED weights, so the
// only difference left vs the reference is accumulation order and the fp16
// output rounding -- the same tolerance the fp16 cases use. m == 1 exercises
// the dedicated single-row deposit entry; larger m the 16-row tile.
template <typename T>
bool brt_down_act_w8_case(int m, int k_out, int n_up, int n,
                          bool lane_major = false) {
    auto pat = [](int rows, int cols) {
        auto t = torch::arange(rows * cols,
                               torch::TensorOptions().dtype(torch::kInt));
        return (((t * 37) % 29 - 14).to(torch::kFloat) * 0.125f)
            .reshape({rows, cols});
    };
    auto torch_x = torch::ones({m, k_out}, brt_torch_opt<T>());
    auto wg = pat(k_out, n_up);
    auto wu = pat(k_out, n_up);
    auto wd = pat(n_up, n);
    // Per-output-column absmax / 127, the converter's weight-only scheme.
    auto quant = [](const torch::Tensor &w) {
        auto amax = w.abs().amax(0);
        auto s = torch::where(amax == 0, torch::ones_like(amax), amax / 127.0);
        auto q = torch::round(w / s).clamp(-127, 127).to(torch::kChar);
        return std::make_pair(q.contiguous(), s.to(torch::kFloat));
    };
    auto qg = quant(wg), qu = quant(wu), qd = quant(wd);
    auto dq = [](const std::pair<torch::Tensor, torch::Tensor> &p) {
        return p.first.to(torch::kFloat) * p.second;
    };
    auto torch_out = brt_ref_down_act(torch_x, dq(qg), dq(qu), dq(qd));
    auto scale = torch::cat({qd.second, qg.second, qu.second});
    Dev d;

    auto in_x = std::make_shared<Tensor<T>>(std::vector<int>{m, k_out});
    auto in_wd = std::make_shared<Tensor<int8_t>>(
        std::vector<int>{n_up, n});
    auto in_wg = std::make_shared<Tensor<int8_t>>(
        lane_major ? std::vector<int>{k_out, n_up / 8, 8}
                   : std::vector<int>{k_out, n_up});
    auto in_wu = std::make_shared<Tensor<int8_t>>(
        lane_major ? std::vector<int>{k_out, n_up / 8, 8}
                   : std::vector<int>{k_out, n_up});
    auto in_s = std::make_shared<Tensor<float>>(
        std::vector<int>{n + 2 * n_up});
    brt_fill(in_x, torch_x);
    brt_fill(in_wd, qd.first);
    brt_fill(in_wg, qg.first);
    brt_fill(in_wu, qu.first);
    brt_fill(in_s, scale);
    brt_upload(in_x, d);
    brt_upload(in_wd, d);
    brt_upload(in_wg, d);
    brt_upload(in_wu, d);
    brt_upload(in_s, d);

    auto output = brt_make_out<T>(std::vector<int>{m, n}, d);
    auto op = brt_make_op(vkop::ops::OpType::MATMUL, true,
                          {{"down_act", "1"}}, d);
    if (!op)
        return false;
    op->onExecute({in_x, in_wd, in_wg, in_wu, in_s}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out, 0.03f, 0.05f);
}

TEST(BufferRankTest, MatMulDownActInt8) {
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(1, 32, 64, 32));
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(1, 64, 64, 64));
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(4, 32, 64, 32));
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(64, 32, 64, 64));
    // Two up-blocks (GX = 2): the concatenated table's Sg/Su offsets move.
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(1, 32, 128, 64));
    // Lane-major rank-3 weights [K_out, N_up/8, 8], the layout the converter
    // emits for the byte path. Flattened, a lane's 8 columns follow the same
    // n = band*8 + lane order as the rank-2 row, so the payload is identical
    // and only the declared rank differs. The host must take K_out from the
    // LEADING dim: reading shape[rank-2] returns the band count (N_up/8) and
    // truncates the contraction, which these cases catch (the host also
    // refuses that mismatch outright rather than emitting a short down_proj).
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(1, 32, 64, 32, true));
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(1, 64, 128, 64, true));
    EXPECT_TRUE(brt_down_act_w8_case<uint16_t>(64, 32, 128, 64, true));
}

// The fold's shader strides Wg/Wu rows by the up width (uPC.K = n_up), while
// the converter's lane-major layout pads each 8-column group to a whole
// 16-byte word. At n_up % 8 != 0 the declared row width is
// ceil(n_up/8)*8, so host and shader disagree about the stride; the host
// must refuse the fold instead of running it and reading the wrong columns.
TEST(BufferRankTest, MatMulDownActRejectsNUpNotMultipleOf8) {
    Dev d;
    const int m = 1, k_out = 32, n_up = 12, n = 32;  // n_up % 8 == 4
    const int bands = (n_up + 7) / 8;                // padded lane-major rows
    auto x = torch::ones({m, k_out}, brt_torch_opt<uint16_t>());
    auto wd = torch::zeros({n_up, n}, torch::TensorOptions().dtype(torch::kChar));
    auto wgt = torch::zeros({k_out, bands, 8},
                            torch::TensorOptions().dtype(torch::kChar));
    auto scale = torch::zeros({n + 2 * n_up}, brt_torch_opt<float>());
    auto in_x = std::make_shared<Tensor<uint16_t>>(std::vector<int>{m, k_out});
    auto in_wd = std::make_shared<Tensor<int8_t>>(std::vector<int>{n_up, n});
    auto in_wg = std::make_shared<Tensor<int8_t>>(
        std::vector<int>{k_out, bands, 8});
    auto in_wu = std::make_shared<Tensor<int8_t>>(
        std::vector<int>{k_out, bands, 8});
    auto in_s = std::make_shared<Tensor<float>>(
        std::vector<int>{n + 2 * n_up});
    brt_fill(in_x, x);
    brt_fill(in_wd, wd);
    brt_fill(in_wg, wgt);
    brt_fill(in_wu, wgt);
    brt_fill(in_s, scale);
    brt_upload(in_x, d);
    brt_upload(in_wd, d);
    brt_upload(in_wg, d);
    brt_upload(in_wu, d);
    brt_upload(in_s, d);
    auto output = brt_make_out<uint16_t>(std::vector<int>{m, n}, d);
    auto op = brt_make_op(vkop::ops::OpType::MATMUL, true,
                          {{"down_act", "1"}}, d);
    ASSERT_TRUE(op);
    EXPECT_THROW(op->onExecute({in_x, in_wd, in_wg, in_wu, in_s}, {output}, 0),
                 std::runtime_error);
}

TEST(BufferRankTest, MatMulDownAct) {
    // The fp16 cases. The fold module ships only as fp16; the same inputs at
    // fp32 go through the generic kernels (no down_act fold), so the fp16
    // comparison is the one that exercises the fold.
    // GEMV form (M=1 is the decode shape): split-K deposit + fold over scratch.
    EXPECT_TRUE(brt_down_act_case<uint16_t>(1, 32, 64, 32, true));
    EXPECT_TRUE(brt_down_act_case<uint16_t>(1, 64, 64, 64, true));
    // M > 1 through the GEMV form (batch*m rows, one block per row).
    EXPECT_TRUE(brt_down_act_case<uint16_t>(4, 32, 64, 32, true));
    // 16-row tile multiples, N spans the fold's 4-column quads.
    EXPECT_TRUE(brt_down_act_case<uint16_t>(64, 32, 64, 64, true));
    // Two up-blocks (GX = 2) for the deposit's grid-x split.
    EXPECT_TRUE(brt_down_act_case<uint16_t>(64, 32, 128, 64, true));
    // The Qwen3-VL decoder's real down_proj shape: K_out=2048 (ks_n = 8 K
    // slices), N_up=6144 (GX = 12 up blocks), N=2048. M=15 is the prefill row
    // count (one partial 16-row tile), M=1 the decode GEMV. This is the only
    // case that exercises ks_n > 1 -- several K slices per (row, gx) slot
    // group and the fold's slice-sum refill.
    // Isolate ks_n>1 vs GX>1: the two real-shape failures must split.
    EXPECT_TRUE(brt_down_act_case<uint16_t>(1, 2048, 512, 64, true, 0.02f));
    EXPECT_TRUE(brt_down_act_case<uint16_t>(1, 32, 1024, 64, true, 0.02f));
    EXPECT_TRUE(brt_down_act_case<uint16_t>(15, 2048, 6144, 2048, true, 0.02f));
    EXPECT_TRUE(brt_down_act_case<uint16_t>(1, 2048, 6144, 2048, true, 0.02f));
}

// The fold's Wg/Wu are LANE-MAJOR: [K_out, ceil(N_up/8), 8], the layout the
// converter's fold_swiglu_down_proj emits so one lane's eight columns are a
// single 16-byte word. When N_up is a multiple of 8 that rounding is a no-op,
// so the 3-D form is the SAME bytes as the plain [K_out, N_up] one -- which is
// why every case above (all with N_up % 8 == 0) passes while feeding the 2-D
// shapes. This pins that equivalence instead of leaving it implied: a fold that
// started reading the group index differently would still pass the 2-D cases
// but fail here.
TEST(BufferRankTest, MatMulDownActLaneMajorLayoutIsEquivalent) {
    // Same operand values, two declared shapes, one payload.
    for (int n_up : {64, 128, 512}) {
        const int k_out = 32, n = 64, m = 1;
        auto pat = [&](int rows, int cols) {
            auto t = torch::arange(rows * cols,
                                   torch::TensorOptions().dtype(torch::kInt));
            return (((t * 37) % 29 - 14).to(torch::kFloat) * 0.125f)
                .to(torch::kHalf)
                .reshape({rows, cols});
        };
        auto torch_x = torch::ones({m, k_out}, torch::kHalf);
        auto torch_wg = pat(k_out, n_up);
        auto torch_wu = pat(k_out, n_up);
        auto torch_wd = pat(n_up, n);
        auto torch_out = brt_ref_down_act(torch_x, torch_wg, torch_wu,
                                          torch_wd);

        auto run_with = [&](const std::vector<int> &gated_shape) -> bool {
            Dev d;
            auto in_x =
                std::make_shared<Tensor<uint16_t>>(std::vector<int>{m, k_out});
            auto in_wd =
                std::make_shared<Tensor<uint16_t>>(std::vector<int>{n_up, n});
            auto in_wg =
                std::make_shared<Tensor<uint16_t>>(gated_shape);
            auto in_wu =
                std::make_shared<Tensor<uint16_t>>(gated_shape);
            brt_fill(in_x, torch_x);
            brt_fill(in_wd, torch_wd);
            // Same values either way; only the DECLARED shape differs, and
            // reshape is a pure view over the flattened bytes.
            std::vector<int64_t> gshape(gated_shape.begin(),
                                        gated_shape.end());
            brt_fill(in_wg, torch_wg.reshape(gshape));
            brt_fill(in_wu, torch_wu.reshape(gshape));
            brt_upload(in_x, d);
            brt_upload(in_wd, d);
            brt_upload(in_wg, d);
            brt_upload(in_wu, d);
            auto output = brt_make_out<uint16_t>(std::vector<int>{m, n}, d);
            auto op = brt_make_op(vkop::ops::OpType::MATMUL, 1,
                                  {{"down_act", "1"}}, d);
            if (!op) return false;
            op->onExecute({in_x, in_wd, in_wg, in_wu}, {output}, 0);
            brt_run_op(op.get(), d);
            output->copyToCPU(d.cmdpool);
            return brt_close_to_torch(output, torch_out, 0.03f, 0.05f);
        };

        const std::vector<int> plain{k_out, n_up};
        const std::vector<int> lane{k_out, n_up / 8, 8};
        EXPECT_TRUE(run_with(plain)) << "plain layout, n_up=" << n_up;
        EXPECT_TRUE(run_with(lane)) << "lane-major layout, n_up=" << n_up;
    }
}

// =========================================================================
// FusedElemwise — register-machine chain in ONE dispatch.
// Tests Add -> Sqrt -> Mul: out = sqrt(A + B) * A.
// Program (op codes: ADD=1, SQRT=6, MUL=3; 4 ints/op {op,dst,a,b}):
//   reg[0]=A, reg[1]=B (preloaded inputs)
//   op0: ADD  dst=2 a=0 b=1   -> reg[2] = A+B
//   op1: SQRT dst=3 a=2 b=0   -> reg[3] = sqrt(reg[2])   (b unused)
//   op2: MUL  dst=0 a=3 b=0   -> reg[0] = sqrt(A+B)*A    (final, writes reg 0)
// Verifies the fused single-dispatch result is bit-exact (within fp tol) vs
// running the three ops sequentially.
// =========================================================================

template <typename T>
bool brt_fused_addsqrtmul_case(const std::vector<int> &shape, bool fp16) {
    Dev d;
    auto torch_a = torch::randn(
        std::vector<int64_t>(shape.begin(), shape.end()), brt_torch_opt<T>());
    // B biased positive so A+B >= 0 (sqrt domain); keep magnitude modest.
    auto torch_b = torch::abs(torch::randn(
        std::vector<int64_t>(shape.begin(), shape.end()), brt_torch_opt<T>()));
    auto torch_out = torch::sqrt(torch_a + torch_b) * torch_a;

    auto in_a = std::make_shared<Tensor<T>>(shape);
    auto in_b = std::make_shared<Tensor<T>>(shape);
    brt_fill(in_a, torch_a);
    brt_fill(in_b, torch_b);
    brt_upload(in_a, d);
    brt_upload(in_b, d);

    auto output = brt_make_out<T>(shape, d);
    // ops: ADD{1,2,0,1} SQRT{6,3,2,0} MUL{3,0,3,0}
    std::string ops_str = "[1,2,0,1, 6,3,2,0, 3,0,3,0]";
    // input_shapes: 2 inputs, rank 1 → [N, N] (both pointwise, full shape).
    std::string shp = "[" + std::to_string(vkop::ops::total_elems(shape)) + "," +
                      std::to_string(vkop::ops::total_elems(shape)) + "]";
    std::string out_shp = "[" + std::to_string(vkop::ops::total_elems(shape)) + "]";
    auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, fp16,
                      {{"ops", ops_str},
                       {"input_shapes", shp},
                       {"out_shape", out_shp},
                       {"rank", "1"},
                       {"scalars", "[]"}},
                      d);
    if (!op)
        return false;
    op->onExecute({in_a, in_b}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

// Broadcast variant: A is full shape, B is scalar (rank-1 size-1 → all 1s in
// the dims block). Verifies broadcast_index + scalar-input fast path.
template <typename T>
bool brt_fused_addsqrtmul_broadcast_case(const std::vector<int> &shape,
                                         bool fp16) {
    Dev d;
    auto torch_a = torch::randn(
        std::vector<int64_t>(shape.begin(), shape.end()), brt_torch_opt<T>());
    // Scalar B (a single value broadcast). Keep A+B >= 0.
    float bval = 1.5f;
    auto torch_b_scalar = torch::full({}, bval, brt_torch_opt<T>());
    auto torch_out = torch::sqrt(torch_a + bval) * torch_a;

    auto in_a = std::make_shared<Tensor<T>>(shape);
    brt_fill(in_a, torch_a);
    brt_upload(in_a, d);
    // Scalar input: a 1-element tensor.
    auto in_b = std::make_shared<Tensor<T>>(std::vector<int>{1});
    std::vector<T> bv{T(bval)};
    if constexpr (std::is_same_v<T, uint16_t>) {
        bv[0] = vkop::core::ITensor::fp32_to_fp16(bval);
    }
    in_b->fillToCPU(bv);
    brt_upload(in_b, d);

    auto output = brt_make_out<T>(shape, d);
    std::string ops_str = "[1,2,0,1, 6,3,2,0, 3,0,3,0]";
    int n = vkop::ops::total_elems(shape);
    // input_shapes: slot0 = out shape (N), slot1 = scalar (1).
    std::string shp = "[" + std::to_string(n) + ",1]";
    std::string out_shp = "[" + std::to_string(n) + "]";
    auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, fp16,
                      {{"ops", ops_str},
                       {"input_shapes", shp},
                       {"out_shape", out_shp},
                       {"rank", "1"},
                       {"scalars", "[]"}},
                      d);
    if (!op)
        return false;
    op->onExecute({in_a, in_b}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, FusedElemwiseAddSqrtMulPointwise) {
    EXPECT_TRUE(brt_fused_addsqrtmul_case<float>({2, 3, 4, 5}, false));
    EXPECT_TRUE(brt_fused_addsqrtmul_case<uint16_t>({2, 3, 4, 5}, true));
    // Odd count to exercise the fp16 tail word (one leftover half).
    EXPECT_TRUE(brt_fused_addsqrtmul_case<float>({17}, false));
    EXPECT_TRUE(brt_fused_addsqrtmul_case<uint16_t>({17}, true));
}

TEST(BufferRankTest, FusedElemwiseAddSqrtMulBroadcastScalar) {
    EXPECT_TRUE(brt_fused_addsqrtmul_broadcast_case<float>({2, 3, 4, 5}, false));
    EXPECT_TRUE(
        brt_fused_addsqrtmul_broadcast_case<uint16_t>({2, 3, 4, 5}, true));
}

// Scalar-constant operand path: out = sqrt(A / 2.0). The 2.0 is encoded as a
// program scalar (operand 100+), NOT a register input. Verifies the shader's
// scalar-operand decode (a >= 100 reads uProg.data[scalarsBase + (a-100)]).
// Program: Div{4,2,0,100} Sqrt{6,0,2,0} — reg0=A, Div(reg0,scalar0)->reg2,
// Sqrt(reg2)->reg0. scalars=[2.0].
template <typename T>
bool brt_fused_divscalar_case(const std::vector<int> &shape, bool fp16) {
    Dev d;
    auto torch_a = torch::abs(torch::randn(
        std::vector<int64_t>(shape.begin(), shape.end()), brt_torch_opt<T>()));
    float sval = 2.0f;
    auto torch_out = torch::sqrt(torch_a / sval);

    auto in_a = std::make_shared<Tensor<T>>(shape);
    brt_fill(in_a, torch_a);
    brt_upload(in_a, d);
    // The scalar is NOT a bound input here — it lives only in the program.
    // (In the real converter, scalar leaves are still bound as SSBOs but the
    //  operand path uses 100+. Here we omit the scalar input to test the
    //  pure program-scalar path: nInputs=1, only A is bound.)
    auto output = brt_make_out<T>(shape, d);
    // ops: Div{4,2,0,100} Sqrt{6,0,2,0}
    std::string ops_str = "[4,2,0,100, 6,0,2,0]";
    int n = vkop::ops::total_elems(shape);
    std::string shp = "[" + std::to_string(n) + "]";
    auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, fp16,
                      {{"ops", ops_str},
                       {"input_shapes", shp},
                       {"out_shape", shp},
                       {"rank", "1"},
                       {"scalars", "[2.0]"}},
                      d);
    if (!op)
        return false;
    op->onExecute({in_a}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, FusedElemwiseDivScalarProgram) {
    EXPECT_TRUE(brt_fused_divscalar_case<float>({2, 3, 4, 5}, false));
    EXPECT_TRUE(brt_fused_divscalar_case<uint16_t>({2, 3, 4, 5}, true));
    EXPECT_TRUE(brt_fused_divscalar_case<float>({17}, false));
    EXPECT_TRUE(brt_fused_divscalar_case<uint16_t>({17}, true));
}

// Fused POW over a negative base with an integer exponent. GLSL pow(a, b) is
// exp(b*log(a)) and NaNs for a < 0, so a fused Snake chain
// (`x + sin^2(ax)/a`, i.e. Pow(Sin(..), 2)) turned all-NaN on the audio VAE.
// The shader now follows buffer/pow.comp's ONNX rule: odd/even integer
// exponent flips the sign. Program: POW{5,1,0,100} -> reg1 = A^2.0 (A signed).
template <typename T>
bool brt_fused_pow_negative_base_case(const std::vector<int> &shape,
                                      bool fp16) {
    Dev d;
    auto torch_a = torch::randn(
        std::vector<int64_t>(shape.begin(), shape.end()), brt_torch_opt<T>());
    const float kExp = 2.0f;
    auto torch_out = torch::pow(torch_a, kExp);

    auto in_a = std::make_shared<Tensor<T>>(shape);
    brt_fill(in_a, torch_a);
    brt_upload(in_a, d);

    auto output = brt_make_out<T>(shape, d);
    std::string ops_str = "[5,0,0,100]";
    int n = vkop::ops::total_elems(shape);
    std::string shp = "[" + std::to_string(n) + "]";
    auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, fp16,
                          {{"ops", ops_str},
                           {"input_shapes", shp},
                           {"out_shape", shp},
                           {"rank", "1"},
                           {"scalars", "[2.0]"}},
                          d);
    if (!op)
        return false;
    op->onExecute({in_a}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, FusedElemwisePowNegativeBase) {
    EXPECT_TRUE(brt_fused_pow_negative_base_case<float>({2, 3, 4, 5}, false));
    EXPECT_TRUE(
        brt_fused_pow_negative_base_case<uint16_t>({2, 3, 4, 5}, true));
    EXPECT_TRUE(brt_fused_pow_negative_base_case<float>({17}, false));
    EXPECT_TRUE(brt_fused_pow_negative_base_case<uint16_t>({17}, true));
}

// Broadcast chain where input 0 is a LOWER-RANK / non-scalar broadcast tensor
// whose own dims DIFFER from the output dims — the q_norm RMSNorm failure
// mode. In the real graph, a ReduceMean produces [1,1,N,1] feeding a pointwise
// Mul with a [1,1,N,M] tensor (output [1,1,N,M]). The old build_program aliased
// input 0's dims slot to the OUTPUT shape, so broadcast_index read input 0 with
// the output dims → OOB garbage → fp16 Cast → inf → "!!!!!!" decode output.
//
// Reduced to rank 2: A=[M,1] (input 0, broadcasts along axis 1), B=[M,N]
// (input 1, full shape). Chain Add->Sqrt->Mul: out[i][j] = sqrt(A[i,0]+B[i,j])
// * A[i,0]. With the fix, each input carries its OWN dims in the program's
// dims block (input 0 at slot 1, NOT aliased to the output shape at slot 0).
template <typename T>
bool brt_fused_addsqrtmul_input0_lowrank_case(int M, int N, bool fp16) {
    Dev d;
    // A: [M,1] broadcast leaf (input 0). Bias positive so A+B >= 0 (sqrt).
    auto torch_a = torch::abs(torch::randn({M, 1}, brt_torch_opt<T>())) + 0.5;
    auto torch_b = torch::abs(torch::randn({M, N}, brt_torch_opt<T>()));
    // Reference: A broadcasts [M,1]->[M,N] in A+B and in the final mul.
    auto torch_out = torch::sqrt(torch_a + torch_b) * torch_a;

    auto in_a = std::make_shared<Tensor<T>>(std::vector<int>{M, 1});
    auto in_b = std::make_shared<Tensor<T>>(std::vector<int>{M, N});
    brt_fill(in_a, torch_a);
    brt_fill(in_b, torch_b);
    brt_upload(in_a, d);
    brt_upload(in_b, d);

    // Output is the broadcast-max shape [M,N] (NOT input 0's [M,1]).
    auto output = brt_make_out<T>(std::vector<int>{M, N}, d);
    // ops: ADD{1,2,0,1} SQRT{6,3,2,0} MUL{3,0,3,0}
    std::string ops_str = "[1,2,0,1, 6,3,2,0, 3,0,3,0]";
    // input_shapes attr (left-aligned per input, padded to rank 2): input0
    // [M,1], input1 [M,N]. (build_program derives dims from LIVE tensors, so
    // this attr is a fallback; the live [M,1]/[M,N] shapes are authoritative.)
    std::string shp = "[" + std::to_string(M) + ",1," + std::to_string(M) +
                      "," + std::to_string(N) + "]";
    std::string out_shp = "[" + std::to_string(M) + "," + std::to_string(N) + "]";
    auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, fp16,
                      {{"ops", ops_str},
                       {"input_shapes", shp},
                       {"out_shape", out_shp},
                       {"rank", "2"},
                       {"scalars", "[]"}},
                      d);
    if (!op)
        return false;
    op->onExecute({in_a, in_b}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, FusedElemwiseBroadcastInput0LowRank) {
    // input0 [8,1] broadcasts to output [8,8] — input0's own dims (slot 1 in
    // the dims block) must NOT be aliased to the output shape (slot 0).
    EXPECT_TRUE(brt_fused_addsqrtmul_input0_lowrank_case<float>(8, 8, false));
    EXPECT_TRUE(brt_fused_addsqrtmul_input0_lowrank_case<uint16_t>(8, 8, true));
    // Odd total (8*7=56) to exercise the fp16 tail word.
    EXPECT_TRUE(brt_fused_addsqrtmul_input0_lowrank_case<float>(8, 7, false));
    EXPECT_TRUE(brt_fused_addsqrtmul_input0_lowrank_case<uint16_t>(8, 7, true));
}

// =========================================================================
// SILU opcode (14): the SwiGLU gate collapse. The converter rewrites a
// SIGMOID whose only consumer is MUL(same_input, sigmoid) into ONE word:
//   [7,2,0,0, 3,0,0,2]  (SIGMOID x -> r2; MUL(x, r2) -> r0)
// becomes
//   [14,0,0,0]          (r0 = x*sigmoid(x))
// The whole point is that the emitted CHAIN is unchanged for every other
// input — here a second Mul by a gate tensor (the down-projection operand),
// exactly as the SwiGLU block composes it: out = silu(gate) * up.
// Reference: torch.nn.functional.silu(gate) * up. The two programs must agree
// to the same tolerance as any other fp16 chain (the collapse drops an
// intermediate register round), so this test both pins the opcode decode and
// catches a collapse that folded the WRONG mul (e.g. consumed the up operand).
// =========================================================================
template <typename T>
bool brt_fused_silu_case(const std::vector<int> &shape, bool fp16,
                         bool collapsed) {
    Dev d;
    auto torch_gate = torch::randn(
        std::vector<int64_t>(shape.begin(), shape.end()), brt_torch_opt<T>())
        * 3.0f; // widen: sigmoid saturates at both ends
    auto torch_up = torch::randn(
        std::vector<int64_t>(shape.begin(), shape.end()), brt_torch_opt<T>());
    auto torch_out = torch::tests::silu(torch_gate) * torch_up;

    auto gate = std::make_shared<Tensor<T>>(shape);
    auto up = std::make_shared<Tensor<T>>(shape);
    brt_fill(gate, torch_gate);
    brt_fill(up, torch_up);
    brt_upload(gate, d);
    brt_upload(up, d);

    auto output = brt_make_out<T>(shape, d);
    // collapsed: SILU{14,2,0,0} MUL{3,0,2,1}  — silu(gate) * up
    // reference: SIGMOID{7,2,0,0} MUL{3,3,0,2} MUL{3,0,3,1}
    std::string ops_str = collapsed ? "[14,2,0,0, 3,0,2,1]"
                                    : "[7,2,0,0, 3,3,0,2, 3,0,3,1]";
    int n = vkop::ops::total_elems(shape);
    std::string shp = "[" + std::to_string(n) + "," + std::to_string(n) + "]";
    std::string out_shp = "[" + std::to_string(n) + "]";
    auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, fp16,
                          {{"ops", ops_str},
                           {"input_shapes", shp},
                           {"out_shape", out_shp},
                           {"rank", "1"},
                           {"scalars", "[]"}},
                          d);
    if (!op)
        return false;
    op->onExecute({gate, up}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, FusedElemwiseSiluGate) {
    EXPECT_TRUE(brt_fused_silu_case<float>({2, 3, 4, 5}, false, /*collapsed=*/true));
    EXPECT_TRUE(brt_fused_silu_case<uint16_t>({2, 3, 4, 5}, true, true));
    // Odd count exercises the fp16 tail word.
    EXPECT_TRUE(brt_fused_silu_case<float>({17}, false, true));
    EXPECT_TRUE(brt_fused_silu_case<uint16_t>({17}, true, true));
    // The uncollapsed 3-word form must land in the same place — any drift
    // between the two is the collapse's error budget, not the interpreter's.
    EXPECT_TRUE(brt_fused_silu_case<float>({2, 3, 4, 5}, false, false));
    EXPECT_TRUE(brt_fused_silu_case<uint16_t>({2, 3, 4, 5}, true, false));
    // Saturation: |x| ~ 20 puts exp(-x) near the fp32 overflow limit, where a
    // naive x*sigmoid(x) written as x/(1+exp(-x)) still has to give 0 / x.
    {
        Dev d;
        auto g = torch::full({8}, -40.0f, brt_torch_opt<float>());
        auto u = torch::full({8}, 2.0f, brt_torch_opt<float>());
        auto ref = torch::tests::silu(g) * u;
        auto gate = std::make_shared<Tensor<float>>(std::vector<int>{8});
        auto up = std::make_shared<Tensor<float>>(std::vector<int>{8});
        brt_fill(gate, g);
        brt_fill(up, u);
        brt_upload(gate, d);
        brt_upload(up, d);
        auto output = brt_make_out<float>(std::vector<int>{8}, d);
        auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, false,
                              {{"ops", "[14,2,0,0, 3,0,2,1]"},
                               {"input_shapes", "[8,8]"},
                               {"out_shape", "[8]"},
                               {"rank", "1"},
                               {"scalars", "[]"}},
                              d);
        if (op) {
            op->onExecute({gate, up}, {output}, 0);
            brt_run_op(op.get(), d);
            output->copyToCPU(d.cmdpool);
            EXPECT_TRUE(brt_close_to_torch(output, ref));
        }
    }
}

// =========================================================================
// The converter's register program, executed on the CPU.
//
// Every fused chain in the real model is generated by the same interpreter in
// onnx2vkop (fuse_elemwise_chain -> fold_fuse_elemwise_chain), so the thing
// worth testing end-to-end is not one hand-written program but the shape of
// the code that emits them. This mirrors the SHADER's semantics exactly (see
// shaders/buffer/fused_elemwise.comp): operand < 100 = register, >= 100 =
// scalars[a-100]; dst 0 is the stored output; the chain's own broadcast is
// handled by the host, so here every input is already the same shape.
//
// It is deliberately not shared with the Python: the two emitters agreeing is
// the property under test, and a shared helper would make the agreement
// vacuous.
// =========================================================================
float brt_fused_eval_op(int oc, float av, float bv) {
    switch (oc) {
    case 1:  return av + bv;
    case 2:  return av - bv;
    case 3:  return av * bv;
    case 4:  return av / bv;
    case 5:  return std::pow(av, bv);
    case 6:  return std::sqrt(av);
    case 7:  return 1.0f / (1.0f + std::exp(-av));
    case 8:  return -av;
    case 9:  return std::exp(av);
    case 10: return std::tanh(av);
    case 11: return av; // CAST, same-dtype no-op
    case 12: return (bv != 0.0f) ? av : 0.0f; // WHERE fallback
    case 13: return std::erf(av);
    case 14: return av / (1.0f + std::exp(-av)); // SILU == av * sigmoid(av)
    default: LOG_ERROR("unknown fused opcode %d", oc); return 0.0f;
    }
}

// Same regex recover_ops() uses in onnx2vkop/optimizer.py: every integer,
// walked four at a time. A regex rather than a split so a formatting change
// in `ops_str` (the attr is a string of a Python list) cannot silently shift
// the operand columns.
std::vector<int> brt_recover_fused_ops(const std::string &ops_str) {
    std::vector<int> v;
    static const std::regex re(R"(-?\d+)");
    for (auto it = std::sregex_iterator(ops_str.begin(), ops_str.end(), re);
         it != std::sregex_iterator(); ++it) {
        v.push_back(std::stoi(it->str()));
    }
    return v;
}

std::vector<float> brt_recover_fused_scalars(const std::string &sc_str) {
    std::vector<float> v;
    static const std::regex re(R"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)");
    for (auto it = std::sregex_iterator(sc_str.begin(), sc_str.end(), re);
         it != std::sregex_iterator(); ++it) {
        v.push_back(std::stof(it->str()));
    }
    return v;
}

// Interpret an emitted ops string over one element's input values.
void brt_fused_ref_element(const std::vector<int> &ops,
                           const std::vector<float> &scalars,
                           const std::vector<float> &input_vals,
                           std::vector<float> &regs_out) {
    std::vector<float> reg(vkop::ops::kFusedMaxRegs, 0.0f);
    for (size_t k = 0; k < input_vals.size() && k < reg.size(); ++k) {
        reg[k] = input_vals[k];
    }
    auto operand = [&](int x) {
        if (x >= 100) {
            int si = x - 100;
            return (si >= 0 && si < (int)scalars.size()) ? scalars[si] : 0.0f;
        }
        return (x >= 0 && x < (int)reg.size()) ? reg[x] : 0.0f;
    };
    for (size_t o = 0; o + 3 < ops.size(); o += 4) {
        float av = operand(ops[o + 2]);
        float bv = operand(ops[o + 3]);
        float r = brt_fused_eval_op(ops[o], av, bv);
        if (ops[o + 1] >= 0 && ops[o + 1] < (int)reg.size()) {
            reg[ops[o + 1]] = r;
        }
    }
    regs_out = reg;
}

// Full-tensor reference: apply the emitted program to every element. Every
// input is the same shape (the chains under test are pointwise), so the
// broadcast machinery is out of the picture and the program is the only thing
// being checked.
template <typename T>
torch::Tensor
brt_fused_ref_tensor(const std::string &ops_str, const std::string &scalars_str,
                     const std::vector<torch::Tensor> &in_vals) {
    auto ops = brt_recover_fused_ops(ops_str);
    auto scalars = brt_recover_fused_scalars(scalars_str);
    std::vector<torch::Tensor> flats;
    for (auto &t : in_vals) {
        flats.push_back(t.cpu().contiguous().flatten().to(torch::kFloat32));
    }
    int64_t n = flats[0].numel();
    // The interpreter above always runs in fp32 and the reference is built in
    // fp32, so build the tensor fp32 too. brt_close_to_torch is what has to
    // accept the dtype crossing: rounding `regs[0]` into a `T` slot here would
    // round a SECOND time (once out of the interpreter, once out of the
    // kernel's fp16 store) and the two roundings do not agree to any useful
    // tolerance.
    auto out = torch::empty({n}, torch::TensorOptions().dtype(torch::kFloat32));
    auto *op = out.data_ptr<float>();
    std::vector<float> vals(flats.size());
    std::vector<float> regs;
    for (int64_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < flats.size(); ++k) {
            vals[k] = flats[k].data_ptr<float>()[i];
        }
        brt_fused_ref_element(ops, scalars, vals, regs);
        op[i] = regs[0];
    }
    return out;
}

// Run one emitted program on the GPU over `inputs` and compare with the CPU
// reference above; `fp16` toggles the storage dtype of both.
template <typename T>
bool brt_fused_program_case(const std::string &ops_str,
                            const std::vector<torch::Tensor> &torch_ins,
                            const std::vector<int> &shape, bool fp16,
                            const std::string &scalars_str = "[]",
                            float rtol = 0.02f) {
    Dev d;
    auto opt = brt_torch_opt<T>();
    std::vector<std::shared_ptr<vkop::core::ITensor>> ins;
    for (auto &t : torch_ins) {
        auto in = std::make_shared<Tensor<T>>(shape);
        // brt_fill reads the source at the TEMPLATE dtype (a raw Half* when T
        // is uint16_t), so the source has to be converted here — brt_torch_opt
        // is a dtype tag, it does not convert anything.
        brt_fill(in, t.to(opt).reshape(
                         std::vector<int64_t>(shape.begin(), shape.end())));
        brt_upload(in, d);
        ins.push_back(in);
    }
    auto output = brt_make_out<T>(shape, d);

    int n = vkop::ops::total_elems(shape);
    std::string shp;
    for (size_t k = 0; k < ins.size(); ++k) {
        shp += (k ? "," : "") + std::to_string(n);
    }
    std::string out_shp = std::to_string(n);
    auto op = brt_make_op(vkop::ops::OpType::FUSED_ELEMWISE, fp16,
                          {{"ops", ops_str},
                           {"input_shapes", shp},
                           {"out_shape", out_shp},
                           {"rank", "1"},
                           {"scalars", scalars_str}},
                          d);
    if (!op)
        return false;
    op->onExecute(ins, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    auto ref = brt_fused_ref_tensor<T>(ops_str, scalars_str, torch_ins);
    return brt_close_to_torch(output, ref, rtol);
}

// SwiGLU: out = mul(mul(x, sigmoid(x)), up). This is the exact chain the
// converter emits for a Qwen-family MLP gate. Before the SILU opcode the
// program was 3 words [7,2,0,0, 3,3,0,2, 3,0,3,1]; after the gate collapse it
// is 2 [14,2,0,0, 3,0,2,1]. Both strings below are copied from real converter
// output (see the swiglu program dump for layer 0), so a change on either side
// of the pipeline shows up here as a diff rather than as a silent wrong logit.
TEST(BufferRankTest, FusedProgramSwiGluPreAndPostSilu) {
    std::vector<int> shape{2, 3, 4, 5};
    auto opt = brt_torch_opt<float>();
    auto x = torch::randn({2, 3, 4, 5}, opt) * 3.0f;
    auto up = torch::randn({2, 3, 4, 5}, opt);
    std::vector<torch::Tensor> ins{x, up};

    const std::string pre_silu = "[7,2,0,0, 3,3,0,2, 3,0,3,1]";
    const std::string post_silu = "[14,2,0,0, 3,0,2,1]";
    EXPECT_TRUE(brt_fused_program_case<float>(pre_silu, ins, shape, false));
    EXPECT_TRUE(brt_fused_program_case<float>(post_silu, ins, shape, false));
    EXPECT_TRUE(brt_fused_program_case<uint16_t>(post_silu, ins, shape, true));
    // The two forms must land in the SAME place, not merely near torch: the
    // collapse is a rewrite of an existing program and its only licence is
    // that the dropped register round is exact.
    auto a = brt_fused_ref_tensor<float>(pre_silu, "[]", ins);
    auto b = brt_fused_ref_tensor<float>(post_silu, "[]", ins);
    EXPECT_TRUE(torch::allclose(a, b));

    // The emitted strings must be what the register widths allow.
    EXPECT_LE(brt_recover_fused_ops(post_silu).size() / 4,
              static_cast<size_t>(vkop::ops::kFusedMaxOps));
    EXPECT_EQ(brt_recover_fused_ops(post_silu).size() % 4, 0u);
    // ---- Gate collapse: patched into optimizer.fold_fuse_elemwise_chain ----
    // A chain that ends in MUL(x, sigmoid(x)) wants the 2-word SILU form, and
    // the pre-SILU 3-word form must stop being emitted for that shape. This
    // suite has no ONNX model to run the pass on, so the check reads the
    // converter source: it fails if the rule is dropped, and it tells anyone
    // editing tests/BufferRankTest.cpp to re-dump the program strings by hand.
    {
        const char *srcs[] = {
            "model/pypi/onnx2vkop/optimizer.py",          // build/ root
            "../model/pypi/onnx2vkop/optimizer.py",       // build/tests/
            "../../model/pypi/onnx2vkop/optimizer.py",    // build/tests/x/
        };
        std::string src;
        bool found = false;
        for (const char *p : srcs) {
            std::ifstream f(p);
            if (!f.good())
                continue;
            src.assign(std::istreambuf_iterator<char>(f),
                       std::istreambuf_iterator<char>());
            found = true;
            break;
        }
        // Two different files can hold the same marker string, so an absent
        // one is a real failure — the pass moved or was renamed.
        ASSERT_TRUE(found) << "converter source not reachable from "
                           << std::filesystem::current_path();
        EXPECT_NE(src.find("FUSED_OP_CODES_SILU"), std::string::npos)
            << "source is " << src.size() << " bytes";
    }
}

// Scalar-constant + unary sweep: every opcode the shader can execute, with the
// operand encodings the converter uses (register, scalar at 100+i, and inputs
// preloaded into reg[nInputs..]). A program that reads 0 instead of a scalar,
// or a register index off by one, shows up as a wrong value here.
TEST(BufferRankTest, FusedProgramOpcodeCoverage) {
    std::vector<int> shape{17}; // odd: exercises the fp16 tail word
    auto opt = brt_torch_opt<float>();
    auto x = torch::randn({17}, opt).abs() + 3.0f; // positive: safe sqrt/pow
    auto y = torch::randn({17}, opt);
    std::vector<torch::Tensor> ins{x, y};
    // r0=x r1=y; binary, then every unary, ending in reg 0. NOTE: operand 0
    // is register 0, not "unused" — a unary op's b slot must hold a register
    // that exists (the shader loads it unconditionally). WHERE is
    // (b != 0) ? a : 0, so its b has to be the flag, not a scratch reg.
    const std::string ops =
        "[1,2,0,1, 2,3,0,1, 3,4,0,1, 4,5,0,100, 5,6,2,100, "
        "6,7,2,0, 7,8,4,0, 8,9,4,0, 9,10,3,0, 10,11,6,0, "
        "11,0,0,0, 13,12,7,0, 14,13,0,0, 1,0,12,13]";
    EXPECT_TRUE(brt_fused_program_case<float>(ops, ins, shape, false, "[2.0]"));
    EXPECT_TRUE(brt_fused_program_case<uint16_t>(ops, ins, shape, true, "[2.0]",
                                               /*rtol=*/0.05f));
}

// out coord c reads in coord floor(c * in_dim / out_dim) per axis — the same
// integer math resize.comp does. Applied per axis so dims that don't change
// are skipped, as the shader does.
torch::Tensor brt_ref_resize_nearest(const torch::Tensor &data,
                                     const std::vector<int> &out_shape) {
    torch::Tensor cur = data;
    for (size_t axis = 0; axis < out_shape.size(); ++axis) {
        int n_in = static_cast<int>(cur.size(axis));
        int n_out = out_shape[axis];
        if (n_in == n_out)
            continue;
        std::vector<int64_t> idx(static_cast<size_t>(n_out));
        for (int i = 0; i < n_out; ++i)
            idx[i] = static_cast<int64_t>((static_cast<int64_t>(i) * n_in) /
                                          n_out);
        cur = cur.index_select(static_cast<int64_t>(axis),
                               torch::tensor(idx));
    }
    return cur;
}

template <typename T>
bool brt_resize_case(const std::vector<int> &in_shape,
                     const std::vector<int> &out_shape, bool fp16) {
    Dev d;
    std::vector<int64_t> shp(in_shape.begin(), in_shape.end());
    auto torch_in = torch::randn(shp, brt_torch_opt<T>());
    auto torch_out = brt_ref_resize_nearest(torch_in, out_shape);

    auto input = std::make_shared<Tensor<T>>(in_shape);
    brt_fill(input, torch_in);
    brt_upload(input, d);

    auto output = brt_make_out<T>(out_shape, d);
    std::string sizes = "[";
    for (size_t i = 0; i < out_shape.size(); ++i) {
        sizes += std::to_string(out_shape[i]) + (i + 1 < out_shape.size() ? "," : "");
    }
    sizes += "]";
    auto op = brt_make_op(vkop::ops::OpType::RESIZE, fp16,
                          {{"mode", "nearest"},
                           {"coordinate_transformation_mode", "asymmetric"},
                           {"nearest_mode", "floor"},
                           {"sizes", sizes}},
                          d);
    if (!op)
        return false;
    op->onExecute({input}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, torch_out);
}

TEST(BufferRankTest, ResizeNearestUpAndDown) {
    // upsample both spatial axes, plus a rank-5 case with identity dims.
    EXPECT_TRUE(brt_resize_case<float>({1, 3, 4, 5}, {1, 3, 8, 10}, false));
    EXPECT_TRUE(brt_resize_case<uint16_t>({1, 3, 4, 5}, {1, 3, 8, 10}, true));
    EXPECT_TRUE(brt_resize_case<float>({1, 2, 3, 4, 5}, {1, 2, 6, 4, 10},
                                       false));
    // downsample, and an odd output count for the fp16 tail word.
    EXPECT_TRUE(brt_resize_case<float>({1, 3, 8, 10}, {1, 3, 4, 5}, false));
    EXPECT_TRUE(brt_resize_case<uint16_t>({1, 3, 4, 5}, {1, 3, 7, 5}, true));
}

// =========================================================================
// Attention — fused Q·Kᵀ·scale (+mask) -> softmax -> ·V in one dispatch,
// replacing the converter's MatMul -> scale+bias -> Softmax -> MatMul chain.
// Q=[B,H,S,D], K=V=[B,Hkv,kv,D]; GQA h_kv = h/rep. Ref: per kv head g,
// softmax(Q_g @ Kᵀ * scale + mask) @ V_g (computed in fp32, cast to T).
// =========================================================================

// `mask_causal` (implies use_mask) passes the standard causal bias AS AN
// ADDITIVE MASK with causal=0 — 0 at j <= kv - S + s, fp16 min above, exactly
// what llm_chat's causal_bias() builds — so the kernel learns the mask is
// causal only from the op's `mask_causal` declaration. That is the one path
// the causal tile skip (attention.comp: t_end) depends on, and the only one
// that can catch a skip that stops too early: nothing else in this file
// reaches it, because every causal case here is S <= 197 < TILE_KV=256, and a
// causal-only op never carries a mask at all.
// `seq_rank` selects the non-native Q/K/V layout: 0 is the kernel's native
// [B,H,S,D]; 4 is seq_major's [B,S,H,D], the very same numbers handed over with
// the head and seq axes swapped; 3 is the rank-3 [S,H,D] the ViT vision tower's
// fold actually leaves behind (its Split drops the batch axis, so the tensor
// the head-reorder Transpose reads is rank 3). Either way it is a pure
// addressing change — a row is D contiguous elements in every layout — so the
// reference is just the [B,S,H,D] view of the identical fp32 result, and the
// bar is unchanged. A wrong row base reads a *different head's* row and still
// produces plausible-looking softmax output, which is exactly the failure that
// would otherwise reach the vision tower silently.
template <typename T>
bool brt_attention_case(int B, int H, int S, int D, int kv, int rep,
                        bool causal, bool use_mask, bool mask_causal = false,
                        int seq_rank = 0) {
    Dev d;
    const int Hkv = H / rep;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;

    auto opt = brt_torch_opt<T>();
    auto q = torch::randn({B, H, S, D}, opt);
    auto k = torch::randn({B, Hkv, kv, D}, opt);
    auto v = torch::randn({B, Hkv, kv, D}, opt);
    torch::Tensor mask;
    if (use_mask && mask_causal) {
        mask = torch::full({B, 1, S, kv}, -65504.0f, opt);
        for (int i = 0; i < S; ++i) {
            mask.index_put_({Slice(), Slice(), i, Slice(0, i + (kv - S) + 1)},
                            0.0f);
        }
    } else if (use_mask) {
        mask = torch::randn({B, 1, S, kv}, opt);
    }

    // Reference in fp32, cast to T at the end.
    auto qf = q.to(torch::kFloat32);
    auto kf = k.to(torch::kFloat32);
    auto vf = v.to(torch::kFloat32);
    auto yf = torch::zeros({B, H, S, D}, torch::kFloat32);
    for (int g = 0; g < Hkv; ++g) {
        auto Qg = qf.index(
            {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
        auto Kg = kf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto Vg = vf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
        if (use_mask) {
            auto m =
                mask.to(torch::kFloat32).index({Slice(), 0, Slice(), Slice()});
            sc = sc + m.unsqueeze(1);
        }
        if (causal) {
            auto j = torch::arange(kv, torch::kFloat32);
            auto pos = torch::arange(S, torch::kFloat32) + float(kv - S);
            auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
            sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
        }
        auto p = torch::softmax(sc, -1);
        yf.index_put_(
            {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
            torch::matmul(p, Vg));
    }
    const bool seq_major = seq_rank != 0;
    const bool seq_rank3 = seq_rank == 3;
    auto ref = yf.to(opt.dtype());
    auto q_i = q;
    auto k_i = k;
    auto v_i = v;
    std::vector<int> q_shape{B, H, S, D};
    std::vector<int> kv_shape{B, Hkv, kv, D};
    if (seq_major) {
        ref = ref.transpose(1, 2).contiguous();
        q_i = q.transpose(1, 2).contiguous();
        k_i = k.transpose(1, 2).contiguous();
        v_i = v.transpose(1, 2).contiguous();
        q_shape = {B, S, H, D};
        kv_shape = {B, kv, Hkv, D};
        if (seq_rank3) {
            // The rank-3 operand: the batch axis simply is not declared. The
            // bytes are untouched (the batch dim was 1), and the OUTPUT stays
            // rank-4 — that is the whole contract, so one of the cases below
            // hands the op a rank-3 output placeholder to prove it resizes.
            q_shape = {S, H, D};
            kv_shape = {kv, Hkv, D};
        }
    }

    auto Qi = std::make_shared<Tensor<T>>(q_shape);
    brt_fill(Qi, q_i);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<T>>(kv_shape);
    brt_fill(Ki, k_i);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<T>>(kv_shape);
    brt_fill(Vi, v_i);
    brt_upload(Vi, d);

    std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi};
    if (use_mask) {
        auto Mi = std::make_shared<Tensor<T>>(std::vector<int>{B, 1, S, kv});
        brt_fill(Mi, mask);
        brt_upload(Mi, d);
        ins.push_back(Mi);
    }
    // A rank-3 output placeholder with the same element count: without an
    // explicit shape comparison the op would leave it rank 3, and the tensor
    // the converter's fold hands over is declared rank-4 — the dims metadata a
    // downstream Reshape reads would then be wrong.
    auto out_shape = seq_rank3 ? std::vector<int>{S, H, D}
                               : brt_to_int_shape(ref);
    auto output = brt_make_out<T>(out_shape, d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION,
                          std::is_same_v<T, uint16_t>,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"causal", causal ? "1" : "0"},
                           {"mask_causal", mask_causal ? "1" : "0"},
                           {"seq_major", seq_major ? "1" : "0"}},
                          d);
    if (!op)
        return false;
    op->onExecute(ins, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    if (seq_rank3 && output->getShape().size() != 4) {
        LOG_ERROR("seq_major rank-3: Y stayed rank %d, expected rank 4",
                  static_cast<int>(output->getShape().size()));
        return false;
    }
    float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    return brt_close_to_torch(output, ref, rtol, rtol);
}

// Attention with `y_flat` (converter's fuse_attention_flat_output): the op
// publishes Y as the flat seq-major [B,S,H*D] (y_flat=1) or, batch 1, [S,H*D]
// (y_flat=2) instead of declaring rank 4, so the trailing Reshape that used to
// do it is gone. The bytes are unchanged (purely a metadata change on the same
// seq-major output), so the reference is the seq-major result reshaped flat.
// The output placeholder is handed over with the pre-flat shape to prove the op
// really resizes it (an element-count-equivalent view would otherwise hide a
// wrong shape).
template <typename T>
bool brt_attention_flat_case(int B, int H, int S, int D, int kv, int rep,
                             bool causal, int y_flat, int seq_rank = 4,
                             int seq_mask = 15) {
    Dev d;
    const int Hkv = H / rep;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<T>();
    auto q = torch::randn({B, H, S, D}, opt);
    auto k = torch::randn({B, Hkv, kv, D}, opt);
    auto v = torch::randn({B, Hkv, kv, D}, opt);

    auto qf = q.to(torch::kFloat32);
    auto kf = k.to(torch::kFloat32);
    auto vf = v.to(torch::kFloat32);
    auto yf = torch::zeros({B, H, S, D}, torch::kFloat32);
    for (int g = 0; g < Hkv; ++g) {
        auto Qg = qf.index(
            {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
        auto Kg = kf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto Vg = vf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
        if (causal) {
            auto j = torch::arange(kv, torch::kFloat32);
            auto pos = torch::arange(S, torch::kFloat32) + float(kv - S);
            auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
            sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
        }
        auto p = torch::softmax(sc, -1);
        yf.index_put_(
            {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
            torch::matmul(p, Vg));
    }
    const bool rank3 = seq_rank == 3;
    const bool q_sm = (seq_mask & 1) != 0;
    const bool k_sm = (seq_mask & 2) != 0;
    const bool v_sm = (seq_mask & 4) != 0;
    auto ref = yf.to(opt.dtype());
    if (seq_mask & 8) ref = ref.transpose(1, 2).contiguous();
    const std::vector<int64_t> flat_shape =
        y_flat == 2 ? std::vector<int64_t>{S, H * D}
                    : std::vector<int64_t>{B, S, H * D};
    ref = ref.reshape(flat_shape);

    auto q_i = q_sm ? q.transpose(1, 2).contiguous() : q;
    auto k_i = k_sm ? k.transpose(1, 2).contiguous() : k;
    auto v_i = v_sm ? v.transpose(1, 2).contiguous() : v;
    auto q_shape = q_sm ? std::vector<int>{B, S, H, D}
                        : std::vector<int>{B, H, S, D};
    auto kv_shape = [&](bool sm) {
        return sm ? std::vector<int>{B, kv, Hkv, D}
                  : std::vector<int>{B, Hkv, kv, D};
    };
    if (rank3) {
        q_shape = q_sm ? std::vector<int>{S, H, D}
                       : std::vector<int>{H, S, D};
        auto r3 = [&](bool sm) {
            return sm ? std::vector<int>{kv, Hkv, D}
                      : std::vector<int>{Hkv, kv, D};
        };
        auto Qi = std::make_shared<Tensor<T>>(q_shape);
        brt_fill(Qi, q_i);
        brt_upload(Qi, d);
        auto Ki = std::make_shared<Tensor<T>>(r3(k_sm));
        brt_fill(Ki, k_i);
        brt_upload(Ki, d);
        auto Vi = std::make_shared<Tensor<T>>(r3(v_sm));
        brt_fill(Vi, v_i);
        brt_upload(Vi, d);
        auto output =
            brt_make_out<T>(std::vector<int>{S, H, D}, d);
        auto op = brt_make_op(
            vkop::ops::OpType::ATTENTION, std::is_same_v<T, uint16_t>,
            {{"scale", std::to_string(scale)},
             {"num_heads", std::to_string(H)},
             {"num_kv_heads", std::to_string(Hkv)},
             {"causal", causal ? "1" : "0"},
             {"seq_major", std::to_string(seq_mask == 15 ? 1 : seq_mask)},
             {"y_flat", std::to_string(y_flat)},
             {"cuda_attn", "0"}},
            d);
        if (!op) return false;
        op->onExecute({Qi, Ki, Vi}, {output}, 0);
        brt_run_op(op.get(), d);
        output->copyToCPU(d.cmdpool);
        if (output->getShape() != brt_to_int_shape(ref)) {
            LOG_ERROR("y_flat=%d rank3: Y shape mismatch", y_flat);
            return false;
        }
        const float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
        return brt_close_to_torch(output, ref, rtol, rtol);
    }
    auto Qi = std::make_shared<Tensor<T>>(q_shape);
    brt_fill(Qi, q_i);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<T>>(kv_shape(k_sm));
    brt_fill(Ki, k_i);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<T>>(kv_shape(v_sm));
    brt_fill(Vi, v_i);
    brt_upload(Vi, d);
    // Pre-flat placeholder shape: the op must replace it with the flat one.
    auto output = brt_make_out<T>(
        seq_mask & 8 ? std::vector<int>{B, S, H, D}
                     : std::vector<int>{B, H, S, D},
        d);
    auto op = brt_make_op(
        vkop::ops::OpType::ATTENTION, std::is_same_v<T, uint16_t>,
        {{"scale", std::to_string(scale)},
         {"num_heads", std::to_string(H)},
         {"num_kv_heads", std::to_string(Hkv)},
         {"causal", causal ? "1" : "0"},
         {"seq_major", std::to_string(seq_mask == 15 ? 1 : seq_mask)},
         {"y_flat", std::to_string(y_flat)},
         {"cuda_attn", "0"}},
        d);
    if (!op)
        return false;
    op->onExecute({Qi, Ki, Vi}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    if (output->getShape() != brt_to_int_shape(ref)) {
        LOG_ERROR("y_flat=%d: Y shape mismatch", y_flat);
        return false;
    }
    const float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    if (!brt_close_to_torch(output, ref, rtol, rtol)) return false;
    // The first round published the shape; a repeat round with an unchanged
    // shape must report no host work (so a segment replay can hit), until a
    // shape-cache invalidation asks for a fresh publication.
    op->onExecute({Qi, Ki, Vi}, {output}, 0);
    brt_run_op(op.get(), d);
    if (op->did_host_work_last_round()) {
        LOG_ERROR("y_flat=%d: steady-state round reported host work", y_flat);
        return false;
    }
    op->invalidate_shape_cache();
    op->onExecute({Qi, Ki, Vi}, {output}, 0);
    brt_run_op(op.get(), d);
    if (!op->did_host_work_last_round()) {
        LOG_ERROR("y_flat=%d: invalidated round reported no host work", y_flat);
        return false;
    }
    op->onExecute({Qi, Ki, Vi}, {output}, 0);
    brt_run_op(op.get(), d);
    if (op->did_host_work_last_round()) {
        LOG_ERROR("y_flat=%d: round after invalidation stayed dirty", y_flat);
        return false;
    }
    output->copyToCPU(d.cmdpool);
    return brt_close_to_torch(output, ref, rtol, rtol);
}

// Attention with a KV cache: `past` holds positions [0, kv_past) as
// [1,2,Hkv,cap,D] (K and V stacked on dim 1), K/V hold the S fresh rows, and
// the op appends into `present` in the same dispatch. Ref: same softmax over
// the *concatenated* K/V, per round. Covers both cache layouts — `prealloc`
// false sizes each round's present to its logical kv_len (stride == kv_len),
// true preallocates both caches to the session max the way the driver's
// KVCache does (stride == max_kv), which is the layout a growing context
// actually runs under.
// =========================================================================

template <typename T>
bool brt_attention_cache_case(int H, int D, int S0, int S1, int rep,
                              bool use_mask, bool causal, bool prealloc,
                              bool inplace = false, bool mask_causal = false) {
    Dev d;
    const int Hkv = H / rep;
    const int kv_total = S0 + S1;
    const int max_kv = prealloc ? kv_total : 0;
    if (inplace && !prealloc) {
        return false; // one buffer only makes sense at max_kv preallocation
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;

    auto opt = brt_torch_opt<T>();
    auto kf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto vf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    const int rounds[2] = {S0, S1};
    // A mask big enough for every round, [1,1,S_max,kv_total].
    const int s_max = std::max(S0, S1);
    torch::Tensor mask_ = (use_mask && !mask_causal)
                              ? torch::randn({1, 1, s_max, kv_total}, opt)
                              : torch::Tensor();
    // The additive mask for one round. A causal mask has to be built per round:
    // its threshold is past + s, which grows with `past`, while the [0,S) x
    // [0,kv) window the round reads out of it pins the top-left corner in
    // place — so one prebuilt tensor cannot be causal-correct for both rounds.
    auto make_mask = [&](int past, int S, int kv) {
        if (!use_mask)
            return torch::Tensor();
        if (!mask_causal)
            return mask_.index({Slice(), Slice(), Slice(0, S), Slice(0, kv)})
                .contiguous();
        auto m = torch::full({1, 1, S, kv}, -65504.0f, opt);
        for (int i = 0; i < S; ++i) {
            m.index_put_({Slice(), Slice(), i, Slice(0, past + i + 1)}, 0.0f);
        }
        return m;
    };

    // Reference: softmax(Q @ K[:, :, :kv]ᵀ * scale + mask) @ V[:, :, :kv].
    auto reference = [&](const torch::Tensor &q, int past, int S,
                         const torch::Tensor &m) {
        const int kv = past + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
            if (use_mask)
                sc = sc + m.to(torch::kFloat32);
            if (causal) {
                auto j = torch::arange(kv, torch::kFloat32);
                auto pos = torch::arange(S, torch::kFloat32) + float(past);
                auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
                sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
            }
            auto p = torch::softmax(sc, -1);
            yf.index_put_(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
                torch::matmul(p, Vg));
        }
        return yf.to(opt.dtype());
    };

    auto shape_of = [](std::initializer_list<int> s) {
        return std::vector<int>(s);
    };
    // Cache tensors are reused round to round exactly as the driver does it:
    // this round's `present` becomes next round's `past`.
    auto alloc_cache = [&](const std::vector<int> &shape) {
        auto t = std::make_shared<Tensor<T>>(shape);
        if (prealloc) {
            const std::size_t elems =
                static_cast<std::size_t>(2) * Hkv * max_kv * D;
            t->preallocate_buffer(d.dev, elems);
            t->toGPU();
        } else {
            t->as_storage_buffer(d.dev);
            t->toGPU();
        }
        return t;
    };
    auto past = alloc_cache(shape_of({1, 2, Hkv, 0, D}));
    auto pres = alloc_cache(shape_of({1, 2, Hkv, 0, D}));
    // In-place: `present` is not a second allocation but a handle on the very
    // buffer `past` addresses, exactly as the driver's KVCache sets it up. The
    // op then finds cache_in and cache_out to be one buffer and skips the
    // history copy (the shader's `inplace`), so what this case pins is that the
    // history is still intact after a round that only appended — every round's
    // Y is scored against the full reference history, so a row written at the
    // wrong stride, or a history the append walked over, fails round 2.
    if (inplace) {
        pres->alias_gpu_buffer(*past);
    }

    const float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    for (int r = 0; r < 2; ++r) {
        const int S = rounds[r];
        const int past_len = (r == 0) ? 0 : S0;
        const int kv = past_len + S;

        auto q = torch::randn({1, H, S, D}, opt);
        auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype());
        auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype());

        auto Qi = std::make_shared<Tensor<T>>(shape_of({1, H, S, D}));
        brt_fill(Qi, q);
        brt_upload(Qi, d);
        auto Ki = std::make_shared<Tensor<T>>(shape_of({1, Hkv, S, D}));
        brt_fill(Ki, kn);
        brt_upload(Ki, d);
        auto Vi = std::make_shared<Tensor<T>>(shape_of({1, Hkv, S, D}));
        brt_fill(Vi, vn);
        brt_upload(Vi, d);

        std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi, past};
        auto m = make_mask(past_len, S, kv);
        if (use_mask) {
            auto Mi = std::make_shared<Tensor<T>>(shape_of({1, 1, S, kv}));
            brt_fill(Mi, m);
            brt_upload(Mi, d);
            ins.push_back(Mi);
        }

        auto ref = reference(q, past_len, S, m);
        auto Y = brt_make_out<T>(brt_to_int_shape(ref), d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION,
                              std::is_same_v<T, uint16_t>,
                              {{"scale", std::to_string(scale)},
                               {"num_heads", std::to_string(H)},
                               {"num_kv_heads", std::to_string(Hkv)},
                               {"causal", causal ? "1" : "0"},
                               {"mask_causal", mask_causal ? "1" : "0"},
                               {"has_cache", "1"}},
                              d);
        if (!op)
            return false;
        op->onExecute(ins, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        Y->copyToCPU(d.cmdpool);
        if (!brt_close_to_torch(Y, ref, rtol, rtol))
            return false;

        // present must hold the whole history: K then V on dim 1. Only
        // readable as a packed tensor when the stride is the logical kv_len.
        if (!prealloc) {
            auto want =
                torch::cat({kf.index({Slice(), Slice(), Slice(0, kv), Slice()}),
                            vf.index({Slice(), Slice(), Slice(0, kv), Slice()})},
                           /*dim=*/1)
                    .to(opt.dtype());
            pres->copyToCPU(d.cmdpool);
            if (!brt_close_to_torch(pres, want, rtol, rtol))
                return false;
        }

        if (inplace) {
            // One buffer, so there is no handle to exchange: the round boundary
            // is only the logical length moving forward. (`pres` keeps its
            // handle on it and is resized by the op each round.)
            past->resize(shape_of({1, 2, Hkv, kv, D}));
        } else {
            std::swap(past, pres);
            past->resize(shape_of({1, 2, Hkv, kv, D}));
        }
    }
    return true;
}

// Per-operand seq-major layout (shaders/common/seq_layout.comp): the
// `seq_major` attribute is a bitmask -- bit0 Q, bit1 K, bit2 V, bit3 Y -- so
// each operand can independently be [B,S,H,D] (bit set) or the native
// [B,H,S,D] (bit clear), and Y is stored in the layout its bit names (or the
// native rank-4 without a bit). This covers both the row kernel and the tiled
// kernel (which have separate addressing code) at a few masks, including the
// transformer mask 12 (Q/K native from RoPE, V seq-major from Reshape,
// Y seq-major for o_proj).
template <typename T>
bool brt_attention_perop_case(int B, int H, int S, int D, int kv, int rep,
                              int mask, bool causal, bool use_mask) {
    Dev d;
    const int Hkv = H / rep;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;

    auto opt = brt_torch_opt<T>();
    auto q = torch::randn({B, H, S, D}, opt);
    auto k = torch::randn({B, Hkv, kv, D}, opt);
    auto v = torch::randn({B, Hkv, kv, D}, opt);
    torch::Tensor bias;
    if (use_mask) {
        bias = torch::randn({B, 1, S, kv}, opt);
    }

    // Reference in fp32, native [B,H,S,D] order.
    auto qf = q.to(torch::kFloat32);
    auto kf = k.to(torch::kFloat32);
    auto vf = v.to(torch::kFloat32);
    auto yf = torch::zeros({B, H, S, D}, torch::kFloat32);
    for (int g = 0; g < Hkv; ++g) {
        auto Qg = qf.index(
            {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
        auto Kg = kf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto Vg = vf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
        if (use_mask) {
            auto m =
                bias.to(torch::kFloat32).index({Slice(), 0, Slice(), Slice()});
            sc = sc + m.unsqueeze(1);
        }
        if (causal) {
            auto j = torch::arange(kv, torch::kFloat32);
            auto pos = torch::arange(S, torch::kFloat32) + float(kv - S);
            auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
            sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
        }
        auto p = torch::softmax(sc, -1);
        yf.index_put_(
            {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
            torch::matmul(p, Vg));
    }
    const bool q_sm = (mask & 1) != 0;
    const bool k_sm = (mask & 2) != 0;
    const bool v_sm = (mask & 4) != 0;
    const bool y_sm = (mask & 8) != 0;
    auto ref = yf.to(opt.dtype());
    if (y_sm) ref = ref.transpose(1, 2).contiguous();
    auto qi = q_sm ? q.transpose(1, 2).contiguous() : q;
    auto ki = k_sm ? k.transpose(1, 2).contiguous() : k;
    auto vi = v_sm ? v.transpose(1, 2).contiguous() : v;
    std::vector<int> q_shape = q_sm ? std::vector<int>{B, S, H, D}
                                    : std::vector<int>{B, H, S, D};
    auto kv_shape = [&](bool sm) {
        return sm ? std::vector<int>{B, kv, Hkv, D}
                  : std::vector<int>{B, Hkv, kv, D};
    };

    auto Qi = std::make_shared<Tensor<T>>(q_shape);
    brt_fill(Qi, qi);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<T>>(kv_shape(k_sm));
    brt_fill(Ki, ki);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<T>>(kv_shape(v_sm));
    brt_fill(Vi, vi);
    brt_upload(Vi, d);
    std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi};
    if (use_mask) {
        auto Mi = std::make_shared<Tensor<T>>(std::vector<int>{B, 1, S, kv});
        brt_fill(Mi, bias);
        brt_upload(Mi, d);
        ins.push_back(Mi);
    }
    auto output = brt_make_out<T>(brt_to_int_shape(ref), d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION,
                          std::is_same_v<T, uint16_t>,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"causal", causal ? "1" : "0"},
                           {"seq_major", std::to_string(mask == 15 ? 1 : mask)}},
                          d);
    if (!op)
        return false;
    op->onExecute(ins, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    const float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    return brt_close_to_torch(output, ref, rtol, rtol);
}

// Same, for the KV-cache form: every operand layout can be mixed independently
// and copy_cache must read each fresh row at its own layout while `present`
// stays the native [1,2,Hkv,kv,D].
template <typename T>
bool brt_attention_perop_cache_case(int H, int D, int S0, int S1, int rep,
                                    int mask, bool causal) {
    Dev d;
    const int Hkv = H / rep;
    const int kv_total = S0 + S1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<T>();
    const bool q_sm = (mask & 1) != 0;
    const bool k_sm = (mask & 2) != 0;
    const bool v_sm = (mask & 4) != 0;
    const bool y_sm = (mask & 8) != 0;

    auto kf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto vf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    const int rounds[2] = {S0, S1};
    auto reference = [&](const torch::Tensor &q, int past, int S) {
        const int kv = past + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
            if (causal) {
                auto j = torch::arange(kv, torch::kFloat32);
                auto pos = torch::arange(S, torch::kFloat32) + float(past);
                auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
                sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
            }
            auto p = torch::softmax(sc, -1);
            yf.index_put_(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
                torch::matmul(p, Vg));
        }
        auto r = yf.to(opt.dtype());
        return y_sm ? r.transpose(1, 2).contiguous() : r;
    };
    auto past = std::make_shared<Tensor<T>>(std::vector<int>{1, 2, Hkv, 0, D});
    past->as_storage_buffer(d.dev);
    past->toGPU();
    auto pres = std::make_shared<Tensor<T>>(std::vector<int>{1, 2, Hkv, 0, D});
    pres->as_storage_buffer(d.dev);
    pres->toGPU();

    const float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    for (int r = 0; r < 2; ++r) {
        const int S = rounds[r];
        const int past_len = (r == 0) ? 0 : S0;
        const int kv = past_len + S;
        auto q = torch::randn({1, H, S, D}, opt);
        auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype());
        auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype());
        auto layout = [&](const torch::Tensor &t, bool sm) {
            return sm ? t.transpose(1, 2).contiguous() : t;
        };
        std::vector<int> q_shape = q_sm ? std::vector<int>{1, S, H, D}
                                        : std::vector<int>{1, H, S, D};
        auto k_shape = k_sm ? std::vector<int>{1, S, Hkv, D}
                            : std::vector<int>{1, Hkv, S, D};
        auto v_shape = v_sm ? std::vector<int>{1, S, Hkv, D}
                            : std::vector<int>{1, Hkv, S, D};
        auto Qi = std::make_shared<Tensor<T>>(q_shape);
        brt_fill(Qi, layout(q, q_sm));
        brt_upload(Qi, d);
        auto Ki = std::make_shared<Tensor<T>>(k_shape);
        brt_fill(Ki, layout(kn, k_sm));
        brt_upload(Ki, d);
        auto Vi = std::make_shared<Tensor<T>>(v_shape);
        brt_fill(Vi, layout(vn, v_sm));
        brt_upload(Vi, d);

        auto ref = reference(q, past_len, S);
        auto Y = brt_make_out<T>(brt_to_int_shape(ref), d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION,
                              std::is_same_v<T, uint16_t>,
                              {{"scale", std::to_string(scale)},
                               {"num_heads", std::to_string(H)},
                               {"num_kv_heads", std::to_string(Hkv)},
                               {"causal", causal ? "1" : "0"},
                               {"has_cache", "1"},
                               {"seq_major", std::to_string(mask == 15 ? 1 : mask)}},
                              d);
        if (!op)
            return false;
        op->onExecute({Qi, Ki, Vi, past}, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        Y->copyToCPU(d.cmdpool);
        if (!brt_close_to_torch(Y, ref, rtol, rtol))
            return false;
        // `present` must still hold the native [1,2,Hkv,kv,D] history.
        auto want =
            torch::cat({kf.index({Slice(), Slice(), Slice(0, kv), Slice()}),
                        vf.index({Slice(), Slice(), Slice(0, kv), Slice()})},
                       /*dim=*/1)
                .to(opt.dtype());
        pres->copyToCPU(d.cmdpool);
        if (!brt_close_to_torch(pres, want, rtol, rtol))
            return false;
        std::swap(past, pres);
        past->resize(std::vector<int>{1, 2, Hkv, kv, D});
    }
    return true;
}

// Tensor::alias_gpu_buffer — the one-buffer KV cache. `present` becomes a
// second handle on `past`'s preallocated buffer, so a round boundary is a
// logical resize instead of a device copy (or a handle swap). Two properties
// matter downstream: one allocation, so the attention op sees cache_in and
// cache_out as the same buffer and skips the history copy it would otherwise
// do onto itself; and the bytes written through either handle are the others',
// at the preallocated pitch. The pitch is the whole reason the source must be
// pre-allocated — a shape-sized buffer is too small for the next round.
TEST(BufferRankTest, TensorAliasGpuBuffer) {
    Dev d;
    const int Hkv = 2, D = 8, max_kv = 6;
    const std::vector<int> full{1, 2, Hkv, max_kv, D};
    const std::size_t n = static_cast<std::size_t>(1) * 2 * Hkv * max_kv * D;

    auto past = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev, n);
    EXPECT_TRUE(past->get_prealloc_keep());

    // A tensor with only a shape-sized buffer is not a valid source: the alias
    // writes at the source's pitch, which that buffer cannot hold.
    auto small = std::make_shared<Tensor<uint16_t>>(full);
    small->as_storage_buffer(d.dev);
    auto pres = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, 2, Hkv, 0, D});
    EXPECT_THROW(pres->alias_gpu_buffer(*small), std::runtime_error);

    // Past keeps its own handle; present now names the same buffer.
    auto past_buf = past->as_storage_buffer(d.dev);
    pres->alias_gpu_buffer(*past);
    EXPECT_TRUE(pres->get_prealloc_keep());
    EXPECT_EQ(past_buf, pres->as_storage_buffer(d.dev));
    EXPECT_EQ(past_buf, past->as_storage_buffer(d.dev));

    // A write through one handle is a read through the other — bit for bit.
    auto t = torch::randn({1, 2, Hkv, max_kv, D}, brt_torch_opt<uint16_t>());
    past->resize(full);
    brt_fill(past, t);
    past->copyToGPU(d.cmdpool);
    pres->resize(full);
    pres->copyToCPU(d.cmdpool);
    EXPECT_TRUE(brt_close_to_torch(pres, t, 0.0f, 0.0f));

    // …and the two logical lengths are independent, which is what lets the
    // driver resize `past` to kv_len while `present` still reports the row
    // count the op wrote.
    past->resize(std::vector<int>{1, 2, Hkv, 2, D});
    EXPECT_EQ(pres->num_elements(), static_cast<int>(n));
}

TEST(BufferRankTest, AttentionFp32AndFp16) {
    // MHA, self (kv==S), no mask, no causal.
    EXPECT_TRUE(brt_attention_case<float>(2, 4, 5, 64, 5, 1, false, false));
    EXPECT_TRUE(brt_attention_case<uint16_t>(2, 4, 5, 64, 5, 1, false, false));
    // GQA (rep=2,4) + causal.
    EXPECT_TRUE(brt_attention_case<float>(1, 8, 6, 128, 6, 2, true, false));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 8, 4, 64, 4, 4, true, false));
    // Decode-shaped: S=1, kv>1 (past), causal.
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 1, 128, 9, 1, true, false));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 1, 128, 9, 1, true, false));
    // Additive mask, and mask+causal together.
    EXPECT_TRUE(brt_attention_case<float>(2, 2, 5, 64, 5, 1, false, true));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 3, 64, 3, 2, true, true));
    // Prefill-shaped: a few rows against a longer kv.
    EXPECT_TRUE(brt_attention_case<float>(1, 16, 3, 64, 196, 1, false, false));
    // Production-shaped static ViT attention (visual.onnx): [1,16,196,64],
    // scale-only, bidirectional. This is the shape the converter's rewritten
    // fuse_into_attention matcher activates on; kv=196 < 256 also exercises
    // the reduction with lanes that never score a key.
    EXPECT_TRUE(brt_attention_case<float>(1, 16, 196, 64, 196, 1, false, false));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 16, 196, 64, 196, 1, false,
                                             false));
    // S at/past the 128-lane reduction step: once more than 128 lanes hold a
    // score, REDUCE_MAX/REDUCE_SUM read a slot another *warp* wrote, which is
    // the window that lost the race before the leading barrier was added
    // (symptom: one whole output row scaled to ~1e-31, ~1 row in 20).
    EXPECT_TRUE(brt_attention_case<float>(1, 16, 128, 64, 128, 1, false, false));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 16, 257, 64, 257, 1, false,
                                             false));
    // Tiled / online-softmax sweep: kv past one TILE_KV (256), including a
    // partial trailing tile (300 = 256 + 44) and the long-context 4096 case,
    // plus the decoder signature (S=1, GQA rep=2, D=128) with a large kv.
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 3, 64, 300, 1, false, false));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 3, 64, 300, 2, false, false));
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 5, 64, 512, 1, true, false));
    EXPECT_TRUE(brt_attention_case<float>(1, 2, 1, 128, 1000, 2, true, false));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 2, 1, 128, 4096, 2, true,
                                             false));
    EXPECT_TRUE(brt_attention_case<float>(1, 2, 1, 128, 4096, 2, false, true));
    // Wide row and multi-tile kv at the same time.
    EXPECT_TRUE(brt_attention_case<float>(1, 8, 200, 64, 700, 1, false, false));

    // The causal mask a *graph* carries (causal=0, mask_causal=1), at S past
    // one TILE_KV so the kernel's diagonal bounding of the KV sweep actually
    // fires — rows 0..255 stop at t=256 against rows 256..511 reaching 512.
    // This is the only coverage of that bound; if it stopped a tile early the
    // masked tail would still be exact, so only a case where a real j is
    // wrongly skipped fails here (that row's output collapses toward V[0]).
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 512, 64, 512, 1, false, true,
                                          true));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 512, 64, 512, 1, false, true,
                                             true));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 8, 512, 128, 512, 2, false, true,
                                             true));
    // Same, with a history: past=212 puts the diagonal of the first 44 rows
    // back in tile 0 and the rest in tile 1, so both bounds are live at once.
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 300, 64, 512, 1, false, true,
                                          true));

    // KV-cache form (has_cache): K/V hold only the fresh rows, the history
    // comes from the cache, and the same dispatch appends to `present`.
    EXPECT_TRUE(brt_attention_cache_case<float>(4, 64, 5, 3, 1, false, false, false));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(4, 64, 5, 3, 1, false, false, false));
    EXPECT_TRUE(brt_attention_cache_case<float>(4, 64, 5, 3, 1, true, false, false));
    // GQA + causal + a decode-shaped second round (S=1, kv grows by one).
    EXPECT_TRUE(brt_attention_cache_case<float>(8, 128, 6, 1, 2, false, true, false));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(8, 128, 6, 1, 2, false, true, false));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(4, 64, 5, 1, 1, true, true, false));
    // Same sequence with the caches preallocated to the session max (the
    // driver's KVCache layout): the row stride is then max_kv, not the logical
    // kv_len, which is what makes the append O(S) instead of a move.
    EXPECT_TRUE(brt_attention_cache_case<float>(4, 64, 5, 3, 1, false, false, true));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(8, 128, 6, 1, 2, true, true, true));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(4, 64, 5, 1, 1, true, true, true));
    // Multi-tile kv: 300 positions over three rounds.
    EXPECT_TRUE(brt_attention_cache_case<float>(4, 64, 256, 44, 1, false, false, false));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(4, 64, 256, 44, 1, false, false, true));

    // A causal mask on the cache form. Round 0 is a 300-row prefill, so its
    // sweep is bounded per row (past=0, diagonal inside tile 0 for 44 of
    // them); round 1 is one decode row against past=300, whose diagonal is
    // past the last full tile, so it must read the *whole* history — t_end
    // rounding up to 512 here is not a skip, and a bound that clipped it to
    // the diagonal would drop every unmasked position from tile 1 onward.
    EXPECT_TRUE(brt_attention_cache_case<float>(4, 64, 300, 1, 1, true, false, false, false, true));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(4, 64, 300, 1, 1, true, false, true, false, true));
    EXPECT_TRUE(brt_attention_cache_case<float>(8, 128, 300, 1, 2, true, false, true, true, true));

    // In-place: past and present are one preallocated buffer (the driver's
    // KVCache), so the append must leave the history exactly where the next
    // round reads it — no copy, no exchange.
    EXPECT_TRUE(brt_attention_cache_case<float>(4, 64, 5, 3, 1, false, false, true, true));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(8, 128, 6, 1, 2, true, true, true, true));
    EXPECT_TRUE(brt_attention_cache_case<float>(4, 64, 256, 44, 1, false, false, true, true));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(4, 64, 1, 1, 1, false, true, true, true));
}

// Split-KV decode (attention.comp -DKV_SPLIT, AttentionBuffer::split_route):
// a decode round over a long history is cut into KV slices, one workgroup per
// (row, slice), merged by a second dispatch. Shapes are the Qwen3-VL decoder's
// (16 heads, GQA 2, D=128) with a multi-tile history, so the round runs with
// many slices -- 16 rows against a 512-workgroup target and 4001 positions
// gives 16 slices of one tile. Covers the in-place cache (fresh-rows-only
// copy), the two-buffer cache (full history copy) and the additive mask, and
// a history that is not a whole number of tiles.
TEST(BufferRankTest, AttentionSplitKvDecode) {
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(16, 128, 4000, 1, 2, false,
                                                   true, true, true));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(16, 128, 4000, 1, 2, false,
                                                   true, true, false));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(16, 128, 1700, 1, 2, true,
                                                   true, true, true));
    // Two decode-shaped rounds: the second one's slices start from the
    // history the first one appended in place.
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(16, 128, 1, 1, 2, false,
                                                   true, true, true));
    // More slices than rows can use at the target (4 rows -> up to 64
    // slices; 600 positions -> 3 tiles caps it at 3).
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(4, 64, 600, 1, 1, false,
                                                   true, true, true));
}

// The CUDA decode route (core/CudaBridge's vkop_attn_decode_f16) replaces the
// Vulkan row kernel for the shape decode actually runs: S=1, a preallocated
// in-place fp16 cache, GQA rep 2, head_dim 128. Two things need pinning that
// the cache-form cases above do not give:
//
//  1. TIGHT numerics. Those cases allow 3% relative, which is wide enough to
//     hide a wrong softmax BASE. That was a real bug: the kernel runs softmax in
//     base 2 (ex2 is the hardware instruction) while the scale and mask it is
//     handed are in natural units like the Vulkan kernel's exp(s-m), so the
//     weights were computed at temperature 1/ln2. It showed up as 3.5e-3
//     absolute against a 3e-5 baseline -- indistinguishable from a data race.
//  2. The ROUTE. A silent fall back to the Vulkan kernel would leave every
//     number below correct while testing nothing, so the test asserts the op
//     reports cuda_decode.
TEST(BufferRankTest, AttentionCudaDecodeRoute) {
    Dev d;
    using vkop::cuda::attn_decode_eligible;
    if (!attn_decode_eligible(d.dev.get(), 16, 8, 1024, 128)) {
        GTEST_SKIP() << "no VK_NV_cuda_kernel_launch on this device, or the "
                        "embedded kernel is not built";
    }
    const int H = 16, Hkv = 8, D = 128, rep = H / Hkv;
    const int S0 = 1024, max_kv = 4096;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<uint16_t>();

    // History in fp32 for the reference, rounded to fp16 for the cache (the
    // cache is what the kernel reads, so the reference must read the same).
    auto hist = torch::randn({2, Hkv, S0, D}, torch::kFloat32);
    auto kh = hist.index({0}).unsqueeze(0).contiguous().to(opt.dtype());
    auto vh = hist.index({1}).unsqueeze(0).contiguous().to(opt.dtype());

    auto past = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev,
                             static_cast<std::size_t>(2) * Hkv * max_kv * D);
    past->resize(std::vector<int>{1, 2, Hkv, max_kv, D});
    // Fill at the CACHE's shape, not the history's. The cache is
    // [1,2,Hkv,max_kv,D] with the head pitch equal to max_kv, so a flat upload
    // of [2,Hkv,S0,D] would put head hk's rows at hk*S0 instead of hk*max_kv --
    // every head past the first would be read at the wrong offset, which is
    // precisely the mistake the kernel-side `hpitch` contract exists to avoid.
    {
        auto full = torch::zeros({1, 2, Hkv, max_kv, D}, opt.dtype());
        full.index_put_({Slice(), Slice(), Slice(), Slice(0, S0)},
                        hist.to(opt.dtype()));
        brt_fill(past, full);
    }
    past->copyToGPU(d.cmdpool);
    past->resize(std::vector<int>{1, 2, Hkv, S0, D});
    // present IS past: one allocation, the driver's KVCache layout, and the
    // only form the CUDA route accepts (pc.inplace).
    auto pres = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    // One decode round: q, this round's fresh K/V row, and a zero mask.
    auto qf = torch::randn({1, H, 1, D}, torch::kFloat32);
    auto q = qf.to(opt.dtype());
    auto knf = torch::randn({1, Hkv, 1, D}, torch::kFloat32);
    auto vnf = torch::randn({1, Hkv, 1, D}, torch::kFloat32);
    auto kn = knf.to(opt.dtype());
    auto vn = vnf.to(opt.dtype());
    auto m = torch::zeros({1, 1, 1, S0 + 1}, opt);

    // Reference over the full history INCLUDING the fresh row, in fp32:
    // softmax(q @ [hist;fresh]^T * scale) @ [hist;fresh].
    auto kfull = torch::cat({kh.to(torch::kFloat32),
                             knf.to(opt.dtype()).to(torch::kFloat32)}, 2);
    auto vfull = torch::cat({vh.to(torch::kFloat32),
                             vnf.to(opt.dtype()).to(torch::kFloat32)}, 2);
    auto ref = torch::zeros({1, H, 1, D}, torch::kFloat32);
    for (int hk = 0; hk < Hkv; ++hk) {
        auto Qg = qf.index({Slice(), Slice(hk * rep, (hk + 1) * rep)});
        auto Kg = kfull.index({Slice(), hk}).unsqueeze(1);
        auto Vg = vfull.index({Slice(), hk}).unsqueeze(1);
        auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
        auto p = torch::softmax(sc, -1);
        ref.index_put_({Slice(), Slice(hk * rep, (hk + 1) * rep)},
                       torch::matmul(p, Vg));
    }

    auto Qi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, 1, D});
    brt_fill(Qi, q);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, 1, D});
    brt_fill(Ki, kn);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, 1, D});
    brt_fill(Vi, vn);
    brt_upload(Vi, d);
    auto Mi = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 1, 1, S0 + 1});
    brt_fill(Mi, m);
    brt_upload(Mi, d);

    auto Y = brt_make_out<uint16_t>({1, H, 1, D}, d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION, /*fp16=*/true,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"has_cache", "1"}},
                          d);
    ASSERT_TRUE(op != nullptr);
    op->onExecute({Qi, Ki, Vi, past, Mi}, {Y, pres}, 0);
    brt_run_op(op.get(), d);
    // This is the assertion that makes the numerics mean something: the Vulkan
    // kernel is correct too, so a fall back would pass every value check below.
    EXPECT_EQ(op->route_tag(), "cuda_decode")
        << "the decode round did not take the CUDA route (got "
        << op->route_tag() << "), so the numerics below prove nothing";

    Y->copyToCPU(d.cmdpool);
    auto y = torch::from_blob(Y->data().data(), {1, H, 1, D}, torch::kFloat16)
                 .clone()
                 .to(torch::kFloat32);
    // Absolute tolerance, not relative: the failure mode was a few 1e-3 on
    // O(1) values, which 3% relative would wave through. It has to be this
    // tight for another reason too -- with 1024 history rows, dropping ONE row
    // from the average moves Y by only ~1e-3, so a loose bound would let a
    // missing or misplaced row pass.
    const float worst = (y - ref).abs().max().item<float>();
    EXPECT_LT(worst, 5e-4f) << "max |cuda - ref| = " << worst;
    // ...and the fresh row really landed at slot S0 of the cache.
    //
    // Read the cache at its FULL preallocated shape. The row pitch is max_kv,
    // not the live length, so a view resized to S0+1 would walk a different
    // stride and land on the wrong rows for every head but the first -- the
    // same mistake this test exists to catch on the kernel side.
    auto view = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    view->alias_gpu_buffer(*past);
    view->resize(std::vector<int>{1, 2, Hkv, max_kv, D});
    view->copyToCPU(d.cmdpool);
    auto cache = torch::from_blob(view->data().data(), {1, 2, Hkv, max_kv, D},
                                  torch::kFloat16)
                     .clone()
                     .to(torch::kFloat32);
    // Compare against the fp16-rounded inputs: the append copies bytes, so it
    // must match the half exactly, not the fp32 value it was rounded from.
    EXPECT_TRUE(torch::equal(cache.index({0, 0, Slice(), S0}),
                             kn.index({0, Slice(), 0}).to(torch::kFloat32)))
        << "appended K row is not at slot " << S0;
    EXPECT_TRUE(torch::equal(cache.index({0, 1, Slice(), S0}),
                             vn.index({0, Slice(), 0}).to(torch::kFloat32)))
        << "appended V row is not at slot " << S0;
}

// ---- NVFP4 KV cache (attention.comp CACHE_NVFP4) ----------------------------
// The op stores each K/V head-row of D values as D/2 bytes of E2M1 nibbles
// followed by D/16 E4M3 block scales (one per 16 values), and the cache tensor
// is a 4-bit [1,2,Hkv,cap,9*D/8] slot array. This CPU model is the reference
// for both the bytes the encoder writes and the values the readers decode:
// block scale = e4m3(amax / (6 * g)), q = e2m1(x / (e4m3_dec(scale) * g)).
namespace brt_nv {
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
    uint32_t code;
    if (a >= 0.015625f) {
        uint32_t bits;
        std::memcpy(&bits, &a, 4);
        int e32 = int((bits >> 23u) & 0xFFu) - 127;
        float p2 = std::ldexp(1.0f, e32);
        float frac = a / p2 - 1.0f;
        int m_i = int(std::nearbyint(frac * 8.0f));
        if (m_i >= 8) { m_i = 0; e32 += 1; }
        int e_code = e32 + 7;
        code = (e_code > 15) ? 0x7Eu : ((uint32_t(e_code) << 3u) | uint32_t(m_i));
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
// Mirrors attention.comp's e2m1_enc: boundaries scaled by s, not x / s.
uint32_t e2m1_enc(float x, float s) {
    uint32_t sign = std::signbit(x) ? 8u : 0u;
    float a = std::fabs(x);
    uint32_t m = a <= .25f * s ? 0 : a < .75f * s ? 1 : a <= 1.25f * s ? 2
               : a < 1.75f * s ? 3 : a <= 2.5f * s ? 4 : a < 3.5f * s ? 5
               : a <= 5.f * s ? 6 : 7;
    return sign | m;
}
// One head-row of D (fp16-representable) values -> its 9*D/16 bytes, and the
// values those bytes decode to.
void quant_row(const float *x, int D, float g, uint8_t *bytes, float *deq) {
    for (int b = 0; b < D / 16; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[b * 16 + i]));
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
// What the GPU's readers see for those bytes (decode only).
void dequant_row(const uint8_t *bytes, int D, float g, float *out) {
    for (int d = 0; d < D; ++d) {
        uint32_t q = (bytes[d / 2] >> ((d & 1) * 4)) & 0xFu;
        out[d] = e2m1_dec(q) * e4m3_dec(bytes[D / 2 + d / 16]) * g;
    }
}
} // namespace brt_nv

// Two rounds of the cache form over an NVFP4 (or, `fp8`, E4M3) cache, fp16
// activations.
// Round r's history (rows < past) is read back from the bytes round r-1
// appended, so the reference scores it against the CPU-quantized history and
// against the fresh fp16 rows for the rows of this round. `inplace` runs the
// driver's layout (one preallocated buffer for past and present); otherwise
// each round's present is sized to its kv_len and its bytes are checked
// against the CPU encoder too. `route1`, when set, is the route_tag()
// round 1 must have taken (the tiled "flash" kernel for a tall round over a
// quantized history, "row" / "split_kv" otherwise).
bool brt_attention_nvfp4_case(int H, int D, int S0, int S1, int rep,
                              bool causal, bool inplace, float g = 0.1f,
                              bool fp8 = false,
                              const char *route1 = nullptr) {
    using T = uint16_t;
    using torch::indexing::Slice;
    Dev d;
    const int Hkv = H / rep;
    const int W = fp8 ? D : D * 9 / 8; // container slots per head-row
    const int RB = fp8 ? D : D * 9 / 16; // bytes per head-row
    const char *fmt = fp8 ? "fp8" : "nvfp4";
    const int kv_total = S0 + S1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto opt = brt_torch_opt<T>();
    // K/V at fp16 precision (the encoder quantizes the fp16 rows it reads),
    // with a few large channels so blocks see a real dynamic range.
    auto kf = (torch::randn({1, Hkv, kv_total, D}) *
               (1 + 8 * (torch::rand({1, 1, 1, D}) > 0.9).to(torch::kFloat32)))
                  .to(torch::kFloat16).to(torch::kFloat32);
    auto vf = torch::randn({1, Hkv, kv_total, D})
                  .to(torch::kFloat16).to(torch::kFloat32);
    // CPU-quantized history: kq/vq values, and the bytes per [c][h][row].
    auto kq = torch::zeros_like(kf), vq = torch::zeros_like(vf);
    std::vector<uint8_t> want_bytes(size_t(2) * Hkv * kv_total * RB);
    for (int c = 0; c < 2; ++c) {
        auto src = (c == 0 ? kf : vf).contiguous();
        auto dst = (c == 0 ? kq : vq);
        for (int h = 0; h < Hkv; ++h) {
            for (int j = 0; j < kv_total; ++j) {
                std::vector<float> row(D), deq(D);
                for (int i = 0; i < D; ++i)
                    row[i] = src.index({0, h, j, i}).item<float>();
                uint8_t *b = &want_bytes[((size_t(c) * Hkv + h) * kv_total + j) *
                                         RB];
                if (fp8) {
                    for (int i = 0; i < D; ++i) {
                        b[i] = uint8_t(brt_nv::e4m3_enc(row[i] / g));
                        deq[i] = brt_nv::e4m3_dec(b[i]) * g;
                    }
                } else {
                    brt_nv::quant_row(row.data(), D, g, b, deq.data());
                }
                dst.index_put_({0, h, j},
                               torch::from_blob(deq.data(), {D}).clone());
            }
        }
    }

    auto make_cache = [&](int rows, bool pre) {
        auto t = std::make_shared<Tensor<int8_t>>(std::vector<int>{1, 2, Hkv, 0, W});
        if (!fp8) t->set_elem_kind(vkop::core::ElemKind::kFloat4E2M1);
        t->resize(std::vector<int>{1, 2, Hkv, rows, W});
        if (pre) {
            t->preallocate_buffer(d.dev, size_t(2) * Hkv * kv_total * RB);
        } else {
            t->as_storage_buffer(d.dev);
        }
        t->toGPU();
        return t;
    };
    auto past = make_cache(0, inplace);
    auto pres = make_cache(0, inplace);
    if (inplace) pres->alias_gpu_buffer(*past);

    for (int r = 0; r < 2; ++r) {
        const int S = r == 0 ? S0 : S1;
        const int past_len = r == 0 ? 0 : S0;
        const int kv = past_len + S;
        auto q = torch::randn({1, H, S, D}, opt);
        auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv)}).contiguous();
        auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv)}).contiguous();
        auto Qi = std::make_shared<Tensor<T>>(std::vector<int>{1, H, S, D});
        brt_fill(Qi, q);
        brt_upload(Qi, d);
        auto Ki = std::make_shared<Tensor<T>>(std::vector<int>{1, Hkv, S, D});
        brt_fill(Ki, kn.to(opt.dtype()));
        brt_upload(Ki, d);
        auto Vi = std::make_shared<Tensor<T>>(std::vector<int>{1, Hkv, S, D});
        brt_fill(Vi, vn.to(opt.dtype()));
        brt_upload(Vi, d);

        // Reference over [quantized history | fresh fp16 rows]. Both the
        // Vulkan kernels and the CUDA decode kernel read fresh rows raw as
        // fp16 for this round's attention and encode them only when appending
        // to the cache, so the reference is the same on every route.
        auto Ke = torch::cat(
            {kq.index({Slice(), Slice(), Slice(0, past_len)}), kn}, 2);
        auto Ve = torch::cat(
            {vq.index({Slice(), Slice(), Slice(0, past_len)}), vn}, 2);
        auto qf = q.to(torch::kFloat32);
        auto ref = torch::zeros({1, H, S, D});
        for (int gk = 0; gk < Hkv; ++gk) {
            auto Qg = qf.index({Slice(), Slice(gk * rep, (gk + 1) * rep)});
            auto sc = torch::matmul(Qg, Ke.index({Slice(), gk}).unsqueeze(1)
                                            .transpose(-1, -2)) * scale;
            if (causal) {
                auto j = torch::arange(kv, torch::kFloat32);
                auto pos = torch::arange(S, torch::kFloat32) + float(past_len);
                auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
                sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
            }
            ref.index_put_({Slice(), Slice(gk * rep, (gk + 1) * rep)},
                           torch::matmul(torch::softmax(sc, -1),
                                         Ve.index({Slice(), gk}).unsqueeze(1)));
        }

        auto Y = brt_make_out<T>({1, H, S, D}, d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, true,
                              {{"scale", std::to_string(scale)},
                               {"num_heads", std::to_string(H)},
                               {"num_kv_heads", std::to_string(Hkv)},
                               {"causal", causal ? "1" : "0"},
                               {"has_cache", "1"},
                               {"cache_scale", std::to_string(g)}},
                              d);
        if (!op) return false;
        op->onExecute({Qi, Ki, Vi, past}, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        Y->copyToCPU(d.cmdpool);
        if (!brt_close_to_torch(Y, ref.to(opt.dtype()), 0.03f, 0.03f)) {
            LOG_ERROR("%s Y mismatch, round %d (H=%d D=%d S=%d kv=%d, %s)",
                      fmt, r, H, D, S, kv, op->route_tag().c_str());
            return false;
        }
        if (r == 1 && route1 && op->route_tag() != route1) {
            LOG_ERROR("%s round 1 took route %s, expected %s", fmt,
                      op->route_tag().c_str(), route1);
            return false;
        }
        if (pres->getShape() != std::vector<int>{1, 2, Hkv, kv, W}) {
            LOG_ERROR("%s present shape is not [1,2,Hkv,kv,W]", fmt);
            return false;
        }
        if (!inplace) {
            // Pitch == kv here, so the bytes read back are [c][h][row][9D/16].
            pres->copyToCPU(d.cmdpool);
            size_t bad = 0, n = 0;
            for (int c = 0; c < 2; ++c)
                for (int h = 0; h < Hkv; ++h)
                    for (int j = 0; j < kv; ++j) {
                        const uint8_t *got = reinterpret_cast<const uint8_t *>(
                            pres->data().data()) +
                            ((size_t(c) * Hkv + h) * kv + j) * RB;
                        const uint8_t *exp = &want_bytes[
                            ((size_t(c) * Hkv + h) * kv_total + j) * RB];
                        n += RB;
                        for (int i = 0; i < RB; ++i) bad += got[i] != exp[i];
                    }
            if (bad != 0) {
                LOG_ERROR("%s cache bytes: %zu of %zu differ from the CPU "
                          "encoder", fmt, bad, n);
                return false;
            }
            std::swap(past, pres);
        }
        past->resize(std::vector<int>{1, 2, Hkv, kv, W});
    }
    return true;
}

// The NVFP4 cache form: encoder bytes, prefill + decode rounds, GQA, causal,
// multi-tile history, head_dim 64 and 128, and the driver's in-place layout.
// The long-history decode is the split-KV route (same shader, -DKV_SPLIT).
TEST(BufferRankTest, AttentionNvfp4Cache) {
    EXPECT_TRUE(brt_attention_nvfp4_case(4, 64, 5, 3, 1, false, false));
    EXPECT_TRUE(brt_attention_nvfp4_case(8, 128, 6, 1, 2, true, false));
    EXPECT_TRUE(brt_attention_nvfp4_case(4, 64, 256, 44, 1, true, false));
    EXPECT_TRUE(brt_attention_nvfp4_case(8, 128, 6, 1, 2, true, true));
    EXPECT_TRUE(brt_attention_nvfp4_case(4, 128, 300, 1, 2, true, true));
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 128, 4000, 1, 2, true, true));
}

// Chunked prefill over a quantized history on the tiled kernel
// (attention_flash.comp kvq_word decodes the staged rows, its cache
// workgroups run the same encoders). Round 1 is 128 rows x 16 heads, well
// above the flash thresholds; round 0 writes the history the same way.
// The fp8 cases' scale (0.004) puts many values in the E4M3 top binade
// (256..448 after the scale) and saturates the outlier channels, so the
// encoder's last exponent is exercised end to end.
TEST(BufferRankTest, AttentionQuantCacheFlash) {
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 128, 300, 128, 2, true, false,
                                         0.1f, false, "flash"));
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 64, 200, 100, 1, true, true,
                                         0.1f, false, "flash"));
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 128, 300, 128, 2, true, false,
                                         0.004f, true, "flash"));
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 64, 200, 100, 1, true, true,
                                         0.004f, true, "flash"));
}

// head_dim 256, the wide envelope (-DATTN_HD_MAX=256): the output tile and V
// stage are compile-time sized, so a 256-wide head takes a different module
// than the <=128 cases above. Qwen3.5-27B is this shape (D=256, GQA 4 kv
// heads, NVFP4 cache), and the failure mode if the envelope is wrong is not a
// crash but a silently truncated D: the 128 build's c2 loop stops after word
// 63 and the second half of every output row stays zero. So this is compared
// against the CPU-quantized reference exactly like the narrow cases.
TEST(BufferRankTest, AttentionFlashHeadDim256) {
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 256, 300, 128, 4, true, false,
                                         0.1f, false, "flash"));
    EXPECT_TRUE(brt_attention_nvfp4_case(8, 256, 200, 100, 1, true, true, 0.1f,
                                         false, "flash"));
}

// The fp8 cache form on the row / split-KV kernels (decode rounds), and the
// CUDA decode kernel's fp8 entry when the device has VK_NV_cuda_kernel_launch:
// a decode round over an in-place E4M3 cache takes `cuda_decode_fp8`.
TEST(BufferRankTest, AttentionFp8Cache) {
    EXPECT_TRUE(brt_attention_nvfp4_case(8, 128, 6, 1, 2, true, false, 0.004f,
                                         true));
    Dev d;
    const char *cuda_route = nullptr;
    if (vkop::cuda::attn_decode_fp8_available(d.dev.get()) &&
        vkop::cuda::attn_decode_eligible(d.dev.get(), 4, 2, 301, 128)) {
        cuda_route = "cuda_decode_fp8";
    }
    EXPECT_TRUE(brt_attention_nvfp4_case(4, 128, 300, 1, 2, true, true, 0.004f,
                                         true, cuda_route));
    // The same decode shape for a wider GQA group (Hq = 16, Hkv = 8): the
    // kernel's ATTN_REP=2 build serves it, and its split-KV combine path runs
    // because L = 301 fills fewer than two workgroups per SM.
    const char *cuda_route16 = nullptr;
    if (vkop::cuda::attn_decode_fp8_available(d.dev.get()) &&
        vkop::cuda::attn_decode_eligible(d.dev.get(), 16, 8, 301, 128)) {
        cuda_route16 = "cuda_decode_fp8";
    }
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 128, 300, 1, 2, true, true,
                                         0.004f, true, cuda_route16));
    // A causal multi-round prefill+decode at Hq = 8, Hkv = 4 with a larger
    // history so the decode round's tile walk crosses the split boundary.
    const char *cuda_route8 = nullptr;
    if (vkop::cuda::attn_decode_fp8_available(d.dev.get()) &&
        vkop::cuda::attn_decode_eligible(d.dev.get(), 8, 4, 1025, 128)) {
        cuda_route8 = "cuda_decode_fp8";
    }
    EXPECT_TRUE(brt_attention_nvfp4_case(8, 128, 1024, 1, 2, true, true,
                                         0.004f, true, cuda_route8));
    // Multi-row (S > 1) rounds over an in-place E4M3 cache now share the CUDA
    // flash route with decode: the CUDA MODE 1 entry matches the Vulkan
    // contract (history decoded * cache_scale in-kernel, fresh rows raw fp16
    // for this round and encoded only when appended), so both a prefill and a
    // chunked prefill take cuda_flash_fp8 when the device has the entries.
    const char *cuda_flash_route = nullptr;
    if (vkop::cuda::attn_decode_fp8_available(d.dev.get()) &&
        vkop::cuda::attn_flash_available(d.dev.get()) &&
        vkop::cuda::attn_decode_eligible(d.dev.get(), 16, 8, 428, 128)) {
        cuda_flash_route = "cuda_flash_fp8";
    }
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 128, 300, 128, 2, true, true,
                                         0.004f, true, cuda_flash_route));
    EXPECT_TRUE(brt_attention_nvfp4_case(16, 128, 300, 128, 2, false, true,
                                         0.01f, true, cuda_flash_route));
}

// The NVFP4 cache's format contract: head_dim a multiple of 64 and a positive
// per-tensor scale are refused, not served wrong.
TEST(BufferRankTest, AttentionNvfp4CacheRejects) {
    Dev d;
    auto run = [&](int D, const std::string &g) {
        auto Qi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, 2, 1, D});
        auto Ki = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, 2, 1, D});
        auto Vi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, 2, 1, D});
        for (auto *t : {&Qi, &Ki, &Vi}) {
            brt_fill(*t, torch::randn({1, 2, 1, D}, brt_torch_opt<uint16_t>()));
            brt_upload(*t, d);
        }
        auto mk = [&] {
            auto t = std::make_shared<Tensor<int8_t>>(std::vector<int>{1, 2, 2, 0, D * 9 / 8});
            t->set_elem_kind(vkop::core::ElemKind::kFloat4E2M1);
            t->resize(std::vector<int>{1, 2, 2, 0, D * 9 / 8});
            t->as_storage_buffer(d.dev);
            t->toGPU();
            return t;
        };
        auto past = mk(), pres = mk();
        auto Y = brt_make_out<uint16_t>({1, 2, 1, D}, d);
        std::unordered_map<std::string, std::string> a{
            {"scale", "0.125"}, {"num_heads", "2"}, {"num_kv_heads", "2"},
            {"has_cache", "1"}};
        if (!g.empty()) a["cache_scale"] = g;
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, true, a, d);
        op->onExecute({Qi, Ki, Vi, past}, {Y, pres}, 0);
    };
    EXPECT_THROW(run(32, "0.1"), std::runtime_error); // D % 64 != 0
    EXPECT_THROW(run(64, ""), std::runtime_error);    // no cache_scale
    EXPECT_NO_THROW(run(64, "0.1"));
}

// The same kernel with `seq_major`: Q/K/V/Y are [B,S,H,D]. Every case above
// gets its seq-major twin here — the addressing is a different arithmetic path
// entirely (row base and kv step both change), so it needs its own coverage,
// not just the one shape the converter happens to emit. The GQA cases matter
// most: `kv_step` becomes Hkv*D, so a wrong step walks off into the next
// position's head rather than the next head of the same position.
//
// The last group repeats the whole thing at rank 3, the form the ViT vision
// tower actually produces: its Split drops the batch axis and the op reads the
// tensor *before* the head-reorder Transpose, so Q/K/V are [S,H,D] while Y is
// still the rank-4 [1,S,H,D] the dropped undo Transpose used to write.
TEST(BufferRankTest, AttentionSeqMajor) {
    // MHA self-attention, the plain case.
    EXPECT_TRUE(brt_attention_case<float>(2, 4, 5, 64, 5, 1, false, false, false,
                                          4));
    EXPECT_TRUE(brt_attention_case<uint16_t>(2, 4, 5, 64, 5, 1, false, false,
                                             false, 4));
    // GQA (rep=2,4) — kv_step != D — with and without causal.
    EXPECT_TRUE(brt_attention_case<float>(1, 8, 6, 128, 6, 2, true, false, false,
                                          4));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 8, 4, 64, 4, 4, false, false,
                                             false, 4));
    // Decode-shaped (S=1, past).
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 1, 128, 9, 1, true, false, false,
                                          4));
    // An additive mask: its [B,1,S,kv] index is layout-independent, so this
    // pins that seq_major does not leak into the mask addressing.
    EXPECT_TRUE(brt_attention_case<float>(2, 2, 5, 64, 5, 1, false, true, false,
                                          4));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 3, 64, 3, 2, true, true, true,
                                             4));
    // Multi-tile kv, so the tile walk is exercised too.
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 3, 64, 300, 1, false, false,
                                          false, 4));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 3, 64, 300, 2, false, false,
                                             false, 4));

    // Rank 3: the vision tower's operand form. B is 1 by construction, and the
    // op derives it rather than reading a batch axis.
    EXPECT_TRUE(brt_attention_case<float>(1, 4, 5, 64, 5, 1, false, false, false,
                                          3));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 5, 64, 5, 1, false, false,
                                             false, 3));
    EXPECT_TRUE(brt_attention_case<float>(1, 8, 6, 128, 6, 2, true, false, false,
                                          3));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 4, 3, 64, 300, 2, false, false,
                                             false, 3));
    // Production-shaped static ViT attention (visual.onnx): [1,16,196,64], at
    // both operand ranks.
    EXPECT_TRUE(brt_attention_case<float>(1, 16, 196, 64, 196, 1, false, false,
                                          false, 4));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 16, 196, 64, 196, 1, false,
                                             false, false, 4));
    EXPECT_TRUE(brt_attention_case<float>(1, 16, 196, 64, 196, 1, false, false,
                                          false, 3));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 16, 196, 64, 196, 1, false,
                                             false, false, 3));
}

// `y_flat` (converter's fuse_attention_flat_output): the trailing Reshape
// that flattened the [B,S,H,D] output to [B,S,H*D] (LLM) or [S,H*D] (vision,
// batch 1) is folded into the op, which publishes the flat logical shape on
// the very same bytes. Covers rank-4 and rank-3 operands, batch>1, the tiled
// flash route, and the steady-state host-work answer the per-op replay relies
// on.
TEST(BufferRankTest, AttentionFlatOutput) {
    // LLM-shaped decode/prefill, rank 4, [B,S,H,D] -> [B,S,H*D], GQA.
    EXPECT_TRUE(brt_attention_flat_case<float>(1, 8, 6, 128, 6, 2, true, 1));
    EXPECT_TRUE(brt_attention_flat_case<uint16_t>(1, 8, 6, 128, 6, 2, true, 1));
    // Batch > 1 keeps the batch axis in the flat shape.
    EXPECT_TRUE(brt_attention_flat_case<float>(2, 4, 5, 64, 5, 1, false, 1));
    EXPECT_TRUE(brt_attention_flat_case<uint16_t>(2, 4, 5, 64, 5, 1, false, 1));
    // Transformer mask split (Q/K native, V/Y seq-major).
    EXPECT_TRUE(brt_attention_flat_case<float>(1, 8, 6, 128, 6, 2, true, 1, 4,
                                               12));
    EXPECT_TRUE(brt_attention_flat_case<uint16_t>(1, 8, 6, 128, 6, 2, true, 1,
                                                  4, 12));
    // Vision tower: rank-3 operands (batch 1), [S,H*D] flat (y_flat=2).
    EXPECT_TRUE(brt_attention_flat_case<float>(1, 16, 8, 64, 8, 1, false, 2, 3));
    EXPECT_TRUE(brt_attention_flat_case<uint16_t>(1, 16, 8, 64, 8, 1, false, 2,
                                                  3));
    // Rank 4 with y_flat=2 (batch 1) also flattens to [S,H*D].
    // Rank 4 with y_flat=2 (batch 1) also flattens to [S,H*D].
    EXPECT_TRUE(brt_attention_flat_case<float>(1, 4, 5, 64, 5, 1, false, 2));
    // Tiled flash route (S large enough for the flash kernel): production
    // visual shape [1,16,196,64] -> [196,1024] and batch-2 prefill.
    EXPECT_TRUE(brt_attention_flat_case<uint16_t>(1, 16, 196, 64, 196, 1,
                                                   false, 2, 3));
    EXPECT_TRUE(brt_attention_flat_case<uint16_t>(1, 16, 128, 64, 128, 1,
                                                   false, 1));
    EXPECT_TRUE(brt_attention_flat_case<uint16_t>(2, 4, 96, 64, 96, 2, false,
                                                   1));
}

// The replay-hit path reaches refresh_dynamic_params() without an execute(),
// so the flat Y shape must be republished there from the cache's growing
// kv_len exactly as `present`'s shape is (the Reshape that used to publish it
// is gone). Same three-round CACHED-replay shape as
// AttentionPagedReplayCachedRefresh, with y_flat=1 and seq_major=1.
TEST(BufferRankTest, AttentionFlatOutputReplayRefresh) {
    Dev d;
    const int H = 4, Hkv = 2, D = 64, S = 1;
    const int P = 64, n_pages = 3;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<float>();
    auto k1 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto v1 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto q = torch::randn({1, H, S, D}, opt);
    auto kf = torch::cat({k1, k1, k1}, 2);
    auto vf = torch::cat({v1, v1, v1}, 2);

    auto past = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev,
                             static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
    past->toGPU();
    auto pres = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
    pt->fillToCPU(std::vector<int>{2, 0, 1});
    {
        auto keep = pt->data();
        pt->as_storage_buffer(d.dev);
        pt->copyToGPU(d.cmdpool, keep.data());
    }

    // seq_major=1: Q/K/V are [1,S,H,D].
    auto Qi = std::make_shared<Tensor<float>>(std::vector<int>{1, S, H, D});
    brt_fill(Qi, q.transpose(1, 2).contiguous());
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<float>>(std::vector<int>{1, S, Hkv, D});
    brt_fill(Ki, k1.transpose(1, 2).contiguous());
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<float>>(std::vector<int>{1, S, Hkv, D});
    brt_fill(Vi, v1.transpose(1, 2).contiguous());
    brt_upload(Vi, d);

    auto reference = [&](int past_len) {
        const int kv = past_len + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto p = torch::softmax(torch::matmul(Qg, Kg.transpose(-1, -2)) * scale,
                                    -1);
            yf.index_put_({Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()},
                          torch::matmul(p, Vg));
        }
        // seq-major Y flattened to [1, S, H*D].
        return yf.transpose(1, 2).contiguous().reshape({1, S, H * D});
    };

    auto Y = brt_make_out<float>({1, S, H, D}, d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"has_cache", "1"},
                           {"paged", "1"},
                           {"seq_major", "1"},
                           {"y_flat", "1"},
                           {"cuda_attn", "0"}},
                          d);
    ASSERT_TRUE(op != nullptr);
    op->enable_replay(true);
    for (int r = 0; r < 3; ++r) {
        const int past_len = r * S;
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
        std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi, past,
                                                             pt};
        if (r == 2) {
            // The CACHED early return must still publish the flat shape into
            // the (resized) Y placeholder.
            Y->resize(std::vector<int>{1, S, H, D});
        }
        op->onExecute(ins, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        if (r == 2) {
            ASSERT_TRUE(op->replay_cached());
        }
        Y->copyToCPU(d.cmdpool);
        ASSERT_EQ(Y->getShape(), (std::vector<int>{1, S, H * D}))
            << "round " << r;
        ASSERT_TRUE(brt_close_to_torch(Y, reference(past_len), 0.002f, 0.002f))
            << "round " << r;
    }
}

// y_flat is only valid on top of the Y seq-major layout (the bytes are
// already flat then) and y_flat=2 only with batch 1; both are refused at
// attribute-set / execute time instead of silently publishing a wrong shape.
TEST(BufferRankTest, AttentionFlatOutputRejects) {
    Dev d;
    // No Y seq_major bit (seq_major=0) with y_flat=1.
    EXPECT_THROW(brt_make_op(vkop::ops::OpType::ATTENTION, false,
                             {{"scale", "0.125"},
                              {"num_heads", "2"},
                              {"num_kv_heads", "2"},
                              {"y_flat", "1"}},
                             d),
                 std::runtime_error);
    // Out-of-range y_flat.
    EXPECT_THROW(brt_make_op(vkop::ops::OpType::ATTENTION, false,
                             {{"scale", "0.125"},
                              {"num_heads", "2"},
                              {"num_kv_heads", "2"},
                              {"seq_major", "1"},
                              {"y_flat", "3"}},
                             d),
                 std::runtime_error);
    // y_flat=2 (rank-2 flat) with a batch > 1 must be refused.
    auto q = torch::randn({2, 2, 3, 8}, brt_torch_opt<float>());
    auto k = torch::randn({2, 2, 3, 8}, brt_torch_opt<float>());
    auto v = torch::randn({2, 2, 3, 8}, brt_torch_opt<float>());
    auto qi = std::make_shared<Tensor<float>>(brt_to_int_shape(q));
    auto ki = std::make_shared<Tensor<float>>(brt_to_int_shape(k));
    auto vi = std::make_shared<Tensor<float>>(brt_to_int_shape(v));
    brt_fill(qi, q.transpose(1, 2).contiguous());
    brt_fill(ki, k.transpose(1, 2).contiguous());
    brt_fill(vi, v.transpose(1, 2).contiguous());
    brt_upload(qi, d);
    brt_upload(ki, d);
    brt_upload(vi, d);
    auto out = brt_make_out<float>({2, 3, 16}, d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                          {{"scale", "0.35355339"},
                           {"num_heads", "2"},
                           {"num_kv_heads", "2"},
                           {"seq_major", "1"},
                           {"y_flat", "2"},
                           {"cuda_attn", "0"}},
                          d);
    ASSERT_TRUE(op);
    EXPECT_THROW(op->onExecute({qi, ki, vi}, {out}, 0), std::runtime_error);
}

// =========================================================================
// The tiled many-row route (shaders/buffer/attention_flash.comp). Attention
// sends an fp16 problem with at least 48 query rows and 16 row blocks of 64
// (head_dim % 16 == 0 and <= 128, no fp8 cache) there instead of the
// one-workgroup-per-row kernel, so every case below lands on it -- as do the
// large fp16 cases in the tests above (196/257/512 rows x 4..16 heads). Each one targets a different edge of the 64x64 tiling: a partial
// trailing row block, an odd kv (the mask is then read one element at a
// time), head dims that leave lanes idle in the P·V phase, GQA, the causal
// bound against a history, and the cache form, where the tiled kernel reads
// the history out of cache_in and appends `present` itself.
// =========================================================================
TEST(BufferRankTest, AttentionTiledRoute) {
    // Partial row blocks (65, 100 rows), batch 2, GQA, odd kv with a mask.
    EXPECT_TRUE(brt_attention_case<uint16_t>(2, 4, 65, 64, 65, 2, false, true));
    EXPECT_TRUE(brt_attention_case<uint16_t>(2, 4, 100, 128, 131, 2, false,
                                             true));
    // head_dim 80 (Qwen-VL vision) at both seq_major ranks, 96 with GQA 3.
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 16, 128, 80, 128, 1, false,
                                             false, false, 4));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 8, 150, 80, 150, 1, false,
                                             false, false, 3));
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 12, 96, 96, 200, 3, false, true,
                                             false, 4));
    // The causal attribute against a history (past = 70), GQA 4: the row
    // blocks' diagonals land mid-tile, so the per-block KV bound and the
    // per-element mask are both live.
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 8, 130, 128, 200, 4, true,
                                             false));
    // A declared causal mask (mask_causal) with a history, seq_major.
    EXPECT_TRUE(brt_attention_case<uint16_t>(1, 8, 192, 64, 250, 2, false, true,
                                             true, 4));
    // Cache form, both rounds on the tiled kernel: round 1 reads its history
    // (positions < kv_past) from cache_in. Shape-sized caches, so `present`
    // is checked too -- that is the copy workgroups at the end of the grid.
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(8, 128, 130, 100, 2, false,
                                                   true, false));
    // Preallocated (row pitch = max_kv) with a mask, and in place with a
    // declared causal mask.
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(8, 64, 70, 90, 1, true, false,
                                                   true));
    EXPECT_TRUE(brt_attention_cache_case<uint16_t>(8, 128, 150, 80, 2, true,
                                                   false, true, true, true));
}

// The tiled kernel on the sliding-window ring: history rows live at slot
// (ring_head + j) mod W of a W-row in-place cache. Checked against the row
// kernel (flash=0) on identical inputs -- the ring addressing is one shared
// function, so the two must agree on Y and write the fresh rows to the same
// slots, including the ones that wrap past W.
TEST(BufferRankTest, AttentionTiledRingMatchesRowKernel) {
    Dev d;
    const int H = 8, Hkv = 4, D = 128, W = 256, kv_past = 150, S = 96;
    const int ring_head = 60; // fresh rows 46.. of the round wrap to slot 0
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto opt = brt_torch_opt<uint16_t>();
    auto q = torch::randn({1, H, S, D}, opt);
    auto k = torch::randn({1, Hkv, S, D}, opt);
    auto v = torch::randn({1, Hkv, S, D}, opt);
    auto hist = torch::randn({1, 2, Hkv, W, D}, opt);
    using torch::indexing::Slice;
    auto mask = torch::full({1, 1, S, kv_past + S}, -65504.0f, opt);
    for (int i = 0; i < S; ++i) {
        mask.index_put_({Slice(), Slice(), i, Slice(0, kv_past + i + 1)}, 0.0f);
    }

    torch::Tensor y_arm[2], c_arm[2];
    for (int arm = 0; arm < 2; ++arm) {
        auto Qi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, S, D});
        brt_fill(Qi, q);
        brt_upload(Qi, d);
        auto Ki = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
        brt_fill(Ki, k);
        brt_upload(Ki, d);
        auto Vi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
        brt_fill(Vi, v);
        brt_upload(Vi, d);
        auto Mi = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 1, S, kv_past + S});
        brt_fill(Mi, mask);
        brt_upload(Mi, d);
        // One preallocated W-row buffer, past and present aliased (the ring
        // requires in place), filled with the whole window's history.
        auto past = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        past->preallocate_buffer(d.dev, static_cast<std::size_t>(2) * Hkv * W * D);
        past->resize(std::vector<int>{1, 2, Hkv, W, D});
        brt_fill(past, hist);
        past->copyToGPU(d.cmdpool);
        past->resize(std::vector<int>{1, 2, Hkv, kv_past, D});
        auto pres = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        pres->alias_gpu_buffer(*past);
        auto head = std::make_shared<Tensor<int>>(std::vector<int>{1});
        head->fillToCPU(std::vector<int>{ring_head});

        auto Y = brt_make_out<uint16_t>({1, H, S, D}, d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, true,
                              {{"scale", std::to_string(scale)},
                               {"num_heads", std::to_string(H)},
                               {"num_kv_heads", std::to_string(Hkv)},
                               {"mask_causal", "1"},
                               {"has_cache", "1"},
                               {"has_ring", "1"},
                               {"flash", arm == 0 ? "0" : "1"}},
                              d);
        ASSERT_TRUE(op != nullptr);
        op->onExecute({Qi, Ki, Vi, past, Mi, head}, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        Y->copyToCPU(d.cmdpool);
        y_arm[arm] = torch::from_blob(Y->data().data(), {1, H, S, D},
                                      torch::kFloat16)
                         .clone()
                         .to(torch::kFloat32);
        auto view = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        view->alias_gpu_buffer(*past);
        view->resize(std::vector<int>{1, 2, Hkv, W, D});
        view->copyToCPU(d.cmdpool);
        c_arm[arm] = torch::from_blob(view->data().data(), {1, 2, Hkv, W, D},
                                      torch::kFloat16)
                         .clone();
    }
    // Same fp16 inputs, fp32 accumulation in both: they differ only by
    // summation order and the tiled kernel's fp16 P.
    EXPECT_TRUE(torch::allclose(y_arm[0], y_arm[1], 2e-2, 2e-2))
        << "max |row - tiled| = "
        << (y_arm[0] - y_arm[1]).abs().max().item<float>();
    // The cache is a pure copy: bit-identical.
    EXPECT_TRUE(torch::equal(c_arm[0], c_arm[1]));
    // And the fresh rows really landed at their ring slots (K half).
    auto kf = c_arm[1].index({0, 0}).to(torch::kFloat32);
    for (int jn : {0, 45, 46, 95}) {
        const int slot = (ring_head + kv_past + jn) % W;
        EXPECT_TRUE(torch::equal(kf.index({Slice(), slot}),
                                 k.index({0, Slice(), jn}).to(torch::kFloat32)))
            << "fresh row " << jn << " not at slot " << slot;
    }
}

// =========================================================================
// Paged KV pool (shaders/common/attention_state.comp attn_kv_row)
//
// The cache is a pool laid out [N_pages, 2, Hkv, 64, D] (a 64-row page, K and
// V stacked on the 2 axis); positions map through a page table of physical
// page numbers, and present visits the SAME tensor as past (in-place). This
// pins the physical layout and the lookup against the contiguous reference:
// the identity table must agree with the ordinary cache path, a permuted /
// reversed table must land fresh rows in the named physical page and still
// produce the logical result, multiple rounds must append in place, and the
// adjacent row/ring paths must be unaffected.
// =========================================================================
template <typename T>
bool brt_attention_paged_case(int H, int D, int S0, int S1, int rep,
                              bool use_flash, bool permute,
                              bool use_mask = false, bool causal = false) {
    Dev d;
    const int Hkv = H / rep;
    const int kv_total = S0 + S1;
    const int P = 64;
    const int n_pages = (kv_total + P - 1) / P + (permute ? 2 : 0);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;

    auto opt = brt_torch_opt<T>();
    auto kf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto vf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    const int rounds[2] = {S0, S1};

    // Physical page -> logical page. The identity case uses page i for slot i;
    // the permuted case reverses the first pages and shifts the rest so a
    // linear-address shader could not accidentally pass.
    std::vector<int> page_of(n_pages);
    for (int i = 0; i < n_pages; ++i) {
        if (!permute) {
            page_of[i] = i;
        } else {
            page_of[i] = (n_pages - 1 - i);
        }
    }

    // Reference over the LOGICAL history; the page mapping is invisible here.
    auto reference = [&](const torch::Tensor &q, int past, int S) {
        const int kv = past + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
            if (causal) {
                auto j = torch::arange(kv, torch::kFloat32);
                auto pos = torch::arange(S, torch::kFloat32) + float(past);
                auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
                sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
            }
            auto p = torch::softmax(sc, -1);
            yf.index_put_(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
                torch::matmul(p, Vg));
        }
        return yf.to(opt.dtype());
    };

    // One pool allocation, present aliased to it, logical length moves.
    auto past = std::make_shared<Tensor<T>>(std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev,
                             static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
    past->toGPU();
    auto pres = std::make_shared<Tensor<T>>(std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    // Page-table tensor: int32, host data kept (the op reads it on the host
    // each round to publish the staging copy).
    auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
    std::vector<int> ptv(n_pages, 0);
    for (int i = 0; i < n_pages; ++i) ptv[i] = page_of[i % n_pages];
    // Only the logical pages actually used matter; leave the rest identity-ish.
    pt->fillToCPU(ptv);
    {
        auto keep = pt->data();
        pt->as_storage_buffer(d.dev);
        pt->copyToGPU(d.cmdpool, keep.data());
    }

    // The initial history (if any) is copied into the pool before round 0.
    // Round 0 has past_len 0, so the pool starts zeroed; round 1's history is
    // whatever round 0 wrote. We still check physical placement after write.
    const float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    for (int r = 0; r < 2; ++r) {
        const int S = rounds[r];
        const int past_len = (r == 0) ? 0 : S0;
        const int kv = past_len + S;

        auto q = torch::randn({1, H, S, D}, opt);
        auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype());
        auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype());

        auto Qi = std::make_shared<Tensor<T>>(std::vector<int>{1, H, S, D});
        brt_fill(Qi, q);
        brt_upload(Qi, d);
        auto Ki = std::make_shared<Tensor<T>>(std::vector<int>{1, Hkv, S, D});
        brt_fill(Ki, kn);
        brt_upload(Ki, d);
        auto Vi = std::make_shared<Tensor<T>>(std::vector<int>{1, Hkv, S, D});
        brt_fill(Vi, vn);
        brt_upload(Vi, d);

        // present is the aliased handle; its logical shape is what the op
        // reads as kv_past (resize to the current history length).
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
        std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi, past};
        if (use_mask) {
            auto m = torch::full({1, 1, S, kv}, -65504.0f, opt);
            if (causal) {
                for (int i = 0; i < S; ++i) {
                    m.index_put_({Slice(), Slice(), i, Slice(0, past_len + i + 1)},
                                 0.0f);
                }
            } else {
                m = torch::randn({1, 1, S, kv}, opt);
            }
            auto Mi = std::make_shared<Tensor<T>>(std::vector<int>{1, 1, S, kv});
            brt_fill(Mi, m);
            brt_upload(Mi, d);
            ins.push_back(Mi);
        }
        ins.push_back(pt);

        auto ref = reference(q, past_len, S);
        auto Y = brt_make_out<T>(brt_to_int_shape(ref), d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION,
                              std::is_same_v<T, uint16_t>,
                              {{"scale", std::to_string(scale)},
                               {"num_heads", std::to_string(H)},
                               {"num_kv_heads", std::to_string(Hkv)},
                               {"causal", causal ? "1" : "0"},
                               {"has_cache", "1"},
                               {"paged", "1"},
                               {"flash", use_flash ? "1" : "0"}},
                              d);
        if (!op)
            return false;
        op->onExecute(ins, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        Y->copyToCPU(d.cmdpool);
        if (!brt_close_to_torch(Y, ref, rtol, rtol))
            return false;

        // Check the fresh rows landed at their physical pages (K then V):
        // logical row j -> physical page page_of[j / P], slot j % P.
        auto view = std::make_shared<Tensor<T>>(
            std::vector<int>{n_pages, 2, Hkv, P, D});
        view->alias_gpu_buffer(*past);
        view->resize(std::vector<int>{n_pages, 2, Hkv, P, D});
        view->copyToCPU(d.cmdpool);
        auto kn_cpu = kn.to(torch::kFloat32).contiguous();
        const torch::Tensor kn_flat = kn_cpu.flatten();
        const float *kn_f = kn_flat.template data_ptr<float>();
        for (int jn = 0; jn < S; ++jn) {
            const int j = past_len + jn;
            const int qp = page_of[j / P];
            const int slot = j % P;
            for (int h = 0; h < Hkv; ++h) {
                for (int dd = 0; dd < D; ++dd) {
                    const std::size_t idx =
                        ((((std::size_t)qp * 2 + 0) * Hkv + h) * P + slot) * D +
                        dd;
                    float got_k = 0.0f;
                    if constexpr (std::is_same_v<T, uint16_t>) {
                        got_k = vkop::core::ITensor::fp16_to_fp32(
                            view->data()[idx]);
                    } else {
                        got_k = float(view->data()[idx]);
                    }
                    const float exp_k = kn_f[(h * S + jn) * D + dd];
                    if (std::abs(got_k - exp_k) > 1e-2f) {
                        LOG_ERROR("paged fresh K row %d (page %d slot %d) mismatch",
                                  j, qp, slot);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// Paged pool: row and tiled kernels, identity and permuted page tables, fp16
// and fp32, one and two rounds, with and without a mask. The permuted arm is
// the one that proves the shader reads the table rather than the logical
// linear layout.
TEST(BufferRankTest, AttentionPagedRowAndFlash) {
    EXPECT_TRUE(brt_attention_paged_case<float>(4, 64, 5, 3, 1, false, false));
    EXPECT_TRUE(brt_attention_paged_case<uint16_t>(4, 64, 5, 3, 1, false, false));
    EXPECT_TRUE(brt_attention_paged_case<float>(4, 64, 5, 3, 1, false, true));
    EXPECT_TRUE(brt_attention_paged_case<uint16_t>(4, 64, 5, 3, 1, false, true));
    // A tiled "flash" round over a paged pool (same addressing helper).
    EXPECT_TRUE(brt_attention_paged_case<uint16_t>(8, 128, 130, 100, 2, true, false));
    EXPECT_TRUE(brt_attention_paged_case<uint16_t>(8, 128, 130, 100, 2, true, true));
    // Causal + mask on the row route, permuted table.
    EXPECT_TRUE(brt_attention_paged_case<float>(4, 64, 5, 3, 1, false, true, true, true));
}

// Paged pool over the live refresh path: execute() records once with the
// state size the pool needs; later rounds call refresh_dynamic_params (what
// the segment-replay hit path does) and re-submit the SAME recording. The
// recorded staging->device copy must carry each round's RoundState and page
// table, so a growing kv_len takes effect without re-recording. The input
// buffers are identical between rounds (decode reuses one set of buffers and
// only the history length moves), and the page table is non-identity.
TEST(BufferRankTest, AttentionPagedRefreshResubmit) {
    Dev d;
    const int H = 4, Hkv = 2, D = 64, S = 5, S0 = 5;
    const int P = 64;
    const int n_pages = 3;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<float>();
    // One 5-row block of K/V, used as history rows [0,5) as well as the fresh
    // rows of both rounds, so the same buffers serve round 0 and round 1.
    auto k5 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto v5 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto q = torch::randn({1, H, S, D}, opt);
    auto kf = torch::cat({k5, k5}, 2);
    auto vf = torch::cat({v5, v5}, 2);

    auto past = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev,
                             static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
    past->toGPU();
    auto pres = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
    // Non-identity mapping: logical page 0 lives at physical page 2.
    pt->fillToCPU(std::vector<int>{2, 1, 0});
    {
        auto keep = pt->data();
        pt->as_storage_buffer(d.dev);
        pt->copyToGPU(d.cmdpool, keep.data());
    }

    auto Qi = std::make_shared<Tensor<float>>(std::vector<int>{1, H, S, D});
    brt_fill(Qi, q);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Ki, k5);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Vi, v5);
    brt_upload(Vi, d);

    auto reference = [&](int past_len) {
        const int kv = past_len + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto p = torch::softmax(torch::matmul(Qg, Kg.transpose(-1, -2)) * scale,
                                    -1);
            yf.index_put_({Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()},
                          torch::matmul(p, Vg));
        }
        return yf;
    };

    std::unique_ptr<vkop::ops::Operator> op;
    std::shared_ptr<Tensor<float>> Y;
    for (int r = 0; r < 2; ++r) {
        const int past_len = r == 0 ? 0 : S0;
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
        std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi, past,
                                                             pt};
        auto ref = reference(past_len);
        if (r == 0) {
            Y = brt_make_out<float>(brt_to_int_shape(ref), d);
            op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                             {{"scale", std::to_string(scale)},
                              {"num_heads", std::to_string(H)},
                              {"num_kv_heads", std::to_string(Hkv)},
                              {"has_cache", "1"},
                              {"paged", "1"}},
                             d);
            ASSERT_TRUE(op != nullptr);
            // Replay-enabled recording: SIMULTANEOUS_USE so the round-1
            // re-submission of the same command buffer is legal.
            op->enable_replay(true);
            op->onExecute(ins, {Y, pres}, 0);
            brt_run_op(op.get(), d);
        } else {
            // Refresh path: no new recording, the kept cmd is re-submitted.
            ASSERT_TRUE(op->refresh_dynamic_params(ins, {Y, pres}));
            brt_run_op(op.get(), d);
        }
        Y->copyToCPU(d.cmdpool);
        ASSERT_TRUE(brt_close_to_torch(Y, ref, 0.002f, 0.002f)) << "round " << r;
    }
}

// Paged pool on the split-KV decode route (row kernel -DKV_SPLIT): the
// attention workgroups read through the page table on their slice tiles and
// the phase-2 combine folds the partials. fp16, 16 query rows, a 284-row
// history plus 16 fresh rows.
TEST(BufferRankTest, AttentionPagedSplitRoute) {
    Dev d;
    const int H = 8, Hkv = 4, D = 128, S = 8;
    const int kv_past = 284;
    const int kv_total = kv_past + S;
    const int P = 64;
    const int n_pages = (kv_total + P - 1) / P + 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<uint16_t>();
    auto kf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto vf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto q = torch::randn({1, H, S, D}, opt);
    auto kn = kf.index({Slice(), Slice(), Slice(kv_past, kv_total), Slice()})
                  .contiguous()
                  .to(opt.dtype());
    auto vn = vf.index({Slice(), Slice(), Slice(kv_past, kv_total), Slice()})
                  .contiguous()
                  .to(opt.dtype());
    auto qf = q.to(torch::kFloat32);
    auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
    for (int g = 0; g < Hkv; ++g) {
        auto Qg = qf.index({Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()});
        auto Kg = kf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto Vg = vf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
        auto p = torch::softmax(torch::matmul(Qg, Kg.transpose(-1, -2)) * scale,
                                -1);
        yf.index_put_({Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()},
                      torch::matmul(p, Vg));
    }
    auto ref = yf.to(opt.dtype());

    // Reversed page table.
    std::vector<int> ptv(n_pages);
    for (int i = 0; i < n_pages; ++i) ptv[i] = n_pages - 1 - i;
    auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
    pt->fillToCPU(ptv);
    {
        auto keep = pt->data();
        pt->as_storage_buffer(d.dev);
        pt->copyToGPU(d.cmdpool, keep.data());
    }

    // The pool pre-filled with history rows [0,kv_past) at their physical
    // pages: build the physical [n_pages,2,Hkv,P,D] image and upload it, then
    // shrink the tensor's logical shape to kv_past.
    auto hist = torch::zeros({n_pages, 2, Hkv, P, D}, opt);
    auto kh = kf.index({Slice(), Slice(), Slice(0, kv_past), Slice()})
                  .contiguous()
                  .to(opt.dtype());
    auto vh = vf.index({Slice(), Slice(), Slice(0, kv_past), Slice()})
                  .contiguous()
                  .to(opt.dtype());
    for (int j = 0; j < kv_past; ++j) {
        const int qp = ptv[j / P];
        const int slot = j % P;
        hist.index_put_({qp, 0, Slice(), slot, Slice()},
                        kh.index({0, Slice(), j, Slice()}));
        hist.index_put_({qp, 1, Slice(), slot, Slice()},
                        vh.index({0, Slice(), j, Slice()}));
    }
    auto past = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev,
                             static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
    past->resize(std::vector<int>{n_pages, 2, Hkv, P, D});
    brt_fill(past, hist);
    past->copyToGPU(d.cmdpool);
    past->resize(std::vector<int>{1, 2, Hkv, kv_past, D});
    auto pres = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    auto Qi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, S, D});
    brt_fill(Qi, q);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Ki, kn);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Vi, vn);
    brt_upload(Vi, d);

    auto Y = brt_make_out<uint16_t>({1, H, S, D}, d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION, true,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"has_cache", "1"},
                           {"paged", "1"},
                           {"flash", "0"},
                           {"cuda_attn", "0"}},
                          d);
    ASSERT_TRUE(op != nullptr);
    op->onExecute({Qi, Ki, Vi, past, pt}, {Y, pres}, 0);
    brt_run_op(op.get(), d);
    Y->copyToCPU(d.cmdpool);
    EXPECT_TRUE(brt_close_to_torch(Y, ref, 0.03f, 0.03f));
    EXPECT_EQ(op->route_tag(), "split_kv");
}

// Same refresh/resubmit contract on the tiled "flash" route with a paged
// cache: the tiled cache form is dispatched indirectly from RoundState as
// well, so a replayed segment must pick up the next round's kv_len and grid
// from the refreshed staging mirror. fp16, 8 heads / 4 kv heads, D=128,
// 65 query rows -> 2 row blocks per head (base grid 16, at the flash floor).
TEST(BufferRankTest, AttentionPagedFlashRefreshResubmit) {
    Dev d;
    const int H = 8, Hkv = 4, D = 128, S = 65;
    const int S0 = S;
    const int P = 64;
    const int n_pages = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<uint16_t>();
    auto k65 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto v65 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto q = torch::randn({1, H, S, D}, opt);
    auto kf = torch::cat({k65, k65}, 2);
    auto vf = torch::cat({v65, v65}, 2);
    auto k65h = k65.to(opt.dtype());
    auto v65h = v65.to(opt.dtype());

    auto past = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev,
                             static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
    past->toGPU();
    auto pres = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
    pt->fillToCPU(std::vector<int>{3, 2, 1, 0});
    {
        auto keep = pt->data();
        pt->as_storage_buffer(d.dev);
        pt->copyToGPU(d.cmdpool, keep.data());
    }

    auto Qi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, S, D});
    brt_fill(Qi, q);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Ki, k65h);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Vi, v65h);
    brt_upload(Vi, d);

    auto reference = [&](int past_len) {
        const int kv = past_len + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto p = torch::softmax(torch::matmul(Qg, Kg.transpose(-1, -2)) * scale,
                                    -1);
            yf.index_put_({Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()},
                          torch::matmul(p, Vg));
        }
        return yf.to(opt.dtype());
    };

    std::unique_ptr<vkop::ops::Operator> op;
    std::shared_ptr<Tensor<uint16_t>> Y;
    for (int r = 0; r < 2; ++r) {
        const int past_len = r == 0 ? 0 : S0;
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
        std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi, past,
                                                             pt};
        auto ref = reference(past_len);
        if (r == 0) {
            Y = brt_make_out<uint16_t>(brt_to_int_shape(ref), d);
            op = brt_make_op(vkop::ops::OpType::ATTENTION, true,
                             {{"scale", std::to_string(scale)},
                              {"num_heads", std::to_string(H)},
                              {"num_kv_heads", std::to_string(Hkv)},
                              {"has_cache", "1"},
                              {"paged", "1"},
                              {"cuda_attn", "0"}},
                             d);
            ASSERT_TRUE(op != nullptr);
            op->enable_replay(true);
            op->onExecute(ins, {Y, pres}, 0);
            brt_run_op(op.get(), d);
            EXPECT_EQ(op->route_tag(), "flash");
        } else {
            ASSERT_TRUE(op->refresh_dynamic_params(ins, {Y, pres}));
            brt_run_op(op.get(), d);
        }
        Y->copyToCPU(d.cmdpool);
        ASSERT_TRUE(brt_close_to_torch(Y, ref, 0.03f, 0.03f)) << "round " << r;
    }
}

// Per-op replay (VKOP_GRAPH_SUBMIT=0 style): Operator::onExecute marks a
// dynamic round CACHED once the fingerprint matches, then returns early on
// later rounds. The CACHED early-return must still call refresh_dynamic_params
// so the staging mirror carries THIS round's kv_len into the kept recording's
// staged copy. Three rounds of the same buffers with a growing past.
TEST(BufferRankTest, AttentionPagedReplayCachedRefresh) {
    Dev d;
    const int H = 4, Hkv = 2, D = 64, S = 5;
    const int P = 64;
    const int n_pages = 3;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<float>();
    auto k5 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto v5 = torch::randn({1, Hkv, S, D}, torch::kFloat32);
    auto q = torch::randn({1, H, S, D}, opt);
    auto kf = torch::cat({k5, k5, k5}, 2);
    auto vf = torch::cat({v5, v5, v5}, 2);

    auto past = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev,
                             static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
    past->toGPU();
    auto pres = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
    pt->fillToCPU(std::vector<int>{2, 0, 1});
    {
        auto keep = pt->data();
        pt->as_storage_buffer(d.dev);
        pt->copyToGPU(d.cmdpool, keep.data());
    }

    auto Qi = std::make_shared<Tensor<float>>(std::vector<int>{1, H, S, D});
    brt_fill(Qi, q);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Ki, k5);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, S, D});
    brt_fill(Vi, v5);
    brt_upload(Vi, d);

    auto reference = [&](int past_len) {
        const int kv = past_len + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto p = torch::softmax(torch::matmul(Qg, Kg.transpose(-1, -2)) * scale,
                                    -1);
            yf.index_put_({Slice(), Slice(g * 2, (g + 1) * 2), Slice(), Slice()},
                          torch::matmul(p, Vg));
        }
        return yf;
    };

    auto Y = brt_make_out<float>({1, H, S, D}, d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"has_cache", "1"},
                           {"paged", "1"}},
                          d);
    ASSERT_TRUE(op != nullptr);
    op->enable_replay(true);
    for (int r = 0; r < 3; ++r) {
        const int past_len = r * S;
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
        std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi, past,
                                                             pt};
        op->onExecute(ins, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        if (r == 2) {
            ASSERT_TRUE(op->replay_cached());
        }
        Y->copyToCPU(d.cmdpool);
        ASSERT_TRUE(brt_close_to_torch(Y, reference(past_len), 0.002f, 0.002f))
            << "round " << r;
    }
}

// Invalid page tables must be refused, never silently read as a wrong page.
TEST(BufferRankTest, AttentionPagedPageTableValidation) {
    Dev d;
    const int H = 4, Hkv = 2, D = 64, S = 5, P = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto Qi = std::make_shared<Tensor<float>>(std::vector<int>{1, H, S, D});
    auto Ki = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, S, D});
    auto Vi = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, S, D});
    for (int ti = 0; ti < 3; ++ti) {
        auto &t = ti == 0 ? Qi : (ti == 1 ? Ki : Vi);
        std::vector<float> v(static_cast<size_t>(t->num_elements()), 0.1f);
        t->fillToCPU(v);
        brt_upload(t, d);
    }
    auto past = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(d.dev, static_cast<std::size_t>(2) * Hkv * P * D);
    past->toGPU();
    auto pres = std::make_shared<Tensor<float>>(std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    auto out = brt_make_out<float>({1, H, S, D}, d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"has_cache", "1"},
                           {"paged", "1"}},
                          d);
    ASSERT_TRUE(op != nullptr);

    // Out-of-range page number.
    auto bad_range = std::make_shared<Tensor<int>>(std::vector<int>{1});
    bad_range->fillToCPU(std::vector<int>{99});
    {
        auto keep = bad_range->data();
        bad_range->as_storage_buffer(d.dev);
        bad_range->copyToGPU(d.cmdpool, keep.data());
    }
    std::vector<std::shared_ptr<vkop::core::ITensor>> ins{Qi, Ki, Vi, past,
                                                         bad_range};
    EXPECT_THROW(op->onExecute(ins, {out, pres}, 0), std::runtime_error);

    // Too few pages in the pool: capacity 64 rows = 1 page, kv_len 130 needs 3.
    auto big = std::make_shared<Tensor<int>>(std::vector<int>{3});
    big->fillToCPU(std::vector<int>{0, 1, 2});
    {
        auto keep = big->data();
        big->as_storage_buffer(d.dev);
        big->copyToGPU(d.cmdpool, keep.data());
    }
    auto Sbig = 130;
    auto Qb = std::make_shared<Tensor<float>>(std::vector<int>{1, H, Sbig, D});
    auto Kb = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, Sbig, D});
    auto Vb = std::make_shared<Tensor<float>>(std::vector<int>{1, Hkv, Sbig, D});
    for (int ti = 0; ti < 3; ++ti) {
        auto &t = ti == 0 ? Qb : (ti == 1 ? Kb : Vb);
        std::vector<float> v(static_cast<size_t>(t->num_elements()), 0.1f);
        t->fillToCPU(v);
        brt_upload(t, d);
    }
    auto outb = brt_make_out<float>({1, H, Sbig, D}, d);
    auto opb = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                           {{"scale", std::to_string(scale)},
                            {"num_heads", std::to_string(H)},
                            {"num_kv_heads", std::to_string(Hkv)},
                            {"has_cache", "1"},
                            {"paged", "1"}},
                           d);
    ASSERT_TRUE(opb != nullptr);
    std::vector<std::shared_ptr<vkop::core::ITensor>> insb{Qb, Kb, Vb, past, big};
    EXPECT_THROW(opb->onExecute(insb, {outb, pres}, 0), std::runtime_error);
}

// Per-operand seq-major layouts (shaders/common/seq_layout.comp): each of
// Q/K/V/Y carries its own bit in the seq_major attribute, and the kernels
// address each operand with its own base and step. mask 12 is the transformer
// case (Q/K native from a RotaryEmbedding that read the untransposed tensor,
// V seq-major from its Reshape, Y seq-major for o_proj); the others pin
// subsets, including a single bit per operand and the all-ones mask.
TEST(BufferRankTest, AttentionPerOperandSeqMajor) {
    // Row kernel (S small): every operand flipped independently, fp32 and fp16.
    for (int mask : {4, 8, 12, 7, 3, 5, 6, 10, 15}) {
        EXPECT_TRUE(brt_attention_perop_case<float>(2, 4, 5, 64, 5, 1, mask,
                                                    false, false))
            << "mask " << mask;
        EXPECT_TRUE(brt_attention_perop_case<uint16_t>(2, 4, 5, 64, 5, 1, mask,
                                                       false, false))
            << "mask " << mask;
    }
    // GQA with causal + mask on the transformer mask 12 and the inverse 3.
    EXPECT_TRUE(brt_attention_perop_case<float>(1, 8, 6, 128, 6, 2, 12, true,
                                                false));
    EXPECT_TRUE(brt_attention_perop_case<uint16_t>(1, 8, 6, 128, 6, 2, 12, false,
                                                   true));
    EXPECT_TRUE(brt_attention_perop_case<float>(1, 8, 6, 128, 6, 2, 3, true,
                                                true));
    // Tiled route (S large enough for the flash kernel): same masks.
    for (int mask : {4, 12, 7, 15}) {
        EXPECT_TRUE(brt_attention_perop_case<uint16_t>(2, 4, 96, 64, 96, 2, mask,
                                                       false, false))
            << "tiled mask " << mask;
        EXPECT_TRUE(brt_attention_perop_case<uint16_t>(2, 4, 96, 128, 130, 2,
                                                       mask, true, false))
            << "tiled mask " << mask;
    }
    EXPECT_TRUE(brt_attention_perop_case<uint16_t>(1, 8, 192, 64, 250, 2, 12,
                                                   false, true));
}

// The KV-cache form with per-operand layouts: copy_cache must read each fresh
// row at its own layout (Q's bit never matters for the copy, K's and V's do)
// and `present` stays native [1,2,Hkv,kv,D]. mask 12 is the transformer case.
TEST(BufferRankTest, AttentionPerOperandSeqMajorCache) {
    for (int mask : {3, 12, 15, 6}) {
        EXPECT_TRUE(brt_attention_perop_cache_case<float>(4, 64, 5, 3, 1, mask,
                                                          false))
            << "cache mask " << mask;
        EXPECT_TRUE(brt_attention_perop_cache_case<uint16_t>(4, 64, 5, 3, 1,
                                                             mask, true))
            << "cache mask " << mask;
    }
    // Tiled cache form (S0 large -> flash route) with a mixed mask.
    EXPECT_TRUE(brt_attention_perop_cache_case<uint16_t>(8, 64, 70, 90, 1, 12,
                                                         false));
    EXPECT_TRUE(brt_attention_perop_cache_case<uint16_t>(8, 128, 130, 20, 2, 12,
                                                         true));
}

// V read as a component of the rank-4 qkv tensor. Q/K stay the rank-3
// seq-major operands (they come from their RotaryEmbeddings' output); only V is
// the pre-Transpose [seq, C, Hkv, D] the converter's fuse_qkv_components leaves
// behind, read at component `comp`. The shader adds comp*Hkv*D to V's row base
// and (C-1)*Hkv*D to its step, so this pins that V is the slice the Split used
// to hand over — a wrong C or comp would read another component's bytes as V
// with no other symptom (the scores come from K, which is untouched).
template <typename T>
bool brt_attention_v_component_case(int S, int H, int D, int C, int comp,
                                    bool fp16) {
    using torch::indexing::Slice;
    Dev d;
    const int Hkv = H; // no GQA here: the vision tower repeats nothing
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto opt = brt_torch_opt<T>();

    auto q = torch::randn({S, H, D}, opt);
    auto k = torch::randn({S, Hkv, D}, opt);
    auto v = torch::randn({S, C, Hkv, D}, opt);

    // Reference: softmax(Q·Kᵀ*scale) · V[:, comp], per head, written in the
    // [1, S, H, D] order seq_major produces.
    auto qq = q.transpose(0, 1);                 // [H,S,D]
    auto kk = k.transpose(0, 1);                 // [Hkv,S,D]
    auto vv = v.select(1, comp).transpose(0, 1); // [Hkv,S,D]
    std::vector<torch::Tensor> heads;
    for (int h = 0; h < H; ++h) {
        auto sc = torch::matmul(qq.index({h}), kk.index({h}).transpose(0, 1)) *
                  scale;
        auto p = torch::softmax(sc, -1);
        heads.push_back(torch::matmul(p, vv.index({h})));
    }
    auto ref = torch::stack(heads, 0).transpose(0, 1).unsqueeze(0).contiguous();

    auto Qi = std::make_shared<Tensor<T>>(std::vector<int>{S, H, D});
    brt_fill(Qi, q);
    brt_upload(Qi, d);
    auto Ki = std::make_shared<Tensor<T>>(std::vector<int>{S, Hkv, D});
    brt_fill(Ki, k);
    brt_upload(Ki, d);
    auto Vi = std::make_shared<Tensor<T>>(std::vector<int>{S, C, Hkv, D});
    brt_fill(Vi, v);
    brt_upload(Vi, d);

    auto output = brt_make_out<T>(brt_to_int_shape(ref), d);
    auto op = brt_make_op(vkop::ops::OpType::ATTENTION,
                          std::is_same_v<T, uint16_t>,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"causal", "0"},
                           {"seq_major", "1"},
                           {"v_component", std::to_string(comp)}},
                          d);
    if (!op)
        return false;
    op->onExecute({Qi, Ki, Vi}, {output}, 0);
    brt_run_op(op.get(), d);
    output->copyToCPU(d.cmdpool);
    float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    return brt_close_to_torch(output, ref, rtol, rtol);
}

TEST(BufferRankTest, AttentionVComponent) {
    // The real tower's shape: 196 tokens, 16 heads, head_dim 64, V is the third
    // of three components.
    for (int c = 0; c < 3; ++c) {
        EXPECT_TRUE(brt_attention_v_component_case<float>(196, 16, 64, 3, c, false));
        EXPECT_TRUE(brt_attention_v_component_case<uint16_t>(196, 16, 64, 3, c, true));
    }
    // Other component counts and head counts, so nothing can depend on C == 3
    // or on the heads axis coinciding with the component count.
    EXPECT_TRUE(brt_attention_v_component_case<float>(49, 8, 128, 3, 2, false));
    EXPECT_TRUE(brt_attention_v_component_case<uint16_t>(49, 8, 128, 3, 2, true));
    EXPECT_TRUE(brt_attention_v_component_case<float>(5, 4, 32, 2, 1, false));
    EXPECT_TRUE(brt_attention_v_component_case<uint16_t>(1, 16, 64, 3, 2, true));
}

// Combined V read (converter pass fuse_parallel_qkv_components): V is the
// merged [B, S, C_total] qkv projection and V's window is
// [offset, offset + Hkv*D) of every row (attribute v_combined = "[offset,
// heads, head_dim, stride]"). Q/K are head-major native; V's seq_major bit is
// set; Y is the native [B,H,S,D] (or seq-major when bit 8 is set). Covers the
// cache form (the copy half writes the fresh V rows at their combined offset)
// and the cache-less form, both the row and the tiled (flash) kernel.
template <typename T>
bool brt_attention_v_combined_case(int H, int D, int S0, int S1, int rep,
                                   int C_total, int offset, bool fp16,
                                   bool y_seq_major, bool causal) {
    Dev d;
    const int Hkv = H / rep;
    const int kv_total = S0 + S1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int mask = 4 | (y_seq_major ? 8 : 0);
    using torch::indexing::Slice;
    auto opt = brt_torch_opt<T>();

    // V lives in `vf` [1,Hkv,kv,D] for the reference; the input tensor is the
    // merged row [B,S,C_total] holding V's window (other columns are noise
    // the kernel must not read). Only the first S columns carry the values.
    auto kf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto vf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto reference = [&](const torch::Tensor &q, int past, int S) {
        const int kv = past + S;
        auto qf = q.to(torch::kFloat32);
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
            auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
            if (causal) {
                auto j = torch::arange(kv, torch::kFloat32);
                auto pos = torch::arange(S, torch::kFloat32) + float(past);
                auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
                sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
            }
            auto p = torch::softmax(sc, -1);
            yf.index_put_(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
                torch::matmul(p, Vg));
        }
        auto r = yf.to(opt.dtype());
        return y_seq_major ? r.transpose(1, 2).contiguous() : r;
    };
    auto past = std::make_shared<Tensor<T>>(std::vector<int>{1, 2, Hkv, 0, D});
    past->as_storage_buffer(d.dev);
    past->toGPU();
    auto pres = std::make_shared<Tensor<T>>(std::vector<int>{1, 2, Hkv, 0, D});
    pres->as_storage_buffer(d.dev);
    pres->toGPU();

    const float rtol = std::is_same_v<T, uint16_t> ? 0.03f : 0.002f;
    const int rounds[2] = {S0, S1};
    for (int r = 0; r < 2; ++r) {
        const int S = rounds[r];
        const int past_len = (r == 0) ? 0 : S0;
        const int kv = past_len + S;
        auto q = torch::randn({1, H, S, D}, opt);
        auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype());
        auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous()
                      .to(opt.dtype()); // [1,Hkv,S,D]
        auto Q = std::make_shared<Tensor<T>>(std::vector<int>{1, H, S, D});
        brt_fill(Q, q);
        brt_upload(Q, d);
        auto K = std::make_shared<Tensor<T>>(std::vector<int>{1, Hkv, S, D});
        brt_fill(K, kn);
        brt_upload(K, d);
        // Merged [1, S, C_total] row with V's window filled by [S, Hkv, D].
        auto qkv = torch::randn({1, S, C_total}, opt);
        auto v_sdhd = vn.transpose(1, 2).contiguous().reshape(
            {1, S, Hkv * D});
        qkv.index_put_({Slice(), Slice(),
                        Slice(offset, offset + Hkv * D)}, v_sdhd);
        auto V = std::make_shared<Tensor<T>>(std::vector<int>{1, S, C_total});
        brt_fill(V, qkv);
        brt_upload(V, d);

        auto ref = reference(q, past_len, S);
        auto Y = brt_make_out<T>(brt_to_int_shape(ref), d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION,
                              std::is_same_v<T, uint16_t>,
                              {{"scale", std::to_string(scale)},
                               {"num_heads", std::to_string(H)},
                               {"num_kv_heads", std::to_string(Hkv)},
                               {"causal", causal ? "1" : "0"},
                               {"has_cache", "1"},
                               {"seq_major", std::to_string(mask)},
                               {"v_combined",
                                "[" + std::to_string(offset) + ", " +
                                    std::to_string(Hkv) + ", " +
                                    std::to_string(D) + ", " +
                                    std::to_string(C_total) + "]"}},
                              d);
        if (!op)
            return false;
        op->onExecute({Q, K, V, past}, {Y, pres}, 0);
        brt_run_op(op.get(), d);
        Y->copyToCPU(d.cmdpool);
        if (!brt_close_to_torch(Y, ref, rtol, rtol))
            return false;
        // `present` must hold the native [1,2,Hkv,kv,D] history, V at the
        // window's bytes.
        auto want =
            torch::cat({kf.index({Slice(), Slice(), Slice(0, kv), Slice()}),
                        vf.index({Slice(), Slice(), Slice(0, kv), Slice()})},
                       /*dim=*/1)
                .to(opt.dtype());
        pres->copyToCPU(d.cmdpool);
        if (!brt_close_to_torch(pres, want, rtol, rtol))
            return false;
        std::swap(past, pres);
        past->resize(std::vector<int>{1, 2, Hkv, kv, D});
    }
    return true;
}

TEST(BufferRankTest, AttentionVCombined) {
    // Combined layout of the LLM qkv merge: K@0, Q@1024, V@3072 in 4096.
    EXPECT_TRUE(brt_attention_v_combined_case<float>(16, 128, 5, 3, 2, 4096,
                                                     3072, false, true,
                                                     true));
    EXPECT_TRUE(brt_attention_v_combined_case<uint16_t>(16, 128, 5, 3, 2, 4096,
                                                        3072, true, true,
                                                        true));
    EXPECT_TRUE(brt_attention_v_combined_case<uint16_t>(8, 64, 5, 3, 1, 1024,
                                                        512, true, false,
                                                        false));
    EXPECT_TRUE(brt_attention_v_combined_case<float>(4, 32, 4, 2, 2, 256, 0,
                                                     false, true, false));
    // Tiled (flash) route: S large enough for the row-block kernel, both
    // with and without a history.
    EXPECT_TRUE(brt_attention_v_combined_case<uint16_t>(8, 64, 70, 90, 2, 1024,
                                                        512, true, true,
                                                        true));
    EXPECT_TRUE(brt_attention_v_combined_case<uint16_t>(8, 128, 130, 20, 1,
                                                        4096, 3072, true,
                                                        false, false));
}

TEST(BufferRankTest, AttentionVCombinedNoCache) {
    // Cache-less rank-3 combined form: Q/K [S,H,D] seq-major, V [B,S,C_total]
    // (mask 15 = legacy all seq-major: Q/K rank-3 with batch 1, V combined,
    // Y [B,S,H,D]); both the row kernel (small S) and tiled kernel (S=192).
    Dev d;
    const float scale = 0.25f;
    auto run = [&](int S, int H, int Hkv, int D, int C_total, int off,
                   bool fp16) {
        using torch::indexing::Slice;
        auto opt = brt_torch_opt<uint16_t>();
        auto q = torch::randn({S, H, D}, opt);
        auto k = torch::randn({S, Hkv, D}, opt);
        auto qkv = torch::randn({1, S, C_total}, opt);
        auto v = torch::randn({S, Hkv, D}, opt);
        qkv.index_put_({Slice(), Slice(),
                        Slice(off, off + Hkv * D)},
                       v.reshape({1, S, Hkv * D}));
        // Reference: seq-major [S,H,D] -> [1,H,S,D], native output.
        auto qf = q.to(torch::kFloat32).transpose(0, 1).unsqueeze(0);
        auto kf = k.to(torch::kFloat32).transpose(0, 1).unsqueeze(0);
        auto vf = v.to(torch::kFloat32).transpose(0, 1).unsqueeze(0);
        const int rep = H / Hkv;
        auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
        for (int g = 0; g < Hkv; ++g) {
            auto Qg = qf.index(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
            auto Kg = kf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
            auto Vg = vf.index({Slice(), g, Slice(), Slice()}).unsqueeze(1);
            auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
            yf.index_put_(
                {Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
                torch::matmul(torch::softmax(sc, -1), Vg));
        }
        auto ref = yf.to(opt.dtype());
        auto Q = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{S, H, D});
        brt_fill(Q, q);
        brt_upload(Q, d);
        auto K = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{S, Hkv, D});
        brt_fill(K, k);
        brt_upload(K, d);
        auto V = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, S, C_total});
        brt_fill(V, qkv);
        brt_upload(V, d);
        auto Y = brt_make_out<uint16_t>(brt_to_int_shape(ref), d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, fp16,
                              {{"scale", std::to_string(scale)},
                               {"num_heads", std::to_string(H)},
                               {"num_kv_heads", std::to_string(Hkv)},
                               {"causal", "0"},
                               {"seq_major", "7"},
                               {"v_combined",
                                "[" + std::to_string(off) + ", " +
                                    std::to_string(Hkv) + ", " +
                                    std::to_string(D) + ", " +
                                    std::to_string(C_total) + "]"}},
                              d);
        if (!op)
            return false;
        op->onExecute({Q, K, V}, {Y}, 0);
        brt_run_op(op.get(), d);
        Y->copyToCPU(d.cmdpool);
        return brt_close_to_torch(Y, ref, 0.03f, 0.03f);
    };
    // Small S -> row kernel; S=192 -> tiled kernel.
    EXPECT_TRUE(run(5, 8, 4, 64, 512, 256, true));
    EXPECT_TRUE(run(192, 8, 4, 64, 512, 256, true));
}

TEST(BufferRankTest, AttentionVCombinedRejects) {
    Dev d;
    auto q = torch::randn({1, 2, 4, 8}, brt_torch_opt<float>());
    auto k = torch::randn({1, 2, 4, 8}, brt_torch_opt<float>());
    auto v = torch::randn({1, 4, 16}, brt_torch_opt<float>());
    auto qi = std::make_shared<Tensor<float>>(brt_to_int_shape(q));
    auto ki = std::make_shared<Tensor<float>>(brt_to_int_shape(k));
    auto vi = std::make_shared<Tensor<float>>(brt_to_int_shape(v));
    brt_fill(qi, q);
    brt_fill(ki, k);
    brt_fill(vi, v);
    brt_upload(qi, d);
    brt_upload(ki, d);
    brt_upload(vi, d);
    auto out = brt_make_out<float>({1, 2, 4, 8}, d);
    // Without the V seq_major bit.
    {
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                              {{"scale", "0.35355339"},
                               {"num_heads", "2"},
                               {"num_kv_heads", "2"},
                               {"v_combined", "[0, 2, 8, 16]"}},
                              d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({qi, ki, vi}, {out}, 0), std::runtime_error);
    }
    // Stride disagrees with V's row width.
    {
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                              {{"scale", "0.35355339"},
                               {"num_heads", "2"},
                               {"num_kv_heads", "2"},
                               {"seq_major", "4"},
                               {"v_combined", "[0, 2, 8, 32]"}},
                              d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({qi, ki, vi}, {out}, 0), std::runtime_error);
    }
    // Window runs off the row.
    {
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                              {{"scale", "0.35355339"},
                               {"num_heads", "2"},
                               {"num_kv_heads", "2"},
                               {"seq_major", "4"},
                               {"v_combined", "[8, 2, 8, 16]"}},
                              d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({qi, ki, vi}, {out}, 0), std::runtime_error);
    }
    // head_dim/offset not multiples of 16 (the vectorized V addressing).
    {
        auto q16t = torch::randn({1, 2, 4, 4}, brt_torch_opt<float>());
        auto k16t = torch::randn({1, 2, 4, 4}, brt_torch_opt<float>());
        auto v16 = torch::randn({1, 4, 12}, brt_torch_opt<float>());
        auto qi16 = std::make_shared<Tensor<float>>(brt_to_int_shape(q16t));
        auto ki16 = std::make_shared<Tensor<float>>(brt_to_int_shape(k16t));
        auto vi16 = std::make_shared<Tensor<float>>(brt_to_int_shape(v16));
        brt_fill(qi16, q16t);
        brt_fill(ki16, k16t);
        brt_fill(vi16, v16);
        brt_upload(qi16, d);
        brt_upload(ki16, d);
        brt_upload(vi16, d);
        auto out16 = brt_make_out<float>({1, 2, 4, 4}, d);
        for (const char *spec : {"[0, 2, 4, 12]", "[4, 2, 4, 12]"}) {
            auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                                  {{"scale", "0.5"},
                                   {"num_heads", "2"},
                                   {"num_kv_heads", "2"},
                                   {"seq_major", "4"},
                                   {"v_combined", spec}},
                                  d);
            ASSERT_TRUE(op);
            EXPECT_THROW(op->onExecute({qi16, ki16, vi16}, {out16}, 0),
                         std::runtime_error);
        }
    }
    // Rank-4 V is not the combined form.
    {
        auto v4 = std::make_shared<Tensor<float>>(std::vector<int>{1, 4, 2, 8});
        brt_fill(v4, torch::randn({1, 4, 2, 8}, brt_torch_opt<float>()));
        brt_upload(v4, d);
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                              {{"scale", "0.35355339"},
                               {"num_heads", "2"},
                               {"num_kv_heads", "2"},
                               {"seq_major", "4"},
                               {"v_combined", "[0, 2, 8, 16]"}},
                              d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({qi, ki, v4}, {out}, 0), std::runtime_error);
    }
}

// The component form is only addressable in the seq_major, no-cache shape the
// converter's fold produces: seq_major is what places V's rows, and with a
// cache the fresh rows are also read at the native pitch by the copy half of
// the dispatch, which v_component does not touch. Accepting either would read
// the wrong rows with no other symptom.
TEST(BufferRankTest, AttentionVComponentRejectsCacheForm) {
    Dev d;
    // Q/K in the native rank-4 [B,H,S,D] form so that the pre-existing
    // seq_major/has_cache pair check is not what fires: the second case carries
    // has_cache and the first carries neither, and in both it is the
    // component-form guard that has to stop the op.
    auto qh = torch::randn({1, 2, 4, 8}, brt_torch_opt<float>());
    auto kh = torch::randn({1, 2, 4, 8}, brt_torch_opt<float>());
    auto vh = torch::randn({4, 3, 2, 8}, brt_torch_opt<float>());
    auto qi = std::make_shared<Tensor<float>>(brt_to_int_shape(qh));
    auto ki = std::make_shared<Tensor<float>>(brt_to_int_shape(kh));
    auto vi = std::make_shared<Tensor<float>>(brt_to_int_shape(vh));
    brt_fill(qi, qh);
    brt_fill(ki, kh);
    brt_fill(vi, vh);
    brt_upload(qi, d);
    brt_upload(ki, d);
    brt_upload(vi, d);
    auto out = brt_make_out<float>({1, 2, 4, 8}, d);
    for (const char *cache : {"0", "1"}) {
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                              {{"scale", "0.35355339"},
                               {"num_heads", "2"},
                               {"num_kv_heads", "2"},
                               {"has_cache", cache},
                               {"v_component", "2"}},
                              d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({qi, ki, vi}, {out}, 0), std::runtime_error);
    }
}

// ... and it is only addressable when the components are actually there: a V
// that is not rank-4, or whose C/head/dim axes disagree with K, is a wiring bug
// the op reports rather than silently reading some other slice.
TEST(BufferRankTest, AttentionVComponentRejectsShapeMismatch) {
    Dev d;
    auto qh = torch::randn({4, 2, 8}, brt_torch_opt<float>());
    auto kh = torch::randn({4, 2, 8}, brt_torch_opt<float>());
    auto qi = std::make_shared<Tensor<float>>(brt_to_int_shape(qh));
    auto ki = std::make_shared<Tensor<float>>(brt_to_int_shape(kh));
    brt_fill(qi, qh);
    brt_fill(ki, kh);
    brt_upload(qi, d);
    brt_upload(ki, d);
    auto out = brt_make_out<float>({1, 4, 2, 8}, d);
    // V is the plain rank-3 form: no component axis to read.
    auto vh3 = torch::randn({4, 2, 8}, brt_torch_opt<float>());
    auto v3 = std::make_shared<Tensor<float>>(brt_to_int_shape(vh3));
    brt_fill(v3, vh3);
    brt_upload(v3, d);
    // ... and a rank-4 one with only 2 components, asked for the third.
    auto vh2 = torch::randn({4, 2, 2, 8}, brt_torch_opt<float>());
    auto v2 = std::make_shared<Tensor<float>>(brt_to_int_shape(vh2));
    brt_fill(v2, vh2);
    brt_upload(v2, d);
    for (const auto &v : {v3, v2}) {
        auto op = brt_make_op(vkop::ops::OpType::ATTENTION, false,
                              {{"scale", "0.35355339"},
                               {"num_heads", "2"},
                               {"num_kv_heads", "2"},
                               {"seq_major", "1"},
                               {"v_component", "2"}},
                              d);
        ASSERT_TRUE(op);
        EXPECT_THROW(op->onExecute({qi, ki, v}, {out}, 0), std::runtime_error);
    }
}

// ---- Binary op under VKOP_GPU_SHAPE: SSBO dims + indirect dispatch ---------
//
// The Phase-3 execute_gpu_shape path (broadcast==2: dims read from bound
// shape SSBOs, grid computed on the GPU by the dispatch_from_shape pre-pass
// and consumed via vkCmdDispatchIndirect). This is the only vehicle that runs
// the path end-to-end: the LLM graph never hands a fp16-data binary op a
// shape_ssbo_ input (the int64 shape chain ops take the CPU path first), so
// an LLM A/B with the env flag set cannot reach it.
//
// One input is shape_ssbo_-only: its dims_ is a PLACEHOLDER (same element
// count as the real shape, different rank/layout — exactly what a Phase-4
// readback-retiring producer leaves behind) and the authoritative dims ride
// the SSBO. The other input keeps a CPU-known shape, which sizes the output
// buffer (the a_cpu/b_cpu branch heuristic; the real dims of the ssbo-only
// side must therefore fit inside the CPU side's shape, as scalar/row
// broadcasters do).
template <typename T>
bool brt_gpu_shape_indirect_case(const std::vector<int> &cpu_shape,
                                 bool ssbo_on_in0,
                                 const std::vector<int> &ssbo_real_shape,
                                 const std::vector<int> &ssbo_placeholder_shape,
                                 bool fp16) {
    Dev d;
    setenv("VKOP_GPU_SHAPE", "1", 1); // execute()'s gate reads it each run
    struct Unset {
        ~Unset() { unsetenv("VKOP_GPU_SHAPE"); }
    } unset;

    int total_ssbo = 1;
    for (int v : ssbo_real_shape)
        total_ssbo *= v;

    auto torch_cpu = torch::randn(
        std::vector<int64_t>(cpu_shape.begin(), cpu_shape.end()),
        brt_torch_opt<T>());
    auto torch_ssbo =
        torch::randn(std::vector<int64_t>{total_ssbo}, brt_torch_opt<T>());
    // Reference: the ssbo-only side broadcasts (right-aligned) inside the CPU
    // side's shape — the same constraint the a_cpu/b_cpu branch heuristic
    // assumes, since the output buffer is sized from the CPU side's shape.
    auto torch_out =
        torch_cpu +
        torch_ssbo.reshape(std::vector<int64_t>(ssbo_real_shape.begin(),
                                                ssbo_real_shape.end()));

    auto in0 = std::make_shared<Tensor<T>>(ssbo_on_in0
                                               ? ssbo_placeholder_shape
                                               : cpu_shape);
    brt_fill(in0, ssbo_on_in0 ? torch_ssbo : torch_cpu);
    brt_upload(in0, d);

    auto in1 = std::make_shared<Tensor<T>>(ssbo_on_in0 ? cpu_shape
                                                       : ssbo_placeholder_shape);
    brt_fill(in1, ssbo_on_in0 ? torch_cpu : torch_ssbo);
    brt_upload(in1, d);

    // Tag the ssbo-only side with its REAL dims as an int64 SSBO.
    auto &ssbo_side = ssbo_on_in0 ? in0 : in1;
    auto real_ssbo =
        brt_make_i64(std::vector<int64_t>(ssbo_real_shape.begin(),
                                          ssbo_real_shape.end()),
                     {static_cast<int>(ssbo_real_shape.size())});
    brt_upload_i64(real_ssbo, d);
    ssbo_side->set_shape_ssbo(
        std::dynamic_pointer_cast<vkop::VulkanBuffer>(
            real_ssbo->as_storage_buffer(d.dev)),
        static_cast<int>(ssbo_real_shape.size()));

    auto out = brt_make_out<T>(brt_to_int_shape(torch_out), d);
    auto op = brt_make_op(vkop::ops::OpType::ADD, fp16, {}, d);
    if (!op)
        return false;
    op->onExecute({in0, in1}, {out}, 0);
    brt_run_op(op.get(), d);
    out->copyToCPU(d.cmdpool);
    return brt_close_to_torch(out, torch_out);
}

TEST(BufferRankTest, BufferBinaryGpuShapeIndirect) {
    // in1 a shape_ssbo_-only scalar broadcaster whose placeholder rank
    // differs from the real rank. fp32 and fp16 (the fp16 run exercises the
    // pre-pass's divisor=2 word grid: 8 halves → 4 words → 1 group).
    EXPECT_TRUE(brt_gpu_shape_indirect_case<float>(
        {1, 4}, /*ssbo_on_in0=*/false, {1, 1}, {1}, false));
    EXPECT_TRUE(brt_gpu_shape_indirect_case<uint16_t>(
        {1, 8}, false, {1, 1}, {1}, true));
    // SSBO on in0 instead (a_cpu=false → the b_cpu branch sizes the output
        // from in1's CPU shape); the placeholder [1] lies about the rank
    // (1 vs the real rank 2, same element count).
    EXPECT_TRUE(brt_gpu_shape_indirect_case<float>(
        {1, 4}, /*ssbo_on_in0=*/true, {1, 1}, {1}, false));
    // Rank-4: the shape SSBO loaders read exactly out-rank entries.
    EXPECT_TRUE(brt_gpu_shape_indirect_case<float>(
        {1, 1, 1, 4}, false, {1, 1, 1, 1}, {1}, false));
}

} // namespace
