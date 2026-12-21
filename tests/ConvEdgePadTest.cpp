// Copyright 2026 @junka
// Edge-padding folded into Conv / ConvTranspose (`pad_mode = 1`).
//
// The converter's fold_edge_pad pass turns
//   Pad(x, mode=edge, spatial pads [b..., e...]) -> Conv / ConvTranspose
// into the op itself: `pad_mode=1` plus the Pad's own spatial pads in `pads`.
// The kernels then treat out-of-range taps as reading the clamped border.
//
// The numeric reference is built the way ONNX defines it: replicate-pad the
// input, then run the plain op with zero padding. torch's
// replication_pad1d/2d expresses the pad (its argument is the reverse of
// ONNX's [begin..., end...]), and the conv/conv_transpose references are the
// plain ops at padding 0. A kernel that clamps the OUTPUT index (the easy
// mistake — only right for symmetric pads of stride 1) fails the asymmetric
// and strided rows immediately.
//
// Rows:
//   * Conv buffer: 1-D and 2-D, fp32 + fp16, asymmetric begin/end, stride > 1,
//     dilation > 1, groups, 1x1, and a shape that would normally take the
//     register-blocked / implicit-GEMM fast paths (host must gate them off);
//   * Conv image: 2-D, packed (transpose=1, pack=1) weights as ConvWeightLayout
//     writes them for rank 4, asymmetric pads, fp32 + fp16;
//   * ConvTranspose buffer: 1-D and 2-D, stride > 1 (the VAE upsampler shape),
//     asymmetric begin/end, depthwise (groups == IC, BigVGAN's case), fp32 +
//     fp16;
//   * the zero-pad edge mode equals the plain pad-0 op.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/Tensor.hpp"
#include "include/logger.hpp"
#include "ops/Conv2d.hpp"
#include "ops/OperatorFactory.hpp"
#include "ops/Ops.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

using vkop::core::Tensor;

namespace {

struct EpDev {
    std::shared_ptr<vkop::VulkanDevice> dev;
    std::shared_ptr<vkop::VulkanCommandPool> cmdpool;
    EpDev() {
        if (!vkop::tests::TestEnv::is_initialized())
            vkop::tests::TestEnv::initialize();
        dev = vkop::tests::TestEnv::get_device();
        cmdpool = vkop::tests::TestEnv::get_command_pool();
    }
};

std::vector<int> ep_shape_of(const torch::Tensor &t) {
    std::vector<int> s;
    for (auto d : t.sizes()) s.push_back(static_cast<int>(d));
    return s;
}

template <typename T>
std::shared_ptr<Tensor<T>> ep_make(const torch::Tensor &src) {
    auto t = std::make_shared<Tensor<T>>(ep_shape_of(src));
    auto flat = src.cpu().contiguous().flatten();
    std::vector<T> v;
    v.reserve(flat.numel());
    if constexpr (std::is_same_v<T, uint16_t>) {
        flat = flat.to(torch::kFloat16);
        const auto *p =
            reinterpret_cast<const uint16_t *>(flat.data_ptr<at::Half>());
        v.assign(p, p + flat.numel());
    } else {
        flat = flat.to(torch::kFloat32);
        const auto *p = flat.data_ptr<float>();
        v.assign(p, p + flat.numel());
    }
    t->fillToCPU(v);
    return t;
}

template <typename T>
void ep_upload(std::shared_ptr<Tensor<T>> &t, EpDev &d) {
    t->as_storage_buffer(d.dev);
    t->copyToGPU(d.cmdpool);
}

void ep_run(vkop::ops::Operator *op, EpDev &d) {
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(d.dev->getComputeQueue(), info);
    cmd->wait();
    d.dev->wait_all_done();
}

template <typename T>
bool ep_close(const std::shared_ptr<Tensor<T>> &got, const torch::Tensor &want,
              bool fp16) {
    auto flat = want.cpu().contiguous().flatten();
    if (got->num_elements() != static_cast<int>(flat.numel())) {
        LOG_ERROR("edge-pad: output has %d elems, reference %lld",
                  got->num_elements(), static_cast<long long>(flat.numel()));
        return false;
    }
    const float rtol = fp16 ? 0.02F : 0.01F;
    const float atol = fp16 ? 0.02F : 0.002F;
    for (int i = 0; i < got->num_elements(); ++i) {
        float g = 0.0F;
        if constexpr (std::is_same_v<T, uint16_t>) {
            g = vkop::core::ITensor::fp16_to_fp32((*got)[i]);
        } else {
            g = (*got)[i];
        }
        const float e = flat.accessor<float, 1>()[i];
        const float thr = std::max(std::abs(e) * rtol, atol);
        if (std::isnan(g) || std::abs(g - e) > thr) {
            LOG_ERROR("edge-pad mismatch at %d: got %f want %f (thr %f)", i, g,
                      e, thr);
            return false;
        }
    }
    return true;
}

std::vector<int64_t> ep_i64(const std::vector<int> &v) {
    return std::vector<int64_t>(v.begin(), v.end());
}

std::string ep_list(const std::vector<int> &v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        s += std::to_string(v[i]);
        if (i + 1 < v.size()) s += ", ";
    }
    return s + "]";
}

// Replicate-pad x the way ONNX Pad(mode=edge) does for spatial axes:
// `pads` is [spatial begin..., spatial end...] and rank is 3 or 4.
torch::Tensor ep_replicate_pad(const torch::Tensor &x,
                               const std::vector<int> &sp_pads) {
    if (x.dim() == 4) {
        const int hb = sp_pads[0];
        const int wb = sp_pads[1];
        const int he = sp_pads[2];
        const int we = sp_pads[3];
        // torch padding is (left, right, top, bottom, ...).
        return torch::replication_pad2d(
            x, torch::IntArrayRef({wb, we, hb, he}));
    }
    const int lb = sp_pads[0];
    const int le = sp_pads[1];
    return torch::replication_pad1d(x, torch::IntArrayRef({lb, le}));
}

// ---- Conv helpers ---------------------------------------------------------

template <typename T>
bool ep_conv_run(const torch::Tensor &x, const torch::Tensor &w,
                 const torch::Tensor &bias, bool with_bias,
                 const std::unordered_map<std::string, std::string> &attrs,
                 bool backend_buffer, const torch::Tensor &want, bool fp16) {
    EpDev d;
    auto op = vkop::ops::create_from_type(vkop::ops::OpType::CONV2D,
                                          fp16 ? 1 : 0, 0, backend_buffer);
    if (!op) {
        LOG_ERROR("edge-pad conv: create_from_type returned null");
        return false;
    }
    op->set_runtime_device(d.dev, d.cmdpool);
    op->setAttribute(attrs);

    auto xin = ep_make<T>(x);
    auto wt = ep_make<T>(w);
    if (backend_buffer) {
        ep_upload(xin, d);
        ep_upload(wt, d);
    } else {
        xin->as_input_image(d.dev, nullptr);
        xin->copyToGPU(d.cmdpool);
        // Rank-4 weights written by ConvWeightLayoutPass carry transpose=1 and
        // pack=1; mirror those flags on the tensor so the shader addressing
        // matches the attribute set.
        if (attrs.count("weight_transpose") && attrs.at("weight_transpose") == "1")
            wt->set_transpose();
        if (attrs.count("weight_pack") && attrs.at("weight_pack") == "1")
            wt->set_pack();
        wt->as_input_image(d.dev, nullptr, false, true);
        wt->copyToGPU(d.cmdpool);
    }

    std::vector<std::shared_ptr<vkop::core::ITensor>> inputs{xin, wt};
    std::shared_ptr<Tensor<T>> bi;
    if (with_bias) {
        bi = ep_make<T>(bias);
        if (backend_buffer) {
            ep_upload(bi, d);
        } else {
            bi->as_uniform_bufferview(d.dev);
            bi->copyToGPU(d.cmdpool);
        }
        inputs.push_back(bi);
    }

    auto out = std::make_shared<Tensor<T>>(ep_shape_of(want));
    if (backend_buffer) {
        out->as_storage_buffer(d.dev);
        out->toGPU();
    }
    // Image output: the op's own onExecute creates the output image and
    // records its layout transition into the command buffer it has begun.
    // Pre-creating it here with a fresh, never-begun command buffer called
    // vkCmdPipelineBarrier on an unrecorded command buffer, which crashed
    // inside the NVIDIA driver on this path.
    op->onExecute(inputs, {out}, 0);
    ep_run(op.get(), d);
    out->copyToCPU(d.cmdpool);
    return ep_close(out, want, fp16);
}

// One Conv row. `ref` receives the already replicate-padded input and the
// weight/bias; it runs the plain op at padding 0.
using EpConvRef = std::function<torch::Tensor(
    const torch::Tensor &, const torch::Tensor &, const torch::Tensor &)>;

bool ep_conv_case(const std::vector<int> &x_shape,
                  const std::vector<int> &w_shape, int groups, bool fp16,
                  const std::vector<int> &sp_pads,
                  const std::vector<std::pair<std::string, std::string>> &extra,
                  const EpConvRef &ref, bool backend_buffer) {
    torch::manual_seed(20261217);
    auto i64 = [](const std::vector<int> &v) {
        return std::vector<int64_t>(v.begin(), v.end());
    };
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    auto x = torch::randn(i64(x_shape), opts);
    auto w = torch::randn(i64(w_shape), opts);
    // Conv weight is [OC, IC/group, ...]; bias is [OC].
    auto bias = torch::randn(std::vector<int64_t>{w_shape[0]}, opts);
    if (fp16) {
        x = x.to(torch::kFloat16).to(torch::kFloat32);
        w = w.to(torch::kFloat16).to(torch::kFloat32);
        bias = bias.to(torch::kFloat16).to(torch::kFloat32);
    }
    auto want = ref(ep_replicate_pad(x, sp_pads), w, bias);

    std::unordered_map<std::string, std::string> attrs;
    attrs["pads"] = ep_list(sp_pads);
    attrs["pad_mode"] = "1";
    attrs["group"] = std::to_string(groups);
    for (const auto &kv : extra) attrs[kv.first] = kv.second;

    return fp16 ? ep_conv_run<uint16_t>(x, w, bias, true, attrs,
                                        backend_buffer, want, true)
                : ep_conv_run<float>(x, w, bias, true, attrs, backend_buffer,
                                     want, false);
}

// Plain conv at padding 0 (the reference after the replicate pad).
EpConvRef ep_conv_ref_1d(const std::vector<int> &stride,
                         const std::vector<int> &dil, int groups) {
    return [=](const torch::Tensor &x, const torch::Tensor &w,
               const torch::Tensor &b) {
        return torch::conv1d(x, w, b, torch::IntArrayRef(ep_i64(stride)),
                             torch::IntArrayRef({0}), torch::IntArrayRef(ep_i64(dil)),
                             groups);
    };
}
EpConvRef ep_conv_ref_2d(const std::vector<int> &stride,
                         const std::vector<int> &dil, int groups) {
    return [=](const torch::Tensor &x, const torch::Tensor &w,
               const torch::Tensor &b) {
        return torch::conv2d(x, w, b, torch::IntArrayRef(ep_i64(stride)),
                             torch::IntArrayRef({0, 0}),
                             torch::IntArrayRef(ep_i64(dil)), groups);
    };
}

// ---- ConvTranspose helpers -----------------------------------------------

template <typename T>
bool ep_ct_run(const torch::Tensor &x, const torch::Tensor &w,
               const torch::Tensor &bias, bool with_bias,
               const std::unordered_map<std::string, std::string> &attrs,
               const torch::Tensor &want, bool fp16) {
    EpDev d;
    auto op = vkop::ops::create_from_type(vkop::ops::OpType::CONVTRANSPOSE,
                                          fp16 ? 1 : 0, 0,
                                          /*backend_buffer=*/true);
    if (!op) {
        LOG_ERROR("edge-pad CT: create_from_type returned null");
        return false;
    }
    op->set_runtime_device(d.dev, d.cmdpool);
    op->setAttribute(attrs);

    auto xin = ep_make<T>(x);
    auto wt = ep_make<T>(w);
    ep_upload(xin, d);
    ep_upload(wt, d);

    std::vector<std::shared_ptr<vkop::core::ITensor>> inputs{xin, wt};
    std::shared_ptr<Tensor<T>> bi;
    if (with_bias) {
        bi = ep_make<T>(bias);
        ep_upload(bi, d);
        inputs.push_back(bi);
    }

    auto out = std::make_shared<Tensor<T>>(ep_shape_of(want));
    out->as_storage_buffer(d.dev);
    out->toGPU();
    op->onExecute(inputs, {out}, 0);
    ep_run(op.get(), d);
    out->copyToCPU(d.cmdpool);
    return ep_close(out, want, fp16);
}

bool ep_ct_case(const std::vector<int> &x_shape,
                const std::vector<int> &w_shape, int groups, bool fp16,
                const std::vector<int> &sp_pads,
                const std::vector<std::pair<std::string, std::string>> &extra,
                const EpConvRef &ref) {
    torch::manual_seed(20261218);
    auto i64 = [](const std::vector<int> &v) {
        return std::vector<int64_t>(v.begin(), v.end());
    };
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    auto x = torch::randn(i64(x_shape), opts);
    auto w = torch::randn(i64(w_shape), opts);
    // ConvTranspose weight is [IC, OC/group, ...]; bias is [OC] = OCG * groups.
    auto bias =
        torch::randn(std::vector<int64_t>{w_shape[1] * groups}, opts);
    if (fp16) {
        x = x.to(torch::kFloat16).to(torch::kFloat32);
        w = w.to(torch::kFloat16).to(torch::kFloat32);
        bias = bias.to(torch::kFloat16).to(torch::kFloat32);
    }
    // Edge pad before a transposed conv = replicate-pad the INPUT, then run
    // the plain transposed conv with zero padding and no output crop.
    auto want = ref(ep_replicate_pad(x, sp_pads), w, bias);

    std::unordered_map<std::string, std::string> attrs;
    attrs["pads"] = ep_list(sp_pads);
    attrs["pad_mode"] = "1";
    attrs["group"] = std::to_string(groups);
    for (const auto &kv : extra) attrs[kv.first] = kv.second;

    return fp16 ? ep_ct_run<uint16_t>(x, w, bias, true, attrs, want, true)
                : ep_ct_run<float>(x, w, bias, true, attrs, want, false);
}

EpConvRef ep_ct_ref_1d(const std::vector<int> &stride,
                       const std::vector<int> &dil, int groups,
                       const std::vector<int> &out_pad = {0}) {
    return [=](const torch::Tensor &x, const torch::Tensor &w,
               const torch::Tensor &b) {
        return torch::conv_transpose1d(
            x, w, b, torch::IntArrayRef(ep_i64(stride)), torch::IntArrayRef({0}),
            torch::IntArrayRef(ep_i64(out_pad)), groups,
            torch::IntArrayRef(ep_i64(dil)));
    };
}
EpConvRef ep_ct_ref_2d(const std::vector<int> &stride,
                       const std::vector<int> &dil, int groups,
                       const std::vector<int> &out_pad = {0, 0}) {
    return [=](const torch::Tensor &x, const torch::Tensor &w,
               const torch::Tensor &b) {
        return torch::conv_transpose2d(
            x, w, b, torch::IntArrayRef(ep_i64(stride)), torch::IntArrayRef({0, 0}),
            torch::IntArrayRef(ep_i64(out_pad)), groups,
            torch::IntArrayRef(ep_i64(dil)));
    };
}

// ---- Conv rows -----------------------------------------------------------

void ep_conv_rows(bool fp16) {
    // 1-D, asymmetric begin/end, stride 2, kernel 12: the VAE upsampler shape
    // (groups 512 out, groups 1 in; here a smaller depthwise-ish pair).
    {
        const std::vector<int> sp{5, 6};
        EXPECT_TRUE(ep_conv_case(
            {1, 8, 13}, {8, 1, 12}, /*groups=*/8, fp16, sp,
            {{"strides", ep_list({2})}, {"kernel_shape", ep_list({12})},
             {"dilations", ep_list({1})}},
            ep_conv_ref_1d({2}, {1}, 8), /*backend_buffer=*/true));
    }
    // 1-D grouped with dilation > 1 and stride 1, begin != end.
    {
        const std::vector<int> sp{2, 1};
        EXPECT_TRUE(ep_conv_case(
            {2, 4, 9}, {6, 2, 5}, /*groups=*/2, fp16, sp,
            {{"strides", ep_list({1})}, {"kernel_shape", ep_list({5})},
             {"dilations", ep_list({2})}},
            ep_conv_ref_1d({1}, {2}, 2), /*backend_buffer=*/true));
    }
    // 1-D kernel 1 (the conv1x1 image fast path is 2-D only; buffer element
    // path here) with big asymmetric pad.
    {
        const std::vector<int> sp{3, 0};
        EXPECT_TRUE(ep_conv_case(
            {1, 3, 7}, {4, 3, 1}, /*groups=*/1, fp16, sp,
            {{"strides", ep_list({1})}, {"kernel_shape", ep_list({1})},
             {"dilations", ep_list({1})}},
            ep_conv_ref_1d({1}, {1}, 1), /*backend_buffer=*/true));
    }
    // 2-D, asymmetric per axis, stride (2,1), groups 2, dilation (1,2).
    {
        const std::vector<int> sp{1, 2, 2, 0};
        EXPECT_TRUE(ep_conv_case(
            {1, 4, 6, 7}, {6, 2, 3, 3}, /*groups=*/2, fp16, sp,
            {{"strides", ep_list({2, 1})}, {"kernel_shape", ep_list({3, 3})},
             {"dilations", ep_list({1, 2})}},
            ep_conv_ref_2d({2, 1}, {1, 2}, 2), /*backend_buffer=*/true));
    }
    // 2-D 3x3 stride-1 group 1 on a wide row: would take the register-blocked
    // path with pad_mode=0 (OW >= 8); the host must gate it off and the element
    // path's edge clamp must match.
    {
        const std::vector<int> sp{1, 1, 1, 1};
        EXPECT_TRUE(ep_conv_case(
            {1, 2, 6, 12}, {3, 2, 3, 3}, /*groups=*/1, fp16, sp,
            {{"strides", ep_list({1, 1})}, {"kernel_shape", ep_list({3, 3})},
             {"dilations", ep_list({1, 1})}},
            ep_conv_ref_2d({1, 1}, {1, 1}, 1), /*backend_buffer=*/true));
    }
    // 2-D 3x3 stride-1 group 1 on a 16x16 with 32 output channels: would take
    // the implicit-GEMM route with pad_mode=0; gated off, must still match.
    {
        const std::vector<int> sp{1, 1, 1, 1};
        EXPECT_TRUE(ep_conv_case(
            {1, 4, 16, 16}, {32, 4, 3, 3}, /*groups=*/1, fp16, sp,
            {{"strides", ep_list({1, 1})}, {"kernel_shape", ep_list({3, 3})},
             {"dilations", ep_list({1, 1})}},
            ep_conv_ref_2d({1, 1}, {1, 1}, 1), /*backend_buffer=*/true));
    }
}

// Image-backend Conv rows. Rank 4, weights carry ConvWeightLayout's
// transpose/pack flags so the image addressing is the one real models use.
void ep_conv_image_rows(bool fp16) {
    // 3x3 with asymmetric beginning/end pads.
    {
        const std::vector<int> sp{1, 2, 2, 1};
        EXPECT_TRUE(ep_conv_case(
            {1, 4, 6, 7}, {8, 4, 3, 3}, /*groups=*/1, fp16, sp,
            {{"strides", ep_list({1, 1})}, {"kernel_shape", ep_list({3, 3})},
             {"dilations", ep_list({1, 1})}, {"weight_transpose", "1"},
             {"weight_pack", "1"}},
            ep_conv_ref_2d({1, 1}, {1, 1}, 1), /*backend_buffer=*/false));
    }
    // 1x1 packed weight (the image conv1x1 fast path) with edge pads and
    // stride 1: out-of-range source columns/rows clamp to the border.
    {
        const std::vector<int> sp{2, 1, 0, 2};
        EXPECT_TRUE(ep_conv_case(
            {1, 4, 5, 6}, {8, 4, 1, 1}, /*groups=*/1, fp16, sp,
            {{"strides", ep_list({1, 1})}, {"kernel_shape", ep_list({1, 1})},
             {"dilations", ep_list({1, 1})}, {"weight_transpose", "1"},
             {"weight_pack", "1"}},
            ep_conv_ref_2d({1, 1}, {1, 1}, 1), /*backend_buffer=*/false));
    }
}

// ---- ConvTranspose rows --------------------------------------------------

void ep_ct_rows(bool fp16) {
    // 1-D upsampler: stride 2, kernel 12, depthwise (groups == IC), symmetric
    // edge pads — the exact BigVGAN/VAE shape family.
    {
        const std::vector<int> sp{5, 5};
        const int C = 8;
        EXPECT_TRUE(ep_ct_case(
            {1, C, 9}, {C, 1, 12}, /*groups=*/C, fp16, sp,
            {{"strides", ep_list({2})}, {"output_padding", ep_list({0})},
             {"dilations", ep_list({1})}},
            ep_ct_ref_1d({2}, {1}, C)));
    }
    // 1-D asymmetric begin/end, stride 3, dilation 2, grouped.
    {
        const std::vector<int> sp{1, 4};
        EXPECT_TRUE(ep_ct_case(
            {1, 4, 7}, {4, 3, 3}, /*groups=*/2, fp16, sp,
            {{"strides", ep_list({3})}, {"output_padding", ep_list({0})},
             {"dilations", ep_list({2})}},
            ep_ct_ref_1d({3}, {2}, 2)));
    }
    // 2-D symmetric, stride 2, output_padding 1, groups 2.
    {
        const std::vector<int> sp{1, 2, 1, 2};
        EXPECT_TRUE(ep_ct_case(
            {1, 4, 4, 5}, {4, 2, 3, 3}, /*groups=*/2, fp16, sp,
            {{"strides", ep_list({2, 2})}, {"output_padding", ep_list({1, 1})},
             {"dilations", ep_list({1, 1})}},
            ep_ct_ref_2d({2, 2}, {1, 1}, 2, {1, 1})));
    }
    // 2-D asymmetric with stride 1 and dilation (1,2).
    {
        const std::vector<int> sp{2, 1, 0, 3};
        EXPECT_TRUE(ep_ct_case(
            {1, 3, 5, 6}, {3, 4, 3, 3}, /*groups=*/1, fp16, sp,
            {{"strides", ep_list({1, 1})}, {"output_padding", ep_list({0, 0})},
             {"dilations", ep_list({1, 2})}},
            ep_ct_ref_2d({1, 1}, {1, 2}, 1, {0, 0})));
    }
}

// Output crop (out_crop, folded from a following Slice): the kernel computes
// the natural edge-padded transposed conv and writes only the uncropped
// window [begin, natural - end).
void ep_ct_crop_rows(bool fp16) {
    // Audio VAE upsampler shape: stride 2, kernel 12, edge pad 5, crop 15:15.
    {
        const std::vector<int> sp{5, 5};
        const int C = 8;
        auto ref = [C](const torch::Tensor &x, const torch::Tensor &w,
                       const torch::Tensor &b) {
            auto full = torch::conv_transpose1d(
                x, w, b, torch::IntArrayRef({2}), torch::IntArrayRef({0}),
                torch::IntArrayRef({0}), C, torch::IntArrayRef({1}));
            return full.index({torch::indexing::Slice(),
                               torch::indexing::Slice(),
                               torch::indexing::Slice(15, full.size(2) - 15)});
        };
        EXPECT_TRUE(ep_ct_case(
            {1, C, 9}, {C, 1, 12}, /*groups=*/C, fp16, sp,
            {{"strides", ep_list({2})}, {"output_padding", ep_list({0})},
             {"dilations", ep_list({1})}, {"out_crop", ep_list({15, 15})}},
            ref));
    }
    // 2-D asymmetric crop on both axes, stride 1, no edge pads (only crop).
    {
        auto ref = [](const torch::Tensor &x, const torch::Tensor &w,
                      const torch::Tensor &b) {
            auto full = torch::conv_transpose2d(
                x, w, b, torch::IntArrayRef({1, 1}), torch::IntArrayRef({0, 0}),
                torch::IntArrayRef({0, 0}), 1, torch::IntArrayRef({1, 1}));
            return full.index({torch::indexing::Slice(),
                               torch::indexing::Slice(),
                               torch::indexing::Slice(1, full.size(2) - 2),
                               torch::indexing::Slice(2, full.size(3) - 1)});
        };
        torch::manual_seed(20261218);
        auto opts = torch::TensorOptions().dtype(torch::kFloat32);
        auto x = torch::randn({1, 3, 5, 6}, opts);
        auto w = torch::randn({3, 4, 3, 3}, opts);
        auto bias = torch::randn({4}, opts);
        if (fp16) {
            x = x.to(torch::kFloat16).to(torch::kFloat32);
            w = w.to(torch::kFloat16).to(torch::kFloat32);
            bias = bias.to(torch::kFloat16).to(torch::kFloat32);
        }
        auto want = ref(x, w, bias);
        std::unordered_map<std::string, std::string> attrs{
            {"strides", ep_list({1, 1})},
            {"pads", ep_list({0, 0, 0, 0})},
            {"output_padding", ep_list({0, 0})},
            {"dilations", ep_list({1, 1})},
            {"out_crop", ep_list({1, 2, 2, 1})}};
        EXPECT_TRUE(fp16 ? ep_ct_run<uint16_t>(x, w, bias, true, attrs, want,
                                               true)
                         : ep_ct_run<float>(x, w, bias, true, attrs, want,
                                            false));
    }
}

// pad_mode=1 with a zero pads list is the plain op (the fold pass never emits
// it — it rejects all-zero pads — but the kernels' edge branch must agree with
// the ordinary pad-0 path when there is nothing to clamp).
TEST(ConvEdgePadTest, ZeroPadsIsPlainOp) {
    torch::manual_seed(7);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    auto x = torch::randn({1, 2, 5}, opts);
    auto w = torch::randn({3, 2, 3}, opts);
    auto b = torch::randn({3}, opts);
    auto plain = torch::conv1d(x, w, b, torch::IntArrayRef({1}),
                               torch::IntArrayRef({0}), torch::IntArrayRef({1}),
                               1);
    EpDev d;
    auto op = vkop::ops::create_from_type(vkop::ops::OpType::CONV2D, 0, 0,
                                          /*backend_buffer=*/true);
    ASSERT_NE(op, nullptr);
    op->set_runtime_device(d.dev, d.cmdpool);
    op->setAttribute({{"pads", "[0, 0]"}, {"pad_mode", "1"},
                      {"strides", "[1]"}, {"group", "1"}});
    auto xin = ep_make<float>(x);
    auto wt = ep_make<float>(w);
    auto bi = ep_make<float>(b);
    ep_upload(xin, d);
    ep_upload(wt, d);
    ep_upload(bi, d);
    auto out = std::make_shared<Tensor<float>>(ep_shape_of(plain));
    out->as_storage_buffer(d.dev);
    out->toGPU();
    op->onExecute({xin, wt, bi}, {out}, 0);
    ep_run(op.get(), d);
    out->copyToCPU(d.cmdpool);
    EXPECT_TRUE(ep_close(out, plain, false));
}

// A 1-D Conv's pads are [w_begin, w_end]. The non-edge path used to read only
// pads[0] and assume a symmetric pad, so an asymmetric list produced the wrong
// out_width.
TEST(ConvEdgePadTest, AsymmetricPadsOneDimensional) {
    torch::manual_seed(11);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    auto x = torch::randn({1, 2, 6}, opts);
    auto w = torch::randn({3, 2, 3}, opts);
    auto b = torch::randn({3}, opts);
    auto padded = torch::constant_pad_nd(x, {2, 0}, 0.0);
    auto want = torch::conv1d(padded, w, b, torch::IntArrayRef({1}),
                              torch::IntArrayRef({0}), torch::IntArrayRef({1}),
                              1);
    EpDev d;
    auto op = vkop::ops::create_from_type(vkop::ops::OpType::CONV2D, 0, 0,
                                          /*backend_buffer=*/true);
    ASSERT_NE(op, nullptr);
    op->set_runtime_device(d.dev, d.cmdpool);
    op->setAttribute({{"pads", "[2, 0]"}, {"strides", "[1]"}, {"group", "1"}});
    auto xin = ep_make<float>(x);
    auto wt = ep_make<float>(w);
    auto bi = ep_make<float>(b);
    ep_upload(xin, d);
    ep_upload(wt, d);
    ep_upload(bi, d);
    auto out = std::make_shared<Tensor<float>>(ep_shape_of(want));
    out->as_storage_buffer(d.dev);
    out->toGPU();
    op->onExecute({xin, wt, bi}, {out}, 0);
    ep_run(op.get(), d);
    out->copyToCPU(d.cmdpool);
    EXPECT_TRUE(ep_close(out, want, false));
}

} // namespace

// Conv buffer rows.
TEST(ConvEdgePadTest, ConvBufferFp32) { ep_conv_rows(false); }
TEST(ConvEdgePadTest, ConvBufferFp16) { ep_conv_rows(true); }

// Conv image rows (need a device with image support; skip otherwise).
TEST(ConvEdgePadTest, ConvImageFp32) {
    EpDev d;
    if (!d.dev->is_support_images()) {
        GTEST_SKIP() << "device has no image support";
    }
    ep_conv_image_rows(false);
}
TEST(ConvEdgePadTest, ConvImageFp16) {
    EpDev d;
    if (!d.dev->is_support_images()) {
        GTEST_SKIP() << "device has no image support";
    }
    ep_conv_image_rows(true);
}

// ConvTranspose rows.
TEST(ConvEdgePadTest, ConvTransposeFp32) { ep_ct_rows(false); }
TEST(ConvEdgePadTest, ConvTransposeFp16) { ep_ct_rows(true); }
TEST(ConvEdgePadTest, ConvTransposeCropFp32) { ep_ct_crop_rows(false); }
TEST(ConvEdgePadTest, ConvTransposeCropFp16) { ep_ct_crop_rows(true); }
