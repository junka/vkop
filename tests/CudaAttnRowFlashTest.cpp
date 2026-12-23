// Copyright 2026 @junka
// CUDA attention row / flash / paged / cache-less / fp8 / replay coverage.
//
// The original CUDA decode route (BufferRankTest.AttentionCudaDecodeRoute)
// pinned S == 1, contiguous fp16 cache, rep 2, D 128. The generalized route
// (ops/Attention.hpp try_cuda_decode -> core/CudaBridge -> attn_decode_f16.cu)
// serves whole q_seq attention rows as well:
//
//   * cache-less fp16 Q/K/V: S > 1 uses the tiled `flash` entry when flash is
//     enabled and the CUDA kernel has it, otherwise the row entry.
//   * cache form with present == past (inplace), contiguous or paged pool.
//   * fp8 E4M3 operands (no cache) via the MODE 2 entry; fp8 cache decode via
//     MODE 1.
//   * split-KV folds inside one launch (per-row counters), so a long history
//     is exact with many splits and never launches a second combine kernel.
//
// Every test asserts the route tag so a silent Vulkan fallback cannot pass the
// numeric checks (the Vulkan kernels are correct too).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/CudaBridge.hpp"
#include "core/DType.hpp"
#include "core/Tensor.hpp"
#include "ops/OperatorFactory.hpp"
#include "setup.hpp"

#include <gtest/gtest.h>

namespace cuda_attn_ns {

using vkop::core::ElemKind;
using vkop::core::ITensor;
using vkop::core::Tensor;
using vkop::ops::OpType;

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

bool cuda_attn_ok(Env &e, int H, int Hkv, int L, int D = 128) {
    return vkop::cuda::attn_decode_eligible(e.dev.get(), H, Hkv, L, D);
}

void fill_half(const std::shared_ptr<Tensor<uint16_t>> &t,
               const torch::Tensor &tt) {
    auto flat = tt.cpu().contiguous().flatten();
    if (flat.scalar_type() != at::kHalf) flat = flat.to(at::kHalf);
    const auto *p =
        reinterpret_cast<const uint16_t *>(flat.data_ptr<at::Half>());
    t->fillToCPU(std::vector<uint16_t>(p, p + flat.numel()));
}

void upload_half(std::shared_ptr<Tensor<uint16_t>> &t, Env &e) {
    t->as_storage_buffer(e.dev);
    t->copyToGPU(e.cmdpool);
}

std::shared_ptr<Tensor<uint16_t>> out_half(const std::vector<int> &shape,
                                           Env &e) {
    auto t = std::make_shared<Tensor<uint16_t>>(shape);
    t->as_storage_buffer(e.dev);
    t->toGPU();
    return t;
}

void submit(Env &e, vkop::ops::Operator *op) {
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    vkop::VulkanCommandBuffer::submit(e.dev->getComputeQueue(), info);
    cmd->wait();
    e.dev->wait_all_done();
}

std::unique_ptr<vkop::ops::Operator>
make_op(Env &e, bool fp16,
        const std::unordered_map<std::string, std::string> &a) {
    auto op = vkop::ops::create_from_type(OpType::ATTENTION, fp16 ? 1 : 0, 0,
                                          /*backend_buffer=*/true);
    op->set_runtime_device(e.dev, e.cmdpool);
    if (!a.empty()) op->setAttribute(a);
    return op;
}

// fp32 reference in native [1,H,S,D] from native [1,H,S,D] Q/K/V.
torch::Tensor ref_attn(const torch::Tensor &q, const torch::Tensor &k,
                       const torch::Tensor &v, int H, int Hkv, int S, int kv,
                       int D, float scale, bool causal,
                       const torch::Tensor &mask = torch::Tensor()) {
    using torch::indexing::Slice;
    const int rep = H / Hkv;
    auto qf = q.to(torch::kFloat32);
    auto kf = k.to(torch::kFloat32);
    auto vf = v.to(torch::kFloat32);
    auto yf = torch::zeros({1, H, S, D}, torch::kFloat32);
    for (int g = 0; g < Hkv; ++g) {
        auto Qg =
            qf.index({Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()});
        auto Kg = kf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
        auto Vg = vf.index({Slice(), g, Slice(0, kv), Slice()}).unsqueeze(1);
        auto sc = torch::matmul(Qg, Kg.transpose(-1, -2)) * scale;
        if (mask.defined())
            sc = sc + mask.to(torch::kFloat32)
                         .index({Slice(), 0, Slice(), Slice(0, kv)})
                         .unsqueeze(1);
        if (causal) {
            auto j = torch::arange(kv, torch::kFloat32);
            auto pos = torch::arange(S, torch::kFloat32) + float(kv - S);
            auto allow = j.unsqueeze(0) <= pos.unsqueeze(1);
            sc = sc.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e30f);
        }
        auto p = torch::softmax(sc, -1);
        yf.index_put_({Slice(), Slice(g * rep, (g + 1) * rep), Slice(), Slice()},
                      torch::matmul(p, Vg));
    }
    return yf;
}

float max_abs_diff(const std::shared_ptr<Tensor<uint16_t>> &y,
                   const torch::Tensor &ref) {
    auto rf = ref.to(torch::kFloat32).contiguous().flatten();
    auto yf = torch::from_blob(const_cast<uint16_t *>(y->data().data()),
                               {y->num_elements()}, torch::kFloat16)
                  .to(torch::kFloat32);
    return (yf - rf).abs().max().item<float>();
}

// Cache-less fp16 flash/row. S > 1 goes to the tiled flash entry; `flash=0`
// pins the row entry. Exercises causal, additive mask, per-operand seq_major,
// and a multi-tile S so the BR=16 tiles and split-K both run.
TEST(CudaAttnRowFlash, CachelessFlashAndRow) {
    Env e;
    const int H = 16, Hkv = 8, D = 128, rep = H / Hkv;
    (void)rep;
    if (!cuda_attn_ok(e, H, Hkv, 512)) {
        GTEST_SKIP() << "no CUDA kernel launch / attention kernel";
    }
    const float scale = 1.0f / std::sqrt(float(D));
    auto opt = torch::TensorOptions().dtype(torch::kFloat16);

    auto run = [&](int S, int kv, bool causal, bool use_mask, bool flash,
                   int seq_rank, const char *want_tag) {
        auto q = torch::randn({1, H, S, D}, opt);
        auto k = torch::randn({1, Hkv, kv, D}, opt);
        auto v = torch::randn({1, Hkv, kv, D}, opt);
        torch::Tensor mask;
        if (use_mask) {
            const bool causal_mask = causal && use_mask;
            if (causal_mask) {
                // causal additive mask: 0 on j <= kv - S + i, -65504 above.
                mask = torch::full({1, 1, S, kv}, -65504.0f, opt);
                for (int i = 0; i < S; ++i)
                    mask.index_put_({torch::indexing::Slice(),
                                     torch::indexing::Slice(), i,
                                     torch::indexing::Slice(0, i + (kv - S) + 1)},
                                    0.0f);
            } else {
                mask = torch::randn({1, 1, S, kv}, opt);
            }
        }
        const bool ref_causal = causal && !use_mask;
        auto ref = ref_attn(q, k, v, H, Hkv, S, kv, D, scale, ref_causal, mask);
        auto ref_h = ref.to(opt.dtype());
        const bool seq_major = seq_rank != 0;
        auto q_i = seq_major ? q.transpose(1, 2).contiguous() : q;
        auto k_i = seq_major ? k.transpose(1, 2).contiguous() : k;
        auto v_i = seq_major ? v.transpose(1, 2).contiguous() : v;
        auto ref_i = seq_major ? ref_h.transpose(1, 2).contiguous() : ref_h;
        auto q_shape = seq_major ? std::vector<int>{1, S, H, D}
                                 : std::vector<int>{1, H, S, D};
        auto kv_shape = seq_major ? std::vector<int>{1, kv, Hkv, D}
                                  : std::vector<int>{1, Hkv, kv, D};
        auto Qi = std::make_shared<Tensor<uint16_t>>(q_shape);
        fill_half(Qi, q_i);
        upload_half(Qi, e);
        auto Ki = std::make_shared<Tensor<uint16_t>>(kv_shape);
        fill_half(Ki, k_i);
        upload_half(Ki, e);
        auto Vi = std::make_shared<Tensor<uint16_t>>(kv_shape);
        fill_half(Vi, v_i);
        upload_half(Vi, e);
        std::vector<std::shared_ptr<ITensor>> ins{Qi, Ki, Vi};
        if (use_mask) {
            auto Mi =
                std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, 1, S, kv});
            fill_half(Mi, mask);
            upload_half(Mi, e);
            ins.push_back(Mi);
        }
        auto Y = out_half(
            seq_major ? std::vector<int>{1, S, H, D}
                      : std::vector<int>{1, H, S, D},
            e);
        auto op = make_op(e, true,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"causal", causal && !use_mask ? "1" : "0"},
                           {"flash", flash ? "1" : "0"},
                           {"seq_major", seq_major ? "1" : "0"}});
        op->onExecute(ins, {Y}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), want_tag)
            << "S=" << S << " flash=" << flash << " seq_major=" << seq_major;
        Y->copyToCPU(e.cmdpool);
        EXPECT_LT(max_abs_diff(Y, ref_i.to(torch::kFloat32)), 2e-3f)
            << "S=" << S << " flash=" << flash << " causal=" << causal
            << " mask=" << use_mask << " seq_major=" << seq_major;
    };

    // Flash default: both causal and additive mask, native and seq_major.
    run(40, 40, false, false, true, 0, "cuda_flash");
    run(40, 40, true, false, true, 0, "cuda_flash");
    run(40, 40, false, true, true, 0, "cuda_flash");
    run(64, 130, true, false, true, 0, "cuda_flash");
    run(64, 130, false, false, true, 1, "cuda_flash");
    // Flash with a multi-split KV slice (kv=1024, Hkv=8 -> 4 flashes of 256
    // rows each) exercises the per-quad fused split combine in the tensor-core
    // flash body.
    run(64, 1024, true, false, true, 0, "cuda_flash");
    run(64, 1024, false, true, true, 1, "cuda_flash");
    // Row form pinned with flash=0 (S > 1 uses the row kernel there).
    run(8, 130, false, false, false, 0, "cuda_row");
    run(8, 130, true, false, false, 0, "cuda_row");
    run(8, 130, false, true, false, 1, "cuda_row");
}

// A declared causal mask (causal=0, mask_causal=1 with the standard additive
// causal bias bound as input 3): the production graph form. The CUDA route
// folds the declaration into its own causal limit and skips the mask reads,
// so a kernel that ignored the declaration (mask dropped without causal
// applied) would let every query row see the whole KV history.
TEST(CudaAttnRowFlash, MaskCausalDeclared) {
    Env e;
    const int H = 16, Hkv = 8, D = 128;
    if (!cuda_attn_ok(e, H, Hkv, 4001)) {
        GTEST_SKIP() << "no CUDA kernel launch / attention kernel";
    }
    const float scale = 1.0f / std::sqrt(float(D));
    auto opt = torch::TensorOptions().dtype(torch::kFloat16);
    using torch::indexing::Slice;
    auto make_causal_mask = [&](int S, int kv) {
        auto m = torch::full({1, 1, S, kv}, -65504.0f, opt);
        for (int i = 0; i < S; ++i)
            m.index_put_(
                {Slice(), Slice(), i, Slice(0, i + (kv - S) + 1)}, 0.0f);
        return m;
    };

    // Cache-less flash (multi-tile S and a split KV slice) and row form.
    auto run_plain = [&](int S, int kv, bool flash, const char *want_tag) {
        auto q = torch::randn({1, H, S, D}, opt);
        auto k = torch::randn({1, Hkv, kv, D}, opt);
        auto v = torch::randn({1, Hkv, kv, D}, opt);
        auto mask = make_causal_mask(S, kv);
        auto ref = ref_attn(q, k, v, H, Hkv, S, kv, D, scale, false, mask);
        auto Qi = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, H, S, D});
        fill_half(Qi, q);
        upload_half(Qi, e);
        auto Ki = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, Hkv, kv, D});
        fill_half(Ki, k);
        upload_half(Ki, e);
        auto Vi = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, Hkv, kv, D});
        fill_half(Vi, v);
        upload_half(Vi, e);
        auto Mi = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 1, S, kv});
        fill_half(Mi, mask);
        upload_half(Mi, e);
        auto Y = out_half({1, H, S, D}, e);
        auto op = make_op(e, true,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"causal", "0"},
                           {"mask_causal", "1"},
                           {"flash", flash ? "1" : "0"}});
        op->onExecute({Qi, Ki, Vi, Mi}, {Y}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), want_tag) << "S=" << S << " kv=" << kv;
        Y->copyToCPU(e.cmdpool);
        EXPECT_LT(max_abs_diff(Y, ref.to(opt.dtype()).to(torch::kFloat32)),
                  2e-3f)
            << "S=" << S << " kv=" << kv << " flash=" << flash;
    };
    run_plain(130, 300, true, "cuda_flash");
    run_plain(40, 1024, true, "cuda_flash");
    run_plain(8, 130, false, "cuda_row");

    // Cache form (in place): a prefill round, a short chunk and a decode, each
    // carrying the declared causal mask against the grown history.
    const int max_kv = 512;
    const int rounds[3] = {130, 33, 1};
    const int kv_total = 164;
    auto kf = torch::randn({1, Hkv, kv_total, D}, opt);
    auto vf = torch::randn({1, Hkv, kv_total, D}, opt);
    auto past = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(e.dev,
                             static_cast<std::size_t>(2) * Hkv * max_kv * D);
    past->resize(std::vector<int>{1, 2, Hkv, max_kv, D});
    {
        auto full = torch::zeros({1, 2, Hkv, max_kv, D}, opt.dtype());
        fill_half(past, full);
    }
    past->copyToGPU(e.cmdpool);
    past->resize(std::vector<int>{1, 2, Hkv, 0, D});
    auto pres = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);
    const char *tags[3] = {"cuda_flash", "cuda_flash", "cuda_decode"};
    int past_len = 0;
    for (int r = 0; r < 3; ++r) {
        const int S = rounds[r];
        const int kv = past_len + S;
        auto q = torch::randn({1, H, S, D}, opt);
        auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous();
        auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                      .contiguous();
        auto Qi = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, H, S, D});
        fill_half(Qi, q);
        upload_half(Qi, e);
        auto Ki = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, Hkv, S, D});
        fill_half(Ki, kn);
        upload_half(Ki, e);
        auto Vi = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, Hkv, S, D});
        fill_half(Vi, vn);
        upload_half(Vi, e);
        auto mask = make_causal_mask(S, kv);
        auto Mi = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 1, S, kv});
        fill_half(Mi, mask);
        upload_half(Mi, e);
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
        auto ref = ref_attn(q, kf, vf, H, Hkv, S, kv, D, scale, false, mask);
        auto Y = out_half({1, H, S, D}, e);
        auto op = make_op(e, true,
                          {{"scale", std::to_string(scale)},
                           {"num_heads", std::to_string(H)},
                           {"num_kv_heads", std::to_string(Hkv)},
                           {"causal", "0"},
                           {"mask_causal", "1"},
                           {"has_cache", "1"}});
        op->onExecute({Qi, Ki, Vi, past, Mi}, {Y, pres}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), tags[r]) << "round " << r;
        Y->copyToCPU(e.cmdpool);
        EXPECT_LT(max_abs_diff(Y, ref.to(opt.dtype()).to(torch::kFloat32)),
                  2e-3f)
            << "round " << r << " S=" << S << " kv=" << kv;
        past_len = kv;
    }
}

// Cache form with present == past (preallocated in-place) over rounds: a
// prefill (flash), a decode (row) reading the history the prefill appended,
// and a long 4000-row decode that fills many splits and exercises the fused
// split-K combine counters.
TEST(CudaAttnRowFlash, CacheMultiRoundSplit) {
    Env e;
    const int H = 16, Hkv = 8, D = 128, rep = H / Hkv;
    (void)rep;
    if (!cuda_attn_ok(e, H, Hkv, 4001)) {
        GTEST_SKIP() << "no CUDA kernel launch / attention kernel";
    }
    const float scale = 1.0f / std::sqrt(float(D));
    auto opt = torch::TensorOptions().dtype(torch::kFloat16);
    using torch::indexing::Slice;

    const int S0 = 150, S1 = 1;
    const int kv_total = S0 + S1;
    const int max_kv = 4096;
    auto kf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
    auto vf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);

    auto past = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(e.dev,
                             static_cast<std::size_t>(2) * Hkv * max_kv * D);
    past->resize(std::vector<int>{1, 2, Hkv, max_kv, D});
    {
        auto full = torch::zeros({1, 2, Hkv, max_kv, D}, opt.dtype());
        fill_half(past, full);
    }
    past->copyToGPU(e.cmdpool);
    past->resize(std::vector<int>{1, 2, Hkv, 0, D});
    auto pres = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    const int rounds[2] = {S0, S1};
    const char *tags[2] = {"cuda_flash", "cuda_decode"};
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
        auto Qi =
            std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, S, D});
        fill_half(Qi, q);
        upload_half(Qi, e);
        auto Ki =
            std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
        fill_half(Ki, kn);
        upload_half(Ki, e);
        auto Vi =
            std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, S, D});
        fill_half(Vi, vn);
        upload_half(Vi, e);
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
        auto ref = ref_attn(q, kf, vf, H, Hkv, S, kv, D, scale, true);
        auto Y = out_half({1, H, S, D}, e);
        auto op = make_op(e, true, {{"scale", std::to_string(scale)},
                                    {"num_heads", std::to_string(H)},
                                    {"num_kv_heads", std::to_string(Hkv)},
                                    {"causal", "1"},
                                    {"has_cache", "1"}});
        op->onExecute({Qi, Ki, Vi, past}, {Y, pres}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), tags[r]) << "round " << r;
        Y->copyToCPU(e.cmdpool);
        EXPECT_LT(max_abs_diff(Y, ref.to(opt.dtype()).to(torch::kFloat32)),
                  2e-3f)
            << "round " << r;
    }

    // A long 4000-row history (many split slices) decoded in place.
    {
        const int S = 1;
        const int past_len = 4000;
        const int kv = past_len + S;
        auto kfull = torch::randn({1, Hkv, kv, D}, opt);
        auto vfull = torch::randn({1, Hkv, kv, D}, opt);
        auto hist = torch::cat(
            torch::TensorList({kfull.unsqueeze(1), vfull.unsqueeze(1)}),
            1); // [1, 2, Hkv, kv, D]
        auto pview = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        pview->alias_gpu_buffer(*past);
        pview->resize(std::vector<int>{1, 2, Hkv, max_kv, D});
        auto full = torch::zeros({1, 2, Hkv, max_kv, D}, opt.dtype());
        full.index_put_({Slice(), Slice(), Slice(), Slice(0, past_len), Slice()},
                        hist.index({Slice(), Slice(), Slice(), Slice(0, past_len),
                                    Slice()}));
        fill_half(pview, full);
        pview->copyToGPU(e.cmdpool);

        // Put the query and fresh row at position past_len.
        auto q = torch::randn({1, H, 1, D}, opt);
        auto kn = kfull.index({Slice(), Slice(), past_len, Slice()});
        auto vn = vfull.index({Slice(), Slice(), past_len, Slice()});
        auto Qi =
            std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, 1, D});
        fill_half(Qi, q);
        upload_half(Qi, e);
        auto Ki =
            std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, 1, D});
        fill_half(Ki, kn);
        upload_half(Ki, e);
        auto Vi =
            std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, 1, D});
        fill_half(Vi, vn);
        upload_half(Vi, e);
        past->resize(std::vector<int>{1, 2, Hkv, past_len, D});

        auto ref = ref_attn(q, kfull, vfull, H, Hkv, 1, kv, D, scale, true);
        auto Y = out_half({1, H, 1, D}, e);
        auto op = make_op(e, true, {{"scale", std::to_string(scale)},
                                    {"num_heads", std::to_string(H)},
                                    {"num_kv_heads", std::to_string(Hkv)},
                                    {"causal", "1"},
                                    {"has_cache", "1"}});
        op->onExecute({Qi, Ki, Vi, past}, {Y, pres}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), "cuda_decode");
        Y->copyToCPU(e.cmdpool);
        EXPECT_LT(max_abs_diff(Y, ref.to(opt.dtype()).to(torch::kFloat32)),
                  2e-3f)
            << "long decode L=" << kv;
    }
}

// Paged KV pool through the CUDA kernel: the table is reversed so a linear
// address read cannot pass; fresh rows land in the named physical pages and
// both the row and flash entries produce the logical result. Two rounds prove
// the in-place append is read back through the same mapping.
TEST(CudaAttnRowFlash, PagedRowAndFlash) {
    Env e;
    const int H = 16, Hkv = 8, D = 128, rep = H / Hkv;
    (void)rep;
    if (!cuda_attn_ok(e, H, Hkv, 230)) {
        GTEST_SKIP() << "no CUDA kernel launch / attention kernel";
    }
    const float scale = 1.0f / std::sqrt(float(D));
    auto opt = torch::TensorOptions().dtype(torch::kFloat16);
    using torch::indexing::Slice;
    const int P = 64;

    auto run = [&](int S0, int S1, bool use_flash, bool causal) {
        const int kv_total = S0 + S1;
        const int n_pages = (kv_total + P - 1) / P + 1;
        auto kf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
        auto vf = torch::randn({1, Hkv, kv_total, D}, torch::kFloat32);
        std::vector<int> page_of(n_pages);
        for (int i = 0; i < n_pages; ++i) page_of[i] = n_pages - 1 - i;

        auto past = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        past->preallocate_buffer(
            e.dev, static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
        past->toGPU();
        auto pres = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        pres->alias_gpu_buffer(*past);
        auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
        std::vector<int> ptv(n_pages, 0);
        for (int i = 0; i < n_pages; ++i) ptv[i] = page_of[i];
        pt->fillToCPU(ptv);
        {
            auto keep = pt->data();
            pt->as_storage_buffer(e.dev);
            pt->copyToGPU(e.cmdpool, keep.data());
        }

        const int rounds[2] = {S0, S1};
        const char *tags[2] = {use_flash ? "cuda_flash" : "cuda_row",
                               (S1 == 1 && !use_flash) ? "cuda_decode"
                               : use_flash             ? "cuda_flash"
                                                        : "cuda_row"};
        for (int r = 0; r < 2; ++r) {
            const int Sr = rounds[r];
            const int past_len = (r == 0) ? 0 : S0;
            const int kv = past_len + Sr;
            auto q = torch::randn({1, H, Sr, D}, opt);
            auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                          .contiguous()
                          .to(opt.dtype());
            auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                          .contiguous()
                          .to(opt.dtype());
            auto Qi =
                std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, Sr, D});
            fill_half(Qi, q);
            upload_half(Qi, e);
            auto Ki = std::make_shared<Tensor<uint16_t>>(
                std::vector<int>{1, Hkv, Sr, D});
            fill_half(Ki, kn);
            upload_half(Ki, e);
            auto Vi = std::make_shared<Tensor<uint16_t>>(
                std::vector<int>{1, Hkv, Sr, D});
            fill_half(Vi, vn);
            upload_half(Vi, e);
            past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
            auto ref = ref_attn(q, kf, vf, H, Hkv, Sr, kv, D, scale, causal);
            auto Y = out_half({1, H, Sr, D}, e);
            auto op = make_op(e, true, {{"scale", std::to_string(scale)},
                                        {"num_heads", std::to_string(H)},
                                        {"num_kv_heads", std::to_string(Hkv)},
                                        {"causal", causal ? "1" : "0"},
                                        {"has_cache", "1"},
                                        {"paged", "1"},
                                        {"flash", use_flash ? "1" : "0"}});
            op->onExecute({Qi, Ki, Vi, past, pt}, {Y, pres}, 0);
            submit(e, op.get());
            EXPECT_EQ(op->route_tag(), tags[r]) << "round " << r;
            Y->copyToCPU(e.cmdpool);
            EXPECT_LT(max_abs_diff(Y, ref.to(opt.dtype()).to(torch::kFloat32)),
                      2e-3f)
                << "round " << r;
        }

        // Physical placement of the fresh rows: logical row j lives at
        // physical page page_of[j / 64], slot j % 64.
        auto view = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{n_pages, 2, Hkv, P, D});
        view->alias_gpu_buffer(*past);
        view->resize(std::vector<int>{n_pages, 2, Hkv, P, D});
        view->copyToCPU(e.cmdpool);
        int checked = 0;
        for (int j = 0; j < kv_total; j += 17) {
            const int qp = page_of[j / P];
            const int slot = j % P;
            for (int c = 0; c < 2; ++c) {
                for (int h = 0; h < Hkv; h += 3) {
                    for (int d = 0; d < D; d += 29) {
                        const size_t idx =
                            ((((size_t)qp * 2 + c) * Hkv + h) * P + slot) * D + d;
                        const float got =
                            ITensor::fp16_to_fp32(view->data()[idx]);
                        const auto &src = (c == 0) ? kf : vf;
                        const float exp = src.index(
                            {0, h, j, d}).item<float>();
                        EXPECT_NEAR(got, exp, 1e-2f)
                            << "c=" << c << " j=" << j << " page=" << qp
                            << " slot=" << slot << " h=" << h << " d=" << d;
                        ++checked;
                    }
                }
            }
        }
        EXPECT_GT(checked, 100);
    };
    run(130, 100, true, false);
    run(130, 100, false, false);
    run(130, 100, true, true);
}

// fp8 (E4M3) Q/K/V operands, no cache: S == 1 keeps the decode tag, S > 1 uses
// the flash entry (or row with flash=0). The reference is over the decoded
// bytes, so the tolerance only measures the kernel.
TEST(CudaAttnRowFlash, Fp8OperandsFlashAndRow) {
    Env e;
    const int H = 16, Hkv = 8, D = 128;
    if (!cuda_attn_ok(e, H, Hkv, 64) ||
        !vkop::cuda::attn_decode_fp8_available(e.dev.get())) {
        GTEST_SKIP() << "no CUDA fp8 attention entry";
    }
    const float q_scale = 0.02F, k_scale = 0.02F, v_scale = 0.05F;
    const float scale = 1.0F / std::sqrt(float(D));

    auto enc = [](float x) -> unsigned char {
        const int sign = (x < 0.0F) ? 0x80 : 0;
        float a = std::fabs(x);
        if (a == 0.0F) return static_cast<unsigned char>(sign);
        if (a >= 448.0F) return static_cast<unsigned char>(sign | 0x7E);
        int ex = static_cast<int>(std::floor(std::log2(a)));
        ex = std::max(-6, std::min(8, ex));
        double step = std::ldexp(1.0, ex - 3 > -6 ? ex - 3 : -9);
        double q = std::round(double(a) / step) * step;
        if (q >= 448.0) return static_cast<unsigned char>(sign | 0x7E);
        int ef, mant;
        if (q < std::ldexp(1.0, -6)) {
            ef = 0;
            mant = static_cast<int>(std::round(q / std::ldexp(1.0, -9)));
            if (mant > 7) {
                ef = 1;
                mant = 0;
            }
        } else {
            ef = ex + 7;
            mant = static_cast<int>(
                std::round((q / std::ldexp(1.0, ex) - 1.0) * 8.0));
            if (mant > 7) {
                ef++;
                mant = 0;
            }
        }
        return static_cast<unsigned char>(sign | ((ef & 0xf) << 3) | (mant & 7));
    };
    auto dec = [](unsigned char c) -> double {
        const int ex = (c >> 3) & 0xf, m = c & 7;
        double v = ex == 0 ? std::ldexp(double(m) / 8.0, -6)
                           : std::ldexp(1.0 + m / 8.0, ex - 7);
        return (c & 0x80) ? -v : v;
    };
    auto vals = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed * 2654435761u + 12345u;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = float(s >> 8) / 16777216.0F * 2.0F - 1.0F;
        }
        return v;
    };
    auto f8 = [&](const std::vector<int> &shape, std::vector<float> v, float sc) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        auto t = std::make_shared<Tensor<int8_t>>(shape);
        t->set_elem_kind(ElemKind::kFloat8E4M3FN);
        std::vector<int8_t> bytes(n);
        std::vector<double> d(n);
        for (size_t i = 0; i < n; ++i) {
            unsigned char c = enc(v[i] / sc);
            bytes[i] = static_cast<int8_t>(c);
            d[i] = dec(c) * double(sc);
        }
        t->fillToCPU(bytes);
        t->as_storage_buffer(e.dev);
        t->copyToGPU(e.cmdpool);
        return std::make_pair(t, d);
    };

    auto run = [&](int S, bool use_flash, bool causal, const char *want_tag) {
        const int kv = S;
        auto qv = vals(size_t(H) * S * D, 11);
        auto kvv = vals(size_t(Hkv) * kv * D, 12);
        auto vv = vals(size_t(Hkv) * kv * D, 13);
        auto [q, qd] = f8({1, H, S, D}, qv, q_scale);
        auto [k, kd] = f8({1, Hkv, kv, D}, kvv, k_scale);
        auto [v, vd] = f8({1, Hkv, kv, D}, vv, v_scale);
        auto Y = out_half({1, H, S, D}, e);
        char ss[32], qs[32], ks[32], vs[32];
        std::snprintf(ss, sizeof(ss), "%.9g", scale);
        std::snprintf(qs, sizeof(qs), "%.9g", q_scale);
        std::snprintf(ks, sizeof(ks), "%.9g", k_scale);
        std::snprintf(vs, sizeof(vs), "%.9g", v_scale);
        auto op = make_op(e, true, {{"scale", ss},
                                    {"num_heads", std::to_string(H)},
                                    {"num_kv_heads", std::to_string(Hkv)},
                                    {"q_scale", qs},
                                    {"k_scale", ks},
                                    {"v_scale", vs},
                                    {"causal", causal ? "1" : "0"},
                                    {"flash", use_flash ? "1" : "0"}});
        op->onExecute({q, k, v}, {Y}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), want_tag)
            << "S=" << S << " flash=" << use_flash;
        if (S == 1 && !use_flash) {
            // The single-row decode numerically equals the decoded V.
            Y->copyToCPU(e.cmdpool);
            double worst = 0.0;
            for (int h = 0; h < H; ++h) {
                const int hkv = h / (H / Hkv);
                for (int d = 0; d < D; ++d) {
                    float got = ITensor::fp16_to_fp32((*Y)[(h * D) + d]);
                    double exp = vd[size_t(hkv) * D + d];
                    worst = std::max(worst, std::fabs(double(got) - exp));
                }
            }
            EXPECT_LT(worst, 2e-3) << "worst=" << worst;
            return;
        }
        Y->copyToCPU(e.cmdpool);
        const int rep = H / Hkv;
        double worst = 0.0;
        for (int h = 0; h < H; ++h) {
            const int hkv = h / rep;
            for (int i = 0; i < S; ++i) {
                std::vector<double> p(kv);
                double mx = -1e300;
                for (int j = 0; j < kv; ++j) {
                    if (causal && j > (kv - S) + i) {
                        p[j] = -std::numeric_limits<double>::infinity();
                        continue;
                    }
                    double acc = 0.0;
                    for (int d = 0; d < D; ++d)
                        acc += qd[(size_t(h) * S + i) * D + d] *
                               kd[(size_t(hkv) * kv + j) * D + d];
                    p[j] = acc * scale;
                    mx = std::max(mx, p[j]);
                }
                double sum = 0.0;
                for (int j = 0; j < kv; ++j) {
                    p[j] = std::isfinite(p[j]) ? std::exp(p[j] - mx) : 0.0;
                    sum += p[j];
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < kv; ++j)
                        acc += p[j] * vd[(size_t(hkv) * kv + j) * D + d];
                    const double refv = sum > 0 ? acc / sum : 0.0;
                    const float got =
                        ITensor::fp16_to_fp32((*Y)[(size_t(h) * S + i) * D + d]);
                    worst = std::max(worst, std::fabs(double(got) - refv));
                }
            }
        }
        EXPECT_LT(worst, 2e-3) << "S=" << S << " flash=" << use_flash
                               << " worst=" << worst;
    };
    run(1, false, false, "cuda_decode_fp8");
    run(40, true, false, "cuda_flash_fp8");
    run(40, true, true, "cuda_flash_fp8");
    run(8, false, false, "cuda_row_fp8");
}

// fp8 (E4M3) S > 1 cache over multiple in-place rounds: history is quantified
// E4M3 bytes decoded and scaled by cache_scale in-kernel, fresh rows are raw
// fp16 for this round and encoded only when appended. The flash entry serves
// both prefill and chunked rounds (row pinned with flash=0). The reference is
// built over [quantized history | raw fresh rows], exactly the Vulkan contract.
TEST(CudaAttnRowFlash, Fp8CacheFlashAndRow) {
    Env e;
    const int H = 16, Hkv = 8, D = 128, rep = H / Hkv;
    (void)rep;
    if (!cuda_attn_ok(e, H, Hkv, 428) ||
        !vkop::cuda::attn_decode_fp8_available(e.dev.get())) {
        GTEST_SKIP() << "no CUDA fp8 attention entry";
    }
    const float scale = 1.0f / std::sqrt(float(D));
    const float g = 0.004f;
    auto opt = torch::TensorOptions().dtype(torch::kFloat16);
    using torch::indexing::Slice;

    auto enc = [](float x) -> unsigned char {
        const int sign = (x < 0.0F) ? 0x80 : 0;
        float a = std::fabs(x);
        if (a == 0.0F) return static_cast<unsigned char>(sign);
        if (a >= 448.0F) return static_cast<unsigned char>(sign | 0x7E);
        int ex = static_cast<int>(std::floor(std::log2(a)));
        ex = std::max(-6, std::min(8, ex));
        double step = std::ldexp(1.0, ex - 3 > -6 ? ex - 3 : -9);
        double q = std::round(double(a) / step) * step;
        if (q >= 448.0) return static_cast<unsigned char>(sign | 0x7E);
        int ef, mant;
        if (q < std::ldexp(1.0, -6)) {
            ef = 0;
            mant = static_cast<int>(std::round(q / std::ldexp(1.0, -9)));
            if (mant > 7) { ef = 1; mant = 0; }
        } else {
            ef = ex + 7;
            mant = static_cast<int>(
                std::round((q / std::ldexp(1.0, ex) - 1.0) * 8.0));
            if (mant > 7) { ef++; mant = 0; }
        }
        return static_cast<unsigned char>(sign | ((ef & 0xf) << 3) | (mant & 7));
    };
    auto dec = [](unsigned char c) -> double {
        const int ex = (c >> 3) & 0xf, m = c & 7;
        double v = ex == 0 ? std::ldexp(double(m) / 8.0, -6)
                           : std::ldexp(1.0 + m / 8.0, ex - 7);
        return (c & 0x80) ? -v : v;
    };

    auto run = [&](int S0, int S1, bool causal, bool use_flash) {
        const int kv_total = S0 + S1;
        auto kf = torch::randn({1, Hkv, kv_total, D}, opt);
        auto vf = torch::randn({1, Hkv, kv_total, D}, opt);
        auto kq = torch::zeros_like(kf), vq = torch::zeros_like(vf);
        for (int h = 0; h < Hkv; ++h)
            for (int j = 0; j < kv_total; ++j)
                for (int d = 0; d < D; ++d) {
                    const float kv_ = kf[0][h][j][d].item<float>();
                    const float vv_ = vf[0][h][j][d].item<float>();
                    kq.index_put_({0, h, j, d},
                                  float(dec(enc(kv_ / g))) * g);
                    vq.index_put_({0, h, j, d},
                                  float(dec(enc(vv_ / g))) * g);
                }

        auto past = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        past->resize(std::vector<int>{1, 2, Hkv, kv_total, D});
        past->preallocate_buffer(
            e.dev, static_cast<std::size_t>(2) * Hkv * kv_total * D);
        past->toGPU();
        past->resize(std::vector<int>{1, 2, Hkv, 0, D});
        auto pres = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        pres->alias_gpu_buffer(*past);

        const int rounds[2] = {S0, S1};
        const char *tags[2] = {
            use_flash ? "cuda_flash_fp8" : "cuda_row_fp8",
            (S1 == 1) ? "cuda_decode_fp8"
            : use_flash ? "cuda_flash_fp8"
                        : "cuda_row_fp8"};
        for (int r = 0; r < 2; ++r) {
            const int Sr = rounds[r];
            const int past_len = (r == 0) ? 0 : S0;
            const int kv = past_len + Sr;
            auto q = torch::randn({1, H, Sr, D}, opt);
            auto kn = kf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                          .contiguous();
            auto vn = vf.index({Slice(), Slice(), Slice(past_len, kv), Slice()})
                          .contiguous();
            auto Qi =
                std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, Sr, D});
            fill_half(Qi, q);
            upload_half(Qi, e);
            auto Ki = std::make_shared<Tensor<uint16_t>>(
                std::vector<int>{1, Hkv, Sr, D});
            fill_half(Ki, kn);
            upload_half(Ki, e);
            auto Vi = std::make_shared<Tensor<uint16_t>>(
                std::vector<int>{1, Hkv, Sr, D});
            fill_half(Vi, vn);
            upload_half(Vi, e);
            past->resize(std::vector<int>{1, 2, Hkv, past_len, D});

            auto Ke = torch::cat(
                {kq.index({Slice(), Slice(), Slice(0, past_len)}), kn}, 2);
            auto Ve = torch::cat(
                {vq.index({Slice(), Slice(), Slice(0, past_len)}), vn}, 2);
            auto ref = ref_attn(q, Ke, Ve, H, Hkv, Sr, kv, D, scale, causal);

            auto Y = out_half({1, H, Sr, D}, e);
            char gs[32];
            std::snprintf(gs, sizeof(gs), "%.9g", g);
            auto op = make_op(e, true, {{"scale", std::to_string(scale)},
                                        {"num_heads", std::to_string(H)},
                                        {"num_kv_heads", std::to_string(Hkv)},
                                        {"causal", causal ? "1" : "0"},
                                        {"has_cache", "1"},
                                        {"cache_scale", gs},
                                        {"flash", use_flash ? "1" : "0"}});
            op->onExecute({Qi, Ki, Vi, past}, {Y, pres}, 0);
            submit(e, op.get());
            EXPECT_EQ(op->route_tag(), tags[r])
                << "S0=" << S0 << " S1=" << S1 << " round " << r
                << " use_flash=" << use_flash;
            Y->copyToCPU(e.cmdpool);
            EXPECT_LT(max_abs_diff(Y, ref.to(opt.dtype()).to(torch::kFloat32)),
                      3e-2f)
                << "S0=" << S0 << " S1=" << S1 << " round " << r
                << " use_flash=" << use_flash;
        }
    };
    run(300, 128, true, true);
    run(300, 128, false, true);
    run(130, 1, true, true);
    run(8, 130, false, false);
}

// Replay / fingerprint contract of the CUDA route. The CUDA launch bakes every
// per-round value into its kernel arguments, so a per-op CACHED replay must
// only hit when those arguments are byte-identical; a changing L / kv_past /
// page table must re-record. And when it does hit, the kept recording holds the
// CUDA launch plus its split-K counters (reset to 0 by the last split), so
// re-submitting it must still compute the exact result.
TEST(CudaAttnRowFlash, ReplayFingerprintAndSplitReplay) {
    Env e;
    const int H = 16, Hkv = 8, D = 128, P = 64;
    if (!cuda_attn_ok(e, H, Hkv, 4001)) {
        GTEST_SKIP() << "no CUDA kernel launch / attention kernel";
    }
    const float scale = 1.0f / std::sqrt(float(D));
    auto opt = torch::TensorOptions().dtype(torch::kFloat16);
    using torch::indexing::Slice;

    // A fixed 4001-row contiguous cache, decoded with many split slices.
    const int past_len = 4000;
    const int max_kv = 4096;
    auto kfull = torch::randn({1, Hkv, past_len + 1, D}, opt);
    auto vfull = torch::randn({1, Hkv, past_len + 1, D}, opt);
    auto past = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    past->preallocate_buffer(e.dev,
                             static_cast<std::size_t>(2) * Hkv * max_kv * D);
    past->resize(std::vector<int>{1, 2, Hkv, max_kv, D});
    {
        auto full = torch::zeros({1, 2, Hkv, max_kv, D}, opt.dtype());
        auto kh = kfull.index({Slice(), Slice(), Slice(0, past_len), Slice()});
        auto vh = vfull.index({Slice(), Slice(), Slice(0, past_len), Slice()});
        full.index_put_({Slice(), Slice(), Slice(), Slice(0, past_len), Slice()},
                        torch::cat(torch::TensorList({kh.unsqueeze(1), vh.unsqueeze(1)}), 1));
        fill_half(past, full);
    }
    past->copyToGPU(e.cmdpool);
    past->resize(std::vector<int>{1, 2, Hkv, past_len, D});
    auto pres = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{1, 2, Hkv, 0, D});
    pres->alias_gpu_buffer(*past);

    auto q = torch::randn({1, H, 1, D}, opt);
    auto kn = kfull.index({Slice(), Slice(), past_len, Slice()}).contiguous();
    auto vn = vfull.index({Slice(), Slice(), past_len, Slice()}).contiguous();
    auto Qi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, 1, D});
    fill_half(Qi, q);
    upload_half(Qi, e);
    auto Ki = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, 1, D});
    fill_half(Ki, kn);
    upload_half(Ki, e);
    auto Vi = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, Hkv, 1, D});
    fill_half(Vi, vn);
    upload_half(Vi, e);
    auto ref =
        ref_attn(q, kfull, vfull, H, Hkv, 1, past_len + 1, D, scale, true);
    auto ref32 = ref.to(opt.dtype()).to(torch::kFloat32);

    // Preallocated output so the round loop can alias it and zero it directly.
    auto Y = std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, 1, D});
    Y->preallocate_buffer(e.dev, size_t(H) * D);
    Y->toGPU();
    auto op = make_op(e, true, {{"scale", std::to_string(scale)},
                                {"num_heads", std::to_string(H)},
                                {"num_kv_heads", std::to_string(Hkv)},
                                {"causal", "1"},
                                {"has_cache", "1"}});
    op->enable_replay(true);
    for (int r = 0; r < 4; ++r) {
        // Zero Y between rounds so a stale buffer cannot pass.
        {
            std::vector<uint16_t> zeros(size_t(H) * D, 0);
            auto yv = std::make_shared<Tensor<uint16_t>>(
                std::vector<int>{1, H, 1, D});
            yv->alias_gpu_buffer(*Y);
            yv->resize(std::vector<int>{1, H, 1, D});
            yv->fillToCPU(zeros);
            yv->copyToGPU(e.cmdpool);
        }
        op->onExecute({Qi, Ki, Vi, past}, {Y, pres}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), "cuda_decode") << "round " << r;
        // Round 0 records and stores the fingerprint (FRESH); round 1 records,
        // matches and flips to CACHED; round 2+ replays without recording.
        if (r >= 1) {
            EXPECT_TRUE(op->replay_cached()) << "round " << r;
        } else {
            EXPECT_FALSE(op->replay_cached()) << "round " << r;
        }
        Y->copyToCPU(e.cmdpool);
        const float worst = max_abs_diff(Y, ref32);
        EXPECT_LT(worst, 2e-3f) << "round " << r << " worst=" << worst;
    }

    // A paged op must NOT enter per-op CACHED replay (its page table is read
    // from host-side input data in execute, which a CACHED hit skips): every
    // round re-records and reads the table it was handed, even when the table
    // changes between rounds.
    {
        const int S = 40;
        const int n_pages = 2;
        auto kf = torch::randn({1, Hkv, S, D}, opt);
        auto vf = torch::randn({1, Hkv, S, D}, opt);
        auto qq = torch::randn({1, H, S, D}, opt);
        auto pp = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        pp->preallocate_buffer(
            e.dev, static_cast<std::size_t>(n_pages) * 2 * Hkv * P * D);
        pp->toGPU();
        auto ppres = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, 2, Hkv, 0, D});
        ppres->alias_gpu_buffer(*pp);
        auto QT =
            std::make_shared<Tensor<uint16_t>>(std::vector<int>{1, H, S, D});
        fill_half(QT, qq);
        upload_half(QT, e);
        auto KT = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, Hkv, S, D});
        fill_half(KT, kf);
        upload_half(KT, e);
        auto VT = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, Hkv, S, D});
        fill_half(VT, vf);
        upload_half(VT, e);
        auto rr = ref_attn(qq, kf, vf, H, Hkv, S, S, D, scale, true)
                      .to(opt.dtype())
                      .to(torch::kFloat32);
        auto ppV = out_half({1, H, S, D}, e);
        auto ptop = make_op(e, true, {{"scale", std::to_string(scale)},
                                      {"num_heads", std::to_string(H)},
                                      {"num_kv_heads", std::to_string(Hkv)},
                                      {"causal", "1"},
                                      {"has_cache", "1"},
                                      {"paged", "1"}});
        ptop->enable_replay(true);
        auto mk_pt = [&](bool rev) {
            auto pt = std::make_shared<Tensor<int>>(std::vector<int>{n_pages});
            std::vector<int> v(n_pages, 0);
            for (int i = 0; i < n_pages; ++i)
                v[i] = rev ? (n_pages - 1 - i) : i;
            pt->fillToCPU(v);
            return pt;
        };
        auto ptA = mk_pt(false);
        auto ptB = mk_pt(true);
        for (int r = 0; r < 3; ++r) {
            auto &pt = (r == 1) ? ptB : ptA;
            ptop->onExecute({QT, KT, VT, pp, pt}, {ppV, ppres}, 0);
            submit(e, ptop.get());
            EXPECT_EQ(ptop->route_tag(), "cuda_flash") << "round " << r;
            EXPECT_FALSE(ptop->replay_cached()) << "round " << r;
            pp->resize(std::vector<int>{1, 2, Hkv, 0, D});
            ppV->copyToCPU(e.cmdpool);
            EXPECT_LT(max_abs_diff(ppV, rr), 2e-3f) << "round " << r;
        }

        // Now prove the table is actually consulted between rounds: run round 0
        // with table A over S0 fresh rows (writes them into physical pages by
        // A), then round 1 decodes 1 row from that history with table B. The
        // reversed B interprets the stored rows differently, so the result must
        // NOT match the logical reference of B's mapping unless the fresh rows
        // were written under B too. Run both arms with the same table to get
        // the exact result, then change only the round-1 table.
        auto paged_two = [&](bool change_table) {
            const int S0 = 130, S1 = 1, kv_total = S0 + S1;
            const int np = (kv_total + P - 1) / P + 2;
            auto kf2 = torch::randn({1, Hkv, kv_total, D}, opt);
            auto vf2 = torch::randn({1, Hkv, kv_total, D}, opt);
            auto pool = std::make_shared<Tensor<uint16_t>>(
                std::vector<int>{1, 2, Hkv, 0, D});
            pool->preallocate_buffer(
                e.dev, static_cast<std::size_t>(np) * 2 * Hkv * P * D);
            pool->toGPU();
            auto poolres = std::make_shared<Tensor<uint16_t>>(
                std::vector<int>{1, 2, Hkv, 0, D});
            poolres->alias_gpu_buffer(*pool);
            auto mkt = [&](bool rev) {
                auto t = std::make_shared<Tensor<int>>(std::vector<int>{np});
                std::vector<int> v(np, 0);
                for (int i = 0; i < np; ++i) v[i] = rev ? (np - 1 - i) : i;
                t->fillToCPU(v);
                return t;
            };
            auto tA = mkt(false), tB = mkt(true);
            auto run_round = [&](int past_len, int Sr, const torch::Tensor &qqr,
                                 const torch::Tensor &knr,
                                 const torch::Tensor &vnr, bool rev) -> torch::Tensor {
                auto Q =
                    std::make_shared<Tensor<uint16_t>>(
                        std::vector<int>{1, H, Sr, D});
                fill_half(Q, qqr);
                upload_half(Q, e);
                auto K =
                    std::make_shared<Tensor<uint16_t>>(
                        std::vector<int>{1, Hkv, Sr, D});
                fill_half(K, knr);
                upload_half(K, e);
                auto V =
                    std::make_shared<Tensor<uint16_t>>(
                        std::vector<int>{1, Hkv, Sr, D});
                fill_half(V, vnr);
                upload_half(V, e);
                pool->resize(std::vector<int>{1, 2, Hkv, past_len, D});
                auto Yo = out_half({1, H, Sr, D}, e);
                auto oo = make_op(e, true,
                                  {{"scale", std::to_string(scale)},
                                   {"num_heads", std::to_string(H)},
                                   {"num_kv_heads", std::to_string(Hkv)},
                                   {"causal", "0"},
                                   {"has_cache", "1"},
                                   {"paged", "1"}});
                oo->onExecute({Q, K, V, pool, rev ? tB : tA}, {Yo, poolres},
                              0);
                submit(e, oo.get());
                Yo->copyToCPU(e.cmdpool);
                auto yt = torch::from_blob(Yo->data().data(), {1, H, Sr, D},
                                           torch::kFloat16)
                              .clone()
                              .to(torch::kFloat32);
                return yt;
            };
            auto qq0 = torch::randn({1, H, S0, D}, opt);
            auto kk0 = kf2.index({Slice(), Slice(), Slice(0, S0), Slice()})
                           .contiguous();
            auto vv0 = vf2.index({Slice(), Slice(), Slice(0, S0), Slice()})
                           .contiguous();
            auto qq1 = torch::randn({1, H, 1, D}, opt);
            auto kk1 = kf2.index({Slice(), Slice(), S0, Slice()}).contiguous();
            auto vv1 = vf2.index({Slice(), Slice(), S0, Slice()}).contiguous();
            auto y1 = run_round(0, S0, qq0, kk0, vv0, false);
            auto y2 = run_round(S0, S1, qq1, kk1, vv1, change_table);
            // Same table (A) vs switched to B. With a switch, the stored K/V
            // rows are reinterpreted through B, so the output must differ from
            // the A-continuation result.
            auto prefa = ref_attn(qq0, kf2, vf2, H, Hkv, S0, S0, D, scale, false)
                             .to(opt.dtype())
                             .to(torch::kFloat32);
            auto prefb =
                ref_attn(qq1, kf2, vf2, H, Hkv, 1, kv_total, D, scale, false)
                    .to(opt.dtype())
                    .to(torch::kFloat32);
            EXPECT_LT((y1 - prefa).abs().max().item<float>(), 2e-3f);
            return std::pair<torch::Tensor, torch::Tensor>(y2, prefb);
        };
        auto [same_y, same_ref] = paged_two(false);
        EXPECT_LT((same_y - same_ref).abs().max().item<float>(), 2e-3f);
        auto [chg_y, chg_ref] = paged_two(true);
        EXPECT_GT((chg_y - chg_ref).abs().max().item<float>(), 0.05f)
            << "changing the page table between rounds had no effect";
    }
}
// bf16 MHA (rep 1) cache-less flash: the H3 self-attention shape (H == Hkv,
// D 128, causal=0, no mask by default). fp16 = 2 is the bf16 activation build;
// the kernel's own PTX is compiled with ATTN_REP=1 and mma.f32.bf16.bf16.f32.
// Exercises a multi-tile S (BR=128), the additive mask, causal, and a split
// path (Hkv=2, kv=1024 -> 4 splits) that folds the bf16 partials in-kernel.
TEST(CudaAttnRowFlash, Bf16FlashMha) {
    Env e;
    const int D = 128;
    if (!vkop::cuda::attn_bf16_eligible(e.dev.get(), 8, 8, 512, D)) {
        GTEST_SKIP() << "no CUDA bf16 flash attention kernel";
    }
    const float scale = 1.0f / std::sqrt(float(D));

    auto fill_bf16 = [&](const std::shared_ptr<Tensor<uint16_t>> &t,
                         const torch::Tensor &tt) {
        auto flat = tt.cpu().contiguous().flatten();
        const auto *p = flat.data_ptr<float>();
        std::vector<uint16_t> bits(flat.numel());
        for (int64_t i = 0; i < flat.numel(); ++i)
            bits[i] = vkop::core::float_to_bf16(p[i]);
        t->fillToCPU(bits);
    };
    auto round_t = [](const torch::Tensor &t) {
        auto f = t.cpu().contiguous().flatten();
        auto o = torch::empty({f.numel()},
                              torch::TensorOptions().dtype(torch::kFloat32));
        const auto *p = f.data_ptr<float>();
        auto *q = o.data_ptr<float>();
        for (int64_t i = 0; i < f.numel(); ++i)
            q[i] = vkop::core::bf16_to_float(vkop::core::float_to_bf16(p[i]));
        return o.reshape(t.sizes());
    };
    auto run = [&](int H, int S, int kv, bool causal, bool use_mask,
                   const char *want_tag) {
        auto opt = torch::TensorOptions().dtype(torch::kFloat32);
        auto q = round_t(torch::randn({1, H, S, D}, opt));
        auto k = round_t(torch::randn({1, H, kv, D}, opt));
        auto v = round_t(torch::randn({1, H, kv, D}, opt));
        torch::Tensor mask;
        if (use_mask) {
            // A declared causal mask (mask_causal=1) must be the standard
            // causal one: 0 at j <= kv - S + s, fp16 min above.
            mask = torch::full({1, 1, S, kv}, -65504.0f, opt);
            for (int i = 0; i < S; ++i)
                mask.index_put_({torch::indexing::Slice(),
                                 torch::indexing::Slice(), i,
                                 torch::indexing::Slice(0, i + (kv - S) + 1)},
                                0.0f);
        }
        const bool ref_causal = causal && !use_mask;
        auto ref = ref_attn(q, k, v, H, H, S, kv, D, scale, ref_causal, mask);
        auto mk_in = [&](const std::vector<int> &shape,
                         const torch::Tensor &src) {
            auto t = std::make_shared<Tensor<uint16_t>>(shape);
            t->set_elem_kind(ElemKind::kBFloat16);
            fill_bf16(t, src);
            upload_half(t, e);
            return t;
        };
        auto Qi = mk_in({1, H, S, D}, q);
        auto Ki = mk_in({1, H, kv, D}, k);
        auto Vi = mk_in({1, H, kv, D}, v);
        std::vector<std::shared_ptr<ITensor>> ins{Qi, Ki, Vi};
        if (use_mask) ins.push_back(mk_in({1, 1, S, kv}, mask));
        auto Y = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{1, H, S, D});
        Y->set_elem_kind(ElemKind::kBFloat16);
        Y->as_storage_buffer(e.dev);
        Y->toGPU();
        auto op = vkop::ops::create_from_type(OpType::ATTENTION, 2, 0,
                                              /*backend_buffer=*/true);
        op->set_runtime_device(e.dev, e.cmdpool);
        std::unordered_map<std::string, std::string> a{
            {"scale", std::to_string(scale)},
            {"num_heads", std::to_string(H)},
            {"num_kv_heads", std::to_string(H)},
            {"causal", ref_causal ? "1" : "0"}};
        if (use_mask) a["mask_causal"] = "1";
        op->setAttribute(a);
        op->onExecute(ins, {Y}, 0);
        submit(e, op.get());
        EXPECT_EQ(op->route_tag(), want_tag)
            << "H=" << H << " S=" << S << " kv=" << kv;
        Y->copyToCPU(e.cmdpool);
        const auto &bits = Y->data();
        float worst = 0.f;
        const auto rf = ref.contiguous().flatten();
        for (size_t i = 0; i < bits.size(); ++i) {
            const float yv = vkop::core::bf16_to_float(bits[i]);
            const float rv = rf.data_ptr<float>()[i];
            worst = std::max(worst, std::fabs(yv - rv));
        }
        // bf16 output rounding (~2^-8 relative) plus the fp32 accumulation.
        EXPECT_LT(worst, 2e-2f)
            << "H=" << H << " S=" << S << " kv=" << kv
            << " causal=" << causal << " mask=" << use_mask;
    };
    // MHA multi-tile (S=130 > BR=128), no mask (the H3 shape), causal, mask.
    run(8, 130, 300, false, false, "cuda_flash_bf16");
    run(8, 130, 300, true, false, "cuda_flash_bf16");
    run(8, 130, 300, false, true, "cuda_flash_bf16");
    // Split path: units = Hkv * ceil(130/128) = 2 * 2 = 4 -> splits = 4
    // (kv 1024 / 256). The last split folds the bf16 output in-kernel.
    run(2, 130, 1024, false, false, "cuda_flash_bf16");
}
} // namespace cuda_attn_ns
