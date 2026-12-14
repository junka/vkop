// Copyright 2026 @junka
// matmul-w8a8: the FOLDED int8-A MatMul the converter's --w8a8 pass emits.
//
// W8A8ActivationFold rewrites
//
//     x(f16) -> QuantizeLinear(s_a) -> xq(i8) -> DequantizeLinear -> MatMul(A, W_i8, s_w)
//
// into
//
//     MatMul(xq(i8), W_i8, s_w, x(f16))    with attribute a_scale = s_a
//
// i.e. A is the QuantizeLinear OUTPUT (int8 bytes), the fp16 tensor the pair
// quantized rides along as a trailing input for the rounds the DP4A gate cannot
// serve, and the per-tensor activation scale becomes an op attribute the kernel
// folds into its epilogue (acc * a_scale * s_w[col]).
//
// That last part is what this probe exists for: a dropped or mis-parsed
// a_scale is not a slow model, it is off by a constant factor, and the
// converter-side tests (test_w8a8_activation_fold.py) only check the graph
// rewrite. Here the kernel actually runs.
//
// A is fed PRE-QUANTIZED (round(x / s_a) clamped to int8), so there is no
// per-row requantization noise: the expected value is an exact integer dot
// product times s_a * s_w[col], and the tolerance can be tight.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "core/ShaderArchive.hpp"
#include "core/Tensor.hpp"
#include "include/dev_shaders.hpp"
#include "include/logger.hpp"
#include "ops/OperatorFactory.hpp"
#include "ops/Ops.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

#include "probe_common.hpp"

namespace vkop {
namespace probes {
namespace matmul_w8a8 {

using vkop::core::ITensor;
using vkop::core::Tensor;
using vkop::VulkanCommandBuffer;
using vkop::VulkanCommandPool;
using vkop::VulkanDevice;
using vkop::VulkanInstance;

namespace {

// Deterministic, exactly-representable multipliers so the reference is exact:
//   a_scale = 1/64, s_w[j] = (j % 4) * 1/128 + 1/256
// Each is a power-of-two sum, so `acc * a_scale * s_w` in fp32 has no rounding
// beyond one final multiply, and the fp16 OUTPUT is the only quantization.
constexpr float kAScale = 1.0F / 64.0F;

float bw_scale(int j) { return static_cast<float>(j % 4) * (1.0F / 128.0F)
                               + 1.0F / 256.0F; }

int run_case(std::shared_ptr<VulkanDevice> dev,
             const std::shared_ptr<VulkanCommandPool> &pool, int m, int k,
             int n, bool keep_fallback) {
    std::shared_ptr<VulkanDevice> dev_storage = dev;
    // The folded form: A is the int8 QuantizeLinear output, the weight is int8
    // with one fp32 scale per output column, and (optionally) the fp16 tensor
    // the pair quantized rides at index 3.
    auto aq = std::make_shared<Tensor<int8_t>>(std::vector<int>{m, k});
    auto b = std::make_shared<Tensor<int8_t>>(std::vector<int>{k, n});
    auto scale_t = std::make_shared<Tensor<float>>(std::vector<int>{n});
    auto a_f16 = std::make_shared<Tensor<uint16_t>>(std::vector<int>{m, k});
    auto out = std::make_shared<Tensor<uint16_t>>(std::vector<int>{m, n});

    std::vector<int8_t> aqv(static_cast<size_t>(m) * k);
    std::vector<int8_t> bv(static_cast<size_t>(k) * n);
    std::vector<float> sv(n);
    std::vector<uint16_t> af16v(static_cast<size_t>(m) * k);
    // The fp16 tensor's float values, for the reference's fallback-free path.
    std::vector<float> af(static_cast<size_t>(m) * k);

    for (int i = 0; i < m * k; ++i) {
        // Keep |x / a_scale| inside int8 and a multiple of the scale so the
        // quantization is exact: q in [-6, 6], x = q * a_scale.
        const int q = (i % 13) - 6;
        aqv[i] = static_cast<int8_t>(q);
        af[i] = static_cast<float>(q) * kAScale;
        af16v[i] = ITensor::fp32_to_fp16(af[i]);
    }
    for (int i = 0; i < k * n; ++i) {
        bv[i] = static_cast<int8_t>((i % 9) - 4);
    }
    for (int j = 0; j < n; ++j) {
        sv[j] = bw_scale(j);
    }

    aq->fillToCPU(aqv);
    b->fillToCPU(bv);
    scale_t->fillToCPU(sv);
    a_f16->fillToCPU(af16v);

    aq->as_storage_buffer(dev_storage);
    aq->copyToGPU(pool);
    b->as_storage_buffer(dev_storage);
    b->copyToGPU(pool);
    scale_t->as_storage_buffer(dev_storage);
    scale_t->copyToGPU(pool);
    a_f16->as_storage_buffer(dev_storage);
    a_f16->copyToGPU(pool);
    out->as_storage_buffer(dev_storage);
    out->toGPU();

    auto op = vkop::ops::create_from_type(vkop::ops::OpType::MATMUL, 1, 0,
                                          /*backend_buffer=*/true);
    op->set_runtime_device(dev, pool);
    op->setAttribute({{"a_scale", "0.015625"}});  // std::to_string(1/64)
    std::vector<std::shared_ptr<core::ITensor>> inputs{aq, b, scale_t};
    if (keep_fallback) {
        inputs.push_back(a_f16);
    }
    op->onExecute(inputs, {out}, 0);
    auto cmd = op->get_record();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    VulkanCommandBuffer::submit(dev->getComputeQueue(), info);
    cmd->wait();
    dev->wait_all_done();
    out->copyToCPU(pool);

    std::printf("  m=%d k=%d n=%d fallback_slot=%d route=%s\n", m, k, n,
                keep_fallback ? 1 : 0, op->route_info().c_str());

    // The route must be an int8-A one. If the device/selector declined, the
    // numbers below would still be right (the fp16 fallback slot) but the
    // probe would be reporting on a route it never exercised.
    const std::string route = op->route_info();
    const bool int8_a_route = route.find("w8a8") != std::string::npos ||
                              route.find("dp4a") != std::string::npos ||
                              route.find("cm2_i8") != std::string::npos;
    if (!int8_a_route) {
        std::printf("  SKIP: selector did not take an int8-A route (%s)\n",
                    route.c_str());
        return 0;
    }

    int failures = 0;
    for (int r = 0; r < m && failures == 0; ++r) {
        for (int j = 0; j < n; ++j) {
            int acc = 0;
            for (int t = 0; t < k; ++t) {
                acc += static_cast<int>(aqv[r * k + t]) *
                       static_cast<int>(bv[t * n + j]);
            }
            // The kernel's epilogue: acc * a_scale * s_w[col].
            const float want = static_cast<float>(acc) * kAScale * sv[j];
            const float got = ITensor::fp16_to_fp32((*out)[r * n + j]);
            const float tol = std::max(0.02F, std::fabs(want) * 0.01F);
            if (std::fabs(got - want) > tol) {
                std::printf("  FAIL out[%d,%d] got %f want %f (acc=%d, "
                            "a_scale=%g, s_w=%g)\n",
                            r, j, got, want, acc, kAScale, sv[j]);
                ++failures;
                break;
            }
        }
    }
    return failures;
}

} // namespace

int run_matmul_w8a8(int argc, char **argv) {
    (void)argc;
    (void)argv;
    Logger::getInstance().setLevel(LOG_ERROR);
    if (const char *archive = std::getenv("VKOP_ADA_ARCHIVE")) {
        vkop::core::ShaderArchive::set_process_default(archive);
    } else {
        vkop::dev::seed_shader_archive_from_build_tree();
    }
    if (const char *e = std::getenv("VKOP_BDA")) {
        (void)e;
    } else {
        setenv("VKOP_BDA", "1", 1);
    }

    const auto &phydevs =
        VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (phydevs.empty()) {
        std::printf("SKIP: no Vulkan device\n");
        return 0;
    }
    auto dev = std::make_shared<VulkanDevice>(phydevs[0]);
    auto pool = std::make_shared<VulkanCommandPool>(dev);
    std::printf("GPU: %s\n", dev->getDeviceName().c_str());
    if (!dev->is_support_buffer_device_address()) {
        std::printf("SKIP: buffer device address unsupported\n");
        return 0;
    }

    // Decode-shaped (batch*m <= 8, the DP4A GEMV) and a prefill-shaped tile.
    int failures = 0;
    failures += run_case(dev, pool, /*m=*/1, /*k=*/512, /*n=*/64,
                         /*keep_fallback=*/true);
    failures += run_case(dev, pool, /*m=*/4, /*k=*/512, /*n=*/128,
                         /*keep_fallback=*/true);
    failures += run_case(dev, pool, /*m=*/64, /*k=*/512, /*n=*/64,
                         /*keep_fallback=*/true);

    std::printf(failures ? "RESULT: %d FAILURE(S)\n" : "RESULT: all pass\n",
                failures);
    return failures == 0 ? 0 : 1;
}

REGISTER_PROBE("matmul-w8a8", "folded int8-A MatMul (--w8a8 form)",
               "MATMUL_W8A8_BDA_DESC_ONLY", run_matmul_w8a8);

} // namespace matmul_w8a8
} // namespace probes
} // namespace vkop
