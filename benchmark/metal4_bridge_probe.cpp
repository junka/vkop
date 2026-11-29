// Checks core/MetalBridge's bf16 x int4 GEMM on vkop buffers against the CPU
// (plain and SwiGLU, an M that is not a tile multiple) and times it at the
// MiniMax-H3 DiT shapes. Completion is observed through the bridge's timeline
// semaphore with vkWaitSemaphores, i.e. the Metal -> Vulkan path.
//
//   cmake --build build --target vkop -j16
//   clang++ -O2 -std=gnu++17 -DUSE_VMA -DVK_ENABLE_BETA_EXTENSIONS -I. -Imodel \
//     -Imodel/SYSTEM -Imodel/generated -I/opt/homebrew/include \
//     benchmark/metal4_bridge_probe.cpp build/libvkop.a build/model/libvload.a \
//     -framework Metal -framework Foundation -o build/metal4_bridge_probe
#include "core/MetalBridge.hpp"
#include "include/logger.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vkop;

static uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);  // round to nearest even
    return uint16_t(u >> 16);
}
static float from_bf16(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int main() {
    Logger::getInstance().setLevel(LOG_ERROR);
    const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    auto dev = std::make_shared<VulkanDevice>(phydevs[0]);
    if (!metal4::supported(dev.get())) {
        printf("metal4 bridge not supported on %s\n", dev->getDeviceName().c_str());
        return 1;
    }
    VkDevice vd = dev->getLogicalDevice();
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    struct Case { const char *name; int M, N, K; bool swiglu; };
    const Case cases[] = {
        {"qkv-like", 2687, 21504, 5376, false},
        {"fc1 swiglu", 2687, 28672, 5376, true},
        {"fc2", 2687, 5376, 14336, false},
        {"small edge", 70, 128, 256, false},
        {"1080p qkv", 34919, 21504, 5376, false},
    };
    std::mt19937 rng(7);
    for (const auto &cs : cases) {
        const int M = cs.M, N = cs.N, K = cs.K, G = 128;
        const int No = cs.swiglu ? N / 2 : N;
        std::vector<int8_t> bq(size_t(K) * N);
        std::vector<float> sv(size_t(K / G) * N);
        auto A = std::make_shared<VulkanBuffer>(dev, size_t(M) * K * 2, use, host);
        auto B = std::make_shared<VulkanBuffer>(dev, size_t(K) * N / 2, use, host);
        auto S = std::make_shared<VulkanBuffer>(dev, sv.size() * 4, use, host);
        auto C = std::make_shared<VulkanBuffer>(dev, size_t(M) * No * 2, use, host);
        uint16_t *ap = static_cast<uint16_t *>(A->getMappedMemory());
        std::vector<float> af(size_t(M) * K);
        for (size_t i = 0; i < af.size(); ++i) {
            af[i] = float(int(rng() % 7) - 3) * 0.25f;
            ap[i] = to_bf16(af[i]);
        }
        uint8_t *bp = static_cast<uint8_t *>(B->getMappedMemory());
        for (size_t i = 0; i < bq.size(); ++i) bq[i] = int8_t(int(rng() % 16) - 8);
        for (size_t i = 0; i < bq.size(); i += 2)
            bp[i / 2] = uint8_t((bq[i] & 0xF) | ((bq[i + 1] & 0xF) << 4));
        float *spp = static_cast<float *>(S->getMappedMemory());
        for (size_t i = 0; i < sv.size(); ++i) spp[i] = sv[i] = std::ldexp(1.0f, int(rng() % 5) - 4);
        memset(C->getMappedMemory(), 0xFF, size_t(M) * No * 2);

        metal4::GemmW4 g{A, B, S, C, nullptr, nullptr, M, N, K, G, 0, cs.swiglu};
        auto run = [&](int reps) {
            VkSemaphore sem = VK_NULL_HANDLE;
            uint64_t val = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) metal4::gemm_w4(dev.get(), g, VK_NULL_HANDLE, 0, &sem, &val);
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &sem;
            wi.pValues = &val;
            vkop::vkWaitSemaphores(vd, &wi, UINT64_MAX);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                       .count() / reps;
        };
        run(1);
        // reference at sampled outputs (and every row of the last block)
        auto dot = [&](int i, int j) {
            double s = 0;
            for (int k = 0; k < K; ++k)
                s += double(af[size_t(i) * K + k]) * bq[size_t(k) * N + j] * sv[size_t(k / G) * N + j];
            return s;
        };
        const uint16_t *cp = static_cast<const uint16_t *>(C->getMappedMemory());
        int bad = 0, checked = 0;
        double worst = 0;
        for (int t = 0; t < 400; ++t) {
            const int i = t < 64 ? M - 1 - (t % std::min(M, 64)) : int(rng() % M);
            const int jo = int(rng() % No);
            double ref;
            if (cs.swiglu) {
                const int base = (jo / 4) * 8 + (jo % 4);
                const double gt = from_bf16(to_bf16(float(dot(i, base))));
                const double up = from_bf16(to_bf16(float(dot(i, base + 4))));
                ref = gt / (1.0 + std::exp(-gt)) * up;
            } else {
                ref = dot(i, jo);
            }
            const double got = from_bf16(cp[size_t(i) * No + jo]);
            const double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
            worst = std::max(worst, err);
            bad += !(err <= 1.0 / 64);  // bf16 output rounding is 1/256
            ++checked;
        }
        const double ms = run(3);
        printf("%-11s M=%5d N=%5d K=%5d: %s (%d/%d bad, worst rel %.2g)  %8.3f ms  %6.2f TFLOP/s\n",
               cs.name, M, N, K, bad ? "FAIL" : "ok", bad, checked, worst, ms,
               2.0 * M * N * K / ms / 1e9);
    }
    return 0;
}
