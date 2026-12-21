// Checks core/Metal3Bridge's decode GEMV on vkop buffers against the CPU and
// times it (dense fp16 / bf16, int8 W8A16 + per-column fp32 scale, fp8
// e4m3fn / e5m2 with the same scale contract, SwiGLU, M = 1..8). Completion is
// observed through the bridge's timeline semaphore with vkWaitSemaphores, i.e.
// the Metal -> Vulkan path.
//
// Build (after `cmake --build build -j6 --target vkop`):
//   /usr/bin/clang++ -O2 -std=gnu++17 -fobjc-arc \
//     -isysroot $(xcrun --show-sdk-path) \
//     -DUSE_VMA -DVK_ENABLE_BETA_EXTENSIONS \
//     -DVKOP_DEV_SHADER_ARCHIVE='"'"$PWD"'/build/vkop_shaders.bin"' \
//     -I. -Imodel -Imodel/SYSTEM -Imodel/generated -I/usr/local/include \
//     benchmark/metal3_bridge_probe.cpp build/libvkop.a build/model/libvload.a \
//     -L/usr/local/lib -lvulkan -framework Metal -framework Foundation -lobjc \
//     -o build/metal3_bridge_probe
// Run:
//   DYLD_FALLBACK_LIBRARY_PATH=/usr/local/lib \
//   VK_ICD_FILENAMES=/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json \
//   VKOP_NO_COOP=1 ./build/metal3_bridge_probe
#include "core/Metal3Bridge.hpp"
#include "include/logger.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vkop;

static float from_f16(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, 2);
    return static_cast<float>(f);
}
static uint16_t to_f16(float v) {
    _Float16 f = static_cast<_Float16>(v);
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
}
// Same bit decode as kGemvSrc's dec_byte: e4m3fn moves the sign to half bit
// 15, the rest up 7 places and scales by 2^8 (the two exponent biases differ
// by 8); e5m2 is the high byte of a half. Both are exact for finite bytes,
// subnormals included.
static float dec_e4m3(uint8_t b) {
    return from_f16(uint16_t(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7))) * 256.0f;
}
static float dec_e5m2(uint8_t b) { return from_f16(uint16_t(b) << 8); }

int main() {
    Logger::getInstance().setLevel(LOG_ERROR);
    const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (phydevs.empty()) {
        printf("no vulkan device\n");
        return 1;
    }
    auto dev = std::make_shared<VulkanDevice>(phydevs[0]);
    if (!metal3::supported(dev.get())) {
        printf("metal3 bridge not supported on %s\n", dev->getDeviceName().c_str());
        return 1;
    }
    VkDevice vd = dev->getLogicalDevice();
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    // GPU-local buffers with host-visible staging copies: a graph's weights
    // and activations live in device memory, and reading host-visible shared
    // memory from the dGPU measures PCIe, not the GEMV (~5 GB/s).
    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto cmdpool = std::make_shared<VulkanCommandPool>(dev);
    auto queue = dev->getComputeQueue(0);
    auto upload = [&](const std::shared_ptr<VulkanBuffer> &dst, const void *src,
                      size_t bytes) {
        auto stg = std::make_shared<VulkanBuffer>(dev, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host);
        memcpy(stg->getMappedMemory(), src, bytes);
        auto cmd = std::make_shared<VulkanCommandBuffer>(cmdpool, 0);
        cmd->begin();
        VkBufferCopy rg{stg->abs_offset(), dst->abs_offset(), bytes};
        vkop::vkCmdCopyBuffer(cmd->get(), stg->getBuffer(), dst->getBuffer(), 1, &rg);
        cmd->end();
        cmd->submit(queue);
        dev->wait_all_done();
    };
    auto download = [&](const std::shared_ptr<VulkanBuffer> &src, void *dst_bytes,
                        size_t bytes) {
        auto stg = std::make_shared<VulkanBuffer>(dev, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
        auto cmd = std::make_shared<VulkanCommandBuffer>(cmdpool, 0);
        cmd->begin();
        VkBufferCopy rg{src->abs_offset(), stg->abs_offset(), bytes};
        vkop::vkCmdCopyBuffer(cmd->get(), src->getBuffer(), stg->getBuffer(), 1, &rg);
        cmd->end();
        cmd->submit(queue);
        dev->wait_all_done();
        memcpy(dst_bytes, stg->getMappedMemory(), bytes);
    };

    struct Case {
        const char *name;
        int M, N, K;
        // 0 dense fp16, 1 int8, 2 fp8 e4m3fn, 3 fp8 e5m2; 1..3 carry a
        // per-column fp32 scale.
        int fmt;
        bool swiglu;
    };
    const Case cases[] = {
        {"dense q/k/v/o", 1, 2048, 2048, 0, false},
        {"dense gate/up", 1, 6144, 2048, 0, false},
        {"dense down", 1, 2048, 6144, 0, false},
        {"dense M=4", 4, 2048, 2048, 0, false},
        {"swiglu dense", 1, 6144, 2048, 0, true},
        {"int8 q/k/v/o", 1, 2048, 2048, 1, false},
        {"int8 gate/up", 1, 6144, 2048, 1, false},
        {"int8 down", 1, 2048, 6144, 1, false},
        {"int8 swiglu", 1, 6144, 2048, 1, true},
        {"int8 M=4", 4, 2048, 2048, 1, false},
        {"e4m3 q/k/v/o", 1, 2048, 2048, 2, false},
        {"e4m3 gate/up", 1, 6144, 2048, 2, false},
        {"e4m3 down", 1, 2048, 6144, 2, false},
        {"e4m3 swiglu", 1, 6144, 2048, 2, true},
        {"e4m3 M=4", 4, 2048, 2048, 2, false},
        {"e5m2 q/k/v/o", 1, 2048, 2048, 3, false},
        {"e5m2 gate/up", 1, 6144, 2048, 3, false},
        {"e5m2 swiglu", 1, 6144, 2048, 3, true},
    };
    std::mt19937 rng(7);
    for (const auto &cs : cases) {
        const int M = cs.M, N = cs.N, K = cs.K;
        const int No = cs.swiglu ? N / 2 : N;
        const size_t a_elems = size_t(M) * K;
        const size_t b_elems = size_t(K) * N;
        std::vector<float> af(a_elems);
        auto A = std::make_shared<VulkanBuffer>(dev, a_elems * 2, use, local);
        auto C = std::make_shared<VulkanBuffer>(dev, size_t(M) * No * 2, use, local);
        std::vector<uint16_t> a16(a_elems);
        for (size_t i = 0; i < af.size(); ++i) {
            af[i] = 0.5f * float(int(rng() % 5) - 2);  // -1 .. 1 in .5 steps
            a16[i] = to_f16(af[i]);
        }
        upload(A, a16.data(), a16.size() * 2);
        std::shared_ptr<VulkanBuffer> B, S;
        std::vector<float> bf;  // decoded B [K, N], row-major
        if (cs.fmt == 0) {
            B = std::make_shared<VulkanBuffer>(dev, b_elems * 2, use, local);
            bf.resize(b_elems);
            std::vector<uint16_t> b16(b_elems);
            for (size_t i = 0; i < b_elems; ++i) {
                const float v = 0.25f * float(int(rng() % 9) - 4);
                bf[i] = from_f16(to_f16(v));
                b16[i] = to_f16(v);
            }
            upload(B, b16.data(), b16.size() * 2);
        } else {
            B = std::make_shared<VulkanBuffer>(dev, b_elems, use, local);
            S = std::make_shared<VulkanBuffer>(dev, size_t(N) * 4, use, local);
            bf.resize(b_elems);
            std::vector<uint8_t> b8(b_elems);
            if (cs.fmt == 1) {
                for (size_t i = 0; i < b_elems; ++i) b8[i] = uint8_t(int(rng() % 255) - 127);
            } else {
                // Uniform over the finite e4m3fn / e5m2 byte space. e5m2's
                // exponent is capped at 18 (|v| <= 14): a uniform byte puts
                // 2^15-magnitude weights in most columns and the fp16 output
                // then overflows -- a data artifact, not a kernel bug.
                for (size_t i = 0; i < b_elems; ++i) {
                    uint8_t v;
                    do {
                        v = uint8_t(rng());
                    } while (cs.fmt == 2 ? (v & 0x7Fu) == 0x7Fu
                                         : ((v >> 2) & 0x1Fu) > 18);
                    b8[i] = v;
                }
            }
            upload(B, b8.data(), b8.size());
            std::vector<float> sv(N);
            for (int j = 0; j < N; ++j)
                sv[j] = std::ldexp(1.0f, -int(rng() % 7) - 6);  // 2^-6 .. 2^-12
            upload(S, sv.data(), sv.size() * 4);
            for (int k = 0; k < K; ++k)
                for (int j = 0; j < N; ++j) {
                    const uint8_t v = b8[size_t(k) * N + j];
                    const float w = cs.fmt == 1
                                        ? float(int(v) - ((v & 0x80u) ? 256 : 0))
                                        : cs.fmt == 2 ? dec_e4m3(v) : dec_e5m2(v);
                    bf[size_t(k) * N + j] = w * sv[j];
                }
        }
        std::vector<uint16_t> zero(size_t(M) * No, 0);
        upload(C, zero.data(), zero.size() * 2);
        metal3::Gemv g;
        g.a = A; g.b = B; g.c = C; g.s = S;
        g.M = M; g.N = N; g.K = K; g.fmt = cs.fmt;
        g.swiglu = cs.swiglu;
        auto run = [&](int reps, double *host_only = nullptr) {
            VkSemaphore sem = VK_NULL_HANDLE;
            uint64_t val = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r)
                metal3::gemv(dev.get(), g, VK_NULL_HANDLE, 0, &sem, &val);
            auto th = std::chrono::steady_clock::now();
            if (host_only)
                *host_only = std::chrono::duration<double, std::milli>(th - t0).count() / reps;
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &sem;
            wi.pValues = &val;
            vkop::vkWaitSemaphores(vd, &wi, UINT64_MAX);
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count() / reps;
        };
        run(10);
        std::vector<uint16_t> c16(size_t(M) * No);
        download(C, c16.data(), c16.size() * 2);
        const uint16_t *cp = c16.data();
        int bad = 0, checked = 0;
        double worst = 0;
        auto dot = [&](int r, int j) {
            double s = 0;
            for (int k = 0; k < K; ++k)
                s += double(af[size_t(r) * K + k]) * double(bf[size_t(k) * N + j]);
            return s;
        };
        for (int t = 0; t < 64; ++t) {
            const int r = int(rng() % M);
            double ref, got;
            if (cs.swiglu) {
                const int o = int(rng() % No);
                const int gc = (o / 4) * 8 + (o % 4);
                // epilogue rounds each product to fp16 before silu, as do the
                // Vulkan/Metal4 swiglu epilogues
                const double gt = from_f16(to_f16(float(dot(r, gc))));
                const double up = from_f16(to_f16(float(dot(r, gc + 4))));
                ref = gt / (1.0 + std::exp(-gt)) * up;
                got = from_f16(cp[size_t(r) * No + o]);
            } else {
                const int o = int(rng() % No);
                ref = dot(r, o);
                got = from_f16(cp[size_t(r) * No + o]);
            }
            const double rel = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
            worst = std::max(worst, rel);
            bad += !(rel <= 2e-2);
            ++checked;
        }
        double host_ms = 0;
        const double ms = run(200, &host_ms);
        const double wbytes = double(K) * N * (cs.fmt == 0 ? 2.0 : 1.0);
        printf("%-14s M=%d N=%5d K=%5d : %s (%d/%d bad, worst rel %.2g)  "
               "%8.4f ms  %6.1f GB/s  (host %.4f)\n",
               cs.name, M, N, K, bad ? "FAIL" : "ok", bad, checked, worst, ms,
               wbytes / ms / 1e6, host_ms);
    }
    return 0;
}
