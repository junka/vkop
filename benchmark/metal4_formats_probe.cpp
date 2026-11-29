// Checks core/MetalBridge's tensor-op GEMM for every weight format against the
// CPU -- 4-bit int4 / uint4 / nf4 / nvfp4, byte int8 / fp8 e4m3 / e5m2, dense --
// with bf16 and fp16 activations (plus SwiGLU and column-bias epilogues), and
// times the LLM prefill shapes (Qwen3-VL-2B: K 2048, N 2048 / 6144).
//
//   cmake --build build-rel --target vkop -j16
//   /opt/homebrew/opt/llvm/bin/clang++ -O2 -march=armv8.2-a+fp16 -std=gnu++17 -DVK_ENABLE_BETA_EXTENSIONS -I. -Imodel \
//     -Imodel/SYSTEM -Imodel/generated -I/opt/homebrew/include \
//     benchmark/metal4_formats_probe.cpp build-rel/libvkop.a \
//     build-rel/model/libvload.a -framework Metal -framework Foundation \
//     -o build-rel/metal4_formats_probe
#include "core/MetalBridge.hpp"
#include "include/logger.hpp"
#include "vulkan/VulkanBuffer.hpp"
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
    u += 0x7FFF + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}
static float from_bf16(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t to_half(float f) { return __builtin_bit_cast(uint16_t, (_Float16)f); }
static float from_half(uint16_t h) { return float(__builtin_bit_cast(_Float16, h)); }

static float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(float(8 + m), e - 10) : std::ldexp(float(m), -9);
    return (b & 0x80) ? -v : v;
}
static float e5m2(uint8_t b) { return from_half(uint16_t(b) << 8); }
static const float kNF4[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
    0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
    0.7229568362236023f, 1.0f};
static const float kE2M1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

int main(int argc, char **argv) {
    Logger::getInstance().setLevel(LOG_ERROR);
    const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    auto dev = std::make_shared<VulkanDevice>(phydevs[0]);
    if (!metal4::supported(dev.get())) {
        printf("metal4 bridge not supported\n");
        return 1;
    }
    const bool timing = argc > 1;
    VkDevice vd = dev->getLogicalDevice();
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    // kind: 0..3 4-bit fmt, 10..12 byte fmt, 20 dense
    struct Case { const char *name; int kind, group; bool swiglu, bias; };
    const Case cases[] = {
        {"int4 g128", 0, 128, false, false}, {"int4 g32", 0, 32, false, false},
        {"int4 bias", 0, 128, false, true},  {"int4 swiglu", 0, 64, true, false},
        {"uint4 g64", 1, 64, false, false},  {"nf4 g64", 2, 64, false, false},
        {"nvfp4", 3, 16, false, false},      {"nvfp4 swiglu", 3, 16, true, false},
        {"int8", 10, 0, false, false},       {"int8 bias", 10, 0, false, true},
        {"int8 swiglu", 10, 0, true, false}, {"fp8 e4m3", 11, 0, false, false},
        {"fp8 e5m2", 12, 0, false, false},   {"dense", 20, 0, false, false},
    };
    std::mt19937 rng(7);
    int fails = 0;
    for (int half = 0; half < 2; ++half) {
        for (const auto &cs : cases) {
            const int M = timing ? 512 : 300, N = timing ? 6144 : 256, K = timing ? 2048 : 512;
            const int No = cs.swiglu ? N / 2 : N;
            const bool w4 = cs.kind < 10, w8 = cs.kind >= 10 && cs.kind < 20, dense = cs.kind == 20;
            const int G = w4 ? cs.group : K;
            std::vector<float> wf(size_t(K) * N);  // dequantized weight (pre-scale for w8)
            std::vector<float> sv(w8 ? N : size_t(K / G) * N, 1.0f);
            std::vector<float> bv(N, 0.0f);
            float gsc = 1.0f;
            auto A = std::make_shared<VulkanBuffer>(dev, size_t(M) * K * 2, use, host);
            const size_t bbytes = w4 ? size_t(K) * N / 2 : w8 ? size_t(K) * N : size_t(K) * N * 2;
            auto B = std::make_shared<VulkanBuffer>(dev, bbytes, use, host);
            auto S = std::make_shared<VulkanBuffer>(dev, std::max<size_t>(16, sv.size() * 4), use, host);
            auto Bi = std::make_shared<VulkanBuffer>(dev, size_t(N) * 4, use, host);
            auto Gs = std::make_shared<VulkanBuffer>(dev, 16, use, host);
            auto C = std::make_shared<VulkanBuffer>(dev, size_t(M) * No * 2, use, host);
            uint16_t *ap = static_cast<uint16_t *>(A->getMappedMemory());
            std::vector<float> af(size_t(M) * K);
            for (size_t i = 0; i < af.size(); ++i) {
                af[i] = float(int(rng() % 7) - 3) * 0.25f;
                ap[i] = half ? to_half(af[i]) : to_bf16(af[i]);
            }
            uint8_t *bp = static_cast<uint8_t *>(B->getMappedMemory());
            float *sp = static_cast<float *>(S->getMappedMemory());
            uint8_t *sp8 = static_cast<uint8_t *>(S->getMappedMemory());
            if (w4) {
                for (size_t i = 0; i < wf.size(); i += 2) {
                    uint8_t q0 = rng() & 15, q1 = rng() & 15;
                    bp[i / 2] = uint8_t(q0 | (q1 << 4));
                    auto dq = [&](uint8_t q) {
                        switch (cs.kind) {
                        case 0: return float(q >= 8 ? int(q) - 16 : int(q));
                        case 1: return float(q);
                        case 2: return kNF4[q];
                        default: return kE2M1[q];
                        }
                    };
                    wf[i] = dq(q0);
                    wf[i + 1] = dq(q1);
                }
                if (cs.kind == 3) {
                    gsc = 0.375f;
                    *static_cast<float *>(Gs->getMappedMemory()) = gsc;
                    for (size_t i = 0; i < sv.size(); ++i) {
                        // positive normal e4m3 codes in [2^-3, 2^1]
                        uint8_t c = uint8_t(((4 + rng() % 5) << 3) | (rng() & 7));
                        sp8[i] = c;
                        sv[i] = e4m3(c) * gsc;
                    }
                } else {
                    for (size_t i = 0; i < sv.size(); ++i)
                        sp[i] = sv[i] = std::ldexp(1.0f, int(rng() % 5) - 6);
                }
            } else if (w8) {
                for (size_t i = 0; i < wf.size(); ++i) {
                    uint8_t c = rng() & 0xFF;
                    if (cs.kind == 11) c &= 0xBF;  // |v| <= 2^4ish, no NaN
                    if (cs.kind == 12) c = (c & 0x83) | ((12 + rng() % 6) << 2);
                    bp[i] = c;
                    wf[i] = cs.kind == 10 ? float(int8_t(c)) : cs.kind == 11 ? e4m3(c) : e5m2(c);
                }
                for (int j = 0; j < N; ++j) sp[j] = sv[j] = std::ldexp(1.0f, int(rng() % 5) - 8);
            } else {
                uint16_t *bh = reinterpret_cast<uint16_t *>(bp);
                for (size_t i = 0; i < wf.size(); ++i) {
                    wf[i] = float(int(rng() % 9) - 4) * 0.125f;
                    bh[i] = half ? to_half(wf[i]) : to_bf16(wf[i]);
                }
            }
            if (cs.bias) {
                float *bb = static_cast<float *>(Bi->getMappedMemory());
                for (int j = 0; j < N; ++j) bb[j] = bv[j] = float(int(rng() % 11) - 5) * 0.5f;
            }
            memset(C->getMappedMemory(), 0xFF, size_t(M) * No * 2);
            metal4::GemmW4 g;
            g.a = A; g.b = B; g.c = C;
            g.s = dense ? nullptr : S;
            g.bias = cs.bias ? Bi : nullptr;
            g.gscale = cs.kind == 3 ? Gs : nullptr;
            g.M = M; g.N = N; g.K = K; g.group = G;
            g.fmt = w4 ? cs.kind : w8 ? cs.kind - 10 : 0;
            g.swiglu = cs.swiglu; g.w8 = w8; g.dense = dense; g.half = half;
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
            auto rnd = [&](double v) {
                return double(half ? from_half(to_half(float(v))) : from_bf16(to_bf16(float(v))));
            };
            auto col = [&](int i, int j) {
                double s = 0;
                for (int k = 0; k < K; ++k) {
                    const double w = w4 ? double(wf[size_t(k) * N + j]) * sv[size_t(k / G) * N + j]
                                        : wf[size_t(k) * N + j];
                    s += double(af[size_t(i) * K + k]) * w;
                }
                if (w8) s *= sv[j];
                if (cs.bias) s = rnd(s) + bv[j];
                return rnd(s);
            };
            const uint16_t *cp = static_cast<const uint16_t *>(C->getMappedMemory());
            int bad = 0, checked = 0;
            double worst = 0;
            for (int t = 0; t < 300; ++t) {
                const int i = t < 48 ? M - 1 - t : int(rng() % M);
                const int jo = int(rng() % No);
                double ref;
                if (cs.swiglu) {
                    const int base = (jo / 4) * 8 + (jo % 4);
                    const double gt = col(i, base), up = col(i, base + 4);
                    ref = gt / (1.0 + std::exp(-gt)) * up;
                } else {
                    ref = col(i, jo);
                }
                const uint16_t o = cp[size_t(i) * No + jo];
                const double got = half ? from_half(o) : from_bf16(o);
                const double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
                worst = std::max(worst, std::isnan(err) ? 1e9 : err);
                bad += !(err <= (half ? 1.0 / 256 : 1.0 / 64));
                ++checked;
            }
            fails += bad != 0;
            double ms = 0.0;
            if (timing) {
                run(30);
                ms = 1e30;
                for (int t = 0; t < 4; ++t) ms = std::min(ms, run(20));
            }
            printf("%-5s %-13s M=%d N=%d K=%d: %s (%d/%d bad, worst %.2g)", half ? "fp16" : "bf16",
                   cs.name, M, N, K, bad ? "FAIL" : "ok", bad, checked, worst);
            if (timing) printf("  %7.3f ms %6.2f TFLOP/s", ms, 2.0 * M * N * K / ms / 1e9);
            printf("\n");
        }
    }
    printf("%s\n", fails ? "SOME FAILED" : "all ok");
    return fails != 0;
}
