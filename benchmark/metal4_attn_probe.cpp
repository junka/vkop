// Checks core/MetalBridge's tensor-op attention against the CPU: self
// attention, causal + GQA, KV-cache append (in place and with a history copy),
// an additive mask, seq-major layouts, bf16 and fp16, D 64 / 128. With an
// argument it also times LLM prefill shapes.
//
//   cmake --build build-rel --target vkop -j16
//   /opt/homebrew/opt/llvm/bin/clang++ -O2 -march=armv8.2-a+fp16 -std=gnu++17 \
//     -DVK_ENABLE_BETA_EXTENSIONS -I. -Imodel -Imodel/SYSTEM -Imodel/generated \
//     -I/opt/homebrew/include benchmark/metal4_attn_probe.cpp \
//     build-rel/libvkop.a build-rel/model/libvload.a -framework Metal \
//     -framework Foundation -o build-rel/metal4_attn_probe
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

int main(int argc, char **argv) {
    Logger::getInstance().setLevel(LOG_ERROR);
    const auto &phydevs = VulkanInstance::getVulkanInstance().getPhysicalDevices();
    auto dev = std::make_shared<VulkanDevice>(phydevs[0]);
    if (!metal4::attention_supported(dev.get())) {
        printf("metal4 attention not supported\n");
        return 1;
    }
    const bool timing = argc > 1;
    VkDevice vd = dev->getLogicalDevice();
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    struct Case {
        const char *name;
        int B, H, Hkv, S, past, D;
        bool half, causal, cache, inplace, mask, smaj;
    };
    std::vector<Case> cases = {
        {"self", 2, 4, 4, 300, 0, 128, false, false, false, false, false, false},
        {"self smaj", 1, 4, 4, 300, 0, 64, true, false, false, false, false, true},
        {"causal gqa", 1, 8, 2, 333, 0, 128, true, true, false, false, false, false},
        {"causal gqa smaj", 1, 8, 4, 270, 0, 128, false, true, false, false, false, true},
        {"cache inplace", 1, 8, 4, 260, 300, 128, true, true, true, true, false, false},
        {"cache first", 1, 8, 4, 290, 0, 128, true, true, true, true, false, false},
        {"cache hist mask", 1, 4, 2, 257, 129, 64, false, true, true, false, true, false},
        {"cache smaj bf16", 1, 8, 4, 300, 77, 128, false, true, true, true, false, true},
        {"mask only", 1, 4, 4, 280, 0, 64, true, false, false, false, true, false},
    };
    if (timing) {
        cases = {
            {"prefill 1k", 1, 16, 8, 1024, 0, 128, true, true, true, true, false, false},
            {"prefill 4k", 1, 16, 8, 4096, 0, 128, true, true, true, true, false, false},
            {"chunk 512@8k", 1, 16, 8, 512, 8192, 128, true, true, true, true, false, false},
            {"self 4k", 1, 16, 16, 4096, 0, 128, false, false, false, false, false, false},
        };
    }
    std::mt19937 rng(11);
    int fails = 0;
    for (const auto &cs : cases) {
        const int B = cs.B, H = cs.H, Hkv = cs.Hkv, S = cs.S, D = cs.D, past = cs.past;
        const int kv = past + S, cap = kv + 37;
        const bool hf = cs.half;
        auto enc = [&](float f) { return hf ? to_half(f) : to_bf16(f); };
        auto dec = [&](uint16_t h) { return hf ? from_half(h) : from_bf16(h); };
        auto mk = [&](size_t elems) {
            return std::make_shared<VulkanBuffer>(dev, std::max<size_t>(16, elems * 2), use, host);
        };
        // logical fp32 copies: q[b][h][s][d], kf/vf[b][hk][j][d] over all kv rows
        std::vector<float> qf(size_t(B) * H * S * D), kf(size_t(B) * Hkv * kv * D),
            vf(size_t(B) * Hkv * kv * D), mf(cs.mask ? size_t(B) * S * kv : 0);
        auto rnd = [&](float sc) { return float(int(rng() % 17) - 8) * sc; };
        for (auto &x : qf) x = rnd(0.125f);
        for (auto &x : kf) x = rnd(0.125f);
        for (auto &x : vf) x = rnd(0.25f);
        for (auto &x : mf) x = (rng() % 5 == 0) ? -INFINITY : rnd(0.5f);
        auto Q = mk(qf.size()), Y = mk(qf.size()), M = mk(mf.size());
        const int kvn = cs.cache ? S : kv;  // rows in the K/V tensors
        auto Kt = mk(size_t(B) * Hkv * kvn * D), Vt = mk(size_t(B) * Hkv * kvn * D);
        auto Cout = mk(size_t(2) * Hkv * cap * D), Cold = mk(size_t(2) * Hkv * cap * D);
        auto at = [&](std::shared_ptr<VulkanBuffer> &bf) {
            return static_cast<uint16_t *>(bf->getMappedMemory());
        };
        // Q / Y layout
        auto qidx = [&](int b, int h, int s, int d) {
            return cs.smaj ? ((size_t(b) * S + s) * H + h) * D + d
                           : ((size_t(b) * H + h) * S + s) * D + d;
        };
        auto kvidx = [&](int b, int hk, int j, int d) {  // in the K/V tensors
            return cs.smaj ? ((size_t(b) * kvn + j) * Hkv + hk) * D + d
                           : ((size_t(b) * Hkv + hk) * kvn + j) * D + d;
        };
        auto lidx = [&](int b, int hk, int j, int d) {
            return ((size_t(b) * Hkv + hk) * kv + j) * D + d;
        };
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < H; ++h)
                for (int s = 0; s < S; ++s)
                    for (int d = 0; d < D; ++d) at(Q)[qidx(b, h, s, d)] = enc(qf[((size_t(b) * H + h) * S + s) * D + d]);
        memset(Cout->getMappedMemory(), 0x7F, size_t(2) * Hkv * cap * D * 2);
        for (int b = 0; b < B; ++b)
            for (int hk = 0; hk < Hkv; ++hk)
                for (int j = 0; j < kv; ++j)
                    for (int d = 0; d < D; ++d) {
                        const uint16_t ke = enc(kf[lidx(b, hk, j, d)]), ve = enc(vf[lidx(b, hk, j, d)]);
                        const int jn = cs.cache ? j - past : j;
                        if (jn >= 0) {
                            at(Kt)[kvidx(b, hk, jn, d)] = ke;
                            at(Vt)[kvidx(b, hk, jn, d)] = ve;
                        } else {
                            auto &cb = cs.inplace ? Cout : Cold;
                            at(cb)[(size_t(0 * Hkv + hk) * cap + j) * D + d] = ke;
                            at(cb)[(size_t(1 * Hkv + hk) * cap + j) * D + d] = ve;
                        }
                    }
        for (size_t i = 0; i < mf.size(); ++i) at(M)[i] = enc(mf[i]);
        memset(Y->getMappedMemory(), 0xFF, qf.size() * 2);

        metal4::Attn a;
        a.q = Q; a.y = Y; a.mask = cs.mask ? M : nullptr;
        a.B = B; a.H = H; a.rep = H / Hkv; a.S = S; a.kv = kv; a.D = D;
        a.scale = 1.0f / std::sqrt(float(D));
        a.half = hf; a.causal = cs.causal;
        a.q_rs = cs.smaj ? H * D : D;
        a.q_hs = cs.smaj ? D : long(S) * D;
        a.q_bs = long(H) * S * D;
        if (cs.cache) {
            a.k = a.v = Cout; a.kn = Kt; a.vn = Vt;
            a.old = cs.inplace ? nullptr : Cold;
            a.append = true; a.Hkv = Hkv; a.past = past; a.dcap = cap; a.scap = cap;
            a.s_rs = (cs.smaj ? Hkv * D : D) / 2;
            a.s_hs = (cs.smaj ? D : S * D) / 2;
            a.k_rs = D; a.k_hs = long(cap) * D; a.k_bs = 0;
            a.v_off = long(Hkv) * cap * D;
        } else {
            a.k = Kt; a.v = Vt;
            a.k_rs = cs.smaj ? Hkv * D : D;
            a.k_hs = cs.smaj ? D : long(kv) * D;
            a.k_bs = long(Hkv) * kv * D;
        }
        auto run = [&](int reps) {
            VkSemaphore sem = VK_NULL_HANDLE;
            uint64_t val = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) metal4::attention(dev.get(), a, VK_NULL_HANDLE, 0, &sem, &val);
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
        int bad = 0, checked = 0;
        double worst = 0;
        for (int t = 0; t < (timing ? 40 : 200); ++t) {
            const int b = rng() % B, h = rng() % H, hk = h / (H / Hkv);
            const int s = t < 16 ? S - 1 - t : int(rng() % S);
            std::vector<double> sc(kv);
            double mx = -1e300;
            const int lim = cs.causal ? past + s : kv - 1;
            for (int j = 0; j < kv; ++j) {
                double acc = 0;
                for (int d = 0; d < D; ++d)
                    acc += double(dec(enc(qf[((size_t(b) * H + h) * S + s) * D + d]))) *
                           dec(enc(kf[lidx(b, hk, j, d)]));
                acc *= a.scale;
                if (cs.mask) acc += mf[(size_t(b) * S + s) * kv + j];
                if (j > lim) acc = -INFINITY;
                sc[j] = acc;
                mx = std::max(mx, acc);
            }
            double l = 0;
            for (auto &x : sc) { x = std::isinf(x) ? 0 : std::exp(x - mx); l += x; }
            for (int d = 0; d < D; d += 7) {
                double o = 0;
                for (int j = 0; j < kv; ++j) o += sc[j] * vf[lidx(b, hk, j, d)];
                o = l > 0 ? o / l : 0;
                const double got = dec(at(Y)[qidx(b, h, s, d)]);
                const double err = std::fabs(got - o);
                worst = std::max(worst, std::isnan(err) ? 1e9 : err);
                bad += !(err <= 0.02);
                ++checked;
            }
        }
        // the appended cache rows
        int cbad = 0;
        if (cs.cache) {
            for (int t = 0; t < 500; ++t) {
                const int hk = rng() % Hkv, j = rng() % kv, d = rng() % D, c = rng() % 2;
                const float want = dec(enc((c ? vf : kf)[lidx(0, hk, j, d)]));
                cbad += dec(at(Cout)[(size_t(c * Hkv + hk) * cap + j) * D + d]) != want;
            }
        }
        fails += (bad || cbad) != 0;
        printf("%-16s %s D=%d B=%d H=%d/%d S=%d past=%d: %s (%d/%d bad, worst abs %.3g, cache bad %d)",
               cs.name, hf ? "fp16" : "bf16", D, B, H, Hkv, S, past, (bad || cbad) ? "FAIL" : "ok",
               bad, checked, worst, cbad);
        if (timing) {
            run(5);
            double ms = 1e30;
            for (int t = 0; t < 4; ++t) ms = std::min(ms, run(5));
            const double fl = 4.0 * B * H * double(S) * kv * D * (cs.causal ? 1.0 - 0.5 * S / kv : 1.0);
            printf("  %.3f ms %.1f TFLOP/s", ms, fl / ms / 1e9);
        }
        printf("\n");
    }
    printf("%s\n", fails ? "SOME FAILED" : "all ok");
    return fails != 0;
}
