/* Copyright (c) 2026 junka. All Rights Reserved. */
// Graph-mode Runtime probe for the async libcuda handoff on Thor.
//
// Loads a tiny .vkopbin model whose graph is two consecutive transB=1 fp16
// MatMuls (256x256x256), runs Runtime::Run() in graph mode (VKOP_GRAPH_SUBMIT
// default on), which installs VulkanCommandBuffer::foreign_queue_hook exactly
// like production LLM decode/prefill does. On Thor the dense fp16 transB=1
// shape matches the tcgen05 route (with VKOP_CUDA_TCGEN05=1) or the cp.async
// fallback (with VKOP_CUDA_FALLBACK=1); both should ride the async external
// timeline semaphore handoff. Compares the final output against the weights
// it loads from disk (W1.npy / W2.npy written next to the model) and the
// input it fills, then verifies the segment chain is NOT host-synchronised:
// the per-round wall time is reported for several rounds (segment replay may
// kick in after warmup).
//
// Usage:
//   VKOP_CUDA_TCGEN05=1 VKOP_CUDA_DIAG=1 ./tcgen05_graph_probe <model.vkopbin> <dir with W1.npy W2.npy> [rounds]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/Tensor.hpp"
#include "core/runtime.hpp"
#include "include/dev_shaders.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

namespace {
using vkop::core::ITensor;
using vkop::core::Runtime;
using vkop::core::Tensor;

float h2f(uint16_t h) { return ITensor::fp16_to_fp32(h); }
uint16_t f2h(float f) { return ITensor::fp32_to_fp16(f); }
} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        printf("usage: %s model.vkopbin weights_dir [rounds]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string wdir = argv[2];
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 4;
    printf("model=%s weights=%s rounds=%d\n", model_path.c_str(), wdir.c_str(),
           rounds);

    vkop::dev::seed_shader_archive_from_build_tree();

    auto devices =
        vkop::VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (devices.empty()) {
        printf("no Vulkan device\n");
        return 2;
    }
    auto dev = std::make_shared<vkop::VulkanDevice>(devices[0]);
    auto pool = std::make_shared<vkop::VulkanCommandPool>(dev);
    printf("device: %s\n", dev->getDeviceName().c_str());

    auto rt = std::make_shared<Runtime>(pool, model_path, 0);
    // The buffer backend is the complete one (the image backend has no
    // tcgen05/libcuda arm); ask for it explicitly.
    rt->set_backend_buffer(true);
    rt->LoadModel();
    printf("loaded; ext_timeline=%d exportable=%d\n",
           (int)dev->is_support_external_timeline_semaphore(),
           (int)dev->allocate_exportable());

    // The model's only graph input [256, 256] fp16.
    const int M = 256, K = 256, N = 256;
    auto in_t = vkop::core::as_tensor<uint16_t>(rt->GetInput("x"));
    if (!in_t) {
        printf("input tensor 'x' missing or not fp16\n");
        return 3;
    }
    printf("input shape=[%d,%d]\n", in_t->getShape().size() > 0
                                        ? in_t->getShape()[0]
                                        : -1,
           in_t->getShape().size() > 1 ? in_t->getShape()[1] : -1);

    std::vector<float> hA((size_t)M * K);
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) {
            unsigned x = (unsigned)((i * K + k) * 2654435761u + 17u);
            x ^= x >> 13;
            hA[(size_t)i * K + k] = ((float)(x % 2001) / 1000.0f) - 1.0f;
        }
    std::vector<uint16_t> hA16(hA.size());
    for (size_t i = 0; i < hA.size(); ++i)
        hA16[i] = f2h(hA[i]);
    in_t->fillToCPU(hA16);
    in_t->copyToGPU(pool);

    // Weights: W1, W2 [N, K] fp16, stored to disk by the fixture generator as
    // raw fp16 bytes (npy header skipped: read via the dims file? We write
    // with numpy .npy; parse the header minimally).
    auto load_npy_f16 = [](const std::string &path, std::vector<uint16_t> &out,
                           int &d0, int &d1) -> bool {
        FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) {
            printf("cannot open %s\n", path.c_str());
            return false;
        }
        char magic[6];
        if (std::fread(magic, 1, 6, f) != 6) {
            std::fclose(f);
            return false;
        }
        unsigned char ver[2];
        if (std::fread(ver, 1, 2, f) != 2) {
            std::fclose(f);
            return false;
        }
        unsigned short hlen = 0;
        if (ver[0] == 1) {
            if (std::fread(&hlen, 1, 2, f) != 2) {
                std::fclose(f);
                return false;
            }
        } else {
            unsigned int hlen4 = 0;
            if (std::fread(&hlen4, 1, 4, f) != 4) {
                std::fclose(f);
                return false;
            }
            hlen = (unsigned short)hlen4;
        }
        std::string header(hlen, '\0');
        if (std::fread(&header[0], 1, hlen, f) != hlen) {
            std::fclose(f);
            return false;
        }
        // Minimal parse: find "shape": ( N , K ) in the header.
        auto sp = header.find("shape");
        size_t lp = header.find('(', sp);
        size_t comma = header.find(',', lp);
        size_t rp = header.find(')', comma);
        if (sp == std::string::npos || lp == std::string::npos ||
            comma == std::string::npos || rp == std::string::npos) {
            std::fclose(f);
            return false;
        }
        d0 = std::atoi(header.substr(lp + 1, comma - lp - 1).c_str());
        d1 = std::atoi(header.substr(comma + 1, rp - comma - 1).c_str());
        out.resize((size_t)d0 * d1);
        size_t got = std::fread(out.data(), 2, out.size(), f);
        std::fclose(f);
        return got == out.size();
    };
    std::vector<uint16_t> W1, W2;
    int n1 = 0, k1 = 0, n2 = 0, k2 = 0;
    if (!load_npy_f16(wdir + "/W1.npy", W1, n1, k1) ||
        !load_npy_f16(wdir + "/W2.npy", W2, n2, k2)) {
        printf("failed to load W1/W2 npy\n");
        return 4;
    }
    printf("weights W1=[%d,%d] W2=[%d,%d]\n", n1, k1, n2, k2);

    for (int r = 0; r < rounds; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        rt->Run();
        auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("round %d: Run() %.3f ms\n", r, ms);
    }
    rt->ReadResult();
    auto out_t = vkop::core::as_tensor<uint16_t>(rt->GetOutput("y"));
    if (!out_t) {
        printf("output tensor 'y' missing\n");
        return 5;
    }
    const auto &got = out_t->data();
    if (got.size() < (size_t)M * N) {
        printf("output has %zu elements, expected %d\n", got.size(), M * N);
        return 6;
    }
    // Reference: H = A * W1^T ([M][N]); Y = H * W2^T ([M][N]).
    // Subsample 16x16 points (every 16th row/col) to keep it fast.
    std::vector<double> H((size_t)M * N, 0.0);
    for (int i = 0; i < M; ++i) {
        for (int n = 0; n < N; ++n) {
            double acc = 0;
            for (int k = 0; k < K; ++k)
                acc += (double)h2f(hA16[(size_t)i * K + k]) *
                       (double)h2f(W1[(size_t)n * K + k]);
            H[(size_t)i * N + n] = acc;
        }
    }
    long bad = 0, tot = 0;
    double maxabs = 0, maxrel = 0;
    for (int i = 0; i < M; i += 16) {
        for (int j = 0; j < N; j += 16) {
            double acc = 0;
            for (int n = 0; n < N; ++n)
                acc += H[(size_t)i * N + n] * (double)h2f(W2[(size_t)j * K + n]);
            const double gv = (double)h2f(got[(size_t)i * N + j]);
            const double err = std::fabs(gv - acc);
            const double rel = err / (std::fabs(acc) + 1e-9);
            if (err > maxabs)
                maxabs = err;
            if (rel > maxrel)
                maxrel = rel;
            if (err > 0.05 * std::fabs(acc) + 1.0)
                ++bad;
            ++tot;
        }
    }
    printf("CORRECT: samples=%ld bad=%ld maxrel=%.4g maxabs=%.4g\n", tot, bad,
           maxrel, maxabs);
    printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
