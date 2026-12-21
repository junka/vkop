/* Copyright (c) 2026 junka. All Rights Reserved. */
// Async handoff probe for the tcgen05 CUDA route (core/CudaBridge.cpp).
//
// tcgen05_route_probe calls cuda::gemm_tcgen05 with NO foreign_queue_hook
// installed, so it only exercises the synchronous host-waiting path. This
// probe mimics what Runtime::Run() does in graph mode (core/runtime.cpp):
//   - records a Vulkan segment (here: a vkCmdCopyBuffer that installs the
//     REAL A operands, so the CUDA launch must wait for it),
//   - installs VulkanCommandBuffer::foreign_queue_hook, which closes+submits
//     that segment and calls encode(after_sem, after_val, &done_sem, &done_val)
//     exactly like the runtime lambda,
//   - calls cuda::gemm_tcgen05 inside that hook,
//   - records a second Vulkan segment that waits on the returned done_sem/
//     done_val and then copies C to D,
//   - host-waits the second segment and checks D against a CPU reference.
//
// If the CUDA->Vulkan signal ordering is wrong, D reads a stale/zero C; if the
// Vulkan->CUDA wait is wrong, CUDA multiplies the initial garbage in A.
//
// Run on Thor with:
//   VKOP_CUDA_TCGEN05=1 VKOP_CUDA_DIAG=1 ./tcgen05_async_probe [M N K [reps]]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "core/CudaBridge.hpp"
#include "core/Tensor.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "vulkan/VulkanLib.hpp"

namespace {

using vkop::core::Tensor;
using vkop::cuda::GemmDType;
using vkop::cuda::GemmF16;

uint16_t f2h(float f) { return vkop::core::ITensor::fp32_to_fp16(f); }
float h2f(uint16_t h) { return vkop::core::ITensor::fp16_to_fp32(h); }

float val(int i, int salt) {
    unsigned x = (unsigned)(i * 2654435761u + salt * 40503u);
    x ^= x >> 13;
    return ((float)(x % 2001) / 1000.0f) - 1.0f;
}

} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int M = argc > 1 ? std::atoi(argv[1]) : 1024;
    int N = argc > 2 ? std::atoi(argv[2]) : 1024;
    int K = argc > 3 ? std::atoi(argv[3]) : 1024;
    int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    const bool use_fallback = std::getenv("VKOP_PROBE_FALLBACK") != nullptr;
    // VKOP_PROBE_CHAIN=1: two back-to-back CUDA launches inside ONE round,
    // where the second multiplies the first's result (square shapes). This
    // exercises the done_val chaining between two foreign_queue_hook calls
    // and the pending list with two records queued on the same CUDA stream
    // before the Vulkan consumer waits on the second done semaphore.
    const bool chain = std::getenv("VKOP_PROBE_CHAIN") != nullptr;
    if (chain && (M != N || M != K)) {
        printf("VKOP_PROBE_CHAIN needs M == N == K\n");
        return 2;
    }
    printf("start M=%d N=%d K=%d reps=%d route=%s chain=%d\n", M, N, K, reps,
           use_fallback ? "f16_fallback" : "tcgen05", (int)chain);

    auto devices =
        vkop::VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (devices.empty()) {
        printf("no Vulkan device\n");
        return 2;
    }
    auto dev = std::make_shared<vkop::VulkanDevice>(devices[0]);
    auto pool = std::make_shared<vkop::VulkanCommandPool>(dev);
    auto queue = dev->getComputeQueue(0);
    printf("device: %s\n", dev->getDeviceName().c_str());

    const bool avail = use_fallback ? vkop::cuda::fallback_available(dev.get())
                                    : vkop::cuda::tcgen05_available(dev.get());
    const bool elig = use_fallback ? vkop::cuda::gemm_f16_eligible(M, N, K, 1, 128)
                                   : vkop::cuda::gemm_tcgen05_eligible(M, N, K);
    printf("available=%d eligible=%d ext_timeline=%d\n", (int)avail,
           (int)elig, (int)dev->is_support_external_timeline_semaphore());
    if (!avail || !elig) {
        printf("ROUTE NOT TAKEN\n");
        return 3;
    }
    if (!dev->allocate_exportable()) {
        printf("device is not allocating exportable buffers\n");
        return 4;
    }

    const size_t a_bytes = (size_t)M * K * 2;
    const size_t b_bytes = (size_t)N * K * 2;
    const size_t c_bytes = (size_t)M * N * 2;

    std::vector<uint16_t> hA(a_bytes / 2);
    for (size_t i = 0; i < hA.size(); ++i)
        hA[i] = f2h(val((int)i, 1));
    // hB is `layout_b`: tcgen05 wants [N][K] (trans_b=true), the cp.async
    // fallback wants [K][N] (trans_b=false). The CPU reference reads this
    // same layout so one checker serves both.
    std::vector<uint16_t> hB(b_bytes / 2);
    if (use_fallback) {
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n)
                hB[(size_t)k * N + n] =
                    f2h(val((int)n * K + k, 2));
    } else {
        for (size_t i = 0; i < hB.size(); ++i)
            hB[i] = f2h(val((int)i, 2));
    }

    auto a = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, K});
    auto a_good = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, K});
    auto b = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N, K});
    auto c = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, N});
    auto d = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, N});

    // A starts full of garbage at scale: the real operands only land in A
    // when the first segment's vkCmdCopyBuffer runs GPU-side.
    std::vector<uint16_t> hA_garbage(hA.size());
    for (size_t i = 0; i < hA_garbage.size(); ++i)
        hA_garbage[i] = f2h(val((int)i, 77));
    a->fillToCPU(hA_garbage);
    a_good->fillToCPU(hA);
    b->fillToCPU(hB);
    c->fillToCPU(std::vector<uint16_t>((size_t)M * N, 0));
    d->fillToCPU(std::vector<uint16_t>((size_t)M * N, 0xbeef));

    auto buf_a = a->as_storage_buffer(dev);
    auto buf_agood = a_good->as_storage_buffer(dev);
    auto buf_b = b->as_storage_buffer(dev);
    auto buf_c = c->as_storage_buffer(dev);
    auto buf_d = d->as_storage_buffer(dev);
    a->copyToGPU(pool);      // garbage
    a_good->copyToGPU(pool); // real A
    b->copyToGPU(pool);
    c->copyToGPU(pool);
    d->copyToGPU(pool);
    printf("uploaded; starting %d async-handoff rounds\n", reps);

    int bad_rounds = 0;
    double maxabs_overall = 0;
    for (int r = 0; r < reps; ++r) {
        // Runtime keeps every segment (and its signal semaphore) alive for
        // the whole round (graph_cmds_). Destroying one while it is still
        // queued or imported by CUDA is a vkDestroySemaphore-in-use bug.
        std::vector<std::shared_ptr<vkop::VulkanCommandBuffer>> keep_alive;
        auto seg1 = std::make_shared<vkop::VulkanCommandBuffer>(pool, 0, false);
        keep_alive.push_back(seg1);
        seg1->set_replayable(true);
        seg1->clearWaits();
        seg1->begin();
        // Vulkan work producing A for the CUDA launch that follows.
        buf_a->copyStageBufferToBuffer(seg1->get(), buf_agood->getBuffer(), 0,
                                       a_bytes, 0);
        seg1->end();

        // State the hook threads through, mirroring Runtime::Run().
        VkSemaphore prev_sem = VK_NULL_HANDLE;
        uint64_t prev_val = 0;
        bool async_sem_returned = false;
        std::shared_ptr<vkop::VulkanCommandBuffer> open_seg = seg1;

        vkop::VulkanCommandBuffer::foreign_queue_hook =
            [&](const vkop::VulkanCommandBuffer::ForeignEncode &encode) {
                // Close + submit the open segment (graph_submit + flush_seg_batch).
                std::vector<VkSubmitInfo> sis;
                sis.push_back(open_seg->buildSubmitInfo());
                VkSemaphore after = open_seg->getSignalSemaphore();
                uint64_t after_val = open_seg->getSignalValue();
                vkop::VulkanCommandBuffer::submit(queue, sis);
                open_seg->clearWaits();
                VkSemaphore done_sem = VK_NULL_HANDLE;
                uint64_t done_val = 0;
                encode(after, after_val, &done_sem, &done_val);
                prev_sem = done_sem;
                prev_val = done_val;
                async_sem_returned = done_sem != VK_NULL_HANDLE;
                // Open the next segment (graph_open).
                keep_alive.push_back(open_seg);
                open_seg =
                    std::make_shared<vkop::VulkanCommandBuffer>(pool, 0, false);
                keep_alive.push_back(open_seg);
                open_seg->set_replayable(true);
                open_seg->clearWaits();
                open_seg->begin();
                if (prev_sem != VK_NULL_HANDLE)
                    open_seg->addWait(prev_sem, prev_val);
            };

        GemmF16 g;
        g.M = M;
        g.N = N;
        g.K = K;
        g.ks = 1;
        g.dtype = GemmDType::kF16;
        g.trans_b = !use_fallback;
        g.a_buf = buf_a;
        g.b_buf = buf_b;
        g.c_buf = buf_c;

        auto launch = [&]() -> bool {
            return use_fallback
                       ? vkop::cuda::gemm_f16_fallback(dev.get(), g,
                                                       open_seg->get(), 2)
                       : vkop::cuda::gemm_tcgen05(dev.get(), g);
        };
        bool ran = launch();
        std::shared_ptr<vkop::VulkanBuffer> final_buf = buf_c;
        if (ran && chain) {
            // Second GEMM: C [M][N] x B [N][N]^T -> D [M][N], both square so
            // the tcgen05 contract holds. This calls foreign_queue_hook a
            // second time inside the same round; the hook closes the (empty)
            // segment after the first launch and chains its done value.
            GemmF16 g2 = g;
            g2.a_buf = buf_c;
            g2.b_buf = buf_b;
            g2.c_buf = buf_d;
            g2.a = g2.b = g2.c = 0;
            g.b_buf = buf_b;
            ran = use_fallback
                      ? vkop::cuda::gemm_f16_fallback(dev.get(), g2,
                                                      open_seg->get(), 2)
                      : vkop::cuda::gemm_tcgen05(dev.get(), g2);
            final_buf = buf_d;
        }
        vkop::VulkanCommandBuffer::foreign_queue_hook = nullptr;
        if (!ran) {
            printf("round %d: launch declined\n", r);
            return 5;
        }
        // Second segment: wait for the CUDA timeline, then copy final -> D
        // (or D is already the final output in chain mode; copy it into C so
        // the checker reads one tensor).
        if (chain) {
            buf_c->copyStageBufferToBuffer(open_seg->get(), buf_d->getBuffer(),
                                           0, c_bytes, 0);
        } else {
            buf_d->copyStageBufferToBuffer(open_seg->get(), buf_c->getBuffer(),
                                           0, c_bytes, 0);
        }
        open_seg->end();
        std::vector<VkSubmitInfo> sis2;
        sis2.push_back(open_seg->buildSubmitInfo());
        VkSemaphore s2 = open_seg->getSignalSemaphore();
        uint64_t v2 = open_seg->getSignalValue();
        vkop::VulkanCommandBuffer::submit(queue, sis2);
        open_seg->clearWaits();
        {
            auto &lib = vkop::VulkanLib::getVulkanLib();
            if (!lib.vkWaitSemaphores) {
                printf("vkWaitSemaphores not resolved\n");
                return 6;
            }
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &s2;
            wi.pValues = &v2;
            VkResult wr = lib.vkWaitSemaphores(dev->getLogicalDevice(), &wi,
                                               UINT64_MAX);
            if (wr != VK_SUCCESS) {
                printf("round %d: vkWaitSemaphores failed %d\n", r, (int)wr);
                return 6;
            }
        }
        vkop::cuda::reclaim_async(dev.get(), /*drain=*/true);
        keep_alive.clear();

        d->copyToCPU(pool);
        const auto &got = d->data();
        long bad = 0;
        double maxabs = 0;
        // Logical weight W(n, k) = val(n*K + k, 2), independent of the layout
        // the active route's kernel expects. First GEMM: C1[i][j] =
        // sum_k A[i][k] * W(j, k).
        auto wval = [&](int n, int k) {
            const uint16_t bv = use_fallback ? hB[(size_t)k * N + n]
                                             : hB[(size_t)n * K + k];
            return (double)h2f(bv);
        };
        // For chain mode precompute the full rows of C1 that the subsample
        // reads (M/16 rows), so the reference stays O(M*N*K/16).
        std::vector<double> c1_rows;
        if (chain) {
            c1_rows.resize((size_t)(M / 16) * N);
            for (int ii = 0; ii < M / 16; ++ii) {
                const int i = ii * 16;
                for (int m = 0; m < N; ++m) {
                    double acc = 0;
                    for (int k = 0; k < K; ++k)
                        acc += (double)h2f(hA[(size_t)i * K + k]) *
                               wval(m, k);
                    c1_rows[(size_t)ii * N + m] = acc;
                }
            }
        }
        for (int i = 0; i < M; i += 16) {
            for (int j = 0; j < N; j += 16) {
                double acc = 0;
                if (!chain) {
                    for (int k = 0; k < K; ++k)
                        acc += (double)h2f(hA[(size_t)i * K + k]) *
                               wval(j, k);
                } else {
                    const double *c1 = &c1_rows[(size_t)(i / 16) * N];
                    for (int m = 0; m < N; ++m)
                        acc += c1[m] * wval(j, m);
                }
                const double gv = (double)h2f(got[(size_t)i * N + j]);
                const double err = std::fabs(gv - acc);
                if (err > maxabs)
                    maxabs = err;
                if (err > 0.05 * std::fabs(acc) + 1.0)
                    ++bad;
            }
        }
        if (maxabs > maxabs_overall)
            maxabs_overall = maxabs;
        printf("round %d: done_sem=%d %s bad=%ld maxabs=%.4g\n", r,
               (int)async_sem_returned,
               async_sem_returned ? "ASYNC" : "HOST-WAIT", bad, maxabs);
        if (bad != 0)
            ++bad_rounds;
    }
    printf("ASYNC PROBE: %d/%d rounds bad, maxabs=%.4g\n", bad_rounds, reps,
           maxabs_overall);
    printf("%s\n", bad_rounds == 0 ? "PASS" : "FAIL");
    return bad_rounds == 0 ? 0 : 1;
}
