// End-to-end: the cp.async GEMM as PTX, loaded through VK_NV_cuda_kernel_launch
// and run on vkop-style BDA buffers inside a Vulkan command buffer. This is the
// "CUDA bridge" for MatMul, end to end, no CUDA context.
//
//   gemm_bridge_probe <gemm_cpasync.ptx> [M] [N] [K]
//
// VKOP_PROBE_HOSTVIS=1 puts A/B/C in host-visible memory instead of
// device-local. Device-local is the default because that is what vkop's tensors
// use: a VRAM buffer read over the bus makes a GEMM bus-bound, which an earlier
// host-visible version of this probe measured.
//
// UNLIKE the correctness probes this one times the launch on the HOST timeline
// (50 launches batched into one command buffer, best of 10) because its point is
// the per-launch cost of the bridge, not the kernel's TF/s. It also keeps its own
// buffer-placement policy. The device/module/upload plumbing is shared.
//
// Host-only on purpose (g++ + libvulkan, no nvcc): that is the portability claim
// of the bridge. The kernel is gemm_cpasync_kernel.cu, built to PTX separately.
#include "nvx_probe_common.hpp"
#include "nvx_probe_registry.hpp"

#include <ctime>

using namespace nvx;

int run_gemm_bridge(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm_cpasync.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 2048;
    int N = argc > 3 ? atoi(argv[3]) : 2048;
    int K = argc > 4 ? atoi(argv[4]) : 2048;
    std::vector<char> ptx = slurp(ptx_path);

    const int TM = 256, TN = 128, BK = 32, THREADS = 256;
    const int SMEM = (TM * (BK + 8) + BK * (TN + 8)) * 3 * 2;
    if (M % TM || N % TN || K % BK) { printf("bad shape for tile\n"); return 1; }

    const bool want_dev = getenv("VKOP_PROBE_HOSTVIS") == nullptr;
    char what[96];
    snprintf(what, sizeof what, "%dx%dx%d memory=%s", M, N, K,
             want_dev ? "device-local (staged)" : "host-visible");
    Device d;
    if (!d.open(what)) return kSkip;
    Module m;
    if (!m.create(d, ptx)) return 1;
    VkCudaFunctionNV fn = m.fn(d, "gemm_cpasync");

    // Buffers with the probe's own placement policy: device-local (the engine's
    // case) or host-visible, chosen by env, with the same BDA flags either way.
    auto ck = [](VkResult r, const char *w) {
        if (r) { printf("FAIL %s=%d\n", w, (int)r); exit(1); }
    };
    auto mk = [&](VkDeviceSize sz, VkDeviceMemory *om) -> VkBuffer {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer b;
        ck(vkCreateBuffer(d.dev, &bci, nullptr, &b), "vkCreateBuffer");
        VkMemoryRequirements r;
        vkGetBufferMemoryRequirements(d.dev, b, &r);
        VkMemoryPropertyFlags want =
            want_dev ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                     : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        uint32_t idx = 0;
        for (uint32_t i = 0; i < d.mp.memoryTypeCount; i++)
            if ((r.memoryTypeBits & (1u << i)) &&
                (d.mp.memoryTypes[i].propertyFlags & want) == want) { idx = i; break; }
        VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &af;
        mai.allocationSize = r.size;
        mai.memoryTypeIndex = idx;
        VkDeviceMemory mm;
        ck(vkAllocateMemory(d.dev, &mai, nullptr, &mm), "vkAllocateMemory");
        ck(vkBindBufferMemory(d.dev, b, mm, 0), "vkBindBufferMemory");
        *om = mm;
        return b;
    };

    VkDeviceMemory mA, mB, mC;
    VkBuffer bA = mk((VkDeviceSize)M * K * 2, &mA),
             bB = mk((VkDeviceSize)K * N * 2, &mB),
             bC = mk((VkDeviceSize)M * N * 2, &mC);
    const VkDeviceAddress aA = addr_of(d, bA), aB = addr_of(d, bB), aC = addr_of(d, bC);

    Cmd cmd;
    cmd.init(d);
    VkCommandBuffer cb = cmd.cb;

    std::mt19937 rng(1);
    auto rnd = [&] { return rnd_small(rng); };
    std::vector<float> fA((size_t)M * K), fB((size_t)K * N);
    for (auto &v : fA) v = rnd();
    for (auto &v : fB) v = rnd();
    std::vector<unsigned short> hA((size_t)M * K), hB((size_t)K * N),
        hC((size_t)M * N, 0);
    for (size_t i = 0; i < fA.size(); i++) hA[i] = f2h(fA[i]);
    for (size_t i = 0; i < fB.size(); i++) hB[i] = f2h(fB[i]);

    // Upload A and B. Host-visible targets are mapped directly; device-local
    // ones are staged through a host-visible buffer.
    if (!want_dev) {
        void *pA, *pB, *pC;
        VKC(vkMapMemory(d.dev, mA, 0, VK_WHOLE_SIZE, 0, &pA));
        VKC(vkMapMemory(d.dev, mB, 0, VK_WHOLE_SIZE, 0, &pB));
        VKC(vkMapMemory(d.dev, mC, 0, VK_WHOLE_SIZE, 0, &pC));
        memcpy(pA, hA.data(), hA.size() * 2);
        memcpy(pB, hB.data(), hB.size() * 2);
        memset(pC, 0, (size_t)M * N * 2);
    } else {
        VkDeviceMemory mst;
        VkBuffer bst = mk_staging(d, (VkDeviceSize)std::max((size_t)M * K,
                                                           (size_t)K * N) * 2, &mst);
        void *pst;
        VKC(vkMapMemory(d.dev, mst, 0, VK_WHOLE_SIZE, 0, &pst));
        auto upload = [&](VkBuffer dst, const void *src, VkDeviceSize bytes) {
            memcpy(pst, src, bytes);
            cmd.upload(d, bst, dst, bytes);
        };
        upload(bA, hA.data(), hA.size() * 2);
        upload(bB, hB.data(), hB.size() * 2);
    }
    printf("memory: %s\n", want_dev ? "device-local (staged)" : "host-visible");

    uint64_t pa = aA, pb = aB, pc = aC;
    int32_t pM = M, pN = N, pK = K;
    const void *params[] = {&pa, &pb, &pc, &pM, &pN, &pK};
    VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
    li.function = fn;
    li.gridDimX = (uint32_t)(N / TN); li.gridDimY = (uint32_t)(M / TM); li.gridDimZ = 1;
    li.blockDimX = (uint32_t)THREADS; li.blockDimY = 1; li.blockDimZ = 1;
    li.sharedMemBytes = (uint32_t)SMEM; li.paramCount = 6; li.pParams = params;

    auto CK = (PFN_vkCmdCudaLaunchKernelNV)vkGetDeviceProcAddr(d.dev,
                                                             "vkCmdCudaLaunchKernelNV");
    auto submit = [&](VkFence fence) {
        VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &cbb));
        CK(cb, &li);
        VKC(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(d.queue, 1, &si, fence));
    };

    submit(VK_NULL_HANDLE);
    VKC(vkQueueWaitIdle(d.queue));

    // Read C back to host: direct map when host-visible, else via staging.
    if (!want_dev) {
        void *pC;
        VKC(vkMapMemory(d.dev, mC, 0, VK_WHOLE_SIZE, 0, &pC));
        memcpy(hC.data(), pC, hC.size() * 2);
    } else {
        VkDeviceMemory mst;
        VkBuffer bst = mk_staging(d, (VkDeviceSize)M * N * 2, &mst);
        cmd.download(d, bC, bst, (VkDeviceSize)hC.size() * 2);
        void *pst;
        VKC(vkMapMemory(d.dev, mst, 0, VK_WHOLE_SIZE, 0, &pst));
        memcpy(hC.data(), pst, hC.size() * 2);
    }

    int bad = 0, checked = 0;
    double worst = 0;
    for (int t = 0; t < 800; t++) {
        int i = rng() % M, j = rng() % N;
        double ref = 0;
        for (int k = 0; k < K; k++)
            ref += (double)fA[(size_t)i * K + k] * fB[(size_t)k * N + j];
        double got = h2f(hC[(size_t)i * N + j]);
        double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
        worst = std::max(worst, err);
        if (err > 1e-2) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel %.2e)\n", bad ? "FAIL" : "ok",
           bad, checked, worst);
    if (bad) return 2;

    for (int w = 0; w < 3; w++) submit(VK_NULL_HANDLE);
    VKC(vkQueueWaitIdle(d.queue));
    // Batch ITERS launches into ONE command buffer so the per-submit host cost
    // is amortized, then divide. That is the fair comparison to native timing,
    // which times a loop of launches on the same timeline.
    const int ITERS = 50;
    double best = 1e9;
    for (int r = 0; r < 10; r++) {
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence f;
        vkCreateFence(d.dev, &fc, nullptr, &f);
        VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &cbb));
        for (int i = 0; i < ITERS; i++) CK(cb, &li);
        VKC(vkEndCommandBuffer(cb));
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(d.queue, 1, &si, f));
        VKC(vkWaitForFences(d.dev, 1, &f, VK_TRUE, UINT64_MAX));
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 +
                           (t1.tv_nsec - t0.tv_nsec) / 1e6) / ITERS;
        if (ms < best) best = ms;
        vkDestroyFence(d.dev, f, nullptr);
    }
    const double tf = 2.0 * M * N * K / (best * 1e-3) / 1e12;
    printf("gemm_bridge %dx%dx%d: %.3f ms/launch  %.1f TF/s\n", M, N, K, best, tf);
    return 0;
}

REGISTER_NVX_PROBE("gemm-bridge", "cp.async GEMM via NVX, timed end to end", run_gemm_bridge);
