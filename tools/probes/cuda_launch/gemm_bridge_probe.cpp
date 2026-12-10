// End-to-end: the cp.async GEMM as PTX, loaded through VK_NV_cuda_kernel_launch
// and run on vkop-style BDA buffers inside a Vulkan command buffer. This is the
// "CUDA bridge" for MatMul, end to end, no CUDA context.
//
//   ./gemm_bridge_probe gemm_cpasync.ptx [M] [N] [K]
//
// Buffers are host-visible (dev convenience); a real vkop route would use
// device-local + the same device addresses.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <random>
#include <vector>

#define VKC(x)                                                              \
    do {                                                                    \
        VkResult r_ = (x);                                                  \
        if (r_) { printf("FAIL %s=%d line %d\n", #x, (int)r_, __LINE__); exit(1); } \
    } while (0)

static std::vector<char> slurp(const char *p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { printf("cannot open %s\n", p); exit(1); }
    std::vector<char> v((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    v.push_back(0);
    return v;
}
static unsigned short f2h(float x) {
    unsigned u; memcpy(&u, &x, 4);
    unsigned sign = (u >> 16) & 0x8000;
    int e = ((u >> 23) & 0xff) - 127;
    unsigned m = u & 0x7fffff;
    if (e > 15) return sign | 0x7c00;
    if (e < -14) return sign;
    return sign | ((e + 15) << 10) | (m >> 13);
}
static float h2f(unsigned short h) {
    unsigned sign = (h & 0x8000) << 16;
    int e = (h >> 10) & 0x1f; unsigned m = h & 0x3ff; unsigned u;
    if (e == 0) { if (!m) u = sign; else { e = -14; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; u = sign | ((e + 127) << 23) | (m << 13); } }
    else if (e == 31) u = sign | 0x7f800000 | (m << 13);
    else u = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

int main(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm_cpasync.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 2048;
    int N = argc > 3 ? atoi(argv[3]) : 2048;
    int K = argc > 4 ? atoi(argv[4]) : 2048;
    std::vector<char> ptx = slurp(ptx_path);

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst; VKC(vkCreateInstance(&ici, 0, &inst));
    uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0);
    std::vector<VkPhysicalDevice> ph(np); vkEnumeratePhysicalDevices(inst, &np, ph.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto p : ph) { VkPhysicalDeviceProperties q; vkGetPhysicalDeviceProperties(p, &q);
        if (strstr(q.deviceName, "NVIDIA")) pd = p; }
    if (!pd) { printf("no NVIDIA device\n"); return 1; }
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
    printf("device: %s\n", pp.deviceName);

    uint32_t qfc = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, 0);
    std::vector<VkQueueFamilyProperties> qfp(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfp.data());
    uint32_t qf = 0; for (uint32_t i = 0; i < qfc; i++)
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceCudaKernelLaunchFeaturesNV ckf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
    ckf.cudaKernelLaunchFeatures = VK_TRUE;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    bda.bufferDeviceAddress = VK_TRUE; bda.pNext = &ckf;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &bda;
    const char *exts[] = {"VK_NV_cuda_kernel_launch"};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = exts;
    VkDevice dev; VKC(vkCreateDevice(pd, &dci, 0, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, qf, 0, &queue);

    auto CM = (PFN_vkCreateCudaModuleNV)vkGetDeviceProcAddr(dev, "vkCreateCudaModuleNV");
    auto CF = (PFN_vkCreateCudaFunctionNV)vkGetDeviceProcAddr(dev, "vkCreateCudaFunctionNV");
    auto CK = (PFN_vkCmdCudaLaunchKernelNV)vkGetDeviceProcAddr(dev, "vkCmdCudaLaunchKernelNV");
    VkCudaModuleCreateInfoNV mci{VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV};
    mci.dataSize = ptx.size(); mci.pData = ptx.data();
    VkCudaModuleNV mod; VkResult mr = CM(dev, &mci, 0, &mod);
    printf("module -> %d\n", mr); if (mr) return 1;
    VkCudaFunctionCreateInfoNV fci{VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV};
    fci.module = mod; fci.pName = "gemm_cpasync";
    VkCudaFunctionNV fn; VkResult fr = CF(dev, &fci, 0, &fn);
    printf("function gemm_cpasync -> %d\n", fr); if (fr) return 1;

    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    // Device-local first (what vkop's tensors use: a VRAM buffer read over the
    // PCIe bus makes a GEMM bus-bound, which is what an earlier host-visible
    // version of this probe measured). Host-visible+coherent is the fallback.
    const bool want_dev =
        !(M > 0 && getenv("VKOP_PROBE_HOSTVIS"));  // host-visible via env
    auto mk = [&](VkDeviceSize sz, VkDeviceMemory *om) -> VkBuffer {
        auto ck = [](VkResult r, const char *w){ if(r){printf("FAIL %s=%d\n",w,(int)r);exit(1);} };
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer b; ck(vkCreateBuffer(dev, &bci, 0, &b), "vkCreateBuffer");
        VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
        VkMemoryPropertyFlags want = want_dev
            ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        uint32_t idx = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((r.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & want) == want) { idx = i; break; }
        VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &af; mai.allocationSize = r.size; mai.memoryTypeIndex = idx;
        VkDeviceMemory m; ck(vkAllocateMemory(dev, &mai, 0, &m), "vkAllocateMemory");
        ck(vkBindBufferMemory(dev, b, m, 0), "vkBindBufferMemory");
        *om = m; return b;
    };
    // A host-visible staging buffer for uploads/downloads.
    auto mk_staging = [&](VkDeviceSize sz, VkDeviceMemory *om) -> VkBuffer {
        auto ck = [](VkResult r, const char *w){ if(r){printf("FAIL %s=%d\n",w,(int)r);exit(1);} };
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer b; ck(vkCreateBuffer(dev, &bci, 0, &b), "vkCreateBuffer(st)");
        VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
        uint32_t idx = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((r.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { idx = i; break; }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = r.size; mai.memoryTypeIndex = idx;
        VkDeviceMemory m; ck(vkAllocateMemory(dev, &mai, 0, &m), "vkAllocateMemory(st)");
        ck(vkBindBufferMemory(dev, b, m, 0), "vkBindBufferMemory(st)");
        *om = m; return b;
    };

    const int TM = 256, TN = 128, BK = 32, THREADS = 256;
    const int SMEM = (TM * (BK + 8) + BK * (TN + 8)) * 3 * 2;
    if (M % TM || N % TN || K % BK) { printf("bad shape for tile\n"); return 1; }

    // command pool / buffer first: needed for the staging copies.
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.queueFamilyIndex = qf;
    VkCommandPool pool; VKC(vkCreateCommandPool(dev, &cp, 0, &pool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool = pool; cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cba.commandBufferCount = 1;
    VkCommandBuffer cb; VKC(vkAllocateCommandBuffers(dev, &cba, &cb));

    VkDeviceMemory mA, mB, mC;
    VkBuffer bA = mk((VkDeviceSize)M * K * 2, &mA), bB = mk((VkDeviceSize)K * N * 2, &mB),
             bC = mk((VkDeviceSize)M * N * 2, &mC);
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bi.buffer = bA; VkDeviceAddress aA = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bB; VkDeviceAddress aB = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bC; VkDeviceAddress aC = vkGetBufferDeviceAddress(dev, &bi);

    std::mt19937 rng(1);
    auto rnd = [&] { return (float)((int)(rng() % 2001) - 1000) / 4000.f; };
    std::vector<float> fA((size_t)M * K), fB((size_t)K * N);
    for (auto &v : fA) v = rnd();
    for (auto &v : fB) v = rnd();
    std::vector<unsigned short> hA((size_t)M * K), hB((size_t)K * N), hC((size_t)M * N, 0);
    for (size_t i = 0; i < fA.size(); i++) hA[i] = f2h(fA[i]);
    for (size_t i = 0; i < fB.size(); i++) hB[i] = f2h(fB[i]);

    // Upload A and B. If the target is host-visible we can map it directly;
    // otherwise stage through a host-visible buffer with a copy command.
    if (!want_dev) {
        void *pA, *pB, *pC;
        VKC(vkMapMemory(dev, mA, 0, VK_WHOLE_SIZE, 0, &pA));
        VKC(vkMapMemory(dev, mB, 0, VK_WHOLE_SIZE, 0, &pB));
        VKC(vkMapMemory(dev, mC, 0, VK_WHOLE_SIZE, 0, &pC));
        memcpy(pA, hA.data(), hA.size() * 2);
        memcpy(pB, hB.data(), hB.size() * 2);
        memset(pC, 0, (size_t)M * N * 2);
    } else {
        // device-local: stage both inputs
        VkDeviceMemory mst; VkBuffer bst = mk_staging((VkDeviceSize)std::max((size_t)M * K, (size_t)K * N) * 2, &mst);
        void *pst; VKC(vkMapMemory(dev, mst, 0, VK_WHOLE_SIZE, 0, &pst));
        auto upload = [&](VkBuffer dst, const void *src, VkDeviceSize bytes) {
            memcpy(pst, src, bytes);
            VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKC(vkBeginCommandBuffer(cb, &cbb));
            VkBufferCopy c{}; c.size = bytes;
            vkCmdCopyBuffer(cb, bst, dst, 1, &c);
            VKC(vkEndCommandBuffer(cb));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            VKC(vkQueueSubmit(queue, 1, &si, 0));
            VKC(vkQueueWaitIdle(queue));
        };
        upload(bA, hA.data(), hA.size() * 2);
        upload(bB, hB.data(), hB.size() * 2);
    }
    printf("memory: %s\n", want_dev ? "device-local (staged)" : "host-visible");

    uint64_t pa = aA, pb = aB, pc = aC; int32_t pM = M, pN = N, pK = K;
    const void *params[] = {&pa, &pb, &pc, &pM, &pN, &pK};
    VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
    li.function = fn;
    li.gridDimX = N / TN; li.gridDimY = M / TM; li.gridDimZ = 1;
    li.blockDimX = THREADS; li.blockDimY = 1; li.blockDimZ = 1;
    li.sharedMemBytes = SMEM; li.paramCount = 6; li.pParams = params;

    auto submit = [&](VkFence fence) {
        VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &cbb));
        CK(cb, &li);
        VKC(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(queue, 1, &si, fence));
    };

    submit(VK_NULL_HANDLE);
    VKC(vkQueueWaitIdle(queue));

    // Read C back to host: direct map when host-visible, else copy to staging.
    if (!want_dev) {
        void *pC; VKC(vkMapMemory(dev, mC, 0, VK_WHOLE_SIZE, 0, &pC));
        memcpy(hC.data(), pC, hC.size() * 2);
    } else {
        VkDeviceMemory mst; VkBuffer bst = mk_staging((VkDeviceSize)M * N * 2, &mst);
        VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &cbb));
        VkBufferCopy c{}; c.size = hC.size() * 2;
        vkCmdCopyBuffer(cb, bC, bst, 1, &c);
        VKC(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(queue, 1, &si, 0));
        VKC(vkQueueWaitIdle(queue));
        void *pst; VKC(vkMapMemory(dev, mst, 0, VK_WHOLE_SIZE, 0, &pst));
        memcpy(hC.data(), pst, hC.size() * 2);
    }

    int bad = 0, checked = 0; double worst = 0;
    for (int t = 0; t < 800; t++) {
        int i = rng() % M, j = rng() % N;
        double ref = 0;
        for (int k = 0; k < K; k++) ref += (double)fA[(size_t)i * K + k] * fB[(size_t)k * N + j];
        double got = h2f(hC[(size_t)i * N + j]);
        double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
        worst = std::max(worst, err);
        if (err > 1e-2) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel %.2e)\n", bad ? "FAIL" : "ok", bad, checked, worst);
    if (bad) return 2;

    for (int w = 0; w < 3; w++) submit(VK_NULL_HANDLE);
    VKC(vkQueueWaitIdle(queue));
    // Batch ITERS launches into ONE command buffer so the per-submit host cost
    // is amortized, then divide. That is the fair comparison to the native
    // timing (which times a loop of launches on the GPU timeline).
    const int ITERS = 50;
    double best = 1e9;
    for (int r = 0; r < 10; r++) {
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence f; vkCreateFence(dev, &fc, 0, &f);
        VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &cbb));
        for (int i = 0; i < ITERS; i++) CK(cb, &li);
        VKC(vkEndCommandBuffer(cb));
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(queue, 1, &si, f));
        vkWaitForFences(dev, 1, &f, VK_TRUE, UINT64_MAX);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        vkDestroyFence(dev, f, 0);
        double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / ITERS;
        if (ms < best) best = ms;
    }
    printf("gemm_bridge M=%d N=%d K=%d: %.3f ms/launch (best of 10x%d batched)  %.1f TF/s\n",
           M, N, K, best, ITERS, 2.0 * M * N * K / best / 1e9);
    return 0;
}
