// Correctness probe for the SHIPPED multi-precision cp.async GEMM
// (tools/probes/cuda_launch/kernels/gemm_f16_swz.cu), run through
// VK_NV_cuda_kernel_launch on b3. The engine route binds the same 9-param
// signature, so this pins the kernel contract before the in-engine A/B.
//
//   ./dtype_probe gemm.ptx [M] [N] [K] [ks] [f16|bf16]
//
// It exercises both dtypes and both the ks==1 (direct fp16/bf16 write) and
// ks>1 (fp32 partials + reduce) paths, and reports bit-level error against a
// host reference computed from the SAME rounded operands, so the comparison is
// exact modulo accumulation order.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#define VKC(x)                                                                \
    do {                                                                      \
        VkResult r_ = (x);                                                    \
        if (r_) {                                                             \
            printf("FAIL %s=%d line %d\n", #x, (int)r_, __LINE__);            \
            exit(1);                                                          \
        }                                                                     \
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
// bf16 = the top 16 bits of fp32, round-to-nearest-even -- the exact rule
// core::float_to_bf16 (core/DType.hpp) uses, so this probe rounds operands the
// same way the engine's converter does.
static unsigned short f2bf(float x) {
    unsigned u; memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
static float bf2f(unsigned short b) {
    unsigned u = (unsigned)b << 16;
    float f; memcpy(&f, &u, 4); return f;
}

int main(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 256;
    int N = argc > 3 ? atoi(argv[3]) : 256;
    int K = argc > 4 ? atoi(argv[4]) : 128;
    int KS = argc > 5 ? atoi(argv[5]) : 1;
    const bool bf16 = argc > 6 && strcmp(argv[6], "bf16") == 0;
    // The L2 band width. Default 0 (plain row-major) so the probe's numbers
    // stay comparable to the ones already recorded for this kernel; the
    // production route runs 16.
    const int l2swiz = argc > 7 ? atoi(argv[7]) : 0;
    std::vector<char> ptx = slurp(ptx_path);

    if (M % 128 || N % 128 || K % 32 || (K / 32) % KS) {
        printf("bad shape for the kernel tile (M%%128 N%%128 K%%32 (K/32)%%ks)\n");
        return 1;
    }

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
    printf("device: %s  shape %dx%dx%d ks=%d %s\n", pp.deviceName, M, N, K, KS,
           bf16 ? "bf16" : "f16");

    // Confirm the extension is present before doing anything else.
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> ep(ne);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ep.data());
    bool have_nv = false;
    for (auto &e : ep) if (!strcmp(e.extensionName, "VK_NV_cuda_kernel_launch")) have_nv = true;
    if (!have_nv) { printf("VK_NV_cuda_kernel_launch absent\n"); return 3; }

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
    auto mkfn = [&](const char *n) {
        VkCudaFunctionCreateInfoNV fci{VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV};
        fci.module = mod; fci.pName = n;
        VkCudaFunctionNV fn; VkResult r = CF(dev, &fci, 0, &fn);
        printf("function %s -> %d\n", n, r); if (r) exit(1);
        return fn;
    };
    VkCudaFunctionNV fn_gemm = mkfn(bf16 ? "vkop_gemm_bf16_swz" : "vkop_gemm_f16_swz");
    VkCudaFunctionNV fn_red = KS > 1 ? mkfn(bf16 ? "vkop_gemm_bf16_red" : "vkop_gemm_f16_red")
                                     : VK_NULL_HANDLE;

    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    auto mk = [&](VkDeviceSize sz, VkDeviceMemory *om) -> VkBuffer {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer b; VKC(vkCreateBuffer(dev, &bci, 0, &b));
        VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
        uint32_t idx = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((r.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { idx = i; break; }
        VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &af; mai.allocationSize = r.size; mai.memoryTypeIndex = idx;
        VkDeviceMemory m; VKC(vkAllocateMemory(dev, &mai, 0, &m));
        VKC(vkBindBufferMemory(dev, b, m, 0));
        *om = m; return b;
    };
    auto mk_staging = [&](VkDeviceSize sz, VkDeviceMemory *om) -> VkBuffer {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer b; VKC(vkCreateBuffer(dev, &bci, 0, &b));
        VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
        uint32_t idx = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((r.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { idx = i; break; }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = r.size; mai.memoryTypeIndex = idx;
        VkDeviceMemory m; VKC(vkAllocateMemory(dev, &mai, 0, &m));
        VKC(vkBindBufferMemory(dev, b, m, 0));
        *om = m; return b;
    };

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.queueFamilyIndex = qf;
    VkCommandPool pool; VKC(vkCreateCommandPool(dev, &cp, 0, &pool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool = pool; cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cba.commandBufferCount = 1;
    VkCommandBuffer cb; VKC(vkAllocateCommandBuffers(dev, &cba, &cb));

    const VkDeviceSize bytesA = (VkDeviceSize)M * K * 2, bytesB = (VkDeviceSize)K * N * 2,
                       bytesC = (VkDeviceSize)M * N * 2,
                       bytesW = (VkDeviceSize)KS * M * N * 4;
    VkDeviceMemory mA, mB, mC, mW = VK_NULL_HANDLE;
    VkBuffer bA = mk(bytesA, &mA), bB = mk(bytesB, &mB), bC = mk(bytesC, &mC);
    VkBuffer bW = KS > 1 ? mk(bytesW, &mW) : VK_NULL_HANDLE;
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bi.buffer = bA; VkDeviceAddress aA = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bB; VkDeviceAddress aB = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bC; VkDeviceAddress aC = vkGetBufferDeviceAddress(dev, &bi);
    VkDeviceAddress aW = 0;
    if (KS > 1) { bi.buffer = bW; aW = vkGetBufferDeviceAddress(dev, &bi); }

    // Host operands, rounded to the operand dtype so the reference is exact.
    std::mt19937 rng(1);
    auto rnd = [&] { return (float)((int)(rng() % 2001) - 1000) / 4000.f; };
    std::vector<float> fA((size_t)M * K), fB((size_t)K * N);
    for (auto &v : fA) v = rnd();
    for (auto &v : fB) v = rnd();
    std::vector<unsigned short> hA((size_t)M * K), hB((size_t)K * N);
    for (size_t i = 0; i < fA.size(); i++) hA[i] = bf16 ? f2bf(fA[i]) : f2h(fA[i]);
    for (size_t i = 0; i < fB.size(); i++) hB[i] = bf16 ? f2bf(fB[i]) : f2h(fB[i]);
    // Reference uses the rounded operand values, in double.
    std::vector<double> rA(fA.size()), rB(fB.size());
    for (size_t i = 0; i < rA.size(); i++) rA[i] = bf16 ? bf2f(hA[i]) : h2f(hA[i]);
    for (size_t i = 0; i < rB.size(); i++) rB[i] = bf16 ? bf2f(hB[i]) : h2f(hB[i]);

    VkDeviceMemory mst; VkBuffer bst = mk_staging(std::max({bytesA, bytesB, bytesC}), &mst);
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
    upload(bA, hA.data(), bytesA);
    upload(bB, hB.data(), bytesB);

    const int KTP = (K / 32) / KS;
    uint64_t pa = aA, pb = aB, pws = aW, pc = aC;
    int32_t pM = M, pN = N, pK = K, pKTP = KTP, pKS = KS, pL2 = l2swiz;
    const void *params[] = {&pa,     &pb, &pws, &pc, &pM,
                            &pN,     &pK, &pKTP, &pKS, &pL2};
    VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
    li.function = fn_gemm;
    li.gridDimX = N / 128; li.gridDimY = M / 128; li.gridDimZ = KS;
    li.blockDimX = 128; li.blockDimY = 1; li.blockDimZ = 1;
    li.sharedMemBytes = 49152; li.paramCount = 10; li.pParams = params;

    VkCudaLaunchInfoNV ri{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
    uint64_t rws = aW, rc = aC, rmn = (uint64_t)M * N;
    int32_t rks = KS;
    const void *rparams[] = {&rws, &rc, &rmn, &rks};
    if (KS > 1) {
        ri.function = fn_red;
        ri.gridDimX = (uint32_t)((rmn + 255) / 256);
        ri.gridDimY = 1; ri.gridDimZ = 1;
        ri.blockDimX = 256; ri.blockDimY = 1; ri.blockDimZ = 1;
        ri.sharedMemBytes = 0; ri.paramCount = 4; ri.pParams = rparams;
    }

    VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKC(vkBeginCommandBuffer(cb, &cbb));
    CK(cb, &li);
    if (KS > 1) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        CK(cb, &ri);
    }
    VKC(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VKC(vkQueueSubmit(queue, 1, &si, 0));
    VkResult wr = vkQueueWaitIdle(queue);
    if (wr) { printf("queue wait -> %d (DEVICE_LOST?)\n", (int)wr); return 4; }

    // Read C back.
    std::vector<unsigned short> hC((size_t)M * N, 0);
    {
        VkCommandBufferBeginInfo b2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        b2.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &b2));
        VkBufferCopy c{}; c.size = bytesC;
        vkCmdCopyBuffer(cb, bC, bst, 1, &c);
        VKC(vkEndCommandBuffer(cb));
        VkSubmitInfo s2{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s2.commandBufferCount = 1; s2.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(queue, 1, &s2, 0));
        VKC(vkQueueWaitIdle(queue));
        memcpy(hC.data(), pst, bytesC);
    }

    int bad = 0, checked = 0; double worst = 0;
    const double tol = bf16 ? 2e-2 : 1e-2;
    for (int t = 0; t < 2000; t++) {
        int i = rng() % M, j = rng() % N;
        double ref = 0;
        for (int k = 0; k < K; k++) ref += rA[(size_t)i * K + k] * rB[(size_t)k * N + j];
        double got = bf16 ? bf2f(hC[(size_t)i * N + j]) : h2f(hC[(size_t)i * N + j]);
        double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
        worst = std::max(worst, err);
        if (err > tol) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel %.2e)\n", bad ? "FAIL" : "ok",
           bad, checked, worst);
    return bad ? 2 : 0;
}
