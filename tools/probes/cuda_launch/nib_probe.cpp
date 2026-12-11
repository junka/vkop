// Correctness probe for the SHIPPED packed-nibble GEMMs in
// tools/probes/cuda_launch/kernels/gemm_f16_swz.cu, run through
// VK_NV_cuda_kernel_launch on b3.
//
//   ./nib_probe gemm.ptx [M] [N] [K] [ks] [l2swiz] [fmt] [group]
//     fmt   = nvfp4 (default) | int4 | uint4 | nf4
//     group = the K group of the fp32 scale table for int4/uint4/nf4
//             (default 64; ignored for nvfp4, which always blocks 16).
//
// B is nibbles packed two per byte along N (element 2i low, 2i+1 high),
// [K][N/2]. The scale differs by format:
//   nvfp4 : one e4m3 BYTE per (16-value K block, column) in [K/16][N], times a
//           single fp32 global factor;
//   int4/uint4/nf4 : one fp32 per (K group, column) in [K/group][N].
// out is fp16 [M, N]. Reference from the SAME rounded operands, in double.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#define VKC(x)                                                                 \
    do {                                                                       \
        VkResult r_ = (x);                                                     \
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

// Host decoders matching the kernel's tables/casts.
static float e2m1_val(unsigned c) {
    static const float cb[16] = {0.f,  0.5f, 1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                 -0.0f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return cb[c & 15u];
}
static float nf4_val(unsigned c) {
    static const float cb[16] = {
        -1.0f,      -0.6961928009986877f, -0.5250730514526367f,
        -0.39491748809814453f, -0.28444138169288635f, -0.18477343022823334f,
        -0.09105003625154495f, 0.0f,     0.07958029955625534f,
        0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f,  0.5626170039176941f,  0.7229568362236023f,
        1.0f};
    return cb[c & 15u];
}
// Decode one nibble for the given format. FMT: 0 nvfp4, 1 int4, 2 uint4, 3 nf4.
static float dec_code(int fmt, unsigned c) {
    switch (fmt) {
    case 1: return (c & 8u) ? (float)((int)(c & 15u) - 16) : (float)(c & 15u);
    case 2: return (float)(c & 15u);
    case 3: return nf4_val(c);
    default: return e2m1_val(c);
    }
}
static float e4m3_to_f(unsigned char b) {
    int s = (b >> 7) & 1, e = (b >> 3) & 0xf, m = b & 7;
    float v;
    if (e == 0) v = (float)m / 8.0f * std::pow(2.0f, -6.0f);       // subnormal
    else if (e == 15 && m == 7) return NAN;                        // NaN
    else v = (1.0f + (float)m / 8.0f) * std::pow(2.0f, (float)(e - 7));
    return s ? -v : v;
}

int main(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 256;
    int N = argc > 3 ? atoi(argv[3]) : 256;
    int K = argc > 4 ? atoi(argv[4]) : 128;
    int KS = argc > 5 ? atoi(argv[5]) : 1;
    // L2 band width (0 = row-major). Production runs 16.
    const int l2swiz = argc > 6 ? atoi(argv[6]) : 0;
    const char *fmt = argc > 7 ? argv[7] : "nvfp4";
    // FMT: 0 nvfp4, 1 int4, 2 uint4, 3 nf4.
    const int FMT = !strcmp(fmt, "int4")  ? 1
                    : !strcmp(fmt, "uint4") ? 2
                    : !strcmp(fmt, "nf4")   ? 3
                                            : 0;
    // Scale table's K group. NVFP4 always blocks 16; the group formats take it
    // from the weight (bench default 64).
    const int group = FMT == 0 ? 16 : (argc > 8 ? atoi(argv[8]) : 64);
    std::vector<char> ptx = slurp(ptx_path);

    // A scale row must cover a whole BK=32 stage: group 16 (NVFP4) and 32/64/...
    // (the group formats, group_size % 32 == 0) both divide 32.
    if (M % 128 || N % 128 || K % 32 || (K / 32) % KS ||
        (K % group) || (32 % group)) {
        printf("bad shape (M%%128 N%%128 K%%32 (K/32)%%ks K%%group 32%%group)\n");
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
    printf("device: %s  shape %dx%dx%d ks=%d fmt=%s group=%d\n", pp.deviceName, M,
           N, K, KS, fmt, group);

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
    VkCudaFunctionNV fn_gemm = mkfn(FMT == 3   ? "vkop_gemm_nf4_swz"
                                    : FMT == 2 ? "vkop_gemm_uint4_swz"
                                    : FMT == 1 ? "vkop_gemm_int4_swz"
                                               : "vkop_gemm_nvfp4_swz");
    VkCudaFunctionNV fn_red = KS > 1 ? mkfn("vkop_gemm_f16_red") : VK_NULL_HANDLE;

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

    const int ngrp = K / group;                                  // scale table rows
    const bool is_nv = FMT == 0;
    // NVFP4's block table is e4m3 BYTES [K/16][N]; the group formats are fp32
    // [K/group][N]. One buffer either way, sized to whichever is larger.
    const VkDeviceSize bytesS =
        (VkDeviceSize)ngrp * N * (is_nv ? 1 : 4);
    const VkDeviceSize bytesA = (VkDeviceSize)M * K * 2;
    const VkDeviceSize bytesB = (VkDeviceSize)K * (N / 2);      // packed nibbles
    const VkDeviceSize bytesG = 4;                              // one fp32
    const VkDeviceSize bytesC = (VkDeviceSize)M * N * 2;
    const VkDeviceSize bytesW = (VkDeviceSize)KS * M * N * 4;
    VkDeviceMemory mA, mB, mC, mS, mG, mW = VK_NULL_HANDLE;
    VkBuffer bA = mk(bytesA, &mA), bB = mk(bytesB, &mB), bC = mk(bytesC, &mC),
             bS = mk(bytesS, &mS), bG = mk(bytesG, &mG);
    VkBuffer bW = KS > 1 ? mk(bytesW, &mW) : VK_NULL_HANDLE;
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bi.buffer = bA; VkDeviceAddress aA = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bB; VkDeviceAddress aB = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bC; VkDeviceAddress aC = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bS; VkDeviceAddress aS = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bG; VkDeviceAddress aG = vkGetBufferDeviceAddress(dev, &bi);
    VkDeviceAddress aW = 0;
    if (KS > 1) { bi.buffer = bW; aW = vkGetBufferDeviceAddress(dev, &bi); }

    std::mt19937 rng(1);
    auto rnd = [&] { return (float)((int)(rng() % 2001) - 1000) / 4000.f; };
    std::vector<float> fA((size_t)M * K);
    for (auto &v : fA) v = rnd();
    std::vector<unsigned short> hA((size_t)M * K);
    for (size_t i = 0; i < fA.size(); i++) hA[i] = f2h(fA[i]);
    // B nibbles: code j%16 in column j, packed even->low, odd->high.
    std::vector<unsigned char> hB((size_t)K * (N / 2));
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N / 2; j++) {
            unsigned lo = (unsigned)((2 * j) % 16), hi = (unsigned)((2 * j + 1) % 16);
            hB[(size_t)k * (N / 2) + j] = (unsigned char)(lo | (hi << 4));
        }
    // Scale table. NVFP4: e4m3 bytes (0x38 = 1.0) with a mild per-column spread
    // so a column mis-map or wrong K block shows. Group formats: fp32 with the
    // same spread. The global factor (NVFP4 only) is a nonzero, non-1 constant
    // so a dropped factor shows.
    std::vector<unsigned char> hS(bytesS);
    std::vector<double> rS((size_t)ngrp * N);
    for (int g = 0; g < ngrp; g++)
        for (int j = 0; j < N; j++) {
            if (is_nv) {
                const unsigned char b = (unsigned char)(0x30 + (j % 8));
                hS[(size_t)g * N + j] = b;
                rS[(size_t)g * N + j] = e4m3_to_f(b);
            } else {
                const float v = 0.5f + (float)(j % 8) / 8.0f;
                reinterpret_cast<float *>(hS.data())[(size_t)g * N + j] = v;
                rS[(size_t)g * N + j] = v;
            }
        }
    std::vector<float> hG{1.0f + (float)(rng() % 100) / 200.0f};

    std::vector<double> rA(fA.size());
    for (size_t i = 0; i < rA.size(); i++) rA[i] = h2f(hA[i]);
    std::vector<double> rB((size_t)K * N);
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N; j++) {
            unsigned char byte = hB[(size_t)k * (N / 2) + j / 2];
            unsigned code = (j & 1) ? (byte >> 4) : (byte & 15);
            rB[(size_t)k * N + j] = dec_code(FMT, code);
        }

    VkDeviceMemory mst; VkBuffer bst = mk_staging(std::max({bytesA, bytesB, bytesC, bytesS}), &mst);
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
    upload(bS, hS.data(), bytesS);
    upload(bG, hG.data(), bytesG);

    const int KTP = (K / 32) / KS;
    uint64_t pa = aA, pb = aB, pws = aW, pc = aC, psc = aS, pgs = aG;
    int32_t pM = M, pN = N, pK = K, pKTP = KTP, pKS = KS, pL2 = l2swiz,
            pGrp = group;
    const void *params[] = {&pa, &pb, &pws, &pc,  &psc, &pgs, &pM,
                            &pN, &pK, &pKTP, &pKS, &pL2, &pGrp};
    VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
    li.function = fn_gemm;
    li.gridDimX = N / 128; li.gridDimY = M / 128; li.gridDimZ = KS;
    li.blockDimX = 128; li.blockDimY = 1; li.blockDimZ = 1;
    li.sharedMemBytes = 36864; li.paramCount = 13; li.pParams = params;

    VkCudaLaunchInfoNV ri{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
    uint64_t rws = aW, rc = aC, rmn = (uint64_t)M * N;
    int32_t rks = KS, rl2 = l2swiz;
    const void *rparams[] = {&rws, &rc, &rmn, &rks, &rl2};
    if (KS > 1) {
        ri.function = fn_red;
        ri.gridDimX = (uint32_t)((rmn + 255) / 256);
        ri.gridDimY = 1; ri.gridDimZ = 1;
        ri.blockDimX = 256; ri.blockDimY = 1; ri.blockDimZ = 1;
        ri.sharedMemBytes = 0; ri.paramCount = 5; ri.pParams = rparams;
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
    for (int t = 0; t < 2000; t++) {
        int i = rng() % M, j = rng() % N;
        double ref = 0;
        for (int k = 0; k < K; k++)
            ref += rA[(size_t)i * K + k] * rB[(size_t)k * N + j] *
                   rS[(size_t)(k / group) * N + j];
        if (is_nv) ref *= hG[0];   // the group formats carry no per-tensor factor
        double got = h2f(hC[(size_t)i * N + j]);
        double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
        worst = std::max(worst, err);
        if (err > 2e-2) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel %.2e)\n", bad ? "FAIL" : "ok",
           bad, checked, worst);
    return bad ? 2 : 0;
}
