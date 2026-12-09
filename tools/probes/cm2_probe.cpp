// Copyright 2026 @junka
// cm2: VK_NV_cooperative_matrix2 int8/fp16 MatMul prototype
//
// This probe owns its OWN VkDevice. It has to: the cm2 feature structs
// (VkPhysicalDeviceCooperativeMatrix2FeaturesNV and friends) are not part of
// the 1.3.275 headers b3 ships, and more importantly vkop's VulkanDevice never
// puts them in the vkCreateDevice chain -- a pipeline built from a module that
// carries OpCapability CooperativeMatrixTensorAddressingNV is rejected on such
// a device. So the probe queries the extension through locally declared
// sTypes, enables tensor addressing, creates the device itself, and drives one
// dispatch from a .spv on the command line.
//
// Usage:
//   cm2_probe <spirv> [--m M] [--shape KxN] [--batch B]
//              [--tile WGMxWGN | CMxCNxSGMxSGN]
//              [--iters N] [--transb] [--fp16] [--seed S]
//
// The SPIR-V decides int8 vs fp16 and the tile; --tile must match the
// -DWG_M/-DWG_N (or -DCM/-DCN/-DSG_M/-DSG_N) the shader was built with,
// because the grid is derived from it. A two-number tile is a WORKGROUP-SCOPE
// kernel (grid N/WGN x M/WGM); a four-number one is the subgroup-scope form.
// --fp16 only changes the CPU reference and buffer types.
//
// Env knobs:
//   CM2_GPU=<substr>   pick the physical device by name (multi-GPU hosts)
//   CM2_COPIES=<n>     rotate n independent weight buffers per dispatch, the
//                      way bench_route keeps its working set off L2
//   CM2_DUMP=<file>    write the got matrix as text (layout debugging)
//
// Exit status: 0 all pass, 1 mismatch / setup failure. The probe flushes and
// _exit()s because b3's driver SIGSEGVs in an EGL atexit handler.
//
// Not intended for a normal `make`: the probes target builds it, but it needs
// a .spv path, so it is a hand-run diagnostic.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

// ---- cm2 declarations the 1.3.275 header lacks ---------------------------
#if VK_HEADER_VERSION < 290 && !defined(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME)
#define VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME "VK_NV_cooperative_matrix2"
#define VK_NV_COOPERATIVE_MATRIX_2_SPEC_VERSION 1
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV \
    ((VkStructureType)1000593000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV \
    ((VkStructureType)1000593002)
typedef struct VkPhysicalDeviceCooperativeMatrix2FeaturesNV {
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrixWorkgroupScope;
    VkBool32 cooperativeMatrixFlexibleDimensions;
    VkBool32 cooperativeMatrixReductions;
    VkBool32 cooperativeMatrixConversions;
    VkBool32 cooperativeMatrixPerElementOperations;
    VkBool32 cooperativeMatrixTensorAddressing;
    VkBool32 cooperativeMatrixBlockLoads;
} VkPhysicalDeviceCooperativeMatrix2FeaturesNV;
typedef struct VkPhysicalDeviceCooperativeMatrix2PropertiesNV {
    VkStructureType sType;
    void *pNext;
    uint32_t cooperativeMatrixWorkgroupScopeMaxWorkgroupSize;
    uint32_t cooperativeMatrixFlexibleDimensionsMaxDimension;
    uint32_t cooperativeMatrixWorkgroupScopeReservedSharedMemory;
} VkPhysicalDeviceCooperativeMatrix2PropertiesNV;
#endif

namespace {

void die(const char *msg) {
    std::fprintf(stderr, "cm2_probe: %s\n", msg);
    std::fflush(stderr);
    _exit(2);
}

uint32_t find_memory_type(VkPhysicalDevice pd, uint32_t bits,
                          VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    die("no memory type");
    return 0;
}

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

Buffer make_buffer(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize size,
                   VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bi, nullptr, &b.buf) != VK_SUCCESS) {
        die("vkCreateBuffer");
    }
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_memory_type(pd, mr.memoryTypeBits, props);
    if (vkAllocateMemory(dev, &ai, nullptr, &b.mem) != VK_SUCCESS) {
        die("vkAllocateMemory");
    }
    vkBindBufferMemory(dev, b.buf, b.mem, 0);
    return b;
}

// Upload `bytes` into a DEVICE_LOCAL buffer through a host-visible staging
// copy, so the timed kernel reads the same memory class a real weight would.
void upload(VkPhysicalDevice pd, VkDevice dev, VkQueue q, uint32_t qfam,
            Buffer &dst, const void *src, size_t bytes) {
    Buffer stage = make_buffer(pd, dev, bytes,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void *p = nullptr;
    vkMapMemory(dev, stage.mem, 0, bytes, 0, &p);
    std::memcpy(p, src, bytes);
    vkUnmapMemory(dev, stage.mem);

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = qfam;
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(dev, &pci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool = pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbi, &cb);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy c{};
    c.size = bytes;
    vkCmdCopyBuffer(cb, stage.buf, dst.buf, 1, &c);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(q);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyBuffer(dev, stage.buf, nullptr);
    vkFreeMemory(dev, stage.mem, nullptr);
}

void readback(VkPhysicalDevice pd, VkDevice dev, VkQueue q, uint32_t qfam,
              const Buffer &src, void *dst, size_t bytes) {
    Buffer stage = make_buffer(pd, dev, bytes,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = qfam;
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(dev, &pci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool = pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbi, &cb);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy c{};
    c.size = bytes;
    vkCmdCopyBuffer(cb, src.buf, stage.buf, 1, &c);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(q);
    void *p = nullptr;
    vkMapMemory(dev, stage.mem, 0, bytes, 0, &p);
    std::memcpy(dst, p, bytes);
    vkUnmapMemory(dev, stage.mem);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyBuffer(dev, stage.buf, nullptr);
    vkFreeMemory(dev, stage.mem, nullptr);
}

// The engine's GpuMatMulParam, mirrored field for field so the probe pushes
// exactly what MatMul.hpp pushes. The shader under test declares the same
// offsets; if this struct and the shader's uPC drift apart, the kernel reads a
// neighbouring field and the result is quietly wrong, so the offsets that
// matter are pinned here rather than trusted.
//
// Only these are written by the probe: M, N, K, batch, transB, epi_scale (the
// int8 activation's per-tensor scale) and b_shared.
struct PC {
    int M, N, K, batch;
    int fp32, transB, tile, weight_int8;
    int w8_quad, ksplit, ksplit_q, w4;
    int nf4, group, fp8, fp8_e5m2;
    int nvfp4, uint4, wide, rep;
    int rep_stride, a_dim, b_dim;
    float epi_scale;
    int epi_bias, K_act, mind_k, epi_bias_batch;
    int attn_softmax, b_shared, ks_part, bf16;
};
static_assert(sizeof(PC) == 128, "GpuMatMulParam is 128 bytes");
static_assert(offsetof(PC, epi_scale) == 92, "epi_scale offset");
static_assert(offsetof(PC, b_shared) == 116, "b_shared offset");

uint16_t f32_to_f16(float f) {
    // Round-to-nearest-even via the standard bit trick; adequate for a
    // correctness check and independent of the engine.
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -24) return static_cast<uint16_t>(sign);
    if (exp < -14) {
        mant |= 0x800000u;
        const int shift = -14 - exp;
        uint32_t h = mant >> (13 + shift);
        // round
        if ((mant >> (12 + shift)) & 1u) h += 1u;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
    if (mant & 0x1000u) h += 1u;
    return static_cast<uint16_t>(sign | h);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign | (mant ? ((127 - 15) << 23) | (mant << 13) : 0u);
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

} // namespace

int main(int argc, char **argv) {
    const char *spv_path = nullptr;
    int M = 256, K = 2048, N = 1024, iters = 16;
    int batch = 1;
    int dims_wgm = 64, dims_ck = 32, dims_wgn = 64;
    bool dims_given = false;
    int CM = 16, CN = 16, SGM = 2, SGN = 4;
    bool transb = false, fp16 = false;
    uint32_t seed = 0x1234u;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) die("missing argument value");
            return argv[++i];
        };
        if (a[0] != '-') {
            spv_path = a;
        } else if (!std::strcmp(a, "--m")) {
            M = std::atoi(next());
        } else if (!std::strcmp(a, "--shape")) {
            const char *v = next();
            const char *x = std::strchr(v, 'x');
            if (!x) die("--shape wants KxN");
            K = std::atoi(v);
            N = std::atoi(x + 1);
        } else if (!std::strcmp(a, "--tile")) {
            const char *v = next();
            if (std::sscanf(v, "%dx%dx%dx%d", &CM, &CN, &SGM, &SGN) != 4) {
                // Two numbers = a workgroup-scope tile (WGM x WGN), which the
                // grid derives as N/WGN x M/WGM; --tile parsing must come
                // before --wg since ordering is arbitrary.
                if (std::sscanf(v, "%dx%d", &CM, &CN) == 2) {
                    SGM = 0;
                    SGN = 0;
                } else {
                    die("--tile wants CMxCNxSGMxSGN or WGMxWGN");
                }
            }
        } else if (!std::strcmp(a, "--dims")) {
            const char *v = next();
            if (std::sscanf(v, "%dx%dx%d", &dims_wgm, &dims_ck, &dims_wgn) != 3) {
                die("--dims wants WGMxCKxWGN");
            }
            dims_given = true;
        } else if (!std::strcmp(a, "--batch")) {
            batch = std::atoi(next());
            if (batch < 1) die("--batch wants >= 1");
        } else if (!std::strcmp(a, "--iters")) {
            iters = std::atoi(next());
        } else if (!std::strcmp(a, "--seed")) {
            seed = static_cast<uint32_t>(std::strtoul(next(), nullptr, 0));
        } else if (!std::strcmp(a, "--transb")) {
            transb = true;
        } else if (!std::strcmp(a, "--fp16")) {
            fp16 = true;
        } else {
            std::fprintf(stderr, "unknown arg %s\n", a);
            return 2;
        }
    }
    if (!spv_path) {
        std::fprintf(stderr,
                     "usage: %s <spirv> [--m M] [--shape KxN] [--batch B] "
                     "[--tile CMxCNxSGMxSGN] [--iters N] [--transb] [--fp16]\n",
                     argv[0]);
        return 2;
    }
    FILE *f = std::fopen(spv_path, "rb");
    if (!f) die("cannot open spirv");
    std::fseek(f, 0, SEEK_END);
    const long spv_bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(static_cast<size_t>(spv_bytes) / 4);
    if (std::fread(spv.data(), 1, static_cast<size_t>(spv_bytes), f) !=
        static_cast<size_t>(spv_bytes)) {
        die("short read");
    }
    std::fclose(f);

    // ---- instance ----
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        die("vkCreateInstance");
    }
    uint32_t nphys = 0;
    vkEnumeratePhysicalDevices(inst, &nphys, nullptr);
    if (nphys == 0) die("no Vulkan device");
    std::vector<VkPhysicalDevice> phys(nphys);
    vkEnumeratePhysicalDevices(inst, &nphys, phys.data());
    const char *want_gpu = std::getenv("CM2_GPU"); // substring filter
    VkPhysicalDevice pd = phys[0];
    for (auto p : phys) {
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(p, &pr);
        if (!want_gpu || std::strstr(pr.deviceName, want_gpu)) {
            pd = p;
            break;
        }
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    std::printf("GPU: %s  api %u.%u.%u\n", props.deviceName,
                VK_VERSION_MAJOR(props.apiVersion),
                VK_VERSION_MINOR(props.apiVersion),
                VK_VERSION_PATCH(props.apiVersion));

    // ---- extension check ----
    uint32_t next_count = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &next_count, nullptr);
    std::vector<VkExtensionProperties> exts(next_count);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &next_count, exts.data());
    bool has_cm2 = false, has_cm = false;
    for (auto &e : exts) {
        if (!std::strcmp(e.extensionName,
                         VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME)) {
            has_cm2 = true;
        }
        if (!std::strcmp(e.extensionName,
                         VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
            has_cm = true;
        }
    }
    if (!has_cm2 || !has_cm) {
        std::printf("SKIP: VK_NV_cooperative_matrix2 %s, VK_KHR_cooperative_"
                    "matrix %s\n",
                    has_cm2 ? "yes" : "NO", has_cm ? "yes" : "NO");
        std::fflush(stdout);
        return 0;
    }

    // ---- feature query ----
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{};
    cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2f{};
    cm2f.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    VkPhysicalDeviceCooperativeMatrix2PropertiesNV cm2p{};
    cm2p.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm{};
    vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    VkPhysicalDevice8BitStorageFeatures s8{};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &cmf;
    cmf.pNext = &cm2f;
    cm2f.pNext = &v12;
    v12.pNext = &vmm;
    vmm.pNext = &s8;
    s8.pNext = &s16;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    // The PROPERTIES struct is a separate query: vkGetPhysicalDeviceFeatures2
    // walks VkPhysicalDevice*Features* structs only, so chaining cm2p there
    // would leave it zeroed (it did: this printed wgScopeMaxWG=0 alongside
    // workgroupScope=1, which is exactly what a never-written struct looks
    // like). Properties come through vkGetPhysicalDeviceProperties2.
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &cm2p;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    std::printf("cm2: workgroupScope=%u flexDims=%u reductions=%u conversions=%u "
                "perElem=%u tensorAddr=%u blockLoads=%u\n",
                cm2f.cooperativeMatrixWorkgroupScope,
                cm2f.cooperativeMatrixFlexibleDimensions,
                cm2f.cooperativeMatrixReductions,
                cm2f.cooperativeMatrixConversions,
                cm2f.cooperativeMatrixPerElementOperations,
                cm2f.cooperativeMatrixTensorAddressing,
                cm2f.cooperativeMatrixBlockLoads);
    std::printf("cm2 props: wgScopeMaxWG=%u flexDimsMaxDim=%u wgReservedSmem=%u\n",
                cm2p.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize,
                cm2p.cooperativeMatrixFlexibleDimensionsMaxDimension,
                cm2p.cooperativeMatrixWorkgroupScopeReservedSharedMemory);
    std::printf("features: storage8=%u storage16=%u "
                "vulkanMemoryModel=%u deviceScope=%u\n",
                s8.storageBuffer8BitAccess, s16.storageBuffer16BitAccess,
                vmm.vulkanMemoryModel, vmm.vulkanMemoryModelDeviceScope);
    // What the kernel actually needs, out of the seven cm2 features:
    //   workgroupScope  -- matmul_coop_i8_cm2.comp declares every coopmat at
    //                      gl_ScopeWorkgroup; this is the whole reason the
    //                      kernel beats the subgroup-scope prototype.
    //   tensorAddr      -- coopMatLoadTensorNV + sliceTensorLayoutNV.
    // Not needed: blockLoads (coopMatLoadTensorNV is used without a block
    // load), flexibleDimensions (tiles are the fixed WG_M x WG_N the module
    // was compiled with), reductions, conversions, perElementOperations.
    if (!cm2f.cooperativeMatrixTensorAddressing) {
        std::printf("SKIP: tensor addressing not reported (kernel needs it)\n");
        std::fflush(stdout);
        return 0;
    }
    if (!cm2f.cooperativeMatrixWorkgroupScope) {
        std::printf("SKIP: workgroup scope not reported (kernel needs it)\n");
        std::fflush(stdout);
        return 0;
    }
    // matmul_coop_i8_cm2.comp packs its epilogue straight into half2 words, so
    // odd N would straddle a row. The shipped int8 coop path gets away with odd
    // N only because it writes flat fp32 scratch and runs a pack pass; this
    // kernel deliberately has neither. Refuse the shape HERE, where the message
    // says why, instead of letting it surface as a mismatch.
    if ((N & 1) != 0) {
        std::printf("SKIP: odd N (%d) -- this kernel packs half2 output "
                    "directly; the host must gate on even N\n", N);
        std::fflush(stdout);
        return 0;
    }

    // ---- device ----
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf_en{};
    cmf_en.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    cmf_en.cooperativeMatrix = cmf.cooperativeMatrix;
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2f_en{};
    cm2f_en.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    cm2f_en.cooperativeMatrixTensorAddressing =
        cm2f.cooperativeMatrixTensorAddressing;
    // Not enabled: the kernel never issues the BLOCK form of
    // coopMatLoadTensorNV. Measured -- flipping this to 0 on b3 gives identical
    // time and identical results, so it is a device requirement the module does
    // not have (see the shader's "WHICH cm2 FEATURES" header).
    // The workgroup-scope kernel declares gl_ScopeWorkgroup, which VUID-VkDevice-
    // CooperativeMatrix2FeaturesNV-workgroupScope requires this feature to be
    // enabled for. Leaving it out still ran on b3 -- the driver does not police
    // it -- but that is luck, not conformance, and a stricter driver would
    // reject the module. Enabled from the QUERIED value so a device without it
    // is caught by the SKIP above rather than by vkCreateDevice.
    cm2f_en.cooperativeMatrixWorkgroupScope =
        cm2f.cooperativeMatrixWorkgroupScope;
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm_en{};
    vmm_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    vmm_en.vulkanMemoryModel = vmm.vulkanMemoryModel;
    vmm_en.vulkanMemoryModelDeviceScope = vmm.vulkanMemoryModelDeviceScope;
    VkPhysicalDevice8BitStorageFeatures s8_en{};
    s8_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    s8_en.storageBuffer8BitAccess = s8.storageBuffer8BitAccess;
    VkPhysicalDevice16BitStorageFeatures s16_en{};
    s16_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16_en.storageBuffer16BitAccess = s16.storageBuffer16BitAccess;
    VkPhysicalDeviceFeatures core{};
    core.shaderFloat64 = f2.features.shaderFloat64;
    core.shaderInt64 = f2.features.shaderInt64;

    const char *ext_names[] = {
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
        VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME};
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    // Queue family 0 with compute on b3; accept the first COMPUTE family.
    uint32_t qfam_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfam_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfams(qfam_count);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfam_count, qfams.data());
    uint32_t qfam = ~0u;
    for (uint32_t i = 0; i < qfam_count; i++) {
        if (qfams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfam = i;
            break;
        }
    }
    if (qfam == ~0u) die("no compute queue");
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = ext_names;
    dci.pEnabledFeatures = &core;
    dci.pNext = &cmf_en;
    cmf_en.pNext = &cm2f_en;
    cm2f_en.pNext = &vmm_en;
    vmm_en.pNext = &s8_en;
    s8_en.pNext = &s16_en;
    VkDevice dev = VK_NULL_HANDLE;
    const VkResult dr = vkCreateDevice(pd, &dci, nullptr, &dev);
    if (dr != VK_SUCCESS) {
        std::printf("FAIL: vkCreateDevice %d (cm2 extension present but "
                    "feature rejected)\n",
                    static_cast<int>(dr));
        std::fflush(stdout);
        return 1;
    }
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0, &q);

    // ---- data ----
    // --batch B stacks B independent A/A/B problems and dispatches with z = B.
    // The kernel indexes A, B and Out by gl_WorkGroupID.z, so this is the only
    // way to see a missing batch offset: with batch == 1 every slice aliases
    // batch 0 and the answer is still right.
    //
    // Each slice gets its OWN A rows (a per-batch seed), because identical A
    // slices would hide an A-offset bug the same way an unoffset Out hides the
    // epilogue's.
    const size_t a_elems = static_cast<size_t>(batch) * M * K;
    const size_t b_elems = static_cast<size_t>(batch) * K * N;
    const size_t out_words = (static_cast<size_t>(batch) * M * N + 1) / 2;
    std::vector<float> a_f(a_elems);
    std::vector<int8_t> a_q(a_elems);
    std::vector<int8_t> b_q(b_elems);
    std::vector<float> b_scale(N);
    std::vector<uint16_t> a_h, b_h;
    std::vector<float> b_deq(b_elems);
    uint32_t st = seed;
    auto lcg = [&]() {
        st = st * 1664525u + 1013904223u;
        return st;
    };
    // A values in +-[0.5, 1), as bench_route's w8a8 fill uses.
    float amax = 0.0f;
    for (size_t i = 0; i < a_elems; i++) {
        const uint32_t r = lcg();
        const float v = 0.5f + 0.5f * (static_cast<float>(r & 0xFFFF) / 65535.0f);
        a_f[i] = (r & 0x10000u) ? -v : v;
        amax = std::max(amax, std::fabs(a_f[i]));
    }
    const float a_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    for (size_t i = 0; i < a_elems; i++) {
        const float q = std::round(a_f[i] / a_scale);
        a_q[i] = static_cast<int8_t>(std::fmax(-127.0f, std::fmin(127.0f, q)));
    }
    // Weight bytes: the full int8 range, dequantized by a per-column scale of
    // 1/64 (bench_route's kInt8Scale), so the reference and the epilogue agree.
    for (size_t i = 0; i < b_elems; i++) {
        b_q[i] = static_cast<int8_t>(lcg() & 0xFFu);
    }
    // The fp16 build's epilogue multiplies by uScale too, so its per-column
    // factor is 1: the weight bytes ALREADY carry the real value through
    // b_deq. Only the int8 path needs the 1/64 dequant factor the weight
    // generator applies.
    for (int c = 0; c < N; c++) b_scale[c] = fp16 ? 1.0f : 1.0f / 64.0f;
    for (size_t i = 0; i < b_elems; i++) {
        b_deq[i] = static_cast<float>(b_q[i]) * (1.0f / 64.0f);
    }
    // Per-slice [N, K] relayout helper: within a slice the element order is
    // (k, n), and the slice base is bb * K * N in both layouts.
    auto slice_kn = [&](size_t i, int *sl, int *k, int *n) {
        const size_t per = static_cast<size_t>(K) * N;
        *sl = static_cast<int>(i / per);
        const size_t rem = i % per;
        *k = static_cast<int>(rem / N);
        *n = static_cast<int>(rem % N);
    };
    if (fp16) {
        a_h.resize(a_elems);
        b_h.resize(b_elems);
        for (size_t i = 0; i < a_elems; i++) a_h[i] = f32_to_f16(a_f[i]);
        for (size_t i = 0; i < b_elems; i++) {
            int sl = 0, k = 0, n = 0;
            slice_kn(i, &sl, &k, &n);
            b_h[static_cast<size_t>(sl) * K * N +
                (transb ? static_cast<size_t>(n) * K + k
                        : static_cast<size_t>(k) * N + n)] =
                f32_to_f16(b_deq[i]);
        }
    } else if (transb) {
        // Re-lay B as [N, K] per slice: row n holds its K bytes contiguously.
        std::vector<int8_t> bt(b_elems);
        for (size_t i = 0; i < b_elems; i++) {
            int sl = 0, k = 0, n = 0;
            slice_kn(i, &sl, &k, &n);
            bt[static_cast<size_t>(sl) * K * N +
               static_cast<size_t>(n) * K + k] = b_q[i];
        }
        b_q.swap(bt);
    }

    const VkDeviceSize a_bytes = a_elems * (fp16 ? 2 : 1);
    const VkDeviceSize b_bytes = b_elems * (fp16 ? 2 : 1);
    Buffer A = make_buffer(pd, dev, a_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    // --copies N: N independent weight buffers rotated per dispatch, the way
    // bench_route defeats L2 residency. Without it a big weight stays resident
    // across the timed chain and the kernel measures cache bandwidth, not DRAM.
    // 0/1 keeps the single-buffer path the correctness check reads back.
    int copies = 1;
    if (const char *cv = std::getenv("CM2_COPIES")) {
        copies = std::atoi(cv);
    }
    if (copies < 1) copies = 1;
    if (copies > 16) copies = 16;
    std::vector<Buffer> Bs;
    for (int i = 0; i < copies; i++) {
        Bs.push_back(make_buffer(pd, dev, b_bytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        upload(pd, dev, q, qfam, Bs.back(),
               fp16 ? (const void *)b_h.data() : (const void *)b_q.data(),
               b_bytes);
    }
    // Descriptor sets are allocated 16 deep regardless of `copies` so the
    // rotated path needs no re-allocation.
    const int kMaxCopies = 16;
    Buffer S = make_buffer(pd, dev, N * sizeof(float),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    Buffer O = make_buffer(pd, dev, out_words * sizeof(uint32_t),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(pd, dev, q, qfam, A, fp16 ? (const void *)a_h.data()
                                    : (const void *)a_q.data(),
           a_bytes);
    {
        void *p = nullptr;
        vkMapMemory(dev, S.mem, 0, N * sizeof(float), 0, &p);
        std::memcpy(p, b_scale.data(), N * sizeof(float));
        vkUnmapMemory(dev, S.mem);
    }

    // ---- pipeline ----
    VkDescriptorSetLayoutBinding binds[5]{};
    for (int i = 0; i < 5; i++) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 5;
    dsl.pBindings = binds;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &set_layout);
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PC);
    VkPipelineLayoutCreateInfo plc{};
    plc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &set_layout;
    plc.pushConstantRangeCount = 1;
    plc.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &plc, nullptr, &layout);

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) {
        die("vkCreateShaderModule");
    }
    // --dims WGMxCKxWGN: specialize a -DSC_DIMS build's geometry. Three uint
    // specialization constants, ids 0/1/2, matching the shader's declaration
    // order. This is what tells a driver that the OpTypeCooperativeMatrixKHR
    // shape operands are constants -- if it refuses, the extension cannot be
    // driven from one module.
    VkSpecializationMapEntry spec_entries[3] = {};
    uint32_t spec_data[3] = {64u, 32u, 64u};
    VkSpecializationInfo spec_info{};
    if (dims_given) {
        spec_data[0] = static_cast<uint32_t>(dims_wgm);
        spec_data[1] = static_cast<uint32_t>(dims_ck);
        spec_data[2] = static_cast<uint32_t>(dims_wgn);
        for (int i = 0; i < 3; i++) {
            spec_entries[i].constantID = static_cast<uint32_t>(i);
            spec_entries[i].offset = static_cast<uint32_t>(i * sizeof(uint32_t));
            spec_entries[i].size = sizeof(uint32_t);
        }
        spec_info.mapEntryCount = 3;
        spec_info.pMapEntries = spec_entries;
        spec_info.dataSize = sizeof(spec_data);
        spec_info.pData = spec_data;
    }
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = dims_given ? &spec_info : nullptr;
    cpci.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult pr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci,
                                                 nullptr, &pipe);
    if (pr != VK_SUCCESS) {
        std::printf("FAIL: vkCreateComputePipelines %d\n",
                    static_cast<int>(pr));
        std::fflush(stdout);
        return 1;
    }

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 5 * static_cast<uint32_t>(kMaxCopies);
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = static_cast<uint32_t>(kMaxCopies);
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dp);
    // One descriptor set per weight copy: the timed chain rebinds the set
    // instead of rewriting a descriptor, which is what makes rotating copies a
    // fair comparison against bench_route.
    std::vector<VkDescriptorSet> dss(static_cast<size_t>(copies), VK_NULL_HANDLE);
    for (int ci = 0; ci < copies; ci++) {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &set_layout;
        vkAllocateDescriptorSets(dev, &dsai, &dss[ci]);
        // Bindings 0..4 match the shader: Out, InA, InB, Scratch, Scale. The
        // scratch slot (3) is declared but never written by this kernel, so the
        // output buffer is bound there purely to satisfy the layout.
        VkDescriptorBufferInfo infos[5] = {{O.buf, 0, VK_WHOLE_SIZE},
                                           {A.buf, 0, VK_WHOLE_SIZE},
                                           {Bs[ci].buf, 0, VK_WHOLE_SIZE},
                                           {O.buf, 0, VK_WHOLE_SIZE},
                                           {S.buf, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[5]{};
        for (int i = 0; i < 5; i++) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = dss[ci];
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(dev, 5, writes, 0, nullptr);
    }

    // ---- record: one chain of `iters` dispatches between two timestamps ----
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qpool = VK_NULL_HANDLE;
    vkCreateQueryPool(dev, &qpci, nullptr, &qpool);
    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex = qfam;
    VkCommandPool cpool = VK_NULL_HANDLE;
    vkCreateCommandPool(dev, &cpi, nullptr, &cpool);
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbai, &cb);

    PC pc{};
    pc.M = M;
    pc.N = N;
    pc.K = K;
    pc.batch = batch;
    pc.transB = transb ? 1 : 0;
    // The int8 activation's per-tensor scale, at the engine's epi_scale offset.
    // (The fp16 build ignores it: its weights already carry the real value.)
    pc.epi_scale = a_scale;
    pc.rep = 1;
    pc.b_shared = 0;
    // --tile also accepts WGMxWGN (two numbers) for a workgroup-scope kernel.
    //
    // GRID ORDER MUST MATCH THE SHADER: x is M, y is N. The kernel maps
    // m0 = WorkGroupID.x * WG_M and n0 = WorkGroupID.y * WG_N (a deliberate
    // transpose of the obvious mapping -- it is what keeps one weight column
    // block resident in L2, see the GRID ORDER note in
    // matmul_coop_i8_cm2.comp). Send this the other way round and every
    // workgroup computes a tile at the wrong origin: the first row block comes
    // out right by luck and everything past the first tile is zero.
    const bool wg_scope = SGM == 0;
    const uint32_t gx = wg_scope
                            ? (static_cast<uint32_t>(M) + CM - 1) / CM
                            : (static_cast<uint32_t>(M) + CM * SGM - 1) /
                                  (CM * SGM);
    const uint32_t gy = wg_scope
                            ? (static_cast<uint32_t>(N) + CN - 1) / CN
                            : (static_cast<uint32_t>(N) + CN * SGN - 1) /
                                  (CN * SGN);
    // Workgroup scope has one tile per dispatch; the subgroup-scope form
    // covers CM*SGM by CN*SGN.
    const int tile_m = wg_scope ? CM : CM * SGM;
    const int tile_n = wg_scope ? CN : CN * SGN;
    std::printf("dispatch %ux%ux%d tile %dx%d (grid origin %ux%u)\n", gx, gy,
                batch, tile_m, tile_n, gx, gy);

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &cbbi);
    vkCmdResetQueryPool(cb, qpool, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC),
                       &pc);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, 0);
    for (int i = 0; i < iters; i++) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                1, &dss[static_cast<size_t>(i) % dss.size()],
                                0, nullptr);
        vkCmdDispatch(cb, gx, gy, static_cast<uint32_t>(batch));
        // Synchronisation between repetitions only; the measured chain has the
        // same barrier shape bench_route's record_chain uses, so per-dispatch
        // times stay comparable.
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, 1);
    vkEndCommandBuffer(cb);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    // Warm up (pipeline/clock), then measure.
    for (int w = 0; w < 3; w++) {
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q);
    }
    double ms = 0.0;
    for (int r = 0; r < 5; r++) {
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q);
        uint64_t ts[2] = {0, 0};
        vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts,
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        const double one = static_cast<double>(ts[1] - ts[0]) *
                           static_cast<double>(props.limits.timestampPeriod) *
                           1e-6 / iters;
        if (r == 0 || one < ms) ms = one;
    }
    std::printf("cm2 kernel: %.1f us/dispatch  (%.1f GB/s weight)\n", ms * 1e3,
                static_cast<double>(b_bytes) / (ms * 1e-3) / 1e9);

    // ---- correctness ----
    // Every batch slice is checked; `ref` and `out` are both indexed as
    // bb * M * N + r * N + j, which is the layout the kernel writes.
    std::vector<uint32_t> out(out_words);
    readback(pd, dev, q, qfam, O, out.data(), out_words * sizeof(uint32_t));
    const size_t slice_elems = static_cast<size_t>(M) * N;
    const size_t total_elems = static_cast<size_t>(batch) * slice_elems;
    double ref_max = 1e-30;
    std::vector<double> ref(total_elems, 0.0);
    for (int bb = 0; bb < batch; bb++) {
        const size_t ab = static_cast<size_t>(bb) * M * K;
        const size_t bbb = static_cast<size_t>(bb) * K * N;
        double *refb = &ref[static_cast<size_t>(bb) * slice_elems];
        for (int r = 0; r < M; r++) {
            for (int k = 0; k < K; k++) {
                const double av =
                    fp16 ? f16_to_f32(a_h[ab + static_cast<size_t>(r) * K + k])
                         : static_cast<double>(
                               a_q[ab + static_cast<size_t>(r) * K + k]) *
                               a_scale;
                const float *wr = &b_deq[bbb + static_cast<size_t>(k) * N];
                double *o = &refb[static_cast<size_t>(r) * N];
                for (int j = 0; j < N; j++) o[j] += av * wr[j];
            }
        }
    }
    for (double v : ref) ref_max = std::max(ref_max, std::fabs(v));
    double err = 0.0;
    size_t wrong = 0;
    for (size_t flat = 0; flat < total_elems; flat++) {
        const uint32_t w = out[flat >> 1];
        const uint16_t h = static_cast<uint16_t>(
            (flat & 1) ? (w >> 16) : (w & 0xFFFF));
        const double got = f16_to_f32(h);
        const double d = std::isfinite(got) ? std::fabs(got - ref[flat]) : 1e30;
        err = std::max(err, d);
        if (d > 2e-2 * ref_max) wrong++;
    }
    std::printf("err=%.2e (rel) wrong=%zu/%zu\n", err / ref_max, wrong,
                total_elems);
    // Diagnostic: the first mismatching element plus a 4x4 got/ref window, so a
    // transposed, offset or A/B-swapped layout is visible without a dump file.
    if (wrong > 0) {
        size_t first_bad = total_elems;
        for (size_t flat = 0; flat < total_elems; flat++) {
            const uint32_t w = out[flat >> 1];
            const uint16_t h = static_cast<uint16_t>(
                (flat & 1) ? (w >> 16) : (w & 0xFFFF));
            if (std::fabs(f16_to_f32(h) - ref[flat]) > 2e-2 * ref_max) {
                first_bad = flat;
                break;
            }
        }
        const int fb = static_cast<int>(first_bad / slice_elems);
        const int fr = static_cast<int>((first_bad % slice_elems) / N);
        const int fc = static_cast<int>((first_bad % slice_elems) % N);
        std::printf("first mismatch b=%d [%d,%d]: got %g ref %g\n", fb, fr, fc,
                    [&] {
                        const uint32_t w = out[first_bad >> 1];
                        return f16_to_f32(static_cast<uint16_t>(
                            (first_bad & 1) ? (w >> 16) : (w & 0xFFFF)));
                    }(),
                    ref[first_bad]);
        const size_t base = static_cast<size_t>(fb) * slice_elems +
                            static_cast<size_t>(fr) * N + fc;
        for (int rr = 0; rr < 4 && fr + rr < M; rr++) {
            for (int cc = 0; cc < 4 && fc + cc < N; cc++) {
                const size_t fl = base + static_cast<size_t>(rr) * N + cc;
                const uint32_t w = out[fl >> 1];
                const uint16_t h = static_cast<uint16_t>(
                    (fl & 1) ? (w >> 16) : (w & 0xFFFF));
                std::printf("  [%d,%d] got %.4f ref %.4f\n", fr + rr, fc + cc,
                            f16_to_f32(h), ref[fl]);
            }
        }
    }
    // Diagnostic dump: with --dump <file>, write batch 0's got matrix as text
    // so a layout question ("is this row 3 or column 3?") can be answered by
    // inspection on shapes whose entries are unique. Cap the dump size.
    if (const char *dump = std::getenv("CM2_DUMP")) {
        FILE *df = std::fopen(dump, "w");
        if (df) {
            const int rows = std::min(M, 64);
            const int cols = std::min(N, 64);
            for (int r = 0; r < rows; r++) {
                for (int j = 0; j < cols; j++) {
                    const size_t flat = static_cast<size_t>(r) * N + j;
                    const uint32_t w = out[flat >> 1];
                    const uint16_t h = static_cast<uint16_t>(
                        (flat & 1) ? (w >> 16) : (w & 0xFFFF));
                    std::fprintf(df, "%.6g%c", f16_to_f32(h),
                                 j + 1 == cols ? '\n' : ' ');
                }
            }
            std::fclose(df);
        }
    }
    const int rc = (wrong == 0) ? 0 : 1;
    std::printf(rc == 0 ? "RESULT: all pass\n" : "RESULT: MISMATCH\n");
    std::fflush(stdout);
    std::fflush(stderr);
    _exit(rc);
}
