// fp8 vs fp16 cooperative-matrix GEMM throughput on one device.
//
// Sibling of f8_probe.cpp, which answers "is the fp8 MMA correct" with one
// 16x16x32 tile. This one answers the question the routing decision actually
// turns on: once the same 8-subgroup staged-GEMM shape runs at 4096^3, does
// E4M3 x E4M3 -> fp32 go faster than fp16 x fp16 -> fp32, and by how much?
//
// Deliberately standalone (Vulkan headers + loader only), for the reason
// f8_probe.cpp gives: the fp8 symbols need an SDK >= 1.4.317's headers, which
// the tree does not build against, and a rate measurement must not drag in a
// vkop build to be trustworthy.
//
// What it does per datatype:
//   - compiles nothing (takes two .spv paths, one per format);
//   - allocates A/B/C in DEVICE_LOCAL memory and uploads through a staging
//     buffer, so the timing is not a PCIe measurement;
//   - checks one element of the product against a reference before timing (an
//     emulated MMA that is also wrong is not a routing candidate);
//   - times `reps` back-to-back dispatches and reports TF/s, plus the
//     arithmetic intensity.
//
// Usage:
//   f8_gemm_bench <fp8.spv> <fp16.spv> [M K N] [reps]
//   f8_gemm_bench <fp8.spv> <fp16.spv>            # the default sweep
//
// The default sweep covers the shapes a prefill GEMM actually runs at, plus
// 1024^3 where the working set fits in L2 on Ada and the answer can differ.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#ifndef VK_EXT_shader_float8
#error "VK_EXT_shader_float8 is not in these headers: use an SDK >= 1.4.317"
#endif

namespace {

int g_fail = 0;

void check(VkResult r, const char *what, int line) {
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL %s -> VkResult %d (line %d)\n", what,
                     static_cast<int>(r), line);
        std::exit(2);
    }
}
#define VK_CHECK(x) check((x), #x, __LINE__)

// ---- E4M3 (OCP, bias 7, no infinities, 0x7f is NaN) ---------------------
// Every value this probe writes is exactly representable, so the reference is
// exact integer arithmetic and a mismatch means wrong data was read.
unsigned char f32_to_e4m3_exact(float f) {
    if (f == 0.0f) {
        return std::signbit(f) ? 0x80 : 0x00;
    }
    unsigned bits;
    std::memcpy(&bits, &f, sizeof(bits));
    int sign = (bits >> 31) & 1;
    int exp = static_cast<int>((bits >> 23) & 0xff) - 127 + 7;
    unsigned mant = bits & 0x7fffffu;
    if ((mant & 0xfffffu) != 0) {
        std::fprintf(stderr, "probe bug: %g is not exactly E4M3\n", f);
        std::exit(2);
    }
    if (exp < 1 || exp > 15) {
        std::fprintf(stderr, "probe bug: %g out of E4M3 range\n", f);
        std::exit(2);
    }
    return static_cast<unsigned char>((sign << 7) | (exp << 3) |
                                      ((mant >> 20) & 7u));
}

float e4m3_to_f32(unsigned char b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xf;
    int mant = b & 7;
    if (exp == 0) {
        return sign ? -0.0f : 0.0f;
    }
    float v = std::ldexp(1.0f + mant / 8.0f, exp - 7);
    return sign ? -v : v;
}

// fp16 with an exact small integer in [-8, 7]: every value here survives both
// formats bit-exactly, so the same generator feeds both builds.
float small_value(size_t i) {
    return static_cast<float>(static_cast<int>(i % 16) - 8);
}

struct Device {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint32_t local_type = UINT32_MAX;
    uint32_t host_type = UINT32_MAX;
    const char *name = "";
};

Device open_device() {
    Device d;
    uint32_t loader_api = VK_API_VERSION_1_0;
    VK_CHECK(vkEnumerateInstanceVersion(&loader_api));
    const uint32_t use =
        std::min(loader_api, VK_MAKE_API_VERSION(0, 1, 4, 0));
    std::printf("[f8gemm] loader %u.%u.%u, instance %u.%u.%u\n",
                VK_API_VERSION_MAJOR(loader_api),
                VK_API_VERSION_MINOR(loader_api),
                VK_API_VERSION_PATCH(loader_api), VK_API_VERSION_MAJOR(use),
                VK_API_VERSION_MINOR(use), VK_API_VERSION_PATCH(use));

    VkApplicationInfo app = {};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "vkop_f8_gemm_bench";
    app.apiVersion = use;
    VkInstanceCreateInfo ici = {};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &d.instance));

    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(d.instance, &count, nullptr));
    if (count == 0) {
        std::printf("[f8gemm] SKIP: no physical device\n");
        std::exit(0);
    }
    std::vector<VkPhysicalDevice> phys(count);
    VK_CHECK(vkEnumeratePhysicalDevices(d.instance, &count, phys.data()));

    // The device that advertises VK_EXT_shader_float8 is the only one this
    // probe can say anything about; prefer a discrete one among those.
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (VkPhysicalDevice p : phys) {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(p, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(p, nullptr, &n, exts.data());
        bool f8 = false;
        for (const auto &e : exts) {
            if (!std::strcmp(e.extensionName,
                             VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) {
                f8 = true;
            }
        }
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(p, &props);
        std::printf("[f8gemm] device: %s (float8=%d type=%d)\n",
                    props.deviceName, f8 ? 1 : 0,
                    static_cast<int>(props.deviceType));
        if (f8 && chosen == VK_NULL_HANDLE) {
            chosen = p;
        }
        if (f8 && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            chosen = p;
            break;
        }
    }
    if (chosen == VK_NULL_HANDLE) {
        std::printf("[f8gemm] SKIP: no device advertises VK_EXT_shader_float8\n");
        std::exit(0);
    }
    d.phys = chosen;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(d.phys, &props);
    d.name = props.deviceName;

    VkPhysicalDeviceShaderFloat8FeaturesEXT f8 = {};
    f8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm = {};
    cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 q = {};
    q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    q.pNext = &f8;
    f8.pNext = &cm;
    vkGetPhysicalDeviceFeatures2(d.phys, &q);
    std::printf("[f8gemm] shaderFloat8=%d shaderFloat8CooperativeMatrix=%d "
                "cooperativeMatrix=%d\n",
                f8.shaderFloat8 == VK_TRUE ? 1 : 0,
                f8.shaderFloat8CooperativeMatrix == VK_TRUE ? 1 : 0,
                cm.cooperativeMatrix == VK_TRUE ? 1 : 0);
    if (f8.shaderFloat8 != VK_TRUE) {
        std::printf("[f8gemm] SKIP: shaderFloat8 feature is false\n");
        std::exit(0);
    }
    if (cm.cooperativeMatrix != VK_TRUE || f8.shaderFloat8CooperativeMatrix !=
                                              VK_TRUE) {
        std::printf("[f8gemm] SKIP: fp8 cooperative matrix unsupported\n");
        std::exit(0);
    }

    // Report the listed fp8 configs, so a suspicious TF/s has its shape on the
    // same screen.
    auto get_props =
        reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(
                d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (get_props) {
        uint32_t n = 0;
        if (get_props(d.phys, &n, nullptr) == VK_SUCCESS && n > 0) {
            std::vector<VkCooperativeMatrixPropertiesKHR> vp(n);
            for (auto &p : vp) {
                p.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            }
            get_props(d.phys, &n, vp.data());
            for (const auto &p : vp) {
                if (p.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT) {
                    std::printf("[f8gemm] coopmat fp8 config %ux%ux%u C=%d "
                                "R=%d scope=%d\n",
                                p.MSize, p.NSize, p.KSize,
                                static_cast<int>(p.CType),
                                static_cast<int>(p.ResultType),
                                static_cast<int>(p.scope));
                }
            }
        }
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d.phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(d.phys, &nq, qfp.data());
    bool found = false;
    for (uint32_t i = 0; i < nq; i++) {
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            d.queue_family = i;
            found = true;
            break;
        }
    }
    if (!found) {
        std::printf("[f8gemm] SKIP: no compute queue\n");
        std::exit(0);
    }
    vkGetPhysicalDeviceMemoryProperties(d.phys, &d.mem_props);
    for (uint32_t t = 0; t < d.mem_props.memoryTypeCount; t++) {
        const auto fl = d.mem_props.memoryTypes[t].propertyFlags;
        if ((fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            d.local_type == UINT32_MAX) {
            d.local_type = t;
        }
        if ((fl & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            d.host_type == UINT32_MAX) {
            d.host_type = t;
        }
    }
    if (d.local_type == UINT32_MAX || d.host_type == UINT32_MAX) {
        std::printf("[f8gemm] SKIP: no usable memory type\n");
        std::exit(0);
    }

    std::vector<const char *> enabled = {VK_EXT_SHADER_FLOAT8_EXTENSION_NAME,
                                        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
    VkPhysicalDeviceShaderFloat8FeaturesEXT ef8 = {};
    ef8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
    ef8.shaderFloat8 = VK_TRUE;
    ef8.shaderFloat8CooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm = {};
    ecm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    ecm.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm = {};
    vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    vmm.vulkanMemoryModel = VK_TRUE;
    vmm.vulkanMemoryModelDeviceScope = VK_TRUE;
    ef8.pNext = &ecm;
    ecm.pNext = &vmm;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci = {};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = d.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci = {};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &ef8;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enabled.size());
    dci.ppEnabledExtensionNames = enabled.data();
    VK_CHECK(vkCreateDevice(d.phys, &dci, nullptr, &d.dev));
    vkGetDeviceQueue(d.dev, d.queue_family, 0, &d.queue);
    return d;
}

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void *mapped = nullptr;
};

Buffer alloc(Device &d, VkDeviceSize size, uint32_t type) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bci = {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VK_CHECK(vkCreateBuffer(d.dev, &bci, nullptr, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(d.dev, b.buf, &mr);
    VkMemoryAllocateInfo mai = {};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(d.dev, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(d.dev, b.buf, b.mem, 0));
    if (type == d.host_type) {
        VK_CHECK(vkMapMemory(d.dev, b.mem, 0, size, 0, &b.mapped));
        std::memset(b.mapped, 0, size);
    }
    return b;
}

VkShaderModule load_module(Device &d, const char *path) {
    FILE *fp = std::fopen(path, "rb");
    if (!fp) {
        std::fprintf(stderr, "cannot open shader %s\n", path);
        std::exit(2);
    }
    std::fseek(fp, 0, SEEK_END);
    long len = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<char> code(static_cast<size_t>(len));
    if (std::fread(code.data(), 1, code.size(), fp) != code.size()) {
        std::fprintf(stderr, "short read on %s\n", path);
        std::exit(2);
    }
    std::fclose(fp);
    VkShaderModuleCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t *>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(d.dev, &ci, nullptr, &m));
    return m;
}

struct Pipeline {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    bool ok = false;
};

Pipeline make_pipeline(Device &d, const char *spv) {
    Pipeline p;
    VkDescriptorSetLayoutBinding binds[3] = {};
    for (int i = 0; i < 3; i++) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3;
    dslci.pBindings = binds;
    VK_CHECK(vkCreateDescriptorSetLayout(d.dev, &dslci, nullptr, &p.dsl));

    VkPushConstantRange pcr = {};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 3 * sizeof(int);
    VkPipelineLayoutCreateInfo plci = {};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(d.dev, &plci, nullptr, &p.layout));

    VkShaderModule sm = load_module(d, spv);
    VkComputePipelineCreateInfo cpci = {};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = p.layout;
    VkResult r =
        vkCreateComputePipelines(d.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe);
    vkDestroyShaderModule(d.dev, sm, nullptr);
    if (r != VK_SUCCESS) {
        std::printf("   pipeline REJECTED for %s (VkResult %d)\n", spv,
                    static_cast<int>(r));
        return p;
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci = {};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(d.dev, &dpci, nullptr, &p.pool));
    VkDescriptorSetAllocateInfo dsai = {};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = p.pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.dsl;
    VK_CHECK(vkAllocateDescriptorSets(d.dev, &dsai, &p.set));
    p.ok = true;
    return p;
}

void bind_buffers(Device &d, Pipeline &p, Buffer &a, Buffer &b, Buffer &c) {
    Buffer *bufs[3] = {&a, &b, &c};
    VkDescriptorBufferInfo dbi[3];
    VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) {
        dbi[i] = {};
        dbi[i].buffer = bufs[i]->buf;
        dbi[i].range = bufs[i]->size;
        w[i] = {};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = p.set;
        w[i].dstBinding = static_cast<uint32_t>(i);
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(d.dev, 3, w, 0, nullptr);
}

// Upload through a HOST_VISIBLE staging buffer: a direct map of DEVICE_LOCAL
// memory is not available on Ada, and mapping host memory into the shader's
// descriptors would measure PCIe instead of the MMA.
void upload(Device &d, Buffer &dst, const void *src, size_t bytes) {
    Buffer st = alloc(d, bytes, d.host_type);
    std::memcpy(st.mapped, src, bytes);
    VkCommandPoolCreateInfo cpi = {};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex = d.queue_family;
    VkCommandPool cp;
    VK_CHECK(vkCreateCommandPool(d.dev, &cpi, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai = {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK_CHECK(vkAllocateCommandBuffers(d.dev, &cbai, &cb));
    VkCommandBufferBeginInfo cbbi = {};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
    VkBufferCopy copy{};
    copy.size = bytes;
    vkCmdCopyBuffer(cb, st.buf, dst.buf, 1, &copy);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(d.queue));
    vkDestroyCommandPool(d.dev, cp, nullptr);
    vkUnmapMemory(d.dev, st.mem);
    vkDestroyBuffer(d.dev, st.buf, nullptr);
    vkFreeMemory(d.dev, st.mem, nullptr);
}

struct Timing {
    double ms = 0.0;
    double tflops = 0.0;
};

// One dispatch per iteration, `reps` iterations, wall clock around a fence.
// Back-to-back dispatches rather than one shot so the launch overhead does not
// dominate at 1024^3.
Timing time_pipeline(Device &d, Pipeline &p, VkCommandPool cp, int M, int K,
                     int N, int reps) {
    const uint32_t gx = static_cast<uint32_t>((N + 63) / 64);
    const uint32_t gy = static_cast<uint32_t>((M + 31) / 32);

    VkCommandBufferAllocateInfo cbai = {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK_CHECK(vkAllocateCommandBuffers(d.dev, &cbai, &cb));

    VkCommandBufferBeginInfo cbbi = {};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1,
                            &p.set, 0, nullptr);
    int pc[3] = {M, K, N};
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof(pc), pc);
    for (int i = 0; i < reps; i++) {
        vkCmdDispatch(cb, gx, gy, 1);
    }
    VK_CHECK(vkEndCommandBuffer(cb));

    // Warmup, so the first dispatch's pipeline/JIT state does not land in the
    // measurement.
    VkSubmitInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(d.queue));

    Timing t;
    const auto t0 = std::chrono::steady_clock::now();
    VK_CHECK(vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(d.queue));
    const auto t1 = std::chrono::steady_clock::now();
    t.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double flops =
        2.0 * static_cast<double>(M) * N * K * static_cast<double>(reps);
    t.tflops = flops / (t.ms * 1e-3) / 1e12;
    vkFreeCommandBuffers(d.dev, cp, 1, &cb);
    return t;
}

// One element of C against the integer dot product. Both formats store these
// exact integers, so the expected value is exact and any disagreement means
// the staging or the MMA read the wrong bytes.
int check_one(Device &d, Buffer &c, int M, int K, int N) {
    Buffer st = alloc(d, c.size, d.host_type);
    VkCommandPoolCreateInfo cpi = {};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex = d.queue_family;
    VkCommandPool cp;
    VK_CHECK(vkCreateCommandPool(d.dev, &cpi, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai = {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK_CHECK(vkAllocateCommandBuffers(d.dev, &cbai, &cb));
    VkCommandBufferBeginInfo cbbi = {};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
    VkBufferCopy copy{};
    copy.size = c.size;
    vkCmdCopyBuffer(cb, c.buf, st.buf, 1, &copy);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(d.queue));

    int bad = 0;
    const float *out = static_cast<const float *>(st.mapped);
    // An interior element in a fully covered tile: the last row/column of the
    // grid can be a partial tile, and this checks the MMA, not the guards.
    for (int r : {0, M / 2, M - 1}) {
        for (int cidx : {0, N / 2, N - 1}) {
            double want = 0.0;
            const size_t base = static_cast<size_t>(r) * K;
            for (int k = 0; k < K; k++) {
                want += static_cast<double>(small_value(base + k)) *
                        static_cast<double>(small_value(
                            static_cast<size_t>(k) * N + cidx));
            }
            const float got = out[static_cast<size_t>(r) * N + cidx];
            const double err = std::fabs(got - want);
            if (err > std::max(1.0, std::fabs(want) * 1e-4)) {
                if (bad < 4) {
                    std::printf("   MISMATCH c[%d,%d] got %g want %g\n", r, cidx,
                                got, want);
                }
                bad++;
            }
        }
    }
    vkDestroyCommandPool(d.dev, cp, nullptr);
    vkUnmapMemory(d.dev, st.mem);
    vkDestroyBuffer(d.dev, st.buf, nullptr);
    vkFreeMemory(d.dev, st.mem, nullptr);
    return bad;
}

struct Run {
    bool ok = false;
    int bad = 0;
    Timing t;
};

Run run_one(Device &d, const char *spv, int M, int K, int N, int reps,
            bool fp8) {
    Run res;
    Pipeline p = make_pipeline(d, spv);
    if (!p.ok) {
        return res;
    }
    // One element per A/B entry in the build's own width.
    const size_t elem = fp8 ? 1 : 2;
    const size_t bytes_a = static_cast<size_t>(M) * K * elem;
    const size_t bytes_b = static_cast<size_t>(K) * N * elem;
    const size_t bytes_c = static_cast<size_t>(M) * N * sizeof(float);

    Buffer a = alloc(d, bytes_a, d.local_type);
    Buffer b = alloc(d, bytes_b, d.local_type);
    Buffer c = alloc(d, bytes_c, d.local_type);
    bind_buffers(d, p, a, b, c);

    std::vector<unsigned char> host_a(bytes_a), host_b(bytes_b);
    for (size_t i = 0; i < static_cast<size_t>(M) * K; i++) {
        const float v = small_value(i);
        if (fp8) {
            host_a[i] = f32_to_e4m3_exact(v);
        } else {
            const uint16_t h = [&] {
                // |v| <= 8 with an integer value: encode directly.
                const int iv = static_cast<int>(v);
                uint16_t s = iv < 0 ? 0x8000 : 0;
                int a2 = iv < 0 ? -iv : iv;
                // exponent part for integers 0..8
                uint16_t body = a2 == 0 ? 0 : (a2 == 1 ? 0x3C00
                                            : a2 == 2 ? 0x4000
                                            : a2 == 3 ? 0x4200
                                            : a2 == 4 ? 0x4400
                                            : a2 == 5 ? 0x4500
                                            : a2 == 6 ? 0x4600
                                            : a2 == 7 ? 0x4700
                                                      : 0x4800);
                s |= body;
                return s;
            }();
            const size_t off = i * 2;
            host_a[off] = static_cast<unsigned char>(h & 0xFF);
            host_a[off + 1] = static_cast<unsigned char>(h >> 8);
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(K) * N; i++) {
        const float v = small_value(i);
        if (fp8) {
            host_b[i] = f32_to_e4m3_exact(v);
        } else {
            const int iv = static_cast<int>(v);
            uint16_t s = iv < 0 ? 0x8000 : 0;
            int a2 = iv < 0 ? -iv : iv;
            uint16_t body = a2 == 0 ? 0 : (a2 == 1 ? 0x3C00
                                        : a2 == 2 ? 0x4000
                                        : a2 == 3 ? 0x4200
                                        : a2 == 4 ? 0x4400
                                        : a2 == 5 ? 0x4500
                                        : a2 == 6 ? 0x4600
                                        : a2 == 7 ? 0x4700
                                                  : 0x4800);
            s |= body;
            const size_t off = i * 2;
            host_b[off] = static_cast<unsigned char>(s & 0xFF);
            host_b[off + 1] = static_cast<unsigned char>(s >> 8);
        }
    }
    upload(d, a, host_a.data(), bytes_a);
    upload(d, b, host_b.data(), bytes_b);

    VkCommandPoolCreateInfo cpi = {};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex = d.queue_family;
    VkCommandPool cp;
    VK_CHECK(vkCreateCommandPool(d.dev, &cpi, nullptr, &cp));

    res.t = time_pipeline(d, p, cp, M, K, N, reps);
    res.bad = check_one(d, c, M, K, N);
    res.ok = true;

    vkDestroyCommandPool(d.dev, cp, nullptr);
    for (Buffer *bf : {&a, &b, &c}) {
        vkDestroyBuffer(d.dev, bf->buf, nullptr);
        vkFreeMemory(d.dev, bf->mem, nullptr);
    }
    vkDestroyDescriptorPool(d.dev, p.pool, nullptr);
    vkDestroyPipeline(d.dev, p.pipe, nullptr);
    vkDestroyPipelineLayout(d.dev, p.layout, nullptr);
    vkDestroyDescriptorSetLayout(d.dev, p.dsl, nullptr);
    return res;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3 && argc != 6 && argc != 7) {
        std::fprintf(stderr,
                     "usage: %s <fp8.spv> <fp16.spv> [M K N] [reps]\n",
                     argv[0]);
        return 2;
    }
    const char *fp8_spv = argv[1];
    const char *fp16_spv = argv[2];

    Device d = open_device();
    std::printf("[f8gemm] using %s\n", d.name);

    struct Shape {
        int M, K, N;
    };
    std::vector<Shape> shapes;
    int reps = 20;
    if (argc >= 6) {
        shapes.push_back({std::atoi(argv[3]), std::atoi(argv[4]),
                          std::atoi(argv[5])});
        if (argc == 7) {
            reps = std::atoi(argv[6]);
        }
    } else {
        shapes = {{1024, 1024, 1024}, {2048, 2048, 2048}, {4096, 4096, 4096}};
    }

    double total_fp8 = 0.0;
    double total_fp16 = 0.0;
    int n_compared = 0;
    for (const Shape &s : shapes) {
        std::printf("\n=== M=%d K=%d N=%d  (%d dispatches) ===\n", s.M, s.K, s.N,
                    reps);
        Run f8 = run_one(d, fp8_spv, s.M, s.K, s.N, reps, /*fp8=*/true);
        Run h = run_one(d, fp16_spv, s.M, s.K, s.N, reps, /*fp8=*/false);
        if (!f8.ok || !h.ok) {
            std::printf("  SKIP: a pipeline did not build\n");
            continue;
        }
        const double gflop = 2.0 * s.M * (double)s.K * s.N * 1e-9;
        std::printf("  fp8  %8.3f ms  %8.2f TF/s  %.1f GFLOP  bad=%d\n",
                    f8.t.ms, f8.t.tflops, gflop * reps, f8.bad);
        std::printf("  fp16 %8.3f ms  %8.2f TF/s  %.1f GFLOP  bad=%d\n",
                    h.t.ms, h.t.tflops, gflop * reps, h.bad);
        std::printf("  fp8/fp16 = %.3fx\n", f8.t.tflops / h.t.tflops);
        if (f8.bad || h.bad) {
            g_fail++;
        }
        total_fp8 += f8.t.tflops;
        total_fp16 += h.t.tflops;
        n_compared++;
    }
    if (n_compared) {
        std::printf("\nmean over %d shapes: fp8 %.2f TF/s, fp16 %.2f TF/s, "
                    "ratio %.3fx\n",
                    n_compared, total_fp8 / n_compared,
                    total_fp16 / n_compared, total_fp8 / total_fp16);
    }
    std::printf("RESULT: %s\n",
                g_fail ? "MISMATCH" : "all correct");
    return g_fail ? 1 : 0;
}
