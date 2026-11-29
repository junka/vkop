// Low-bit (2/3/4-bit) decode GEMV feasibility probe. Raw Vulkan, no libvkop.
// See gemv.comp for the four packings. Checks every variant against a CPU
// reference, then times M=1 GEMVs over a ring of weight copies (> SLC) so the
// number is the cold-DRAM decode rate, sweeping q (column groups per block).
//
//   cd benchmark/lowbit_gemv_probe && ./build.sh
//   DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib \
//   VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json ./probe
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                              \
    do {                                                                   \
        VkResult r_ = (x);                                                 \
        if (r_ != VK_SUCCESS) {                                            \
            fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, r_); \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static uint32_t qfam = 0;

struct Buf {
    VkBuffer b;
    VkDeviceMemory m;
    void *p;
    size_t size;
};

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags f) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & f) == f) return i;
    fprintf(stderr, "no memory type\n");
    exit(1);
}

static Buf make_buf(size_t size) {
    Buf b{};
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    CK(vkCreateBuffer(dev, &bi, nullptr, &b.b));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.b, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CK(vkAllocateMemory(dev, &ai, nullptr, &b.m));
    CK(vkBindBufferMemory(dev, b.b, b.m, 0));
    CK(vkMapMemory(dev, b.m, 0, size, 0, &b.p));
    return b;
}
static void free_buf(Buf &b) {
    vkUnmapMemory(dev, b.m);
    vkDestroyBuffer(dev, b.b, nullptr);
    vkFreeMemory(dev, b.m, nullptr);
}

static std::vector<uint32_t> read_spv(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "missing %s\n", path.c_str());
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> v(n / 4);
    fread(v.data(), 1, n, f);
    fclose(f);
    return v;
}

static float h2f(uint16_t h) { return float(__builtin_bit_cast(_Float16, h)); }
static uint16_t f2h(float f) { return __builtin_bit_cast(uint16_t, (_Float16)f); }

struct Variant {
    const char *name;
    const char *spv;
    int bits;  // 4, 2, 3
    bool lut;  // vkop's signed-int4 LUT form
    int cols;
    bool b3n = false;  // 3-bit, 16 cols/lane, hi plane holds two k rows
    int kmajor = 0;    // >0: gemv_kmajor.comp, R columns per simdgroup
};
static const Variant kVariants[] = {
    {"int4-lut(vkop)", "gemv_lut4.spv", 4, true, 8},
    {"uint4-affine", "gemv_b4.spv", 4, false, 8},
    {"uint3-affine32", "gemv_b3.spv", 3, false, 32},
    {"uint3-affine16", "gemv_b3n.spv", 3, false, 16, true},
    {"uint2-affine", "gemv_b2.spv", 2, false, 16},
    {"K4 uint4 R4", "gemv_k4_r4.spv", 4, false, 0, false, 4},
    {"K4 uint3 R4", "gemv_k3_r4.spv", 3, false, 0, false, 4},
    {"K4 uint2 R4", "gemv_k2_r4.spv", 2, false, 0, false, 4},
    {"K4 uint2 R2", "gemv_k2_r2.spv", 2, false, 0, false, 2},
    {"K4 uint3 R2", "gemv_k3_r2.spv", 3, false, 0, false, 2},
};

// Words of one weight copy (planes + group table), in gemv.comp's layout.
static size_t copy_words(const Variant &v, int K, int N, int G) {
    if (v.kmajor) return size_t(N) * (K / 32) * v.bits + size_t(N) * (K / G);
    const int p0 = v.bits == 3 ? 2 : v.bits;
    size_t w = size_t(K) * N * p0 / 32;
    if (v.bits == 3) w += size_t(K) * N / 32;
    w += size_t(K / G) * N;
    return w;
}

// The code of column n at row k of the copy starting at `wb`.
static int code_at(const Variant &v, const uint32_t *wb, int K, int N, int k, int n) {
    if (v.kmajor) {
        const uint32_t *b = wb + (size_t(n) * (K / 32) + k / 32) * v.bits;
        const int kk = k % 32;
        if (v.bits == 4) {
            const int j = kk / 8, r = kk % 8;
            return (b[j] >> (8 * (r % 4) + 4 * (r / 4))) & 15;
        }
        const int j = kk / 16, r = kk % 16;
        int lo = (b[j] >> (8 * (r % 4) + 2 * (r / 4))) & 3;
        if (v.bits == 2) return lo;
        int hi = (b[2] >> (8 * (kk % 4) + kk / 4)) & 1;
        return lo | (hi << 2);
    }
    if (v.lut) {
        uint32_t d = wb[size_t(k) * (N / 8) + n / 8];
        int nib = (d >> (4 * (n % 8))) & 15;
        return nib >= 8 ? nib - 16 : nib;
    }
    if (v.bits == 4) {
        uint32_t d = wb[size_t(k) * (N / 8) + n / 8];
        int c = n % 8;
        return (d >> (8 * (c % 4) + 4 * (c / 4))) & 15;
    }
    if (v.bits == 2) {
        uint32_t d = wb[size_t(k) * (N / 16) + n / 16];
        int c = n % 16;
        return (d >> (8 * (c % 4) + 2 * (c / 4))) & 3;
    }
    if (v.b3n) {
        uint32_t d = wb[size_t(k) * (N / 16) + n / 16];
        int c = n % 16;
        int lo = (d >> (8 * (c % 4) + 2 * (c / 4))) & 3;
        uint32_t h = wb[size_t(K) * (N / 16) + size_t(k / 2) * (N / 16) + n / 16];
        int hi = (h >> (8 * (c % 4) + c / 4 + 4 * (k % 2))) & 1;
        return lo | (hi << 2);
    }
    // 3-bit: 2-bit plane [K, N/16] + 1-bit plane [K, N/32]
    uint32_t d = wb[size_t(k) * (N / 16) + n / 16];
    int c = n % 16;
    int lo = (d >> (8 * (c % 4) + 2 * (c / 4))) & 3;
    uint32_t h = wb[size_t(K) * (N / 16) + size_t(k) * (N / 32) + n / 32];
    int c32 = n % 32;
    int hi = (h >> (8 * (c32 % 4) + c32 / 4)) & 1;
    return lo | (hi << 2);
}

int main(int argc, char **argv) {
    // ---- device ----
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    const char *iexts[] = {VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    ici.enabledExtensionCount = 1;
    ici.ppEnabledExtensionNames = iexts;
    VkInstance inst;
    CK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t np = 1;
    CK(vkEnumeratePhysicalDevices(inst, &np, &phys));
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(phys, &pp);
    printf("device: %s\n", pp.deviceName);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char *dexts[] = {"VK_KHR_portability_subset"};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dexts;
    CK(vkCreateDevice(phys, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkDescriptorSetLayoutBinding binds[3];
    for (int i = 0; i < 3; ++i)
        binds[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                    VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 3;
    dli.pBindings = binds;
    VkDescriptorSetLayout dsl;
    CK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 5 * 4};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    CK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool dp;
    CK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = qfam;
    VkCommandPool cp;
    CK(vkCreateCommandPool(dev, &cpi, nullptr, &cp));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cp;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    CK(vkCreateFence(dev, &fci, nullptr, &fence));

    std::vector<VkPipeline> pipes;
    for (const Variant &v : kVariants) {
        auto code = read_spv(v.spv);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4;
        smi.pCode = code.data();
        VkShaderModule sm;
        CK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                      VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pl;
        VkPipeline p;
        CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
        pipes.push_back(p);
    }

    struct Shape {
        int K, N;
        const char *what;
    };
    std::vector<Shape> shapes = {
        {2048, 12288, "2B gate_up"}, {6144, 2048, "2B down"},
        {4096, 28672, "8B gate_up"}, {14336, 4096, "8B down"},
        {5120, 55296, "32B gate_up"}, {27648, 5120, "32B down"},
    };
    if (argc >= 3) shapes = {{atoi(argv[1]), atoi(argv[2]), "custom"}};
    const int G = getenv("PROBE_GROUP") ? atoi(getenv("PROBE_GROUP")) : 128;
    const size_t ring_bytes = size_t(getenv("PROBE_RING_MB") ? atoi(getenv("PROBE_RING_MB")) : 768) << 20;
    const int iters = 100;
    std::mt19937 rng(7);

    printf("group %d, ring >= %zu MB, M = 1, best of 5 x %d dispatches\n", G, ring_bytes >> 20, iters);
    printf("%-12s %6s %6s  %-15s %8s %8s %7s %6s %9s\n", "shape", "K", "N", "format", "MB", "us", "GB/s",
           "best q", "maxrel");
    for (const Shape &s : shapes) {
        const int K = s.K, N = s.N;
        Buf A = make_buf(size_t(K) * 2);
        Buf O = make_buf(size_t(N) * 4);
        uint16_t *ah = (uint16_t *)A.p;
        std::vector<float> af(K);
        std::uniform_real_distribution<float> ud(-1.f, 1.f);
        for (int k = 0; k < K; ++k) {
            ah[k] = f2h(ud(rng));
            af[k] = h2f(ah[k]);
        }
        double base_us = 0;
        for (size_t vi = 0; vi < pipes.size(); ++vi) {
            const Variant &v = kVariants[vi];
            const size_t cw = copy_words(v, K, N, G);
            const int copies = int(std::max<size_t>(1, ring_bytes / (cw * 4) + 1));
            Buf W = make_buf(cw * 4 * copies);
            uint32_t *wp = (uint32_t *)W.p;
            // Random codes everywhere (every bit pattern is a valid code), then a
            // real group table: scale in [1e-3, 1e-2], min in [-2e-2, 0].
            for (size_t i = 0; i < cw * copies; ++i) wp[i] = rng();
            std::uniform_real_distribution<float> sd(1e-3f, 1e-2f), md(-2e-2f, 0.f);
            const size_t tab = cw - size_t(K / G) * N;
            for (int c = 0; c < copies; ++c)
                for (size_t i = 0; i < size_t(K / G) * N; ++i) {
                    uint32_t *e = wp + size_t(c) * cw + tab + i;
                    if (v.lut) {
                        float f = sd(rng);
                        memcpy(e, &f, 4);
                    } else {
                        *e = uint32_t(f2h(sd(rng))) | (uint32_t(f2h(md(rng))) << 16);
                    }
                }

            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dai.descriptorPool = dp;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &dsl;
            VkDescriptorSet ds;
            CK(vkAllocateDescriptorSets(dev, &dai, &ds));
            VkDescriptorBufferInfo bis[3] = {{A.b, 0, VK_WHOLE_SIZE},
                                             {W.b, 0, VK_WHOLE_SIZE},
                                             {O.b, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet wds[3];
            for (int i = 0; i < 3; ++i) {
                wds[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wds[i].dstSet = ds;
                wds[i].dstBinding = i;
                wds[i].descriptorCount = 1;
                wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                wds[i].pBufferInfo = &bis[i];
            }
            vkUpdateDescriptorSets(dev, 3, wds, 0, nullptr);

            auto run = [&](uint32_t q, int n, int copy0) {
                CK(vkResetCommandBuffer(cb, 0));
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                CK(vkBeginCommandBuffer(cb, &bi));
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[vi]);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                const uint32_t groups =
                    v.kmajor ? uint32_t(N / (8 * v.kmajor)) : (N / v.cols + q - 1) / q;
                for (int i = 0; i < n; ++i) {
                    uint32_t pc[5] = {uint32_t(K), uint32_t(N), uint32_t(G), q,
                                      uint32_t(size_t((copy0 + i) % copies) * cw)};
                    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                    vkCmdDispatch(cb, groups, 1, 1);
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                                         nullptr, 0, nullptr);
                }
                CK(vkEndCommandBuffer(cb));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cb;
                auto t0 = std::chrono::steady_clock::now();
                CK(vkQueueSubmit(queue, 1, &si, fence));
                CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull));
                auto t1 = std::chrono::steady_clock::now();
                CK(vkResetFences(dev, 1, &fence));
                return std::chrono::duration<double, std::micro>(t1 - t0).count();
            };

            // Correctness on copy 0, q = 16.
            run(16, 1, 0);
            double maxrel = 0, ref_rms = 0;
            std::vector<double> ref(N, 0.0);
            for (int k = 0; k < K; ++k) {
                const int g = k / G;
                for (int n = 0; n < N; ++n) {
                    const uint32_t e = v.kmajor ? wp[tab + size_t(n) * (K / G) + g]
                                                : wp[tab + size_t(g) * N + n];
                    double wv;
                    if (v.lut) {
                        float sc;
                        memcpy(&sc, &e, 4);
                        wv = double(code_at(v, wp, K, N, k, n)) * sc;
                    } else {
                        wv = double(code_at(v, wp, K, N, k, n)) * h2f(e & 0xFFFF) + h2f(e >> 16);
                    }
                    ref[n] += double(af[k]) * wv;
                }
            }
            for (int n = 0; n < N; ++n) ref_rms += ref[n] * ref[n];
            ref_rms = std::sqrt(ref_rms / N) + 1e-12;
            const float *out = (const float *)O.p;
            for (int n = 0; n < N; ++n)
                maxrel = std::max(maxrel, std::fabs(out[n] - ref[n]) / ref_rms);

            double best = 1e30;
            uint32_t best_q = 0;
            for (uint32_t q : {1u, 2u, 4u, 8u, 16u, 32u}) {
                if (256 / q * 8 > uint32_t(K)) continue;
                if (v.kmajor && q != 16) continue;  // slices need >= 8 rows
                run(q, 10, 0);  // warm
                double t = 1e30;
                for (int r = 0; r < 5; ++r) t = std::min(t, run(q, iters, r * iters) / iters);
                if (t < best) {
                    best = t;
                    best_q = q;
                }
            }
            if (vi == 0) base_us = best;
            const double mb = cw * 4.0 / 1e6;
            printf("%-12s %6d %6d  %-15s %8.2f %8.1f %7.1f %6u %9.2e  x%.2f\n", s.what, K, N, v.name, mb,
                   best, mb * 1e3 / best, best_q, maxrel, base_us / best);
            CK(vkFreeDescriptorSets(dev, dp, 1, &ds));
            free_buf(W);
        }
        free_buf(A);
        free_buf(O);
    }
    return 0;
}
