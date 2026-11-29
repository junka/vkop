// Microbench of the REAL shaders/buffer/matmul_lowbit.comp (decode, rows=1,
// fp16 act), against a CPU reference, over a ring of weight copies > SLC.
// Variants run round-robin (ROUNDS env, default 15) and report the median, so
// GPU clock drift hits all of them alike. Includes the ~8 us per-dispatch
// floor of a barrier-separated dispatch on MoltenVK.
//   clang++ -O2 -std=c++20 -I/opt/homebrew/include bench_real.cpp \
//       -L/opt/homebrew/lib -lvulkan -o bench_real
//   glslc -c -fshader-stage=compute -g --target-spv=spv1.3 -O \
//       --target-env=vulkan1.1 -DBITS=3 -DRM=1 [-DR= -DKS= -DS= -DUN=] \
//       ../../shaders/buffer/matmul_lowbit.comp -o v.spv
//   ./bench_real K N BITS v.spv:cols_per_wg[:sw] ...
// cols_per_wg = output columns one workgroup covers (grid x = N / that; 32
// for the default geometry, 8 / KS * R in general); :sw sets pc.swiglu and
// checks silu(g) * u over the g0..g3 u0..u3 octets.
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

struct Buf { VkBuffer b; VkDeviceMemory m; void *p; size_t size; };
static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags f) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & f) == f) return i;
    exit(1);
}
static Buf make_buf(size_t size) {
    Buf b{}; b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    CK(vkCreateBuffer(dev, &bi, nullptr, &b.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.b, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CK(vkAllocateMemory(dev, &ai, nullptr, &b.m));
    CK(vkBindBufferMemory(dev, b.b, b.m, 0));
    CK(vkMapMemory(dev, b.m, 0, size, 0, &b.p));
    return b;
}
static void free_buf(Buf &b) { vkUnmapMemory(dev, b.m); vkDestroyBuffer(dev, b.b, nullptr); vkFreeMemory(dev, b.m, nullptr); }
static std::vector<uint32_t> read_spv(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> v(n / 4); fread(v.data(), 1, n, f); fclose(f); return v;
}
static float h2f(uint16_t h) { return float(__builtin_bit_cast(_Float16, h)); }
static uint16_t f2h(float f) { return __builtin_bit_cast(uint16_t, (_Float16)f); }

static int code_at(int bits, const uint32_t *wb, int K, int k, int n) {
    const uint32_t *b = wb + (size_t(n) * (K / 32) + k / 32) * bits;
    const int kk = k % 32;
    if (bits == 4) { const int j = kk / 8, r = kk % 8; return (b[j] >> (8 * (r % 4) + 4 * (r / 4))) & 15; }
    const int j = kk / 16, r = kk % 16;
    int lo = (b[j] >> (8 * (r % 4) + 2 * (r / 4))) & 3;
    if (bits == 2) return lo;
    int hi = (b[2] >> (8 * (kk % 4) + kk / 4)) & 1;
    return lo | (hi << 2);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: K N BITS spv:cols[:sw] ...\n"); return 1; }
    const int K = atoi(argv[1]), N = atoi(argv[2]), BITS = atoi(argv[3]);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    const char *iexts[] = {VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app; ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    ici.enabledExtensionCount = 1; ici.ppEnabledExtensionNames = iexts;
    VkInstance inst; CK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t np = 1; CK(vkEnumeratePhysicalDevices(inst, &np, &phys));
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1; qci.pQueuePriorities = &prio;
    const char *dexts[] = {"VK_KHR_portability_subset"};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = VK_TRUE; f12.pNext = &f11;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = dexts;
    CK(vkCreateDevice(phys, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkDescriptorSetLayoutBinding binds[4];
    for (int i = 0; i < 4; ++i) binds[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 4; dli.pBindings = binds;
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    const int MAXC = 256;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * MAXC};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT; dpi.maxSets = MAXC; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, nullptr, &cp));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cp; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; CK(vkCreateFence(dev, &fci, nullptr, &fence));

    const int G = getenv("PROBE_GROUP") ? atoi(getenv("PROBE_GROUP")) : 128;
    const size_t ring = size_t(getenv("PROBE_RING_MB") ? atoi(getenv("PROBE_RING_MB")) : 768) << 20;
    const size_t ww = size_t(N) * (K / 32) * BITS;           // payload words
    const size_t sw = size_t(N) * (K / G);                   // scale words
    const size_t wbytes = (ww * 4 + 255) & ~size_t(255), sbytes = (sw * 4 + 255) & ~size_t(255);
    const int copies = std::min<int>(MAXC, int(ring / (wbytes + sbytes)) + 1);
    std::mt19937 rng(7);
    Buf A = make_buf(size_t(K) * 2), O = make_buf(size_t(N) * 4);
    Buf W = make_buf(wbytes * copies), S = make_buf(sbytes * copies);
    std::vector<float> af(K);
    std::uniform_real_distribution<float> ud(-1.f, 1.f), sd(1e-3f, 1e-2f), md(0.f, float((1 << BITS) - 1));  // md: zero (code units)
    for (int k = 0; k < K; ++k) { ((uint16_t *)A.p)[k] = f2h(ud(rng)); af[k] = h2f(((uint16_t *)A.p)[k]); }
    for (size_t i = 0; i < wbytes * copies / 4; ++i) ((uint32_t *)W.p)[i] = rng();
    for (size_t i = 0; i < sbytes * copies / 4; ++i) ((uint32_t *)S.p)[i] = uint32_t(f2h(sd(rng))) | (uint32_t(f2h(md(rng))) << 16);
    std::vector<VkDescriptorSet> sets(copies);
    for (int c = 0; c < copies; ++c) {
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
        CK(vkAllocateDescriptorSets(dev, &dai, &sets[c]));
        VkDescriptorBufferInfo bis[4] = {{O.b, 0, VK_WHOLE_SIZE}, {A.b, 0, VK_WHOLE_SIZE},
                                         {W.b, wbytes * c, wbytes}, {S.b, sbytes * c, sbytes}};
        VkWriteDescriptorSet wds[4];
        for (int i = 0; i < 4; ++i) {
            wds[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wds[i].dstSet = sets[c]; wds[i].dstBinding = i; wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wds[i].pBufferInfo = &bis[i];
        }
        vkUpdateDescriptorSets(dev, 4, wds, 0, nullptr);
    }
    // reference (copy 0)
    std::vector<double> ref(N, 0.0);
    const uint32_t *wp = (const uint32_t *)W.p, *sp = (const uint32_t *)S.p;
    for (int n = 0; n < N; ++n) {
        double acc = 0;
        for (int k = 0; k < K; ++k) {
            const uint32_t e = sp[size_t(n) * (K / G) + k / G];
            acc += double(af[k]) * (double(h2f(e & 0xFFFF)) * (double(code_at(BITS, wp, K, k, n)) - h2f(e >> 16)));
        }
        ref[n] = acc;
    }
    printf("K %d N %d bits %d group %d copies %d  MB/copy %.2f\n", K, N, BITS, G, copies, (ww + sw) * 4 / 1e6);
    struct V { std::string arg; int cols; bool swiglu; VkPipeline pipe; std::vector<double> t; };
    std::vector<V> vs;
    for (int ai = 4; ai < argc; ++ai) {
        std::string arg = argv[ai];
        size_t c1 = arg.find(':');
        std::string spv = arg.substr(0, c1);
        std::string rest = arg.substr(c1 + 1);
        V v; v.arg = arg; v.cols = atoi(rest.c_str());
        v.swiglu = rest.find(":sw") != std::string::npos;
        auto code = read_spv(spv);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4; smi.pCode = code.data();
        VkShaderModule sm; CK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pl;
        CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &v.pipe));
        vs.push_back(v);
    }
    auto run = [&](V &v, int n, int copy0) {
        int32_t pc[8] = {1, N, K, G, 1, v.swiglu ? 1 : 0, 0, 0};
        CK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        CK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v.pipe);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
        for (int i = 0; i < n; ++i) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[(copy0 + i) % copies], 0, nullptr);
            vkCmdDispatch(cb, (N + v.cols - 1) / v.cols, 1, 1);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        CK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        auto t0 = std::chrono::steady_clock::now();
        CK(vkQueueSubmit(queue, 1, &si, fence));
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull));
        auto t1 = std::chrono::steady_clock::now();
        CK(vkResetFences(dev, 1, &fence));
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    double rms = 0;
    for (int n = 0; n < N; ++n) rms += ref[n] * ref[n];
    rms = std::sqrt(rms / N) + 1e-12;
    std::vector<double> maxrels;
    for (V &v : vs) {
        memset(O.p, 0xFF, size_t(N) * 4);
        run(v, 1, 0);
        double maxrel = 0;
        const uint16_t *oh = (const uint16_t *)O.p;
        const int nout = v.swiglu ? N / 2 : N;
        for (int n = 0; n < nout; ++n) {
            double r;
            if (v.swiglu) {
                const int gi = (n / 4) * 8 + n % 4;
                const double g = ref[gi], u = ref[gi + 4];
                r = g / (1 + std::exp(-g)) * u;
            } else r = ref[n];
            double e = std::fabs(h2f(oh[n]) - r) / rms;
            if (!(e <= maxrel)) maxrel = std::isnan(e) ? 1e9 : e;
        }
        maxrels.push_back(maxrel);
        run(v, 10, 0);
    }
    const int iters = 50, rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 15;
    int copy = 0;
    for (int r = 0; r < rounds; ++r)
        for (V &v : vs) { v.t.push_back(run(v, iters, copy) / iters); copy += iters; }
    const double mb = (ww + sw) * 4 / 1e6;
    for (size_t i = 0; i < vs.size(); ++i) {
        V &v = vs[i];
        std::sort(v.t.begin(), v.t.end());
        const double med = v.t[v.t.size() / 2];
        printf("  %-36s med %7.2f us  min %7.2f  %6.1f GB/s  maxrel %.2e\n", v.arg.c_str(), med, v.t[0], mb * 1e3 / med, maxrels[i]);
    }
    return 0;
}
