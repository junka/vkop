// Correctness + timing probe for shaders/buffer/matmul_lowbit_tile.comp (the
// SIMT tiled kq GEMM) and the matmul_lowbit.comp GEMV it replaces at
// prefill row counts, and the cooperative-matrix GEMM
// (shaders/buffer/matmul_lowbit_coop.comp) with its split-K pair. Raw
// Vulkan, no engine: the same bindings / push constants the engine uses
// ([C, A, W, scale_zero], LowbitPC / LowbitCoopPC).
//   ./build.sh                       (compiles the variants + this host)
//   ./probe M K N BITS GROUP ACT SW spv:t:BM:BN[:S] | spv:g:RM | spv:c:S:BM:BN ...
// t: tile build (128 threads), optional grid split-K S as for c.
// c: coop build with BM x BN tile (BM BN / 32 threads), S split-K slices
// (1 = direct; else the engine's partial pass + reduce pass, S rounded to
// non-empty slices like MatMulBuffer::lowbit_coop_ksplit). ACT 1 / 2 only.
// ACT 0 fp32 / 1 fp16 / 2 bf16; SW 1 = swiglu epilogue. Table entries are
// fp16 (scale, zero), w = scale * (q - zero). The reference is a double
// accumulation over up to 24 sampled rows (all rows when M <= 24), rounded
// like the kernel's store. Env: ITERS (dispatches per timed submit,
// default 20), ROUNDS (default 7), NOTIME=1 skips timing, NEG=1 draws
// negative scales for half the groups. FLUSH=<MB>: fill a buffer that size
// before every dispatch (evicts the weight from the SLC as a real layer
// sequence does) and report times minus a fill-only run.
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

#define CK(x)                                                                \
    do {                                                                     \
        VkResult r_ = (x);                                                   \
        if (r_ != VK_SUCCESS) {                                              \
            fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, r_); \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;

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
    exit(1);
}
static Buf make_buf(size_t size) {
    Buf b{};
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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
    if (fread(v.data(), 1, n, f) != size_t(n)) exit(1);
    fclose(f);
    return v;
}
static float h2f(uint16_t h) { return float(__builtin_bit_cast(_Float16, h)); }
static uint16_t f2h(float f) { return __builtin_bit_cast(uint16_t, (_Float16)f); }
static float b2f(uint16_t h) { return __builtin_bit_cast(float, uint32_t(h) << 16); }
static uint16_t f2b(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// The payload packer (tests/MatMulLowbitTest.cpp's pack_kq).
static void pack_kq(int bits, const std::vector<uint8_t> &codes, int K, int N, uint32_t *out) {
    const int nb = K / 32;
    memset(out, 0, size_t(N) * nb * bits * 4);
    for (int n = 0; n < N; ++n)
        for (int kb = 0; kb < nb; ++kb) {
            uint32_t *b = &out[(size_t(n) * nb + kb) * bits];
            for (int kk = 0; kk < 32; ++kk) {
                const uint32_t q = codes[size_t(n) * K + kb * 32 + kk];
                if (bits == 4) {
                    const int j = kk / 8, r = kk % 8;
                    b[j] |= (q & 15u) << (8 * (r % 4) + 4 * (r / 4));
                } else {
                    const int j = kk / 16, r = kk % 16;
                    b[j] |= (q & 3u) << (8 * (r % 4) + 2 * (r / 4));
                    if (bits == 3) b[2] |= ((q >> 2) & 1u) << (8 * (kk % 4) + kk / 4);
                }
            }
        }
}

int main(int argc, char **argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: M K N BITS GROUP ACT SW spv:t:BM:BN|spv:g:RM ...\n");
        return 1;
    }
    const int M = atoi(argv[1]), K = atoi(argv[2]), N = atoi(argv[3]), BITS = atoi(argv[4]),
              G = atoi(argv[5]), ACT = atoi(argv[6]), SW = atoi(argv[7]);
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
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char *dexts[] = {"VK_KHR_portability_subset"};
    // Everything the device has (the coop build needs fp16 arithmetic,
    // 16-bit storage and the Vulkan memory model).
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dexts;
    CK(vkCreateDevice(phys, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkDescriptorSetLayoutBinding binds[4];
    for (int i = 0; i < 4; ++i)
        binds[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 4;
    dli.pBindings = binds;
    VkDescriptorSetLayout dsl;
    CK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    CK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 3;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool dp;
    CK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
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

    // Data.
    std::mt19937 rng(1234 + M + K + N + BITS * 7 + G);
    std::uniform_real_distribution<float> ud(-1.f, 1.f), sd(0.01f, 0.05f);
    const int levels = 1 << BITS, ng = K / G, nb = K / 32;
    std::uniform_real_distribution<float> zd(0.f, float(levels - 1));
    const size_t esz = ACT == 0 ? 4 : 2;
    const int nout = SW ? N / 2 : N;
    Buf A = make_buf(size_t(M) * K * esz + 64), O = make_buf(size_t(M) * nout * esz + 64);
    Buf W = make_buf(size_t(N) * nb * BITS * 4), S = make_buf(size_t(N) * ng * 4);
    std::vector<float> af(size_t(M) * K);
    for (size_t i = 0; i < af.size(); ++i) {
        const float v = ud(rng);
        if (ACT == 0) {
            ((float *)A.p)[i] = v;
            af[i] = v;
        } else if (ACT == 1) {
            ((uint16_t *)A.p)[i] = f2h(v);
            af[i] = h2f(f2h(v));
        } else {
            ((uint16_t *)A.p)[i] = f2b(v);
            af[i] = b2f(f2b(v));
        }
    }
    std::vector<uint8_t> codes(size_t(N) * K);  // [N][K]
    for (auto &c : codes) c = uint8_t(rng() % levels);
    pack_kq(BITS, codes, K, N, (uint32_t *)W.p);
    std::vector<float> sf(size_t(N) * ng), zf(size_t(N) * ng);
    for (size_t i = 0; i < sf.size(); ++i) {
        const bool neg = getenv("NEG") && (rng() & 1u);
        const uint16_t s = f2h(neg ? -sd(rng) : sd(rng)), z = f2h(zd(rng));
        ((uint32_t *)S.p)[i] = uint32_t(s) | (uint32_t(z) << 16);
        sf[i] = h2f(s);
        zf[i] = h2f(z);
    }
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dp;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    // set: [C, A, W, S]; split pass: [P, A, W, S]; reduce: [C, P, W, S].
    // P: the split-K fp32 partials, sized for 8 slices.
    Buf P = make_buf(size_t(8) * M * N * 4);
    VkDescriptorSet set, set_split, set_red;
    CK(vkAllocateDescriptorSets(dev, &dai, &set));
    CK(vkAllocateDescriptorSets(dev, &dai, &set_split));
    CK(vkAllocateDescriptorSets(dev, &dai, &set_red));
    auto write_set = [&](VkDescriptorSet ds, VkBuffer b0, VkBuffer b1) {
        VkDescriptorBufferInfo bis[4] = {{b0, 0, VK_WHOLE_SIZE}, {b1, 0, VK_WHOLE_SIZE},
                                         {W.b, 0, VK_WHOLE_SIZE}, {S.b, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet wds[4];
        for (int i = 0; i < 4; ++i) {
            wds[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wds[i].dstSet = ds;
            wds[i].dstBinding = i;
            wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds[i].pBufferInfo = &bis[i];
        }
        vkUpdateDescriptorSets(dev, 4, wds, 0, nullptr);
    };
    write_set(set, O.b, A.b);
    write_set(set_split, P.b, A.b);
    write_set(set_red, O.b, P.b);

    // Reference rows.
    std::vector<int> rows;
    if (M <= 24) {
        for (int r = 0; r < M; ++r) rows.push_back(r);
    } else {
        rows = {0, 1, M - 1, M - 2};
        while (rows.size() < 24) rows.push_back(int(rng() % M));
    }
    std::vector<double> ref(rows.size() * size_t(N));
    {
        std::vector<double> wcol(K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const size_t gi = size_t(n) * ng + k / G;
                wcol[k] = double(sf[gi]) * (double(codes[size_t(n) * K + k]) - double(zf[gi]));
            }
            for (size_t ri = 0; ri < rows.size(); ++ri) {
                double acc = 0;
                const float *a = &af[size_t(rows[ri]) * K];
                for (int k = 0; k < K; ++k) acc += double(a[k]) * wcol[k];
                ref[ri * N + n] = acc;
            }
        }
    }
    auto rnd = [&](double x) -> double {
        if (ACT == 1) return h2f(f2h(float(x)));
        if (ACT == 2) return b2f(f2b(float(x)));
        return x;
    };

    struct V {
        std::string arg;
        bool tile;
        bool coop;
        int bm, bn, rm, s;
        VkPipeline pipe;
        std::vector<double> t;
    };
    std::vector<V> vs;
    const size_t flush_mb = getenv("FLUSH") ? size_t(atoi(getenv("FLUSH"))) : 0;
    Buf F{};
    if (flush_mb) {
        F = make_buf(flush_mb << 20);
        V v{};
        v.arg = "(flush only)";
        v.pipe = VK_NULL_HANDLE;
        vs.push_back(v);
    }
    for (int ai = 8; ai < argc; ++ai) {
        std::string arg = argv[ai];
        size_t c1 = arg.find(':');
        V v{};
        v.arg = arg;
        std::string rest = arg.substr(c1 + 1);
        v.tile = rest[0] == 't';
        v.coop = rest[0] == 'c';
        if (v.coop) {
            sscanf(rest.c_str(), "c:%d:%d:%d", &v.s, &v.bm, &v.bn);
        } else if (v.tile) {
            v.s = 1;
            sscanf(rest.c_str(), "t:%d:%d:%d", &v.bm, &v.bn, &v.s);
        } else {
            sscanf(rest.c_str(), "g:%d", &v.rm);
        }
        auto code = read_spv(arg.substr(0, c1));
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4;
        smi.pCode = code.data();
        VkShaderModule smod;
        CK(vkCreateShaderModule(dev, &smi, nullptr, &smod));
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                      VK_SHADER_STAGE_COMPUTE_BIT, smod, "main", nullptr};
        cpci.layout = pl;
        CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &v.pipe));
        vs.push_back(v);
    }
    auto run = [&](V &v, int n) {
        int32_t pc[12] = {M, N, K, G, ACT, SW, 0, 0, 1, 0, 0, 0};
        CK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        CK(vkBeginCommandBuffer(cb, &bi));
        if (v.pipe) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v.pipe);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
        auto bar = [&] {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                                 nullptr);
        };
        const int nk = K / 32;
        const bool split = v.coop || v.tile;
        const int kspan = split ? (nk + v.s - 1) / v.s : 0;
        const int ns = split ? (nk + kspan - 1) / kspan : 1;
        for (int i = 0; i < n; ++i) {
            if (flush_mb) {
                vkCmdFillBuffer(cb, F.b, 0, F.size, uint32_t(i));
                VkMemoryBarrier fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                fb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                fb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fb, 0, nullptr,
                                     0, nullptr);
                if (v.pipe == VK_NULL_HANDLE) continue;
            }
            if (split && ns > 1) {
                int32_t p1[12] = {M, N, K, G, ACT, SW, 1, kspan, ns, 0, 0, 0};
                int32_t p2[12] = {M, N, K, G, ACT, SW, 2, kspan, ns, 0, 0, 0};
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set_split,
                                        0, nullptr);
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, p1);
                vkCmdDispatch(cb, (N + v.bn - 1) / v.bn, (M + v.bm - 1) / v.bm, ns);
                bar();
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set_red, 0,
                                        nullptr);
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, p2);
                const int nt = v.tile ? 128 : v.bm * v.bn / 32;
                vkCmdDispatch(cb, (N / 8 + nt - 1) / nt, M, 1);
            } else if (v.tile || v.coop) {
                vkCmdDispatch(cb, (N + v.bn - 1) / v.bn, (M + v.bm - 1) / v.bm, 1);
            } else {
                vkCmdDispatch(cb, (N + 31) / 32, (M + v.rm - 1) / v.rm, 1);
            }
            bar();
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
    printf("M %d K %d N %d bits %d group %d act %d swiglu %d\n", M, K, N, BITS, G, ACT, SW);
    int fails = 0;
    std::vector<double> errs;
    for (V &v : vs) {
        if (v.pipe == VK_NULL_HANDLE) continue;
        memset(O.p, 0xFF, O.size);
        run(v, 1);
        double maxe = 0;
        long bad = 0;
        for (size_t ri = 0; ri < rows.size(); ++ri) {
            for (int c = 0; c < nout; ++c) {
                double r;
                if (SW) {
                    const int gi = (c / 4) * 8 + c % 4;
                    const double g = rnd(ref[ri * N + gi]), u = rnd(ref[ri * N + gi + 4]);
                    r = g / (1 + std::exp(-g)) * u;
                } else {
                    r = ref[ri * N + c];
                }
                const size_t oi = size_t(rows[ri]) * nout + c;
                double got = ACT == 0   ? ((float *)O.p)[oi]
                             : ACT == 1 ? h2f(((uint16_t *)O.p)[oi])
                                        : b2f(((uint16_t *)O.p)[oi]);
                const double tol = std::max(0.02, std::fabs(r) * (ACT == 2 ? 0.02 : 0.01));
                const double e = std::fabs(got - r);
                if (!(e <= tol)) {
                    if (bad < 5)
                        fprintf(stderr, "  %s row %d col %d: got %f want %f\n", v.arg.c_str(),
                                rows[ri], c, got, r);
                    ++bad;
                }
                if (!(e <= maxe)) maxe = std::isnan(e) ? 1e9 : e;
            }
        }
        // Guard the ragged edge: nothing past the last row was written.
        const unsigned char *ob = (const unsigned char *)O.p + size_t(M) * nout * esz;
        for (int i = 0; i < 64; ++i)
            if (ob[i] != 0xFF) {
                fprintf(stderr, "  %s wrote past the output\n", v.arg.c_str());
                ++bad;
                break;
            }
        if (bad) ++fails;
        errs.push_back(maxe);
        printf("  %-44s %s maxabs %.3e\n", v.arg.c_str(), bad ? "FAIL" : "ok  ", maxe);
    }
    if (getenv("NOTIME")) return fails ? 1 : 0;
    const int iters = getenv("ITERS") ? atoi(getenv("ITERS")) : 20;
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 7;
    for (V &v : vs) run(v, 3);
    for (int r = 0; r < rounds; ++r)
        for (V &v : vs) v.t.push_back(run(v, iters) / iters);
    double base = 0;
    for (V &v : vs) {
        std::sort(v.t.begin(), v.t.end());
        double med = v.t[v.t.size() / 2];
        if (v.pipe == VK_NULL_HANDLE) {
            base = med;
            printf("  %-44s med %8.1f us\n", v.arg.c_str(), med);
            continue;
        }
        med -= base;
        printf("  %-44s med %8.1f us  %6.2f TFLOP/s\n", v.arg.c_str(), med,
               2.0 * M * N * K / med / 1e6);
    }
    return fails ? 1 : 0;
}
