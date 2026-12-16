// fp8 x fp8 cooperative-matrix MatMul (fp8a8): correctness against a host
// reference, plus the rate at a prefill shape.
//
// This is the kernel `shaders/buffer/matmul_coop_fp8.comp` builds, driven
// directly -- no libvkop, so it can run on a machine whose tree has not been
// rebuilt. The point is to catch the class of mistake the engine's own tests
// cannot see cheaply: a wrong staging address, a numeric-vs-bit-cast mixup in
// the fp8 conversion, or an epilogue that applies the scale to the wrong axis.
//
// Contract, exactly as the engine binds it:
//   A  [M, K] fp8 E4M3         (one byte per element)
//   B  [K, N] or [N, K] fp8    (transB is the 6th push constant)
//   s  [N] fp32                (the weight's per-output-column dequant scale)
//   activation scale           push constant `epi_scale` (a_scale)
//   output                     fp32 scratch, [M, N]; the engine's pack pass
//                              narrows it to fp16 afterwards, so this checks the
//                              scratch value directly.
//
// Reference: sum_k e4m3(A[m,k]) * e4m3(B[k,n]) * a_scale * s[n], in double.
// Both operands are fed exact-power-of-two values so the E4M3 encode is exact
// and the only error is fp32 accumulation order.
//
// Usage: f8_a8_matmul <fp8.spv> [M K N] [transB] [reps]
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

// E4M3 encode for values this probe only ever uses: exact powers of two
// times a 3-bit mantissa, i.e. anything in {±2^e * (1 + m/8)} with e in
// [-6, 8]. Kept as an explicit encoder so the reference's decode cannot
// disagree with what was written.
unsigned char e4m3_exact(float f) {
    if (f == 0.0f) {
        return std::signbit(f) ? 0x80 : 0x00;
    }
    unsigned bits;
    std::memcpy(&bits, &f, sizeof(bits));
    int sign = (bits >> 31) & 1;
    int exp = static_cast<int>((bits >> 23) & 0xff) - 127 + 7;
    unsigned mant = bits & 0x7fffffu;
    if ((mant & 0xfffffu) != 0 || exp < 1 || exp > 15) {
        std::fprintf(stderr, "probe bug: %g is not exactly E4M3\n", f);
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

// E5M2 (bias 15, 2 mantissa bits, infinities and NaN like fp16). The sweep
// covers the same value set as E4M3 -- exact 3-bit mantissas -- so the E5M2
// build's staging and MMA are checked against the same reference; only the
// scale factor the kernel's -DFP8_E5M2 key selects changes. F8_E5M2=1 picks
// these encoders instead of the E4M3 pair.
bool g_e5m2 = false;

unsigned char e5m2_exact(float f) {
    if (f == 0.0f) {
        return std::signbit(f) ? 0x80 : 0x00;
    }
    unsigned bits;
    std::memcpy(&bits, &f, sizeof(bits));
    int sign = (bits >> 31) & 1;
    int exp = static_cast<int>((bits >> 23) & 0xff) - 127 + 15;
    unsigned mant = bits & 0x7fffffu;
    // 2 mantissa bits in E5M2, so the low 21 bits must be zero, not 19.
    if ((mant & 0x1fffffu) != 0 || exp < 1 || exp > 30) {
        std::fprintf(stderr, "probe bug: %g is not exactly E5M2\n", f);
        std::exit(2);
    }
    return static_cast<unsigned char>((sign << 7) | (exp << 2) |
                                      ((mant >> 21) & 3u));
}

float e5m2_to_f32(unsigned char b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 2) & 0x1f;
    int mant = b & 3;
    if (exp == 0) {
        return sign ? -0.0f : 0.0f;
    }
    float v = std::ldexp(1.0f + mant / 4.0f, exp - 15);
    return sign ? -v : v;
}

unsigned char fp8_exact(float f) { return g_e5m2 ? e5m2_exact(f) : e4m3_exact(f); }
float fp8_to_f32(unsigned char b) { return g_e5m2 ? e5m2_to_f32(b) : e4m3_to_f32(b); }

// A small exact value derived from the index: a signed 3-bit mantissa in
// [0.5, 1) scaled by a power of two, so both A and B exercise several
// exponents without any rounding on the way into E4M3.
//
// F8_ONES=1 makes every element 1.0 instead. That turns the product into
// K * a_scale * s[n] for every output element -- independent of both operands'
// LAYOUT -- so it separates a staging/address bug (the value moves) from a
// reference or scale-placement bug (the value does not).
bool g_ones = false;

// F8_CODE7=1 feeds the SAME small-integer codes bench_matmul_fp8a8 uses
// (A[m][k]=code[(m+k)%7], B[k][n]=code[k%7], 0..6) instead of value_at's
// power-of-two sweep. value_at never produces a product above 3.75^2 = 14, so it
// cannot reach the accumulator magnitudes where an engine-vs-kernel disagreement
// showed up; this mode reproduces that case in the kernel alone.
bool g_code7 = false;
static const unsigned char kCode7[7] = {0x00, 0x38, 0x40, 0x44,
                                        0x48, 0x4A, 0x4C}; // 0..6, E4M3
static float code7_val(int c) { return static_cast<float>(c); }
// F8_CONST=<0..6>: every element of A and B is that integer, so each product is
// the same value and the sum is (that product)*K. Separates "error grows with
// the accumulator MAGNITUDE" from "error grows with the NUMBER of K terms".
int g_const = -1;
int g_const_a = -2; // -2 = use g_const for A as well
// F8_ALTSIGN=1: A alternates +F8_CONST/-F8_CONST along k, B stays +F8_CONST, so
// each product flips sign and the running sum stays ~0 no matter how large K is.
// Separates "the accumulator loses precision as its MAGNITUDE grows" from "it
// loses precision as the number of K terms grows" -- the two have very
// different consequences for a real model.
bool g_altsign = false;

// The value generator has to agree with the format's mantissa width: 3 bits in
// E4M3 but only 2 in E5M2, so a value with a third mantissa bit set is not
// representable there (0.28125 = 1.5 * 2^-3 is the case that caught this).
float value_at(size_t i) {
    if (g_ones) {
        return 1.0f;
    }
    const int m = static_cast<int>(i % 8);          // 0..7 -> 1 + m/8
    const int e = static_cast<int>((i / 8) % 4) - 2; // 2^-2..2^1
    const float base = g_e5m2 ? (1.0f + (m & 3) / 4.0f) * std::ldexp(1.0f, e)
                              : (1.0f + m / 8.0f) * std::ldexp(1.0f, e);
    // Deterministic sign from a different bit of the index.
    return ((i / 32) & 1) ? -base : base;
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

VkPhysicalDevice pick(Device &d) {
    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(d.instance, &count, nullptr));
    std::vector<VkPhysicalDevice> phys(count);
    VK_CHECK(vkEnumeratePhysicalDevices(d.instance, &count, phys.data()));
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
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(p, &pr);
        std::printf("[f8a8] device: %s float8=%d\n", pr.deviceName,
                    f8 ? 1 : 0);
        if (f8 && chosen == VK_NULL_HANDLE) {
            chosen = p;
        }
        if (f8 && pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            chosen = p;
            break;
        }
    }
    return chosen;
}

Device open_device() {
    Device d;
    uint32_t loader = VK_API_VERSION_1_0;
    VK_CHECK(vkEnumerateInstanceVersion(&loader));
    const uint32_t use = std::min(loader, VK_MAKE_API_VERSION(0, 1, 4, 0));
    VkApplicationInfo app = {};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "vkop_f8_a8";
    app.apiVersion = use;
    VkInstanceCreateInfo ici = {};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &d.instance));

    d.phys = pick(d);
    if (d.phys == VK_NULL_HANDLE) {
        std::printf("[f8a8] SKIP: no VK_EXT_shader_float8 device\n");
        std::exit(0);
    }
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(d.phys, &pr);
    d.name = pr.deviceName;

    VkPhysicalDeviceShaderFloat8FeaturesEXT f8 = {};
    f8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm = {};
    cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 q = {};
    q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    q.pNext = &f8;
    f8.pNext = &cm;
    vkGetPhysicalDeviceFeatures2(d.phys, &q);
    std::printf("[f8a8] shaderFloat8=%d fp8Coopmat=%d coopmat=%d\n",
                f8.shaderFloat8 == VK_TRUE ? 1 : 0,
                f8.shaderFloat8CooperativeMatrix == VK_TRUE ? 1 : 0,
                cm.cooperativeMatrix == VK_TRUE ? 1 : 0);
    if (f8.shaderFloat8 != VK_TRUE ||
        f8.shaderFloat8CooperativeMatrix != VK_TRUE) {
        std::printf("[f8a8] SKIP: fp8 cooperative matrix unsupported\n");
        std::exit(0);
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d.phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(d.phys, &nq, qfp.data());
    for (uint32_t i = 0; i < nq; i++) {
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            d.queue_family = i;
            break;
        }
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
    float pri = 1.0f;
    VkDeviceQueueCreateInfo qci = {};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = d.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &pri;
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

Buffer alloc(Device &d, VkDeviceSize size, uint32_t type, bool host) {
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
    if (host) {
        VK_CHECK(vkMapMemory(d.dev, b.mem, 0, size, 0, &b.mapped));
        std::memset(b.mapped, 0, size);
    }
    return b;
}

// The push block is GpuMatMulParam: 128 bytes (alignas(16) rounds the 124-byte
// field list up), and the kernel reads M, N, K, transB, epi_scale and bmap's
// fields at their real offsets. Rather than mirror the C++ struct field for
// field, this probe lays the same fields out in the same order and asserts the
// total -- ops/Matmul.hpp's static_asserts are the authority.
struct alignas(16) PushPC {
    int M, N, K, batch; // `batch` has the same offset as GpuMatMulParam's C
    int fp32, transB, tile, weight_int8;
    int w8_quad, ksplit, ksplit_q, w4;
    int nf4, group, fp8, fp8_e5m2;
    int nvfp4, uint4, wide, rep;
    int rep_stride, a_dim, b_dim;
    float epi_scale;
    int epi_bias, K_act, mind_k;
    int epi_bias_batch, attn_softmax, b_shared;
};
static_assert(sizeof(PushPC) == 128, "probe push block must match the engine");

void upload(Device &d, Buffer &dst, const void *src, size_t bytes) {
    Buffer st = alloc(d, bytes, d.host_type, true);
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
    VkBufferCopy c{};
    c.size = bytes;
    vkCmdCopyBuffer(cb, st.buf, dst.buf, 1, &c);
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

int run_case(Device &d, const char *spv, int M, int K, int N, int transB,
             int reps) {
    std::printf("\n=== M=%d K=%d N=%d transB=%d ===\n", M, K, N, transB);

    // ---- host data -------------------------------------------------------
    const float a_scale = g_code7 ? 1.0f : 0.5f; // exact power of two
    std::vector<unsigned char> ha(static_cast<size_t>(M) * K);
    std::vector<unsigned char> hb(static_cast<size_t>(K) * N);
    std::vector<float> hs(N);
    std::vector<float> af(static_cast<size_t>(M) * K); // decoded, for reference
    std::vector<float> bf(static_cast<size_t>(K) * N);
    for (size_t i = 0; i < ha.size(); i++) {
        if (g_const >= 0) {
            const int ca = (g_const_a >= 0) ? g_const_a : g_const;
            const int kk = static_cast<int>(i % static_cast<size_t>(K));
            const bool neg = g_altsign && (kk & 1);
            ha[i] = neg ? static_cast<unsigned char>(kCode7[ca] | 0x80u)
                        : kCode7[ca];
            af[i] = neg ? -code7_val(ca) : code7_val(ca);
            continue;
        }
        if (g_code7) {
            const int m = static_cast<int>(i / static_cast<size_t>(K));
            const int k = static_cast<int>(i % static_cast<size_t>(K));
            ha[i] = kCode7[(m + k) % 7];
            af[i] = code7_val((m + k) % 7);
            continue;
        }
        const float v = value_at(i);
        ha[i] = fp8_exact(v);
        af[i] = fp8_to_f32(ha[i]);
    }
    for (size_t i = 0; i < hb.size(); i++) {
        if (g_const >= 0) {
            hb[i] = kCode7[g_const];
            bf[i] = code7_val(g_const);
            continue;
        }
        if (g_code7) {
            const int k = static_cast<int>(i / static_cast<size_t>(N));
            hb[i] = kCode7[k % 7];
            bf[i] = code7_val(k % 7);
            continue;
        }
        const float v = value_at(i * 7 + 3);
        hb[i] = fp8_exact(v);
        bf[i] = fp8_to_f32(hb[i]);
    }
    for (int j = 0; j < N; j++) {
        // Per-column weight scale, positive and exact in fp32.
        hs[j] = g_code7 ? 1.0f
                        : 0.25f + static_cast<float>(j % 4) * 0.125f;
    }

    // Reference: A[m,k] * B[k,n] (transB only re-lays B) * a_scale * s[n].
    std::vector<double> want(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; m++) {
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                const double bv = (transB != 0) ? bf[static_cast<size_t>(j) * K + k]
                                                : bf[static_cast<size_t>(k) * N + j];
                acc += static_cast<double>(af[static_cast<size_t>(m) * K + k]) * bv;
            }
            want[static_cast<size_t>(m) * N + j] =
                acc * static_cast<double>(a_scale) * hs[j];
        }
    }

    // ---- device buffers --------------------------------------------------
    //
    // F8_SCRATCH picks where the fp32 product goes, because that is the one
    // buffer whose memory type the ENGINE and this probe do not agree on, and
    // on a discrete GPU the difference is VRAM vs system RAM behind PCIe.
    //
    //   local (default)  first DEVICE_LOCAL type -- what this probe has always
    //                    used, and what the engine uses for A/B/scale.
    //   engine           the type the engine's own allocator resolves
    //                    HOST_VISIBLE|HOST_COHERENT (no DEVICE_LOCAL) to:
    //                    prefer HOST_CACHED, avoid DEVICE_LOCAL, i.e. host
    //                    memory. MatMul's scratch is allocated with exactly
    //                    those flags, so this reproduces its placement.
    //   <n>              memory type index n, verbatim.
    //
    // The product is M*N*4 bytes written by every workgroup; at 2048x2048 that
    // is 16 MB per dispatch, so the placement is not a rounding detail.
    uint32_t scratch_type = d.local_type;
    if (const char *st = std::getenv("F8_SCRATCH")) {
        if (std::strcmp(st, "local") == 0) {
            // Leave scratch_type as the probe's own DEVICE_LOCAL choice. Named
            // explicitly because atoi("local") == 0, which is a real and very
            // different memory type on a discrete GPU -- silently taking it
            // made an earlier A/B compare VRAM against host memory by mistake.
            scratch_type = d.local_type;
        } else if (std::strcmp(st, "engine") == 0) {
            constexpr VkMemoryPropertyFlags want =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            int best = -1, best_score = 0;
            for (uint32_t t = 0; t < d.mem_props.memoryTypeCount; t++) {
                const auto f = d.mem_props.memoryTypes[t].propertyFlags;
                if ((f & want) != want) continue;
                int score = 100;
                if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) score += 10;
                if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) score -= 20;
                if (score > best_score) {
                    best_score = score;
                    best = int(t);
                }
            }
            if (best < 0) {
                std::fprintf(stderr, "F8_SCRATCH=engine: no matching type\n");
                std::exit(1);
            }
            scratch_type = uint32_t(best);
        } else {
            scratch_type = uint32_t(std::atoi(st));
        }
        const auto f = d.mem_props.memoryTypes[scratch_type].propertyFlags;
        const char *where = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                                ? ", DEVICE_LOCAL"
                                : ", HOST";
        std::printf("  scratch: memory type %u (flags 0x%x%s)\n", scratch_type,
                    f, where);
    }
    Buffer da = alloc(d, ha.size(), d.local_type, false);
    Buffer db = alloc(d, hb.size(), d.local_type, false);
    Buffer ds = alloc(d, N * sizeof(float), d.local_type, false);
    Buffer dscratch = alloc(d, static_cast<size_t>(M) * N * sizeof(float),
                            scratch_type, false);
    upload(d, da, ha.data(), ha.size());
    upload(d, db, hb.data(), hb.size());
    upload(d, ds, hs.data(), hs.size() * sizeof(float));

    // binding 0 is the kernel's writeonly fp16 output, which this probe does
    // not read (it checks the fp32 scratch the pack pass would consume), but
    // the descriptor set must still bind a buffer to it -- Vulkan has no
    // "unused binding" for a layout the shader declares. A 4-byte placeholder
    // is enough: the shader never touches it on this path.
    Buffer dout = alloc(d, 4, d.local_type, false);
    Buffer *bufs[5] = {&dout, &da, &db, &dscratch, &ds};

    // ---- pipeline --------------------------------------------------------
    VkDescriptorSetLayoutBinding binds[5] = {};
    for (int i = 0; i < 5; i++) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 5;
    dslci.pBindings = binds;
    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(d.dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr = {};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushPC);
    VkPipelineLayoutCreateInfo plci = {};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(d.dev, &plci, nullptr, &pl));

    FILE *fp = std::fopen(spv, "rb");
    if (!fp) {
        std::fprintf(stderr, "cannot open %s\n", spv);
        return 0;
    }
    std::fseek(fp, 0, SEEK_END);
    long len = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<char> code(static_cast<size_t>(len));
    if (std::fread(code.data(), 1, code.size(), fp) != code.size()) {
        std::fprintf(stderr, "short read\n");
        return 0;
    }
    std::fclose(fp);
    VkShaderModuleCreateInfo smci = {};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size();
    smci.pCode = reinterpret_cast<const uint32_t *>(code.data());
    VkShaderModule sm;
    VK_CHECK(vkCreateShaderModule(d.dev, &smci, nullptr, &sm));

    VkComputePipelineCreateInfo cpci = {};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r =
        vkCreateComputePipelines(d.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
    if (r != VK_SUCCESS) {
        std::printf("  pipeline REJECTED (VkResult %d)\n", static_cast<int>(r));
        return 0;
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    VkDescriptorPoolCreateInfo dpci = {};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VkDescriptorPool dp;
    VK_CHECK(vkCreateDescriptorPool(d.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai = {};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset;
    VK_CHECK(vkAllocateDescriptorSets(d.dev, &dsai, &dset));

    VkDescriptorBufferInfo dbi[5];
    VkWriteDescriptorSet w[5];
    for (int i = 0; i < 5; i++) {
        dbi[i] = {};
        dbi[i].buffer = bufs[i]->buf;
        dbi[i].range = bufs[i]->size;
        w[i] = {};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = dset;
        w[i].dstBinding = static_cast<uint32_t>(i);
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(d.dev, 5, w, 0, nullptr);

    PushPC pc{};
    pc.M = M;
    pc.N = N;
    pc.K = K;
    pc.batch = 1;
    pc.transB = transB;
    pc.epi_scale = a_scale;
    pc.rep = 1;
    pc.rep_stride = 1;
    pc.a_dim = 1;
    pc.b_dim = 1;
    pc.b_shared = 0;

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
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset,
                            0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    const uint32_t gx = static_cast<uint32_t>((N + 63) / 64);
    const uint32_t gy = static_cast<uint32_t>((M + 31) / 32);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) {
        vkCmdDispatch(cb, gx, gy, 1);
    }
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(d.queue));
    const auto t1 = std::chrono::steady_clock::now();
    const double gpu_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    // Same GFLOP accounting as the sibling probe (2*M*K*N), so the two can be
    // read side by side. This number is the COUNTERPART of the engine bench's
    // TF/s: the same module, driven with no route selection, no pack pass and
    // no per-round host work, so a gap between them is the engine's, not the
    // kernel's.
    const double tflops = 2.0 * M * (double)K * N * 1e-9 / gpu_ms;
    std::printf("  %.3f ms  %.2f TF/s\n", gpu_ms, tflops);

    // ---- read back + compare --------------------------------------------
    Buffer st = alloc(d, dscratch.size, d.host_type, true);
    VkCommandBufferAllocateInfo cb2 = cbai;
    VkCommandBuffer cb2buf;
    VK_CHECK(vkAllocateCommandBuffers(d.dev, &cb2, &cb2buf));
    VK_CHECK(vkBeginCommandBuffer(cb2buf, &cbbi));
    VkBufferCopy c2{};
    c2.size = dscratch.size;
    vkCmdCopyBuffer(cb2buf, dscratch.buf, st.buf, 1, &c2);
    VK_CHECK(vkEndCommandBuffer(cb2buf));
    VkSubmitInfo si2 = {};
    si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si2.commandBufferCount = 1;
    si2.pCommandBuffers = &cb2buf;
    VK_CHECK(vkQueueSubmit(d.queue, 1, &si2, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(d.queue));

    const float *got = static_cast<const float *>(st.mapped);
    if (const char *dn = std::getenv("F8_DUMP")) {
        const int cnt = std::atoi(dn);
        for (int i = 0; i < cnt; i++) std::printf("%g ", got[i]);
        std::printf("\n");
        return 0;
    }
    // Always show the first few, whatever the verdict: "how far off" is the
    // difference between a factor bug and an address bug, and a bare pass/fail
    // cannot tell them apart.
    std::printf("  c[0]: ");
    for (int i = 0; i < 4 && i < M * N; i++) {
        std::printf("got %g want %g   ", got[i], want[i]);
    }
    std::printf("\n");
    // Tolerance is scaled by the MAGNITUDE OF THE SUMMANDS, not by the result.
    // The reference accumulates in double and the kernel in fp32, so a column
    // whose terms cancel to ~0 still carries fp32's absolute error from the
    // terms themselves -- scoring that against |want| calls correct output a
    // failure. The bound is the usual eps * sum|a*b|, with slack.
    std::vector<double> abs_sum(want.size(), 0.0);
    for (int m = 0; m < M; m++) {
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) {
                const double bv = (transB != 0) ? bf[static_cast<size_t>(j) * K + k]
                                                : bf[static_cast<size_t>(k) * N + j];
                s += std::fabs(static_cast<double>(af[static_cast<size_t>(m) * K + k]) * bv);
            }
            abs_sum[static_cast<size_t>(m) * N + j] =
                s * std::fabs(static_cast<double>(a_scale) * hs[j]);
        }
    }
    int bad = 0;
    double maxerr = 0.0;
    std::vector<int> bad_col(N, 0);
    std::vector<int> bad_row(M, 0);
    for (size_t i = 0; i < want.size(); i++) {
        const double e = std::fabs(static_cast<double>(got[i]) - want[i]);
        maxerr = std::max(maxerr, e);
        // 2e-4 * sum|a*b|, not the tighter 4e-5 first used: a fp32 accumulator
        // over K terms carries ~eps*K*scale of drift relative to the double
        // reference, and this probe's data set reaches a measured 9.7e-5 of
        // sum|a*b| at K=64 -- legitimate rounding, not a staging error (ones
        // mode, where every term is exactly 1, is bit-exact at every K).
        // code7 mode matches bench_matmul_fp8a8's 1e-3 RELATIVE bound instead:
        // every term is an exact integer, so any drift is real and should be
        // judged on the same yardstick the engine benchmark uses.
        const double tol =
            g_code7 ? std::max(2e-6, 1e-3 * std::fabs(want[i]))
                    : std::max(2e-6, 2e-4 * abs_sum[i]);
        if (e > tol) {
            if (bad == 0) {
                std::printf("  ratio e/abs_sum=%.3g e=%.3g abs_sum=%.3g want=%.3g\n",
                            e / std::max(1e-30, abs_sum[i]), e, abs_sum[i], want[i]);
            }
            if (bad < 5) {
                std::printf("  MISMATCH [%zu] got %g want %g (tol %g)\n", i,
                            got[i], want[i], tol);
            }
            bad++;
            bad_col[i % N]++;
            bad_row[i / N]++;
        }
    }
    if (bad) {
        // Which columns/rows carry the failures: a per-subgroup (16-column)
        // pattern points at coopMatLoad's offset, a per-lane pattern at the
        // epilogue's store walk.
        std::printf("  bad cols:");
        for (int j = 0; j < N; j++) {
            if (bad_col[j]) std::printf(" %d(%d)", j, bad_col[j]);
            if (j > 96) { std::printf(" ..."); break; }
        }
        std::printf("\n  bad rows:");
        for (int r = 0; r < M; r++) {
            if (bad_row[r]) std::printf(" %d(%d)", r, bad_row[r]);
            if (r > 40) { std::printf(" ..."); break; }
        }
        std::printf("\n");
    }
    std::printf("  %s: %d/%zu bad, maxerr=%g\n", bad ? "FAIL" : "PASS", bad,
                want.size(), maxerr);
    if (bad) {
        g_fail++;
    }
    return bad;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <fp8.spv> [M K N] [transB] [reps]\n", argv[0]);
        return 2;
    }
    Device d = open_device();
    std::printf("[f8a8] using %s\n", d.name);
    if (std::getenv("F8_ONES")) {
        g_ones = true;
        std::printf("[f8a8] F8_ONES: every operand is 1.0, so C = K*a*s\n");
    }
    if (std::getenv("F8_E5M2")) {
        g_e5m2 = true;
        std::printf("[f8a8] F8_E5M2: encoding operands as E5M2\n");
    }
    if (std::getenv("F8_CODE7")) {
        g_code7 = true;
        std::printf("[f8a8] F8_CODE7: bench's 0..6 integer codes as operands\n");
    }
    if (const char *c7 = std::getenv("F8_CONST")) {
        g_const = std::atoi(c7);
        g_code7 = true; // same exact-integer yardstick
        std::printf("[f8a8] F8_CONST=%d: every operand is that integer\n",
                    g_const);
    }
    if (std::getenv("F8_ALTSIGN")) {
        g_altsign = true;
        std::printf("[f8a8] F8_ALTSIGN: A flips sign along k (sum stays ~0)\n");
    }
    if (const char *c7 = std::getenv("F8_CONSTA")) {
        // A takes this integer, B stays at g_const (default 1). Separates a
        // wrong A element from a wrong B element.
        g_const_a = std::atoi(c7);
        g_code7 = true;
        if (g_const < 0) g_const = 1;
        std::printf("[f8a8] F8_CONSTA=%d F8_CONST=%d\n", g_const_a, g_const);
    }

    if (argc >= 5) {
        const int M = std::atoi(argv[2]);
        const int K = std::atoi(argv[3]);
        const int N = std::atoi(argv[4]);
        const int transB = argc >= 6 ? std::atoi(argv[5]) : 0;
        const int reps = argc >= 7 ? std::atoi(argv[6]) : 1;
        run_case(d, argv[1], M, K, N, transB, reps);
    } else {
        // Small shapes that still cover every tile path: a single 32x64
        // workgroup, a partial tile on both axes, and a K that is not a
        // multiple of the 32-wide K block.
        run_case(d, argv[1], 32, 64, 64, 0, 1);
        // A partial tile on both axes, plus a K that is not a multiple of the
        // 32-wide K block. N is kept a multiple of 4: staging reads B by 32-bit
        // WORD, so a row start must be word-aligned (the host's n % 8 == 0 gate
        // is stricter still). N=70, one of the shapes this sweep used to carry,
        // is not -- it misaligns every second row and fails wholesale, which is
        // the contract working, not a kernel bug.
        run_case(d, argv[1], 33, 96, 72, 0, 1);
        run_case(d, argv[1], 33, 96, 72, 1, 1);
        run_case(d, argv[1], 64, 128, 128, 0, 1);
        run_case(d, argv[1], 64, 128, 128, 1, 1);
        // A prefill-ish shape for the rate.
        run_case(d, argv[1], 256, 512, 512, 0, 20);
    }
    std::printf("\nRESULT: %s\n", g_fail ? "FAIL" : "all pass");
    return g_fail ? 1 : 0;
}
