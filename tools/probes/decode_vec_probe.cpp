// Copyright 2026 @junka
// decode_vec_probe: group-wise 4-bit weight MatMul whose dequantization runs
// inside OpCooperativeMatrixLoadTensorNV, via
// VK_NV_cooperative_matrix_decode_vector (Vulkan 1.4, registered extension
// 690).
//
// What it answers, in order:
//   1. Does this device expose the extension at all, and does it take the
//      feature bit on a logical device? (SKIP when absent.)
//   2. Is shaders/buffer/matmul_decode_vec_w4.comp numerically right? The
//      reference is built from the SAME packed kq4 payload the kernel reads,
//      in fp32, so a wrong nibble order, a wrong group-scale index or a
//      transposed fragment shows up as a wrong number rather than a plausible
//      one.
//   3. Is the vector decode worth using? The same source built with
//      -DVEC_DECODE=0 (scalar DecodeFunc only) and -DVEC_DECODE=1
//      (DecodeVectorFunc, V=4) is timed back to back on the same weight bytes.
//      The extension lets the implementation ignore the vector callback at any
//      site, so timing alone cannot distinguish "cheaper decode" from "the
//      driver never called it" -- DV_COUNT answers that directly.
//   4. How does it compare with the shipped lowbit cooperative-matrix kernel
//      (-DDEC_BLK / matmul_lowbit_coop)? Pass --baseline <lowbit_coop.spv>
//      (built with -DTILE=16 -DBITS=4 -DPC_V1; KB is deliberately NOT passed --
//      the shader defaults it to 1, and the shipped key
//      buffer_matmul_lowbit_coop16_kq4 is that same build, see CMakeLists.txt
//      line ~1488) and the same weight bytes are timed through both.
//
//      The shipped route for small grids is not the PC_V1 build but the split-K
//      _ks variant (the same source without -DPC_V1, CMakeLists line ~1490), so
//      a --baseline comparison against PC_V1 alone UNDERSTATES the incumbent.
//      See the A/B verdict below for what that means when comparing.
//
// MEASURED RESULT (b3, RTX 4000 Ada, driver 620.73.04): the extension is
// exposed, the feature bit is accepted, and the DIRECT form (STAGE_B 0, decode
// straight into the fp16 UseB fragment) is CORRECT -- 0 wrong of 32768 at
// 1024x512, holding across 256x256..4096x1024 and group 32/64/128, and
// 4096x4096 m=64 in 208 us with the (scale, zero) pairs staged in shared. It is
// the fastest form of THIS kernel. It is not, however, fast enough to replace
// the shipped kq4 route -- see the A/B verdict below before reading anything
// into that 208 us.
//
// This paragraph used to claim the opposite -- that a float16_t fragment comes
// back only 1/4 filled and that the only correct form is the fp32-accumulator
// round trip, 4-6x slower than matmul_lowbit_coop. Both were symptoms of ONE
// bug, since fixed: the B tensor layout carried a DWORD-granular stride
// ((K/8, GROUP/8)) where the extension wants BLOCKS -- blockSize (1, 32) with
// stride (K/32, 1) and the whole 16-byte block as the pointee. With the dword
// stride the driver decoded only BN/stride[1] of the fragment's columns, which
// reads as "partially filled" but is really wrong block addressing. The kernel
// header (shaders/buffer/matmul_decode_vec_w4.comp, "THE TENSOR LAYOUT") is the
// authority; if you are reading this probe header for the verdict, read that
// one too -- this file is where the stale version survived.
//
// DecodeVectorFunc is still declined (DV_COUNT: scalar=294912, vector=0 for one
// dispatch, with the vector operand present in the SPIR-V). That is a LEGAL
// fallback, not a dead path: SPV_NV_cooperative_matrix_decode_vector issue 2
// lets an implementation invoke the scalar DecodeFunc per element at any call
// site, and "the V return components do not naturally map to adjacent registers
// at that site" is exactly the direct-register-load case. The per-element
// scalar callback is what does the work, and it works. VEC_DECODE=1 only adds
// the unused vector operand for the A/B.
//
// MEASURED: the like-for-like A/B against the SHIPPED kq4 route has now been
// run (2026-12-09, interleaved arms, min-of-3, GPU serialized on b3, SM clock
// flat at 1500 MHz). VERDICT: decode_vector is CORRECT but LOSES on every
// shape -- do NOT route kq4 through it. The 208-vs-219 us above was against
// the cm2 fp16-WEIGHT GEMM, which reads four times the weight bytes, and that
// favorable framing does not survive contact with the real comparison:
//
//   shape        M    vec us   lowbit_coop  ratio
//   4096x4096   64     207.9        159.0   0.77x
//   4096x4096  256     555.8        339.9   0.61x
//   2048x2048   64      80.9         62.9   0.78x
//   2048x2048  256     171.7         93.2   0.54x
//   2048x12288  64     207.0        111.2   0.54x
//   2048x12288 256     734.7        387.3   0.53x
//   512x8192    64      46.0         25.2   0.55x
// and m = 1/32/128/512 at 4096x4096 are 0.52-0.76x. Groups 32/64/128 and
// DV_COPIES=4 (L2 residency defeated) leave the ratio unmoved. wrong=0
// everywhere for all three kernels.
//
// The comparison UNDERSTATES the incumbent: the engine dispatches the split-K
// _ks build for grids short of workgroups, and that arm is faster still
// (4096x4096 m=64: 94.0 us, 0.45x; 2048x2048 m=64: 35.5 us, 0.44x).
//
// The negative is clean and mechanistic: DV_COUNT still shows the driver
// declining DecodeVectorFunc, so 208 us is the per-element SCALAR fallback
// cost, and it does not beat a dedicated coopmat kernel that has its own
// staging, epilogue and SwiGLU fold. Also note the two kernels are not
// drop-in equivalent -- matmul_lowbit_coop carries pc.swiglu gate/up folding
// and a bf16-activation build; matmul_decode_vec_w4 has neither.
//
// Like cm2_probe, this owns its own VkDevice: vkop's VulkanDevice never puts
// the cm2 tensor-addressing or decode-vector feature structs in the
// vkCreateDevice chain, and both postdate the 1.3.275 headers some hosts ship.
// It links only libvulkan, so it runs wherever the loader does, with no
// dependency on the shader archive.
//
// Usage:
//   decode_vec_probe <decode-vector.spv> [--novec <scalar.spv>]
//                    [--baseline <lowbit_coop.spv>]
//                    [--m M] [--shape KxN] [--tile WGMxWGN] [--group G]
//                    [--iters N] [--seed S]
//
// Env knobs:
//   DV_GPU=<substr>    pick the physical device by name (multi-GPU hosts)
//   DV_COPIES=<n>      rotate n independent weight buffers per dispatch, so a
//                      large weight cannot stay L2-resident across the timed
//                      chain and report cache bandwidth.
//   DV_COUNT=1         print how many times each decode callback ran. This is
//                      the beacon: DecodeVectorFunc is opportunistic, so
//                      vector=0 means the kernel did not actually use it.
//   DV_PROBE_W=1       A becomes the identity, so C[r][n] IS the decoded
//                      weight W[r][n]; the probe dumps a window against the
//                      payload reference to name any permutation.
//   DV_FILL=1          with DV_PROBE_W, count the fragment elements that came
//                      back non-zero. When this dipped below the full tile the
//                      cause was the block-stride bug (see the verdict above),
//                      not the component type; it stays as the regression check
//                      that catches a layout change re-introducing it.
//   DV_TRACE=1         the kernel is expected to be a coordinate recorder
//                      (out[0] counter + records) rather than this kernel.
//   DV_TIME_ONLY=1     skip the host reference; for prefill-sized shapes.
//
// Exit status: 0 all pass, 1 mismatch / setup failure. The probe flushes and
// _exit()s because b3's driver SIGSEGVs in an EGL atexit handler.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

// ---- declarations the older header trees lack ----------------------------
#if !defined(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME)
#define VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME "VK_NV_cooperative_matrix2"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV     \
    ((VkStructureType)1000593000)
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
#endif

#if !defined(VK_NV_cooperative_matrix_decode_vector)
#define VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME                  \
    "VK_NV_cooperative_matrix_decode_vector"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV \
    ((VkStructureType)1000689000)
typedef struct VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV {
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrixDecodeVector;
} VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV;
#endif

namespace {

void die(const char *msg) {
    std::fprintf(stderr, "decode_vec_probe: %s\n", msg);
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

// Upload through a host-visible staging copy, so the timed kernel reads the
// same memory class a real weight would.
void upload(VkPhysicalDevice pd, VkDevice dev, VkQueue q, uint32_t qfam,
            Buffer &dst, const void *src, size_t bytes) {
    Buffer stage = make_buffer(pd, dev, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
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
    Buffer stage = make_buffer(pd, dev, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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

struct PC {
    int M, N, K, group;
};

// shaders/buffer/matmul_lowbit_coop.comp (the -DPC_V1 build) takes a 24-byte
// block: rows, N, K, group, act, swiglu. Only the --baseline comparison uses
// this; its payload and scale bindings match the ones the decode kernel reads.
struct LowbitPC {
    int rows, N, K, group;
    int act, swiglu;
};

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp > 15)
        return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -24)
        return static_cast<uint16_t>(sign);
    if (exp < -14) {
        uint32_t m = mant | 0x800000u;
        const int shift = -14 - exp;
        uint32_t h = m >> (13 + shift);
        if ((m >> (12 + shift)) & 1u)
            h += 1u;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
    if (mant & 0x1000u)
        h += 1u;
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

// ---- the kq4 payload -----------------------------------------------------
// Same contract as shaders/buffer/matmul_lowbit.comp:
//   column n owns K/32 blocks; block kb holds k = 32kb .. 32kb+31 in four
//   dwords; word j holds k = 8j .. 8j+7, and inside a word byte b (b = k % 4)
//   carries nibble p = (k % 8) / 4 -- low nibble for p = 0, high for p = 1.
struct Payload {
    std::vector<uint32_t> words; // N * K / 8 dwords, column-major
    std::vector<uint32_t> scale; // N * (K / group) packed (scale, zero)
    std::vector<uint8_t> q;      // [N][K] unsigned codes, for the reference
    std::vector<float> sc;       // [N][K / group] scale
    std::vector<float> zp;       // [N][K / group] zero point
};

Payload make_payload(int N, int K, int group, uint32_t seed) {
    Payload p;
    const int groups = K / group;
    p.words.assign(static_cast<size_t>(N) * (K / 8), 0u);
    p.scale.assign(static_cast<size_t>(N) * groups, 0u);
    p.q.assign(static_cast<size_t>(N) * K, 0u);
    p.sc.resize(static_cast<size_t>(N) * groups);
    p.zp.resize(static_cast<size_t>(N) * groups);
    uint32_t st = seed;
    auto lcg = [&]() {
        st = st * 1664525u + 1013904223u;
        return st;
    };
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < groups; g++) {
            // Small positive scale, any zero point in [0, 15].
            p.sc[static_cast<size_t>(n) * groups + g] =
                0.005f + 0.02f * static_cast<float>(lcg() & 0xFFFFu) / 65535.0f;
            p.zp[static_cast<size_t>(n) * groups + g] =
                static_cast<float>(lcg() % 16u);
            // The pair is unpackHalf2x16: .x (low half) is the scale, .y (high
            // half) the zero point -- the order matmul_lowbit*.comp reads.
            p.scale[static_cast<size_t>(n) * groups + g] =
                f32_to_f16(p.sc[static_cast<size_t>(n) * groups + g]) |
                (f32_to_f16(p.zp[static_cast<size_t>(n) * groups + g]) << 16);
            // Re-read the fp16-rounded pair so the reference matches the bits
            // the kernel will decode.
            const uint32_t packed =
                p.scale[static_cast<size_t>(n) * groups + g];
            p.sc[static_cast<size_t>(n) * groups + g] =
                f16_to_f32(static_cast<uint16_t>(packed & 0xFFFFu));
            p.zp[static_cast<size_t>(n) * groups + g] =
                f16_to_f32(static_cast<uint16_t>(packed >> 16));
        }
        for (int k = 0; k < K; k++) {
            const uint8_t q = static_cast<uint8_t>(lcg() & 0xFu);
            p.q[static_cast<size_t>(n) * K + k] = q;
            const int kb = k / 32;
            const int j = (k % 32) / 8;
            const int b = k % 4;
            const int pl = (k % 8) / 4;
            const size_t wi = static_cast<size_t>(n) * (K / 8) + kb * 4 + j;
            p.words[wi] |= static_cast<uint32_t>(q) << (8 * b + 4 * pl);
        }
    }
    return p;
}

float weight_at(const Payload &p, int K, int group, int k, int n) {
    const int groups = K / group;
    const int g = k / group;
    const float s = p.sc[static_cast<size_t>(n) * groups + g];
    const float z = p.zp[static_cast<size_t>(n) * groups + g];
    return s * (static_cast<float>(p.q[static_cast<size_t>(n) * K + k]) - z);
}

} // namespace

namespace {

struct Pipeline {
    VkShaderModule sm = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};

Pipeline make_pipeline(VkDevice dev, VkPipelineLayout layout,
                       const std::vector<uint32_t> &spv) {
    Pipeline p;
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    if (vkCreateShaderModule(dev, &smci, nullptr, &p.sm) != VK_SUCCESS) {
        die("vkCreateShaderModule");
    }
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = p.sm;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr,
                                 &p.pipe) != VK_SUCCESS) {
        die("vkCreateComputePipelines");
    }
    return p;
}

std::vector<uint32_t> load_spv(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f)
        die("cannot open spirv");
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(static_cast<size_t>(n) / 4);
    if (std::fread(spv.data(), 1, static_cast<size_t>(n), f) !=
        static_cast<size_t>(n)) {
        die("short read");
    }
    std::fclose(f);
    return spv;
}

} // namespace

int main(int argc, char **argv) {
    const char *spv_vec = nullptr;
    const char *spv_scalar = nullptr;
    const char *spv_baseline = nullptr;
    int M = 64, K = 2048, N = 2048, iters = 16, group = 32;
    int WGM = 64, WGN = 64;
    uint32_t seed = 0x1234u;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc)
                die("missing argument value");
            return argv[++i];
        };
        if (a[0] != '-') {
            spv_vec = a;
        } else if (!std::strcmp(a, "--novec")) {
            spv_scalar = next();
        } else if (!std::strcmp(a, "--baseline")) {
            spv_baseline = next();
        } else if (!std::strcmp(a, "--m")) {
            M = std::atoi(next());
        } else if (!std::strcmp(a, "--shape")) {
            const char *v = next();
            const char *x = std::strchr(v, 'x');
            if (!x)
                die("--shape wants KxN");
            K = std::atoi(v);
            N = std::atoi(x + 1);
        } else if (!std::strcmp(a, "--tile")) {
            const char *v = next();
            if (std::sscanf(v, "%dx%d", &WGM, &WGN) != 2)
                die("--tile wants WGMxWGN");
        } else if (!std::strcmp(a, "--group")) {
            group = std::atoi(next());
        } else if (!std::strcmp(a, "--iters")) {
            iters = std::atoi(next());
        } else if (!std::strcmp(a, "--seed")) {
            seed = static_cast<uint32_t>(std::strtoul(next(), nullptr, 0));
        } else {
            std::fprintf(stderr, "unknown arg %s\n", a);
            return 2;
        }
    }
    if (!spv_vec) {
        std::fprintf(stderr,
                     "usage: %s <decode-vector.spv> [--novec <scalar.spv>] "
                     "[--m M] [--shape KxN] [--tile WGMxWGN] [--group G] "
                     "[--iters N]\n",
                     argv[0]);
        return 2;
    }
    if ((K % group) != 0 || (group % 32) != 0) {
        die("K must be a multiple of group, group a multiple of 32");
    }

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
    if (nphys == 0)
        die("no Vulkan device");
    std::vector<VkPhysicalDevice> phys(nphys);
    vkEnumeratePhysicalDevices(inst, &nphys, phys.data());
    const char *want_gpu = std::getenv("DV_GPU");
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
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, exts.data());
    bool has_cm2 = false, has_cm = false, has_dv = false;
    for (auto &e : exts) {
        if (!std::strcmp(e.extensionName,
                         VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME))
            has_cm2 = true;
        if (!std::strcmp(e.extensionName,
                         VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
            has_cm = true;
        if (!std::strcmp(e.extensionName,
                         VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME))
            has_dv = true;
    }
    std::printf("extensions: KHR_coopmat=%d NV_coopmat2=%d "
                "NV_coopmat_decode_vector=%d\n",
                has_cm ? 1 : 0, has_cm2 ? 1 : 0, has_dv ? 1 : 0);
    if (!has_cm || !has_cm2 || !has_dv) {
        std::printf(
            "SKIP: VK_NV_cooperative_matrix_decode_vector needs "
            "VK_KHR_cooperative_matrix and VK_NV_cooperative_matrix2\n");
        std::fflush(stdout);
        return 0;
    }

    // ---- feature query ----
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{};
    cmf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2f{};
    cm2f.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV dvf{};
    dvf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm{};
    vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    VkPhysicalDevice8BitStorageFeatures s8{};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceFeatures core_features{};
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &cmf;
    cmf.pNext = &cm2f;
    cm2f.pNext = &dvf;
    dvf.pNext = &v12;
    v12.pNext = &vmm;
    vmm.pNext = &s8;
    s8.pNext = &s16;
    s16.pNext = &f16i8;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    core_features = f2.features;
    std::printf("cm2: tensorAddr=%u blockLoads=%u wgScope=%u | "
                "decodeVector=%u\n",
                cm2f.cooperativeMatrixTensorAddressing,
                cm2f.cooperativeMatrixBlockLoads,
                cm2f.cooperativeMatrixWorkgroupScope,
                dvf.cooperativeMatrixDecodeVector);
    std::printf("features: storage8=%u storage16=%u memModel=%u "
                "shaderInt64=%u bufferDeviceAddress=%u float16=%u\n",
                s8.storageBuffer8BitAccess, s16.storageBuffer16BitAccess,
                vmm.vulkanMemoryModel, core_features.shaderInt64,
                v12.bufferDeviceAddress, f16i8.shaderFloat16);
    if (!cm2f.cooperativeMatrixTensorAddressing ||
        !cm2f.cooperativeMatrixBlockLoads) {
        std::printf("SKIP: cm2 tensor addressing / block loads not reported\n");
        std::fflush(stdout);
        return 0;
    }
    if (!dvf.cooperativeMatrixDecodeVector) {
        std::printf("SKIP: cooperativeMatrixDecodeVector = false\n");
        std::fflush(stdout);
        return 0;
    }
    if (!v12.bufferDeviceAddress || !core_features.shaderInt64) {
        std::printf("SKIP: decode callbacks need bufferDeviceAddress + "
                    "shaderInt64\n");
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
    cm2f_en.cooperativeMatrixBlockLoads = cm2f.cooperativeMatrixBlockLoads;
    cm2f_en.cooperativeMatrixWorkgroupScope =
        cm2f.cooperativeMatrixWorkgroupScope;
    VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV dvf_en{};
    dvf_en.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV;
    dvf_en.cooperativeMatrixDecodeVector = VK_TRUE;
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm_en{};
    vmm_en.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    vmm_en.vulkanMemoryModel = VK_TRUE;
    vmm_en.vulkanMemoryModelDeviceScope = VK_FALSE;
    VkPhysicalDevice8BitStorageFeatures s8_en{};
    s8_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    s8_en.storageBuffer8BitAccess = s8.storageBuffer8BitAccess;
    VkPhysicalDevice16BitStorageFeatures s16_en{};
    s16_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16_en.storageBuffer16BitAccess = s16.storageBuffer16BitAccess;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8_en{};
    f16i8_en.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8_en.shaderFloat16 = f16i8.shaderFloat16;
    VkPhysicalDeviceVulkan12Features v12_en{};
    v12_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12_en.bufferDeviceAddress = VK_TRUE;
    v12_en.storageBuffer8BitAccess = s8.storageBuffer8BitAccess;
    VkPhysicalDeviceFeatures core_en{};
    core_en.shaderInt64 = VK_TRUE;
    core_en.shaderInt16 = VK_TRUE;

    const char *ext_names[] = {
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
        VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME,
        VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME};
    float prio = 1.0f;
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
    if (qfam == ~0u)
        die("no compute queue");
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = ext_names;
    dci.pEnabledFeatures = &core_en;
    dci.pNext = &cmf_en;
    cmf_en.pNext = &cm2f_en;
    cm2f_en.pNext = &dvf_en;
    dvf_en.pNext = &v12_en;
    v12_en.pNext = &f16i8_en;
    f16i8_en.pNext = &vmm_en;
    vmm_en.pNext = &s8_en;
    s8_en.pNext = &s16_en;
    VkDevice dev = VK_NULL_HANDLE;
    const VkResult dr = vkCreateDevice(pd, &dci, nullptr, &dev);
    if (dr != VK_SUCCESS) {
        std::printf("FAIL: vkCreateDevice %d (extension present but feature "
                    "rejected)\n",
                    static_cast<int>(dr));
        std::fflush(stdout);
        return 1;
    }
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0, &q);

    // ---- data ----
    const Payload pay = make_payload(N, K, group, seed);
    std::vector<uint16_t> a_h(static_cast<size_t>(M) * K);
    std::vector<float> a_f(static_cast<size_t>(M) * K);
    uint32_t st = seed ^ 0x9E3779B9u;
    auto lcg = [&]() {
        st = st * 1664525u + 1013904223u;
        return st;
    };
    // DV_PROBE_W=1: A becomes the identity's first M rows (A[r][k] = 1 for
    // k == r), so C[r][n] is exactly the decoded weight W[r][n]. That turns
    // "which tensor element did the driver decode for matrix (row, col)?"
    // into a readable dump instead of an algebra problem.
    const bool probe_w = std::getenv("DV_PROBE_W") != nullptr;
    if (probe_w) {
        std::fill(a_f.begin(), a_f.end(), 0.0f);
        for (int r = 0; r < M; r++) {
            a_f[static_cast<size_t>(r) * K + r] = 1.0f;
        }
    } else {
        for (auto &v : a_f) {
            const float mag =
                0.5f + 0.5f * static_cast<float>(lcg() & 0xFFFFu) / 65535.0f;
            v = (lcg() & 0x10000u) ? -mag : mag;
        }
    }
    for (size_t i = 0; i < a_f.size(); i++)
        a_h[i] = f32_to_f16(a_f[i]);
    for (size_t i = 0; i < a_f.size(); i++)
        a_f[i] = f16_to_f32(a_h[i]);

    const VkDeviceSize a_bytes = a_h.size() * 2;
    const VkDeviceSize w_bytes = pay.words.size() * 4;
    const VkDeviceSize s_bytes = pay.scale.size() * 4;
    // A decode dump kernel indexes C as [K][N] (it stores the weight matrix,
    // not the product), so the output buffer is sized for the larger of the
    // two; the product path only ever reads the first M rows.
    const size_t out_rows = std::max<size_t>(M, static_cast<size_t>(K));
    const VkDeviceSize o_bytes = ((out_rows * N + 1) / 2) * 4;

    Buffer A = make_buffer(pd, dev, a_bytes,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    int copies = 1;
    if (const char *cv = std::getenv("DV_COPIES"))
        copies = std::atoi(cv);
    if (copies < 1)
        copies = 1;
    if (copies > 16)
        copies = 16;
    std::vector<Buffer> Ws;
    for (int i = 0; i < copies; i++) {
        Ws.push_back(make_buffer(pd, dev, w_bytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        upload(pd, dev, q, qfam, Ws.back(), pay.words.data(), w_bytes);
    }
    Buffer S = make_buffer(pd, dev, s_bytes,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(pd, dev, q, qfam, S, pay.scale.data(), s_bytes);
    Buffer O = make_buffer(pd, dev, o_bytes,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(pd, dev, q, qfam, A, a_h.data(), a_bytes);
    // Zero the output buffer once. DV_COUNT kernels accumulate callback counts
    // into it with no cross-workgroup initialisation of their own, so a
    // leftover nonzero would read as a count. Zeroing here makes a counting
    // kernel safe to write without a "first workgroup clears it" race.
    {
        std::vector<uint8_t> zeros(static_cast<size_t>(o_bytes), 0);
        upload(pd, dev, q, qfam, O, zeros.data(), zeros.size());
    }

    // ---- pipeline ----
    VkDescriptorSetLayoutBinding binds[4]{};
    for (int i = 0; i < 4; i++) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 4;
    dsl.pBindings = binds;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &set_layout);
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size = sizeof(PC);
    VkPipelineLayoutCreateInfo plc{};
    plc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &set_layout;
    plc.pushConstantRangeCount = 1;
    plc.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &plc, nullptr, &layout);

    Pipeline vec = make_pipeline(dev, layout, load_spv(spv_vec));
    Pipeline scalar;
    if (spv_scalar) {
        scalar = make_pipeline(dev, layout, load_spv(spv_scalar));
    }
    Pipeline baseline;
    if (spv_baseline) {
        baseline = make_pipeline(dev, layout, load_spv(spv_baseline));
    }

    const int kMaxCopies = 16;
    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 4 * static_cast<uint32_t>(kMaxCopies);
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = static_cast<uint32_t>(kMaxCopies);
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dp);
    std::vector<VkDescriptorSet> dss(static_cast<size_t>(copies),
                                     VK_NULL_HANDLE);
    for (int ci = 0; ci < copies; ci++) {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &set_layout;
        vkAllocateDescriptorSets(dev, &dsai, &dss[ci]);
        VkDescriptorBufferInfo infos[4] = {{O.buf, 0, VK_WHOLE_SIZE},
                                           {A.buf, 0, VK_WHOLE_SIZE},
                                           {Ws[ci].buf, 0, VK_WHOLE_SIZE},
                                           {S.buf, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[4]{};
        for (int i = 0; i < 4; i++) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = dss[ci];
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);
    }

    // ---- record / time ----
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
    pc.group = group;
    const uint32_t gx = (static_cast<uint32_t>(N) + WGN - 1) / WGN;
    const uint32_t gy = (static_cast<uint32_t>(M) + WGM - 1) / WGM;
    std::printf("dispatch %ux%ux1 tile %dx%d  M=%d K=%d N=%d group=%d "
                "copies=%d\n",
                gx, gy, WGM, WGN, M, K, N, group, copies);

    auto time_chain = [&](VkPipeline pipe, const void *pc_ptr, uint32_t pc_size,
                          uint32_t gx_, uint32_t gy_) {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &cbbi);
        vkCmdResetQueryPool(cb, qpool, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size,
                           pc_ptr);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, 0);
        for (int i = 0; i < iters; i++) {
            vkCmdBindDescriptorSets(
                cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                &dss[static_cast<size_t>(i) % dss.size()], 0, nullptr);
            vkCmdDispatch(cb, gx_, gy_, 1);
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask =
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                 &mb, 0, nullptr, 0, nullptr);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, 1);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        for (int w = 0; w < 3; w++) {
            vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(q);
        }
        double ms = 1e30;
        for (int r = 0; r < 5; r++) {
            vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(q);
            uint64_t ts[2] = {0, 0};
            vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
            const double one =
                static_cast<double>(ts[1] - ts[0]) *
                static_cast<double>(props.limits.timestampPeriod) * 1e-6 /
                iters;
            ms = std::min(ms, one);
        }
        return ms;
    };

    const double ms_vec = time_chain(vec.pipe, &pc, sizeof(PC), gx, gy);
    const double gbs = static_cast<double>(w_bytes) / (ms_vec * 1e-3) / 1e9;
    std::printf("decode-vector kernel: %.1f us/dispatch  (%.1f GB/s weight)\n",
                ms_vec * 1e3, gbs);
    if (spv_scalar) {
        const double ms_s = time_chain(scalar.pipe, &pc, sizeof(PC), gx, gy);
        std::printf("scalar-decode kernel: %.1f us/dispatch  (%.1f GB/s)  "
                    "vector is %.2fx\n",
                    ms_s * 1e3,
                    static_cast<double>(w_bytes) / (ms_s * 1e-3) / 1e9,
                    ms_s / ms_vec);
    }
    if (spv_baseline) {
        // matmul_lowbit_coop at the shipped geometry: BM = BN = 64 (SG_M 2 x
        // SG_N 2 of 32-wide subgroups), so the grid is ceil(N/64) x
        // ceil(rows/64). act = 1 is the fp16 activation build.
        LowbitPC lpc{};
        lpc.rows = M;
        lpc.N = N;
        lpc.K = K;
        lpc.group = group;
        lpc.act = 1;
        lpc.swiglu = 0;
        const uint32_t bx = (static_cast<uint32_t>(N) + 63u) / 64u;
        const uint32_t by = (static_cast<uint32_t>(M) + 63u) / 64u;
        const double ms_b =
            time_chain(baseline.pipe, &lpc, sizeof(LowbitPC), bx, by);
        std::printf("lowbit_coop baseline: %.1f us/dispatch  (%.1f GB/s)  "
                    "decode is %.2fx slower\n",
                    ms_b * 1e3,
                    static_cast<double>(w_bytes) / (ms_b * 1e-3) / 1e9,
                    ms_b / ms_vec);
    }

    // ---- correctness (on the decode-vector output) ----
    // Re-run once so the readback is a full chain's result, not a timed tail.
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &cbbi);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vec.pipe);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(PC), &pc);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                1, &dss[0], 0, nullptr);
        vkCmdDispatch(cb, gx, gy, 1);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q);
    }

    std::vector<uint32_t> out(o_bytes / 4);
    readback(pd, dev, q, qfam, O, out.data(), o_bytes);

    // Callback counts (see the header's DV_COUNT). out[1] / out[2] are the
    // counters a vcount-style kernel accumulates; the product kernel leaves
    // them at whatever the output held, so this is only meaningful when the
    // SPIR-V is such a recorder.
    if (std::getenv("DV_COUNT")) {
        std::printf("decode callbacks: scalar=%u vector=%u\n", out[1], out[2]);
    }
    if (std::getenv("DV_TIME_ONLY")) {
        std::printf("timing only: reference skipped\n");
        std::fflush(stdout);
        _exit(0);
    }
    // Reference in fp32 from the same fp16 A and the same decoded weights.
    std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
    std::vector<float> wrow(N);
    double ref_max = 1e-30;
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++)
            wrow[n] = weight_at(pay, K, group, k, n);
        for (int r = 0; r < M; r++) {
            const double av = a_f[static_cast<size_t>(r) * K + k];
            if (av == 0.0)
                continue;
            double *o = &ref[static_cast<size_t>(r) * N];
            for (int n = 0; n < N; n++)
                o[n] += av * wrow[n];
        }
    }
    for (double v : ref)
        ref_max = std::max(ref_max, std::fabs(v));
    double err = 0.0;
    size_t wrong = 0;
    for (int r = 0; r < M; r++) {
        for (int n = 0; n < N; n++) {
            const size_t flat = static_cast<size_t>(r) * N + n;
            const uint32_t w = out[flat >> 1];
            const uint16_t h =
                static_cast<uint16_t>((flat & 1) ? (w >> 16) : (w & 0xFFFF));
            const double got = f16_to_f32(h);
            const double d =
                std::isfinite(got) ? std::fabs(got - ref[flat]) : 1e30;
            err = std::max(err, d);
            if (d > 2e-2 * ref_max)
                wrong++;
        }
    }
    std::printf("err=%.2e (rel) wrong=%zu/%zu\n",
                err / (ref_max > 0.0 ? ref_max : 1.0), wrong,
                static_cast<size_t>(M) * N);
    if (wrong > 0) {
        int fr = -1, fc = -1;
        for (int r = 0; r < M && fr < 0; r++) {
            for (int n = 0; n < N; n++) {
                const size_t flat = static_cast<size_t>(r) * N + n;
                const uint32_t w = out[flat >> 1];
                const uint16_t h = static_cast<uint16_t>(
                    (flat & 1) ? (w >> 16) : (w & 0xFFFF));
                if (std::fabs(f16_to_f32(h) - ref[flat]) > 2e-2 * ref_max) {
                    fr = r;
                    fc = n;
                    break;
                }
            }
        }
        std::printf(
            "first mismatch [%d,%d]: got %g ref %g\n", fr, fc,
            [&] {
                const size_t fl = static_cast<size_t>(fr) * N + fc;
                const uint32_t w = out[fl >> 1];
                return f16_to_f32(
                    static_cast<uint16_t>((fl & 1) ? (w >> 16) : (w & 0xFFFF)));
            }(),
            ref[static_cast<size_t>(fr) * N + fc]);
        for (int rr = 0; rr < 4 && fr + rr < M; rr++) {
            for (int cc = 0; cc < 4 && fc + cc < N; cc++) {
                const size_t fl = static_cast<size_t>(fr + rr) * N + fc + cc;
                const uint32_t w = out[fl >> 1];
                const uint16_t h =
                    static_cast<uint16_t>((fl & 1) ? (w >> 16) : (w & 0xFFFF));
                std::printf("  [%d,%d] got %.4f ref %.4f\n", fr + rr, fc + cc,
                            f16_to_f32(h), ref[fl]);
            }
        }
    }
    if (std::getenv("DV_FILL")) {
        // Identity-A mode: count non-zero C entries in the first M rows, i.e.
        // how many fragment elements the driver actually decoded/stored.
        size_t nz = 0, tot = 0;
        size_t per_row = 0;
        for (int n = 0; n < N; n++) {
            const size_t fl = static_cast<size_t>(0) * N + n;
            const uint32_t w = out[fl >> 1];
            const uint16_t h =
                static_cast<uint16_t>((fl & 1) ? (w >> 16) : (w & 0xFFFF));
            if (f16_to_f32(h) != 0.0f)
                per_row = static_cast<size_t>(n) + 1;
        }
        for (int r = 0; r < M; r++)
            for (int n = 0; n < N; n++) {
                const size_t fl = static_cast<size_t>(r) * N + n;
                const uint32_t w = out[fl >> 1];
                const uint16_t h =
                    static_cast<uint16_t>((fl & 1) ? (w >> 16) : (w & 0xFFFF));
                tot++;
                if (f16_to_f32(h) != 0.0f)
                    nz++;
            }
        std::printf("filled %zu/%zu (row0 high-water %zu; M=%d N=%d)\n", nz,
                    tot, per_row, M, N);
    }
    // DV_TRACE=1: the kernel is a coordinate recorder (coords.comp) and out[0]
    // is an atomic counter followed by (bc, cib, ptr) records.
    if (std::getenv("DV_TRACE")) {
        const uint32_t n = out[0];
        std::printf("coord records: %u\n", n);
        const uint32_t lim = std::min<uint32_t>(n, 40u);
        for (uint32_t i = 0; i < lim; i++) {
            const uint32_t *r = &out[1u + i * 4u];
            std::printf("  bc=(%u,%u) cib=(%u,%u) word0=%u wg=%u lane=%u\n",
                        r[0] & 0xFFFFu, r[0] >> 16, r[1] & 0xFFFFu, r[1] >> 16,
                        r[2], r[3] >> 16, r[3] & 0xFFFFu);
        }
    }
    if (probe_w) {
        // With identity-A, C[r][n] == W_decoded[r][n]. Print a window against
        // the payload's real weight at [r][n] and the payload's weight at a
        // few plausible mis-mappings, so the dump names the permutation.
        std::printf("weight dump (got / payload W[k=r][n]):\n");
        const int rows = std::min(M, 8);
        const int cols = std::min(N, 40);
        for (int r = 0; r < rows; r++) {
            std::printf("r=%3d got:", r);
            for (int n = 0; n < cols; n++) {
                const size_t flat = static_cast<size_t>(r) * N + n;
                const uint32_t w = out[flat >> 1];
                const uint16_t h = static_cast<uint16_t>(
                    (flat & 1) ? (w >> 16) : (w & 0xFFFF));
                std::printf(" %8.3f", f16_to_f32(h));
            }
            std::printf("\n       ref:");
            for (int n = 0; n < cols; n++)
                std::printf(" %8.3f", weight_at(pay, K, group, r, n));
            std::printf("\n");
        }
    }
    const int rc = (wrong == 0) ? 0 : 1;
    std::printf(rc == 0 ? "RESULT: all pass\n" : "RESULT: MISMATCH\n");
    std::fflush(stdout);
    std::fflush(stderr);
    _exit(rc);
}
