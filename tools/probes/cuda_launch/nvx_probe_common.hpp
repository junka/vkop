// Shared harness for the VK_NV_cuda_kernel_launch correctness probes.
//
// byte_probe / dtype_probe / nib_probe / nvfp4_probe / gemm_bridge_probe used to
// each carry a private copy of this scaffolding: instance + NVIDIA device
// selection, the cudaKernelLaunch feature chain, module/function creation,
// device-local and host-visible buffer helpers, the upload and readback
// round-trips, and the fp16/fp8/bf16/nf4 host decoders. Pairwise that was 79%
// identical lines, and the copies had already drifted -- nvfp4_probe was
// launching a 13-parameter kernel with 12 parameters, which the driver turns
// into a fault inside libcuda rather than a diagnostic.
//
// What stays in each probe is what actually differs: argument parsing, operand
// generation, the reference computation, and the launch (grid, smem, the
// parameter list). Those are the parts a reader compares against the kernel
// signature in kernels/gemm_f16_swz.cu, so they do not move here.
//
// Header-only so the probes stay one self-contained .cpp each; build them with
// tools/probes/cuda_launch/build.sh.
#ifndef VKOP_PROBES_CUDA_LAUNCH_NVX_PROBE_COMMON_HPP_
#define VKOP_PROBES_CUDA_LAUNCH_NVX_PROBE_COMMON_HPP_

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

// VKC(): every Vulkan call in these probes either succeeds or ends the probe.
#define VKC(x)                                                                \
    do {                                                                      \
        VkResult r_ = (x);                                                    \
        if (r_) {                                                             \
            printf("FAIL %s=%d line %d\n", #x, (int)r_, __LINE__);            \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

namespace nvx {

// ---------------------------------------------------------------- bit casts --
// Deliberately hand-rolled and independent of cuda_fp16.h: the probes link only
// libvulkan, so the rounding rules here are the ones the KERNEL uses, and a
// mismatch shows up as a wrong answer instead of being papered over by a
// shared header's cast.

inline unsigned short f2h(float x) {
    unsigned u;
    memcpy(&u, &x, 4);
    unsigned sign = (u >> 16) & 0x8000;
    int e = (int)((u >> 23) & 0xff) - 127;
    unsigned m = u & 0x7fffff;
    if (e > 15) return (unsigned short)(sign | 0x7c00);
    if (e < -14) return (unsigned short)sign;
    return (unsigned short)(sign | ((unsigned)(e + 15) << 10) | (m >> 13));
}

inline float h2f(unsigned short h) {
    unsigned sign = (unsigned)(h & 0x8000) << 16;
    int e = (h >> 10) & 0x1f;
    unsigned m = h & 0x3ff;
    unsigned u;
    if (e == 0) {
        if (!m) {
            u = sign;
        } else {
            e = -14;
            while (!(m & 0x400)) { m <<= 1; e--; }
            m &= 0x3ff;
            u = sign | ((unsigned)(e + 127) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7f800000 | (m << 13);
    } else {
        u = sign | ((unsigned)(e - 15 + 127) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// bf16 = the top 16 bits of fp32, round-to-nearest-even -- the exact rule
// core::float_to_bf16 (core/DType.hpp) uses, so operands are rounded the same
// way the engine's converter rounds them.
inline unsigned short f2bf(float x) {
    unsigned u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return (unsigned short)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

inline float bf2f(unsigned short b) {
    unsigned u = (unsigned)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Host fp8 decoders, matching the kernel's __nv_fp8_* casts.
inline float e4m3_to_f(unsigned char b) {
    int s = (b >> 7) & 1, e = (b >> 3) & 0xf, m = b & 7;
    float v;
    if (e == 0) v = (float)m / 8.0f * std::pow(2.0f, -6.0f);   // subnormal
    else if (e == 15 && m == 7) return NAN;                    // NaN
    else v = (1.0f + (float)m / 8.0f) * std::pow(2.0f, (float)(e - 7));
    return s ? -v : v;
}

inline float e5m2_to_f(unsigned char b) {
    int s = (b >> 7) & 1, e = (b >> 2) & 0x1f, m = b & 3;
    float v;
    if (e == 0) v = (float)m / 4.0f * std::pow(2.0f, -14.0f);  // subnormal
    else if (e == 31) return m ? NAN : INFINITY;
    else v = (1.0f + (float)m / 4.0f) * std::pow(2.0f, (float)(e - 15));
    return s ? -v : v;
}

// NVFP4's E2M1 codebook and NF4's table. Both are indexed by the raw 4-bit
// code the kernel reads; -0.0f is kept distinct in E2M1 because the kernel
// selects on the bit pattern, not the value.
inline float e2m1_val(unsigned c) {
    static const float cb[16] = {0.f,  0.5f, 1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                 -0.0f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return cb[c & 15u];
}

inline float nf4_val(unsigned c) {
    static const float cb[16] = {
        -1.0f,      -0.6961928009986877f, -0.5250730514526367f,
        -0.39491748809814453f, -0.28444138169288635f, -0.18477343022823334f,
        -0.09105003625154495f, 0.0f,     0.07958029955625534f,
        0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f,  0.5626170039176941f,  0.7229568362236023f,
        1.0f};
    return cb[c & 15u];
}

// NIBBLE_FMT_*: the packed-nibble weight formats. The scale table differs, which
// is what the two probe flags select on.
enum NibbleFmt { kFmtNvfp4 = 0, kFmtInt4 = 1, kFmtUint4 = 2, kFmtNf4 = 3 };

// Decode one nibble for the given format.
inline float dec_code(int fmt, unsigned c) {
    switch (fmt) {
    case kFmtInt4:
        return (c & 8u) ? (float)((int)(c & 15u) - 16) : (float)(c & 15u);
    case kFmtUint4: return (float)(c & 15u);
    case kFmtNf4: return nf4_val(c);
    default: return e2m1_val(c);
    }
}

inline std::vector<char> slurp(const char *p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        printf("cannot open %s\n", p);
        exit(1);
    }
    std::vector<char> v((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    v.push_back(0);   // PTX/spirv blobs are text or size-carried; NUL is harmless
    return v;
}

// ------------------------------------------------------------ device setup --

// One VkInstance + the first NVIDIA physical device + a compute queue + the
// VK_NV_cuda_kernel_launch device, opened with BDA. Returns false (having
// printed why) when the extension is absent, so a probe can exit 3 as SKIP.
struct Device {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkPhysicalDeviceMemoryProperties mp{};

    bool open(const char *what) {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VKC(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t np = 0;
        vkEnumeratePhysicalDevices(inst, &np, nullptr);
        std::vector<VkPhysicalDevice> ph(np);
        vkEnumeratePhysicalDevices(inst, &np, ph.data());
        for (VkPhysicalDevice p : ph) {
            VkPhysicalDeviceProperties q;
            vkGetPhysicalDeviceProperties(p, &q);
            if (strstr(q.deviceName, "NVIDIA")) pd = p;
        }
        if (!pd) {
            printf("no NVIDIA device\n");
            return false;
        }

        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ep(ne);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ep.data());
        bool have_nv = false;
        for (auto &e : ep)
            if (!strcmp(e.extensionName, "VK_NV_cuda_kernel_launch")) have_nv = true;
        if (!have_nv) {
            printf("VK_NV_cuda_kernel_launch absent\n");
            return false;
        }

        uint32_t qfc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(qfc);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfp.data());
        qf = 0;
        for (uint32_t i = 0; i < qfc; i++)
            if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }

        float prio = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qf;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        // The feature bit must be in the chain: without it vkCreateCudaModuleNV
        // fails and the whole extension is unreachable.
        VkPhysicalDeviceCudaKernelLaunchFeaturesNV ckf{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
        ckf.cudaKernelLaunchFeatures = VK_TRUE;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        bda.bufferDeviceAddress = VK_TRUE;
        bda.pNext = &ckf;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &bda;
        const char *exts[] = {"VK_NV_cuda_kernel_launch"};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        VKC(vkCreateDevice(pd, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qf, 0, &queue);
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);

        VkPhysicalDeviceProperties pp;
        vkGetPhysicalDeviceProperties(pd, &pp);
        printf("device: %s  %s\n", pp.deviceName, what ? what : "");
        return true;
    }
};

// Device-local buffer with a device address (BDA) -- what the kernels take.
inline VkBuffer mk_device(Device &d, VkDeviceSize sz, VkDeviceMemory *om) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer b;
    VKC(vkCreateBuffer(d.dev, &bci, nullptr, &b));
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(d.dev, b, &r);
    uint32_t idx = 0;
    for (uint32_t i = 0; i < d.mp.memoryTypeCount; i++)
        if ((r.memoryTypeBits & (1u << i)) &&
            (d.mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            idx = i;
            break;
        }
    VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &af;
    mai.allocationSize = r.size;
    mai.memoryTypeIndex = idx;
    VkDeviceMemory m;
    VKC(vkAllocateMemory(d.dev, &mai, nullptr, &m));
    VKC(vkBindBufferMemory(d.dev, b, m, 0));
    *om = m;
    return b;
}

// Host-visible + coherent staging buffer, for uploads and readback.
inline VkBuffer mk_staging(Device &d, VkDeviceSize sz, VkDeviceMemory *om) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer b;
    VKC(vkCreateBuffer(d.dev, &bci, nullptr, &b));
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(d.dev, b, &r);
    uint32_t idx = 0;
    for (uint32_t i = 0; i < d.mp.memoryTypeCount; i++)
        if ((r.memoryTypeBits & (1u << i)) &&
            (d.mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (d.mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            idx = i;
            break;
        }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = r.size;
    mai.memoryTypeIndex = idx;
    VkDeviceMemory m;
    VKC(vkAllocateMemory(d.dev, &mai, nullptr, &m));
    VKC(vkBindBufferMemory(d.dev, b, m, 0));
    *om = m;
    return b;
}

inline VkDeviceAddress addr_of(Device &d, VkBuffer b) {
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bi.buffer = b;
    return vkGetBufferDeviceAddress(d.dev, &bi);
}

// Command-buffer plumbing shared by the upload/readback/launch round trips.
// One pool, one primary buffer: these probes run one dispatch and read it back,
// so a second buffer would only hide the ordering the probe is asserting.
struct Cmd {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    void init(Device &d) {
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex = d.qf;
        VKC(vkCreateCommandPool(d.dev, &cp, nullptr, &pool));
        VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cba.commandPool = pool;
        cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cba.commandBufferCount = 1;
        VKC(vkAllocateCommandBuffers(d.dev, &cba, &cb));
    }
    void begin() {
        VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &b));
    }
    void submit_and_wait(Device &d) {
        VKC(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE));
        VKC(vkQueueWaitIdle(d.queue));
    }
    // staging -> device
    void upload(Device &d, VkBuffer staging, VkBuffer dst, VkDeviceSize bytes) {
        begin();
        VkBufferCopy c{};
        c.size = bytes;
        vkCmdCopyBuffer(cb, staging, dst, 1, &c);
        submit_and_wait(d);
    }
    // device -> staging
    void download(Device &d, VkBuffer src, VkBuffer staging, VkDeviceSize bytes) {
        begin();
        VkBufferCopy c{};
        c.size = bytes;
        vkCmdCopyBuffer(cb, src, staging, 1, &c);
        submit_and_wait(d);
    }
};

// Module + function creation. A failing function lookup is fatal: the probe
// was built against a kernel name that is not in the PTX, which is a build
// mismatch, not a device limitation.
struct Module {
    VkCudaModuleNV mod = VK_NULL_HANDLE;

    bool create(Device &d, const std::vector<char> &ptx) {
        auto CM = (PFN_vkCreateCudaModuleNV)vkGetDeviceProcAddr(d.dev,
                                                               "vkCreateCudaModuleNV");
        VkCudaModuleCreateInfoNV mci{VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV};
        mci.dataSize = ptx.size();
        mci.pData = ptx.data();
        VkResult r = CM(d.dev, &mci, nullptr, &mod);
        printf("module -> %d\n", (int)r);
        return r == VK_SUCCESS;
    }
    VkCudaFunctionNV fn(Device &d, const char *name) {
        auto CF = (PFN_vkCreateCudaFunctionNV)vkGetDeviceProcAddr(d.dev,
                                                                 "vkCreateCudaFunctionNV");
        VkCudaFunctionCreateInfoNV fci{VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV};
        fci.module = mod;
        fci.pName = name;
        VkCudaFunctionNV f = VK_NULL_HANDLE;
        VkResult r = CF(d.dev, &fci, nullptr, &f);
        printf("function %s -> %d\n", name, (int)r);
        if (r) exit(1);
        return f;
    }
};

// Random operand in [-0.25, 0.25): small enough that a K-sum cannot overflow
// fp16 on the reference side, spread enough that a column mis-map is visible.
inline float rnd_small(std::mt19937 &rng) {
    return (float)((int)(rng() % 2001) - 1000) / 4000.f;
}

// ------------------------------------------------------------------ launches --
// The GEMM arms of the shipped kernel all take the same 128x128 tile, so the
// grid is the same for every one of them; only the parameter list differs.
// Encode the parameter list once, by pointer, and let each probe build its own.
struct GemmLaunch {
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block;
    uint32_t smem;
    uint32_t nparams;
    const void **params;

    VkCudaLaunchInfoNV info(VkCudaFunctionNV f) const {
        VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
        li.function = f;
        li.gridDimX = grid_x;
        li.gridDimY = grid_y;
        li.gridDimZ = grid_z;
        li.blockDimX = block;
        li.blockDimY = 1;
        li.blockDimZ = 1;
        li.sharedMemBytes = smem;
        li.paramCount = nparams;
        li.pParams = params;
        return li;
    }
};

// Return this value from main() to mean SKIP: the extension the probe needs is
// absent, which is a capability fact, not a failure.
constexpr int kSkip = 3;

// Single-launch split-K: when KS > 1 the kernel serializes the splits of one
// output tile on a per-tile uint32 counter in Ws (wait for z-1, read-add the
// fp16 tile, store, release; the last split resets it to 0). `ws_tiles` is the
// tile count (N/128 * ceil(M/128)); the counter buffer must be zeroed ONCE
// before the first launch (zero_counters), not per launch.
struct SplitK {
    Cmd *cmd;
    VkCudaLaunchInfoNV li;
    bool on;

    void record(PFN_vkCmdCudaLaunchKernelNV CK) {
        CK(cmd->cb, &li);
    }
};

// Zero a counter buffer with vkCmdFillBuffer on the probe's command buffer
// (call between begin() and submit_and_wait, before the GEMM launch).
inline void zero_counters(Cmd *cmd, VkBuffer ws, VkDeviceSize bytes) {
    vkCmdFillBuffer(cmd->cb, ws, 0, bytes, 0u);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd->cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
}

// Bytes a split-K counter workspace needs for an M x N output: one uint32 per
// 128x128 tile. This is the DENSE 16-bit arm's layout (fp16 read-add).
inline VkDeviceSize counter_bytes(int M, int N) {
    return (VkDeviceSize)((N / 128) * ((M + 127) / 128)) * sizeof(uint32_t);
}

// Workspace for the QUANTIZED arms (byte weight, nibble / NVFP4, int8xint8):
// the same counter prefix followed by one fp32 [M][N] accumulation plane (see
// splitk_plane_accumulate in gemm_f16_swz.cu). Zero the whole workspace once
// (zero_counters(cmd, bW, bytesW)): any later launch that reuses the buffer has
// its counters inside the zeroed prefix; split 0 overwrites the plane anyway.
inline VkDeviceSize plane_ws_bytes(int M, int N) {
    return counter_bytes(M, N) + (VkDeviceSize)M * N * sizeof(float);
}

} // namespace nvx

#endif // VKOP_PROBES_CUDA_LAUNCH_NVX_PROBE_COMMON_HPP_
