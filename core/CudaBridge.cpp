// Copyright 2026 @junka
// VK_NV_cuda_kernel_launch GEMM bridge for MatMul. See core/CudaBridge.hpp.
//
// The PTX is embedded at build time (VKOP_CUDA_GEMM_PTX_H) from the nvcc
// output of tools/probes/cuda_launch/kernels/gemm_f16_swz.cu. If a translation
// unit is built without that define (or without nvcc), everything here
// compiles to the header's stubs.
#include "core/CudaBridge.hpp"

#if defined(VKOP_CUDA_BRIDGE)

#include "vulkan/VulkanDevice.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include VKOP_CUDA_GEMM_PTX_H

namespace vkop {
namespace cuda {
namespace {

// Tile geometry, mirroring the #defines in gemm_f16_swz.cu. The host must
// agree with the kernel's grid or rows/tiles are silently skipped: same
// contract every tile route in the engine has.
constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kTileK = 32;
constexpr int kThreads = 4 * 32;          // WM(2) * WN(2) warps, 64x64 each
constexpr int kSmemBytes = 49152;         // 16-bit: (128*32 + 32*128) * 3 * 2
// Byte weight: per stage A(8K) + B_raw(4K) + B_fp16(8K) = 20 KiB; the kernel's
// BSTAGES defaults to 2, so 40 KiB (which also fits a 48 KiB-class device).
constexpr int kSmemBytesByte = 40960;

// The embedded PTX text (NUL-terminated by the generator).
const char *ptx_text() { return reinterpret_cast<const char *>(kGemmF16SwzPtx); }

// Two driver APIs can load and launch a CUDA module from a Vulkan command
// buffer:
//   * VK_NV_cuda_kernel_launch (Ada and later x86 parts): vkCreateCudaModuleNV
//     / vkCreateCudaFunctionNV / vkCmdCudaLaunchKernelNV, plus a feature bit.
//   * VK_NVX_binary_import (Tegra/Thor; also present on Ada): the NVX
//     spellings vkCreateCuModuleNVX / vkCreateCuFunctionNVX /
//     vkCmdCuLaunchKernelNVX, no feature bit, structures otherwise identical.
// VulkanDevice decides which one is usable; this file resolves that API's
// entry points. The launch infos differ only in type, and VkCuLaunchInfoNVX
// carries two trailing fields (extraCount/pExtras) that stay zero -- so one
// `Launch` feeds either path.
struct Launch {
    uint32_t gx = 1, gy = 1, gz = 1;
    uint32_t bx = 1, by = 1, bz = 1;
    uint32_t smem = 0;
    size_t param_count = 0;
    const void *const *params = nullptr;
};

struct Module {
    bool nvx = false;
    VkCudaModuleNV mod = VK_NULL_HANDLE;
    VkCuModuleNVX mod_x = VK_NULL_HANDLE;
    PFN_vkCmdCudaLaunchKernelNV launch_nv = nullptr;
    PFN_vkCmdCuLaunchKernelNVX launch_nvx = nullptr;
    bool ok = false;

    // GEMM entry functions, indexed by GemmDType (0..4), plus the two reduce
    // entries (f16/bf16 -- the byte dtypes reuse the f16 reduce: it only sums
    // already-scaled fp32 partials). One array per driver API; a slot is null
    // if that function failed to create.
    enum { kNFn = 5 };
    VkCudaFunctionNV gemm_nv[kNFn] = {};
    VkCudaFunctionNV red_nv[2] = {};
    VkCuFunctionNVX gemm_nvx[kNFn] = {};
    VkCuFunctionNVX red_nvx[2] = {};

    static int dtype_idx(GemmDType dt) { return static_cast<int>(dt); }
    static int red_idx(GemmDType dt) {
        return dt == GemmDType::kBF16 ? 1 : 0;  // byte dtypes sum via f16
    }

    // One entry for both paths: the function handle is that API's own opaque
    // handle, carried through as void*.
    void launch(VkCommandBuffer cmd, const void *fn, const Launch &l) const {
        if (nvx) {
            VkCuLaunchInfoNVX li{};
            li.sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX;
            li.function =
                reinterpret_cast<VkCuFunctionNVX>(const_cast<void *>(fn));
            li.gridDimX = l.gx;
            li.gridDimY = l.gy;
            li.gridDimZ = l.gz;
            li.blockDimX = l.bx;
            li.blockDimY = l.by;
            li.blockDimZ = l.bz;
            li.sharedMemBytes = l.smem;
            li.paramCount = l.param_count;
            li.pParams = l.params;
            launch_nvx(cmd, &li);
            return;
        }
        VkCudaLaunchInfoNV li{};
        li.sType = VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV;
        li.function =
            reinterpret_cast<VkCudaFunctionNV>(const_cast<void *>(fn));
        li.gridDimX = l.gx;
        li.gridDimY = l.gy;
        li.gridDimZ = l.gz;
        li.blockDimX = l.bx;
        li.blockDimY = l.by;
        li.blockDimZ = l.bz;
        li.sharedMemBytes = l.smem;
        li.paramCount = l.param_count;
        li.pParams = l.params;
        launch_nv(cmd, &li);
    }
    const void *gemm_handle(GemmDType dt) const {
        return nvx ? reinterpret_cast<const void *>(gemm_nvx[dtype_idx(dt)])
                   : reinterpret_cast<const void *>(gemm_nv[dtype_idx(dt)]);
    }
    const void *red_handle(GemmDType dt) const {
        return nvx ? reinterpret_cast<const void *>(red_nvx[red_idx(dt)])
                   : reinterpret_cast<const void *>(red_nv[red_idx(dt)]);
    }
};

// One module/function pair per VkDevice. Never destroyed: static destruction
// would run after the VkDevice is gone (the Metal bridge's reasoning, and the
// same VkDevice-lifetime hazard).
std::unordered_map<VkDevice, std::unique_ptr<Module>> &cache() {
    static auto *all = new std::unordered_map<VkDevice, std::unique_ptr<Module>>();
    return *all;
}
std::mutex &cache_mu() {
    static auto *m = new std::mutex();
    return *m;
}

Module *module_for(VulkanDevice *dev) {
    VkDevice vk = dev->getLogicalDevice();
    std::lock_guard<std::mutex> lk(cache_mu());
    auto &slot = cache()[vk];
    if (slot) return slot.get();
    slot = std::make_unique<Module>();
    Module &m = *slot;

    const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;

    if (const char *e = std::getenv("VKOP_CUDA"))
        if (e[0] == '0') return &m;  // opt-out: stays !ok

    // The device chose the API (VulkanDevice::cuda_launch_uses_nvx): NV on
    // Ada-class x86 parts, NVX on Tegra/Thor, which exposes only the older
    // extension. Both driver paths take the same PTX and do the same work.
    m.nvx = dev->cuda_launch_uses_nvx();
    if (m.nvx) {
        auto CM = reinterpret_cast<PFN_vkCreateCuModuleNVX>(
            vkGetDeviceProcAddr(vk, "vkCreateCuModuleNVX"));
        auto CF = reinterpret_cast<PFN_vkCreateCuFunctionNVX>(
            vkGetDeviceProcAddr(vk, "vkCreateCuFunctionNVX"));
        m.launch_nvx = reinterpret_cast<PFN_vkCmdCuLaunchKernelNVX>(
            vkGetDeviceProcAddr(vk, "vkCmdCuLaunchKernelNVX"));
        if (diag)
            fprintf(stderr, "[cuda] nvx procs CM=%p CF=%p launch=%p\n",
                    (void *)CM, (void *)CF, (void *)m.launch_nvx);
        if (!CM || !CF || !m.launch_nvx) return &m;
        VkCuModuleCreateInfoNVX mci{};
        mci.sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX;
        mci.pData = ptx_text();
        mci.dataSize = std::strlen(ptx_text()) + 1;
        VkResult mr = CM(vk, &mci, nullptr, &m.mod_x);
        if (diag)
            fprintf(stderr, "[cuda] createModuleNVX res=%d (%zu B PTX)\n",
                    (int)mr, std::strlen(ptx_text()));
        if (mr != VK_SUCCESS) {
            m.mod_x = VK_NULL_HANDLE;
            return &m;
        }
        auto make_fn = [&](const char *name, VkCuFunctionNVX *out) {
            VkCuFunctionCreateInfoNVX fci{};
            fci.sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX;
            fci.module = m.mod_x;
            fci.pName = name;
            VkResult r = CF(vk, &fci, nullptr, out);
            if (diag && r != VK_SUCCESS)
                fprintf(stderr, "[cuda] functionNVX %s failed res=%d\n", name,
                        (int)r);
            return r == VK_SUCCESS;
        };
        if (!make_fn("vkop_gemm_f16_swz", &m.gemm_nvx[0]) ||
            !make_fn("vkop_gemm_bf16_swz", &m.gemm_nvx[1]) ||
            !make_fn("vkop_gemm_s8_swz", &m.gemm_nvx[2]) ||
            !make_fn("vkop_gemm_e4m3_swz", &m.gemm_nvx[3]) ||
            !make_fn("vkop_gemm_e5m2_swz", &m.gemm_nvx[4]) ||
            !make_fn("vkop_gemm_f16_red", &m.red_nvx[0]) ||
            !make_fn("vkop_gemm_bf16_red", &m.red_nvx[1])) {
            for (auto &h : m.gemm_nvx) h = VK_NULL_HANDLE;
            for (auto &h : m.red_nvx) h = VK_NULL_HANDLE;
            return &m;
        }
        m.ok = true;
        return &m;
    }

    auto CM = reinterpret_cast<PFN_vkCreateCudaModuleNV>(
        vkGetDeviceProcAddr(vk, "vkCreateCudaModuleNV"));
    auto CF = reinterpret_cast<PFN_vkCreateCudaFunctionNV>(
        vkGetDeviceProcAddr(vk, "vkCreateCudaFunctionNV"));
    m.launch_nv = reinterpret_cast<PFN_vkCmdCudaLaunchKernelNV>(
        vkGetDeviceProcAddr(vk, "vkCmdCudaLaunchKernelNV"));
    if (diag)
        fprintf(stderr, "[cuda] nv procs CM=%p CF=%p launch=%p\n", (void *)CM,
                (void *)CF, (void *)m.launch_nv);
    if (!CM || !CF || !m.launch_nv) return &m;

    VkCudaModuleCreateInfoNV mci{};
    mci.sType = VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV;
    mci.pData = ptx_text();
    mci.dataSize = std::strlen(ptx_text()) + 1;  // include the NUL
    VkResult mr = CM(vk, &mci, nullptr, &m.mod);
    if (diag)
        fprintf(stderr, "[cuda] createModule res=%d (%zu B PTX)\n", (int)mr,
                std::strlen(ptx_text()));
    if (mr != VK_SUCCESS) {
        m.mod = VK_NULL_HANDLE;
        return &m;
    }
    auto make_fn = [&](const char *name, VkCudaFunctionNV *out) {
        VkCudaFunctionCreateInfoNV fci{};
        fci.sType = VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV;
        fci.module = m.mod;
        fci.pName = name;
        VkResult r = CF(vk, &fci, nullptr, out);
        if (diag && r != VK_SUCCESS)
            fprintf(stderr, "[cuda] function %s failed res=%d\n", name, (int)r);
        return r == VK_SUCCESS;
    };
    if (!make_fn("vkop_gemm_f16_swz", &m.gemm_nv[0]) ||
        !make_fn("vkop_gemm_bf16_swz", &m.gemm_nv[1]) ||
        !make_fn("vkop_gemm_s8_swz", &m.gemm_nv[2]) ||
        !make_fn("vkop_gemm_e4m3_swz", &m.gemm_nv[3]) ||
        !make_fn("vkop_gemm_e5m2_swz", &m.gemm_nv[4]) ||
        !make_fn("vkop_gemm_f16_red", &m.red_nv[0]) ||
        !make_fn("vkop_gemm_bf16_red", &m.red_nv[1])) {
        for (auto &h : m.gemm_nv) h = VK_NULL_HANDLE;
        for (auto &h : m.red_nv) h = VK_NULL_HANDLE;
        return &m;
    }
    m.ok = true;
    return &m;
}

} // namespace

bool supported(VulkanDevice *dev) {
    // VKOP_CUDA_DIAG=1: a decline is otherwise silent (try_cuda just returns
    // false and the shape/feature gates above make "which one" non-obvious).
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!dev || !dev->is_support_cuda_kernel_launch()) {
        if (diag) fprintf(stderr, "[cuda] unsupported: ext=%d\n",
                          dev ? (int)dev->is_support_cuda_kernel_launch() : -1);
        return false;
    }
    return module_for(dev)->ok;
}

bool gemm_f16_eligible(int M, int N, int K, int ks) {
    if (M <= 0 || N <= 0 || K <= 0) return false;
    if (M % kTileM || N % kTileN || K % kTileK) return false;
    if (ks < 1 || ks > 8) return false;
    if ((K / kTileK) % ks) return false;
    return true;
}

void gemm_f16(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd) {
    Module *m = module_for(dev);
    if (!m->ok) return;
    const int ktp = (g.K / kTileK) / g.ks;  // K tiles per split

    // The launch's pParams is read at *record* time by the driver (it copies
    // the argument block), so these locals only need to live across the launch
    // calls below -- not until submit. That is why they can be stack
    // temporaries here.
    uint64_t pa = g.a, pb = g.b, pws = g.ws, pc = g.c, psc = g.scale;
    int32_t pM = g.M, pN = g.N, pK = g.K, pKTP = ktp, pKS = g.ks;

    // The byte dtypes take a 10th argument (the per-column dequant scale) and
    // stage B as raw bytes + a dequantized fp16 tile, hence a different smem
    // size. The 16-bit dtypes have no scale.
    const bool byte = g.dtype == GemmDType::kS8 || g.dtype == GemmDType::kE4M3 ||
                      g.dtype == GemmDType::kE5M2;
    const void *params16[] = {&pa, &pb, &pws, &pc, &pM, &pN, &pK, &pKTP, &pKS};
    const void *params_byte[] = {&pa, &pb,     &pws,     &pc,     &psc,
                                 &pM, &pN,     &pK,      &pKTP,   &pKS};

    // Main kernel: grid (N/128, M/128, ks).
    Launch li;
    li.gx = (uint32_t)(g.N / kTileN);
    li.gy = (uint32_t)(g.M / kTileM);
    li.gz = (uint32_t)g.ks;
    li.bx = kThreads;
    li.smem = byte ? kSmemBytesByte : kSmemBytes;
    li.param_count = byte ? 10 : 9;
    li.params = byte ? params_byte : params16;
    m->launch(cmd, m->gemm_handle(g.dtype), li);

    if (g.ks > 1) {
        // The reduce reads the main kernel's fp32 partials: order them. The
        // launch inside a Vulkan command buffer is just another dispatch to the
        // barrier system, but CudaBridge has only the raw handle, so this is a
        // plain full barrier (the op brackets the pair with its own barrier for
        // the graph, this one is the intra-pair dependency).
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        // Reduction: sum the ks fp32 partials into fp16 C. One element per
        // thread.
        const size_t mn = (size_t)g.M * (size_t)g.N;
        uint64_t pws2 = g.ws, pc2 = g.c;
        uint64_t pmn = mn;
        int32_t pKS2 = g.ks;
        const void *rparams[] = {&pws2, &pc2, &pmn, &pKS2};
        constexpr int kRedThreads = 256;
        Launch ri;
        ri.gx = (uint32_t)((mn + kRedThreads - 1) / kRedThreads);
        ri.bx = kRedThreads;
        ri.smem = 0;
        ri.param_count = sizeof(rparams) / sizeof(rparams[0]);
        ri.params = rparams;
        m->launch(cmd, m->red_handle(g.dtype), ri);
    }
}

} // namespace cuda
} // namespace vkop

#endif // VKOP_CUDA_BRIDGE
