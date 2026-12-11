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

#if defined(__unix__) || defined(__APPLE__)
#define VKOP_HAVE_DLOPEN 1
#include <dlfcn.h>
#endif

#include VKOP_CUDA_GEMM_PTX_H
// The TMA variant (sm_90+ only). Its PTX is empty on an sm_89 target -- nvcc
// drops the whole guarded file -- so the entry-point lookup below fails and the
// TMA path simply stays off; nothing else needs to know the arch at compile
// time. The bridge asks the *device* instead: does it load a module with these
// entries.
#include VKOP_CUDA_TMA_PTX_H

namespace vkop {
namespace cuda {
namespace {

// Tile geometry, mirroring the #defines in gemm_f16_swz.cu. The host must
// agree with the kernel's grid or rows/tiles are silently skipped: same
// contract every tile route in the engine has.
constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kTileK = 32;
constexpr int kThreads = 4 * 32;  // WM(2) * WN(2) warps, 64x64 each
constexpr int kSmemBytes = 49152; // 16-bit: (128*32 + 32*128) * 3 * 2
// Byte weight: per stage A(8K) + B_raw(4K) + B_fp16(8K) = 20 KiB; the kernel's
// BSTAGES defaults to 2, so 40 KiB (which also fits a 48 KiB-class device).
constexpr int kSmemBytesByte = 40960;
// NVFP4: per stage A(8K) + B_raw(2K) + B_fp16(8K) = 18 KiB; NVSTAGES defaults
// to 2, so 36 KiB.
constexpr int kSmemBytesNvfp4 = 36864;

// The embedded PTX text (NUL-terminated by the generator).
const char *ptx_text() {
    return reinterpret_cast<const char *>(kGemmF16SwzPtx);
}
const char *tma_ptx_text() {
    return reinterpret_cast<const char *>(kGemmTmaPtx);
}
// True when the TMA blob actually carries code. An sm_89 target compiles the
// guarded source to nothing, so the PTX has no .entry -- the array still holds
// the nvcc comment/header lines, so test for the entry, not for emptiness.
bool tma_ptx_present() {
    const char *s = tma_ptx_text();
    return s && std::strstr(s, "vkop_gemm_tma_f16") != nullptr;
}

// Opt-in, and off by default: the identity-layout, single-stage TMA kernel is
// bit-exact but *slower* than the shipped cp.async pipeline (9 vs 19 TF/s at
// 4096^3 on Thor -- bank conflicts in the unswizzled shared tile and no
// overlap). It exists so the descriptor + launch path is exercisable end to
// end through this bridge; a swizzled, pipelined TMA kernel is the step that
// would make it a route. VKOP_CUDA_TMA=0/absent leaves the cp.async path
// byte-identical and never loads libcuda or JITs the TMA module.
bool tma_requested() {
    static const bool on = [] {
        const char *e = std::getenv("VKOP_CUDA_TMA");
        return e && e[0] != '0';
    }();
    return on;
}

// ---- TMA tensor-map encoding (host) ---------------------------------------
// The TMA kernel takes two 128-byte tensor descriptors instead of raw
// addresses, and building them needs cuTensorMapEncodeTiled from libcuda.so.1
// -- a runtime dependency the NVX cp.async path does not have. So libcuda is
// dlopen'd lazily, only on an explicit VKOP_CUDA_TMA request, and the route
// falls back to cp.async if anything is missing. cuda.h is not included here
// (the library must not depend on the CUDA toolkit); the descriptor is an
// opaque 128-byte, 128-aligned blob and the enums are their documented values.
struct CuTensorMap {
    alignas(128) unsigned char opaque[128];
};
using PFN_cuInit = int (*)(unsigned);
using PFN_cuDeviceGetCount = int (*)(int *);
using PFN_cuDeviceGet = int (*)(int *, int);
using PFN_cuDevicePrimaryCtxRetain = int (*)(void **, int);
using PFN_cuCtxSetCurrent = int (*)(void *);
using PFN_cuTensorMapEncodeTiled = int (*)(CuTensorMap *, int, unsigned, void *,
                                           const unsigned long long *,
                                           const unsigned long long *,
                                           const unsigned *, const unsigned *,
                                           int, int, int, int);

struct TmaShim {
    bool ok = false;
    PFN_cuCtxSetCurrent set_ctx = nullptr;
    PFN_cuTensorMapEncodeTiled encode = nullptr;
    void *ctx = nullptr;
};

TmaShim &tma_shim() {
    static TmaShim *sh = [] {
        auto *s = new TmaShim();
#ifdef VKOP_HAVE_DLOPEN
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!lib)
            lib = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
        if (!lib)
            return s;
        auto init = reinterpret_cast<PFN_cuInit>(dlsym(lib, "cuInit"));
        auto count = reinterpret_cast<PFN_cuDeviceGetCount>(
            dlsym(lib, "cuDeviceGetCount"));
        auto get = reinterpret_cast<PFN_cuDeviceGet>(dlsym(lib, "cuDeviceGet"));
        auto retain = reinterpret_cast<PFN_cuDevicePrimaryCtxRetain>(
            dlsym(lib, "cuDevicePrimaryCtxRetain"));
        s->set_ctx = reinterpret_cast<PFN_cuCtxSetCurrent>(
            dlsym(lib, "cuCtxSetCurrent"));
        s->encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled>(
            dlsym(lib, "cuTensorMapEncodeTiled"));
        if (!init || !count || !get || !retain || !s->set_ctx || !s->encode)
            return s;
        if (init(0) != 0)
            return s;
        // Exactly one CUDA device. With more than one there is no way to know
        // which backs this VkDevice, and a descriptor built against the wrong
        // device's address space is silently wrong -- decline instead.
        int n = 0;
        if (count(&n) != 0 || n != 1)
            return s;
        int dev = 0;
        if (get(&dev, 0) != 0)
            return s;
        if (retain(&s->ctx, dev) != 0 || !s->ctx)
            return s;
        s->ok = true;
#endif
        return s;
    }();
    return *sh;
}

// Encode A [M][K] and B [K][N] row-major maps for the kernel's 32x128 / 128x32
// box geometry. SWIZZLE_NONE: the kernel indexes the shared tile row-major
// (the layout it was validated against). Returns false -- leaving the caller on
// the cp.async path -- when libcuda is absent or the driver rejects the encode
// (e.g. an x86 discrete GPU, where a Vulkan BDA is not a CUDA pointer).
bool tma_encode(CuTensorMap *ta, CuTensorMap *tb, VkDeviceAddress a,
                VkDeviceAddress b, int M, int N, int K, GemmDType dt) {
    TmaShim &s = tma_shim();
    if (!s.ok || s.set_ctx(s.ctx) != 0)
        return false;
    // CU_TENSOR_MAP_DATA_TYPE_FLOAT16 = 6, BFLOAT16 = 9. The tiles are the same
    // bytes either way; the type only matters for OOB fill, which is off.
    const int type = dt == GemmDType::kBF16 ? 9 : 6;
    unsigned long long ga[2] = {(unsigned long long)K, (unsigned long long)M};
    unsigned long long sa[1] = {(unsigned long long)K * 2};
    unsigned ba[2] = {(unsigned)kTileK, (unsigned)kTileM};
    unsigned long long gb[2] = {(unsigned long long)N, (unsigned long long)K};
    unsigned long long sb[1] = {(unsigned long long)N * 2};
    unsigned bb[2] = {(unsigned)kTileN, (unsigned)kTileK};
    unsigned st[2] = {1, 1};
    // order: interleave=NONE(0), swizzle=NONE(0), L2 promotion=128B(2),
    // OOB fill=NONE(0).
    if (s.encode(ta, type, 2, (void *)a, ga, sa, ba, st, 0, 0, 2, 0) != 0)
        return false;
    return s.encode(tb, type, 2, (void *)b, gb, sb, bb, st, 0, 0, 2, 0) == 0;
}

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

    // GEMM entry functions, indexed by GemmDType (0..5), plus the two reduce
    // entries (f16/bf16 -- the byte and NVFP4 dtypes reuse the f16 reduce: it
    // only sums already-scaled fp32 partials). One array per driver API; a slot
    // is null if that function failed to create.
    enum { kNFn = 6 };
    VkCudaFunctionNV gemm_nv[kNFn] = {};
    VkCudaFunctionNV red_nv[2] = {};
    VkCuFunctionNVX gemm_nvx[kNFn] = {};
    VkCuFunctionNVX red_nvx[2] = {};

    // TMA entries (fp16, bf16), loaded from the second module only when the
    // request is explicit, this is the NVX (Tegra/Thor) path, and that module
    // carries code for this device. Kept separate from the tables above: the
    // TMA kernel takes tensor maps, not addresses, so nothing else dispatches
    // it. NVX-only -- see the NV branch's note on CUDA vs Vulkan address spaces.
    VkCuModuleNVX tma_mod_nvx = VK_NULL_HANDLE;
    VkCuFunctionNVX tma_nvx[2] = {};
    bool tma_ok = false;

    static int dtype_idx(GemmDType dt) { return static_cast<int>(dt); }
    static int red_idx(GemmDType dt) {
        return dt == GemmDType::kBF16 ? 1 : 0; // byte/nvfp4 sum via f16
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
    // TMA: fp16 at 0, bf16 at 1 (no byte/nvfp4 arms -- the TMA kernel stages
    // only dense 16-bit tiles). NVX-only by construction.
    const void *tma_handle(GemmDType dt) const {
        const int idx = dt == GemmDType::kBF16 ? 1 : 0;
        return reinterpret_cast<const void *>(tma_nvx[idx]);
    }
};

// One module/function pair per VkDevice. Never destroyed: static destruction
// would run after the VkDevice is gone (the Metal bridge's reasoning, and the
// same VkDevice-lifetime hazard).
std::unordered_map<VkDevice, std::unique_ptr<Module>> &cache() {
    static auto *all =
        new std::unordered_map<VkDevice, std::unique_ptr<Module>>();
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
    if (slot)
        return slot.get();
    slot = std::make_unique<Module>();
    Module &m = *slot;

    const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;

    if (const char *e = std::getenv("VKOP_CUDA"))
        if (e[0] == '0')
            return &m; // opt-out: stays !ok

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
        if (!CM || !CF || !m.launch_nvx)
            return &m;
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
            !make_fn("vkop_gemm_nvfp4_swz", &m.gemm_nvx[5]) ||
            !make_fn("vkop_gemm_f16_red", &m.red_nvx[0]) ||
            !make_fn("vkop_gemm_bf16_red", &m.red_nvx[1])) {
            for (auto &h : m.gemm_nvx)
                h = VK_NULL_HANDLE;
            for (auto &h : m.red_nvx)
                h = VK_NULL_HANDLE;
            return &m;
        }
        m.ok = true;
        // Second module: the TMA kernel. Only on an explicit request, only
        // when this build's TMA PTX carries entries (sm_90+ target), and only
        // for the two dense 16-bit dtypes. Any failure leaves tma_ok false and
        // the dp.async kernel serving every shape.
        if (tma_requested() && tma_ptx_present()) {
            VkCuModuleCreateInfoNVX tci{};
            tci.sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX;
            tci.pData = tma_ptx_text();
            tci.dataSize = std::strlen(tma_ptx_text()) + 1;
            VkResult tr = CM(vk, &tci, nullptr, &m.tma_mod_nvx);
            bool tok = tr == VK_SUCCESS;
            if (diag)
                fprintf(stderr, "[cuda] createModuleNVX(tma) res=%d (%zu B)\n",
                        (int)tr, std::strlen(tma_ptx_text()));
            if (tok) {
                const char *names[2] = {"vkop_gemm_tma_f16",
                                        "vkop_gemm_tma_bf16"};
                for (int i = 0; i < 2 && tok; i++) {
                    VkCuFunctionCreateInfoNVX fci{};
                    fci.sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX;
                    fci.module = m.tma_mod_nvx;
                    fci.pName = names[i];
                    tok = CF(vk, &fci, nullptr, &m.tma_nvx[i]) == VK_SUCCESS;
                }
            }
            m.tma_ok = tok;
            if (diag)
                fprintf(stderr, "[cuda] tma_ok=%d\n", (int)m.tma_ok);
        }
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
    if (!CM || !CF || !m.launch_nv)
        return &m;

    VkCudaModuleCreateInfoNV mci{};
    mci.sType = VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV;
    mci.pData = ptx_text();
    mci.dataSize = std::strlen(ptx_text()) + 1; // include the NUL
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
        !make_fn("vkop_gemm_nvfp4_swz", &m.gemm_nv[5]) ||
        !make_fn("vkop_gemm_f16_red", &m.red_nv[0]) ||
        !make_fn("vkop_gemm_bf16_red", &m.red_nv[1])) {
        for (auto &h : m.gemm_nv)
            h = VK_NULL_HANDLE;
        for (auto &h : m.red_nv)
            h = VK_NULL_HANDLE;
        return &m;
    }
    m.ok = true;
    // No TMA module on the NV (x86 discrete) path. A TMA descriptor is built
    // from a *CUDA* virtual address; on the UMA Tegra/NVX side a Vulkan BDA is
    // the same address space (validated), but on a discrete GPU the Vulkan VM
    // address is a separate space and an encode against it could silently
    // produce a wrong descriptor. The NV path keeps the cp.async kernel only.
    return &m;
}

} // namespace

bool supported(VulkanDevice *dev) {
    // VKOP_CUDA_DIAG=1: a decline is otherwise silent (try_cuda just returns
    // false and the shape/feature gates above make "which one" non-obvious).
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!dev || !dev->is_support_cuda_kernel_launch()) {
        if (diag)
            fprintf(stderr, "[cuda] unsupported: ext=%d\n",
                    dev ? (int)dev->is_support_cuda_kernel_launch() : -1);
        return false;
    }
    return module_for(dev)->ok;
}

bool gemm_f16_eligible(int M, int N, int K, int ks) {
    if (M <= 0 || N <= 0 || K <= 0)
        return false;
    if (M % kTileM || N % kTileN || K % kTileK)
        return false;
    if (ks < 1 || ks > 8)
        return false;
    if ((K / kTileK) % ks)
        return false;
    return true;
}

void gemm_f16(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd) {
    Module *m = module_for(dev);
    if (!m->ok)
        return;
    const int ktp = (g.K / kTileK) / g.ks; // K tiles per split

    // TMA route (opt-in, dense 16-bit, no split-K). The kernel takes the two
    // tensor maps instead of addresses, so only the 7-argument shape applies;
    // an encode failure (no libcuda, or a BDA that is not a CUDA pointer) drops
    // straight through to the cp.async path below with no state changed.
    if (m->tma_ok && g.ks == 1 &&
        (g.dtype == GemmDType::kF16 || g.dtype == GemmDType::kBF16)) {
        CuTensorMap ta, tb;
        if (tma_encode(&ta, &tb, g.a, g.b, g.M, g.N, g.K, g.dtype)) {
            uint64_t pc = g.c;
            int32_t pM = g.M, pN = g.N, pK = g.K, pKTP = ktp;
            const void *tparams[] = {&ta, &tb, &pc, &pM, &pN, &pK, &pKTP};
            Launch tl;
            tl.gx = (uint32_t)(g.N / kTileN);
            tl.gy = (uint32_t)(g.M / kTileM);
            tl.bx = kThreads;
            // sA[128][32] + sB[32][128] halves, then the 8-byte mbarrier.
            tl.smem = (kTileM * kTileK + kTileK * kTileN) * 2 + 16;
            tl.param_count = sizeof(tparams) / sizeof(tparams[0]);
            tl.params = tparams;
            m->launch(cmd, m->tma_handle(g.dtype), tl);
            return;
        }
    }

    // The launch's pParams is read at *record* time by the driver (it copies
    // the argument block), so these locals only need to live across the launch
    // calls below -- not until submit. That is why they can be stack
    // temporaries here.
    uint64_t pa = g.a, pb = g.b, pws = g.ws, pc = g.c, psc = g.scale;
    uint64_t pgs = g.gscale;
    int32_t pM = g.M, pN = g.N, pK = g.K, pKTP = ktp, pKS = g.ks;
    // L2 band width in N tiles (0 = plain row-major). Only helps when B does
    // not fit L2, so the caller decides; see GemmF16::l2swiz.
    int32_t pL2 = g.l2swiz;

    // Three operand shapes: the 16-bit dtypes have no scale (9 args); the byte
    // dtypes take a per-column fp32 scale (10); NVFP4 takes the e4m3 block
    // table plus the fp32 global factor (11) and stages B as packed nibbles,
    // hence its own smem size.
    const bool byte = g.dtype == GemmDType::kS8 ||
                      g.dtype == GemmDType::kE4M3 ||
                      g.dtype == GemmDType::kE5M2;
    const bool nvfp4 = g.dtype == GemmDType::kNvfp4;
    const void *params16[] = {&pa, &pb, &pws,  &pc,  &pM,
                              &pN, &pK, &pKTP, &pKS, &pL2};
    const void *params_byte[] = {&pa, &pb, &pws,  &pc,  &psc, &pM,
                                 &pN, &pK, &pKTP, &pKS, &pL2};
    const void *params_nvfp4[] = {&pa, &pb, &pws, &pc,   &psc, &pgs,
                                  &pM, &pN, &pK,  &pKTP, &pKS, &pL2};

    // Main kernel: grid (N/128, M/128, ks).
    Launch li;
    li.gx = (uint32_t)(g.N / kTileN);
    li.gy = (uint32_t)(g.M / kTileM);
    li.gz = (uint32_t)g.ks;
    li.bx = kThreads;
    li.smem = nvfp4 ? kSmemBytesNvfp4 : byte ? kSmemBytesByte : kSmemBytes;
    li.param_count = nvfp4 ? 12 : byte ? 11 : 10;
    li.params = nvfp4 ? params_nvfp4 : byte ? params_byte : params16;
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
        // thread. The reduce is a flat elementwise sum -- the swizzle lives in
        // the main kernel's tile mapping and does not reach here.
        const size_t mn = (size_t)g.M * (size_t)g.N;
        uint64_t pws2 = g.ws, pc2 = g.c;
        uint64_t pmn = mn;
        int32_t pKS2 = g.ks;
        // 4 args for every dtype: the bf16 reduce entry carries the same
        // signature as the fp16 one, so one rparams array serves both.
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
