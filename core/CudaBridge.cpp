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
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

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
// int8 x int8: per stage A plane (128*32) + B plane (128*32) = 8 KiB; 3 stages
// = 24 KiB, so this arm runs 2 CTAs/SM on a 48 KiB-class device.
constexpr int kSmemBytesS8x8 = 24576;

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
    //
    // tb_nv/tb_nvx are the [N][K] B siblings of the two dense 16-bit entries
    // (slot 0 fp16, 1 bf16), kept out of gemm_nv so dtype_idx stays the
    // enum's index. An older embedded PTX has no such entry and leaves them
    // null -- the caller then declines a transB node.
    // s8x8_nv/s8x8_nvx are the int8 x int8 entry, also optional for the same
    // reason (a build from before that kernel leaves them null).
    enum { kNFn = 9, kNQ = 7 };
    VkCudaFunctionNV gemm_nv[kNFn] = {};
    // The same seven quantized entries built for a bf16 activation (kS8,
    // kE4M3, kE5M2, kNvfp4, kInt4, kUint4, kNf4 -> bf16_arm_idx). Optional:
    // a blob from before the bf16 quantized arms leaves them null, and the
    // caller then keeps the route it has.
    VkCudaFunctionNV qbf_nv[kNQ] = {};
    VkCudaFunctionNV tb_nv[2] = {};
    VkCudaFunctionNV s8x8_nv = VK_NULL_HANDLE;
    VkCudaFunctionNV red_nv[2] = {};
    VkCuFunctionNVX gemm_nvx[kNFn] = {};
    VkCuFunctionNVX qbf_nvx[kNQ] = {};
    VkCuFunctionNVX tb_nvx[2] = {};
    VkCuFunctionNVX s8x8_nvx = VK_NULL_HANDLE;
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
    // bf16 quantized-arm slot for a quantized dtype, or -1 if this dtype has no
    // bf16 entry. The seven quantized dtypes pack into 0..6; the dense 16-bit
    // pair (whose bf16 form is the dtype itself) and kS8xS8 have none.
    static int qbf_idx(GemmDType dt) {
        switch (dt) {
        case GemmDType::kS8: return 0;
        case GemmDType::kE4M3: return 1;
        case GemmDType::kE5M2: return 2;
        case GemmDType::kNvfp4: return 3;
        case GemmDType::kInt4: return 4;
        case GemmDType::kUint4: return 5;
        case GemmDType::kNf4: return 6;
        default: return -1;
        }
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
    // The gemm entry for this dtype and B layout. Only the dense 16-bit dtypes
    // have a trans_b sibling; the caller's gate is what keeps the byte / nibble
    // families on trans_b == false. `act_bf16` selects the quantized arms'
    // bf16 build (null if this blob has none -- the caller then declines).
    const void *gemm_handle(GemmDType dt, bool trans_b,
                            bool act_bf16 = false) const {
        if (dt == GemmDType::kS8xS8)
            return nvx ? reinterpret_cast<const void *>(s8x8_nvx)
                       : reinterpret_cast<const void *>(s8x8_nv);
        if (act_bf16) {
            const int q = qbf_idx(dt);
            if (q < 0) return nullptr;
            return nvx ? reinterpret_cast<const void *>(qbf_nvx[q])
                       : reinterpret_cast<const void *>(qbf_nv[q]);
        }
        if (trans_b) {
            const int i = dt == GemmDType::kBF16 ? 1 : 0;
            return nvx ? reinterpret_cast<const void *>(tb_nvx[i])
                       : reinterpret_cast<const void *>(tb_nv[i]);
        }
        return nvx ? reinterpret_cast<const void *>(gemm_nvx[dtype_idx(dt)])
                   : reinterpret_cast<const void *>(gemm_nv[dtype_idx(dt)]);
    }
    // The reduce writes the output in the same element type as the main
    // kernel: bf16 for the dense bf16 dtype and for the quantized arms' bf16
    // build, fp16 otherwise. Picking f16 for a bf16 output would store the
    // wrong bit pattern into an identically-sized buffer -- a silent wrong
    // answer, not a crash -- so this must follow act_bf16.
    const void *red_handle(GemmDType dt, bool act_bf16 = false) const {
        const int i = (dt == GemmDType::kBF16 || act_bf16) ? 1 : 0;
        return nvx ? reinterpret_cast<const void *>(red_nvx[i])
                   : reinterpret_cast<const void *>(red_nv[i]);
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
        // `optional` marks the [N][K] B siblings: an older embedded PTX does
        // not carry them, and that is not a create failure worth printing.
        auto make_fn = [&](const char *name, VkCuFunctionNVX *out,
                           bool optional = false) {
            VkCuFunctionCreateInfoNVX fci{};
            fci.sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX;
            fci.module = m.mod_x;
            fci.pName = name;
            VkResult r = CF(vk, &fci, nullptr, out);
            if (diag && r != VK_SUCCESS && !optional)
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
            !make_fn("vkop_gemm_int4_swz", &m.gemm_nvx[6]) ||
            !make_fn("vkop_gemm_uint4_swz", &m.gemm_nvx[7]) ||
            !make_fn("vkop_gemm_nf4_swz", &m.gemm_nvx[8]) ||
            !make_fn("vkop_gemm_f16_red", &m.red_nvx[0]) ||
            !make_fn("vkop_gemm_bf16_red", &m.red_nvx[1])) {
            for (auto &h : m.gemm_nvx)
                h = VK_NULL_HANDLE;
            for (auto &h : m.red_nvx)
                h = VK_NULL_HANDLE;
            return &m;
        }
        // [N][K] B siblings: present in every PTX built from the transB-aware
        // source, absent from an older embedded blob. Optional -- a missing
        // entry just means a transB node keeps the route it has today.
        if (!make_fn("vkop_gemm_f16_tb_swz", &m.tb_nvx[0], true))
            m.tb_nvx[0] = VK_NULL_HANDLE;
        if (!make_fn("vkop_gemm_bf16_tb_swz", &m.tb_nvx[1], true))
            m.tb_nvx[1] = VK_NULL_HANDLE;
        if (!make_fn("vkop_gemm_s8x8_swz", &m.s8x8_nvx, true))
            m.s8x8_nvx = VK_NULL_HANDLE;
        // bf16 quantized arms -- optional, like the transB siblings: a blob
        // from before them leaves the slot null and such a node declines.
        {
            static const char *kQbf[] = {
                "vkop_gemm_s8_bf16_swz",   "vkop_gemm_e4m3_bf16_swz",
                "vkop_gemm_e5m2_bf16_swz", "vkop_gemm_nvfp4_bf16_swz",
                "vkop_gemm_int4_bf16_swz", "vkop_gemm_uint4_bf16_swz",
                "vkop_gemm_nf4_bf16_swz"};
            for (int q = 0; q < 7; ++q)
                if (!make_fn(kQbf[q], &m.qbf_nvx[q], true))
                    m.qbf_nvx[q] = VK_NULL_HANDLE;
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
    auto make_fn = [&](const char *name, VkCudaFunctionNV *out,
                       bool optional = false) {
        VkCudaFunctionCreateInfoNV fci{};
        fci.sType = VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV;
        fci.module = m.mod;
        fci.pName = name;
        VkResult r = CF(vk, &fci, nullptr, out);
        if (diag && r != VK_SUCCESS && !optional)
            fprintf(stderr, "[cuda] function %s failed res=%d\n", name, (int)r);
        return r == VK_SUCCESS;
    };
    if (!make_fn("vkop_gemm_f16_swz", &m.gemm_nv[0]) ||
        !make_fn("vkop_gemm_bf16_swz", &m.gemm_nv[1]) ||
        !make_fn("vkop_gemm_s8_swz", &m.gemm_nv[2]) ||
        !make_fn("vkop_gemm_e4m3_swz", &m.gemm_nv[3]) ||
        !make_fn("vkop_gemm_e5m2_swz", &m.gemm_nv[4]) ||
        !make_fn("vkop_gemm_nvfp4_swz", &m.gemm_nv[5]) ||
        !make_fn("vkop_gemm_int4_swz", &m.gemm_nv[6]) ||
        !make_fn("vkop_gemm_uint4_swz", &m.gemm_nv[7]) ||
        !make_fn("vkop_gemm_nf4_swz", &m.gemm_nv[8]) ||
        !make_fn("vkop_gemm_f16_red", &m.red_nv[0]) ||
        !make_fn("vkop_gemm_bf16_red", &m.red_nv[1])) {
        for (auto &h : m.gemm_nv)
            h = VK_NULL_HANDLE;
        for (auto &h : m.red_nv)
            h = VK_NULL_HANDLE;
        return &m;
    }
    // [N][K] B siblings -- optional, see the NVX branch above.
    if (!make_fn("vkop_gemm_f16_tb_swz", &m.tb_nv[0], true))
        m.tb_nv[0] = VK_NULL_HANDLE;
    if (!make_fn("vkop_gemm_bf16_tb_swz", &m.tb_nv[1], true))
        m.tb_nv[1] = VK_NULL_HANDLE;
    if (!make_fn("vkop_gemm_s8x8_swz", &m.s8x8_nv, true))
        m.s8x8_nv = VK_NULL_HANDLE;
    {
        static const char *kQbf[] = {
            "vkop_gemm_s8_bf16_swz",   "vkop_gemm_e4m3_bf16_swz",
            "vkop_gemm_e5m2_bf16_swz", "vkop_gemm_nvfp4_bf16_swz",
            "vkop_gemm_int4_bf16_swz", "vkop_gemm_uint4_bf16_swz",
            "vkop_gemm_nf4_bf16_swz"};
        for (int q = 0; q < 7; ++q)
            if (!make_fn(kQbf[q], &m.qbf_nv[q], true))
                m.qbf_nv[q] = VK_NULL_HANDLE;
    }
    m.ok = true;
    // No TMA module on the NV (x86 discrete) path. A TMA descriptor is built
    // from a *CUDA* virtual address; on the UMA Tegra/NVX side a Vulkan BDA is
    // the same address space (validated), but on a discrete GPU the Vulkan VM
    // address is a separate space and an encode against it could silently
    // produce a wrong descriptor. The NV path keeps the cp.async kernel only.
    return &m;
}

// ---- libcuda fallback (last resort) ---------------------------------------
//
// Everything below runs the gemm on a real libcuda context, not inside a
// Vulkan command buffer. It exists because the in-command-buffer path (NVX/NV)
// is capped at 49152 B dynamic smem and cannot execute tcgen05; a libcuda
// context has the full 228 KiB opt-in and can run tcgen05 from a cubin. The
// operands are shared zero-copy: each buffer is allocated exportable (the
// device gate VKOP_CUDA_FALLBACK), its dmabuf fd is imported with the VMM API
// cuMemImportFromShareableHandle (the legacy cuImportExternalMemory returns
// 201 for a Vulkan fd on this driver), mapped, and used in place.
//
// The kernel is the SAME cp.async PTX the NVX route loads -- libcuda JITs it
// fine (only tcgen05 PTX is rejected by the JIT). So the fallback adds no new
// kernel: its win is the deeper pipeline (STAGES=4, 64 KiB) the smem cap
// forbade, bit-identical because it is the same code.
struct CudaShim {
    bool ok = false;
    // Context / device.
    int (*init)(unsigned) = nullptr;
    int (*device_get)(void **, int) = nullptr;
    int (*ctx_create)(void **, unsigned, void *) = nullptr;
    int (*ctx_set_current)(void *) = nullptr;
    // Module from PTX (embedded) -- JIT'd by libcuda.
    int (*module_load_data)(void **, const void *) = nullptr;
    int (*module_get_function)(void **, void *, const char *) = nullptr;
    int (*func_set_attr)(void *, int, int) = nullptr;
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                  unsigned, unsigned, void *, void **, void **) = nullptr;
    int (*ctx_synchronize)(void) = nullptr;
    // VMM import of a dmabuf fd (the working direction on Thor).
    int (*import_shareable)(unsigned long long *, void *, int) = nullptr;
    int (*mem_address_reserve)(unsigned long long *, unsigned long long,
                               unsigned long long, unsigned long long,
                               unsigned long long) = nullptr;
    int (*mem_map)(unsigned long long, unsigned long long, unsigned long long,
                   unsigned long long, unsigned long long) = nullptr;
    int (*mem_set_access)(unsigned long long, unsigned long long,
                          const void *, unsigned long long) = nullptr;
    int (*mem_unmap)(unsigned long long, unsigned long long) = nullptr;
    int (*mem_release)(unsigned long long) = nullptr;
    int (*address_free)(unsigned long long, unsigned long long) = nullptr;

    template <class T> void get(void *lib, T &fn, const char *name) {
        fn = reinterpret_cast<T>(dlsym(lib, name));
        if (!fn) ok = false;
    }
};

CudaShim &cuda_shim() {
    static CudaShim *sh = [] {
        auto *s = new CudaShim();
        s->ok = true;
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!lib)
            lib = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
        if (!lib) {
            s->ok = false;
            return s;
        }
        s->get(lib, s->init, "cuInit");
        s->get(lib, s->device_get, "cuDeviceGet");
        s->get(lib, s->ctx_create, "cuCtxCreate_v2");
        if (!s->ctx_create)
            s->get(lib, s->ctx_create, "cuCtxCreate");
        s->get(lib, s->ctx_set_current, "cuCtxSetCurrent");
        s->get(lib, s->module_load_data, "cuModuleLoadData");
        s->get(lib, s->module_get_function, "cuModuleGetFunction");
        s->get(lib, s->func_set_attr,
               "cuFuncSetAttribute");
        s->get(lib, s->launch, "cuLaunchKernel");
        s->get(lib, s->ctx_synchronize, "cuCtxSynchronize");
        s->get(lib, s->import_shareable,
               "cuMemImportFromShareableHandle");
        s->get(lib, s->mem_address_reserve, "cuMemAddressReserve");
        s->get(lib, s->mem_map, "cuMemMap");
        s->get(lib, s->mem_set_access, "cuMemSetAccess");
        s->get(lib, s->mem_unmap, "cuMemUnmap");
        s->get(lib, s->mem_release, "cuMemRelease");
        s->get(lib, s->address_free, "cuMemAddressFree");
        return s;
    }();
    return *sh;
}

// One imported dmabuf: the CUdeviceptr the kernel sees plus its VMM handle so
// it can be released. A raw pointer is enough for the kernel; the handle/VA
// are kept for teardown.
struct Imported {
    unsigned long long devptr = 0;
    unsigned long long handle = 0;
    unsigned long long va = 0;
    unsigned long long size = 0;
};

// Import a Vulkan-exported dmabuf fd into the CUDA context and map it. Round
// the size up to the 2 MiB VMM granularity (the whole buffer is bigger than the
// tensor, which is fine -- the kernel indexes by shape, not allocation size).
bool cuda_import_fd(int fd, unsigned long long bytes, Imported *out,
                    CudaShim &s) {
    const unsigned long long GRAN = 2ull << 20;
    unsigned long long sz = ((bytes + GRAN - 1) / GRAN) * GRAN;
    unsigned long long handle = 0;
    // CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
    if (s.import_shareable(&handle, (void *)(long)fd, 1) != 0)
        return false;
    unsigned long long va = 0;
    if (s.mem_address_reserve(&va, sz, GRAN, 0, 0) != 0) {
        s.mem_release(handle);
        return false;
    }
    if (s.mem_map(va, sz, 0, handle, 0) != 0) {
        s.address_free(va, sz);
        s.mem_release(handle);
        return false;
    }
    // CUmemAccessDesc { CUmemLocation{ DEVICE=1, id=0 }, flags=READWRITE=3 }
    struct {
        int type;
        int id;
        int flags;
    } access_desc = {1, 0, 3};
    if (s.mem_set_access(va, sz, &access_desc, 1) != 0) {
        s.mem_unmap(va, sz);
        s.address_free(va, sz);
        s.mem_release(handle);
        return false;
    }
    out->devptr = va;
    out->handle = handle;
    out->va = va;
    out->size = sz;
    return true;
}

void cuda_release(Imported &im, CudaShim &s) {
    if (im.va) {
        s.mem_unmap(im.va, im.size);
        s.address_free(im.va, im.size);
    }
    if (im.handle)
        s.mem_release(im.handle);
    im = Imported{};
}

// Per-device fallback state: one libcuda context, the module JIT'd from the
// embedded cp.async PTX, and the two dense 16-bit entry points. Built once,
// on the first fallback GEMM; teardown never frees the context (it may outlive
// the VkDevice, the same lifetime hazard the module cache has). Per-call
// imports are NOT cached: a tensor's buffer can be recycled by the shape pool
// between rounds, so an fd-keyed import would go stale.
struct Fallback {
    bool ready = false;
    void *ctx = nullptr;
    void *module = nullptr;
    void *fn_f16 = nullptr;
    void *fn_bf16 = nullptr;
};
std::unordered_map<VkDevice, std::unique_ptr<Fallback>> &fallback_cache() {
    static auto *m = new std::unordered_map<VkDevice, std::unique_ptr<Fallback>>();
    return *m;
}
std::mutex &fallback_mu() {
    static auto *m = new std::mutex();
    return *m;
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
    // M may leave a remainder: the kernel pads it to whole 128-row tiles, zeros
    // the staging of the invalid rows and writes only the valid ones back, so
    // grid.y is ceil(M/128) and each arm's epilogue masks its tail. N and K
    // still have to tile exactly -- N has no remainder path (a partial column
    // block would need B and every epilogue masked), and K is a stage count.
    //
    // The tail path carries a per-issue branch and predicate, so split-K is
    // refused with it: the partials table is [ks, M, N] and masking it per
    // split is a cost no measured shape needed. A tail therefore runs ks=1.
    if (N % kTileN || K % kTileK)
        return false;
    if (ks < 1 || ks > 8)
        return false;
    if ((M % kTileM) && ks != 1)
        return false;
    if ((K / kTileK) % ks)
        return false;
    return true;
}

void gemm_f16(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd) {
    Module *m = module_for(dev);
    if (!m->ok)
        return;
    // The transB siblings are optional (an older PTX lacks them), so resolve
    // the entry first and decline rather than launch a null handle. Only the
    // dense 16-bit dtypes have that arm; a request on any other dtype is a
    // caller bug and the gate in Matmul is what prevents it.
    const void *fn = m->gemm_handle(g.dtype, g.trans_b, g.act_bf16);
    if (!fn) {
        static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
        if (diag)
            fprintf(stderr, "[cuda] no %s%s entry for dtype %d\n",
                    g.act_bf16 ? "bf16 " : "", g.trans_b ? "[N][K]" : "[K][N]",
                    (int)g.dtype);
        return;
    }
    const int ktp = (g.K / kTileK) / g.ks; // K tiles per split

    // TMA route (opt-in, dense 16-bit, no split-K). The kernel takes the two
    // tensor maps instead of addresses, so only the 7-argument shape applies;
    // an encode failure (no libcuda, or a BDA that is not a CUDA pointer) drops
    // straight through to the cp.async path below with no state changed.
    // trans_b declines here: tma_encode declares B as [K][N], and a [N][K]
    // descriptor would be silently the wrong map. An M remainder also declines:
    // this kernel is the identity single-stage TMA one and has no tail mask, so
    // it keeps the aligned shapes and the cp.async path takes the rest.
    if (m->tma_ok && g.ks == 1 && !g.trans_b && (g.M % kTileM) == 0 &&
        (g.dtype == GemmDType::kF16 || g.dtype == GemmDType::kBF16)) {
        CuTensorMap ta, tb;
        if (tma_encode(&ta, &tb, g.a, g.b, g.M, g.N, g.K, g.dtype)) {
            uint64_t pc = g.c;
            int32_t pM = g.M, pN = g.N, pK = g.K, pKTP = ktp;
            const void *tparams[] = {&ta, &tb, &pc, &pM, &pN, &pK, &pKTP};
            Launch tl;
            tl.gx = (uint32_t)(g.N / kTileN);
            tl.gy = (uint32_t)((g.M + kTileM - 1) / kTileM);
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
    // table plus the fp32 global factor; the packed-nibble formats (NVFP4,
    // int4, uint4, nf4) share one 13-arg list -- scale table, per-tensor factor
    // (0 for the group formats), and the scale row's K group -- and stage B as
    // packed nibbles, hence their own smem size.
    const bool byte = g.dtype == GemmDType::kS8 ||
                      g.dtype == GemmDType::kE4M3 ||
                      g.dtype == GemmDType::kE5M2;
    const bool nib = g.dtype == GemmDType::kNvfp4 ||
                     g.dtype == GemmDType::kInt4 ||
                     g.dtype == GemmDType::kUint4 ||
                     g.dtype == GemmDType::kNf4;
    int32_t pGrp = g.group;
    // int8 x int8 takes the per-column weight scale in the same slot the byte
    // arm does, plus the per-tensor activation scale BY VALUE (one fp32, so no
    // device buffer). 12 args.
    float pAsc = g.a_scale;
    const void *params16[] = {&pa, &pb, &pws,  &pc,  &pM,
                              &pN, &pK, &pKTP, &pKS, &pL2};
    const void *params_byte[] = {&pa, &pb, &pws,  &pc,  &psc, &pM,
                                 &pN, &pK, &pKTP, &pKS, &pL2};
    const void *params_nib[] = {&pa, &pb, &pws, &pc,   &psc, &pgs,
                                &pM, &pN, &pK,  &pKTP, &pKS, &pL2, &pGrp};
    const void *params_s8x8[] = {&pa,  &pb,  &pws,  &pc,  &psc,  &pAsc,
                                 &pM,  &pN,  &pK,   &pKTP, &pKS, &pL2};
    const bool s8x8 = g.dtype == GemmDType::kS8xS8;

    // Main kernel: grid (N/128, M/128, ks).
    Launch li;
    li.gx = (uint32_t)(g.N / kTileN);
    li.gy = (uint32_t)((g.M + kTileM - 1) / kTileM);
    li.gz = (uint32_t)g.ks;
    li.bx = kThreads;
    li.smem = s8x8   ? kSmemBytesS8x8
              : nib  ? kSmemBytesNvfp4
              : byte ? kSmemBytesByte
                     : kSmemBytes;
    li.param_count = s8x8 ? 12 : nib ? 13 : byte ? 11 : 10;
    li.params = s8x8 ? params_s8x8 : nib ? params_nib : byte ? params_byte
                                         : params16;
    m->launch(cmd, fn, li);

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
        m->launch(cmd, m->red_handle(g.dtype, g.act_bf16), ri);
    }
}

// ---- libcuda fallback: public entry ---------------------------------------
//
// Ordering contract, conservative on purpose: when the op is recording in
// graph mode the work rides foreign_queue_hook (which closes and submits the
// open Vulkan segment, then hands us the timeline value it signalled). We
// host-wait for that value, run the CUDA GEMM to completion, and the hook
// resumes the recording in a fresh segment that already sees the result. That
// serializes the fallback against the neighbouring Vulkan work -- the price of
// being the last resort, not the hot path. Outside graph mode (no hook) the
// caller's buffers are already idle, so we just run.
bool fallback_available(VulkanDevice *dev) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!dev || std::getenv("VKOP_CUDA_FALLBACK") == nullptr)
        return false;
    if (!dev->is_support_external_fd() || !dev->allocate_exportable()) {
        if (diag)
            fprintf(stderr,
                    "[cuda] fallback decline: ext_fd=%d exportable=%d\n",
                    dev->is_support_external_fd(), dev->allocate_exportable());
        return false;
    }
    CudaShim &s = cuda_shim();
    if (!s.ok && diag)
        fprintf(stderr, "[cuda] fallback decline: libcuda missing\n");
    return s.ok;
}

namespace {
// Build the per-device context + module once. Returns nullptr on any failure
// (no CUDA device, PTX JIT error); the caller keeps the NVX route.
Fallback *fallback_for(VulkanDevice *dev) {
    VkDevice vk = dev->getLogicalDevice();
    std::lock_guard<std::mutex> lk(fallback_mu());
    auto &slot = fallback_cache()[vk];
    if (slot)
        return slot->ready ? slot.get() : nullptr;
    slot = std::make_unique<Fallback>();
    CudaShim &s = cuda_shim();
    Fallback &f = *slot;
    if (s.init(0) != 0)
        return nullptr;
    void *cdev = nullptr;
    // cuDeviceGet wants an int ordinal; the shim's void** is fine for the
    // first device.
    int ordinal = 0;
    if (s.device_get(&cdev, ordinal) != 0)
        return nullptr;
    if (s.ctx_create(&f.ctx, 0, cdev) != 0)
        return nullptr;
    if (s.ctx_set_current(f.ctx) != 0)
        return nullptr;
    // The embedded cp.async PTX -- the SAME artifact the NVX route loads. The
    // fallback's one difference is where the memory comes from (dmabuf-imported
    // rather than libcuda-owned) and that it runs off a host-completed stream;
    // the kernel itself is identical. The PTX text already ends in a NUL
    // (ptx_to_header appends one).
    if (s.module_load_data(&f.module, (const void *)ptx_text()) != 0)
        return nullptr;
    if (s.module_get_function(&f.fn_f16, f.module, "vkop_gemm_f16_swz") != 0)
        return nullptr;
    // bf16 sibling is optional (a build could omit it); leave null on failure.
    if (s.module_get_function(&f.fn_bf16, f.module, "vkop_gemm_bf16_swz") != 0)
        f.fn_bf16 = nullptr;
    f.ready = true;
    return &f;
}
} // namespace

bool gemm_f16_fallback(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer,
                       int stages) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!fallback_available(dev))
        return false;
    // Dense 16-bit only, single split (the deeper-stage win is a plain GEMM;
    // split-K would need the reduce too). Shapes match the shipped tile.
    // trans_b declines: the fallback imports B at a fixed K*N*2 length and
    // binds fn_f16/fn_bf16, the [K][N] entries.
    if (g.ks != 1 || g.trans_b ||
        !(g.dtype == GemmDType::kF16 || g.dtype == GemmDType::kBF16))
        return false;
    if (!g.a_buf || !g.b_buf || !g.c_buf) {
        if (diag)
            fprintf(stderr, "[cuda] fallback decline: no buffer objects\n");
        return false;
    }
    if (!gemm_f16_eligible(g.M, g.N, g.K, 1))
        return false;
    Fallback *f = fallback_for(dev);
    if (!f) {
        if (diag)
            fprintf(stderr, "[cuda] fallback decline: no libcuda context\n");
        return false;
    }
    // The module is the STAGES=3 kernel, so the dynamic smem must be its 48 KiB
    // tile: 3 stages of (128x32 + 32x128) halves. The `stages` argument is the
    // caller's intent and is accepted only at 3, the depth this blob carries;
    // an STAGES=4 launch over/under-subscribes the shared tile and reads the
    // wrong bytes. (A deeper blob was measured on Thor and does not help -- see
    // the cuda_launch README's dmabuf-import note -- so only the shipped depth
    // is offered.)
    if (stages != 3)
        return false;
    void *fn = g.dtype == GemmDType::kBF16 ? f->fn_bf16 : f->fn_f16;
    if (!fn)
        return false;
    const int smem =
        (kTileM * kTileK + kTileK * kTileN) * stages * 2; // 16-bit stages
    CudaShim &s = cuda_shim();

    // The whole fallback body: import, launch, sync, release. Run it now if
    // recording is not graph-chained; otherwise the hook serializes first.
    auto run = [&]() -> bool {
        if (s.ctx_set_current(f->ctx) != 0)
            return false;
        auto ti0 = std::chrono::steady_clock::now();
        Imported ia, ib, ic;
        const int fda = g.a_buf->getMemoryFd();
        const int fdb = g.b_buf->getMemoryFd();
        const int fdc = g.c_buf->getMemoryFd();
        bool ok = fda >= 0 && fdb >= 0 && fdc >= 0 &&
                  cuda_import_fd(fda, (unsigned long long)(size_t)g.M * g.K * 2,
                                 &ia, s) &&
                  cuda_import_fd(fdb, (unsigned long long)(size_t)g.K * g.N * 2,
                                 &ib, s) &&
                  cuda_import_fd(fdc, (unsigned long long)(size_t)g.M * g.N * 2,
                                 &ic, s);
        int la = fda, lb = fdb, lc = fdc;
        if (la >= 0) close(la);
        if (lb >= 0) close(lb);
        if (lc >= 0) close(lc);
        if (!ok) {
            cuda_release(ia, s);
            cuda_release(ib, s);
            cuda_release(ic, s);
            return false;
        }
        // A fresh device buffer for the (unused, ks==1) partials slot: the
        // kernel signature still takes the pointer.
        unsigned long long ws = ic.devptr;
        // Attribute: raise the dynamic smem ceiling to what this launch wants.
        const int kFuncAttrMaxDynSmem = 8; // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        s.func_set_attr(fn, kFuncAttrMaxDynSmem, smem);
        const int ktp = g.K / kTileK;
        const int M = g.M, N = g.N, K = g.K, KS = 1, L2 = g.l2swiz;
        void *params[] = {(void *)&ia.devptr, (void *)&ib.devptr,
                          (void *)&ws,          (void *)&ic.devptr,
                          (void *)&M,           (void *)&N,
                          (void *)&K,           (void *)&ktp,
                          (void *)&KS,          (void *)&L2};
        const unsigned gx = (unsigned)(g.N / kTileN);
        const unsigned gy = (unsigned)((g.M + kTileM - 1) / kTileM);
        auto tl0 = std::chrono::steady_clock::now();
        int lr = s.launch(fn, gx, gy, 1, kThreads, 1, 1, smem, 0, params, 0);
        if (lr != 0) {
            cuda_release(ia, s);
            cuda_release(ib, s);
            cuda_release(ic, s);
            return false;
        }
        s.ctx_synchronize();
        if (diag) {
            const double kern = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - tl0)
                                    .count();
            const double imp = std::chrono::duration<double, std::milli>(
                                   tl0 - ti0)
                                   .count();
            const double tf = 2.0 * g.M * g.N * g.K / kern / 1e9;
            fprintf(stderr,
                    "[cuda] fallback M=%d N=%d K=%d stages=%d smem=%d: "
                    "import %.3f ms, kernel %.3f ms %.1f TF/s\n",
                    g.M, g.N, g.K, stages, smem, imp, kern, tf);
        }
        cuda_release(ia, s);
        cuda_release(ib, s);
        cuda_release(ic, s);
        return true;
    };
    bool done = false;
    if (VulkanCommandBuffer::foreign_queue_hook) {
        // Graph mode: submit the open segment first (the hook does that), wait
        // for its signal, then run. The hook resumes recording afterwards.
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done_sem,
                uint64_t *done_val) {
                (void)after;
                (void)after_val;
                // The hook closed and submitted the open segment, which
                // SIGNALS `after` at `after_val`. The CUDA kernel must not run
                // until that segment's writes land, so block the host on it.
                if (after != VK_NULL_HANDLE && after_val != 0) {
                    VkSemaphoreWaitInfo wi{};
                    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                    wi.semaphoreCount = 1;
                    wi.pSemaphores = &after;
                    wi.pValues = &after_val;
                    vkWaitSemaphores(dev->getLogicalDevice(), &wi,
                                     UINT64_MAX);
                }
                // We do not export a sync fd; the CUDA work completes on the
                // host before we return, so the next segment needs no wait.
                *done_sem = VK_NULL_HANDLE;
                *done_val = 0;
                done = run();
            });
    } else {
        done = run();
    }
    return done;
}

} // namespace cuda
} // namespace vkop

#endif // VKOP_CUDA_BRIDGE