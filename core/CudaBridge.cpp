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
#include "vulkan/VulkanSemaphore.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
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
// Decode attention (q_len == 1), its own PTX and its own module: the entry
// names are independent of the GEMM's, and a tree without the kernel still
// compiles -- attn_ptx_present() then reports false and the op keeps its
// Vulkan row kernel.
#ifdef VKOP_CUDA_ATTN_PTX_H
#include VKOP_CUDA_ATTN_PTX_H
#define VKOP_HAVE_ATTN_PTX 1
#endif
// bf16 cache-less flash (ATTN_REP=1, MHA): its own PTX because the flash
// geometry (BR) and the mma dtype are compile-time. Optional like the fp16
// blob -- a build without it leaves the handles null and bf16 attention stays
// on the Vulkan flash route.
#ifdef VKOP_CUDA_ATTN_BF16_PTX_H
#include VKOP_CUDA_ATTN_BF16_PTX_H
#define VKOP_HAVE_ATTN_BF16_PTX 1
#endif
#ifdef VKOP_CUDA_ATTN_BF16_CUBIN_H
#include VKOP_CUDA_ATTN_BF16_CUBIN_H
#define VKOP_HAVE_ATTN_BF16_CUBIN 1
#endif
// bf16 cache-less flash with cp.async double-buffered K/V staging and 4/4 warp
// stagger (ATTN_DBUF=1). Needs 69632 B dynamic smem, over the NVX/NV 49152 B
// cap, so only the libcuda fallback consumes it.
#ifdef VKOP_CUDA_ATTN_BF16_DBUF_PTX_H
#include VKOP_CUDA_ATTN_BF16_DBUF_PTX_H
#define VKOP_HAVE_ATTN_BF16_DBUF_PTX 1
#endif
#ifdef VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H
#include VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H
#define VKOP_HAVE_ATTN_BF16_DBUF_CUBIN 1
#endif
// H3 fp8 (E4M3) self-attention: three entries in one PTX/CUBIN pair (row
// quantize Q/K, tile-transposed quantize V, m16n8k32 e4m3 attention). Only
// the libcuda fallback launches it (three ordered launches on one stream).
#ifdef VKOP_CUDA_ATTN_H3F8_PTX_H
#include VKOP_CUDA_ATTN_H3F8_PTX_H
#define VKOP_HAVE_ATTN_H3F8_PTX 1
#endif
#ifdef VKOP_CUDA_ATTN_H3F8_CUBIN_H
#include VKOP_CUDA_ATTN_H3F8_CUBIN_H
#define VKOP_HAVE_ATTN_H3F8_CUBIN 1
#endif
// The tcgen05 (Blackwell UMMA) blob, when this build produced one. It is a
// CUBIN, not PTX: the driver's PTX JIT rejects tcgen05 instructions, so the SASS
// must be precompiled for the target arch. Absent on any build whose CMake arch
// step did not target sm_100a/sm_101a, in which case the route is simply not
// offered (tcgen05_blob_present() below is false).
#ifdef VKOP_CUDA_TCGEN05_CUBIN_H
#include VKOP_CUDA_TCGEN05_CUBIN_H
#endif
// The sm_90a TMA + wgmma blob, when this build produced one (CUBIN, arch-locked
// to cc 9.0 like tcgen05; wgmma is architecture-specific). Absent unless CMake
// was given VKOP_CUDA_ARCH_WGMMA=sm_90a.
#ifdef VKOP_CUDA_WGMMA_CUBIN_H
#include VKOP_CUDA_WGMMA_CUBIN_H
#endif

namespace vkop {
namespace cuda {
namespace {

// Tile geometry, mirroring the #defines in gemm_f16_swz.cu. The host must
// agree with the kernel's grid or rows/tiles are silently skipped: same
// contract every tile route in the engine has.
constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kTileK = 32;
// fp8 x fp8 uses its own N tile (F8_BN=64 in gemm_f16_swz.cu).
constexpr int kTileNf8 = 64;
// The 64x64 fp8 geometry (F8_ENTRY64 entries) used on small-M / small-N
// shapes; see gemm_f8x8_use64 in CudaBridge.hpp.
constexpr int kTileMf8_64 = 64;
constexpr int kThreads = 4 * 32;  // WM(2) * WN(2) warps, 64x64 each
// fp8 x fp8 runs 4 warps (F8_WM=2 x F8_WN=2, 64x32 each, 64 outputs/thread)
// on a 128x64 tile at 2 CTAs/SM (F8_MINBLK=2): the smaller CTA restores
// barrier/pipeline overlap across CTAs while acc+seg still fit 128 float
// registers.
constexpr int kThreadsF8x8 = 4 * 32;
// 16-bit (k8 + TAIL_OUT arm, the kernel's default build): STAGES=2 with the
// register-buffered LDG_STAGE ring, so (128*32 + 32*128) * 2 * 2 = 32 KiB.
constexpr int kSmemBytes = 32768; // 16-bit: (128*32 + 32*128) * 2 * 2
// Byte weight: per stage A(8K) + B_raw(4K) + B_fp16(8K) = 20 KiB; BSTAGES
// defaults to 2 and the A ring holds NA_SLOTS_B = BSTAGES + 1 slots so the
// cp.async prefetch of stage n+1 and the MMA of stage n-1 stay live at once
// while the B rings take BSTAGES slots: (2+1)*8K + 2*4K + 2*8K = 48 KiB, the
// in-command-buffer launch route's exact dynamic-smem cap.
constexpr int kSmemBytesByte = 49152;
// Packed-nibble arm (NVFP4, int4, uint4, nf4): per stage A(8K) + B_raw(2K) +
// B_fp16(8K) = 18 KiB; NVSTAGES defaults to 2 and the A ring holds NA_SLOTS =
// NVSTAGES + 1 slots so the cp.async prefetch of stage n+1 and the MMA of stage
// n-1 stay live at once while the B rings take NVSTAGES slots: (2+1)*8K +
// 2*2K + 2*8K = 44 KiB. Fits 2 CTAs/SM and stays under the 48 KiB default
// dynamic shared limit.
constexpr int kSmemBytesNvfp4 = 46080;
// int8 x int8: per stage A plane (128*32) + B plane (128*32) = 8 KiB; 3 stages
// = 24 KiB, so this arm runs 2 CTAs/SM on a 48 KiB-class device.
constexpr int kSmemBytesS8x8 = 24576;
// fp8 x fp8 128x64 tile: both walks stage BK=64 when K % 64 == 0. The [N][K]
// (transB=1) walk uses 4 stages (A 8K + B 4K per stage = 48 KiB); the [K][N]
// (transB=0) walk uses 3 stages of A 8K + B plane 4K + B raw 4K = 48 KiB
// (kSmemBytesF8x8). A K not divisible by 64 falls back to BK=32: the [N][K]
// walk 4 stages = 24 KiB, the [K][N] walk 4 stages of A 4K + B plane 2K + B raw
// 2K = 32 KiB (kSmemBytesF8x8Bk32). Everything fits 2 CTAs/SM on a 100 KiB
// shared-memory SM and stays under the 48 KiB default dynamic limit.
constexpr int kSmemBytesF8x8 = 49152;
constexpr int kSmemBytesF8x8Bk32 = 32768;
// 64x64 geometry (K % 64 == 0 only): [K][N] 3 stages * (4+4+4) KiB = 36 KiB;
// [N][K] 4 stages * (4+4) KiB = 32 KiB (fits 3 CTAs/SM on a 100 KiB SM).
constexpr int kSmemBytesF8x8_64 = 36864;
constexpr int kSmemBytesF8x8_64Tb = 32768;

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

#if defined(VKOP_HAVE_ATTN_PTX)
const char *attn_ptx_text() {
    return reinterpret_cast<const char *>(kAttnDecodeF16Ptx);
}
// Present when the blob carries code at all. A build for an arch nvcc could not
// target leaves only the comment header, so test for the entry, not emptiness.
bool attn_ptx_present() {
    const char *s = attn_ptx_text();
    return s && std::strstr(s, "vkop_attn_decode_f16") != nullptr;
}
#else
const char *attn_ptx_text() { return nullptr; }
bool attn_ptx_present() { return false; }
#endif

#if defined(VKOP_HAVE_ATTN_BF16_PTX)
const char *attn_bf16_ptx_text() {
    return reinterpret_cast<const char *>(kAttnFlashBf16Ptx);
}
bool attn_bf16_ptx_present() {
    const char *s = attn_bf16_ptx_text();
    return s && std::strstr(s, "vkop_attn_flash_bf16") != nullptr;
}
#else
const char *attn_bf16_ptx_text() { return nullptr; }
bool attn_bf16_ptx_present() { return false; }
#endif

// bf16 SASS blob: the same kernel compiled with -cubin. Preferred over the PTX
// when the device's compute capability matches the arch it was built for --
// the driver's PTX JIT schedules it slower than nvcc's ptxas (58 vs 67 TF/s at
// S=19804 on b3, wait-stall 1.86 vs 1.23). A cubin cannot be JIT'd, so on any
// other arch the PTX blob below stays the fallback.
#if defined(VKOP_HAVE_ATTN_BF16_CUBIN)
const void *attn_bf16_cubin_data() { return kAttnFlashBf16Cubin; }
size_t attn_bf16_cubin_size() { return kAttnFlashBf16CubinSize; }
bool attn_bf16_cubin_present() { return kAttnFlashBf16CubinSize > 0; }
#else
const void *attn_bf16_cubin_data() { return nullptr; }
size_t attn_bf16_cubin_size() { return 0; }
bool attn_bf16_cubin_present() { return false; }
#endif

// Double-buffered + staggered bf16 flash blob (ATTN_DBUF=1, only runnable via
// the libcuda fallback: 69632 B dynamic smem). Same entry name as the NVX
// blob; the host picks whichever build its launch path can run.
#if defined(VKOP_HAVE_ATTN_BF16_DBUF_PTX)
const char *attn_bf16_dbuf_ptx_text() {
    return reinterpret_cast<const char *>(kAttnFlashBf16DbufPtx);
}
bool attn_bf16_dbuf_ptx_present() {
    const char *s = attn_bf16_dbuf_ptx_text();
    return s && std::strstr(s, "vkop_attn_flash_bf16") != nullptr;
}
#else
const char *attn_bf16_dbuf_ptx_text() { return nullptr; }
bool attn_bf16_dbuf_ptx_present() { return false; }
#endif
#if defined(VKOP_HAVE_ATTN_BF16_DBUF_CUBIN)
const void *attn_bf16_dbuf_cubin_data() { return kAttnFlashBf16DbufCubin; }
[[maybe_unused]] size_t attn_bf16_dbuf_cubin_size() {
    return kAttnFlashBf16DbufCubinSize;
}
bool attn_bf16_dbuf_cubin_present() { return kAttnFlashBf16DbufCubinSize > 0; }
#else
const void *attn_bf16_dbuf_cubin_data() { return nullptr; }
size_t attn_bf16_dbuf_cubin_size() { return 0; }
bool attn_bf16_dbuf_cubin_present() { return false; }
#endif
// H3 fp8 attention blob (kernels/attn_flash_h3f8.cu): one PTX and one CUBIN;
// the cubin is preferred when its arch matches, else the PTX is JIT'd.
#if defined(VKOP_HAVE_ATTN_H3F8_PTX)
const char *attn_h3f8_ptx_text() {
    return reinterpret_cast<const char *>(kAttnH3F8Ptx);
}
bool attn_h3f8_ptx_present() {
    const char *s = attn_h3f8_ptx_text();
    return s && std::strstr(s, "vkop_attn_flash_h3f8") != nullptr;
}
#else
const char *attn_h3f8_ptx_text() { return nullptr; }
bool attn_h3f8_ptx_present() { return false; }
#endif
#if defined(VKOP_HAVE_ATTN_H3F8_CUBIN)
const void *attn_h3f8_cubin_data() { return kAttnH3F8Cubin; }
[[maybe_unused]] size_t attn_h3f8_cubin_size() { return kAttnH3F8CubinSize; }
bool attn_h3f8_cubin_present() { return kAttnH3F8CubinSize > 0; }
#else
const void *attn_h3f8_cubin_data() { return nullptr; }
[[maybe_unused]] size_t attn_h3f8_cubin_size() { return 0; }
bool attn_h3f8_cubin_present() { return false; }
#endif

// The GQA group size the embedded PTX was compiled for (CMake passes
// VKOP_CUDA_ATTN_REP). The kernel's register use and its inner loop are both
// specialised on it, so a shape whose Hq/Hkv differs cannot use this blob --
// attn_decode_eligible is the single place that checks.
#ifndef VKOP_CUDA_ATTN_REP_VAL
#define VKOP_CUDA_ATTN_REP_VAL 2
#endif
#ifndef VKOP_CUDA_ATTN_WARPS_VAL
#define VKOP_CUDA_ATTN_WARPS_VAL 8
#endif
#ifndef VKOP_CUDA_ATTN_FLASH_M_VAL
#define VKOP_CUDA_ATTN_FLASH_M_VAL 16
#endif
constexpr int kAttnRep = VKOP_CUDA_ATTN_REP_VAL;
constexpr int kAttnWarps = VKOP_CUDA_ATTN_WARPS_VAL;
constexpr int kAttnFlashM = VKOP_CUDA_ATTN_FLASH_M_VAL;
constexpr int kAttnD = 128;     // the kernel's one supported head_dim
// Halves one lane owns; 32 lanes * 4 == a whole 128-wide row.
constexpr int kAttnPer = kAttnD / 32;

// The tcgen05 SASS blob accessor. The header (included at the top) defines
// kTcgen05Cubin; without it the stub makes the check below false and the route
// is never offered.
#ifdef VKOP_CUDA_TCGEN05_CUBIN_H
bool tcgen05_blob_present() { return kTcgen05CubinSize > 0; }
const void *tcgen05_cubin_data() { return kTcgen05Cubin; }
#else
bool tcgen05_blob_present() { return false; }
const void *tcgen05_cubin_data() { return nullptr; }
#endif

// The wgmma SASS blob accessor (same optional pattern as tcgen05 above).
#ifdef VKOP_CUDA_WGMMA_CUBIN_H
bool wgmma_blob_present() { return kWgmmaCubinSize > 0; }
const void *wgmma_cubin_data() { return kWgmmaCubin; }
#else
bool wgmma_blob_present() { return false; }
const void *wgmma_cubin_data() { return nullptr; }
#endif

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
// cuDeviceGetAttribute: the only way to read a real CUDA compute capability
// through libcuda. Vulkan does not expose it (VkPhysicalDeviceProperties2 has
// vendor/device IDs and a driver version, none of which is an SM version), so
// any Blackwell-only instruction set has to be gated on this.
using PFN_cuDeviceGetAttribute = int (*)(int *, int, int);
// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, _MINOR = 76 (cuda.h
// values; cuda.h is deliberately not included -- the library must not depend
// on the toolkit, same reasoning as the tensor-map enums above).
constexpr int kCuDevAttrComputeCapMajor = 75;
constexpr int kCuDevAttrComputeCapMinor = 76;

struct TmaShim {
    bool ok = false;
    PFN_cuCtxSetCurrent set_ctx = nullptr;
    PFN_cuTensorMapEncodeTiled encode = nullptr;
    PFN_cuDeviceGetAttribute get_attr = nullptr;
    void *ctx = nullptr;
    int cu_device = 0;   // the libcuda device index backing this context
    int cc_major = 0, cc_minor = 0;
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
        s->get_attr = reinterpret_cast<PFN_cuDeviceGetAttribute>(
            dlsym(lib, "cuDeviceGetAttribute"));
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
        // Compute capability is optional: without it tcgen05 is simply never
        // offered (cc_major stays 0), while the TMA path -- which does not need
        // it -- keeps working.
        if (s->get_attr) {
            int maj = 0, min = 0;
            if (s->get_attr(&maj, kCuDevAttrComputeCapMajor, dev) == 0 &&
                s->get_attr(&min, kCuDevAttrComputeCapMinor, dev) == 0) {
                s->cc_major = maj;
                s->cc_minor = min;
            }
        }
        if (retain(&s->ctx, dev) != 0 || !s->ctx)
            return s;
        s->cu_device = dev;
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
    if (!s.ok || !s.encode || s.set_ctx(s.ctx) != 0)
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
    // SwiGLU epilogue entries for the group nibble formats (fp16, bf16).
    // Optional: a blob from before them leaves the slots null and the
    // swiglu MatMuls keep their Vulkan route.
    VkCudaFunctionNV swiglu_nv[2] = {};
    VkCudaFunctionNV tb_nv[2] = {};
    VkCudaFunctionNV s8x8_nv = VK_NULL_HANDLE;
    // fp8 x fp8: [K][N] / [N][K] x e4m3 / e5m2, optional like s8x8.
    VkCudaFunctionNV f8x8_nv[2][2] = {};
    // The 64x64 geometry siblings (gemm_f8x8_use64 shapes), optional: an
    // older embedded PTX lacks them and the host falls back to the 128x64
    // entries with the matching grid/smem.
    VkCudaFunctionNV f8x8_64_nv[2][2] = {};
    VkCudaFunctionNV red_nv[2] = {};
    VkCuFunctionNVX gemm_nvx[kNFn] = {};
    VkCuFunctionNVX qbf_nvx[kNQ] = {};
    VkCuFunctionNVX swiglu_nvx[2] = {};
    VkCuFunctionNVX tb_nvx[2] = {};
    VkCuFunctionNVX s8x8_nvx = VK_NULL_HANDLE;
    VkCuFunctionNVX f8x8_nvx[2][2] = {};
    VkCuFunctionNVX f8x8_64_nvx[2][2] = {};
    VkCuFunctionNVX red_nvx[2] = {};

    // TMA entries (fp16, bf16), loaded from the second module only when the
    // request is explicit, this is the NVX (Tegra/Thor) path, and that module
    // carries code for this device. Kept separate from the tables above: the
    // TMA kernel takes tensor maps, not addresses, so nothing else dispatches
    // it. NVX-only -- see the NV branch's note on CUDA vs Vulkan address spaces.
    VkCuModuleNVX tma_mod_nvx = VK_NULL_HANDLE;
    VkCuFunctionNVX tma_nvx[2] = {};
    bool tma_ok = false;

    // Decode attention: its own module, on both driver paths (the kernel is
    // plain fp16 arithmetic plus one ex2.approx, so NV and NVX both take it).
    // Optional -- a build without the kernel leaves these null and the op keeps
    // its Vulkan row kernel.
    VkCudaModuleNV attn_mod = VK_NULL_HANDLE;
    VkCuModuleNVX attn_mod_x = VK_NULL_HANDLE;
    VkCudaFunctionNV attn_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_nvx = VK_NULL_HANDLE;
    VkCudaFunctionNV attn_comb_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_comb_nvx = VK_NULL_HANDLE;
    // fp8 variants: E4M3 KV cache and E4M3 Q/K/V operands. Optional (older
    // blobs lack them), leaving the Vulkan route in place.
    VkCudaFunctionNV attn_f8cache_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_f8cache_nvx = VK_NULL_HANDLE;
    VkCudaFunctionNV attn_f8ops_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_f8ops_nvx = VK_NULL_HANDLE;
    // Tiled flash form: fp16 (cache or operands), fp8 cache, fp8 operands.
    VkCudaFunctionNV attn_flash_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_flash_nvx = VK_NULL_HANDLE;
    VkCudaFunctionNV attn_flash_f8c_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_flash_f8c_nvx = VK_NULL_HANDLE;
    VkCudaFunctionNV attn_flash_f8_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_flash_f8_nvx = VK_NULL_HANDLE;
    // bf16 cache-less flash (REP=1): its own PTX module on both driver paths.
    VkCudaModuleNV attn_bf16_mod = VK_NULL_HANDLE;
    VkCuModuleNVX attn_bf16_mod_x = VK_NULL_HANDLE;
    VkCudaFunctionNV attn_bf16_nv = VK_NULL_HANDLE;
    VkCuFunctionNVX attn_bf16_nvx = VK_NULL_HANDLE;
    bool attn_bf16_ok = false;
    bool attn_ok = false;
    const void *attn_bf16_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_bf16_nvx)
                   : reinterpret_cast<const void *>(attn_bf16_nv);
    }
    const void *attn_flash_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_flash_nvx)
                   : reinterpret_cast<const void *>(attn_flash_nv);
    }
    const void *attn_flash_f8c_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_flash_f8c_nvx)
                   : reinterpret_cast<const void *>(attn_flash_f8c_nv);
    }
    const void *attn_flash_f8_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_flash_f8_nvx)
                   : reinterpret_cast<const void *>(attn_flash_f8_nv);
    }
    const void *attn_f8cache_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_f8cache_nvx)
                   : reinterpret_cast<const void *>(attn_f8cache_nv);
    }
    const void *attn_f8ops_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_f8ops_nvx)
                   : reinterpret_cast<const void *>(attn_f8ops_nv);
    }
    const void *attn_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_nvx)
                   : reinterpret_cast<const void *>(attn_nv);
    }
    const void *attn_combine_handle() const {
        return nvx ? reinterpret_cast<const void *>(attn_comb_nvx)
                   : reinterpret_cast<const void *>(attn_comb_nv);
    }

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
    // The 64x64 fp8 entry for this dtype and B layout, or null if the blob
    // predates it.
    const void *f8x8_64_handle(GemmDType dt, bool trans_b) const {
        const int fi = dt == GemmDType::kE5M2xE5M2 ? 1 : 0;
        const int ti = trans_b ? 1 : 0;
        return nvx ? reinterpret_cast<const void *>(f8x8_64_nvx[ti][fi])
                   : reinterpret_cast<const void *>(f8x8_64_nv[ti][fi]);
    }
    // The gemm entry for this dtype and B layout. Only the dense 16-bit dtypes
    // have a trans_b sibling; the caller's gate is what keeps the byte / nibble
    // families on trans_b == false. `act_bf16` selects the quantized arms'
    // bf16 build (null if this blob has none -- the caller then declines).
    const void *gemm_handle(GemmDType dt, bool trans_b,
                            bool act_bf16 = false, bool use64 = false) const {
        if (dt == GemmDType::kS8xS8)
            return nvx ? reinterpret_cast<const void *>(s8x8_nvx)
                       : reinterpret_cast<const void *>(s8x8_nv);
        if (dt == GemmDType::kE4M3xE4M3 || dt == GemmDType::kE5M2xE5M2) {
            const int fi = dt == GemmDType::kE5M2xE5M2 ? 1 : 0;
            const int ti = trans_b ? 1 : 0;
            if (use64) {
                const void *h = f8x8_64_handle(dt, trans_b);
                if (h) return h;
            }
            return nvx ? reinterpret_cast<const void *>(f8x8_nvx[ti][fi])
                       : reinterpret_cast<const void *>(f8x8_nv[ti][fi]);
        }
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
    // SwiGLU epilogue entry for the group nibble formats (kInt4/kUint4/kNf4),
    // fp16 or bf16 activation. Null when this blob has none.
    const void *swiglu_handle(GemmDType dt, bool act_bf16) const {
        const int i = act_bf16 ? 1 : 0;
        if (dt == GemmDType::kInt4)
            return nvx ? reinterpret_cast<const void *>(swiglu_nvx[i])
                       : reinterpret_cast<const void *>(swiglu_nv[i]);
        // uint4/nf4 have no swiglu entry yet: decline so the node keeps its
        // Vulkan route rather than silently running a plain product.
        return nullptr;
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

// Per-thread last successful lookup: module_for() is called on every MatMul
// and Attention execute through supported()/attn_*_eligible(), and taking the
// global cache mutex each time showed up in per-round profiles. Module
// objects live for the process lifetime, so a cached pointer never dangles.
struct ModuleLookupCache {
    VkDevice vk = VK_NULL_HANDLE;
    Module *mod = nullptr;
};
ModuleLookupCache &module_lookup_cache() {
    static thread_local ModuleLookupCache c;
    return c;
}

// Load the decode-attention module and its two entries. Kept out of the GEMM's
// module on purpose: the entry points are unrelated, and a GEMM PTX rebuilt for
// a different arch should not decide whether attention runs. Returns false (and
// leaves every handle null) when the kernel is not in this build or the driver
// refuses the module -- both simply mean "keep the Vulkan row kernel".
bool load_attn_module_nv(VkDevice vk, Module &m, PFN_vkCreateCudaModuleNV CM,
                         PFN_vkCreateCudaFunctionNV CF, bool diag) {
    if (!attn_ptx_present()) {
        if (diag) fprintf(stderr, "[cuda] no decode-attention PTX in this build\n");
        return false;
    }
    VkCudaModuleCreateInfoNV mci{};
    mci.sType = VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV;
    mci.pData = attn_ptx_text();
    mci.dataSize = std::strlen(attn_ptx_text()) + 1;
    if (CM(vk, &mci, nullptr, &m.attn_mod) != VK_SUCCESS) {
        m.attn_mod = VK_NULL_HANDLE;
        return false;
    }
    auto mk = [&](const char *name, VkCudaFunctionNV *out) {
        VkCudaFunctionCreateInfoNV fci{};
        fci.sType = VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV;
        fci.module = m.attn_mod;
        fci.pName = name;
        if (CF(vk, &fci, nullptr, out) != VK_SUCCESS) {
            *out = VK_NULL_HANDLE;
            if (diag) fprintf(stderr, "[cuda] attn function %s failed\n", name);
            return false;
        }
        return true;
    };
    if (!mk("vkop_attn_decode_f16", &m.attn_nv) ||
        !mk("vkop_attn_combine_f16", &m.attn_comb_nv))
        return false;
    if (!mk("vkop_attn_decode_f16_f8cache", &m.attn_f8cache_nv))
        m.attn_f8cache_nv = VK_NULL_HANDLE;
    if (!mk("vkop_attn_decode_f8", &m.attn_f8ops_nv))
        m.attn_f8ops_nv = VK_NULL_HANDLE;
    if (!mk("vkop_attn_flash_f16", &m.attn_flash_nv))
        m.attn_flash_nv = VK_NULL_HANDLE;
    if (!mk("vkop_attn_flash_f16_f8cache", &m.attn_flash_f8c_nv))
        m.attn_flash_f8c_nv = VK_NULL_HANDLE;
    if (!mk("vkop_attn_flash_f8", &m.attn_flash_f8_nv))
        m.attn_flash_f8_nv = VK_NULL_HANDLE;
    return true;
}

bool load_attn_module_nvx(VkDevice vk, Module &m, PFN_vkCreateCuModuleNVX CM,
                          PFN_vkCreateCuFunctionNVX CF, bool diag) {
    if (!attn_ptx_present()) {
        if (diag) fprintf(stderr, "[cuda] no decode-attention PTX in this build\n");
        return false;
    }
    VkCuModuleCreateInfoNVX mci{};
    mci.sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX;
    mci.pData = attn_ptx_text();
    mci.dataSize = std::strlen(attn_ptx_text()) + 1;
    if (CM(vk, &mci, nullptr, &m.attn_mod_x) != VK_SUCCESS) {
        m.attn_mod_x = VK_NULL_HANDLE;
        return false;
    }
    auto mk = [&](const char *name, VkCuFunctionNVX *out) {
        VkCuFunctionCreateInfoNVX fci{};
        fci.sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX;
        fci.module = m.attn_mod_x;
        fci.pName = name;
        if (CF(vk, &fci, nullptr, out) != VK_SUCCESS) {
            *out = VK_NULL_HANDLE;
            if (diag) fprintf(stderr, "[cuda] attn functionNVX %s failed\n", name);
            return false;
        }
        return true;
    };
    if (!mk("vkop_attn_decode_f16", &m.attn_nvx) ||
        !mk("vkop_attn_combine_f16", &m.attn_comb_nvx))
        return false;
    if (!mk("vkop_attn_decode_f16_f8cache", &m.attn_f8cache_nvx))
        m.attn_f8cache_nvx = VK_NULL_HANDLE;
    if (!mk("vkop_attn_decode_f8", &m.attn_f8ops_nvx))
        m.attn_f8ops_nvx = VK_NULL_HANDLE;
    if (!mk("vkop_attn_flash_f16", &m.attn_flash_nvx))
        m.attn_flash_nvx = VK_NULL_HANDLE;
    if (!mk("vkop_attn_flash_f16_f8cache", &m.attn_flash_f8c_nvx))
        m.attn_flash_f8c_nvx = VK_NULL_HANDLE;
    if (!mk("vkop_attn_flash_f8", &m.attn_flash_f8_nvx))
        m.attn_flash_f8_nvx = VK_NULL_HANDLE;
    return true;
}

// bf16 cache-less flash module: one entry, optional. Kept out of the fp16
// module so a build without the bf16 blob simply refuses the bf16 route.
// The cubin is used when the device matches its arch exactly (SASS is not
// portable); otherwise -- or if the driver refuses the cubin -- the PTX is
// loaded and JIT'd by the driver.
bool attn_bf16_cubin_matches() {
#ifdef VKOP_CUDA_ATTN_BF16_CC
    if (!attn_bf16_cubin_present()) return false;
    TmaShim &s = tma_shim();
    return s.ok && s.cc_major == VKOP_CUDA_ATTN_BF16_CC &&
           s.cc_minor == VKOP_CUDA_ATTN_BF16_CC_MINOR;
#else
    return false;
#endif
}

bool load_attn_bf16_module_nv(VkDevice vk, Module &m,
                              PFN_vkCreateCudaModuleNV CM,
                              PFN_vkCreateCudaFunctionNV CF, bool diag) {
    if (!attn_bf16_ptx_present() && !attn_bf16_cubin_present()) return false;
    const bool try_cubin = attn_bf16_cubin_matches();
    if (!try_cubin && !attn_bf16_ptx_present()) return false;
    auto create = [&](const void *blob, size_t size) {
        VkCudaModuleCreateInfoNV mci{};
        mci.sType = VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV;
        mci.pData = blob;
        mci.dataSize = size;
        return CM(vk, &mci, nullptr, &m.attn_bf16_mod) == VK_SUCCESS;
    };
    bool ok = false;
    if (try_cubin) {
        if (diag)
            fprintf(stderr, "[cuda] attn bf16 module: cubin (%zu B)\n",
                    attn_bf16_cubin_size());
        ok = create(attn_bf16_cubin_data(), attn_bf16_cubin_size());
        if (!ok) {
            m.attn_bf16_mod = VK_NULL_HANDLE;
            if (diag) fprintf(stderr, "[cuda] attn bf16 cubin refused, trying PTX\n");
        }
    }
    if (!ok) {
        if (!attn_bf16_ptx_present()) return false;
        if (diag)
            fprintf(stderr, "[cuda] attn bf16 module: ptx (%zu B)\n",
                    std::strlen(attn_bf16_ptx_text()) + 1);
        ok = create(attn_bf16_ptx_text(),
                    std::strlen(attn_bf16_ptx_text()) + 1);
        if (!ok) {
            m.attn_bf16_mod = VK_NULL_HANDLE;
            return false;
        }
    }
    VkCudaFunctionCreateInfoNV fci{};
    fci.sType = VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV;
    fci.module = m.attn_bf16_mod;
    fci.pName = "vkop_attn_flash_bf16";
    if (CF(vk, &fci, nullptr, &m.attn_bf16_nv) != VK_SUCCESS) {
        m.attn_bf16_nv = VK_NULL_HANDLE;
        if (diag) fprintf(stderr, "[cuda] attn bf16 function failed\n");
        return false;
    }
    return true;
}

bool load_attn_bf16_module_nvx(VkDevice vk, Module &m,
                               PFN_vkCreateCuModuleNVX CM,
                               PFN_vkCreateCuFunctionNVX CF, bool diag) {
    if (!attn_bf16_ptx_present() && !attn_bf16_cubin_present()) return false;
    const bool try_cubin = attn_bf16_cubin_matches();
    if (!try_cubin && !attn_bf16_ptx_present()) return false;
    auto create = [&](const void *blob, size_t size) {
        VkCuModuleCreateInfoNVX mci{};
        mci.sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX;
        mci.pData = blob;
        mci.dataSize = size;
        return CM(vk, &mci, nullptr, &m.attn_bf16_mod_x) == VK_SUCCESS;
    };
    bool ok = false;
    if (try_cubin) {
        if (diag)
            fprintf(stderr, "[cuda] attn bf16 module (nvx): cubin (%zu B)\n",
                    attn_bf16_cubin_size());
        ok = create(attn_bf16_cubin_data(), attn_bf16_cubin_size());
        if (!ok) {
            m.attn_bf16_mod_x = VK_NULL_HANDLE;
            if (diag) fprintf(stderr, "[cuda] attn bf16 cubin refused (nvx), trying PTX\n");
        }
    }
    if (!ok) {
        if (!attn_bf16_ptx_present()) return false;
        if (diag)
            fprintf(stderr, "[cuda] attn bf16 module (nvx): ptx (%zu B)\n",
                    std::strlen(attn_bf16_ptx_text()) + 1);
        ok = create(attn_bf16_ptx_text(),
                    std::strlen(attn_bf16_ptx_text()) + 1);
        if (!ok) {
            m.attn_bf16_mod_x = VK_NULL_HANDLE;
            return false;
        }
    }
    VkCuFunctionCreateInfoNVX fci{};
    fci.sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX;
    fci.module = m.attn_bf16_mod_x;
    fci.pName = "vkop_attn_flash_bf16";
    if (CF(vk, &fci, nullptr, &m.attn_bf16_nvx) != VK_SUCCESS) {
        m.attn_bf16_nvx = VK_NULL_HANDLE;
        if (diag) fprintf(stderr, "[cuda] attn bf16 functionNVX failed\n");
        return false;
    }
    return true;
}

// One-time module builder; module_for() wraps it with the per-thread cache.
Module *build_module_for(VulkanDevice *dev) {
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
        {
            // Indexed [trans_b][format]: 0 = [K][N], 1 = [N][K]; 0 = e4m3, 1 = e5m2.
            static const char *kF8[2][2] = {
                {"vkop_gemm_e4m3x8_swz", "vkop_gemm_e5m2x8_swz"},
                {"vkop_gemm_e4m3x8_tb_swz", "vkop_gemm_e5m2x8_tb_swz"}};
            static const char *kF8_64[2][2] = {
                {"vkop_gemm_e4m3x8_64_swz", "vkop_gemm_e5m2x8_64_swz"},
                {"vkop_gemm_e4m3x8_tb_64_swz",
                 "vkop_gemm_e5m2x8_tb_64_swz"}};
            for (int ti = 0; ti < 2; ++ti)
                for (int fi = 0; fi < 2; ++fi) {
                    if (!make_fn(kF8[ti][fi], &m.f8x8_nvx[ti][fi], true))
                        m.f8x8_nvx[ti][fi] = VK_NULL_HANDLE;
                    if (!make_fn(kF8_64[ti][fi], &m.f8x8_64_nvx[ti][fi],
                                 true))
                        m.f8x8_64_nvx[ti][fi] = VK_NULL_HANDLE;
                }
        }
        // Decode attention, from its own module. Optional like the siblings.
        m.attn_ok = load_attn_module_nvx(vk, m, CM, CF, diag);
        m.attn_bf16_ok =
            load_attn_bf16_module_nvx(vk, m, CM, CF, diag);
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
        // SwiGLU epilogue entries (int4, fp16/bf16). Optional like the
        // bf16 quantized arms: an older blob leaves them null and the swiglu
        // MatMuls keep their Vulkan route.
        if (!make_fn("vkop_gemm_int4_swiglu_swz", &m.swiglu_nvx[0], true))
            m.swiglu_nvx[0] = VK_NULL_HANDLE;
        if (!make_fn("vkop_gemm_int4_bf16_swiglu_swz", &m.swiglu_nvx[1], true))
            m.swiglu_nvx[1] = VK_NULL_HANDLE;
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
        // No tcgen05 module here: this path caps dynamic smem at 49152 B and its
        // launch info has no cluster dimension, so the 231424 B / 2-SM-cluster
        // kernel cannot run in a Vulkan command buffer. It lives in the libcuda
        // fallback (gemm_tcgen05 below), which loads its own cubin.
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
        // Indexed [trans_b][format]: 0 = [K][N], 1 = [N][K]; 0 = e4m3, 1 = e5m2.
        static const char *kF8[2][2] = {
            {"vkop_gemm_e4m3x8_swz", "vkop_gemm_e5m2x8_swz"},
            {"vkop_gemm_e4m3x8_tb_swz", "vkop_gemm_e5m2x8_tb_swz"}};
        static const char *kF8_64[2][2] = {
            {"vkop_gemm_e4m3x8_64_swz", "vkop_gemm_e5m2x8_64_swz"},
            {"vkop_gemm_e4m3x8_tb_64_swz", "vkop_gemm_e5m2x8_tb_64_swz"}};
        for (int ti = 0; ti < 2; ++ti)
            for (int fi = 0; fi < 2; ++fi) {
                if (!make_fn(kF8[ti][fi], &m.f8x8_nv[ti][fi], true))
                    m.f8x8_nv[ti][fi] = VK_NULL_HANDLE;
                if (!make_fn(kF8_64[ti][fi], &m.f8x8_64_nv[ti][fi], true))
                    m.f8x8_64_nv[ti][fi] = VK_NULL_HANDLE;
            }
    }
    // Decode attention, from its own module. Optional like the siblings.
    m.attn_ok = load_attn_module_nv(vk, m, CM, CF, diag);
    m.attn_bf16_ok = load_attn_bf16_module_nv(vk, m, CM, CF, diag);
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
    // SwiGLU epilogue entries -- optional, see the NVX branch above.
    if (!make_fn("vkop_gemm_int4_swiglu_swz", &m.swiglu_nv[0], true))
        m.swiglu_nv[0] = VK_NULL_HANDLE;
    if (!make_fn("vkop_gemm_int4_bf16_swiglu_swz", &m.swiglu_nv[1], true))
        m.swiglu_nv[1] = VK_NULL_HANDLE;
    m.ok = true;
    // No TMA module on the NV (x86 discrete) path. A TMA descriptor is built
    // from a *CUDA* virtual address; on the UMA Tegra/NVX side a Vulkan BDA is
    // the same address space (validated), but on a discrete GPU the Vulkan VM
    // address is a separate space and an encode against it could silently
    // produce a wrong descriptor. The NV path keeps the cp.async kernel only.
    return &m;
}

Module *module_for(VulkanDevice *dev) {
    VkDevice vk = dev->getLogicalDevice();
    auto &c = module_lookup_cache();
    if (c.vk == vk && c.mod) return c.mod;
    Module *m = build_module_for(dev);
    if (m) c = {vk, m};
    return m;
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
    // cuLaunchKernelEx: the only launcher that can express a cluster
    // dimension (CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4), which the 2-SM
    // tcgen05 kernel requires. Typed loosely -- (config, fn, params, extras) --
    // because cuda.h is deliberately not included in this library; the struct
    // layouts are mirrored above with the same field order.
    int (*launch_ex)(const void *, void *, void **, void **) = nullptr;
    // cuDeviceGetAttribute: compute capability (75/76) and SM count (16). Both
    // are needed to decide whether tcgen05 may run and how many clusters to
    // launch; Vulkan exposes neither.
    int (*get_attr)(int *, int, int) = nullptr;
    // Tensor-map encode: the tcgen05 kernel takes three CUtensorMaps, and they
    // must be encoded against THIS context (the fallback creates its own; the
    // TmaShim's belongs to the primary one).
    int (*encode)(void *, int, unsigned, void *, const unsigned long long *,
                  const unsigned long long *, const unsigned *, const unsigned *,
                  int, int, int, int) = nullptr;
    int (*ctx_synchronize)(void) = nullptr;
    // Stream / event / external-semaphore entry points for the async handoff:
    // a dedicated non-blocking CUDA stream waits on a Vulkan-exported timeline
    // semaphore (cuWaitExternalSemaphoresAsync), runs the kernel, and signals
    // a bridge-owned timeline the next Vulkan submit waits on. All optional
    // (get_opt): a driver without them keeps the host-waiting path.
    int (*stream_create)(void **, unsigned) = nullptr;
    int (*stream_synchronize)(void *) = nullptr;
    int (*stream_destroy)(void *) = nullptr;
    int (*event_create)(void **, unsigned) = nullptr;
    int (*event_record)(void *, void *) = nullptr;
    int (*event_query)(void *) = nullptr;
    int (*event_synchronize)(void *) = nullptr;
    int (*event_destroy)(void *) = nullptr;
    // CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC / _SIGNAL_PARAMS / _WAIT_PARAMS are
    // mirrored below (cuda.h is not included in this library).
    int (*import_external_semaphore)(void **, const void *) = nullptr;
    int (*signal_external_semaphores_async)(void **, const void *, unsigned,
                                             void *) = nullptr;
    int (*wait_external_semaphores_async)(void **, const void *, unsigned,
                                           void *) = nullptr;
    int (*destroy_external_semaphore)(void *) = nullptr;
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
    // Plain CUDA allocation for the small-M wgmma split-K accumulation plane
    // (the kernel atomicAdds fp32 into it and its reduce pass zeroes it again
    // after converting to C). Optional: only the small-M split-K arm needs
    // them; a driver without cuMemAlloc simply declines split-K there.
    int (*mem_alloc)(unsigned long long *, size_t) = nullptr;
    int (*mem_free)(unsigned long long) = nullptr;
    int (*memset_d8)(unsigned long long, unsigned char, size_t) = nullptr;

    template <class T> void get(void *lib, T &fn, const char *name) {
        fn = reinterpret_cast<T>(dlsym(lib, name));
        if (!fn) ok = false;
    }
    // Same, but a miss does NOT invalidate the shim: for entry points only the
    // tcgen05 arm needs, whose absence should disable that arm and nothing
    // else. Each such function is null-checked at its call site.
    template <class T> void get_opt(void *lib, T &fn, const char *name) {
        fn = reinterpret_cast<T>(dlsym(lib, name));
    }
};

// Mirrored CUDA external-semaphore ABI (cuda.h is deliberately not included;
// the layouts are stable and checked against the toolkit headers below).
//   CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD = 9.
union CuExtSemHandle {
    int fd;
    struct {
        void *handle;
        const void *name;
    } win32;
    const void *nvSciSyncObj;
};
struct CuExtSemHandleDesc {
    int type;
    CuExtSemHandle handle;
    unsigned int flags;
    unsigned int reserved[16];
};
static_assert(sizeof(CuExtSemHandleDesc) == 96,
              "CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC ABI mismatch");
static_assert(offsetof(CuExtSemHandleDesc, type) == 0 &&
                  offsetof(CuExtSemHandleDesc, handle) == 8 &&
                  offsetof(CuExtSemHandleDesc, flags) == 24,
              "CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC field offsets");
// The signal and wait param layouts differ only inside the keyed-mutex
// sub-struct (the wait form carries a timeoutMs), but both are 144 bytes with
// fence.value at offset 0 and flags at offset 72.
struct CuExtSemSignalParams {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};
struct CuExtSemWaitParams {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};
static_assert(sizeof(CuExtSemSignalParams) == 144 &&
                  sizeof(CuExtSemWaitParams) == 144,
              "CUDA_EXTERNAL_SEMAPHORE_*_PARAMS ABI mismatch");
static_assert(offsetof(CuExtSemSignalParams, params.fence.value) == 0 &&
                  offsetof(CuExtSemSignalParams, flags) == 72 &&
                  offsetof(CuExtSemWaitParams, params.fence.value) == 0 &&
                  offsetof(CuExtSemWaitParams, flags) == 72,
              "CUDA_EXTERNAL_SEMAPHORE_*_PARAMS field offsets");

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
        // Optional: only the tcgen05 arm needs these three, and a miss should
        // disable that arm alone -- not the whole shim, which the cp.async
        // fallback and the older NVX path also run on. Each is null-checked
        // where used (tcgen05_available rejects a shim missing any of them).
        s->get_opt(lib, s->launch_ex, "cuLaunchKernelEx");
        s->get_opt(lib, s->get_attr, "cuDeviceGetAttribute");
        s->get_opt(lib, s->encode, "cuTensorMapEncodeTiled");
        s->get(lib, s->ctx_synchronize, "cuCtxSynchronize");
        s->get_opt(lib, s->stream_create, "cuStreamCreate");
        s->get_opt(lib, s->stream_synchronize, "cuStreamSynchronize");
        s->get_opt(lib, s->stream_destroy, "cuStreamDestroy_v2");
        if (!s->stream_destroy)
            s->get_opt(lib, s->stream_destroy, "cuStreamDestroy");
        s->get_opt(lib, s->event_create, "cuEventCreate");
        s->get_opt(lib, s->event_record, "cuEventRecord");
        s->get_opt(lib, s->event_query, "cuEventQuery");
        s->get_opt(lib, s->event_synchronize, "cuEventSynchronize");
        s->get_opt(lib, s->event_destroy, "cuEventDestroy_v2");
        if (!s->event_destroy)
            s->get_opt(lib, s->event_destroy, "cuEventDestroy");
        s->get_opt(lib, s->import_external_semaphore,
                   "cuImportExternalSemaphore");
        s->get_opt(lib, s->signal_external_semaphores_async,
                   "cuSignalExternalSemaphoresAsync");
        s->get_opt(lib, s->wait_external_semaphores_async,
                   "cuWaitExternalSemaphoresAsync");
        s->get_opt(lib, s->destroy_external_semaphore,
                   "cuDestroyExternalSemaphore");
        s->get(lib, s->import_shareable,
               "cuMemImportFromShareableHandle");
        s->get(lib, s->mem_address_reserve, "cuMemAddressReserve");
        s->get(lib, s->mem_map, "cuMemMap");
        s->get(lib, s->mem_set_access, "cuMemSetAccess");
        s->get(lib, s->mem_unmap, "cuMemUnmap");
        s->get(lib, s->mem_release, "cuMemRelease");
        s->get(lib, s->address_free, "cuMemAddressFree");
        // Optional, like launch_ex: only the small-M wgmma split-K plane
        // allocates CUDA-side memory; a miss leaves those pointers null and
        // the split-K arm declines (ks==1 small-M and every other route are
        // unaffected).
        s->get_opt(lib, s->mem_alloc, "cuMemAlloc_v2");
        if (!s->mem_alloc)
            s->get_opt(lib, s->mem_alloc, "cuMemAlloc");
        s->get_opt(lib, s->mem_free, "cuMemFree_v2");
        if (!s->mem_free)
            s->get_opt(lib, s->mem_free, "cuMemFree");
        s->get_opt(lib, s->memset_d8, "cuMemsetD8_v2");
        if (!s->memset_d8)
            s->get_opt(lib, s->memset_d8, "cuMemsetD8");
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

// Import a Vulkan-exported timeline semaphore fd as a CUDA external
// semaphore. Ownership of `fd` passes to libcuda on success; on failure the
// caller closes it.
bool cuda_import_sem_fd(int fd, CudaShim &s, void **out) {
    if (!s.import_external_semaphore || fd < 0)
        return false;
    CuExtSemHandleDesc desc{};
    desc.type = 9; // CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD
    desc.handle.fd = fd;
    void *h = nullptr;
    if (s.import_external_semaphore(&h, &desc) != 0 || !h)
        return false;
    *out = h;
    return true;
}

bool cuda_wait_sem(void *ext, uint64_t val, void *stream, CudaShim &s) {
    if (!s.wait_external_semaphores_async || !ext || !stream)
        return false;
    CuExtSemWaitParams p{};
    p.params.fence.value = val;
    return s.wait_external_semaphores_async(&ext, &p, 1, stream) == 0;
}

bool cuda_signal_sem(void *ext, uint64_t val, void *stream, CudaShim &s) {
    if (!s.signal_external_semaphores_async || !ext || !stream)
        return false;
    CuExtSemSignalParams p{};
    p.params.fence.value = val;
    return s.signal_external_semaphores_async(&ext, &p, 1, stream) == 0;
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
    // tcgen05 (Blackwell UMMA) module, loaded from the embedded SASS cubin.
    // Separate from `module` above because that one is PTX (the cp.async
    // kernel); tcgen05 cannot be PTX at all. `tc_f16`/`tc_bf16` are its two
    // dense 16-bit entries.
    void *tc_module = nullptr;
    void *tc_f16 = nullptr;
    void *tc_bf16 = nullptr;
    // sm_90a TMA + wgmma module (fp16/bf16, [K][N] and [N][K], 3 tiles).
    // Optional like tcgen05: null when the build embedded no sm_90a cubin.
    void *wg_module = nullptr;
    void *wg_fn[2][2][3] = {}; // [bf16][transb][tile 0=64x64 1=64x128 2=128x128]
    // Small-M transposed entries (C^T = B^T A^T, m64n{MP}k16) keyed
    // [bf16][transb][MP 8/16/32]. Same module; null when the cubin lacks them.
    void *sm_fn[2][2][3] = {};
    // CUDA-side fp32 [M][N] accumulation plane and per-output-tile arrival
    // counters (uint32) for the small-M split-K path (ks > 1). Grow-only; the
    // last split of each tile converts the tile to 16-bit C and zeroes both
    // the tile and its counter in the same launch, so both stay clean at rest
    // and need no per-launch clear.
    unsigned long long plane_va = 0;
    size_t plane_bytes = 0;
    unsigned long long counter_va = 0;
    size_t counter_bytes = 0;
    // bf16 cache-less flash dbuf module (ATTN_DBUF=1: cp.async double-buffered
    // K/V + 4/4 warp stagger, 69632 B dynamic smem). Loaded from the embedded
    // dbuf CUBIN when its arch matches, else PTX; optional -- a build without
    // the blob leaves attn_fn null and the route stays on NVX.
    void *attn_module = nullptr;
    void *attn_fn = nullptr;
    bool attn_cubin = false;
    // H3 fp8 attention module (three entries: row-quant Q/K, tile-transposed
    // quant V, m16n8k32 e4m3 attention). Optional like the dbuf module.
    void *h3f8_module = nullptr;
    void *h3f8_qrows = nullptr;
    void *h3f8_qvtile = nullptr;
    void *h3f8_attn = nullptr;
    bool h3f8_cubin = false;
    // fp8 x fp8 bf16 row-quant entries, loaded from the GEMM module `module`
    // above (gemm_f16_swz.cu): the row quantizer and the bf16-output GEMM
    // (plain and SwiGLU). Optional: an older blob leaves them null.
    void *f8r_qrows = nullptr;
    void *f8r_gemm = nullptr;
    void *f8r_gemm_sw = nullptr;

    // ---- async handoff state (see gemm_tcgen05) -------------------------
    // A dedicated non-blocking CUDA stream, plus a bridge-owned exportable
    // Vulkan timeline semaphore imported into CUDA once. Capability is probed
    // lazily on the first graph-mode launch; async_ok stays false (and the
    // host-waiting path is kept) on any failure.
    bool async_checked = false;
    bool async_ok = false;
    void *stream = nullptr;
    std::unique_ptr<VulkanSemaphore> done_sem; // CUDA -> Vulkan timeline
    void *done_ext = nullptr;                  // CUexternalSemaphore
    uint64_t done_val = 0;
    // Per-launch state that must survive until the CUDA work actually
    // completes: the completion event, the imported dmabuf mappings, the
    // imported `after` semaphore, and the Vulkan buffers themselves (the
    // activation pool may otherwise hand a freed buffer to a later level).
    struct Pending {
        void *event = nullptr;
        // Operands: GEMM/tcgen05 use 0..2 (A, B, C); bf16 attention uses 0..4
        // (Q, out, mask, knew, vnew); h3f8 attention uses 0..11 (Q, K, V, out,
        // qb, kb, vtb, sq, sk, svt, scratch_q, scratch_v), unused slots
        // default-empty.
        Imported imp[12];
        void *after_ext = nullptr;
        std::shared_ptr<VulkanBuffer> bufs[12];
    };
    std::vector<Pending> pending;
    std::mutex mu;
};
std::unordered_map<VkDevice, std::unique_ptr<Fallback>> &fallback_cache() {
    static auto *m = new std::unordered_map<VkDevice, std::unique_ptr<Fallback>>();
    return *m;
}
std::mutex &fallback_mu() {
    static auto *m = new std::mutex();
    return *m;
}

// Set once any Fallback becomes ready. reclaim_async() is called on every
// graph level (and every round end); when no libcuda fallback was ever
// created (every non-fallback run), skip the global mutex + map lookup.
std::atomic<bool> g_fallback_created{false};

// Free every pending record whose completion event has fired. The CUDA
// context must be current. Called under f.mu before every launch and after
// a synchronous drain.
void reclaim_pending(Fallback &f, CudaShim &s) {
    if (f.pending.empty() || !s.event_query || !s.event_destroy)
        return;
    size_t w = 0;
    for (size_t i = 0; i < f.pending.size(); ++i) {
        Fallback::Pending &p = f.pending[i];
        // CUDA_SUCCESS (0) means the event completed.
        if (s.event_query(p.event) == 0) {
            s.event_destroy(p.event);
            for (auto &im : p.imp) cuda_release(im, s);
            if (p.after_ext && s.destroy_external_semaphore)
                s.destroy_external_semaphore(p.after_ext);
            // p.bufs destructors drop the retained Vulkan buffer refs.
        } else {
            if (w != i) f.pending[w] = std::move(p);
            ++w;
        }
    }
    f.pending.resize(w);
}

// Bound how many launches may be in flight on the CUDA stream at once. Each
// pending record pins its Vulkan buffers (the activation pool cannot recycle
// them until the CUDA event fires), and the host records far faster than the
// GPU executes; without a cap a prefill round would pin every layer's
// activation buffers. Blocking the host on the oldest completion event costs
// nothing on the Vulkan timeline: the segments this launch must wait on were
// already submitted by the foreign-queue hook before encode() runs.
//
// H3 1080p (75904 rows, bf16 activations up to 2.2 GiB): a record pins the
// MatMul's [M,N] output and [M,K] input beside the row-quant scratch, so on
// the 20.5 GiB Ada card 3 in flight already grew the activation pool to
// ~19.4 GiB used and 4 failed to allocate the next 2.2 GiB output. The launch
// count alone cannot tell a decode step (tiny operands) from a 75k-row
// prefill, so after the count cap a pinned-byte budget bounds the in-flight
// set instead: a record's bytes are the unique (root allocation, offset)
// buffers it retains. Small launches keep the 8-deep pipeline; H3 prefill
// settles at one or two in flight. VKOP_CUDA_PENDING_MAX (count) and
// VKOP_CUDA_PENDING_MB (MiB budget) override the defaults.
constexpr size_t kMaxPendingLaunches = 8;
// 4 GiB measured on b3: the fp8-row 1080p body holds ~16.3 GiB steady and
// completes the step (6 GiB and count-only cap 4 both OOM on the next 2.2 GiB
// swiglu output; 4 GiB costs ~0.05 s against the 2-deep count cap).
constexpr size_t kMaxPendingPinnedBytes = size_t(4) << 30;
size_t max_pending_launches() {
    static const size_t v = [] {
        const char *e = std::getenv("VKOP_CUDA_PENDING_MAX");
        const int n = e ? std::atoi(e) : 0;
        return n > 0 ? static_cast<size_t>(n) : kMaxPendingLaunches;
    }();
    return v;
}
size_t max_pending_pinned_bytes() {
    static const size_t v = [] {
        const char *e = std::getenv("VKOP_CUDA_PENDING_MB");
        const long long n = e ? std::atoll(e) : 0;
        return n > 0 ? static_cast<size_t>(n) << 20 : kMaxPendingPinnedBytes;
    }();
    return v;
}
// Device bytes a pending record pins: unique (root buffer, byte offset)
// windows, counted once (a view and its root, or two aliases of one window,
// pin the same bytes).
size_t pending_pinned_bytes(const Fallback::Pending &p) {
    const void *roots[12];
    VkDeviceSize offs[12], sizes[12];
    int n = 0;
    size_t total = 0;
    for (const auto &b : p.bufs) {
        if (!b) continue;
        auto root = b;
        while (root->parent()) root = root->parent();
        const void *rp = root.get();
        const VkDeviceSize off = b->abs_offset();
        const VkDeviceSize sz = b->getSize();
        int hit = -1;
        for (int i = 0; i < n; ++i)
            if (roots[i] == rp && offs[i] == off) {
                hit = i;
                break;
            }
        if (hit >= 0) {
            if (sz > sizes[hit]) {
                total += static_cast<size_t>(sz - sizes[hit]);
                sizes[hit] = sz;
            }
            continue;
        }
        roots[n] = rp;
        offs[n] = off;
        sizes[n] = sz;
        ++n;
        total += static_cast<size_t>(sz);
    }
    return total;
}
void bound_pending(Fallback &f, CudaShim &s) {
    if (!s.event_synchronize)
        return;
    const size_t cap = max_pending_launches();
    const size_t budget = max_pending_pinned_bytes();
    size_t pinned = 0;
    for (const auto &p : f.pending) pinned += pending_pinned_bytes(p);
    while (!f.pending.empty() &&
           (f.pending.size() >= cap || pinned > budget)) {
        void *ev = f.pending.front().event;
        if (s.event_synchronize(ev) != 0)
            break;
        reclaim_pending(f, s);
        // Guard against an event that queries complete but was not reclaimed.
        if (!f.pending.empty() && f.pending.front().event == ev)
            break;
        pinned = 0;
        for (const auto &p : f.pending) pinned += pending_pinned_bytes(p);
    }
}

// Lazily build the async handoff state for this device: a non-blocking CUDA
// stream and a bridge-owned exportable timeline semaphore imported into CUDA
// once. Called with f.mu held and the CUDA context current. Returns false
// (cached) when the Vulkan driver cannot export a timeline semaphore or
// libcuda cannot import one; callers then keep the host-waiting path.
bool ensure_async(Fallback &f, VulkanDevice *dev, CudaShim &s) {
    if (f.async_checked)
        return f.async_ok;
    f.async_checked = true;
    f.async_ok = false;
    auto fail = [&]() {
        if (f.stream && s.stream_destroy) {
            s.stream_destroy(f.stream);
            f.stream = nullptr;
        }
        if (f.done_ext && s.destroy_external_semaphore) {
            s.destroy_external_semaphore(f.done_ext);
            f.done_ext = nullptr;
        }
        f.done_sem.reset();
        return false;
    };
    if (!dev->is_support_external_fd() || !dev->allocate_exportable() ||
        !dev->is_support_timeline_semaphore() ||
        !dev->is_support_external_timeline_semaphore())
        return false;
    if (!s.stream_create || !s.stream_synchronize || !s.stream_destroy ||
        !s.event_create || !s.event_record || !s.event_query ||
        !s.event_destroy || !s.import_external_semaphore ||
        !s.signal_external_semaphores_async ||
        !s.wait_external_semaphores_async || !s.destroy_external_semaphore ||
        !s.get_attr)
        return false;
    // CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED = 114. The
    // fallback context is created on device ordinal 0.
    int interop = 0;
    if (s.get_attr(&interop, 114, 0) != 0 || !interop)
        return false;
    if (s.stream_create(&f.stream, 1 /*CU_STREAM_NON_BLOCKING*/) != 0 ||
        !f.stream)
        return fail();
    try {
        f.done_sem = std::make_unique<VulkanSemaphore>(
            dev->getLogicalDevice(), true, 0, true);
    } catch (...) {
        return fail();
    }
    int fd = export_semaphore_fd(dev->getLogicalDevice(),
                                 f.done_sem->getSemaphore());
    if (fd < 0)
        return fail();
    if (!cuda_import_sem_fd(fd, s, &f.done_ext)) {
        close(fd);
        return fail();
    }
    f.done_val = 0;
    f.async_ok = true;
    return true;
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

bool gemm_swiglu_available(VulkanDevice *dev, GemmDType dt, bool act_bf16) {
    if (!dev || !dev->is_support_cuda_kernel_launch()) return false;
    Module *m = module_for(dev);
    if (!m->ok) return false;
    return m->swiglu_handle(dt, act_bf16) != nullptr;
}

bool gemm_fp8x8_available(VulkanDevice *dev) {
    if (!dev || !dev->is_support_cuda_kernel_launch()) return false;
    Module *m = module_for(dev);
    if (!m->ok) return false;
    for (int ti = 0; ti < 2; ++ti)
        for (int fi = 0; fi < 2; ++fi)
            if (!m->gemm_handle(fi == 0 ? GemmDType::kE4M3xE4M3
                                        : GemmDType::kE5M2xE5M2,
                                ti == 1) ||
                !m->gemm_handle(fi == 0 ? GemmDType::kE4M3xE4M3
                                        : GemmDType::kE5M2xE5M2,
                                ti == 1, false, true))
                return false;
    return true;
}

bool gemm_f16_eligible(int M, int N, int K, int ks, int tile_n) {
    if (M <= 0 || N <= 0 || K <= 0)
        return false;
    // The dense tile is 128x128 and the K stage is 32. N and K still have to
    // tile exactly (N has no remainder path, K is a stage count); M may leave
    // a remainder: the kernel pads it to whole 128-row tiles, zeros the staging
    // of the invalid rows and masks both the epilogue store and the split-K
    // read-add against rows_left. `tile_n` is 128 for every arm but fp8 x fp8,
    // whose kernel tile is 128x64 (F8_BN=64) and whose grid is N/64.
    //
    // Split-K is a single launch (see CudaBridge.hpp): each split past z=0
    // waits on the per-tile counter in `ws`, reads the previous split's
    // fp16/bf16 tile from C, adds and stores back; the last split resets the
    // counter. The cut need not divide K -- the first (K/32) % ks splits take
    // one extra K tile -- so the only K requirement is at least one K tile per
    // split (K/32 >= ks).
    if (N % tile_n || K % kTileK)
        return false;
    if (ks < 1 || ks > 8)
        return false;
    if (K / kTileK < ks)
        return false;
    return true;
}

bool tcgen05_available(VulkanDevice *dev) {
    // Opt-in, and the reason is measured: the kernel is new, its shape range is
    // narrow, and a cubin that LOADS but computes the wrong tile is a silent
    // wrong answer -- the failure mode this project has paid for repeatedly.
    static const bool want = [] {
        const char *e = std::getenv("VKOP_CUDA_TCGEN05");
        return e && e[0] != '0';
    }();
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!want)
        return false;
    // VKOP_CUDA_TCGEN05_CUBIN_H is defined only when the CMake arch step
    // produced an sm_100a/sm_101a SASS blob. PTX cannot carry tcgen05: the
    // driver JIT rejects those instructions with CUDA_ERROR_INVALID_PTX, so
    // this arm is SASS-only and a build without it has no route to offer.
#ifdef VKOP_CUDA_TCGEN05_CUBIN_H
    if (!dev || !dev->is_support_cuda_kernel_launch()) {
        // The most common decline by far (any non-NVIDIA device, or a driver
        // without VK_NV_cuda_kernel_launch / VK_NVX_binary_import), so it gets
        // its own line: without it the diag shows the opt-in took effect and
        // then silence, which reads like a bug rather than a gate.
        if (diag)
            fprintf(stderr,
                    "[cuda] tcgen05 decline: dev=%d cuda_kernel_launch=%d\n",
                    dev != nullptr,
                    dev ? (int)dev->is_support_cuda_kernel_launch() : -1);
        return false;
    }
    TmaShim &s = tma_shim();
    // The embedded SASS was compiled for one exact arch (CMake encodes it as
    // VKOP_CUDA_TCGEN05_CC[_MINOR] from VKOP_CUDA_ARCH_TCGEN05). The 'a'
    // suffix means architecture-SPECIFIC: sm_101a code does not run on an
    // sm_100 part, and vice versa. So this is an exact match, not a
    // "cc 10.x" family test -- anything else would offer the route to a device
    // that cannot load the blob and let a module-load error be the real gate.
    // cc_major == 0 means libcuda did not report it; treat as unknown and
    // decline rather than guess. Ampere/Ada/Hopper are 8/8/9 and fail here --
    // tcgen05 does not exist on any of them.
#ifndef VKOP_CUDA_TCGEN05_CC
#error "VKOP_CUDA_TCGEN05_CUBIN_H is defined without VKOP_CUDA_TCGEN05_CC"
#endif
    if (!s.ok || s.cc_major != VKOP_CUDA_TCGEN05_CC ||
        s.cc_minor != VKOP_CUDA_TCGEN05_CC_MINOR) {
        if (diag)
            fprintf(stderr,
                    "[cuda] tcgen05 decline: shim=%d cc=%d.%d want=%d.%d\n",
                    (int)s.ok, s.cc_major, s.cc_minor, VKOP_CUDA_TCGEN05_CC,
                    VKOP_CUDA_TCGEN05_CC_MINOR);
        return false;
    }
    // The route runs on a libcuda context (the Vulkan-command-buffer path caps
    // dynamic smem at 48 KiB), so it needs that context plus dmabuf-exportable
    // buffers for the zero-copy import. The three cuLaunchKernelEx-era entry
    // points are dlsym'd as optional (they are not required by the cp.async
    // fallback), so `ok` alone does not imply them -- check them here.
    // NOTE: this deliberately does NOT go through fallback_available(), which
    // gates on VKOP_CUDA_FALLBACK -- the tcgen05 route has its own opt-in
    // (VKOP_CUDA_TCGEN05) and requiring both would make one flag silently dead.
    CudaShim &cs = cuda_shim();
    if (!dev->is_support_external_fd() || !dev->allocate_exportable() ||
        !cs.ok || !cs.launch_ex || !cs.get_attr || !cs.encode) {
        if (diag)
            fprintf(stderr,
                    "[cuda] tcgen05 decline: ext_fd=%d exportable=%d shim=%d "
                    "launch_ex=%d get_attr=%d encode=%d\n",
                    dev->is_support_external_fd(), dev->allocate_exportable(),
                    (int)cs.ok, (int)(cs.launch_ex != nullptr),
                    (int)(cs.get_attr != nullptr), (int)(cs.encode != nullptr));
        return false;
    }
    return true;
#else
    // No arch-specific SASS in this build (VKOP_CUDA_ARCH_TCGEN05 unset), so
    // the route cannot be offered on any device. `dev` is unused here on
    // purpose -- keep the parameter list identical to the #ifdef arm.
    (void)dev;
    if (diag)
        fprintf(stderr, "[cuda] tcgen05 decline: no cubin in this build\n");
    return false;
#endif
}

// gemm_tcgen05_eligible and tcgen05_l2_swizzle are inline in the header: they
// are pure arithmetic, and keeping them there means one definition for every
// build (see the comment at their definitions).

bool wgmma_available(VulkanDevice *dev) {
    // Opt-in like tcgen05, and for the same reason: a new kernel whose shape
    // range is narrow and whose cuBLAS-level speed advantage is measured on
    // Hopper only. VKOP_CUDA_WGMMA=0/absent leaves every other route untouched
    // and never touches libcuda for this arm.
    static const bool want = [] {
        const char *e = std::getenv("VKOP_CUDA_WGMMA");
        return e && e[0] != '0';
    }();
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!want)
        return false;
#ifdef VKOP_CUDA_WGMMA_CUBIN_H
    if (!dev || !dev->is_support_cuda_kernel_launch()) {
        if (diag)
            fprintf(stderr, "[cuda] wgmma decline: dev=%d cuda_kernel_launch=%d\n",
                    dev != nullptr,
                    dev ? (int)dev->is_support_cuda_kernel_launch() : -1);
        return false;
    }
    TmaShim &s = tma_shim();
    // Exact arch match: wgmma is sm_90a-only ('a' drops the family
    // compatibility plain sm_90 keeps). Ampere/Ada/Blackwell fail here.
#ifndef VKOP_CUDA_WGMMA_CC
#error "VKOP_CUDA_WGMMA_CUBIN_H is defined without VKOP_CUDA_WGMMA_CC"
#endif
    if (!s.ok || s.cc_major != VKOP_CUDA_WGMMA_CC ||
        s.cc_minor != VKOP_CUDA_WGMMA_CC_MINOR) {
        if (diag)
            fprintf(stderr, "[cuda] wgmma decline: shim=%d cc=%d.%d want=%d.%d\n",
                    (int)s.ok, s.cc_major, s.cc_minor, VKOP_CUDA_WGMMA_CC,
                    VKOP_CUDA_WGMMA_CC_MINOR);
        return false;
    }
    // Same libcuda launch path as tcgen05 (smem > 48 KiB needs a libcuda
    // context, and dmabuf import needs exportable allocations). Deliberately
    // not gated on VKOP_CUDA_FALLBACK: VKOP_CUDA_WGMMA is its own opt-in.
    CudaShim &cs = cuda_shim();
    if (!dev->is_support_external_fd() || !dev->allocate_exportable() ||
        !cs.ok || !cs.launch_ex || !cs.get_attr || !cs.encode) {
        if (diag)
            fprintf(stderr,
                    "[cuda] wgmma decline: ext_fd=%d exportable=%d shim=%d "
                    "launch_ex=%d get_attr=%d encode=%d\n",
                    dev->is_support_external_fd(), dev->allocate_exportable(),
                    (int)cs.ok, (int)(cs.launch_ex != nullptr),
                    (int)(cs.get_attr != nullptr), (int)(cs.encode != nullptr));
        return false;
    }
    return true;
#else
    (void)dev;
    if (diag)
        fprintf(stderr, "[cuda] wgmma decline: no cubin in this build\n");
    return false;
#endif
}

void gemm_f16(VulkanDevice *dev, const GemmF16 &g, VkCommandBuffer cmd) {
    Module *m = module_for(dev);
    if (!m->ok)
        return;
    // The transB siblings are optional (an older PTX lacks them), so resolve
    // the entry first and decline rather than launch a null handle. Only the
    // dense 16-bit dtypes have that arm; a request on any other dtype is a
    // caller bug and the gate in Matmul is what prevents it.
    const bool f8x8 = g.dtype == GemmDType::kE4M3xE4M3 ||
                      g.dtype == GemmDType::kE5M2xE5M2;
    // The 64x64 geometry rule lives in CudaBridge.hpp (gemm_f8x8_use64); the
    // kernel's separate *_64_swz entries must agree. If those entries are
    // absent (an older embedded PTX), fall back to the 128x64 kernel with the
    // matching grid/smem.
    bool want64 = f8x8 && gemm_f8x8_use64(g.M, g.N, g.K);
    const void *fn = g.swiglu ? m->swiglu_handle(g.dtype, g.act_bf16)
                              : m->gemm_handle(g.dtype, g.trans_b,
                                               g.act_bf16, want64);
    // Older embedded PTX lacks the *_64_swz entries; gemm_handle already fell
    // back to the 128x64 entry in that case, so the launch must use 128x64
    // grid/smem too.
    if (want64 && !m->f8x8_64_handle(g.dtype, g.trans_b)) want64 = false;
    if (!fn) {
        static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
        if (diag)
            fprintf(stderr, "[cuda] no %s%s entry for dtype %d\n",
                    g.act_bf16 ? "bf16 " : "", g.trans_b ? "[N][K]" : "[K][N]",
                    (int)g.dtype);
        return;
    }
    const bool s8x8 = g.dtype == GemmDType::kS8xS8;
    // K tiles per split. Both fp8 entries pick their BK=64 geometry when K is
    // a multiple of 64 (see F8_ENTRY in gemm_f16_swz.cu), so the host's tile
    // count must use the same K tile; every other arm is BK=32.
    const int ktp = f8x8 && (g.K % 64 == 0)
                        ? (g.K / 64) / g.ks
                        : (g.K / kTileK) / g.ks;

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

    // tcgen05 does NOT go here. Two hard reasons, both structural:
    //   * this path (NVX/NV in-command-buffer) is capped at 49152 B dynamic
    //     smem, and the tcgen05 kernel needs 231424 B (5-stage ring + a 64 KiB
    //     epilogue buffer) -- see the libcuda fallback section below;
    //   * these launch infos have no cluster dimension, and the kernel is a
    //     2-SM cta_group::2 cluster. Only cuLaunchKernelEx can express that.
    // The route therefore lives entirely in the libcuda fallback
    // (gemm_tcgen05), which owns its own module and launch.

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

    // Main kernel: grid (N/tile_n, ceil(M/tile_m), ks) with tile_n 128 (64 for
    // fp8 x fp8) and tile_m 128 (64 for fp8 x fp8's 64x64 geometry). When
    // ks > 1 the splits of one output tile serialize inside the epilogue
    // through the per-tile counters in `ws` (the last split resets its
    // counter), so split-K is a single launch -- no reduce kernel and no
    // pipeline barrier between two CUDA launches (the driver does not order
    // those).
    Launch li;
    li.gx = (uint32_t)(g.N / (f8x8 ? kTileNf8 : kTileN));
    li.gy = (uint32_t)((g.M + (want64 ? kTileMf8_64 : kTileM) - 1) /
                       (want64 ? kTileMf8_64 : kTileM));
    li.gz = (uint32_t)g.ks;
    // fp8 x fp8 runs a 4-warp (128-thread) CTA for both tile geometries.
    li.bx = f8x8 ? kThreadsF8x8 : kThreads;
    // The fp8 128x64 walks stage BK=64 when K % 64 == 0 (48 KiB for both
    // layouts); the BK=32 fallback needs 32 KiB for [K][N] and 24 KiB for
    // [N][K]. The 64x64 geometry only runs when K % 64 == 0: 3 stages of
    // 4+4+4 KiB = 36 KiB for [K][N], 4 stages of 4+4 = 32 KiB for [N][K]
    // (3 CTAs/SM). All fit 2 CTAs/SM at 128x64; the 64x64 ones fit 2/3.
    li.smem = f8x8 ? (want64
                          ? (g.trans_b ? kSmemBytesF8x8_64Tb
                                       : kSmemBytesF8x8_64)
                          : ((g.K % 64 == 0) ? kSmemBytesF8x8
                                             : kSmemBytesF8x8Bk32))
              : s8x8   ? kSmemBytesS8x8
              : nib    ? kSmemBytesNvfp4
              : byte   ? kSmemBytesByte
                       : kSmemBytes;
    const bool p12 = s8x8 || f8x8;
    li.param_count = p12 ? 12 : nib ? 13 : byte ? 11 : 10;
    li.params = p12 ? params_s8x8 : nib ? params_nib : byte ? params_byte
                                         : params16;
    m->launch(cmd, fn, li);
}

// ---- decode attention (q_len == 1) ----------------------------------------

bool attn_decode_eligible(VulkanDevice *dev, int Hq, int Hkv, int L, int D) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!dev || !dev->is_support_cuda_kernel_launch()) return false;
    // The kernel is compiled for exactly one head_dim and one GQA group size;
    // a shape outside them would be read at the wrong stride, so refuse rather
    // than approximate. Hq % Hkv == 0 is what makes the group uniform.
    if (D != kAttnD || Hq <= 0 || Hkv <= 0 || L <= 0) return false;
    if (Hq % Hkv != 0 || Hq / Hkv != kAttnRep) {
        if (diag)
            fprintf(stderr, "[cuda] attn decline: rep=%d, kernel built for %d\n",
                    Hkv > 0 ? Hq / Hkv : 0, kAttnRep);
        return false;
    }
    Module *m = module_for(dev);
    if (!m->ok || !m->attn_ok || !m->attn_handle() || !m->attn_combine_handle()) {
        if (diag) fprintf(stderr, "[cuda] attn decline: module ok=%d attn=%d\n",
                          (int)m->ok, (int)m->attn_ok);
        return false;
    }
    return true;
}

bool attn_decode_fp8_available(VulkanDevice *dev) {
    if (!dev || !dev->is_support_cuda_kernel_launch()) return false;
    Module *m = module_for(dev);
    return m->ok && m->attn_ok && m->attn_f8cache_handle() &&
           m->attn_f8ops_handle();
}

bool attn_flash_available(VulkanDevice *dev) {
    if (!dev || !dev->is_support_cuda_kernel_launch()) return false;
    Module *m = module_for(dev);
    return m->ok && m->attn_ok && m->attn_combine_handle() &&
           m->attn_flash_handle() && m->attn_flash_f8c_handle() &&
           m->attn_flash_f8_handle();
}

bool attn_bf16_eligible(VulkanDevice *dev, int Hq, int Hkv, int L, int D) {
    if (!dev || !dev->is_support_cuda_kernel_launch()) return false;
    if (D != kAttnD || Hq <= 0 || Hkv <= 0 || L <= 0) return false;
    // bf16 blob is compiled for REP=1 (MHA).
    if (Hq != Hkv) return false;
    Module *m = module_for(dev);
    return m->ok && m->attn_bf16_ok && m->attn_bf16_handle() != nullptr;
}

bool attn_flash_bf16_available(VulkanDevice *dev) {
    if (!dev || !dev->is_support_cuda_kernel_launch()) return false;
    Module *m = module_for(dev);
    return m->ok && m->attn_bf16_ok && m->attn_bf16_handle() != nullptr;
}

int attn_flash_br() { return kAttnWarps * kAttnFlashM / kAttnRep; }

int attn_flash_br_bf16() { return kAttnWarps * kAttnFlashM; }

int attn_decode_splits(int Hkv, int L, int sms) {
    if (Hkv <= 0 || L <= 0 || sms <= 0) return 1;
    // Aim for TWO workgroups per SM, and never cut a slice below a couple of
    // rows per warp (the kernel walks ATTN_WARPS rows at a time, so a slice
    // shorter than that leaves warps idle every step).
    //
    // Two per SM, not one: the kernel is a streaming reduction with no
    // intra-block pipeline, so a single block per SM stalls on every memory
    // wait. Measured on b3 (RTX 4000 Ada, 48 SMs, 8 KV heads => 96 blocks at
    // this setting), attention GPU time at L = 2048 / 4096 / 8192:
    //   1 block/SM  (splits 6)  0.055  0.175  0.399 ms
    //   2 blocks/SM (splits 12) 0.030  0.042  0.074 ms
    //   4 blocks/SM (splits 24) 0.034  0.044  0.080 ms
    // so the knee is at 2 and going further only adds combine traffic.
    constexpr int kBlocksPerSm = 2;
    constexpr int kMinRowsPerSlice = kAttnWarps * 2;
    const int target = sms * kBlocksPerSm;
    int want = (target + Hkv - 1) / Hkv;
    if (want < 1) want = 1;
    if (want > L / kMinRowsPerSlice) want = L / kMinRowsPerSlice;
    if (want < 1) want = 1;
    return want;
}

int attn_flash_splits(int units, int L, int sms) {
    if (units <= 0 || L <= 0 || sms <= 0) return 1;
    // Explicit split count for A/B tuning (0 / unset = auto).
    static const int env_splits = [] {
        const char *e = std::getenv("VKOP_CUDA_ATTN_FLASH_SPLITS");
        return e ? std::atoi(e) : 0;
    }();
    if (env_splits > 0) return env_splits;
    constexpr int kBlocksPerSm = 1;
    constexpr int kMinRowsPerSlice = 256; // four BC=64 tiles
    const int target = sms * kBlocksPerSm;
    int want = target / units;
    if (want < 1) want = 1;
    if (want > L / kMinRowsPerSlice) want = L / kMinRowsPerSlice;
    if (want < 1) want = 1;
    return want;
}

void attn_decode_f16(VulkanDevice *dev, const AttnDecodeF16 &a,
                     VkCommandBuffer cmd) {
    Module *m = module_for(dev);
    if (!m->ok) return;
    const bool cache_fp8 = a.cache_fp8 != 0;
    const bool f8_ops = !cache_fp8 && a.fp8_operands != 0;
    const bool bf16 = !cache_fp8 && !f8_ops && a.bf16 != 0;
    if (!bf16 && !m->attn_ok) return;
    if (bf16 && !m->attn_bf16_ok) return;
    const void *fn =
        bf16 ? m->attn_bf16_handle()
             : a.flash
                   ? (cache_fp8 ? m->attn_flash_f8c_handle()
                                : f8_ops ? m->attn_flash_f8_handle()
                                         : m->attn_flash_handle())
                   : (cache_fp8 ? m->attn_f8cache_handle()
                                : f8_ops ? m->attn_f8ops_handle()
                                         : m->attn_handle());
    if (!fn) return;
    int splits = a.splits > 0 ? a.splits : 1;
    const int qrows = a.qrows > 0 ? a.qrows : a.S;
    // ONE launch does the whole attention, including the split-K fold when
    // splits > 1 (per-row counters in a.cnt serialize the splits; a second
    // combine launch would not be ordered after this one by the driver).
    // Each workgroup reads the history
    // from the cache/pool and fresh rows (positions >= kv_past) straight from
    // knew/vnew, so nothing waits on an append. One designated workgroup per
    // KV head appends the fresh rows for the next round before the launch
    // completes. Splitting append and attention into two launches is wrong --
    // two CUDA launches recorded into one Vulkan command buffer are NOT ordered
    // by vkCmdPipelineBarrier, and the read raced the append (measured:
    // 3.5e-3 error against a 2e-5 Vulkan baseline).
    //
    // Parameters are scalars, one per kernel parameter, like the GEMM kernels.
    // Passing a by-value struct here hung the GPU.
    uint64_t pq = a.q, pk = a.k, pv = a.v, pout = a.out, ppart = a.part;
    uint64_t pcnt = a.cnt;
    uint64_t pmask = a.mask;
    uint64_t pknew = a.knew, pvnew = a.vnew, ppage = a.page;
    int32_t pHq = a.Hq, pHkv = a.Hkv, pL = a.L, pD = a.D, pHp = a.hpitch;
    int32_t pS = a.S, ppast = a.kv_past;
    int32_t psp = splits, pHasMask = a.has_mask;
    int32_t pvns = a.vnew_stride, pvno = a.vnew_off;
    int32_t pQrows = qrows, pHasCache = a.has_cache, pPaged = a.paged;
    int32_t pQro = a.q_row_off, pQho = a.q_head_off;
    int32_t pKro = a.k_row_off, pKho = a.k_head_off;
    int32_t pVro = a.v_row_off, pVho = a.v_head_off;
    int32_t pYro = a.y_row_off, pYho = a.y_head_off;
    int32_t pCausal = a.causal;
    float psc = a.scale, pvs = a.vscale;
    float pcache = a.cache_scale;
    // Must match the flattened parameter list of the selected entry:
    //   vkop_attn_decode_f16 / _f8 / flash_f16 / flash_f8 (35):
    //     q,k,v,mask,out,part,Hq,Hkv,L,D,hpitch,knew,vnew,S,kv_past,splits,
    //     has_mask,scale,vscale,vnew_stride,vnew_off,page,qrows,has_cache,
    //     q_row_off,q_head_off,k_row_off,k_head_off,v_row_off,v_head_off,
    //     y_row_off,y_head_off,causal,paged,cnt.
    //   ..._f8cache / flash_f16_f8cache (36): the same with cache_scale
    //     inserted after vnew_off.
    const void *params[] = {
        &pq,    &pk,     &pv,     &pmask,  &pout,   &ppart,  &pHq,
        &pHkv,  &pL,     &pD,     &pHp,    &pknew,  &pvnew,  &pS,
        &ppast, &psp,    &pHasMask, &psc,  &pvs,    &pvns,   &pvno,
        &pcache, &ppage, &pQrows, &pHasCache, &pQro, &pQho,  &pKro,
        &pKho,  &pVro,   &pVho,   &pYro,   &pYho,   &pCausal, &pPaged,
        &pcnt};
    // For the 34-parameter entries cache_scale is absent: the parameter list is
    // 1..21 followed by 23..35. Build it as a pointer array skipping index 21.
    const void *params35[35];
    for (int i = 0, j = 0; i < 36; ++i) {
        if (i != 21) params35[j++] = params[i];
    }
    const int nparams = cache_fp8 ? 36 : 35;
    Launch li;
    if (a.flash || bf16) {
        const int br = bf16 ? attn_flash_br_bf16() : attn_flash_br();
        int tiles = (qrows + br - 1) / br;
        if (tiles < 1) tiles = 1;
        li.gx = (uint32_t)(a.Hkv * tiles);
    } else {
        li.gx = (uint32_t)(a.Hkv * qrows);
    }
    li.gy = (uint32_t)splits;
    li.bx = (uint32_t)(kAttnWarps * 32);
    // Zero: the kernel's shared tables are STATIC __shared__, so any dynamic
    // bytes here would be added on top.
    li.smem = 0;
    li.param_count = nparams;
    li.params = cache_fp8 ? params : params35;
    m->launch(cmd, fn, li);
}

// ---- libcuda fallback: public entry ---------------------------------------
//
// Ordering contract: when the op is recording in graph mode the work rides
// foreign_queue_hook (which closes and submits the open Vulkan segment, then
// hands us the timeline value it signalled). When timeline-semaphore interop
// is available the CUDA stream waits on that value (cuWaitExternalSemaphoresAsync),
// runs the kernel, and signals the bridge's own exportable timeline, which the
// hook chains into the next segment -- no host wait and no cuCtxSynchronize.
// Without that interop we host-wait for the segment's value, run to completion
// and return no semaphore, which serializes the fallback against the
// neighbouring Vulkan work. Outside graph mode (no hook) the caller's buffers
// are already idle, so we run and complete synchronously.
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
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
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
    // fp8 x fp8 bf16 row-quant entries (optional, same GEMM module).
    if (s.module_get_function(&f.f8r_qrows, f.module,
                              "vkop_gemm_f8_quant_rows") != 0)
        f.f8r_qrows = nullptr;
    if (s.module_get_function(&f.f8r_gemm, f.module,
                              "vkop_gemm_e4m3x8_bf16_swz") != 0)
        f.f8r_gemm = nullptr;
    if (s.module_get_function(&f.f8r_gemm_sw, f.module,
                              "vkop_gemm_e4m3x8_bf16_swiglu_swz") != 0)
        f.f8r_gemm_sw = nullptr;
    // tcgen05 module: OPTIONAL and independent of the cp.async one above. It is
    // a CUBIN (the PTX JIT rejects tcgen05), so it only exists in a build whose
    // CUDA arch step targeted sm_100a/sm_101a, and it only loads on hardware
    // whose SASS this is. Any failure leaves the three pointers null and the
    // tcgen05 route declines -- the cp.async fallback and every other arm are
    // unaffected.
    if (tcgen05_blob_present()) {
        if (s.module_load_data(&f.tc_module, tcgen05_cubin_data()) == 0) {
            if (s.module_get_function(&f.tc_f16, f.tc_module,
                                      "vkop_tcgen05_gemm_f16_2sm") != 0)
                f.tc_f16 = nullptr;
            // The v25 kernel is dtype-templated at the SASS level? No -- it is
            // fp16-only (Elm = half_t). bf16 has no entry yet, so it stays
            // null and tc_handle() declines it below.
            f.tc_bf16 = nullptr;
        }
    }
    // wgmma module: OPTIONAL like tcgen05 above. 12 entry points, one per
    // (dtype, B layout, tile). Any failure leaves the table null and the route
    // declines; the cp.async fallback and every other arm are unaffected.
    if (wgmma_blob_present()) {
        if (s.module_load_data(&f.wg_module, wgmma_cubin_data()) == 0) {
            static const char *kNames[2][2][3] = {
                {{"vkop_wgmma_f16_64", "vkop_wgmma_f16_64x128",
                  "vkop_wgmma_f16_128"},
                 {"vkop_wgmma_f16_tb_64", "vkop_wgmma_f16_tb_64x128",
                  "vkop_wgmma_f16_tb_128"}},
                {{"vkop_wgmma_bf16_64", "vkop_wgmma_bf16_64x128",
                  "vkop_wgmma_bf16_128"},
                 {"vkop_wgmma_bf16_tb_64", "vkop_wgmma_bf16_tb_64x128",
                  "vkop_wgmma_bf16_tb_128"}}};
            for (int bf = 0; bf < 2; ++bf)
                for (int tb = 0; tb < 2; ++tb)
                    for (int ti = 0; ti < 3; ++ti)
                        if (s.module_get_function(&f.wg_fn[bf][tb][ti],
                                                  f.wg_module,
                                                  kNames[bf][tb][ti]) != 0)
                            f.wg_fn[bf][tb][ti] = nullptr;
            // Small-M transposed entries. An older cubin without them leaves
            // the table null and the small-M route declines to the main tiles.
            static const char *kSmNames[2][2][3] = {
                {{"vkop_wgmma_sm_f16_8", "vkop_wgmma_sm_f16_16",
                  "vkop_wgmma_sm_f16_32"},
                 {"vkop_wgmma_sm_f16_tb_8", "vkop_wgmma_sm_f16_tb_16",
                  "vkop_wgmma_sm_f16_tb_32"}},
                {{"vkop_wgmma_sm_bf16_8", "vkop_wgmma_sm_bf16_16",
                  "vkop_wgmma_sm_bf16_32"},
                 {"vkop_wgmma_sm_bf16_tb_8", "vkop_wgmma_sm_bf16_tb_16",
                  "vkop_wgmma_sm_bf16_tb_32"}}};
            for (int bf = 0; bf < 2; ++bf)
                for (int tb = 0; tb < 2; ++tb)
                    for (int mi = 0; mi < 3; ++mi)
                        if (s.module_get_function(&f.sm_fn[bf][tb][mi],
                                                  f.wg_module,
                                                  kSmNames[bf][tb][mi]) != 0)
                            f.sm_fn[bf][tb][mi] = nullptr;
        }
    }
    // bf16 cache-less flash dbuf module: OPTIONAL and independent of the GEMM
    // module. Prefer the CUBIN when its arch matches this device (ptxas
    // schedules it faster than the driver's PTX JIT), else the PTX blob.
    if (attn_bf16_dbuf_cubin_present() || attn_bf16_dbuf_ptx_present()) {
        const bool want_cubin =
            attn_bf16_dbuf_cubin_present() && attn_bf16_cubin_matches();
        if (want_cubin &&
            s.module_load_data(&f.attn_module,
                               attn_bf16_dbuf_cubin_data()) == 0) {
            f.attn_cubin = true;
        } else if (attn_bf16_dbuf_ptx_present() &&
                   s.module_load_data(&f.attn_module,
                                      (const void *)attn_bf16_dbuf_ptx_text()) ==
                       0) {
            f.attn_cubin = false;
        } else {
            f.attn_module = nullptr;
        }
        if (f.attn_module &&
            s.module_get_function(&f.attn_fn, f.attn_module,
                                  "vkop_attn_flash_bf16") != 0) {
            f.attn_fn = nullptr;
        }
        // Diagnostic only: the module is optional; the NVX route remains.
        if (diag)
            fprintf(stderr, "[cuda] fallback attn module: %s\n",
                    f.attn_fn ? (f.attn_cubin ? "cubin" : "ptx") : "absent");
    }
    // H3 fp8 attention module (row-quant Q/K, tile-transposed quant V, flash
    // attention on m16n8k32 e4m3). Optional; CUBIN when arch matches else PTX.
    if (attn_h3f8_cubin_present() || attn_h3f8_ptx_present()) {
        const bool want_cubin =
            attn_h3f8_cubin_present() && attn_bf16_cubin_matches();
        if (want_cubin &&
            s.module_load_data(&f.h3f8_module, attn_h3f8_cubin_data()) == 0) {
            f.h3f8_cubin = true;
        } else if (attn_h3f8_ptx_present() &&
                   s.module_load_data(&f.h3f8_module,
                                      (const void *)attn_h3f8_ptx_text()) == 0) {
            f.h3f8_cubin = false;
        } else {
            f.h3f8_module = nullptr;
        }
        if (f.h3f8_module) {
            if (s.module_get_function(&f.h3f8_qrows, f.h3f8_module,
                                      "vkop_attn_h3f8_quant_rows") != 0)
                f.h3f8_qrows = nullptr;
            if (s.module_get_function(&f.h3f8_qvtile, f.h3f8_module,
                                      "vkop_attn_h3f8_quant_v_tile") != 0)
                f.h3f8_qvtile = nullptr;
            if (s.module_get_function(&f.h3f8_attn, f.h3f8_module,
                                      "vkop_attn_flash_h3f8") != 0)
                f.h3f8_attn = nullptr;
            // The double-buffered kernel needs 58376 B of dynamic shared
            // memory, over the 49152 B default cap; raise the ceiling up
            // front (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8).
            if (f.h3f8_attn && s.func_set_attr)
                s.func_set_attr(f.h3f8_attn, 8, 58376);
        }
        if (diag)
            fprintf(stderr, "[cuda] fallback h3f8 module: %s (%d/%d/%d)\n",
                    f.h3f8_module ? (f.h3f8_cubin ? "cubin" : "ptx") : "absent",
                    f.h3f8_qrows != nullptr, f.h3f8_qvtile != nullptr,
                    f.h3f8_attn != nullptr);
    }
    f.ready = true;
    g_fallback_created.store(true, std::memory_order_release);
    return &f;
}

// Whether the dbuf attention blob embedded in this build can load here.
bool attn_bf16_dbuf_blob_available() {
    // Prefer the SASS cubin only on an exact compute-capability match (same
    // rule as the NVX bf16 module); otherwise the PTX blob is JIT'd.
    if (attn_bf16_dbuf_cubin_present() && attn_bf16_cubin_matches()) return true;
    return attn_bf16_dbuf_ptx_present();
}
} // namespace

bool attn_bf16_fallback_available(VulkanDevice *dev) {
    if (!fallback_available(dev)) return false;
    if (!attn_bf16_dbuf_blob_available()) return false;
    Fallback *f = fallback_for(dev);
    return f && f->attn_fn != nullptr;
}

// ---- bf16 cache-less flash libcuda fallback (dbuf kernel) -----------------
//
// The cp.async double-buffered + 4/4 warp-staggered MODE 3 flash kernel needs
// 2*FlashShm = 69632 B of dynamic shared memory, over the 49152 B cap of the
// NVX/NV launch route. The libcuda fallback imports the operands' dmabuf fds
// zero-copy and launches the dbuf cubin/PTX on the bridge context with
// cuFuncSetAttribute(8, 69632). Same 35 scalar parameters, grid (Hkv*ceil(
// qrows/128), splits=1, 1), block 256 as the NVX launch.
//
// Scope: only the cache-less bf16 flash shape (no cache, no fp8, D == 128,
// Hq == Hkv, splits == 1). Splits > 1 stays on NVX; so do all fp16/fp8/decode
// routes. Ordering follows gemm_f16_fallback exactly: foreign_queue_hook +
// async timeline handoff in graph mode, synchronous completion (cuCtxSynchronize)
// outside graph mode or when timeline interop is unavailable.
namespace {
constexpr int kAttnDbufSmem = 2 * 34816; // 2 * sizeof(FlashShm)

// Import one operand buffer zero-copy. The fd exports the ROOT allocation, so
// a view's byte offset is added to the returned device pointer (the kernel
// indexes by shape from the base). Returns false on any failure; the caller
// releases whatever was already imported.
bool import_attn_buf(const std::shared_ptr<VulkanBuffer> &b,
                     unsigned long long *devptr, Imported *out, CudaShim &s,
                     bool *present = nullptr) {
    *present = false;
    if (!b) {
        out->devptr = 0;
        return true;
    }
    *present = true;
    try {
        const int fd = b->getMemoryFd();
        if (fd < 0) {
            if (std::getenv("VKOP_CUDA_DIAG"))
                fprintf(stderr, "[cuda] attn import fd<0\n");
            return false;
        }
        // The root allocation's size: a view forwards getMemoryFd to its root,
        // and importing its own smaller logical size would map the fd short.
        auto root = b;
        while (root->parent()) root = root->parent();
        const unsigned long long full =
            (unsigned long long)root->getSize();
        const unsigned long long off =
            (unsigned long long)b->abs_offset();
        const bool ok = cuda_import_fd(fd, full, out, s);
        if (!ok && std::getenv("VKOP_CUDA_DIAG"))
            fprintf(stderr,
                    "[cuda] attn import_shareable failed fd=%d bytes=%llu "
                    "off=%llu\n",
                    fd, full, off);
        close(fd);
        if (!ok) return false;
        *devptr = out->devptr + off;
        return true;
    } catch (const std::exception &e) {
        if (std::getenv("VKOP_CUDA_DIAG"))
            fprintf(stderr, "[cuda] attn import exception: %s\n", e.what());
        return false;
    } catch (...) {
        if (std::getenv("VKOP_CUDA_DIAG"))
            fprintf(stderr, "[cuda] attn import unknown exception\n");
        return false;
    }
}
} // namespace

bool attn_decode_f16_fallback(VulkanDevice *dev, const AttnDecodeF16 &a,
                              VkCommandBuffer) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!fallback_available(dev)) return false;
    // The dbuf kernel's kernel body is MODE 3 bf16 fast_stage; that path is
    // selected only for cache-less bf16 operands with D=128, Hq==Hkv and the
    // standard fresh-row strides (fast_stage checks the alignment itself).
    if (a.bf16 == 0 || a.has_cache != 0 || a.cache_fp8 != 0 ||
        a.fp8_operands != 0 || a.paged != 0 || a.D != kAttnD ||
        a.Hkv <= 0 || a.Hq != a.Hkv || a.L <= 0 || a.qrows <= 0)
        return false;
    if (a.splits != 1) return false;
    if (!a.q_buf || !a.out_buf || !a.k_buf || !a.v_buf) {
        if (diag)
            fprintf(stderr, "[cuda] attn fallback decline: missing buffers\n");
        return false;
    }
    // fast_stage requires contiguous fresh rows (no combined V) and aligned
    // bases/strides; with vnew_stride > 0 the generic staging path runs (and
    // k/v may not be free for the 2x smem kernel). The production H3 shape is
    // the standard [B,H,S,D]/[B,S,H,D] form.
    if (a.vnew_stride > 0 || a.kv_past != 0) return false;
    if ((a.k_head_off & 7) || (a.v_head_off & 7) ||
        (a.k_row_off & 7) || (a.v_row_off & 7))
        return false;
    if (((a.knew | a.vnew) & 15ull) != 0) return false;
    Fallback *f = fallback_for(dev);
    if (!f || !f->attn_fn) {
        if (diag)
            fprintf(stderr, "[cuda] attn fallback decline: no dbuf module\n");
        return false;
    }
    CudaShim &s = cuda_shim();
    void *fn = f->attn_fn;
    const int smem = kAttnDbufSmem;
    const int Hkv = a.Hkv;
    const int qrows = a.qrows;
    const int tiles = (qrows + attn_flash_br_bf16() - 1) / attn_flash_br_bf16();
    const unsigned gx = (unsigned)(Hkv * (tiles > 0 ? tiles : 1));
    const unsigned bx = (unsigned)(kAttnWarps * 32);

    // Mirrors attn_decode_f16's scalar parameters. nparams == 35 (no cache
    // scale: the bf16 entry is cache-less). The k/v slots are zero (cache-less
    // MODE 3 reads knew/vnew only); the q/knew/vnew/out/mask pointers are the
    // imported CUDA addresses.
    auto run = [&](bool async, VkSemaphore after, uint64_t after_val,
                   VkSemaphore *out_done, uint64_t *out_val) -> bool {
        std::lock_guard<std::mutex> lk(f->mu);
        if (s.ctx_set_current(f->ctx) != 0) return false;
        reclaim_pending(*f, s);
        bound_pending(*f, s);
        auto ti0 = std::chrono::steady_clock::now();

        // Import Q, out, mask (optional), knew, vnew. Imported[] is kept in
        // the Pending record until the completion event fires; on any failure
        // below each already-mapped entry is released.
        Imported imp[5];
        unsigned long long p[5] = {0, 0, 0, 0, 0};
        bool present[5] = {false, false, false, false, false};
        const std::shared_ptr<VulkanBuffer> bufs[5] = {
            a.q_buf, a.out_buf, a.mask_buf, a.k_buf, a.v_buf};
        bool ok = true;
        for (int i = 0; i < 5; ++i) {
            if (!import_attn_buf(bufs[i], &p[i], &imp[i], s, &present[i])) {
                ok = false;
                // Release the ones imported so far (only those with va set).
                break;
            }
        }
        // has_mask must have a real buffer; a mask with mask_causal skipped is
        // has_mask=0 and mask_buf null.
        if (ok && a.has_mask != 0 && !present[2]) ok = false;
        if (!ok) {
            for (int i = 0; i < 5; ++i) cuda_release(imp[i], s);
            if (diag)
                fprintf(stderr, "[cuda] attn fallback decline: dmabuf import\n");
            return false;
        }
        auto release_all = [&]() {
            for (int i = 0; i < 5; ++i) cuda_release(imp[i], s);
        };
        void *ev = nullptr;
        void *after_ext = nullptr;
        bool enqueued = false;
        auto cleanup = [&]() {
            if (async && enqueued && s.stream_synchronize)
                s.stream_synchronize(f->stream);
            if (ev && s.event_destroy) {
                s.event_destroy(ev);
                ev = nullptr;
            }
            if (after_ext && s.destroy_external_semaphore) {
                s.destroy_external_semaphore(after_ext);
                after_ext = nullptr;
            }
            release_all();
        };
        if (async) {
            // CU_EVENT_DISABLE_TIMING = 2.
            if (!s.event_create || s.event_create(&ev, 2) != 0 || !ev) {
                cleanup();
                return false;
            }
            if (after != VK_NULL_HANDLE && after_val != 0) {
                const int afd =
                    export_semaphore_fd(dev->getLogicalDevice(), after);
                if (afd < 0 || !cuda_import_sem_fd(afd, s, &after_ext)) {
                    if (afd >= 0) close(afd);
                    cleanup();
                    return false;
                }
            }
        }

        // Function attribute: raise the dynamic smem ceiling to 69632.
        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8.
        s.func_set_attr(fn, 8, smem);

        uint64_t pq = p[0], pk = 0, pv = 0, pmask = p[2], pout = p[1],
                 ppart = 0, pcnt = 0;
        uint64_t pknew = p[3], pvnew = p[4], ppage = 0;
        int32_t pHq = a.Hq, pHkv = a.Hkv, pL = a.L, pD = a.D, pHp = 0;
        int32_t pS = a.S, ppast = 0;
        int32_t psp = 1, pHasMask = a.has_mask;
        int32_t pvns = a.vnew_stride, pvno = a.vnew_off;
        int32_t pQrows = qrows, pHasCache = 0, pPaged = 0;
        int32_t pQro = a.q_row_off, pQho = a.q_head_off;
        int32_t pKro = a.k_row_off, pKho = a.k_head_off;
        int32_t pVro = a.v_row_off, pVho = a.v_head_off;
        int32_t pYro = a.y_row_off, pYho = a.y_head_off;
        int32_t pCausal = a.causal;
        float psc = a.scale, pvs = a.vscale;
        // Exactly the 35-parameter flattened list of vkop_attn_flash_bf16
        // (cache_scale absent; see attn_decode_f16's comment).
        void *params[35] = {
            &pq,    &pk,     &pv,     &pmask,  &pout,   &ppart,  &pHq,
            &pHkv,  &pL,     &pD,     &pHp,    &pknew,  &pvnew,  &pS,
            &ppast, &psp,    &pHasMask, &psc,  &pvs,    &pvns,   &pvno,
            &ppage, &pQrows, &pHasCache, &pQro, &pQho,   &pKro,   &pKho,
            &pVro,  &pVho,   &pYro,   &pYho,   &pCausal, &pPaged, &pcnt};

        if (async && after_ext) {
            enqueued = true;
            if (!cuda_wait_sem(after_ext, after_val, f->stream, s)) {
                cleanup();
                return false;
            }
        }
        auto tl0 = std::chrono::steady_clock::now();
        int lr = s.launch(fn, gx, 1, 1, bx, 1, 1, smem,
                          async ? f->stream : nullptr, params, 0);
        if (lr != 0) {
            cleanup();
            if (diag)
                fprintf(stderr,
                        "[cuda] attn fallback launch failed %d (smem=%d)\n", lr,
                        smem);
            return false;
        }
        if (async) {
            enqueued = true;
            const uint64_t next = f->done_val + 1;
            if (!cuda_signal_sem(f->done_ext, next, f->stream, s)) {
                cleanup();
                return false;
            }
            f->done_val = next;
            if (s.event_record(ev, f->stream) != 0) {
                cleanup();
                return false;
            }
            Fallback::Pending pend;
            pend.event = ev;
            for (int i = 0; i < 5; ++i) {
                pend.imp[i] = imp[i];
                pend.bufs[i] = bufs[i];
            }
            pend.after_ext = after_ext;
            f->pending.push_back(std::move(pend));
            if (out_done) *out_done = f->done_sem->getSemaphore();
            if (out_val) *out_val = next;
            if (diag) {
                const double imp_ms =
                    std::chrono::duration<double, std::milli>(tl0 - ti0)
                        .count();
                fprintf(stderr,
                        "[cuda] attn fallback bf16 Hq=%d qrows=%d L=%d "
                        "smem=%d: async enqueue import %.3f ms\n",
                        a.Hq, qrows, a.L, smem, imp_ms);
            }
            return true;
        }
        s.ctx_synchronize();
        if (diag) {
            const double kern =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tl0)
                    .count();
            const double imp_ms =
                std::chrono::duration<double, std::milli>(tl0 - ti0).count();
            const double flops =
                4.0 * (double)a.Hq * (double)qrows * (double)a.L * (double)a.D;
            fprintf(stderr,
                    "[cuda] attn fallback bf16 Hq=%d qrows=%d L=%d smem=%d: "
                    "import %.3f ms, kernel %.3f ms %.1f TF/s\n",
                    a.Hq, qrows, a.L, smem, imp_ms, kern,
                    flops / kern / 1e9);
        }
        release_all();
        return true;
    };

    auto host_wait = [&](VkSemaphore after, uint64_t after_val) {
        if (after != VK_NULL_HANDLE && after_val != 0) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &after;
            wi.pValues = &after_val;
            vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
        }
    };

    bool done = false;
    if (VulkanCommandBuffer::foreign_queue_hook) {
        bool async = false;
        {
            std::lock_guard<std::mutex> lk(f->mu);
            if (s.ctx_set_current(f->ctx) == 0) async = ensure_async(*f, dev, s);
        }
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done_sem,
                uint64_t *done_val) {
                *done_sem = VK_NULL_HANDLE;
                *done_val = 0;
                if (async) {
                    VkSemaphore ds = VK_NULL_HANDLE;
                    uint64_t dv = 0;
                    if (run(true, after, after_val, &ds, &dv)) {
                        *done_sem = ds;
                        *done_val = dv;
                        done = true;
                        return;
                    }
                    host_wait(after, after_val);
                    done = false;
                    return;
                }
                host_wait(after, after_val);
                done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
            });
    } else {
        done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
    }
    return done;
}

// ---- H3 fp8 self-attention: three ordered launches on the fallback stream ---
namespace {
// Host constants that must match attn_flash_h3f8.cu.
constexpr int kH3F8Br = 128;
constexpr int kH3F8Bc = 64;
constexpr int kH3F8Threads = 256;
constexpr int kH3F8Shm = 58376; // H3F8_SHM_BYTES (sQ + 2 KV buffers + sP + scales)
constexpr int kH3F8QuantThreads = 256;
} // namespace

bool attn_h3f8_available(VulkanDevice *dev) {
    if (!fallback_available(dev)) return false;
    if (!attn_h3f8_cubin_present() && !attn_h3f8_ptx_present()) return false;
    Fallback *f = fallback_for(dev);
    return f && f->h3f8_qrows && f->h3f8_qvtile && f->h3f8_attn;
}

bool attn_h3f8_fallback(VulkanDevice *dev, const AttnH3F8 &a,
                        VkCommandBuffer) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!fallback_available(dev)) return false;
    if (a.H <= 0 || a.S <= 0 || a.S_stride <= 0 || a.rot < 0) return false;
    if (!a.q_buf || !a.k_buf || !a.v_buf || !a.out_buf || !a.qb_buf ||
        !a.kb_buf || !a.vtb_buf || !a.sq_buf || !a.sk_buf || !a.svt_buf)
        return false;
    Fallback *f = fallback_for(dev);
    if (!f || !f->h3f8_qrows || !f->h3f8_qvtile || !f->h3f8_attn) return false;
    CudaShim &s = cuda_shim();
    const int H = a.H, S = a.S;
    const int ntiles = (S + kH3F8Bc - 1) / kH3F8Bc;

    auto run = [&](bool async, VkSemaphore after, uint64_t after_val,
                   VkSemaphore *out_done, uint64_t *out_val) -> bool {
        std::lock_guard<std::mutex> lk(f->mu);
        if (s.ctx_set_current(f->ctx) != 0) return false;
        reclaim_pending(*f, s);
        bound_pending(*f, s);
        auto ti0 = std::chrono::steady_clock::now();

        // Import the ten buffers: 0 Q, 1 K, 2 V, 3 out, 4 qb, 5 kb, 6 vtb,
        // 7 sq, 8 sk, 9 svt.
        Imported imp[10];
        unsigned long long p[10] = {0};
        bool present[10] = {false};
        const std::shared_ptr<VulkanBuffer> bufs[10] = {
            a.q_buf,   a.k_buf,   a.v_buf,   a.out_buf, a.qb_buf,
            a.kb_buf,  a.vtb_buf, a.sq_buf,  a.sk_buf,  a.svt_buf};
        bool ok = true;
        for (int i = 0; i < 10; ++i) {
            if (!import_attn_buf(bufs[i], &p[i], &imp[i], s, &present[i])) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (int i = 0; i < 10; ++i) cuda_release(imp[i], s);
            if (diag)
                fprintf(stderr, "[cuda] h3f8 decline: dmabuf import\n");
            return false;
        }
        auto release_all = [&]() {
            for (int i = 0; i < 10; ++i) cuda_release(imp[i], s);
        };
        void *ev = nullptr;
        void *after_ext = nullptr;
        bool enqueued = false;
        auto cleanup = [&]() {
            if (async && enqueued && s.stream_synchronize)
                s.stream_synchronize(f->stream);
            if (ev && s.event_destroy) {
                s.event_destroy(ev);
                ev = nullptr;
            }
            if (after_ext && s.destroy_external_semaphore) {
                s.destroy_external_semaphore(after_ext);
                after_ext = nullptr;
            }
            release_all();
        };
        if (async) {
            if (!s.event_create || s.event_create(&ev, 2) != 0 || !ev) {
                cleanup();
                return false;
            }
            if (after != VK_NULL_HANDLE && after_val != 0) {
                const int afd =
                    export_semaphore_fd(dev->getLogicalDevice(), after);
                if (afd < 0 || !cuda_import_sem_fd(afd, s, &after_ext)) {
                    if (afd >= 0) close(afd);
                    cleanup();
                    return false;
                }
            }
        }
        void *stream = async ? f->stream : nullptr;
        if (async && after_ext) {
            enqueued = true;
            if (!cuda_wait_sem(after_ext, after_val, f->stream, s)) {
                cleanup();
                return false;
            }
        }

        // ---- 1a. quantize Q rows ----
        {
            uint64_t psrc = p[0], pdst = p[4], psc = p[7];
            int32_t pS = S, pH = H, prot = a.rot;
            void *params[] = {&psrc, &pdst, &psc, &pS, &pH, &prot};
            int lr = s.launch(f->h3f8_qrows, (uint32_t)S, (uint32_t)H, 1, 32,
                              1, 1, 0, stream, params, 0);
            if (lr != 0) {
                cleanup();
                if (diag) fprintf(stderr, "[cuda] h3f8 qrows(Q) launch %d\n", lr);
                return false;
            }
        }
        // ---- 1b. quantize K rows ----
        {
            uint64_t psrc = p[1], pdst = p[5], psc = p[8];
            int32_t pS = S, pH = H, prot = a.rot;
            void *params[] = {&psrc, &pdst, &psc, &pS, &pH, &prot};
            int lr = s.launch(f->h3f8_qrows, (uint32_t)S, (uint32_t)H, 1, 32,
                              1, 1, 0, stream, params, 0);
            if (lr != 0) {
                cleanup();
                if (diag) fprintf(stderr, "[cuda] h3f8 qrows(K) launch %d\n", lr);
                return false;
            }
        }
        // ---- 2. quantize V tile-transposed ----
        {
            uint64_t psrc = p[2], pdst = p[6], psvt = p[9];
            int32_t pS = S, pH = H, pstr = a.S_stride;
            void *params[] = {&psrc, &pdst, &psvt, &pS, &pH, &pstr};
            int lr = s.launch(f->h3f8_qvtile, (uint32_t)ntiles, (uint32_t)H, 1,
                              kH3F8QuantThreads, 1, 1, 0, stream, params, 0);
            if (lr != 0) {
                cleanup();
                if (diag) fprintf(stderr, "[cuda] h3f8 qvtile launch %d\n", lr);
                return false;
            }
        }
        // ---- 3. attention ----
        {
            uint64_t pq = p[4], pk = p[5], pv = p[6], pout = p[3];
            uint64_t psq = p[7], psk = p[8], psvt = p[9];
            int32_t pH = H, pL = S, pqr = S, pstr = a.S_stride;
            float psc = a.scale;
            void *params[] = {&pq,   &pk,   &pv,  &psq, &psk, &psvt,
                              &pout, &pH,   &pL,  &pqr, &pstr, &psc};
            const int grid = H * ((S + kH3F8Br - 1) / kH3F8Br);
            int lr = s.launch(f->h3f8_attn, (uint32_t)grid, 1, 1, kH3F8Threads,
                              1, 1, kH3F8Shm, stream, params, 0);
            if (lr != 0) {
                cleanup();
                if (diag) fprintf(stderr, "[cuda] h3f8 attn launch %d\n", lr);
                return false;
            }
        }
        if (async) {
            enqueued = true;
            const uint64_t next = f->done_val + 1;
            if (!cuda_signal_sem(f->done_ext, next, f->stream, s)) {
                cleanup();
                return false;
            }
            f->done_val = next;
            if (s.event_record(ev, f->stream) != 0) {
                cleanup();
                return false;
            }
            Fallback::Pending pend;
            pend.event = ev;
            for (int i = 0; i < 10; ++i) {
                pend.imp[i] = imp[i];
                pend.bufs[i] = bufs[i];
            }
            pend.after_ext = after_ext;
            f->pending.push_back(std::move(pend));
            if (out_done) *out_done = f->done_sem->getSemaphore();
            if (out_val) *out_val = next;
            if (diag) {
                const double imp_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - ti0)
                                          .count();
                fprintf(stderr,
                        "[cuda] h3f8 H=%d S=%d rot=%d: async enqueue import "
                        "%.3f ms\n", H, S, a.rot, imp_ms);
            }
            return true;
        }
        s.ctx_synchronize();
        if (diag) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - ti0)
                                  .count();
            fprintf(stderr, "[cuda] h3f8 H=%d S=%d rot=%d: %.3f ms\n", H, S,
                    a.rot, ms);
        }
        release_all();
        return true;
    };

    bool done = false;
    if (VulkanCommandBuffer::foreign_queue_hook) {
        bool async = false;
        {
            std::lock_guard<std::mutex> lk(f->mu);
            if (s.ctx_set_current(f->ctx) == 0) async = ensure_async(*f, dev, s);
        }
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done_sem,
                uint64_t *done_val) {
                *done_sem = VK_NULL_HANDLE;
                *done_val = 0;
                if (async) {
                    VkSemaphore ds = VK_NULL_HANDLE;
                    uint64_t dv = 0;
                    if (run(true, after, after_val, &ds, &dv)) {
                        *done_sem = ds;
                        *done_val = dv;
                        done = true;
                        return;
                    }
                    // Fall back to a synchronous run: wait for the Vulkan side
                    // first, then complete the CUDA work before returning.
                    VkSemaphoreWaitInfo wi{};
                    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                    wi.semaphoreCount = 1;
                    wi.pSemaphores = &after;
                    wi.pValues = &after_val;
                    vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
                    done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
                    return;
                }
                if (after != VK_NULL_HANDLE && after_val != 0) {
                    VkSemaphoreWaitInfo wi{};
                    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                    wi.semaphoreCount = 1;
                    wi.pSemaphores = &after;
                    wi.pValues = &after_val;
                    vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
                }
                done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
            });
    } else {
        done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
    }
    return done;
}

// ---- fp8 x fp8 bf16 row-quant GEMM (--matmul-quant fp8row448) ------------
namespace {
constexpr int kF8QuantThreads = 256;
} // namespace

bool gemm_f8x8_bf16_available(VulkanDevice *dev) {
    if (!fallback_available(dev)) return false;
    Fallback *f = fallback_for(dev);
    return f && f->f8r_qrows && f->f8r_gemm && f->f8r_gemm_sw;
}

bool gemm_f8x8_bf16_fallback(VulkanDevice *dev, const GemmF16 &g,
                             VkCommandBuffer) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!g.fp8_row) return false;
    if (!fallback_available(dev)) return false;
    if (g.M <= 0 || g.N <= 0 || g.K <= 0 || g.ks < 1 || g.ks > 4) return false;
    if (g.N % kTileNf8 != 0 || g.K % 32 != 0 || g.trans_b) return false;
    if (!g.a_buf || !g.b_buf || !g.c_buf || !g.scale_buf || !g.a_fp8_buf ||
        !g.row_scale_buf)
        return false;
    if (g.ks > 1 && !g.ws) return false;
    Fallback *f = fallback_for(dev);
    if (!f || !f->f8r_qrows || !f->f8r_gemm || !f->f8r_gemm_sw) return false;
    void *fn = g.swiglu ? f->f8r_gemm_sw : f->f8r_gemm;
    const int smem = g.K % 64 == 0 ? kSmemBytesF8x8 : kSmemBytesF8x8Bk32;
    // KTP floor: the kernel's splitk_range adds one tile to the first
    // (K/bk) % KS splits. The BK is 64 when K % 64 == 0, else 32.
    const int bk = g.K % 64 == 0 ? 64 : 32;
    const int ktp = (g.K / bk) / g.ks;
    CudaShim &s = cuda_shim();

    auto run = [&](bool async, VkSemaphore after, uint64_t after_val,
                   VkSemaphore *out_done, uint64_t *out_val) -> bool {
        std::lock_guard<std::mutex> lk(f->mu);
        if (s.ctx_set_current(f->ctx) != 0) return false;
        reclaim_pending(*f, s);
        bound_pending(*f, s);
        auto ti0 = std::chrono::steady_clock::now();
        // Buffers: 0 A(bf16), 1 B(fp8), 2 C(bf16), 3 scale(N), 4 ws,
        // 5 a_fp8 scratch, 6 row_scale scratch.
        const std::shared_ptr<VulkanBuffer> bufs[7] = {
            g.a_buf, g.b_buf, g.c_buf, g.scale_buf, g.ws_buf,
            g.a_fp8_buf, g.row_scale_buf};
        Imported imp[7];
        unsigned long long p[7] = {0};
        bool present[7] = {false};
        bool ok = true;
        for (int i = 0; i < 7; ++i) {
            if (!import_attn_buf(bufs[i], &p[i], &imp[i], s, &present[i])) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (int i = 0; i < 7; ++i) cuda_release(imp[i], s);
            if (diag) fprintf(stderr, "[cuda] f8row decline: dmabuf import\n");
            return false;
        }
        auto release_all = [&]() {
            for (int i = 0; i < 7; ++i) cuda_release(imp[i], s);
        };
        void *ev = nullptr;
        void *after_ext = nullptr;
        bool enqueued = false;
        auto cleanup = [&]() {
            if (async && enqueued && s.stream_synchronize)
                s.stream_synchronize(f->stream);
            if (ev && s.event_destroy) {
                s.event_destroy(ev);
                ev = nullptr;
            }
            if (after_ext && s.destroy_external_semaphore) {
                s.destroy_external_semaphore(after_ext);
                after_ext = nullptr;
            }
            release_all();
        };
        if (async) {
            if (!s.event_create || s.event_create(&ev, 2) != 0 || !ev) {
                cleanup();
                return false;
            }
            if (after != VK_NULL_HANDLE && after_val != 0) {
                const int afd =
                    export_semaphore_fd(dev->getLogicalDevice(), after);
                if (afd < 0 || !cuda_import_sem_fd(afd, s, &after_ext)) {
                    if (afd >= 0) close(afd);
                    cleanup();
                    return false;
                }
            }
        }
        void *stream = async ? f->stream : nullptr;
        if (async && after_ext) {
            enqueued = true;
            if (!cuda_wait_sem(after_ext, after_val, f->stream, s)) {
                cleanup();
                return false;
            }
        }
        // ---- 1. row-wise E4M3 quantize of the bf16 activation ----
        {
            uint64_t psrc = p[0], pdst = p[5], psc = p[6];
            int32_t pM = g.M, pK = g.K;
            void *params[] = {&psrc, &pdst, &psc, &pM, &pK};
            int lr = s.launch(f->f8r_qrows, (uint32_t)g.M, 1, 1,
                              kF8QuantThreads, 1, 1, 0, stream, params, 0);
            if (lr != 0) {
                cleanup();
                if (diag) fprintf(stderr, "[cuda] f8row quant launch %d\n", lr);
                return false;
            }
        }
        // ---- 2. fp8 x fp8 GEMM (bf16 output, optional swiglu) ----
        {
            uint64_t pa = p[5], pb = p[1], pws = p[4], pc = p[2];
            uint64_t psc = p[3], prs = p[6];
            int32_t pM = g.M, pN = g.N, pK = g.K, pKTP = ktp,
                    pKS = g.ks, pL2 = g.l2swiz;
            void *params[] = {&pa,  &pb,  &pws, &pc,   &psc, &prs,
                              &pM,  &pN,  &pK,  &pKTP, &pKS, &pL2};
            const unsigned gx = (unsigned)(g.N / kTileNf8);
            const unsigned gy = (unsigned)((g.M + kTileM - 1) / kTileM);
            int lr = s.launch(fn, gx, gy, (unsigned)g.ks, kThreadsF8x8, 1, 1,
                              smem, stream, params, 0);
            if (lr != 0) {
                cleanup();
                if (diag) fprintf(stderr, "[cuda] f8row gemm launch %d\n", lr);
                return false;
            }
        }
        if (async) {
            enqueued = true;
            const uint64_t next = f->done_val + 1;
            if (!cuda_signal_sem(f->done_ext, next, f->stream, s)) {
                cleanup();
                return false;
            }
            f->done_val = next;
            if (s.event_record(ev, f->stream) != 0) {
                cleanup();
                return false;
            }
            Fallback::Pending pend;
            pend.event = ev;
            for (int i = 0; i < 7; ++i) {
                pend.imp[i] = imp[i];
                pend.bufs[i] = bufs[i];
            }
            pend.after_ext = after_ext;
            f->pending.push_back(std::move(pend));
            if (out_done) *out_done = f->done_sem->getSemaphore();
            if (out_val) *out_val = next;
            if (diag) {
                const double imp_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - ti0)
                                          .count();
                fprintf(stderr,
                        "[cuda] f8row M=%d N=%d K=%d sw=%d ks=%d: async "
                        "enqueue import %.3f ms\n",
                        g.M, g.N, g.K, (int)g.swiglu, g.ks, imp_ms);
            }
            return true;
        }
        s.ctx_synchronize();
        if (diag) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - ti0)
                                  .count();
            fprintf(stderr,
                    "[cuda] f8row M=%d N=%d K=%d sw=%d ks=%d: %.3f ms\n", g.M,
                    g.N, g.K, (int)g.swiglu, g.ks, ms);
        }
        release_all();
        return true;
    };

    bool done = false;
    if (VulkanCommandBuffer::foreign_queue_hook) {
        bool async = false;
        {
            std::lock_guard<std::mutex> lk(f->mu);
            if (s.ctx_set_current(f->ctx) == 0) async = ensure_async(*f, dev, s);
        }
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done_sem,
                uint64_t *done_val) {
                *done_sem = VK_NULL_HANDLE;
                *done_val = 0;
                if (async) {
                    VkSemaphore ds = VK_NULL_HANDLE;
                    uint64_t dv = 0;
                    if (run(true, after, after_val, &ds, &dv)) {
                        *done_sem = ds;
                        *done_val = dv;
                        done = true;
                        return;
                    }
                    VkSemaphoreWaitInfo wi{};
                    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                    wi.semaphoreCount = 1;
                    wi.pSemaphores = &after;
                    wi.pValues = &after_val;
                    vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
                    done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
                    return;
                }
                if (after != VK_NULL_HANDLE && after_val != 0) {
                    VkSemaphoreWaitInfo wi{};
                    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                    wi.semaphoreCount = 1;
                    wi.pSemaphores = &after;
                    wi.pValues = &after_val;
                    vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
                }
                done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
            });
    } else {
        done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
    }
    return done;
}
//
// Runs on the libcuda fallback context, not in a Vulkan command buffer: the
// kernel needs 231424 B of dynamic smem (5-stage mainloop ring + a 64 KiB
// epilogue buffer) and a 2-SM cta_group::2 cluster, and neither is expressible
// through vkCmdCudaLaunchKernelNV / vkCmdCuLaunchKernelNVX (48 KiB smem cap, no
// cluster dimension). cuLaunchKernelEx has both.
//
// OPERAND CONTRACT -- this is the part that silently corrupts if it is wrong,
// because the kernel indexes B as [N][K] while every other arm here takes
// [K][N]:
//   A: [M][K], K-fast  (row-major, ld = K)
//   B: [N][K], K-fast  (transB == 1 / the checkpoint's own Linear layout)
//   D: [M][N], N-fast  (row-major, ld = N)
// The kernel's TMA boxes are fixed: A {fast=K:64, slow=M:128}, B {fast=K:64,
// slow=N:128}, D {fast=N:64, slow=M:128}, all SWIZZLE_128B except D (NONE).
// A [K][N] B would encode without error and compute a different GEMM, which is
// why trans_b is required rather than optional on this route.
namespace {

// The two CUDA structures cuLaunchKernelEx needs, mirrored field-for-field.
// cuda.h is deliberately not included in this library (the NVX path must build
// without the toolkit), and these layouts are stable ABI.
struct CuLaunchAttrValue {
    // Only the clusterDim member (offset 0 of the union) is used, but the union
    // must be the full size of CUlaunchAttributeValue (64 bytes) so the
    // attribute array strides correctly.
    struct {
        unsigned x, y, z;
    } clusterDim;
    unsigned char rest[64 - 12];
};
struct CuLaunchAttr {
    int id;      // CUlaunchAttributeID
    char pad[4]; // id is 4 bytes, padded to 8
    CuLaunchAttrValue value;
};
struct CuLaunchConfig {
    unsigned gridDimX, gridDimY, gridDimZ;
    unsigned blockDimX, blockDimY, blockDimZ;
    unsigned sharedMemBytes;
    void *hStream;
    CuLaunchAttr *attrs;
    unsigned numAttrs;
};
constexpr int kCuLaunchAttrClusterDim = 4;

// Dynamic smem the tcgen05 kernel is built with (NSTAGES=5 in CMake):
//   5 stages * 32 KiB (one CTA's A+B halves) + 64 KiB epilogue buffer + 2 KiB
//   slack for the 1 KiB smem-base realignment = 231424 B.
// Must match the -DNSTAGES in the CMake cubin rule AND the kernel's own
// kSmemFor self-check: passing less makes the kernel return immediately (it
// refuses rather than writing past the end of dynamic shared memory).
constexpr int kTcgen05SmemBytes = 5 * 32768 + 65536 + 2048;

// Max cluster count for this launch. One cluster is a 2-SM pair, so the SM
// count bounds it: nsm/2. The SM count is a CUDA concept absent from
// VkPhysicalDeviceProperties2, so it comes from libcuda; without that query the
// Thor constant is a safe guess. Which count <= max to launch for a shape is
// tcgen05_clusters_for (pure arithmetic, tested in MatMulTest).
int tcgen05_max_clusters() {
    CudaShim &s = cuda_shim();
    int nsm = 0;
    // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16. Ordinal 0: the fallback
    // context gemm_tcgen05 launches into was created on device 0, so the
    // attribute must come from the same device.
    return (s.get_attr && s.get_attr(&nsm, 16, 0) == 0 && nsm >= 2) ? nsm / 2
                                                                   : 7;
}
} // namespace

bool gemm_tcgen05(VulkanDevice *dev, const GemmF16 &g) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!tcgen05_available(dev))
        return false;
    // Dense 16-bit, [N][K] B, exact tiles. The kernel has no M/N tail and no
    // split-K, and its B map is [N][K] only -- see the operand contract above.
    if (g.ks != 1 || !g.trans_b || g.dtype != GemmDType::kF16)
        return false;
    if (!gemm_tcgen05_eligible(g.M, g.N, g.K))
        return false;
    if (!g.a_buf || !g.b_buf || !g.c_buf)
        return false;
    Fallback *f = fallback_for(dev);
    if (!f || !f->tc_f16)
        return false;
    CudaShim &s = cuda_shim();

    // Run on the bridge context. `async` enqueues on f->stream after a CUDA
    // wait on the exported `after` timeline, and signals f->done_ext for the
    // hook to chain into the next Vulkan segment; imports and buffer
    // references stay in f->pending until the completion event fires. The
    // synchronous form (outside graph mode, or when async interop is missing)
    // blocks on the context so the caller sees the result on return.
    auto run = [&](bool async, VkSemaphore after, uint64_t after_val,
                   VkSemaphore *out_done, uint64_t *out_val) -> bool {
        std::lock_guard<std::mutex> lk(f->mu);
        if (s.ctx_set_current(f->ctx) != 0)
            return false;
        reclaim_pending(*f, s);
        bound_pending(*f, s);

        // Import the three operands zero-copy (same dmabuf path as the
        // cp.async fallback). Sizes are the FULL logical extents: A is M*K
        // halves with A [M][K] row-major, B is N*K halves with B [N][K]
        // row-major, D is M*N.
        Imported ia, ib, ic;
        const int fda = g.a_buf->getMemoryFd();
        const int fdb = g.b_buf->getMemoryFd();
        const int fdc = g.c_buf->getMemoryFd();
        bool ok = fda >= 0 && fdb >= 0 && fdc >= 0 &&
                  cuda_import_fd(fda,
                                 (unsigned long long)(size_t)g.M * g.K * 2,
                                 &ia, s) &&
                  cuda_import_fd(fdb,
                                 (unsigned long long)(size_t)g.N * g.K * 2,
                                 &ib, s) &&
                  cuda_import_fd(fdc,
                                 (unsigned long long)(size_t)g.M * g.N * 2,
                                 &ic, s);
        if (fda >= 0) close(fda);
        if (fdb >= 0) close(fdb);
        if (fdc >= 0) close(fdc);
        if (!ok) {
            cuda_release(ia, s);
            cuda_release(ib, s);
            cuda_release(ic, s);
            return false;
        }
        auto release_all = [&]() {
            cuda_release(ia, s);
            cuda_release(ib, s);
            cuda_release(ic, s);
        };

        // Tensor maps. CU_TENSOR_MAP_DATA_TYPE_FLOAT16 = 6,
        // SWIZZLE_128B = 3, SWIZZLE_NONE = 0, L2 promotion 128B = 2.
        // The DMA-box geometry mirrors the kernel's TMA calls exactly; a
        // mismatch here is silent (the copy succeeds and lands in the wrong
        // place).
        CuTensorMap ta{}, tb{}, td{};
        unsigned st[2] = {1, 1};
        bool enc_ok = false;
        if (s.encode) {
            unsigned long long ga[2] = {(unsigned long long)g.K,
                                        (unsigned long long)g.M};
            unsigned long long sa[1] = {(unsigned long long)g.K * 2};
            unsigned ba[2] = {64u, 128u}; // {fast=K:64, slow=M:128}
            unsigned long long gb[2] = {(unsigned long long)g.K,
                                        (unsigned long long)g.N};
            unsigned long long sb[1] = {(unsigned long long)g.K * 2};
            unsigned bb[2] = {64u, 128u}; // {fast=K:64, slow=N:128}
            unsigned long long gd[2] = {(unsigned long long)g.N,
                                        (unsigned long long)g.M};
            unsigned long long sd[1] = {(unsigned long long)g.N * 2};
            unsigned bd[2] = {64u, 128u}; // {fast=N:64, slow=M:128}
            enc_ok =
                s.encode(&ta, 6, 2, (void *)ia.devptr, ga, sa, ba, st, 0, 3,
                         2, 0) == 0 &&
                s.encode(&tb, 6, 2, (void *)ib.devptr, gb, sb, bb, st, 0, 3,
                         2, 0) == 0 &&
                s.encode(&td, 6, 2, (void *)ic.devptr, gd, sd, bd, st, 0, 0,
                         2, 0) == 0;
        }
        if (!enc_ok) {
            release_all();
            if (diag)
                fprintf(stderr,
                        "[cuda] tcgen05 decline: tensor-map encode failed\n");
            return false;
        }

        // Async state that must be unwound on any error. `enqueued` means a
        // stream operation (the wait or the launch) was submitted, so the
        // stream must drain before the imported handles are unmap/destroyed.
        void *ev = nullptr;
        void *after_ext = nullptr;
        bool enqueued = false;
        auto cleanup = [&]() {
            if (async && enqueued && s.stream_synchronize)
                s.stream_synchronize(f->stream);
            if (ev && s.event_destroy) {
                s.event_destroy(ev);
                ev = nullptr;
            }
            if (after_ext && s.destroy_external_semaphore) {
                s.destroy_external_semaphore(after_ext);
                after_ext = nullptr;
            }
            release_all();
        };
        if (async) {
            // CU_EVENT_DISABLE_TIMING = 2.
            if (!s.event_create || s.event_create(&ev, 2) != 0 || !ev) {
                cleanup();
                return false;
            }
            if (after != VK_NULL_HANDLE && after_val != 0) {
                const int afd =
                    export_semaphore_fd(dev->getLogicalDevice(), after);
                if (afd < 0 || !cuda_import_sem_fd(afd, s, &after_ext)) {
                    if (afd >= 0)
                        close(afd);
                    cleanup();
                    return false;
                }
            }
        }

        const int smem = kTcgen05SmemBytes; // 5 stages + 64 KiB epi, 231424 B
        s.func_set_attr(f->tc_f16, 8 /*MAX_DYNAMIC_SHARED_SIZE_BYTES*/, smem);
        // The kernel's 9 parameters, in order:
        //   ta, tb, td (by value, __grid_constant__), C ptr, M, N, K, l2swiz,
        //   smem. The tensor maps are passed by ADDRESS of the 128-byte blob,
        //   which is what a __grid_constant__ CUtensorMap parameter expects.
        int M = g.M, N = g.N, K = g.K,
            swz = tcgen05_l2_swizzle(g.M, g.N, g.K), sm = smem;
        uint64_t cptr = ic.devptr;
        void *params[] = {(void *)&ta, (void *)&tb, (void *)&td,
                          (void *)&cptr, (void *)&M, (void *)&N,
                          (void *)&K, (void *)&swz, (void *)&sm};

        CuLaunchAttr attr{};
        attr.id = kCuLaunchAttrClusterDim;
        attr.value.clusterDim.x = 2;
        attr.value.clusterDim.y = 1;
        attr.value.clusterDim.z = 1;
        const int nclusters =
            tcgen05_clusters_for(g.M, g.N, g.K, tcgen05_max_clusters());
        CuLaunchConfig cfg{};
        cfg.gridDimX = (unsigned)(2 * nclusters);
        cfg.gridDimY = 1;
        cfg.gridDimZ = 1;
        cfg.blockDimX = 256; // 8 warps: MMA + producer + 128-thread epilogue group
        cfg.blockDimY = 1;
        cfg.blockDimZ = 1;
        cfg.sharedMemBytes = (unsigned)smem;
        cfg.hStream = async ? f->stream : nullptr;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;

        if (async && after_ext) {
            enqueued = true;
            if (!cuda_wait_sem(after_ext, after_val, f->stream, s)) {
                cleanup();
                return false;
            }
        }
        auto tl0 = std::chrono::steady_clock::now();
        int lr = s.launch_ex(&cfg, f->tc_f16, params, nullptr);
        if (lr != 0) {
            cleanup();
            if (diag)
                fprintf(stderr,
                        "[cuda] tcgen05 launch failed %d (smem=%d ncl=%d)\n",
                        lr, smem, nclusters);
            return false;
        }
        if (async) {
            enqueued = true;
            const uint64_t next = f->done_val + 1;
            if (!cuda_signal_sem(f->done_ext, next, f->stream, s)) {
                cleanup();
                return false;
            }
            // The timeline has advanced to `next` once the signal executes;
            // keep the counter monotonic even if event record fails below.
            f->done_val = next;
            if (s.event_record(ev, f->stream) != 0) {
                cleanup();
                return false;
            }
            Fallback::Pending p;
            p.event = ev;
            p.imp[0] = ia;
            p.imp[1] = ib;
            p.imp[2] = ic;
            p.after_ext = after_ext;
            p.bufs[0] = g.a_buf;
            p.bufs[1] = g.b_buf;
            p.bufs[2] = g.c_buf;
            f->pending.push_back(std::move(p));
            if (out_done)
                *out_done = f->done_sem->getSemaphore();
            if (out_val)
                *out_val = next;
            if (diag) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - tl0)
                                      .count();
                fprintf(stderr,
                        "[cuda] tcgen05 M=%d N=%d K=%d clusters=%d l2swiz=%d: "
                        "async enqueue %.3f ms\n",
                        g.M, g.N, g.K, nclusters, swz, ms);
            }
            return true;
        }
        s.ctx_synchronize();
        if (diag) {
            const double ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tl0)
                    .count();
            fprintf(stderr,
                    "[cuda] tcgen05 M=%d N=%d K=%d clusters=%d l2swiz=%d: "
                    "%.3f ms %.1f TF/s\n",
                    g.M, g.N, g.K, nclusters, swz, ms,
                    2.0 * g.M * g.N * g.K / ms / 1e9);
        }
        release_all();
        return true;
    };

    auto host_wait = [&](VkSemaphore after, uint64_t after_val) {
        if (after != VK_NULL_HANDLE && after_val != 0) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &after;
            wi.pValues = &after_val;
            vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
        }
    };

    bool done = false;
    if (VulkanCommandBuffer::foreign_queue_hook) {
        bool async = false;
        {
            std::lock_guard<std::mutex> lk(f->mu);
            if (s.ctx_set_current(f->ctx) == 0)
                async = ensure_async(*f, dev, s);
        }
        // Graph mode: the hook submits the open segment, hands us its signal,
        // and resumes recording afterwards. When async interop is available
        // the CUDA stream waits on that signal and signals our own exportable
        // timeline, which the hook chains into the next segment. Otherwise
        // block the host on the segment, run synchronously, and return no
        // semaphore.
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done_sem,
                uint64_t *done_val) {
                *done_sem = VK_NULL_HANDLE;
                *done_val = 0;
                if (async) {
                    VkSemaphore ds = VK_NULL_HANDLE;
                    uint64_t dv = 0;
                    if (run(true, after, after_val, &ds, &dv)) {
                        *done_sem = ds;
                        *done_val = dv;
                        done = true;
                        return;
                    }
                    // The hook already overwrote graph_prev_sem with what we
                    // return, so the closed segment must be ordered on the
                    // host before recording continues.
                    host_wait(after, after_val);
                    done = false;
                    return;
                }
                host_wait(after, after_val);
                done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
            });
    } else {
        done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
    }
    return done;
}

// ---- sm_90a TMA + wgmma (Hopper) route ------------------------------------
//
// Same libcuda context and dmabuf-import / async handoff contract as
// gemm_tcgen05 above. Differences:
//   * B may be [K][N] or [N][K]; the cubin has entries for both layouts.
//   * Three main tiles (64x64 / 64x128 / 128x128) picked by gemm_wgmma_tile,
//     plus small-M transposed tiles (C^T = B^T A^T, m64n{MP}k16, MP 8/16/32)
//     for gemm_wgmma_small shapes. The small-M tile takes split-K (KS 1..8):
//     KS>1 atomicAdds fp32 partials into a bridge-owned CUDA plane, and the
//     last split of each output tile converts its tile to 16-bit C and zeroes
//     the tile and its arrival counter (single launch; no reduce kernel).
//   * The kernel's TMA maps clamp at M/N/K bounds (no tail): the map dims are
//     the EXACT logical extents, boxes are the tile extents.
//   * Tensor maps (main): A [K,M] box {64,BM}; B [N][K] [K,N] box {64,BN} or
//     B [K][N] [N,K] box {64,64} (N-major chunks); D [N,M] box {64,64}
//     SWIZZLE_NONE. Small-M: A [K,M] box {64,MP}; B box {64,64} either layout;
//     D [N,M] box {64,MP} (the transposed output tile). Data type FLOAT16=6 /
//     BFLOAT16=9, SWIZZLE_128B=3.
bool gemm_wgmma(VulkanDevice *dev, const GemmF16 &g) {
    static const bool diag = std::getenv("VKOP_CUDA_DIAG") != nullptr;
    if (!wgmma_available(dev))
        return false;
    const bool bf = g.dtype == GemmDType::kBF16;
    if (g.dtype != GemmDType::kF16 && g.dtype != GemmDType::kBF16)
        return false;
    if (!gemm_wgmma_eligible(g.M, g.N, g.K))
        return false;
    if (!g.a_buf || !g.b_buf || !g.c_buf)
        return false;
    Fallback *f = fallback_for(dev);
    if (!f)
        return false;
    CudaShim &s = cuda_shim();
    // Small-M transposed tile vs the main 64/128-row tiles. The small-M route
    // takes split-K; a split needs the CUDA-side accumulation plane and
    // arrival counters. If the small entries are absent from the cubin (older
    // blob) a ks==1 shape falls through to the main tile, a split-K shape
    // declines.
    const int tb_idx = g.trans_b ? 1 : 0;
    bool small = gemm_wgmma_small(g.M, g.N, g.K) && g.ks >= 1 && g.ks <= 8;
    int mp = 0, mpidx = -1;
    if (small) {
        mp = gemm_wgmma_small_mp(g.M);
        mpidx = mp == 8 ? 0 : (mp == 16 ? 1 : 2);
        if (!f->sm_fn[bf ? 1 : 0][tb_idx][mpidx] ||
            (g.ks > 1 &&
             (!s.mem_alloc || !s.memset_d8 || !s.mem_free))) {
            if (g.ks == 1)
                small = false;
            else
                return false;
        }
    }
    int sm_count = 0;
    s.get_attr(&sm_count, 16 /*MULTIPROCESSOR_COUNT*/, 0);
    int tile = 0;
    void *fn = nullptr;
    if (small) {
        fn = f->sm_fn[bf ? 1 : 0][tb_idx][mpidx];
    } else {
        if (g.ks != 1)
            return false;
        tile = gemm_wgmma_tile(g.M, g.N, g.K, sm_count);
        fn = f->wg_fn[bf ? 1 : 0][tb_idx][tile];
        if (!fn)
            return false;
    }
    const int BM = tile == 2 ? 128 : 64;
    const int BN = tile == 0 ? 64 : 128;
    const int smem = small ? gemm_wgmma_small_smem(mp) : gemm_wgmma_smem(tile);
    const int threads = small ? 160 : gemm_wgmma_threads(tile);

    auto run = [&](bool async, VkSemaphore after, uint64_t after_val,
                   VkSemaphore *out_done, uint64_t *out_val) -> bool {
        std::lock_guard<std::mutex> lk(f->mu);
        if (s.ctx_set_current(f->ctx) != 0)
            return false;
        reclaim_pending(*f, s);
        bound_pending(*f, s);
        auto ti0 = std::chrono::steady_clock::now();
        // Import operands zero-copy. A view's offset is added to the imported
        // root pointer (dmabuf_fd exports the root allocation).
        Imported ia, ib, ic;
        unsigned long long pa = 0, pb = 0, pc = 0;
        auto import_one = [&](const std::shared_ptr<VulkanBuffer> &b,
                              unsigned long long bytes, Imported *out,
                              unsigned long long *ptr) -> bool {
            if (!b) return false;
            const int fd = b->getMemoryFd();
            if (fd < 0) return false;
            auto root = b;
            while (root->parent()) root = root->parent();
            const unsigned long long full = (unsigned long long)root->getSize();
            const unsigned long long off = (unsigned long long)b->abs_offset();
            const bool ok = cuda_import_fd(fd, full, out, s);
            close(fd);
            if (!ok) return false;
            *ptr = out->devptr + off;
            (void)bytes;
            return true;
        };
        // The B import size differs by layout: [N][K] vs [K][N] are the same
        // element count, so one expression covers both.
        bool ok = import_one(g.a_buf, (unsigned long long)(size_t)g.M * g.K * 2,
                             &ia, &pa) &&
                  import_one(g.b_buf, (unsigned long long)(size_t)g.K * g.N * 2,
                             &ib, &pb) &&
                  import_one(g.c_buf, (unsigned long long)(size_t)g.M * g.N * 2,
                             &ic, &pc);
        if (!ok) {
            cuda_release(ia, s);
            cuda_release(ib, s);
            cuda_release(ic, s);
            return false;
        }
        auto release_all = [&]() {
            cuda_release(ia, s);
            cuda_release(ib, s);
            cuda_release(ic, s);
        };
        CuTensorMap ta{}, tb{}, td{};
        unsigned st[2] = {1, 1};
        bool enc_ok = false;
        if (s.encode) {
            const int type = bf ? 9 : 6;
            // The A map's inner box is the M tile: BM (64/128) on the main
            // tiles, MP (8/16/32) on the small-M transposed tile. D's box is
            // {N:64, M:MBox}.
            const unsigned mbox = small ? (unsigned)mp : (unsigned)BM;
            unsigned long long ga[2] = {(unsigned long long)g.K,
                                        (unsigned long long)g.M};
            unsigned long long sa[1] = {(unsigned long long)g.K * 2};
            unsigned ba[2] = {64u, mbox};
            unsigned long long gd[2] = {(unsigned long long)g.N,
                                        (unsigned long long)g.M};
            unsigned long long sd[1] = {(unsigned long long)g.N * 2};
            unsigned bd[2] = {64u, small ? mbox : 64u};
            bool b_ok;
            if (g.trans_b) {
                // B [N][K] K-major: box {K:64, N:BN} (main) / {K:64, N:64}
                // (small; the wgmma A operand is one 64-row N chunk).
                unsigned long long gb[2] = {(unsigned long long)g.K,
                                            (unsigned long long)g.N};
                unsigned long long sb[1] = {(unsigned long long)g.K * 2};
                unsigned bb[2] = {64u, small ? 64u : (unsigned)BN};
                b_ok = s.encode(&tb, type, 2, (void *)pb, gb, sb, bb, st, 0,
                                3, 2, 0) == 0;
            } else {
                // B [K][N] N-major: box {N:64, K:64} loaded per 64-col chunk.
                unsigned long long gb[2] = {(unsigned long long)g.N,
                                            (unsigned long long)g.K};
                unsigned long long sb[1] = {(unsigned long long)g.N * 2};
                unsigned bb[2] = {64u, 64u};
                b_ok = s.encode(&tb, type, 2, (void *)pb, gb, sb, bb, st, 0,
                                3, 2, 0) == 0;
            }
            enc_ok = s.encode(&ta, type, 2, (void *)pa, ga, sa, ba, st, 0, 3,
                              2, 0) == 0 &&
                     b_ok &&
                     s.encode(&td, type, 2, (void *)pc, gd, sd, bd, st, 0, 0,
                              2, 0) == 0;
        }
        if (!enc_ok) {
            release_all();
            if (diag)
                fprintf(stderr,
                        "[cuda] wgmma decline: tensor-map encode failed\n");
            return false;
        }
        void *ev = nullptr;
        void *after_ext = nullptr;
        bool enqueued = false;
        auto cleanup = [&]() {
            if (async && enqueued && s.stream_synchronize)
                s.stream_synchronize(f->stream);
            if (ev && s.event_destroy) {
                s.event_destroy(ev);
                ev = nullptr;
            }
            if (after_ext && s.destroy_external_semaphore) {
                s.destroy_external_semaphore(after_ext);
                after_ext = nullptr;
            }
            release_all();
        };
        if (async) {
            if (!s.event_create || s.event_create(&ev, 2) != 0 || !ev) {
                cleanup();
                return false;
            }
            if (after != VK_NULL_HANDLE && after_val != 0) {
                const int afd =
                    export_semaphore_fd(dev->getLogicalDevice(), after);
                if (afd < 0 || !cuda_import_sem_fd(afd, s, &after_ext)) {
                    if (afd >= 0)
                        close(afd);
                    cleanup();
                    return false;
                }
            }
        }
        s.func_set_attr(fn, 8 /*MAX_DYNAMIC_SHARED_SIZE_BYTES*/, smem);
        int M = g.M, N = g.N, K = g.K, sm = smem;
        int KS = small ? (g.ks < 1 ? 1 : g.ks) : 1;
        // Small-M split-K plane and arrival counters: persistent CUDA-side
        // buffers (grown on demand). The last split of each output tile
        // converts the tile from the fp32 plane to 16-bit C and zeroes the
        // tile and its counter in the same launch, so both are always clean
        // when the next launch starts. The memset below runs on the NULL
        // stream and blocks the host until it completes; it only ever runs on
        // (re)allocation. Growing while an async launch may still be reading
        // the old buffers drains the stream first.
        unsigned long long plane = 0, counter = 0;
        bool split = small && KS > 1;
        if (split) {
            const size_t need = (size_t)g.M * (size_t)g.N * sizeof(float);
            const size_t gM = (size_t)((g.M + mp - 1) / mp);
            const size_t gN = (size_t)((g.N + 63) / 64);
            const size_t need_c = gM * gN * sizeof(unsigned int);
            const bool grow_p = f->plane_bytes < need;
            const bool grow_c = f->counter_bytes < need_c;
            if (grow_p || grow_c) {
                if (async && s.stream_synchronize)
                    s.stream_synchronize(f->stream);
                else
                    s.ctx_synchronize();
                auto alloc_zero = [&](size_t bytes, unsigned long long *dst,
                                      size_t *dst_bytes) -> bool {
                    unsigned long long va = 0;
                    if (s.mem_alloc(&va, bytes) != 0 || !va ||
                        s.memset_d8(va, 0, bytes) != 0) {
                        if (va && s.mem_free)
                            s.mem_free(va);
                        return false;
                    }
                    if (*dst && s.mem_free)
                        s.mem_free(*dst);
                    *dst = va;
                    *dst_bytes = bytes;
                    return true;
                };
                if ((grow_c && !alloc_zero(need_c, &f->counter_va,
                                           &f->counter_bytes)) ||
                    (grow_p && !alloc_zero(need, &f->plane_va,
                                           &f->plane_bytes))) {
                    cleanup();
                    return false;
                }
                // Ensure the zeroing is complete before any stream uses it.
                s.ctx_synchronize();
            }
            plane = f->plane_va;
            counter = f->counter_va;
        }
        unsigned long long pcb = pc, pch = pc;
        void *params_main[] = {(void *)&ta, (void *)&tb, (void *)&td,
                               (void *)&M,  (void *)&N,  (void *)&K,
                               (void *)&sm};
        void *params_small[] = {(void *)&ta,      (void *)&tb,   (void *)&td,
                                (void *)&plane,   (void *)&counter,
                                (void *)&pcb,     (void *)&pch,
                                (void *)&M,       (void *)&N,    (void *)&K,
                                (void *)&KS,      (void *)&sm};
        void **params = small ? params_small : params_main;
        int grid, gy = 1, gz = 1;
        if (small) {
            if (KS > 1) {
                grid = (g.N + 63) / 64;
                gy = (g.M + mp - 1) / mp;
                gz = KS;
            } else {
                const int ntiles = gemm_wgmma_small_tiles(g.M, g.N, mp);
                const int cap = (sm_count > 0 ? sm_count : 78) *
                                gemm_wgmma_small_occ(mp);
                grid = ntiles < cap ? ntiles : cap;
            }
        } else {
            grid = gemm_wgmma_grid(g.M, g.N, g.K, sm_count);
        }
        CuLaunchConfig cfg{};
        cfg.gridDimX = (unsigned)grid;
        cfg.gridDimY = (unsigned)gy;
        cfg.gridDimZ = (unsigned)gz;
        cfg.blockDimX = (unsigned)threads;
        cfg.blockDimY = 1;
        cfg.blockDimZ = 1;
        cfg.sharedMemBytes = (unsigned)smem;
        cfg.hStream = async ? f->stream : nullptr;
        if (async && after_ext) {
            enqueued = true;
            if (!cuda_wait_sem(after_ext, after_val, f->stream, s)) {
                cleanup();
                return false;
            }
        }
        auto tl0 = std::chrono::steady_clock::now();
        if (async)
            enqueued = true;
        int lr = s.launch_ex(&cfg, fn, params, nullptr);
        if (lr != 0) {
            cleanup();
            if (diag)
                fprintf(stderr,
                        "[cuda] wgmma launch failed %d (tile=%d small=%d "
                        "mp=%d grid=%dx%dx%d smem=%d)\n",
                        lr, tile, (int)small, mp, grid, gy, gz, smem);
            return false;
        }
        if (async) {
            enqueued = true;
            const uint64_t next = f->done_val + 1;
            if (!cuda_signal_sem(f->done_ext, next, f->stream, s)) {
                cleanup();
                return false;
            }
            f->done_val = next;
            if (s.event_record(ev, f->stream) != 0) {
                cleanup();
                return false;
            }
            Fallback::Pending p;
            p.event = ev;
            p.imp[0] = ia;
            p.imp[1] = ib;
            p.imp[2] = ic;
            p.after_ext = after_ext;
            p.bufs[0] = g.a_buf;
            p.bufs[1] = g.b_buf;
            p.bufs[2] = g.c_buf;
            f->pending.push_back(std::move(p));
            if (out_done)
                *out_done = f->done_sem->getSemaphore();
            if (out_val)
                *out_val = next;
            if (diag) {
                const double imp = std::chrono::duration<double, std::milli>(
                                       tl0 - ti0)
                                       .count();
                fprintf(stderr,
                        "[cuda] wgmma M=%d N=%d K=%d tb=%d bf=%d tile=%d "
                        "small=%d mp=%d ks=%d grid=%dx%dx%d: async enqueue "
                        "import %.3f ms\n",
                        g.M, g.N, g.K, (int)g.trans_b, (int)bf, tile,
                        (int)small, mp, KS, grid, gy, gz, imp);
            }
            return true;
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
                    "[cuda] wgmma M=%d N=%d K=%d tb=%d bf=%d tile=%d small=%d "
                    "mp=%d ks=%d grid=%dx%dx%d: import %.3f ms, kernel %.3f ms "
                    "%.1f TF/s\n",
                    g.M, g.N, g.K, (int)g.trans_b, (int)bf, tile, (int)small,
                    mp, KS, grid, gy, gz, imp, kern, tf);
        }
        release_all();
        return true;
    };

    auto host_wait = [&](VkSemaphore after, uint64_t after_val) {
        if (after != VK_NULL_HANDLE && after_val != 0) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &after;
            wi.pValues = &after_val;
            vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
        }
    };

    bool done = false;
    if (VulkanCommandBuffer::foreign_queue_hook) {
        bool async = false;
        {
            std::lock_guard<std::mutex> lk(f->mu);
            if (s.ctx_set_current(f->ctx) == 0)
                async = ensure_async(*f, dev, s);
        }
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done_sem,
                uint64_t *done_val) {
                *done_sem = VK_NULL_HANDLE;
                *done_val = 0;
                if (async) {
                    VkSemaphore ds = VK_NULL_HANDLE;
                    uint64_t dv = 0;
                    if (run(true, after, after_val, &ds, &dv)) {
                        *done_sem = ds;
                        *done_val = dv;
                        done = true;
                        return;
                    }
                    host_wait(after, after_val);
                    done = false;
                    return;
                }
                host_wait(after, after_val);
                done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
            });
    } else {
        done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
    }
    return done;
}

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
    if (!gemm_f16_eligible(g.M, g.N, g.K, 1, kTileN))
        return false;
    Fallback *f = fallback_for(dev);
    if (!f) {
        if (diag)
            fprintf(stderr, "[cuda] fallback decline: no libcuda context\n");
        return false;
    }
    // The module is the STAGES=2 kernel (the LDG_STAGE two-buffer ring), so the
    // dynamic smem must be its 32 KiB tile: 2 stages of (128x32 + 32x128)
    // halves. The `stages` argument is the caller's intent and is accepted only
    // at 2, the depth this blob carries; any other value would under/over-
    // subscribe the shared tile and read the wrong bytes. The older cp.async
    // STAGES=3/4 blobs were measured on Thor and the deeper pipeline did not
    // help -- see the cuda_launch README's dmabuf-import note.
    if (stages != 2)
        return false;
    void *fn = g.dtype == GemmDType::kBF16 ? f->fn_bf16 : f->fn_f16;
    if (!fn)
        return false;
    const int smem = kSmemBytes; // 16-bit STAGES=2 ring (see kSmemBytes)
    CudaShim &s = cuda_shim();

    auto run = [&](bool async, VkSemaphore after, uint64_t after_val,
                   VkSemaphore *out_done, uint64_t *out_val) -> bool {
        std::lock_guard<std::mutex> lk(f->mu);
        if (s.ctx_set_current(f->ctx) != 0)
            return false;
        reclaim_pending(*f, s);
        bound_pending(*f, s);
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
        auto release_all = [&]() {
            cuda_release(ia, s);
            cuda_release(ib, s);
            cuda_release(ic, s);
        };
        void *ev = nullptr;
        void *after_ext = nullptr;
        bool enqueued = false;
        auto cleanup = [&]() {
            if (async && enqueued && s.stream_synchronize)
                s.stream_synchronize(f->stream);
            if (ev && s.event_destroy) {
                s.event_destroy(ev);
                ev = nullptr;
            }
            if (after_ext && s.destroy_external_semaphore) {
                s.destroy_external_semaphore(after_ext);
                after_ext = nullptr;
            }
            release_all();
        };
        if (async) {
            if (!s.event_create || s.event_create(&ev, 2) != 0 || !ev) {
                cleanup();
                return false;
            }
            if (after != VK_NULL_HANDLE && after_val != 0) {
                const int afd =
                    export_semaphore_fd(dev->getLogicalDevice(), after);
                if (afd < 0 || !cuda_import_sem_fd(afd, s, &after_ext)) {
                    if (afd >= 0)
                        close(afd);
                    cleanup();
                    return false;
                }
            }
        }
        // A fresh device buffer for the (unused, ks==1) partials slot: the
        // kernel signature still takes the pointer.
        unsigned long long ws = ic.devptr;
        // Attribute: raise the dynamic smem ceiling to what this launch wants.
        const int kFuncAttrMaxDynSmem =
            8; // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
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
        if (async && after_ext) {
            enqueued = true;
            if (!cuda_wait_sem(after_ext, after_val, f->stream, s)) {
                cleanup();
                return false;
            }
        }
        auto tl0 = std::chrono::steady_clock::now();
        int lr = s.launch(fn, gx, gy, 1, kThreads, 1, 1, smem,
                          async ? f->stream : nullptr, params, 0);
        if (lr != 0) {
            cleanup();
            return false;
        }
        if (async) {
            enqueued = true;
            const uint64_t next = f->done_val + 1;
            if (!cuda_signal_sem(f->done_ext, next, f->stream, s)) {
                cleanup();
                return false;
            }
            f->done_val = next;
            if (s.event_record(ev, f->stream) != 0) {
                cleanup();
                return false;
            }
            Fallback::Pending p;
            p.event = ev;
            p.imp[0] = ia;
            p.imp[1] = ib;
            p.imp[2] = ic;
            p.after_ext = after_ext;
            p.bufs[0] = g.a_buf;
            p.bufs[1] = g.b_buf;
            p.bufs[2] = g.c_buf;
            f->pending.push_back(std::move(p));
            if (out_done)
                *out_done = f->done_sem->getSemaphore();
            if (out_val)
                *out_val = next;
            if (diag) {
                const double imp = std::chrono::duration<double, std::milli>(
                                       tl0 - ti0)
                                       .count();
                fprintf(stderr,
                        "[cuda] fallback M=%d N=%d K=%d stages=%d smem=%d: "
                        "async enqueue import %.3f ms\n",
                        g.M, g.N, g.K, stages, smem, imp);
            }
            return true;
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
        release_all();
        return true;
    };

    auto host_wait = [&](VkSemaphore after, uint64_t after_val) {
        if (after != VK_NULL_HANDLE && after_val != 0) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &after;
            wi.pValues = &after_val;
            vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
        }
    };

    bool done = false;
    if (VulkanCommandBuffer::foreign_queue_hook) {
        bool async = false;
        {
            std::lock_guard<std::mutex> lk(f->mu);
            if (s.ctx_set_current(f->ctx) == 0)
                async = ensure_async(*f, dev, s);
        }
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done_sem,
                uint64_t *done_val) {
                *done_sem = VK_NULL_HANDLE;
                *done_val = 0;
                if (async) {
                    VkSemaphore ds = VK_NULL_HANDLE;
                    uint64_t dv = 0;
                    if (run(true, after, after_val, &ds, &dv)) {
                        *done_sem = ds;
                        *done_val = dv;
                        done = true;
                        return;
                    }
                    host_wait(after, after_val);
                    done = false;
                    return;
                }
                host_wait(after, after_val);
                done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
            });
    } else {
        done = run(false, VK_NULL_HANDLE, 0, nullptr, nullptr);
    }
    return done;
}

void reclaim_async(VulkanDevice *dev, bool drain) {
    if (!dev)
        return;
    // Fast path: no fallback was ever built in this process (the common
    // case), so there is nothing to reclaim and no lock to take. This runs
    // once per graph level on the LLM decode path.
    if (!g_fallback_created.load(std::memory_order_acquire))
        return;
    Fallback *f = nullptr;
    {
        std::lock_guard<std::mutex> lk(fallback_mu());
        auto &cache = fallback_cache();
        auto it = cache.find(dev->getLogicalDevice());
        if (it == cache.end() || !it->second || !it->second->ready)
            return;
        f = it->second.get();
    }
    std::lock_guard<std::mutex> lk(f->mu);
    if (f->pending.empty())
        return;
    CudaShim &s = cuda_shim();
    if (s.ctx_set_current(f->ctx) != 0)
        return;
    if (drain && s.event_synchronize) {
        // Round end: every async launch is ordered before the round's final
        // Vulkan wait, so its completion event is ready (or about to be);
        // synchronize the few stragglers so their retained buffers return to
        // the activation pool before finish_round trims.
        for (auto &p : f->pending) {
            if (s.event_synchronize(p.event) != 0)
                break;
        }
    }
    reclaim_pending(*f, s);
}

} // namespace cuda
} // namespace vkop

#endif // VKOP_CUDA_BRIDGE