// Copyright 2025 @junka
#ifndef CORE_KERNEL_SELECT_HPP_
#define CORE_KERNEL_SELECT_HPP_

#include <cstdint>
#include <string>

namespace vkop {
class VulkanDevice;

namespace core {

// ---------------------------------------------------------------------------
// Table-driven kernel routing.
//
// MatMul's device-and-shape decision used to be an if-chain in its own header
// (~300 lines of predicates plus ~900 lines of calibration comments), while the
// device half of the same decision lived in VulkanDevice.cpp as three
// overlapping if-blocks writing a 6-field struct. The two halves could not be
// reviewed together, and a new device meant editing at least two files.
//
// This file splits the decision into three layers:
//
//   1. DeviceTraits   - raw facts, no policy (vendor/driver id, UMA, the
//                       cooperative-matrix combos the device lists, subgroup
//                       arithmetic, buffer limits).
//   2. DeviceProfile  - measured policy for a *class* of device: the tile-vs-
//                       GEMV crossovers, the cache-resident weight budget, the
//                       split-K occupancy targets. One ordered table, first
//                       match wins. VulkanDevice only publishes DeviceTraits.
//   3. <Op>Rule[]     - one ordered array per op. Each row is
//                       {kernel, tag, predicate, configure}; the first row whose
//                       predicate holds is the route. The predicate sees the
//                       device profile, the shape and the op's feature flags;
//                       the configure hook fills route parameters (split-K q,
//                       tile-split-K depth, ...). Adding a kernel is adding a
//                       row; adding a device is adding a profile row.
//
// MatMul is the first (and currently only) op with a real device table, so it
// is the first rule array. select_matmul() is deliberately pure: no getenv, no
// pipeline construction, no Vulkan calls. matmul_knobs_from_env() is the only
// place that parses the VKOP_* overrides (the op reads the cached
// matmul_knobs()), so a test can pin them by value.
//
// ops/Matmul.hpp consumes this table: it builds the shape/feature structs,
// publishes the modules it has built, and maps the plan's route to its existing
// dispatch. A route whose module the driver refuses clears that availability
// bit and re-runs the table, which is the fall-through the old inline cascade
// wrote by hand. The unit test (tests/KernelSelectTest.cpp) pins the routes;
// VKOP_MATMUL_ROUTE=1 on bench_matmul / matmul_m_sweep prints them live.
// ---------------------------------------------------------------------------

// Raw device facts. driver_id is a VkDriverId value; it stays an integer here so
// this header does not pull in vulkan_core.h.
struct DeviceTraits {
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t driver_id = 0;
    // SM count reported by VK_NV_shader_sm_builtins (shaderSMCount), 0 when
    // the driver does not report it. Drives the split-K occupancy budgets
    // (core::sm_estimate and the CUDA bridge selectors); 0 means "unknown,
    // use the vendor table in sm_estimate() / the b3 default".
    uint32_t sm_count = 0;
    bool unified_memory = false;
    // Usable, not merely advertised: MoltenVK sets the feature bool but
    // reports 0 supported stages, and a pipeline built from that combo fails.
    // KHR-cooperative-matrix only: a device whose ONLY coopmat support is the
    // legacy VK_NV_cooperative_matrix (L20 / 535.x) keeps this false so no
    // KHR-only route (SkLast, ACC geometries, cm2, bf16/fp8 coopmat) can
    // trigger; its usable tiles are still surfaced through the fp16/sint8
    // flags below and DeviceTraits::coopmat_nv.
    bool coopmat = false;
    bool coopmat_fp16_8x8x16 = false;
    bool coopmat_fp16_16x16x16 = false;
    bool coopmat_sint8_8x8x32 = false;
    bool coopmat_sint8_16x16x32 = false;
    // Legacy VK_NV_cooperative_matrix is the active cooperative-matrix backend
    // (the device has usable NV coopmat and no KHR coopmat extension). The
    // host selects the GL_NV_cooperative_matrix SPIR-V modules for these
    // devices; otherwise those keys are never resolved.
    bool coopmat_nv = false;
    bool coopmat_nv_fp16_16x16x16 = false;
    bool coopmat_nv_sint8_16x16x32 = false;
    // VK_NV_cooperative_vector: the coopVecMatMul vector MMA is live (feature
    // bit enabled on the logical device). `coopvec_fp16` is the trait the fp16
    // weight-GEMV probe keys on: the device lists the F16->F16x(F16->F16)
    // combo (Thor combo 0). It is a TYPE match only, deliberately not the
    // property's transpose bit -- a row-major kernel passes Transpose=false,
    // which VUID-10089 does not constrain, while Thor lists F16 with
    // transpose=TRUE; keying on the transpose flag would reject a kernel that
    // is in fact legal. Nothing in kMatmulRules keys on either yet -- the
    // coopvec probe reads them and [devcaps] prints them.
    bool cooperative_vector = false;
    bool coopvec_fp16 = false;
    // The SINT8 x SINT8 integer combo (Thor property-table row 1): S8 input
    // interpretation, S8 matrix, S32 bias/result. The trait the int8 coopvec
    // W8A8 route keys on. Types only, same reasoning as coopvec_fp16 -- the
    // kernel passes transpose=false / ColumnMajor, which VUID-10089 does not
    // constrain, while the listed row has transpose=0.
    bool coopvec_int8 = false;
    bool subgroup_arithmetic = false;
    uint32_t subgroup_size = 32;
    uint64_t max_storage_buffer_range = 0;
    // Effective workgroup shared-memory budget: the reported
    // maxComputeSharedMemorySize, possibly raised by VulkanDevice's empirical
    // probe (Adreno 650 reports 32 KiB but accepts 48+ KiB) or overridden by
    // VKOP_SHARED_MEMORY_BYTES. Modules that ask for it get it as
    // specialization constant 255 (SC_SMEM_BYTES), and it is what
    // shared_budget_variant_key() compares a `_smNN` tier against. No tier
    // variants ship in the archive today, so that lookup always falls back to
    // the base key; a selector decision must not key on anything here (the
    // value is already on VulkanDevice as sharedMemoryBudget()).
    // Shader-level features that are live on the logical device (enabled, not
    // merely advertised): fp32 atomic add on a storage buffer / in shared
    // memory (VK_EXT_shader_atomic_float), half2 atomic add
    // (VK_NV_shader_atomic_float16_vector, only meaningful with
    // shader_float16), 8-bit storage loads (VK_KHR_8bit_storage),
    // subgroupRotate, explicit workgroup-memory layout, zero-initialized
    // workgroup memory. Nothing in kMatmulRules keys on these yet — the
    // VKOP_DEVCAPS=1 dump in vulkan/VulkanDevice.cpp exists to verify the probe
    // on hardware this box cannot represent before a kernel depends on it.
    bool f32_global_atomic_add = false;
    bool f32_shared_atomic_add = false;
    bool f16x2_global_atomic_add = false;
    bool shader_float16 = false;
    bool storage_buffer_8bit = false;
    bool subgroup_rotate = false;
    bool wmem_explicit_layout = false;
    bool zero_init_wmem = false;
    // VK_EXT_shader_float8: `shader_float8` turns the fp8 weight decode in
    // matmul.comp from a bits reassembly into one hardware conversion, which
    // needs its own module (OpCapability Float8EXT is module-wide, so a device
    // without the extension rejects the whole module at pipeline creation).
    // `shader_float8_coopmat` is the fp8 MMA half and is tracked separately --
    // a device may decode fp8 without an fp8 cooperative matrix.
    bool shader_float8 = false;
    bool shader_float8_coopmat = false;
    // VK_KHR_shader_integer_dot_product is ENABLED and the packed 4x8 signed
    // form is ACCELERATED. Both halves matter: the feature bit is what lets a
    // module carry `OpCapability DotProduct` (without it vkCreatePipeline
    // rejects the module), and the property is what says `dotPacked4x8EXT` is
    // one instruction rather than an emulation. This device has the feature
    // and only the packed form accelerated (8BitSignedAccelerated is false),
    // so the i8vec4 spelling must never be assumed from this flag alone.
    bool integer_dot_product_packed = false;
    // VK_NV_cooperative_matrix2, BOTH halves the cm2 MatMul kernel needs and
    // both ENABLED on the logical device (not merely advertised):
    // cooperativeMatrixTensorAddressing (coopMatLoadTensorNV from a tensor
    // layout) and cooperativeMatrixWorkgroupScope (gl_ScopeWorkgroup
    // cooperative matrices). ANDed rather than tracked separately because a
    // kernel that declares either one cannot run without it, and no engine
    // kernel uses a subset. The other five cm2 features are deliberately not
    // consulted: blockLoads/flexibleDimensions/reductions/conversions/
    // perElementOperations are not enabled by VulkanDevice, so keying on them
    // would admit routes the device chain never turned on.
    bool coopmat2 = false;
    // cooperativeMatrixWorkgroupScopeMaxWorkgroupSize. A workgroup-scope tile
    // needs local_size_x <= this; 0 when cm2 is absent. The cm2 kernel's tile
    // is 256 threads, so a device reporting less cannot run it at all.
    uint32_t coopmat2_max_workgroup = 0;
    // The geometry the cm2 kernel may be SPECIALIZED to. These are the
    // GRANULARITIES from VK_NV_cooperative_matrix2's flexible-dimensions table
    // (not the fixed shapes of VkCooperativeMatrixPropertiesKHR -- on Ada that
    // table contributes no workgroup-scope row at all). A legal (M, N, K) is
    // any multiple of them that also fits coopmat2_flex_max_dim.
    //
    // They are carried here rather than behind a VulkanDevice call because
    // select_matmul() is a PURE function of DeviceTraits: the selector has no
    // device handle, and a geometry gate that could not see the table would be
    // exactly the hole this exists to close. 0 means "nothing enumerated",
    // which every cooperative_matrix_geometry_ok() query rejects.
    //
    // MEASURED (Ada, driver 620.73.04): workgroup-scope rows are
    //   M%16 N%16 K%16   (float)            wg=0 (subgroup) and wg=32/64
    //   M%16 N%16 K%32   (SINT8/UINT8/fp8)  wg=0 and wg=32/64
    //   M%32 N%16 K%16/K%32                 wg=128
    //   M%32 N%32 K%16/K%32                 wg=256
    // so the int8 kernel's CK=32 is listed and CK=64 is NOT -- a -DCK=64 build
    // still ran and was 3.4% faster, i.e. undefined behaviour that happened to
    // agree. That is why the gate below exists rather than a comment.
    //
    // These are the granularities for the kernel's OWN workgroup size
    // (kCoopmatCm2WorkgroupSize), not for the first row the driver returns.
    // The spec makes workgroupInvocations an exact match, and lists separate
    // rows per supported size precisely because the granularities differ --
    // answering from the wg=32 row would check M%16 N%16 against a
    // local_size_x = 256 kernel that the driver only admits at M%32 N%32.
    // The shipped 64x64 tile happens to satisfy both, which is why this was
    // latent; a 16-multiple-not-32 tile would have slipped through.
    uint32_t coopmat2_flex_m = 0;
    uint32_t coopmat2_flex_n = 0;
    uint32_t coopmat2_flex_k = 0;   // the int8 (SINT8->SINT32) K granularity
    uint32_t coopmat2_flex_k_f16 = 0; // the fp16->fp32 K granularity
    uint32_t coopmat2_flex_max_dim = 0; // flexibleDimensionsMaxDimension
    // The local workgroup size those three were read for. 0 means no row for
    // this size was enumerated, which cooperative_matrix_geometry_ok treats as
    // "no geometry" -- a device that lists wg=128 only must not admit a
    // 256-invocation kernel on the strength of the 128 row.
    uint32_t coopmat2_flex_wg = 0;
    // True when the SINT8/SINT8->SINT32 workgroup row was enumerated at all.
    // Distinct from `coopmat2` (the feature bits): a driver can enable the
    // features and list no integer workgroup geometry.
    bool coopmat2_int8_geometry = false;
    bool coopmat2_fp16_geometry = false;
    // VK_EXT_cooperative_matrix_maintenance1's three fragment bits the
    // in-fragment softmax needs, ANDed and ENABLED on the logical device:
    // cooperativeMatrixReductions (coopMatReduceEXT),
    // cooperativeMatrixPerElementOperations (coopMatPerElementEXT) and
    // cooperativeMatrixConversions (the ACC(float)->UseA(bf16) constructor).
    //
    // Three bits, not "the extension is present": a device can report the
    // extension and any subset, and the kernel's module carries all three
    // OpCapabilities, so one bit missing makes the module uncreatable. NOT
    // satisfiable by `coopmat2` alone -- reductions/perElement are shared
    // between the two extensions, but the conversions capability is
    // maintenance1-only (cm2's conversions bit is a different capability).
    // See vulkan_cm2_compat.hpp and addFeatureProbes.
    bool coopmat1_fragments = false;
};

// Does the device list (M, N, K) as a legal workgroup-scope cm2 geometry for
// this dtype? Mirrors VulkanDevice::supports_cm2_tile but is pure over traits,
// so the selector can call it.
//
// A geometry is legal when it is a multiple of every granularity and no
// dimension exceeds flexibleDimensionsMaxDimension. Granularity 0 means nothing
// was enumerated, so the answer is "no" rather than a divide-by-zero.
//
// `wg` is the kernel's local_size_x, and it has to match: the driver lists
// granularities PER WORKGROUP SIZE (the spec: workgroupInvocations is "the
// number of invocations in the local workgroup when this combination of values
// is supported", with multiple rows when several sizes are). A missing wg row
// is a "no", not an "any size will do" -- testing the wg=32 row for a
// 256-invocation kernel checks a granularity the driver never promised it.
inline bool cooperative_matrix_geometry_ok(const DeviceTraits &t, uint32_t M,
                                           uint32_t N, uint32_t K, bool sint8,
                                           uint32_t wg) {
    if (wg == 0 || t.coopmat2_flex_wg != wg) {
        return false;
    }
    const uint32_t gm = t.coopmat2_flex_m, gn = t.coopmat2_flex_n;
    const uint32_t gk = sint8 ? t.coopmat2_flex_k : t.coopmat2_flex_k_f16;
    if (gm == 0 || gn == 0 || gk == 0) {
        return false;
    }
    if (!(sint8 ? t.coopmat2_int8_geometry : t.coopmat2_fp16_geometry)) {
        return false;
    }
    if (M % gm != 0 || N % gn != 0 || K % gk != 0) {
        return false;
    }
    const uint32_t lim = t.coopmat2_flex_max_dim;
    if (lim != 0 && (M > lim || N > lim || K > lim)) {
        return false;
    }
    return true;
}

// Device matcher: a data description of the traits a profile row claims.
//
// This used to be one C++ predicate function per device class. It is a struct
// now so a row is data: the built-in table and the CSV loader fill the same
// shape, and a new device is a row rather than a function.
//
// Sentinels keep the struct aggregate-initialisable under C++17 (the project
// has no designated initialisers): kAnyId / -1 mean "wildcard".
enum class DriverKind : int8_t {
    kAny = -1,    // any driver
    kOther = 0,   // any driver other than MoltenVK
    kMoltenVk = 1 // VK_DRIVER_ID_MOLTENVK
};

constexpr uint32_t kAnyId = 0xFFFFFFFFu;

struct DeviceMatch {
    DriverKind driver = DriverKind::kAny;
    uint32_t vendor_id = kAnyId;
    uint32_t device_id = kAnyId;
    // Three-state: -1 wildcard, 0 requires false, 1 requires true.
    int8_t unified_memory = -1;
    int8_t coopmat = -1;
    int8_t coopmat_fp16_8x8x16 = -1;
    int8_t coopmat_fp16_16x16x16 = -1;
    int8_t coopmat_sint8_8x8x32 = -1;
    int8_t coopmat_sint8_16x16x32 = -1;
    // Either SINT8 tile (the OR the old native-um matcher spelled out).
    int8_t coopmat_sint8_any = -1;
};

bool device_matches(const DeviceMatch &match, const DeviceTraits &traits);

// Coarse device classes the tables key on. Keep this list about *behaviour*,
// not vendors: two vendors behind the same driver stack can share a class when
// their measured crossovers agree.
enum class DeviceClass {
    kGeneric = 0,     // native iGPU / unknown: the ARL / Ada calibration
    kMoltenVkAmd,     // AMD dGPU behind MoltenVK
    kMoltenVkIntel,   // Intel iGPU behind MoltenVK
    kNativeDiscrete,  // native driver + VRAM-backed dGPU (GTX 1070 class)
    kNativeMma16,     // native discrete with a 16x16x16 MMA tile (Ada class)
    kNativeUmSint8Mma, // native unified-memory iGPU with a SINT8 MMA (Thor)
    kMoltenVkApple,   // Apple GPU behind MoltenVK (M-series, unified memory)
    kNativeL20,       // native discrete, no usable coopmat, 92 SMs (L20 class)
    kNativeH20,       // native discrete, legacy NV coopmat not auto-used, 78 SMs
    kNativeAdreno,    // native Android GPU, no coopmat (Qualcomm Adreno)
    kCount
};

const char *device_class_name(DeviceClass cls);

// Measured policy for one device class. Every field is a number that a benchmark
// produced, not a hardware query.
struct DeviceProfile {
    std::string name = "generic";
    DeviceClass device_class = DeviceClass::kGeneric;

    // MatMul tile-vs-split-K-GEMV crossover, in output rows m. The shared-memory
    // tile runs a fixed 64-row block, so its cost is flat in m while the split-K
    // GEMV pays one weight pass per row; the crossing point is a property of the
    // memory system, not of the shape.
    int byte_min_m = 2;
    int fp16_min_m = 3;
    // A second band for weights whose row pass is already DRAM-bound (large N).
    // 0 disables the band.
    int wide_n = 0;
    int byte_wide_min_m = 2;
    int fp16_wide_min_m = 3;
    // Workgroups at which the tiled GEMM saturates; tile-split-K targets this.
    int ks_target_blocks = 128;

    // Split-K GEMV occupancy floor: the minimum block count that makes splitting
    // K worth it (fewer, longer K chunks beat more, shorter ones once the device
    // is fed). Was hardcoded in Matmul.hpp before the table existed.
    int ksplit_floor = 8;
    // Per-N auto-enable threshold for the WIDE (8 columns/lane fp16, 16
    // columns/lane byte) GEMV variants.
    int wide_threshold_fp16 = 2048;
    int wide_threshold_byte = 896;
    // Same, for the 4-bit WIDE GEMV (matmul16_w4_ksplit_wide). 0 = use
    // wide_threshold_fp16. Its own knob because below the fp16 threshold the
    // 4-bit alternative is matmul16_w4_ksplit, which splits K by whole scale
    // groups over only 16 lanes -- a different, and on a UMA GPU far worse,
    // trade, so the value belongs to the device row: "native-adreno" and
    // "native-h20" both set it.
    int wide_threshold_w4 = 0;
    // Weight bytes (K * row bytes) that still fit the cache the GEMV re-reads
    // through. Above this the tile's single weight pass wins earlier.
    uint64_t cache_resident_bytes = 32ull << 20;

    // Split-K GEMV launch shape for quantized weights. All 0/false = the
    // shipped behaviour; a device turns one on only with a bench_route
    // measurement behind it (benchmark/bench_route.cpp).
    //
    // Default the 512-lane builds on for byte (int8/fp8) weights. The
    // VKOP_KSPLIT512 knob still decides when set (1 = on for every dtype the
    // knob covered before, 0 = off).
    bool ksplit512_byte = false;
    // Byte WIDE GEMV with a deep K: from K >= byte_wide_deep_k, raise the
    // column groups per block to byte_wide_deep_q (fewer K slices per column,
    // longer contiguous runs per lane), as long as that still leaves >= 2
    // blocks. 0 = off.
    int byte_wide_deep_k = 0;
    int byte_wide_deep_q = 0;
    // Upper bound on the auto-chosen column groups per block for the byte and
    // 4-bit WIDE GEMVs (the q search otherwise starts at 256 for a large N).
    // 0 = no bound.
    int quant_wide_q_max = 0;
    // Block-count floor for the fp16 / 4-bit WIDE GEMV (0 = the built-in 32)
    // and its minimum q (0 = built-in 4), applied at batch*m == 1 when
    // K <= wide_q_floor_k and N <= wide_q_floor_n (0 = no limit). At m >= 2
    // the extra row dimension already fills the device and the default
    // launch measured better or tied (e.g. fp16 2048x6144 m=2 q=8 0.0230 vs
    // q=16 0.0218; int8 2048x4096 m=4 q=4 0.0328 vs q=8 0.0218). L20 (92
    // SMs) needs more blocks per slice than the 32-block default at m=1
    // (bench_matmul, gpu-med, 2026-12-22):
    //   fp16 wide: N=4096 q=8 (64 blocks) 0.0110 vs q=16 (32) 0.0131;
    //     N=6144 q=8 (96) 0.0140 vs q=16 (48) 0.0146; N=8192 q=16 (64)
    //     0.0158 vs q=32 (32) 0.0198; N=12288 q=16 (96) 0.0215 vs q=32 (48)
    //     0.0228; N=16384 q=16 (128) 0.0243 vs q=64 (32) 0.0332; K=4096
    //     N=4096 q=8 0.0164 vs q=16 0.0227; K=6144 N=2048 q=8 0.0174 vs
    //     q=4 0.0245. N=2048 q=4 would be 0.0111 vs q=8 0.0099, hence
    //     wide_q_min=8. Deep-K / huge-N shapes keep the old larger q
    //     (8192x16384 q=64 0.371 vs q=16 0.383; 2048x65536 q=256 0.370 vs
    //     q=16 0.384; lm_head q=256 0.860).
    //   4-bit wide shares this search: 2048x4096 q=8 0.0117 vs q=16 0.0157
    //     (int4), 0.0131 vs 0.0175 (nvfp4); 2048x16384 q=16 0.0230 vs q=64
    //     0.0419; 4096x4096 q=8 0.0166 vs q=16 0.0244.
    int wide_q_floor = 0;
    int wide_q_min = 0;
    int wide_q_floor_k = 0;
    int wide_q_floor_n = 0;
    // Cap q at this inside the floor region (0 = no cap). L20: 16 (the
    // moderate-N optimum measured above; N=16384 q=32 0.0256 vs q=16 0.0243).
    int wide_q_max_mid = 0;
    // Total workgroups (gx * batch * m) the fp16 / 4-bit WIDE GEMV should
    // reach at batch*m >= 2 for N <= wide_q_m_floor_n (0 = off; the shipped
    // default is the built-in 32-blocks-per-row-slice floor). H20 measured
    // this part's m=2..8 narrow shapes: k/v N=1024 and q/o/down N=2048 are
    // fastest at 64 total blocks (fp16: m=2 q=4/8/8, m=4 q=8/16/16, m=8
    // q=8/16/16) and 128 for 4-bit (half the weight bytes, so twice the
    // blocks): the built-in floor launches 256+ blocks at m=8 and loses
    // 13-28% (fp16 k/v 14.9 vs 11.6 us, q/o 18.2 vs 15.9, down 40.8 vs
    // 36.0; int4 k/v 18.9 vs 15.3, q/o 26.5 vs 22.2). The wide-N shapes
    // (gate_up N=12288, lm_head N=151936) keep the built-in floor, which
    // lands on their measured q at m=2..8.
    int wide_q_m_floor_blocks = 0;
    int wide_q_m_floor_n = 0;
    // Total-workgroup floor for the 4-bit WIDE GEMV at batch*m >= 2 on the
    // moderate-N band (wide_q_m_floor_n < N <= this; 0 = off). Same
    // halt-when-cleared search as wide_q_m_floor_blocks. H20 measured int4
    // gate_up N=12288 wanting 384 total blocks at every m>=2: m=2 q=8 36.3
    // vs q=32 37.9; m=4 q=16 52.0 vs q=32 69.5 (-25%); m=8 q=32 89.3;
    // m=1 keeps the m=1 floor's q=16 (24.5 us). lm_head (N=151936) stays
    // outside the band (q=256 is best from m=2).
    int w4_wide_q_m_floor_blocks = 0;
    int w4_wide_q_m_floor_n = 0;
    // Total-workgroup floor for the byte WIDE GEMV at every batch*m: q is
    // halved while UP_DIV(N/16, q) * batch * m < this (0 = off; q floor 4).
    // H20 (78 SMs) measured int8 gate_up N=12288 wanting 384 total blocks
    // at every m: m=1 q=4 25.2 vs q=8 28.2; m=2 q=4 34.9 vs q=8 37.5;
    // m=4 q=8 56.1 vs q=16 63.7; m=8 q=16 99.8 vs q=8 102.6. Narrow shapes
    // (N<=2048) are already at q=4 and unaffected; lm_head (m=1) lands on
    // q=16 which ties q=32 (166.9 us).
    int byte_wide_q_floor_blocks = 0;
    // Upper bound on the auto-chosen q for the byte WIDE GEMV (0 = no bound).
    // Separate from quant_wide_q_max because it must not also cap the 4-bit
    // WIDE kernel: H20 (NVIDIA H20, 78 SMs) measured lm_head (K=2048,
    // N=151936) best at q=16-32 on the 256-lane byte WIDE GEMV (m=1: q=32
    // 167.1 vs q=256 393.6; m=8: q=32 1183.8 vs q=256 1236.5), while the
    // 4-bit lm_head prefers q=256 from m=2 up (m=2 267.9 vs q=64 296.7).
    int byte_wide_q_max = 0;
    // Byte WIDE GEMV: at batch*m == 1 cap q at 8 for N <= this (0 = off).
    // L20 m=1: N=6144 q=8 0.0153 vs q=16 0.0222; N=8192 q=8 0.0155 vs q=16
    // 0.0222; N=12288 q=8 0.0220 vs q=16 0.0228; N=16384 q=8 0.0217 vs
    // q=32 0.0374. lm_head (N=151936) stays uncapped (q=128 0.444 vs q=256
    // 0.458).
    int byte_wide_q8_max_n = 0;
    // Byte GEMV: route N <= this (and batch*m <= 2) to the non-WIDE 512-lane
    // kernel instead of the byte WIDE one. L20 (ksplit512_byte on) m=1:
    // N=1024 0.0085 vs WIDE 0.0115; N=2048 0.0103 vs 0.0118; N=4096 0.0116
    // vs 0.0150; m=2: 0.0097/0.0116/0.0157 vs 0.0118/0.0131/0.0155.
    int byte_ksplit512_max_n = 0;
    // Block-count floor for the non-WIDE 512-lane fp16/byte GEMV at
    // batch*m == 1 (0 = the built-in 32). L20: q=4/8/16 at N=1024/2048/4096
    // (64 blocks) = 0.0085/0.0103/0.0116.
    int ksplit512_floor = 0;
    // Apply ksplit512_floor for batch*m <= 2, not only batch*m == 1. H20
    // measured the 64-block floor also optimal at m=2 on the non-WIDE
    // 512-lane byte kernel (N=2048 q=16 14.6 us vs q=8 13.0 us; N=1024
    // q=8 10.1 vs q=4 9.8), while leaving the m=1 rule unchanged elsewhere.
    bool ksplit512_floor_m2 = false;
    // Allow the 512-lane byte WIDE kernel (kKsplitW8Wide512). Default true;
    // L20 turns it off so its byte WIDE shapes keep the 256-lane build (the
    // 512-lane wide build is equal or behind at N>=6144 for its q values).
    bool ksplit512_w8_wide = true;
    // Allow the 512-lane fp16 WIDE kernel (kKsplitWide512). L20 measured a
    // small win (2048x2048 0.0093 vs 0.0097, 2048x12288 0.0204 vs 0.0215,
    // 6144x2048 0.0161 vs 0.0171). Off by default; only wide fp16.
    bool ksplit512_fp16_wide = false;
    // Allow the 512-lane 4-bit WIDE kernel (kKsplitW4Wide512) for narrow
    // shapes: N <= w4_wide512_max_n and batch*m <= w4_wide512_max_rows
    // (0 = off). H20 measured the 512-lane build ahead of the 256-lane one
    // on the narrow projections at m=1..4: k/v (N=1024) m=1 8.9 vs 9.1,
    // m=4 q=8 10.5 vs 11.4; q/o (N=2048) m2 q=8 11.6 vs 11.9; down
    // (K=6144, N=2048) m1 20.2 vs 22.6; at m=8 the 512-lane build needs
    // q=16 and loses 3-4% on q/o and down (23.0 vs 22.1, 56.0 vs 54.4),
    // so the gate stops at rows 4. Wide N (gate_up, lm_head) stays 256-lane.
    int w4_wide512_max_n = 0;
    int w4_wide512_max_rows = 0;
    // Stage 32 k per step in the 64-row DP4A prefill tile instead of 16. The
    // choice is a device property, not a source constant: 32 halves the
    // barrier count for 4.6 KB more shared (10.1 -> 14.7 KB on that tile).
    // GTX 1070 (2026-12-08, bench_route --w8a8): 2048x1024 at m=128
    // 123.1 -> 109.9 us, m=64 159 -> 96.8 us. The 128-row tile was measured
    // the other way (7.7 -> 13.8 KB, 200.9 -> 208.1 us), so it keeps 16 and
    // does not read this flag.
    bool dp4a_ktile32 = false;

    // Output rows (batch * m) from which the W8A8 SINT8 cooperative-matrix
    // route replaces whatever the byte GEMV / tile cascade would pick. 0 = off.
    // It is a row count because that is what the crossover is: the MMA runs a
    // 16-row tile, so below it a decode row buys one weight pass either way and
    // the WIDE GEMV's better launch wins by 2-6x, while above it the MMA's
    // shared-memory B tile stops re-reading the weight per row. Measured on
    // Thor GB10B (native iGPU, lists sint8 16x16x32; bench_route 2026-12-04,
    // m=256, min of 3): coopmat_i8 vs the 64x64 tile -- k/v 737 vs 1266 us,
    // q/o 1338 vs 2513, gate_up 7994 vs 16006, down 4018 vs 7652 (1.7-2.0x).
    // At m=1 the same kernel is 139-788 us against the WIDE GEMV's 22-133.
    // A class leaves this 0 until it has that measurement: on a device whose
    // SINT8 tile is a different shape (Ada's 16x16x32 dGPU, ARL's 8x8x32) the
    // crossover is a different number, and the opt-in VKOP_COOP_I8 still
    // reaches the route there.
    int coop_i8_min_m = 0;

    // Whether the fp16 cooperative-matrix routes may be chosen automatically.
    // true = the normal smart-selector coalition (KHR or legacy NV backend).
    // false = opt-in only via VKOP_FORCE_COOP. H20 (device 0x2329) advertises
    // only the legacy VK_NV_cooperative_matrix extension; the NV fp16 pipeline
    // builds, but its 16x16x16 tile is far slower than the split-K GEMV and
    // CUDA bridge on this part: bench_route m=2 gate_up 157.9 us / lm_head
    // 1648.6 us vs ksplit_wide512 26.2 / 241.8 us, and at m=16 it is 2.8-3.5x
    // behind the CUDA bridge on every shape (k/v 137.9 vs 39.2 us, gate_up
    // 163.4 vs 137.9, down 418.5 vs 93.8, lm_head 1710 vs 1436). So the H20
    // row disables the automatic fp16 coopmat route and leaves the pipeline
    // reachable only through the explicit VKOP_FORCE_COOP knob.
    bool coop_fp16_auto = true;

    // Required byte alignment of the INT8 coop kernels' SHARED row stride
    // (A_STRIDE / B_STRIDE in shaders/buffer/matmul_coop_i8.comp). 0 = no
    // requirement. Measured, because the Vulkan API does not report it:
    // VkCooperativeMatrixPropertiesKHR and VkPhysicalDeviceCooperativeMatrix-
    // {2}PropertiesNV carry no stride or alignment member, so whether a
    // coopMatLoad accepts a given shared stride is implementation behaviour.
    //
    // It is NOT a vendor property -- two NVIDIA driver stacks disagree:
    //   Thor GB10B, 581.1.0: accepts 36 B rows (pad 4) and is 27% FASTER
    //                         there than at 48 B; rejects nothing tested.
    //   b3 / RTX 4000 Ada, 620.73: any row stride that is not a multiple of
    //                         16 B makes coopMatLoad return the wrong matrix
    //                         silently -- pad 4 (36 B) computes err 1.6e+00
    //                         against an fp32 reference, pad 16 (48 B) and
    //                         pad 0 (32 B) are both 2.9e-03. The same rule
    //                         holds for the fp16 kernel's 2-byte elements,
    //                         so it is a byte-count rule, not an element one.
    //   Intel ARL (8x8x32): correct at pad 0, 4 and 16 -- requirement 0.
    // 16 is the conservative default: it is the natural width of the vector
    // loads these kernels do, and every implementation observed so far that
    // has a rule at all accepts 16. A class that measures "no requirement"
    // clears it and gets the pad-4 stride back.
    //
    // HOW IT IS USED: the INT8 coop modules are -DCOOP_STRIDE_RUNTIME builds,
    // so the stride is a runtime operand of coopMatLoad and this number is
    // rounded UP into the value the host pushes (ops::matmul::coop_stride_for).
    // 0 therefore does NOT mean "unpadded" -- it means "the device accepts the
    // measured 4-byte pad", which is the faster layout and what both Thor and
    // ARL keep. A nonzero value gives `width + ceil pad to this alignment`
    // (Ada: 36 -> 48, 68 -> 80). A value that would need more than 16 pad bytes
    // is refused by the module probe rather than clamped.
    int coop_shared_stride_align = 16;

    // Whether the cm2 fp16 route may REPLACE the split-K cooperative matrix
    // automatically on this class. false = opt-in only (VKOP_CM2), which is the
    // shipped default for every device that has not run the measurement.
    //
    // It is a bool and not a rows threshold on purpose. The measured win is not
    // a function of one shape dimension: cm2 beats coopmat1 by 1.2-7.3x wherever
    // coopmat1 falls back to its SPLIT-K form, and is a wash (0.98-1.01x) or a
    // small loss against the non-split form -- m=1024 breaks a pure m floor
    // (coopmat1 is non-split there yet cm2 still wins 1.4x on the wider shapes),
    // and m=512/N=2048 has cm2 LOSING. A fitted rows threshold would therefore
    // claim shapes it ties or loses on.
    //
    // What the two groups DO separate on is the engine's own reason for
    // splitting: coopmat_select_smart() splits when the tile grid cannot fill
    // the device. So the takeover is keyed on that decision directly -- see
    // select_matmul's cm2 arm -- and this flag only says "this class measured
    // it and wants the takeover". No number to drift.
    //
    // Measured on b3 / RTX 4000 Ada (620.73, bench_route --rounds 1, fp16,
    // m=64..1024 x N=1024..4096; coopmat1 via VKOP_NO_TILE, cm2 via VKOP_CM2,
    // same run; err identical route for route at 2.7e-04..4.2e-04):
    //   coopmat1 takes sklast: 156->125 357->125 562->134 763->265   (m=64)
    //                          919->125 571->125 1105->135 1505->267 (m=128)
    //                          578->124 1116->131                     (m=256)
    //                          1124->128                             (m=512)
    //   coopmat1 takes plain:  283 vs 281 550 vs 559                   (m=256)
    //                          289 vs 277 607 vs 427 1187->866        (m=512)
    //                          297 vs 271 587->425 1239->833
    //                          2432->1676                            (m=1024)
    bool coop_f16_cm2_auto = false;

    // Whether the cm2 INT8 route may replace what the byte cascade would
    // otherwise pick. false = opt-in only (VKOP_CM2), the shipped default.
    //
    // Simpler than the fp16 flag above, because the measurement is simple: cm2
    // int8 beats its alternative on EVERY m and every prefill projection. b3 /
    // RTX 4000 Ada (bench_route --rounds 1, int8 A x int8 B, W8A8, err equal
    // route for route at 2.8e-03..3.4e-03):
    //
    //   m      k/v    q/o    down   gate_up  sq4k     (cm2/dp4a speedup)
    //   16    1.45x  1.40x  1.32x   1.59x    1.38x
    //   64    1.39x  1.36x  1.37x   1.60x    1.37x
    //   256   1.50x  1.59x  1.53x   1.58x    1.34x
    //   1024  1.72x  1.61x  1.57x   1.68x    1.69x
    //
    // And against what the engine ACTUALLY picks when VKOP_DP4A is off (the
    // shipped default, tiled): 4.2-4.8x, since dp4a is itself opt-in. So unlike
    // the fp16 flag there is no shape band to carve out -- only the operand
    // contract the route already enforces (int8 A from a QuantizeLinear, even
    // N, K % 32) and the decode floor (batch*m > 8) separating it from the
    // split-K GEMV.
    bool coop_i8_cm2_auto = false;

    // Which 16x16x16 coopmat geometry this device class wants when the shape
    // admits more than one. The accumulator tile is the largest lever on the
    // non-cm2 prefill path, and the right answer is NOT the same on every
    // class -- the two measured parts disagree.
    //
    // 0 = 128x128 (4x2), 1 = prefer the 256x128 (8x2) big tile. Any shape the
    // preferred one does not fit still falls back down the ladder; this only
    // decides the order.
    //
    // b3 / RTX 4000 Ada (bench_matmul, VKOP_CUDA=0 so the cuda route stays out,
    // VKOP_NO_CM2_AUTO=1, GPU lock held, interleaved A/B, ms):
    //
    //   K     N       M     8x2    4x2    4x4i
    //   2048  4096   1024   1.240  0.928  0.655
    //   2048  4096   4096   4.597  3.176  2.377
    //   2048  6144   4096   6.876  4.720  3.488
    //   2048  12288  4096  13.483 10.116  6.973
    //   2048  16384  4096  17.688 12.835  9.418
    //   4096  4096   4096   9.019  6.105  4.490
    //   4096  12288  1024   6.698  4.972  3.311
    //   2048  151936 1024  40.666 30.490 21.679
    //
    // 8x2 is never fastest there -- it is 1.35-1.88x behind 4x4i and 1.34-1.47x
    // behind 4x2 on every shape measured, including the square 4096^3 it was
    // tuned on. The 100-byte spill on its 202 vector registers costs more than
    // its halved A traffic buys.
    //
    // PPU measured the opposite: 8x2 1740/3125 us against 4x2 2061/3722 at
    // m=1024/2048, 4096 cubed (see pick_coop_geo's comment in ops/Matmul.hpp),
    // so that class keeps 8x2. Hence a profile field rather than one order for
    // both: neither measurement is wrong, they are different devices.
    int coop_big_geo = 1;

    // Whether this class wants the 128x256 (4x4i) tile ahead of everything
    // else. Same reason as coop_big_geo: the tile that wins is a property of
    // the device's register file, not of the shape.
    //
    // Ada (b3, same sessions and method as the table above) prefers 4x4i by
    // another 1.36-1.55x over 4x2 -- 4096^3 2.377 vs 3.176 ms, N=12288/m=4096
    // 6.973 vs 10.116, lm_head 2048x151936/m=1024 21.679 vs 30.490. It is also
    // 1.55x ahead of its own contiguous-staging control (4x4c 3.760), which is
    // what the interleaved store/fetch mapping buys when both sides agree.
    //
    // PPU measured 4x4i exactly TYING 8x2 (1490.6 vs 1490.8 us at m=2048,
    // K=N=4096) and never beating it, so that class leaves this 0 and keeps its
    // existing order.
    //
    // 4x4i's guarded path (N not a multiple of the 256-wide tile) was silently
    // wrong until the fetch was made to use the same thread->word map as the
    // interleaved store; see fetch_a/fetch_b in matmul_coop16.comp. That fix is
    // not Ada-specific, so this flag does not guard against it.
    int coop_wide_geo = 0;

    // coopvec shared-matrix VMM tile ladder. The module is built in three M_BLK
    // variants (32/64/128 columns of W per invocation, kCoopvecMBlk / Mid /
    // Wide); the selector picks the WIDEST rung whose m threshold is met AND
    // that divides N -- the rung sets the kernel's gx = ceil(n/M_BLK) and its
    // matrixInterpretation width, so a rung that does not divide n would read
    // past the weight rows (the ladder falls back down until one divides n;
    // 32 divides whatever 128 did, so a fallback never breaks the gate).
    //
    // The thresholds are the m at which the wider tile overtakes the narrower
    // one: the tile per instruction grows with the rung while the workgroup
    // count (N/M_BLK)*(m/32) shrinks, and the crossover is where the larger
    // vector-MMA stops paying for its own prologue. Measured on Thor GB10B
    // (N=K=2048, bench_route --stat min, 2026-12-08), coopvec_vmm us per M_BLK:
    //   m=32:  93(32) 100(64) 186(128)     -> 32
    //   m=64: 187    117     191           -> 64
    //   m=128:305    260     208           -> 128
    //   m=512:1067   802     734           -> 128
    //   m=4096:8025  5957    5091          -> 128  (-37% vs the 32 default)
    // So the optimum is min(m,128) over these rows; a rung is 0 = never pick it
    // (stay narrower), which is the shipped default for every device that has
    // not run this sweep -- coopvec is Thor-only so far. A device whose memory
    // system differs sets its own crossover here, exactly as coop_i8_min_m does.
    int coopvec_mblk_mid_min_m = 0;  // m >= this -> kCoopvecMBlkMid (64)
    int coopvec_mblk_wide_min_m = 0; // m >= this -> kCoopvecMBlkWide (128)

    // Attention (ops/Attention.hpp), 0 = the op's built-in default. The
    // attributes and VKOP_ATTN_* variables of the same name still win.
    // Split-KV decode: the workgroup count the split aims for (op default 512).
    int attn_split_target_wgs = 0;
    // Query rows from which the tiled flash kernel replaces the row kernel
    // (op default 48).
    int attn_flash_min_rows = 0;
    // Whether split-KV decode may take the GQA head-pair module
    // (buffer_attention_split_*_gqa). That form folds each K/V word into both
    // q heads of a kv head's group (SCORE_DOT2/ACC_PAIR2), reading a K/V slice
    // once instead of once per q head -- so it halves the slice's DRAM traffic
    // at the source, with no reliance on cache retention. The module also
    // costs 6 KiB more workgroup storage than the plain build, which is
    // charged per workgroup regardless of the runtime branch; that is why the
    // two are separate modules at all. Off by default: only a part that
    // measured a win turns it on.
    bool attn_gqa_merge = false;

    // Minimum batch*m for the CUDA bridge's GEMM arm (ops/Matmul.hpp
    // try_cuda; VKOP_CUDA_MIN_ROWS still overrides when set). 0 = the op's
    // built-in 128, the prefill-only policy every device shipped with.
    //
    // On a device whose Vulkan non-coopmat prefill tile is slow, the
    // cp.async bridge wins far earlier than 128 rows. Measured on L20
    // (bench_matmul, gpu-med, 2048x4096 unless noted), CUDA vs the Vulkan
    // route the selector would otherwise take:
    //   fp16  m=9..127: tiled_ks 0.111-0.160 ms -> cuda_f16_sk 0.041-0.047 ms
    //         (m=120 0.1597 -> 0.0474, 3.4x; N=12288 m=16 0.303 -> 0.085)
    //   int8  m=16: tiled 0.152 -> cuda_s8 0.048 (3.2x)
    //   int4  m=16: tiled 0.116 -> cuda_int4 0.049 (2.4x)
    //   nvfp4 m=16: tiled 0.134 -> cuda_nvfp4 0.078 (1.7x)
    // Below 9 rows the split-K GEMV already wins (int8 m=8 0.029 vs 0.046,
    // fp16 m=5 0.030 vs 0.041), and L20's tiled_min_m is 9, so 9 is the
    // crossover between those two bands.
    //
    // The dense fp16/bf16 arm has a second, wide-N early entry: at rows >=
    // cuda_min_rows_wide (6) with N >= cuda_wide_n (4096) it beats both the
    // GEMV and the tile on L20 (bench_matmul, gpu-med):
    //   m=6: 2048x4096 cuda 0.041 vs GEMV 0.043-0.053; 2048x6144 0.049 vs
    //        0.058; 2048x12288 0.086 vs 0.110
    //   m=7/8: 4096x4096 0.060-0.069 vs GEMV 0.097-0.110; 8192x8192 0.209 vs
    //        0.379; 8192x16384 0.439 vs 0.815
    // At m=5 it loses the narrow shapes (2048x4096 0.041 vs 0.033) and at
    // N<=4096 the GEMV holds through m=8 (2048x2048 m=7/8 ~0.032 vs 0.034),
    // so both gates stay. byte/4-bit arms stay on the GEMV through m=8
    // (int8 2048x12288 m=7 0.066 vs cuda 0.088; int4 0.072 vs 0.091).
    //
    // Ada (native-mma16) uses the same 9 / 6 / 4096 triple (b3 2026-12-24,
    // bench_matmul, gpu-med): dense bf16 and int4/int8/fp8/4-bit weights win
    // 1.2-8x on cuda_* at M=9..127; dense fp16 wins most shapes at K>=1536
    // but loses to cm2 on small shapes, so ops/Matmul.hpp try_cuda keeps a
    // handful of dense-fp16 / int4-bf16 small-shape floors on the Ada row
    // (M>=128 and VKOP_CUDA_MIN_ROWS overrides are untouched). The m=6..8
    // wide-N entry wins 1.02-5.8x on every N>=4096 shape measured.
    int cuda_min_rows_wide = 0;
    int cuda_wide_n = 0;
    int cuda_min_rows = 0;
};

// First matching row wins; the last row is the generic default.
const DeviceProfile &device_profile_for(const DeviceTraits &traits);


// Built-in row lookup by profile name, for a CSV row's `base` column.
// Returns nullptr when the name is not a built-in profile.
const DeviceProfile *builtin_device_profile(const std::string &name);

// `DeviceClass` name -> enum, the inverse of device_class_name().
bool device_class_from_name(const std::string &name, DeviceClass *out);

// Narrows a VulkanDevice to the facts above. This is the only bridge between
// the Vulkan objects and the table, and it belongs at device-init time: cache
// the result, do not call it per dispatch.
DeviceTraits device_traits_from(VulkanDevice &dev);

// The 8x8x8 coopmat kernels (matmul_coop8 / attention_flash_coop8 /
// conv_coop8) are an off-spec Apple path: MoltenVK does not list
// VK_KHR_cooperative_matrix, but SPIRV-Cross lowers an 8x8 coopmat to Metal
// simdgroup_matrix. That lowering is an Apple-silicon capability - the
// MoltenVK builds running on AMD/Intel Macs reject the pipeline with
// VK_ERROR_INITIALIZATION_FAILED. Gate on driver and vendor together so those
// machines go straight to the SIMT kernels instead of paying a failed
// vkCreateComputePipelines (and printing a rejection) on first use.
// Calibrated on an M5 Max; the capability is Apple7+, so it is deliberately
// not pinned to one M-series SKU.
bool device_supports_apple_coop8(const DeviceTraits &traits);

// ---------------------------------------------------------------------------
// MatMul routing
// ---------------------------------------------------------------------------

// One route per kernel module (or module pair) the op can dispatch. The tags
// match the strings MatMul::set_route() publishes, so a parity test can compare
// a plan against VKOP_MATMUL_ROUTE=1 output unchanged.
enum class MatmulRoute {
    kReduce = 0,
    kReducePack,
    kFusedFp16,
    kQuad4,
    kKsplit,
    kKsplit512,
    kKsplitWide,
    kKsplitWide512,
    // 4-bit weight, eight columns per lane: one uint32 per k holds the lane's
    // whole octet, so the weight load is a quarter of the fp16 WIDE form's
    // bytes for the same column count. A separate route rather than a flag on
    // kKsplitWide because the launch geometry differs (8 columns per lane vs
    // the int8 WIDE kernels' 16) and the pipeline must be the -DW8_WIDE
    // module: the general module has no such kernel, and routing 4-bit there
    // silently ran the 4-column matmul16_w4_ksplit with a quarter of the
    // needed grid.
    kKsplitW4Wide,
    // The same 4-bit kernel in the -DKSPLIT512 build: KS_LANES 256 -> 512, so
    // q * n_slice has twice the headroom and a wide-N projection can keep a
    // deep per-lane K walk AND a wide launch at the same time.
    kKsplitW4Wide512,
    kKsplitW8Wide,
    kKsplitW8Wide512,
    // int8 x int8 split-K GEMV whose inner loop is the packed 4x8 integer dot
    // product (`dotPacked4x8EXT`): four weight bytes and four activation bytes
    // per instruction, accumulated in int32. Opt-in via VKOP_DP4A because the
    // kernel only pays off when the weight stream is the bottleneck; see the
    // rule row in core/KernelSelect.cpp. The int32 accumulator is exact only
    // while K * 128 * 128 < 2^31 (K <= 131071), and the gate refuses past that
    // -- note the commonly quoted K < 133152 bound is itself wrong, see
    // kDp4aMaxK.
    kKsplitW8A8Dp4a,
    // The prefill form of the same gate: the 64x64x16 shared-memory tile with
    // the packed dot product inner loop. The GEMV above reads the whole weight
    // per output row, so it is only worth it while batch*m <= 8; past that the
    // tile stages the weight once per 64-row block. Opt-in with the same
    // VKOP_DP4A switch, and only reachable when A is already int8.
    kTiledW8A8Dp4a,
    // The 128-row, double-buffered form of the same tile: one weight load
    // feeds twice the rows and the next K step's loads hide under the current
    // dot loop. Opt-in (VKOP_DP4A_TILE2) and only above a block-count floor
    // where halving the grid in M still fills the device.
    kTiledW8A8Dp4a2,
    // Same 64x64 tile as kTiledW8A8Dp4a with a 32-k stage (-DDP4A_K32); only
    // offered when DeviceProfile::dp4a_ktile32 says this device wants it.
    kTiledW8A8Dp4aK32,
    // The cm2 form of the same prefill band: int8 x int8 with the tensor-
    // addressing load and a workgroup-scope accumulator (see
    // shaders/buffer/matmul_coop_i8_cm2.comp). It shares tiled_w8a8_dp4a's
    // operand contract -- int8 A from the graph's QuantizeLinear plus a
    // per-tensor a_scale, int8 B, per-column weight scale, packed half2 out --
    // so those two are the pair that A/B against each other; it is NOT a
    // competitor to kCoopmatI8, which takes an fp16 A and quantizes it itself.
    kCoopmatI8Cm2,
    // The fp16 sibling: same kernel, -DF16W, K=16 instead of 32. Against the
    // shipped fp16 prefill route (coopmat_sklast / the 128x128 tile) rather
    // than against dp4a, which is int8-only.
    kCoopmatF16Cm2,
    kTiled,
    kTiledKs,
    kCoopmat,
    kCoopmatSplitK,
    kCoopmatInwg,
    // coopmat + split-K with grid.z = batch*SK (true parallel K split, not
    // workgroup-internal serial passes). One dispatch, each slice writes fp32
    // partials to a global buffer; the tail block reduces and writes half2
    // directly. Boundary conditions on the partial buffer / atomic counter
    // are resolved by the shader (matmul_coop*.comp -DSK_LASTBLOCK).
    // Host-side guard (not yet active while shader lands): SK ∈ [2, 8],
    // K/SK >= 2*K_BLOCK (= 32), N even, ACC_M=ACC_N=1 only.
    kCoopmatSkLast,
    kCoopmatI8,
    // fp8 x fp8 cooperative-matrix GEMM (shaders/buffer/matmul_coop_fp8.comp),
    // the fp8 sibling of kCoopmatI8. Same operand contract shape -- a byte
    // weight with a per-output-column scale and the activation scale in
    // uPC.epi_scale -- but BOTH operands are fp8, and the accumulator is fp32
    // rather than int32, so the scale leaves the K loop exactly as it does for
    // the int8 route.
    //
    // It is the DP4A-form contract, not the int8 coop contract: A arrives
    // ALREADY quantized (the converter folds a QuantizeLinear into this node and
    // sets `a_scale`), so the kernel stages bytes and never quantizes. The int8
    // route is the opposite (fp16 A, per-row amax inside the kernel) -- reading
    // one as the other is a silent wrong answer, which is why this is a route
    // of its own and not a flag on the int8 one.
    //
    // Needs VK_EXT_shader_float8's MMA half (DeviceTraits::shader_float8_coopmat)
    // plus a listed E4M3/E5M2 tile; the accumulator width the shader declares is
    // fp32. See coopmat_fp8_applies for the gates.
    kCoopmatFp8,
    kDownActFold,
    kAttnSoftmax,
    // fp16 shared-matrix vector MMA (VK_NV_cooperative_vector). One weight band
    // is shared by a whole workgroup of activation rows -- the "one matrix,
    // many vectors" form the extension calls its fast path. Measured on Thor
    // ~90 GB/s at m>=32 where the engine's own coopmat_sklast route gets
    // 13-15 GB/s, but only ~25 GB/s at m=1 (there the workgroup's 32 lanes have
    // no shared matrix to cooperate on, so the primitive's fast path never
    // engages and the split-K WIDE GEMV wins by 5-7x). Gated to transB==1 (the
    // [N,K] layout coopvec reads row-major) and m > 1. Auto-selected from the
    // device capability (the module built and the fp16 combo present) plus the
    // shape gate -- the m>=32 floor already excludes the m=1 regime where it
    // loses, so no opt-in is needed. VKOP_NO_COOPVEC kills it.
    kCoopvecVmm,
    // coopvec shared-matrix VMM with the SwiGLU gate/up fold fused into the
    // dispatch (shaders/coopvec/matmul_coopvec_vmm_act_ilv.comp). One dispatch
    // computes gate = Wg.x and up = Wu.x in its two halves and stores
    // silu(gate)*up -- the engine's own swiglu fold (fuse_swiglu_gate_up) but on
    // the shared-matrix geometry. It reads the converter's EXISTING interleaved
    // [2*N_up, K] transB=1 weight (rows 8q+r gate, 8q+4+r up), so it needs no
    // converter change; the gate/up pair is assembled with a scalar shuffle
    // inside the kernel. Measured on Thor 2.4-2.9x the engine's own tiled128
    // swiglu route at m>=128 (2026-12-08, N=K=2048), correct to ~9e-4.
    kCoopvecSwiglu,
    // coopvec shared-matrix VMM at int8 precision with the activation quantized
    // to int8 AT RUNTIME (shaders/coopvec/matmul_coopvec_vmm_w8a8.comp). This is
    // the int8-weight sibling of kCoopvecVmm, and it matches the engine's
    // DEFAULT int8 contract (kCoopmatI8): A is fp16, the kernel quantizes it
    // per output ROW, the int8 weight's per-column scale leaves the inner loop,
    // and the output is fp16. It is NOT the opt-in W8A8/dp4a contract (which
    // takes an already-int8 A); see coopvec_w8a8_applies.
    //
    // The weight layout is the converter's byte-weight layout, [K, N] transB=0,
    // read as an N x K COLUMN-MAJOR matrix -- the spec forbids transpose=true
    // with RowMajor, and a stored [K, N] row-major matrix is exactly the N x K
    // matrix stored column-major, so this reads the real payload with no
    // re-lay. Measured on Thor 1.8-2.1x the engine's coopmat_i8 over m=64..1024
    // (N=K=2048), correct to ~3e-4. Auto-selected; VKOP_NO_COOPVEC kills it.
    kCoopvecW8A8,
};

const char *matmul_route_tag(MatmulRoute route);

// Compile-time geometry of the coopvec shared-matrix VMM module
// (shaders/coopvec/matmul_coopvec_vmm.comp, archive keys coopvec_matmul_coopvec_vmm
// and its _m64 / _m128 rungs). The selector's gates and the op's dispatch must
// agree on these exactly -- a mismatch silently drops rows or reads past K, so
// the rungs come from the same CMake cache values (VKOP_COOPVEC_MBLK /
// VKOP_COOPVEC_MBLK_MID / VKOP_COOPVEC_MBLK_WIDE / VKOP_COOPVEC_KBLK) via
// target_compile_definitions; the defaults below are the fallback for a
// translation unit built without them.
// Every rung is also the extension's per-invocation result width; all must be
// <= maxCooperativeVectorComponents (512 on Thor), which 32/64/128 and 256 do.
#ifndef VKOP_COOPVEC_MBLK
#define VKOP_COOPVEC_MBLK 32
#endif
#ifndef VKOP_COOPVEC_MBLK_MID
#define VKOP_COOPVEC_MBLK_MID 64
#endif
#ifndef VKOP_COOPVEC_MBLK_WIDE
#define VKOP_COOPVEC_MBLK_WIDE 128
#endif
#ifndef VKOP_COOPVEC_KBLK
#define VKOP_COOPVEC_KBLK 256
#endif
// The narrow (base) rung. coopvec_vmm_applies() only admits a shape that at
// least one rung divides; coopvec_mblk_rung() then widens it to Mid/Wide.
constexpr int kCoopvecMBlk = VKOP_COOPVEC_MBLK;
constexpr int kCoopvecMBlkMid = VKOP_COOPVEC_MBLK_MID;
constexpr int kCoopvecMBlkWide = VKOP_COOPVEC_MBLK_WIDE;
constexpr int kCoopvecKBlk = VKOP_COOPVEC_KBLK;

// The cm2 int8 tile, matching shaders/buffer/matmul_coop_i8_cm2.comp's WG_M /
// WG_N / CK. The dispatch grid is (n/WG_N, m/WG_M, batch), so the host and the
// module must agree or tiles are silently skipped -- the same contract every
// tile route in this file has.
//
// TileK is not part of the grid: it is the cooperative matrix's K extent, which
// the shader declares as CK and the geometry gate below checks against the
// device's workgroup-scope K granularity. Keeping it a named constant is what
// stops "the gate checks 32" from drifting away from "the shader compiles 32" --
// a mismatch there would pass the gate for one geometry while dispatching
// another, which is exactly the class of silent-wrong-answer bug this file has
// been bitten by before.
//
// MEASURED (Ada, driver 620.73.04): workgroup-scope K granularity is 32 for
// SINT8 and 16 for fp16, so 32 is the only legal int8 choice -- a -DCK=64 build
// ran, was 3.4% faster, and returned the right answer, all under undefined
// behaviour. Do not raise this without re-reading the device's
// flexible-dimensions table; cooperative_matrix_geometry_ok() will refuse the
// route if you do, which is the intended failure.
// M and N come from CMake so the host grid and the .spv the archive carries are
// the SAME numbers by construction (the coopvec M_BLK rungs use this pattern).
// Hard-coding them here and passing them to glslc separately is what would let
// the two drift; a drift skips or double-covers tiles and the only symptom is a
// wrong answer on some shapes.
#ifndef VKOP_CM2_TILE_M
#define VKOP_CM2_TILE_M 64
#endif
#ifndef VKOP_CM2_TILE_N
#define VKOP_CM2_TILE_N 64
#endif
#ifndef VKOP_CM2_WG_SIZE
#define VKOP_CM2_WG_SIZE 256
#endif
constexpr int kCoopmatI8Cm2TileM = VKOP_CM2_TILE_M;
constexpr int kCoopmatI8Cm2TileN = VKOP_CM2_TILE_N;
// K is NOT a build switch: 32 is the only granularity Ada lists for SINT8 and
// 16 for fp16 (see the shader's #error and DeviceTraits::coopmat2_flex_k).
constexpr int kCoopmatI8Cm2TileK = 32;
constexpr int kCoopmatF16Cm2TileK = 16;
// The cm2 kernel's local_size_x (matmul_coop_i8_cm2.comp's `layout(local_size_x
// = 256)`), from the same CMake cache value the shader is compiled with.
//
// This is a GEOMETRY input, not just a launch parameter. VK_NV_cooperative_
// matrix2's flexible-dimensions table is keyed on it: "workgroupInvocations is
// the number of invocations in the local workgroup when this combination of
// values is supported", and "for a given type combination, if multiple
// workgroup sizes are supported there may be multiple
// VkCooperativeMatrixFlexibleDimensionsPropertiesNV structures with different
// granularities". Ada lists three such sets -- 32 | 64 invocations at M%16 N%16,
// 128 at M%32 N%16, 256 at M%32 N%32 -- so a query answered from the wrong row
// checks the wrong granularity. See cooperative_matrix_geometry_ok.
constexpr uint32_t kCoopmatCm2WorkgroupSize = VKOP_CM2_WG_SIZE;

// Workgroup width (local_size_x) of the VMM module. The kernel must return
// BEFORE coopVecMatMulNV for a lane whose activation row is >= M, and that op
// is collective across the workgroup -- a partial workgroup (M not a multiple
// of LXSIZE) puts lanes on either side of a barrier-less collective, which
// returned garbage at m=16 and lost the device under the bench_route sweep.
// The route therefore requires M % kCoopvecLXSize == 0.
constexpr int kCoopvecLXSize = 32;

// The largest K for which a signed int8 x int8 -> int32 accumulation stays
// exact. Every term is at most 128*128 = 16384 (int8 encodes -128), so the sum
// fits in int32 while K <= 131071. Shared by the dp4a routes and the coopvec
// W8A8 route: any int32-accumulating int8 GEMM has this bound, and past it the
// accumulator wraps to plausible garbage with no error, so the gates fail
// closed. Real models (K <= ~20k) sit far below it.
constexpr int kDp4aMaxK = 131071; // largest K with K * 128 * 128 < 2^31

// Pure: the M_BLK rung (one of kCoopvecMBlk / Mid / Wide) the coopvec VMM
// route should use for this shape, given a device's tile-ladder thresholds.
// This is the whole "runtime selection" -- a function of the device profile
// and the shape, not a per-run measurement.
//
// It takes the WIDEST rung whose threshold is met AND that divides n, dropping
// a rung at a time; kCoopvecMBlk is the floor and divides whatever the wider
// rungs do, so the result is always a legal M_BLK. mid_min_m / wide_min_m are
// DeviceProfile::coopvec_mblk_mid_min_m / _wide_min_m; a threshold of 0 means
// the rung is never picked.
//
// One definition, in core/KernelSelect, is the single source of truth: the
// selector calls it to set MatmulPlan::coopvec_mblk, and the op calls it (via
// the plan) so the pipeline and the dispatch grid cannot disagree.
int coopvec_mblk_rung(int n, int m, int mid_min_m, int wide_min_m);

enum class WeightKind {
    kFp16 = 0,
    kInt8,
    kFp8,
    kInt4,
    kNvfp4,
    // A bfloat16 weight. Same storage as fp16 (two 16-bit values per word) and
    // no scale, so it shares every fp16 GEMV / tile / reduce route and its
    // gates (the shader swaps the B unpack, uPC.bf16). The rows that test
    // `weight == kFp16` exclude it on purpose: the KHR cooperative-matrix
    // modules (matmul_coop*.comp other than the Apple coop8) and the fused
    // softmax have no bf16 read, and the down_act fold row refuses it
    // explicitly. The Apple coop8 GEMM is reached through the tiled route and
    // does convert a bf16 B in its shared-memory stage.
    kBf16,
};

struct MatmulShape {
    int batch = 1;
    int m = 1;
    int k = 0;
    int n = 0;
    // Up-projection width, i.e. the down fold's contraction. Only read when the
    // down_act feature is set; -1 means "not a fold".
    int n_up = -1;
    bool operator==(const MatmulShape &o) const {
        return batch == o.batch &&
               m == o.m &&
               k == o.k &&
               n == o.n &&
               n_up == o.n_up;
    }
    bool operator!=(const MatmulShape &o) const { return !(*this == o); }
};

struct MatmulFeatures {
    bool fp16 = true;
    bool transB = false;
    WeightKind weight = WeightKind::kFp16;
    // True when A is an int8 tensor (the activation is quantized, not the
    // value the kernel dequantizes). Only the W8A8 DP4A route consumes it;
    // every other route requires a float A, and core::require_float_elem
    // still enforces that for them (see ops/Matmul.hpp).
    bool a_int8 = false;
    // True when A is an fp8 tensor: the graph folded a QuantizeLinear/Dequantize
    // pair whose output is FLOAT8E4M3FN/E5M2 into this node, exactly as the
    // int8 `a_int8` case folds an int8 one. Only kCoopmatFp8 consumes it. It is
    // a separate flag rather than `!a_int8` because the two contracts differ in
    // what the kernel does with A: the int8 coop kernel takes an fp16 A and
    // quantizes it itself, while this one stages bytes the graph already
    // produced. A route that reads one as the other is a silent wrong answer.
    bool a_fp8 = false;
    int group_size = 0;
    // Attention QK^T epilogue: the converter folded scale/bias into this MatMul.
    bool epi_bias = false;
    // The trailing Softmax can be fused into the QK^T kernel.
    bool attn_softmax = false;
    // SwiGLU down-projection fold (x, Wd, Wg, Wu).
    bool down_act = false;
    // SwiGLU gate/up fold (fuse_swiglu_gate_up): B is Wg/Wu interleaved four
    // columns at a time, [K, 2*N_up], and the result is silu(x.Wg) * (x.Wu).
    // The fp16 WIDE split-K GEMV and the Apple 8x8x8 coopmat GEMM apply the
    // activation in their own epilogue (uPC.wide == 2). Every route that
    // writes fp32 to the flat scratch buffer -- including the generic
    // cooperative-matrix GEMM -- gets it from the pack pass instead
    // (matmul_pack.comp's swiglu mode), so selection does not exclude it.
    bool swiglu = false;
    // A bf16 weight (weight == kBf16) that holds at least one element past
    // fp16's range (|w| > 65504, inf or NaN): the converter's bit scan sets the
    // node attribute bf16_wide=1 (onnx2vkop/bf16_weights.py), and LoadModel
    // sets it too for a file written without the attribute. The tile routes
    // (kTiled, kTiledKs and the Apple coop8 GEMM reached through kTiled) stage
    // B as half, which would clamp those elements, so they reject it; the GEMV
    // and column-parallel routes decode bf16 straight to fp32 and take it.
    // Ignored for every other weight kind.
    bool bf16_wide = false;
    // A is a bf16 ACTIVATION (--act bf16): the op runs its _bf16
    // module, and only some of its routes read A through the bf16 decode.
    // Selection keeps to those (matmul_route_takes_bf16_act): the split-K
    // GEMV (256- and 512-lane) and its WIDE forms, the even-N fused kernel,
    // the tile route (the 64x64 and 128x128 SIMT tiles and the Apple coop8
    // GEMM, which stages bf16 under exact power-of-two row/column scales),
    // tile-split-K (its own _bf16 deposit/fold builds), reduce_pack (the pack
    // pass encodes bf16) and the fused attn_softmax row kernel. Excluded:
    // the KHR cooperative-matrix routes (fp16-only fragments with no scaled
    // stage, and no device here to verify one) and the down_act fold
    // (matmul_down_act.comp reads fp16 only). When none of the kept routes
    // fits the shape, the plan is whatever the full table picks, and the op
    // refuses it by name.
    bool act_bf16 = false;
    bool operator==(const MatmulFeatures &o) const {
        return fp16 == o.fp16 &&
               transB == o.transB &&
               weight == o.weight &&
               a_int8 == o.a_int8 &&
               a_fp8 == o.a_fp8 &&
               group_size == o.group_size &&
               epi_bias == o.epi_bias &&
               attn_softmax == o.attn_softmax &&
               down_act == o.down_act &&
               swiglu == o.swiglu &&
               bf16_wide == o.bf16_wide &&
               act_bf16 == o.act_bf16;
    }
    bool operator!=(const MatmulFeatures &o) const { return !(*this == o); }
};

// The routes a bf16 activation may take (see MatmulFeatures::act_bf16). The
// op checks the selected plan against this before dispatching.
bool matmul_route_takes_bf16_act(MatmulRoute route);

// What the op actually managed to build. A route whose module is missing (driver
// refusal, archive without the key) must fall through, so availability is an
// input to selection rather than something the selector discovers.
struct MatmulAvailability {
    bool coopmat = false;
    int coop_bm = 0;  // built fp16 coop tile's workgroup M (0 = none)
    int coop_bn = 0;
    // At least one reachable fp16 coop module packs half2 straight into the
    // output instead of writing flat fp32 to scratch for a following pack
    // pass (matmul_coop.comp's DEFAULT build vs coop16.comp's). That epilogue
    // forms each word from (col, col+1) of one row, so it is only correct for
    // EVEN N: with odd N every other word straddles two rows. The
    // scratch+pack family has no such constraint (the pack pass sees a flat
    // element stream). Set by the op from what it actually probed.
    bool coop_self_pack = false;
    bool coopmat_i8 = false;
    // The fp8 cooperative-matrix module built and the driver accepted it, AND
    // the device lists the fp8 MMA tile. Unlike coopmat_i8 this is not a "some
    // tile" flag: the fp8 kernel has one shape on every device measured, so the
    // op probes it directly. Prefill hardware without VK_EXT_shader_float8's
    // cooperative-matrix half leaves this false and the table falls through.
    bool coopmat_fp8 = false;
    bool ksplit512 = false;
    bool w8_wide = false;
    bool w8_wide512 = false;
    // The -DW8_WIDE module built and was accepted by the driver. The 4-bit
    // WIDE GEMV lives in that same module (its main() dispatches on uPC.w4),
    // so w8_wide covers it -- kept separate anyway so a future split of the
    // module does not silently disable one of the two.
    bool w4_wide = false;
    // The DP4A module probed and built (op side). Its route ALSO needs
    // DeviceTraits::integer_dot_product_packed, because the pipeline cannot
    // even be created without the feature.
    bool w8a8_dp4a = false;
    // The tiled DP4A module (buffer_matmul_dp4a_tiled_fp16) probed and built.
    // Same device feature requirement as w8a8_dp4a.
    bool w8a8_dp4a_tiled = false;
    // The 128x64 double-buffered module (buffer_matmul_dp4a_tiled2_fp16).
    bool w8a8_dp4a_tiled2 = false;
    // The -DDP4A_K32 build of the 64-row tile; same device feature gate.
    bool w8a8_dp4a_tiled32 = false;
    bool tile_ks_split = false;
    bool tile_ks_fold = false;
    bool down_act = false;
    // The coopvec shared-matrix VMM module (shaders/coopvec/matmul_coopvec_vmm)
    // built and accepted by the driver. Needs both the archive key
    // (VKOP_GLSLC_HAS_COOPVEC at build time) and the device's fp16 coopvec
    // capability -- the op consults DeviceTraits::coopvec_fp16 before setting
    // this, so the selector sees one boolean.
    bool coopvec_vmm = false;
    // The coopvec SwiGLU-folded sibling (matmul_coopvec_vmm_swiglu). Same
    // capability gate as coopvec_vmm -- the two modules are built together by
    // VKOP_GLSLC_HAS_COOPVEC and need the same fp16 combo -- but a separate
    // flag, because a build or driver that took one and not the other must not
    // let the selector admit a shape the dispatch then cannot run.
    bool coopvec_swiglu = false;
    // The int8 coopvec W8A8 module (matmul_coopvec_vmm_w8a8) built and accepted
    // by the driver. Same build gate as the other two coopvec modules
    // (VKOP_GLSLC_HAS_COOPVEC) plus the device's int8 coopvec combo; a separate
    // flag so a driver that takes one and not the other cannot admit a shape
    // the dispatch then fails to run. The device capability half is
    // DeviceTraits::coopvec_int8 (the S8/S8 row of the property table).
    bool coopvec_w8a8 = false;
    // The cm2 int8 MatMul module (buffer/matmul_coop_i8_cm2) built and accepted
    // by the driver. This one needs a device that enabled BOTH cm2 features
    // (DeviceTraits::coopmat2): OpCapability CooperativeMatrixTensorAddressingNV
    // is module-wide, so a device without it rejects the whole module at
    // pipeline creation.
    bool coopmat2_i8 = false;
    // The fp16 build of the same cm2 kernel (buffer/matmul_coop_f16_cm2). A
    // separate flag because the element type is part of the module: a device
    // can list the SINT8 workgroup geometry and not the fp16 one, or the build
    // can carry one key and not the other. The kernel is otherwise identical,
    // so the two share every shape gate.
    bool coopmat2_f16 = false;
    bool operator==(const MatmulAvailability &o) const {
        return coopmat == o.coopmat &&
               coop_bm == o.coop_bm &&
               coop_bn == o.coop_bn &&
               coop_self_pack == o.coop_self_pack &&
               coopmat_i8 == o.coopmat_i8 &&
               coopmat_fp8 == o.coopmat_fp8 &&
               ksplit512 == o.ksplit512 &&
               w8_wide == o.w8_wide &&
               w8_wide512 == o.w8_wide512 &&
               w4_wide == o.w4_wide &&
               w8a8_dp4a == o.w8a8_dp4a &&
               w8a8_dp4a_tiled == o.w8a8_dp4a_tiled &&
               w8a8_dp4a_tiled2 == o.w8a8_dp4a_tiled2 &&
               w8a8_dp4a_tiled32 == o.w8a8_dp4a_tiled32 &&
               tile_ks_split == o.tile_ks_split &&
               tile_ks_fold == o.tile_ks_fold &&
               down_act == o.down_act &&
               coopvec_vmm == o.coopvec_vmm &&
               coopvec_swiglu == o.coopvec_swiglu &&
               coopvec_w8a8 == o.coopvec_w8a8 &&
               coopmat2_i8 == o.coopmat2_i8 &&
               coopmat2_f16 == o.coopmat2_f16;
    }
    bool operator!=(const MatmulAvailability &o) const { return !(*this == o); }
};

// Env-backed tuning knobs, resolved once. Defaults are the shipped values; see
// matmul_knobs_from_env() for the VKOP_* spelling of each.
struct MatmulKnobs {
    // VKOP_KSPLIT_FLOOR: the byte WIDE / DP4A GEMV block floor. 0 = take the
    // device profile's ksplit_floor.
    int ksplit_floor = 0;
    // VKOP_KSPLIT_Q: pin the column quads / 8-column groups per block. 0 = auto.
    int ksplit_q = 0;
    // VKOP_KSPLIT_WIDE: -1 force off, 0 auto (per-N threshold), +1 force on.
    int wide_force = 0;
    // 0 = take the device profile's threshold.
    int wide_threshold_fp16 = 0;
    int wide_threshold_byte = 0;
    int wide_threshold_w4 = 0;
    // VKOP_KSPLIT512: opt into the 512-lane split-K builds (=1), or keep them
    // off even where the device profile defaults them on (=0).
    bool ksplit512_enabled = false;
    bool ksplit512_disabled = false;
    // VKOP_DP4A: opt into the int8 x int8 packed-dot-product GEMV. Default
    // OFF: the kernel is a bandwidth play, and on a device whose weights fit
    // VRAM it loses to the weight-only byte GEMV (which reads the same bytes
    // through a wider per-lane load and needs no activation quantization).
    // It exists for the regime where a few GB of weights spill out of VRAM:
    // there the launch is PCIe-limited rather than issue-limited, so halving
    // the fetched weight stream is what matters.
    bool dp4a_enabled = false;
    // VKOP_DP4A_TILE2: the 128x64 double-buffered form of the W8A8 prefill
    // tile. Requires dp4a_enabled; opt-in while it is being measured, because
    // it only pays when the grid still has enough blocks after the M tile
    // doubles (the route gate enforces that).
    bool dp4a_tile2 = false;
    // VKOP_KS_N / VKOP_KS_TARGET: pin tile-split-K depth / saturation target.
    int ks_n_pin = 0;
    int ks_target_pin = 0;
    // VKOP_NO_TILE / VKOP_NO_COOP / VKOP_COOP_I8.
    bool tile_disabled = false;
    bool coop_disabled = false;
    bool coop_i8_enabled = false;
    // (No VKOP_COOP_FP8 knob: the fp8a8 route has no competing arm to A/B
    // against -- an fp8 A is only readable by this kernel, so the route is
    // unconditional once the device lists the MMA. See
    // coopmat_fp8_applies.)
    // VKOP_FORCE_COOP: opt-in bypass of the coopmat_gate M threshold. Forces
    // coopmat even for M=1 shapes where it would otherwise be excluded as a
    // "waste of MMA lanes." Intended for PoC — DO NOT set in production.
    bool force_coop = false;
    // VKOP_NO_COOPVEC: opt OUT of the coopvec shared-matrix VMM route. Default
    // ON -- the selector takes it whenever the module built, the device has the
    // fp16 combo, and the shape gate passes (see kCoopvecVmm and
    // coopvec_vmm_applies). The gate's m >= 32 floor is what makes auto-selection
    // safe: the route only loses to the split-K WIDE GEMV at m=1, which the gate
    // already excludes.
    //
    // This is the same env name VulkanDevice reads to keep the coopvec feature
    // out of vkCreateDevice (see coopvec_disabled() there). The two agree in
    // direction: with the feature off the op cannot build the module, so av->
    // coopvec_vmm is false and the gate already rejects. Reading it here too
    // gives the selector a testable seam and lets bench_route A/B the route on
    // one device without rebuilding it.
    bool coopvec_disabled = false;
    // VKOP_CM2: opt INTO the cm2 int8 route. Default OFF, like VKOP_DP4A and
    // for the same reason: the route is new and its win is still being
    // measured, so it must not silently take shapes on a device whose numbers
    // are not pinned yet. VKOP_NO_CM2 (read by VulkanDevice) is the coarser
    // switch that keeps the features off the device entirely; this one only
    // tells the selector whether to prefer the route when the module did build.
    bool cm2_enabled = false;
    // VKOP_NO_CM2_AUTO: keep the DeviceProfile's automatic takeover off, so an
    // A/B against the route cm2 replaces stays possible on a class that has
    // turned it on. Distinct from VKOP_NO_CM2 (VulkanDevice) which removes the
    // feature bits entirely and from VKOP_CM2 which forces the route ON.
    bool cm2_auto_disabled = false;
    // VKOP_COOP_SPLITK=1: opt-in coopmat + split-K hybrid kernel. When set,
    // the selector may route fp16 coopmat shapes through kCoopmatSplitK,
    // which dispatches multiple K slices of the coopmat main pass + one
    // reduce pass — no standalone pack pass.
    // VKOP_COOP_SPLITK_FORCE=<ks_n>: pin the split-K depth (>=2). 0 = auto
    // (selector picks based on occupancy, like ks_depth_for for tiled_ks).
    int coop_split = 0;
    // VKOP_KERNEL_DEBUG=1: trace every rule walk to stderr. Off by default
    // because selection runs once per MatMul per round -- at 142 MatMuls and
    // ~20 candidate rules that was >2000 lines per decode step, which drowned
    // the server's own request/prefill lines out of the log. It lives in the
    // knobs (not a getenv inside select_matmul) so the selector stays pure and
    // a test can pin it by value, like every other switch here.
    bool trace = false;
    bool operator==(const MatmulKnobs &o) const {
        return ksplit_floor == o.ksplit_floor &&
               ksplit_q == o.ksplit_q &&
               wide_force == o.wide_force &&
               wide_threshold_fp16 == o.wide_threshold_fp16 &&
               wide_threshold_byte == o.wide_threshold_byte &&
               wide_threshold_w4 == o.wide_threshold_w4 &&
               ksplit512_enabled == o.ksplit512_enabled &&
               ksplit512_disabled == o.ksplit512_disabled &&
               dp4a_enabled == o.dp4a_enabled &&
               dp4a_tile2 == o.dp4a_tile2 &&
               ks_n_pin == o.ks_n_pin &&
               ks_target_pin == o.ks_target_pin &&
               tile_disabled == o.tile_disabled &&
               coop_disabled == o.coop_disabled &&
               coop_i8_enabled == o.coop_i8_enabled &&
               force_coop == o.force_coop &&
               coopvec_disabled == o.coopvec_disabled &&
               cm2_enabled == o.cm2_enabled &&
               cm2_auto_disabled == o.cm2_auto_disabled &&
               coop_split == o.coop_split &&
               trace == o.trace;
    }
    bool operator!=(const MatmulKnobs &o) const { return !(*this == o); }
};

// Should the cm2 fp16 route be OFFERED (probed, built, selectable)? Two ways
// in, and they must agree wherever they are asked:
//   - VKOP_CM2, the opt-in switch, which works on any device that exposes the
//     features and is how a class is measured before it has a profile row;
//   - the class's DeviceProfile, once that class has run that measurement.
//
// This lives here rather than in the selector because the two callers sit on
// opposite sides of the selection: ops/MatMul.hpp decides whether to BUILD and
// PROBE the module (MatmulAvailability), and core/KernelSelect.cpp decides
// whether to PICK it. When only the selector knew about the profile, the
// module was never built and every gate downstream saw an unavailable route --
// the route could not fire however the selector was written.
inline bool cm2_f16_route_offered(const DeviceProfile &prof,
                                  const MatmulKnobs &knobs) {
    if (knobs.cm2_auto_disabled) return false;
    return knobs.cm2_enabled || prof.coop_f16_cm2_auto;
}

// Same question for the int8 sibling. A separate function rather than a
// parameter because the two arms are enabled by separate measurements and a
// class may have run one and not the other.
inline bool cm2_i8_route_offered(const DeviceProfile &prof,
                                 const MatmulKnobs &knobs) {
    if (knobs.cm2_auto_disabled) return false;
    return knobs.cm2_enabled || prof.coop_i8_cm2_auto;
}

MatmulKnobs matmul_knobs_from_env();

// Process-wide knobs, resolved once from the environment on first use. Ops read
// this instead of re-parsing VKOP_* themselves: a flag cannot then mean one
// thing to the selector and another to the code that builds the modules behind
// it.
const MatmulKnobs &matmul_knobs();

// Route-tuning harnesses only (benchmark/bench_route.cpp): make matmul_knobs()
// return *k instead of the environment's knobs until called again with
// nullptr. The pointee must outlive its use. A MatMul op resolves its route
// and builds the modules behind it when it RECORDS, so set this before the
// first onExecute of a fresh op and leave it set while that op records; an op
// already recorded keeps the route it took. Not thread-safe and not for
// production paths -- a deployment's knobs come from the environment alone.
void set_matmul_knobs_override(const MatmulKnobs *k);

struct MatmulPlan {
    MatmulRoute route = MatmulRoute::kReduce;
    const char *tag = "reduce";
    // Tile-split-K depth. 0/1 means "no K split".
    int ks_n = 0;
    // coopmat-split-K depth (opt-in via VKOP_COOP_SPLITK*). 0/1 means
    // "coopmat main pass only, no K split". Also used for coopmat_sklast
    // (grid.z parallel K split) — same field, same dispatch path.
    int coop_split = 0;
    // Split-K GEMV columns per block (quads, 8-column groups or 16-column
    // groups depending on the route).
    int ksplit_q = 16;
    bool wide = false;
    // Diagnostics: whether the tile claimed the shape, and the crossover that
    // decided it. Kept on the plan so a route log can explain a flip without
    // re-running the selector.
    bool tiled = false;
    int tiled_min_m = 0;
    const DeviceProfile *device = nullptr;
    // Why this route/BM/BN/cs was chosen. Points to a static string literal
    // produced by coopmat_select_smart() — pure function, no allocation.
    const char *route_reason = nullptr;
    // Workgroup tile chosen by the smart selector. 0 means "use the probed
    // default from coopmat availability". ops/MatMul dispatches coopmat
    // routes with these dimensions when set.
    int bm = 0;
    int bn = 0;
    // coopvec VMM: the M_BLK rung chosen by coopvec_mblk_rung() (one of
    // kCoopvecMBlk / Mid / Wide). 0 for every other route. The dispatcher uses
    // it for both the pipeline choice and the grid, so it must be read, not
    // recomputed there -- the thresholds live in the device profile, which is
    // the selector's input.
    int coopvec_mblk = 0;
};

// Pure: the same inputs always produce the same plan. Pipeline availability and
// env overrides are explicit inputs.
MatmulPlan select_matmul(const DeviceTraits &traits, const MatmulShape &shape,
                         const MatmulFeatures &features,
                         const MatmulAvailability &availability,
                         const MatmulKnobs &knobs = {});

} // namespace core
} // namespace vkop

#endif // CORE_KERNEL_SELECT_HPP_
