// Table-driven kernel selection: profile table + MatMul rule table.
//
// Standalone (no gtest, no torch, no GPU): every input is a DeviceTraits /
// MatmulShape value, so the test runs on any host and pins the policy before
// ops/Matmul.hpp starts consuming it. The expected routes are the ones the
// current inline cascade produces; the parity check against the live op is
// VKOP_MATMUL_ROUTE=1 on bench_matmul / matmul_m_sweep.
//
// Run: ./KernelSelectTest

#include <cstdio>
#include <string>

#include "core/KernelSelect.hpp"
#include "core/ProfileFile.hpp"
// The runtime shared-stride arithmetic lives next to GpuMatMulParam (the
// struct it fills), which is the only place the push layout and the shader
// declaration are checked against each other (see its static_asserts).
#include "ops/Matmul.hpp"

using namespace vkop::core;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

void check_route(const MatmulPlan &plan, MatmulRoute want, int line) {
    if (plan.route != want) {
        std::printf("FAIL %s:%d: route %s, want %s\n", __FILE__, line,
                    matmul_route_tag(plan.route), matmul_route_tag(want));
        ++g_fail;
    }
}

#define CHECK_ROUTE(plan, want) check_route((plan), MatmulRoute::want, __LINE__)

DeviceTraits traits_native_discrete() {
    DeviceTraits t;
    t.vendor_id = 0x10de;
    t.driver_id = 4; // VK_DRIVER_ID_NVIDIA_PROPRIETARY
    t.unified_memory = false;
    return t;
}

DeviceTraits traits_mvk_amd() {
    DeviceTraits t;
    t.vendor_id = 0x1002;
    t.driver_id = 14; // VK_DRIVER_ID_MOLTENVK
    t.unified_memory = false;
    return t;
}

DeviceTraits traits_mvk_intel() {
    DeviceTraits t;
    t.vendor_id = 0x8086;
    t.driver_id = 14;
    t.unified_memory = true;
    return t;
}

DeviceTraits traits_mvk_apple() {
    DeviceTraits t;
    t.vendor_id = 0x106B;
    t.driver_id = 14;
    t.unified_memory = true;
    return t;
}

// Ada-class: native discrete + the 16x16x16 fp16 MMA.
DeviceTraits traits_ada() {
    DeviceTraits t = traits_native_discrete();
    t.coopmat = true;
    t.coopmat_fp16_16x16x16 = true;
    return t;
}

// Thor-class: native driver, unified memory, and a SINT8 MMA tile the driver
// DOES list -- 16x16x32, not ARL's 8x8x32. This is the shape that makes the
// class distinguishable from kGeneric, and the one an earlier reading of
// VKOP_DEVCAPS (which only printed sint8_8x8x32) missed.
DeviceTraits traits_thor() {
    DeviceTraits t;
    t.vendor_id = 0x10de;
    t.driver_id = 4; // VK_DRIVER_ID_NVIDIA_PROPRIETARY
    t.unified_memory = true;
    t.coopmat = true;
    t.coopmat_fp16_16x16x16 = true;
    t.coopmat_sint8_16x16x32 = true;
    return t;
}

// L20-class: native discrete NVIDIA (device 0x26ba), 92 SMs reported through
// VK_NV_shader_sm_builtins, and NO usable KHR cooperative matrix (the driver
// only exposes the legacy VK_NV_cooperative_matrix and crashes in pipeline
// creation on KHR-compiled coopmat SPIR-V), so traits.coopmat is false.
DeviceTraits traits_l20() {
    DeviceTraits t;
    t.vendor_id = 0x10de;
    t.device_id = 0x26ba;
    t.driver_id = 4; // VK_DRIVER_ID_NVIDIA_PROPRIETARY
    t.sm_count = 92;
    t.unified_memory = false;
    return t;
}

// L20 with the legacy GL_NV_cooperative_matrix backend usable: the driver
// lists fp16 16x16x16 and sint8 16x16x32 in the NV property table while the
// KHR extension stays absent (traits.coopmat must stay false).
DeviceTraits traits_l20_nv() {
    DeviceTraits t = traits_l20();
    t.coopmat_nv = true;
    t.coopmat_nv_fp16_16x16x16 = true;
    t.coopmat_nv_sint8_16x16x32 = true;
    return t;
}

// H20-class: native discrete NVIDIA (device 0x2329), 78 SMs reported through
// VK_NV_shader_sm_builtins, no KHR cooperative matrix, legacy NV coopmat bits
// present but not auto-used by the native-h20 row.
DeviceTraits traits_h20() {
    DeviceTraits t;
    t.vendor_id = 0x10de;
    t.device_id = 0x2329;
    t.driver_id = 4; // VK_DRIVER_ID_NVIDIA_PROPRIETARY
    t.sm_count = 78;
    t.unified_memory = false;
    return t;
}

DeviceTraits traits_h20_nv() {
    DeviceTraits t = traits_h20();
    t.coopmat_nv = true;
    t.coopmat_nv_fp16_16x16x16 = true;
    t.coopmat_nv_sint8_16x16x32 = true;
    return t;
}

// A native unified-memory iGPU with coopmat but NO SINT8 tile: must stay
// kGeneric, i.e. keep the W8A8 route opt-in.
DeviceTraits traits_native_um_no_sint8() {
    DeviceTraits t;
    t.vendor_id = 0x8086;
    t.driver_id = 3; // VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA
    t.unified_memory = true;
    t.coopmat = true;
    t.coopmat_fp16_8x8x16 = true;
    return t;
}

MatmulAvailability fp16_only() {
    MatmulAvailability a; // no optional modules
    return a;
}

MatmulAvailability fp16_splitk() {
    MatmulAvailability a;
    a.ksplit512 = true;
    a.w8_wide512 = false;
    a.tile_ks_split = true;
    a.tile_ks_fold = true;
    return a;
}

MatmulAvailability int8_modules() {
    MatmulAvailability a;
    a.w8_wide = true;
    a.tile_ks_split = true;
    a.tile_ks_fold = true;
    return a;
}

// The W8A8 SINT8 cooperative-matrix module plus everything the byte cascade
// needs, so a selector run can reach kCoopmatI8 as well as the tile/GEMV.
MatmulAvailability int8_coop_modules() {
    MatmulAvailability a = int8_modules();
    a.coopmat = true;
    a.coop_bm = 32;
    a.coop_bn = 64;
    a.coopmat_i8 = true;
    return a;
}

// DP4A: the int8 W8A8 modules plus the dot-product one, on a device whose
// packed 4x8 signed form is accelerated.
MatmulAvailability dp4a_modules() {
    MatmulAvailability a = int8_modules();
    a.w8a8_dp4a = true;
    return a;
}

DeviceTraits traits_dp4a() {
    DeviceTraits t = traits_native_discrete();
    t.integer_dot_product_packed = true;
    return t;
}

MatmulAvailability coop_modules() {
    MatmulAvailability a;
    a.coopmat = true;
    a.coop_bm = 32; // 16x16x16 workgroup tile
    a.coop_bn = 64;
    a.tile_ks_split = true;
    a.tile_ks_fold = true;
    return a;
}

// The coopvec shared-matrix VMM module built and the device's fp16 combo
// present. Folded into one flag (the op sets it from
// DeviceTraits::coopvec_fp16 && the archive key).
MatmulAvailability coopvec_modules() {
    MatmulAvailability a = coop_modules();
    a.coopvec_vmm = true;
    a.coopvec_swiglu = true;
    a.coopvec_w8a8 = true;
    return a;
}

MatmulFeatures fp16_w(bool transB = false) {
    MatmulFeatures f;
    f.fp16 = true;
    f.transB = transB;
    return f;
}

MatmulFeatures weight8(bool transB = false) {
    MatmulFeatures f;
    f.fp16 = true;
    f.transB = transB;
    f.weight = WeightKind::kInt8;
    return f;
}

// int8 activation + int8 weight: the only combination the DP4A route accepts.
MatmulFeatures w8a8(bool transB = false) {
    MatmulFeatures f = weight8(transB);
    f.a_int8 = true;
    return f;
}

MatmulShape sh(int batch, int m, int k, int n) {
    MatmulShape s;
    s.batch = batch;
    s.m = m;
    s.k = k;
    s.n = n;
    return s;
}

void test_apple_coop8_gate() {
    const DeviceTraits apple = traits_mvk_apple();
    CHECK(device_supports_apple_coop8(apple));
    const DeviceTraits amd = traits_mvk_amd();
    const DeviceTraits intel = traits_mvk_intel();
    CHECK(!device_supports_apple_coop8(amd));
    CHECK(!device_supports_apple_coop8(intel));
    // Apple vendor on a non-MoltenVK driver is not the off-spec path either.
    DeviceTraits native_apple = traits_mvk_apple();
    native_apple.driver_id = 0;
    CHECK(!device_supports_apple_coop8(native_apple));
}

// The W8A8 crossover is a per-class number, not a property of the route: the
// same int8 shape must reach coopmat_i8 only on the class that measured it.
void test_coop_i8_auto_route() {
    const DeviceTraits thor_traits = traits_thor();
    const DeviceTraits generic_traits = traits_native_um_no_sint8();
    const MatmulAvailability av = int8_coop_modules();

    // Thor: above the MMA's 16-row tile the W8A8 kernel wins every prefill
    // projection (bench_route 2026-12-04, 1.7-2.0x over the 64x64 tile).
    CHECK(device_profile_for(thor_traits).coop_i8_min_m == 17);
    // Thor's driver accepts the pad-4 builds' 36-byte shared rows and pad 16
    // costs it 27%, so this class must NOT require the 16-byte alignment that
    // Ada does. Flipping this to 16 (or to the header default) silently moves
    // Thor onto the slower _p16 modules.
    CHECK(device_profile_for(thor_traits).coop_shared_stride_align == 0);
    CHECK(device_profile_for(thor_traits).device_class ==
          DeviceClass::kNativeUmSint8Mma);
    CHECK_ROUTE(select_matmul(thor_traits, sh(1, 17, 2048, 2048), weight8(),
                              av),
                kCoopmatI8);
    CHECK_ROUTE(select_matmul(thor_traits, sh(1, 256, 2048, 6144), weight8(),
                              av),
                kCoopmatI8);
    CHECK_ROUTE(select_matmul(thor_traits, sh(1, 1826, 6144, 2048), weight8(),
                              av),
                kCoopmatI8);

    // At or below it the decode row keeps whatever the byte cascade picks
    // (the WIDE GEMV), which bench_route measured 2-6x faster at m=1.
    const MatmulRoute decode = select_matmul(
        thor_traits, sh(1, 1, 2048, 2048), weight8(), av).route;
    CHECK(decode != MatmulRoute::kCoopmatI8);
    const MatmulRoute row16 = select_matmul(
        thor_traits, sh(1, 16, 2048, 2048), weight8(), av).route;
    CHECK(row16 != MatmulRoute::kCoopmatI8);

    // Thor's row also turns the 512-lane byte WIDE GEMV on for decode: it
    // beat the 256-lane build on all four projections there (11-25%), which
    // is not true on Ada (+0.4%) or MoltenVK-AMD (lost the narrow shapes).
    CHECK(device_profile_for(thor_traits).ksplit512_byte);
    CHECK(!device_profile_for(generic_traits).ksplit512_byte);
    MatmulAvailability av512 = av;
    av512.w8_wide512 = true;
    CHECK_ROUTE(select_matmul(thor_traits, sh(1, 1, 2048, 2048), weight8(),
                              av512),
                kKsplitW8Wide512);
    CHECK_ROUTE(select_matmul(generic_traits, sh(1, 1, 2048, 2048), weight8(),
                              av512),
                kKsplitW8Wide);

    // kGeneric keeps the shipped default (opt-in), however capable the device
    // looks: no class that has not measured a crossover gets one.
    CHECK(device_profile_for(generic_traits).coop_i8_min_m == 0);
    CHECK(device_profile_for(generic_traits).device_class ==
          DeviceClass::kGeneric);
    const MatmulRoute gen = select_matmul(
        generic_traits, sh(1, 256, 2048, 2048), weight8(), av).route;
    CHECK(gen != MatmulRoute::kCoopmatI8);

    // The opt-in knob still reaches the route on a class without a number.
    MatmulKnobs forced;
    forced.coop_i8_enabled = true;
    CHECK_ROUTE(select_matmul(generic_traits, sh(1, 1, 2048, 2048),
                              weight8(), av, forced),
                kCoopmatI8);

    // VKOP_NO_COOP outranks the class number.
    MatmulKnobs off;
    off.coop_disabled = true;
    const MatmulRoute off_route = select_matmul(
        thor_traits, sh(1, 256, 2048, 2048), weight8(), av, off).route;
    CHECK(off_route != MatmulRoute::kCoopmatI8);
}

// The runtime shared-stride contract: one INT8 module per tile serves every
// padding regime, and the host derives the stride from the device's profile.
// These are the exact numbers the two measured devices need, so a change to
// the padding rule shows up here instead of as a silently wrong matrix.
void test_coop_shared_stride() {
    // Ada (align 16): the 36/68-byte pad-4 rows round UP to 48/80. Anything
    // else is what b3 measured as err 1.6e+00.
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/32, /*align=*/16) == 48);
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/64, /*align=*/16) == 80);
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/32, /*align=*/16) % 16 == 0);
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/64, /*align=*/16) % 16 == 0);

    // Thor and ARL (align 0): keep the pad-4 rows the perf commit measured
    // (-17.8% over no padding; pad 16 costs Thor 27%). 4 is also the value a
    // build with no profile number pushes, so the shipped default stays the
    // fast one.
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/32, /*align=*/0) == 36);
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/64, /*align=*/0) == 68);

    // An alignment the over-allocated tile cannot hold (pad > 16) is refused,
    // not clamped: 32-byte rows would need 32 pad bytes to reach 64.
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/32, /*align=*/32) == -1);
    CHECK(vkop::ops::matmul::coop_stride_for(/*width=*/64, /*align=*/32) == -1);

    // The specialization vector the module is built with: {A_STRIDE,
    // B_STRIDE}, in the order matmul_coop_i8.comp declares the constants.
    std::vector<int32_t> spec;
    CHECK(vkop::ops::matmul::i8_stride_spec(traits_ada(), /*bn=*/64, &spec));
    CHECK(spec.size() == 2 && spec[0] == 48 && spec[1] == 80);
    CHECK(vkop::ops::matmul::i8_stride_spec(traits_ada(), /*bn=*/32, &spec));
    CHECK(spec.size() == 2 && spec[0] == 48 && spec[1] == 48);
    CHECK(vkop::ops::matmul::i8_stride_spec(traits_thor(), /*bn=*/64, &spec));
    CHECK(spec.size() == 2 && spec[0] == 36 && spec[1] == 68);
    // NV-only L20: default align 16 -> shared row strides 48 / 80, same as Ada.
    CHECK(vkop::ops::matmul::i8_stride_spec(traits_l20_nv(), /*bn=*/64, &spec));
    CHECK(spec.size() == 2 && spec[0] == 48 && spec[1] == 80);

    // Per device: Ada's profile must produce a 16-byte multiple for both the
    // 8x8x32 (bn=32) and 16x16x32 (bn=64) tiles; Thor's must keep 36/68.
    const int ada = device_profile_for(traits_ada()).coop_shared_stride_align;
    CHECK(ada == 16);
    for (int bn : {32, 64}) {
        const int a = vkop::ops::matmul::coop_stride_for(32, ada);
        const int b = vkop::ops::matmul::coop_stride_for(bn, ada);
        CHECK(a % 16 == 0 && b % 16 == 0);
    }
    const int thor = device_profile_for(traits_thor()).coop_shared_stride_align;
    CHECK(thor == 0);
    CHECK(vkop::ops::matmul::coop_stride_for(32, thor) == 36);
    CHECK(vkop::ops::matmul::coop_stride_for(64, thor) == 68);
}

void test_profiles() {
    // The traits are bound to named locals: device_profile_for returns a
    // reference into the static table, and GCC's -Wdangling-reference cannot
    // tell that from "returning a reference derived from the temporary
    // argument", so passing a temporary here is a -Werror build break.
    const DeviceTraits native_traits = traits_native_discrete();
    const DeviceTraits amd_traits = traits_mvk_amd();
    const DeviceTraits intel_traits = traits_mvk_intel();
    const DeviceProfile &native = device_profile_for(native_traits);
    CHECK(native.device_class == DeviceClass::kNativeDiscrete);
    CHECK(native.byte_min_m == 9);
    CHECK(native.fp16_min_m == 9);
    CHECK(native.wide_n == 6144);
    CHECK(native.fp16_wide_min_m == 7);
    CHECK(native.ks_target_blocks == 128);
    CHECK(native.ksplit_floor == 8);
    CHECK(native.wide_threshold_fp16 == 2048);
    CHECK(native.wide_threshold_byte == 896);
    // bench_route 2026-12-06: 4 split slices beat the generic 512-WGS target
    // on decode, and flash wins from S=16 over a 1k history.
    CHECK(native.attn_split_target_wgs == 64);
    CHECK(native.attn_flash_min_rows == 16);

    // The same part WITH a 16x16x16 MMA takes the Ada row instead: its GEMV
    // launch is block-count limited, so the WIDE launch floor rises (which is
    // what re-splits the decode GEMVs) and the 4-bit WIDE band opens.
    const DeviceTraits ada_traits = traits_ada();
    const DeviceProfile &ada = device_profile_for(ada_traits);
    CHECK(ada.device_class == DeviceClass::kNativeMma16);
    CHECK(ada.ksplit_floor == 32);
    CHECK(ada.wide_threshold_byte == 896); // unchanged: the floor is the fix
    CHECK(ada.wide_threshold_fp16 == 2048);
    CHECK(ada.wide_threshold_w4 == 512);
    CHECK(ada.byte_min_m == 9);
    CHECK(ada.fp16_min_m == 9);
    CHECK(ada.wide_n == 6144);
    // Re-measured on b3 2026-12-17 (bench_route, H=16 Hkv=8 D=128, two
    // interleaved rounds): split target 256 beats 64 by 34-53% on decode at
    // kv 2k-32k and splits the tiled route's S=64/128 grids (-71% at 64@1k),
    // flash from S=3 beats the row kernel by 67-85% on S=4..24, and the GQA
    // head-pair form (one workgroup per kv-head pair) halves the K/V reads
    // (-30% at 1:4096, -35% at 1:16384 on top of the above).
    CHECK(ada.attn_split_target_wgs == 256);
    CHECK(ada.attn_flash_min_rows == 3);
    CHECK(ada.attn_gqa_merge);
    // Ada's coopMatLoad returns a WRONG matrix, silently, unless the int8 coop
    // kernels' shared row stride is a multiple of 16 bytes. The pad-4 builds
    // produce 36-byte rows; b3 measured err 1.6e+00 against an fp32 reference
    // with them and 2.9e-03 with the _p16 builds. This number is the only
    // thing that stops the probe selecting a wrong-answer kernel, so pin it.
    CHECK(ada.coop_shared_stride_align == 16);
    // Ada gets the same CUDA small-M bridge triple as L20 (b3 bench_matmul
    // sweep 2026-12-24: dense bf16 and int4/int8/fp4 arms win 1.2-8x at
    // M=9..127; dense fp16 and int4 bf16 small-shape losses are gated in
    // ops/Matmul.hpp try_cuda; the m=6..8 wide-N entry wins on every N>=4096
    // shape). ppu-mma16 keeps 0 so it never inherits the bridge.
    CHECK(ada.cuda_min_rows == 9);
    CHECK(ada.cuda_min_rows_wide == 6);
    CHECK(ada.cuda_wide_n == 4096);
    CHECK(std::string(device_class_name(ada.device_class)) ==
          "native-mma16");

    const DeviceProfile &amd = device_profile_for(amd_traits);
    CHECK(amd.device_class == DeviceClass::kMoltenVkAmd);
    CHECK(amd.byte_min_m == 9);
    CHECK(amd.fp16_min_m == 4);
    CHECK(amd.wide_n == 65536);
    CHECK(amd.fp16_wide_min_m == 6);
    CHECK(amd.ks_target_blocks == 32);

    const DeviceProfile &intel = device_profile_for(intel_traits);
    CHECK(intel.device_class == DeviceClass::kMoltenVkIntel);
    CHECK(intel.byte_min_m == 9);
    CHECK(intel.fp16_min_m == 9);
    CHECK(intel.wide_n == 0);
    CHECK(intel.ks_target_blocks == 32);

    const DeviceTraits apple_traits = traits_mvk_apple();
    const DeviceProfile &apple = device_profile_for(apple_traits);
    CHECK(apple.device_class == DeviceClass::kMoltenVkApple);
    CHECK(apple.byte_min_m == 9);
    CHECK(apple.fp16_min_m == 9);
    CHECK(apple.wide_n == 0);
    CHECK(apple.ksplit_floor == 32);
    CHECK(std::string(device_class_name(apple.device_class)) ==
          "moltenvk-apple");

    // An unknown native iGPU keeps the ARL / Ada calibration.
    DeviceTraits igpu = traits_mvk_intel();
    igpu.driver_id = 0; // native
    CHECK(device_profile_for(igpu).device_class == DeviceClass::kGeneric);
    CHECK(device_profile_for(igpu).fp16_min_m == 3);

    // The L20 row: device 0x26ba without a usable KHR coopmat must land on the
    // native-l20 profile, not on native-mma16 or the native-discrete wildcard.
    const DeviceTraits l20_traits = traits_l20();
    const DeviceProfile &l20 = device_profile_for(l20_traits);
    CHECK(l20.device_class == DeviceClass::kNativeL20);
    CHECK(l20.name == "native-l20");
    CHECK(std::string(device_class_name(l20.device_class)) == "native-l20");
    CHECK(l20.byte_min_m == 9);
    CHECK(l20.fp16_min_m == 9);
    CHECK(l20.wide_n == 6144);
    CHECK(l20.fp16_wide_min_m == 9);
    CHECK(l20.ks_target_blocks == 184); // 2 x 92 SMs
    CHECK(l20.ksplit_floor == 32);
    CHECK(l20.wide_threshold_w4 == 512);
    CHECK(l20.wide_threshold_byte == 896);
    CHECK(l20.wide_threshold_fp16 == 2048);
    CHECK(l20.cache_resident_bytes == (96ull << 20));
    CHECK(l20.attn_split_target_wgs == 256);
    CHECK(l20.attn_flash_min_rows == 16);
    CHECK(l20.attn_gqa_merge);
    CHECK(l20.dp4a_ktile32);
    CHECK(l20.cuda_min_rows == 9);
    CHECK(l20.cuda_min_rows_wide == 6);
    CHECK(l20.cuda_wide_n == 4096);
    CHECK(l20.wide_q_floor == 64);
    CHECK(l20.wide_q_min == 8);
    CHECK(l20.wide_q_floor_k == 4096);
    CHECK(l20.wide_q_floor_n == 16384);
    CHECK(l20.wide_q_max_mid == 16);
    CHECK(l20.byte_wide_q8_max_n == 16384);
    CHECK(l20.byte_ksplit512_max_n == 4096);
    CHECK(l20.ksplit512_byte);
    CHECK(!l20.ksplit512_w8_wide);
    CHECK(l20.ksplit512_floor == 64);
    CHECK(l20.ksplit512_fp16_wide);
    // The same device WITH a KHR 16x16x16 coopmat still takes native-mma16:
    // the L20 row is pinned to coopmat=0 and is not meant to shadow Ada.
    DeviceTraits l20_mma = l20_traits;
    l20_mma.coopmat = true;
    l20_mma.coopmat_fp16_16x16x16 = true;
    CHECK(device_profile_for(l20_mma).name == "native-mma16");
    // Name -> enum round trip (CSV `class` column accepts the new label).
    DeviceClass l20_cls = DeviceClass::kGeneric;
    CHECK(device_class_from_name("native-l20", &l20_cls));
    CHECK(l20_cls == DeviceClass::kNativeL20);

    // H20 (device 0x2329, 78 SMs, 60 MiB L2): native discrete without auto
    // fp16 coopmat, CUDA bridge from m=9, decode GEMV floor 64.
    const DeviceTraits h20_traits = traits_h20();
    const DeviceProfile &h20 = device_profile_for(h20_traits);
    CHECK(h20.device_class == DeviceClass::kNativeH20);
    CHECK(h20.name == "native-h20");
    CHECK(std::string(device_class_name(h20.device_class)) == "native-h20");
    CHECK(h20.byte_min_m == 9);
    CHECK(h20.fp16_min_m == 9);
    CHECK(h20.wide_n == 6144);
    CHECK(h20.fp16_wide_min_m == 9);
    CHECK(h20.ks_target_blocks == 156); // 2 x 78 SMs
    CHECK(h20.ksplit_floor == 64);
    CHECK(h20.wide_threshold_fp16 == 1024);
    CHECK(h20.wide_threshold_w4 == 512);
    CHECK(h20.cache_resident_bytes == (60ull << 20));
    CHECK(h20.attn_split_target_wgs == 64);
    CHECK(h20.attn_flash_min_rows == 16);
    CHECK(h20.attn_gqa_merge);
    CHECK(h20.dp4a_ktile32);
    CHECK(h20.wide_q_floor == 64);
    CHECK(h20.wide_q_min == 4);
    CHECK(h20.wide_q_floor_k == 8192);
    CHECK(h20.wide_q_floor_n == 0);
    CHECK(h20.wide_q_max_mid == 64);
    CHECK(h20.wide_q_m_floor_blocks == 64);
    CHECK(h20.wide_q_m_floor_n == 2048);
    CHECK(h20.w4_wide_q_m_floor_blocks == 384);
    CHECK(h20.w4_wide_q_m_floor_n == 12288);
    CHECK(h20.byte_wide_q_floor_blocks == 384);
    CHECK(h20.byte_wide_q_max == 32);
    CHECK(h20.byte_ksplit512_max_n == 4096);
    CHECK(h20.ksplit512_byte);
    CHECK(!h20.ksplit512_w8_wide);
    CHECK(h20.ksplit512_floor == 64);
    CHECK(h20.ksplit512_floor_m2);
    CHECK(h20.ksplit512_fp16_wide);
    CHECK(h20.w4_wide512_max_n == 2048);
    CHECK(h20.w4_wide512_max_rows == 4);
    CHECK(!h20.coop_fp16_auto);
    CHECK(h20.cuda_min_rows == 9);
    CHECK(h20.cuda_min_rows_wide == 0);
    CHECK(h20.cuda_wide_n == 0);
    // Device 0x2329 with KHR coopmat still takes native-mma16: the H20 row is
    // pinned to coopmat=0.
    DeviceTraits h20_mma = h20_traits;
    h20_mma.coopmat = true;
    h20_mma.coopmat_fp16_16x16x16 = true;
    CHECK(device_profile_for(h20_mma).name == "native-mma16");
    DeviceClass h20_cls = DeviceClass::kGeneric;
    CHECK(device_class_from_name("native-h20", &h20_cls));
    CHECK(h20_cls == DeviceClass::kNativeH20);

    // PPU-ZW810E (vendor 0x1ae0): same 16x16x16 tile as Ada, so it needs its
    // own row ahead of native-mma16. PPU prefers 8x2 and loses 1.22-1.29x on
    // 4x4i (bench_route, m=1024/2048/4096, K=N=4096), so it must clear
    // coop_wide_geo and keep coop_big_geo.
    DeviceTraits ppu_traits;
    ppu_traits.vendor_id = 0x1ae0;
    ppu_traits.driver_id = 0;
    ppu_traits.unified_memory = false;
    ppu_traits.coopmat = true;
    ppu_traits.coopmat_fp16_16x16x16 = true;
    const DeviceProfile &ppu = device_profile_for(ppu_traits);
    CHECK(ppu.name == "ppu-mma16");
    CHECK(ppu.coop_big_geo == 1);
    CHECK(ppu.coop_wide_geo == 0);
    CHECK(!ppu.coop_f16_cm2_auto);
    CHECK(!ppu.coop_i8_cm2_auto);
    // The CUDA small-M bridge is Ada's measurement only; PPU keeps the
    // shipped 128-row floor.
    CHECK(ppu.cuda_min_rows == 0);
    CHECK(ppu.cuda_min_rows_wide == 0);
    CHECK(ppu.cuda_wide_n == 0);
}

// The four Qwen3-2B decode GEMMs on the GTX 1070 profile, transB == 0.
void test_decode_shapes_native() {
    const DeviceTraits dev = traits_native_discrete();
    const MatmulAvailability av = fp16_only();

    // 8 MB: n = 2048 reaches the fp16 WIDE threshold exactly.
    MatmulPlan p = select_matmul(dev, sh(1, 1, 2048, 2048), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);
    CHECK(p.ksplit_q == 8); // 2048/8 = 256 cols; q=8 -> 32 blocks
    CHECK(p.wide);

    p = select_matmul(dev, sh(1, 1, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);

    p = select_matmul(dev, sh(1, 1, 6144, 2048), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);

    // 622 MB lm_head.
    p = select_matmul(dev, sh(1, 1, 2048, 151936), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);
    CHECK(p.ksplit_q == 256); // plenty of blocks, no K split beyond the load

    // WIDE off: the 4-column split-K kernel takes the same shape.
    MatmulKnobs kn;
    kn.wide_force = -1;
    p = select_matmul(dev, sh(1, 1, 2048, 2048), fp16_w(), av, kn);
    CHECK_ROUTE(p, kKsplit);
    CHECK(!p.wide);

    // WIDE forced on for a narrow row: q walks down to the 32-block floor.
    kn = MatmulKnobs();
    kn.wide_force = 1;
    p = select_matmul(dev, sh(1, 1, 2048, 1024), fp16_w(), av, kn);
    CHECK_ROUTE(p, kKsplitWide);
    CHECK(p.ksplit_q == 4); // 1024/8 = 128 cols; 128/4 = 32 blocks

    // 512-lane build, when the archive has it.
    kn = MatmulKnobs();
    kn.ksplit512_enabled = true;
    MatmulAvailability av512 = fp16_splitk();
    av512.ksplit512 = true;
    p = select_matmul(dev, sh(1, 1, 2048, 2048), fp16_w(), av512, kn);
    CHECK_ROUTE(p, kKsplitWide512);

    // The b_row_bytes power-of-two >= 64 KiB override: fp16 N = 32768 is a
    // 64 KiB row stride, whose tile staging reads fall to 6-13 GB/s. The tile
    // must not claim it before m = 12.
    CHECK_ROUTE(select_matmul(dev, sh(1, 11, 2048, 32768), fp16_w(true),
                              fp16_only()),
                kFusedFp16);
    // 512 column tiles already clear the 128-block target, so no K split.
    CHECK_ROUTE(select_matmul(dev, sh(1, 12, 2048, 32768), fp16_w(true),
                              fp16_splitk()),
                kTiled);
}

void test_tiled_band_native() {
    const DeviceTraits dev = traits_native_discrete();
    const MatmulAvailability av = fp16_splitk();

    // m = 7 crosses the wide band (N >= 6144) on this device.
    MatmulPlan p =
        select_matmul(dev, sh(1, 7, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kTiledKs);
    CHECK(p.tiled);
    CHECK(p.ks_n > 1);
    // 6144/64 = 96 blocks already below the 128 target: depth 2.
    CHECK(p.ks_n == 2);

    // transB == 1 now reaches the same split: the tile-split-K pair shares the
    // transB FMA nest, and the grid (96 blocks) is unchanged, so depth 2.
    p = select_matmul(dev, sh(1, 7, 2048, 6144), fp16_w(true), av);
    CHECK_ROUTE(p, kTiledKs);
    CHECK(p.tiled);
    CHECK(p.ks_n == 2);

    // m = 6 is still GEMV territory in the wide band.
    p = select_matmul(dev, sh(1, 6, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);

    // Narrow N keeps the tile out until m = 9.
    CHECK_ROUTE(select_matmul(dev, sh(1, 8, 2048, 2048), fp16_w(), av),
                kKsplitWide);
    p = select_matmul(dev, sh(1, 9, 2048, 2048), fp16_w(), fp16_splitk());
    CHECK_ROUTE(p, kTiledKs);

    // Tile-split-K needs both modules; without them the same shape runs the
    // unsplit tile (the shader ignores the K-range header).
    p = select_matmul(dev, sh(1, 9, 2048, 2048), fp16_w(true), fp16_only());
    CHECK_ROUTE(p, kTiled);
    CHECK(p.ks_n == 0);
}

void test_byte_weight_native() {
    const DeviceTraits dev = traits_native_discrete();
    const MatmulAvailability av = int8_modules();

    // lm_head: 16 columns/lane byte WIDE, q = 256 is allowed by the floor.
    MatmulPlan p =
        select_matmul(dev, sh(1, 1, 2048, 151936), weight8(), av);
    CHECK_ROUTE(p, kKsplitW8Wide);
    CHECK(p.wide);
    CHECK(p.ksplit_q == 256);

    // n = 2048 is above the byte threshold (896).
    p = select_matmul(dev, sh(1, 1, 2048, 2048), weight8(), av);
    CHECK_ROUTE(p, kKsplitW8Wide);

    // n = 512 is below it: the 4-column kernel with q walked to the floor.
    p = select_matmul(dev, sh(1, 1, 2048, 512), weight8(), av);
    CHECK_ROUTE(p, kKsplit);
    CHECK(p.ksplit_q == 4); // 512/4 = 128 cols; 128/4 = 32 blocks

    // The WIDE module missing (driver refusal) falls through, it does not fail.
    p = select_matmul(dev, sh(1, 1, 2048, 2048), weight8(), fp16_only());
    CHECK_ROUTE(p, kKsplit);

    // m = 9 leaves the split-K window and the tile takes over. The byte tile's
    // staging path reads whole K rows, so the tile never splits K for int8.
    p = select_matmul(dev, sh(1, 9, 2048, 2048), weight8(), av);
    CHECK_ROUTE(p, kTiled);
    CHECK(p.ks_n == 0);

    // transB = 1 byte weight: the tile loader reads the [N, K] form when
    // K % 4 == 0, so m = 9 stays on the tile (no K split for byte weights).
    p = select_matmul(dev, sh(1, 9, 2048, 2048), weight8(true), av);
    CHECK_ROUTE(p, kTiled);
    CHECK(p.ks_n == 0);

    // Decode + transB byte weight: the split-K GEMV's [N, K] form. Its lanes
    // are mapped K-contiguous (slice = lane % n_slice), so q is capped at 8 to
    // keep n_slice >= 32 and one warp on one 128-byte line. Uncapped, q_plain
    // would leave this shape at its default 16 (N/4 = 1280 quads is already
    // past the 32-block floor); the cap pulls it to 8.
    p = select_matmul(dev, sh(1, 1, 5120, 5120), weight8(true), av);
    CHECK_ROUTE(p, kKsplit);
    CHECK(p.ksplit_q == 8);
    // A narrow N still walks q down for block count, below the cap.
    p = select_matmul(dev, sh(1, 1, 5120, 512), weight8(true), av);
    CHECK_ROUTE(p, kKsplit);
    CHECK(p.ksplit_q == 4); // 512/4 = 128 quads; 128/4 = 32 blocks
    // The cap is an upper bound only: a pin may ask for fewer, never more.
    MatmulKnobs kn2;
    kn2.ksplit_q = 64;
    p = select_matmul(dev, sh(1, 1, 5120, 5120), weight8(true), av, kn2);
    CHECK(p.ksplit_q == 8);
    kn2.ksplit_q = 4;
    p = select_matmul(dev, sh(1, 1, 5120, 5120), weight8(true), av, kn2);
    CHECK(p.ksplit_q == 4);
}

void test_coopmat_gate() {
    const DeviceTraits ada = traits_ada();
    const MatmulAvailability av = coop_modules();

    // One full 32-row coop workgroup of rows: coop wins outright.
    CHECK_ROUTE(select_matmul(ada, sh(1, 16, 2048, 6144), fp16_w(true), av),
                kCoopmat);

    // Decode, cache-resident weight: ksplit keeps the per-row re-read in L2
    // and beats the coop tile across the whole batch*m <= 8 window.
    MatmulPlan p =
        select_matmul(ada, sh(1, 1, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);
    CHECK(!p.tiled);

    // m = 3, still cache-resident: the tile floor is raised to 12 on a
    // 16x16x16 device so neither tile nor coop intercepts the GEMV window.
    p = select_matmul(ada, sh(1, 3, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);
    CHECK(p.tiled_min_m == 12);

    // Same shape but the weight no longer fits the 32 MB cache budget
    // (k=6144, n=2048 fp16 -> 24 MB... use n=6144 -> 75 MB): coop takes m=3.
    p = select_matmul(ada, sh(1, 3, 6144, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kCoopmat);

    // epi_bias has no binding in the coop descriptor layout, and the tile
    // refuses an epilogue too: the column-parallel fused kernel takes it.
    MatmulFeatures f = fp16_w();
    f.epi_bias = true;
    p = select_matmul(ada, sh(1, 16, 2048, 6144), f, av);
    CHECK_ROUTE(p, kFusedFp16);

    // VKOP_NO_COOP.
    MatmulKnobs kn;
    kn.coop_disabled = true;
    p = select_matmul(ada, sh(1, 16, 2048, 6144), fp16_w(), av, kn);
    CHECK_ROUTE(p, kTiledKs);
}

// Two ways a shape WOULD pass the coop shape gate but must not take the route,
// because the module cannot express the node: an odd N on a self-packing
// kernel, and a SwiGLU down fold (which has its own layout and epilogue). Both
// used to be enforced only by rule-table ORDER, which the smart selector
// bypasses by running first.
void test_nv_coopmat_routes() {
    const DeviceTraits nv = traits_l20_nv();
    const MatmulAvailability av = coop_modules();

    // NV-only device keeps the L20 profile row (the KHR tile bits stay false).
    const DeviceProfile &prof = device_profile_for(nv);
    CHECK(prof.device_class == DeviceClass::kNativeL20);
    CHECK(prof.name == "native-l20");
    CHECK(!nv.coopmat);

    // fp16 selects the plain coopmat route and a workgroup tile the NV module
    // table ships (32x64 or 32x32), never the KHR-only ACC geometry.
    MatmulPlan p = select_matmul(nv, sh(1, 32, 2048, 1024), fp16_w(), av);
    CHECK_ROUTE(p, kCoopmat);
    CHECK(p.bm == 32 && (p.bn == 64 || p.bn == 32));
    CHECK(p.coop_split == 1);

    // Insufficient parallelism makes the smart selector compute cs>1; on L20
    // there is no KHR SkLast module, so it must fall back to plain coopmat and
    // reset coop_split to 1 rather than naming a route with no pipeline.
    MatmulKnobs split;
    split.coop_split = -1;
    p = select_matmul(nv, sh(1, 16, 2048, 1024), fp16_w(), av, split);
    CHECK_ROUTE(p, kCoopmat);
    CHECK(p.coop_split == 1);

    // int8 W8A8 coopmat is opt-in until a crossover is measured for this
    // class; with the knob on, the NV device selects the route.
    const MatmulAvailability i8av = int8_coop_modules();
    p = select_matmul(nv, sh(1, 32, 2048, 1024), weight8(), i8av);
    CHECK(p.route != MatmulRoute::kCoopmatI8);
    MatmulKnobs on;
    on.coop_i8_enabled = true;
    p = select_matmul(nv, sh(1, 32, 2048, 1024), weight8(), i8av, on);
    CHECK_ROUTE(p, kCoopmatI8);
}

void test_coopmat_shape_holes() {
    const DeviceTraits ada = traits_ada();
    MatmulAvailability av = coop_modules();
    av.coop_self_pack = true;

    // Even N, self-packing: coop takes it (the control).
    CHECK_ROUTE(select_matmul(ada, sh(1, 16, 2048, 6144), fp16_w(), av),
                kCoopmat);

    // Odd N: the self-packing epilogue pairs (col, col+1) within a row, so a
    // row-major flat word index lands one half-word off on every other row.
    // Fall through to the odd-N reduce->pack pair, whose scratch pass re-pairs
    // the words.
    CHECK_ROUTE(select_matmul(ada, sh(1, 16, 2048, 6143), fp16_w(), av),
                kReducePack);

    // A module that buffers fp32 in scratch and lets the pack pass form the
    // words has no such hole, so odd N stays eligible.
    av.coop_self_pack = false;
    CHECK_ROUTE(select_matmul(ada, sh(1, 16, 2048, 6143), fp16_w(), av),
                kCoopmat);
    av.coop_self_pack = true;

    // SwiGLU down fold at a coop-eligible shape (m=15: the real prefill row
    // count). The folded node's inputs are [x, Wd, Wg, Wu] and its result is
    // silu(x.Wg)*(x.Wu).Wd -- no coop module has those bindings, so coop must
    // lose to the fold row even though M is past the tile minimum.
    MatmulFeatures f = fp16_w();
    f.down_act = true;
    MatmulShape s = sh(1, 15, 2048, 2048);
    s.n_up = 6144;
    MatmulAvailability dav = av;
    dav.down_act = true;
    CHECK_ROUTE(select_matmul(ada, s, f, dav), kDownActFold);

    // Same node with the fold module missing: the plain routes take it, and
    // coop is still not one of them (it would compute a bare down GEMM).
    dav.down_act = false;
    MatmulPlan p = select_matmul(ada, s, f, dav);
    CHECK(p.route != MatmulRoute::kCoopmat);
}

void test_other_routes() {
    const DeviceTraits dev = traits_native_discrete();
    const MatmulAvailability av = fp16_only();

    // fp32: no fused kernel, straight to reduce.
    MatmulFeatures f;
    f.fp16 = false;
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 512, 512), f, av), kReduce);

    // fp16 odd N: the half2 fused kernel cannot express it.
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 512, 513), fp16_w(), av),
                kReducePack);

    // Attention QK^T + fused Softmax, even N, K <= 1024.
    f = fp16_w();
    f.attn_softmax = true;
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 128, 1024), f, av), kAttnSoftmax);

    // SwiGLU down fold: x's true width rides in K, the contraction in n_up.
    f = fp16_w();
    f.down_act = true;
    MatmulShape s = sh(1, 1, 2048, 2048);
    s.n_up = 8192;
    MatmulAvailability dav;
    dav.down_act = true;
    CHECK_ROUTE(select_matmul(dev, s, f, dav), kDownActFold);
    // Without the module the shape falls back to plain routing, i.e. the
    // decode GEMV for this n.
    CHECK_ROUTE(select_matmul(dev, s, f, av), kKsplitWide);

    // 4-bit is excluded from coop; the split-K window claims decode
    // (matmul.comp dequantizes in the ksplit entry too).
    f = fp16_w();
    f.weight = WeightKind::kInt4;
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 512, 512), f, av), kKsplit);
    // Without a group size (the fixture's default) the tile cannot walk the
    // scale rows, so past the split-K window the quad kernel keeps it.
    CHECK_ROUTE(select_matmul(dev, sh(1, 9, 512, 512), f, av), kQuad4);
    // A wide N must NOT promote a 4-bit weight to kKsplitWide. That route
    // builds from a separate -DW8_WIDE module whose main() has no uPC.w4
    // branch, so it reads packed nibbles with unpackHalf2x16: right byte
    // count, garbage values, no error. This is the decode path that made the
    // first int4 27B run emit ",,,,," -- the narrow case above passed while
    // every real shape (n >= 10240) went wide.
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 5120, 10240), f, av), kKsplit);
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 5120, 248320), f, av), kKsplit);

    // With a group size recorded (every real int4 weight has one) a wide 4-bit
    // shape takes kKsplitW4Wide instead: the 8-column nibble kernel in the
    // -DW8_WIDE module, launched UP_DIV(n/8, q). The cases above stay on
    // kKsplit only because the fixture leaves group_size at 0, which that
    // kernel's per-group scale walk cannot use.
    f.group_size = 64;
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 5120, 10240), f, av),
                kKsplitW4Wide);
    // Below the wide threshold the narrow kernel still wins.
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 512, 512), f, av), kKsplit);
    // Past the split-K window a grouped 4-bit weight takes the 64x64 tile
    // (tile_load_b_w4 stages the dequantized, group-scaled half), from the
    // first row the GEMV gives up: batch*m = 9. Never the 128 tile, coopmat or
    // the tile-split-K pair -- none of them has a nibble loader.
    CHECK_ROUTE(select_matmul(dev, sh(1, 9, 512, 512), f, av), kTiled);
    CHECK_ROUTE(select_matmul(dev, sh(1, 1024, 2048, 6144), f, av), kTiled);
    CHECK_ROUTE(select_matmul(dev, sh(3, 3, 512, 512), f, av), kTiled);
    CHECK_ROUTE(select_matmul(dev, sh(1, 8, 512, 512), f, av), kKsplit);
    // A K that is not whole groups keeps the quad kernel past the window.
    CHECK_ROUTE(select_matmul(dev, sh(1, 9, 5152, 512), f, av), kQuad4);
    // A K that is not a whole number of groups would leave the scale walk
    // scaling a partial group, so the predicate refuses it. 5152 = 80*64 + 32.
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 5152, 10240), f, av), kKsplit);
}

void test_fallthrough_bits() {
    const DeviceTraits dev = traits_native_discrete();

    // A tile-split-K route needs BOTH modules. Half a pair is not a route: the
    // deposit's partials would never be folded, so the unsplit tile must take
    // the shape instead of the selector ignoring the missing bit.
    MatmulAvailability av = fp16_splitk();
    av.tile_ks_fold = false;
    MatmulPlan p = select_matmul(dev, sh(1, 9, 2048, 2048), fp16_w(), av);
    CHECK_ROUTE(p, kTiled);
    CHECK(p.ks_n == 0);

    av = fp16_splitk();
    av.tile_ks_split = false;
    CHECK_ROUTE(select_matmul(dev, sh(1, 9, 2048, 2048), fp16_w(), av), kTiled);

    // 512-lane byte WIDE needs the W8 WIDE module AND the 512 build; losing
    // the 512 one drops to the 256-lane WIDE row, not to the 4-column kernel.
    MatmulAvailability b512;
    b512.w8_wide = true;
    b512.w8_wide512 = true;
    MatmulKnobs kn;
    kn.ksplit512_enabled = true;
    p = select_matmul(dev, sh(1, 1, 2048, 2048), weight8(), b512, kn);
    CHECK_ROUTE(p, kKsplitW8Wide512);
    b512.w8_wide512 = false;
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 2048), weight8(), b512, kn),
                kKsplitW8Wide);
}

// int8 x int8 packed dot product (VKOP_DP4A). Every check here is a boundary
// that, if it slipped, would either run a float kernel over byte payloads or
// let a signed 32-bit accumulator wrap.
void test_coopvec_vmm_route() {
    const DeviceTraits dev = traits_thor();
    const MatmulAvailability av = coopvec_modules();
    const MatmulShape prefill = sh(1, 64, 2048, 2048);

    MatmulKnobs on;   // shipped default: coopvec auto-on
    MatmulKnobs off;
    off.coopvec_disabled = true;

    // Auto-selected: the same shape takes the coopvec route with the shipped
    // default knobs (device capability + shape gate only, no env).
    CHECK_ROUTE(select_matmul(dev, prefill, fp16_w(true), av, MatmulKnobs()),
                kCoopvecVmm);

    // VKOP_NO_COOPVEC keeps the engine's own coopmat route.
    MatmulPlan off_p = select_matmul(dev, prefill, fp16_w(true), av, off);
    CHECK(off_p.route != MatmulRoute::kCoopvecVmm);

    CHECK_ROUTE(select_matmul(dev, prefill, fp16_w(true), av, on),
                kCoopvecVmm);

    // The gate is exact -- each of these must fall back, or the kernel reads
    // past its workgroup. m not a multiple of LXSIZE(32) is the one that
    // returned garbage at m=16 and DEVICE_LOST under the sweep.
    for (int m : {16, 30, 33, 48, 95}) {
        MatmulPlan p = select_matmul(dev, sh(1, m, 2048, 2048), fp16_w(true),
                                     av, on);
        CHECK(p.route != MatmulRoute::kCoopvecVmm);
    }
    // m=96 is 3 workgroups exactly and must be taken.
    CHECK_ROUTE(select_matmul(dev, sh(1, 96, 2048, 2048), fp16_w(true), av, on),
                kCoopvecVmm);
    // transB=0 (the [K, N] layout coopvec cannot read row-major).
    CHECK(select_matmul(dev, prefill, fp16_w(false), av, on).route !=
          MatmulRoute::kCoopvecVmm);
    // N not a multiple of M_BLK(32): 2040 = 63*32 + 24.
    CHECK(select_matmul(dev, sh(1, 64, 2048, 2040), fp16_w(true), av, on)
              .route != MatmulRoute::kCoopvecVmm);
    // K not a multiple of K_BLK(256): 1920 = 7*256 + 128.
    CHECK(select_matmul(dev, sh(1, 64, 1920, 2048), fp16_w(true), av, on)
              .route != MatmulRoute::kCoopvecVmm);
    // K too small for a seeding step plus one accumulation (K < 2*K_BLK).
    CHECK(select_matmul(dev, sh(1, 64, 256, 2048), fp16_w(true), av, on)
              .route != MatmulRoute::kCoopvecVmm);
    // A byte weight has no coopvec path.
    CHECK(select_matmul(dev, prefill, weight8(true), av, on).route !=
          MatmulRoute::kCoopvecVmm);
    // Missing module: the device capability alone cannot reach it (av->
    // coopvec_vmm false), regardless of the shape gate passing.
    CHECK(select_matmul(dev, prefill, fp16_w(true), coop_modules(), on).route !=
          MatmulRoute::kCoopvecVmm);

    // --- the M_BLK rung ladder (device profile thresholds x n divisibility) ---
    // The Thor row is mid_min_m=64 / wide_min_m=128, so the rung tracks
    // min(m,128) while n is divisible by the rung. Every accepted shape carries
    // its rung on the plan; the op reads it for the grid and the pipeline.
    CHECK(select_matmul(dev, sh(1, 32, 2048, 2048), fp16_w(true), av, on)
              .coopvec_mblk == kCoopvecMBlk);
    CHECK(select_matmul(dev, sh(1, 64, 2048, 2048), fp16_w(true), av, on)
              .coopvec_mblk == kCoopvecMBlkMid);
    CHECK(select_matmul(dev, sh(1, 128, 2048, 2048), fp16_w(true), av, on)
              .coopvec_mblk == kCoopvecMBlkWide);
    CHECK(select_matmul(dev, sh(1, 4096, 2048, 2048), fp16_w(true), av, on)
              .coopvec_mblk == kCoopvecMBlkWide);
    // Threshold boundaries: m=63 is under mid, m=120 under wide. (m must still
    // be a multiple of 32, so 63/120 are not routable; use 32 and 96.)
    CHECK(select_matmul(dev, sh(1, 32, 2048, 2048), fp16_w(true), av, on)
              .coopvec_mblk == kCoopvecMBlk);
    CHECK(select_matmul(dev, sh(1, 96, 2048, 2048), fp16_w(true), av, on)
              .coopvec_mblk == kCoopvecMBlkMid);

    // n divisibility makes the ladder drop a rung at a time. 2080 = 65*32
    // (not 64): the wide and mid thresholds are met but neither rung divides n,
    // so it lands on the base, NOT on "no route". 2112 = 33*64 (not 128): mid
    // fits, wide does not.
    {
        MatmulPlan p = select_matmul(dev, sh(1, 128, 2048, 2080), fp16_w(true),
                                     av, on);
        CHECK_ROUTE(p, kCoopvecVmm);
        CHECK(p.coopvec_mblk == kCoopvecMBlk);
    }
    {
        MatmulPlan p = select_matmul(dev, sh(1, 128, 2048, 2112), fp16_w(true),
                                     av, on);
        CHECK_ROUTE(p, kCoopvecVmm);
        CHECK(p.coopvec_mblk == kCoopvecMBlkMid);
    }

    // The pure rung function, on its own: a device with no ladder thresholds
    // (every class but Thor's row) stays on the base rung whatever m is, and a
    // shape whose n no rung divides returns 0 -- which is what makes the gate
    // reject it.
    CHECK(coopvec_mblk_rung(2048, 4096, 0, 0) == kCoopvecMBlk);
    CHECK(coopvec_mblk_rung(2048, 4096, 64, 128) == kCoopvecMBlkWide);
    CHECK(coopvec_mblk_rung(2048, 96, 64, 128) == kCoopvecMBlkMid);
    CHECK(coopvec_mblk_rung(2048, 32, 64, 128) == kCoopvecMBlk);
    CHECK(coopvec_mblk_rung(2080, 4096, 64, 128) == kCoopvecMBlk);
    CHECK(coopvec_mblk_rung(2024, 4096, 64, 128) == 0); // 2024 = 8*253
}

// The SwiGLU-folded coopvec sibling. It shares the VMM gate but takes only the
// swiglu form, and its output width is n/2, so n_up % (M_BLK/2) is a real gate.
void test_coopvec_swiglu_route() {
    const DeviceTraits dev = traits_thor();
    const MatmulAvailability av = coopvec_modules();
    // A folded node's n is the PRE-fold width 2*n_up; the model's gate/up pair
    // is N_up=2048 -> n=4096.
    const MatmulShape prefill = sh(1, 128, 2048, 4096);

    MatmulKnobs on; // shipped default
    MatmulKnobs off;
    off.coopvec_disabled = true;

    auto swiglu_f = [](bool transB) {
        MatmulFeatures f = fp16_w(transB);
        f.swiglu = true;
        return f;
    };

    CHECK_ROUTE(select_matmul(dev, prefill, swiglu_f(true), av, MatmulKnobs()),
                kCoopvecSwiglu);
    CHECK(select_matmul(dev, prefill, swiglu_f(true), av, off).route !=
          MatmulRoute::kCoopvecSwiglu);
    // Not a swiglu node -> the plain VMM, not this route.
    CHECK_ROUTE(select_matmul(dev, prefill, fp16_w(true), av, on), kCoopvecVmm);
    // transB=0 (the [K, 2N] column-interleaved form) is not a layout the kernel
    // reads; only the transB=1 [2N, K] row-interleaved fold is.
    CHECK(select_matmul(dev, prefill, swiglu_f(false), av, on).route !=
          MatmulRoute::kCoopvecSwiglu);
    // A byte weight has its own folds in the engine.
    {
        MatmulFeatures w8 = swiglu_f(true);
        w8.weight = WeightKind::kInt8;
        CHECK(select_matmul(dev, prefill, w8, av, on).route !=
              MatmulRoute::kCoopvecSwiglu);
    }
    // Missing module: capability alone cannot reach it.
    CHECK(select_matmul(dev, prefill, swiglu_f(true), coop_modules(), on)
              .route != MatmulRoute::kCoopvecSwiglu);

    // Geometry gates. n=4096 -> n_up=2048, and M_BLK/2 is 16 at the base rung,
    // so an n_up that is not a multiple of 16 leaves a partial trailing band.
    // 2048 -> n=4096 is fine; n=4128 (n_up=2064 = 129*16? no: 2064=129*16) --
    // use n_up=2056 = 128.5*16 to break it.
    CHECK(select_matmul(dev, sh(1, 128, 2048, 4112), swiglu_f(true), av, on)
              .route != MatmulRoute::kCoopvecSwiglu); // n_up=2056, not %16
    // m must be a multiple of LXSIZE, same as the plain VMM (collective op).
    CHECK(select_matmul(dev, sh(1, 96, 2048, 4096), swiglu_f(true), av, on)
              .route == MatmulRoute::kCoopvecSwiglu); // 96 = 3*32
    CHECK(select_matmul(dev, sh(1, 95, 2048, 4096), swiglu_f(true), av, on)
              .route != MatmulRoute::kCoopvecSwiglu);
    // K gates are the VMM's.
    CHECK(select_matmul(dev, sh(1, 128, 1920, 4096), swiglu_f(true), av, on)
              .route != MatmulRoute::kCoopvecSwiglu); // K % 256
    CHECK(select_matmul(dev, sh(1, 128, 256, 4096), swiglu_f(true), av, on)
              .route != MatmulRoute::kCoopvecSwiglu); // K < 2*K_BLK

    // The rung is chosen on the band extent (n = 2*n_up), same ladder as VMM.
    CHECK(select_matmul(dev, sh(1, 32, 2048, 4096), swiglu_f(true), av, on)
              .coopvec_mblk == kCoopvecMBlk);
    CHECK(select_matmul(dev, sh(1, 128, 2048, 4096), swiglu_f(true), av, on)
              .coopvec_mblk == kCoopvecMBlkWide);

    // batch > 1: the kernel dispatches a single z layer and reads B as one
    // matrix, so a batched A would silently use only slice 0. Neither coopvec
    // route may be selected for it.
    CHECK(select_matmul(dev, sh(2, 128, 2048, 4096), swiglu_f(true), av, on)
              .route != MatmulRoute::kCoopvecSwiglu);
    CHECK(select_matmul(dev, sh(2, 128, 2048, 2048), fp16_w(true), av, on)
              .route != MatmulRoute::kCoopvecVmm);
}

// The int8 coopvec W8A8 route: the shared-matrix VMM with runtime activation
// quantization, matching the coopmat_i8 contract (int8 weight, fp16 activation,
// fp16 out, per-column weight scale). Its shape gate is the fp16 VMM's, with
// the weight kind swapped to int8 and BOTH weight layouts admitted (transB=1
// [N,K] row-major, transB=0 [K,N] column-major).
void test_coopvec_w8a8_route() {
    const DeviceTraits dev = traits_thor();
    const MatmulAvailability av = coopvec_modules();
    const MatmulShape prefill = sh(1, 128, 2048, 2048);

    MatmulKnobs on; // shipped default
    MatmulKnobs off;
    off.coopvec_disabled = true;

    // Auto-selected for an int8 weight, both layouts.
    CHECK_ROUTE(select_matmul(dev, prefill, weight8(true), av, on),
                kCoopvecW8A8);
    CHECK_ROUTE(select_matmul(dev, prefill, weight8(false), av, on),
                kCoopvecW8A8);
    // VKOP_NO_COOPVEC kills it.
    CHECK(select_matmul(dev, prefill, weight8(true), av, off).route !=
          MatmulRoute::kCoopvecW8A8);
    // Missing module: capability alone cannot reach it.
    CHECK(select_matmul(dev, prefill, weight8(true), coop_modules(), on).route !=
          MatmulRoute::kCoopvecW8A8);

    // An fp16 weight is the fp16 VMM's, not this route.
    CHECK_ROUTE(select_matmul(dev, prefill, fp16_w(true), av, on), kCoopvecVmm);
    // An int8 ACTIVATION is the opt-in dp4a contract (the graph already
    // quantized it); this route quantizes fp16 A itself, so it must decline.
    {
        MatmulFeatures f = weight8(true);
        f.a_int8 = true;
        CHECK(select_matmul(dev, prefill, f, av, on).route !=
              MatmulRoute::kCoopvecW8A8);
    }
    // A stacked epilogue has its own kernel.
    {
        MatmulFeatures f = weight8(true);
        f.swiglu = true;
        CHECK(select_matmul(dev, prefill, f, av, on).route !=
              MatmulRoute::kCoopvecW8A8);
        f = weight8(true);
        f.down_act = true;
        CHECK(select_matmul(dev, prefill, f, av, on).route !=
              MatmulRoute::kCoopvecW8A8);
    }

    // Geometry: m % 32 (collective op), n on the M_BLK ladder, K in K_BLK steps.
    CHECK(select_matmul(dev, sh(1, 96, 2048, 2048), weight8(true), av, on)
              .route == MatmulRoute::kCoopvecW8A8); // 96 = 3*32
    CHECK(select_matmul(dev, sh(1, 95, 2048, 2048), weight8(true), av, on)
              .route != MatmulRoute::kCoopvecW8A8);
    CHECK(select_matmul(dev, sh(1, 128, 2048, 2064), weight8(true), av, on)
              .route != MatmulRoute::kCoopvecW8A8); // n=2064: not %32 (no rung)
    CHECK(select_matmul(dev, sh(1, 128, 1920, 2048), weight8(true), av, on)
              .route != MatmulRoute::kCoopvecW8A8); // K % 256
    CHECK(select_matmul(dev, sh(1, 128, 256, 2048), weight8(true), av, on)
              .route != MatmulRoute::kCoopvecW8A8); // K < 2*K_BLK

    // batch > 1: the kernel dispatches a single z layer.
    CHECK(select_matmul(dev, sh(2, 128, 2048, 2048), weight8(true), av, on)
              .route != MatmulRoute::kCoopvecW8A8);

    // The int32 accumulator's hard K ceiling (kDp4aMaxK = 131071). A K past it
    // would wrap to garbage, so the gate must fail closed. 131072 = 2^17 is
    // 512*256 (K_BLK-aligned) and just past the bound.
    CHECK(select_matmul(dev, sh(1, 128, 131072, 2048), weight8(true), av, on)
              .route != MatmulRoute::kCoopvecW8A8);

    // The rung is chosen on n, same ladder as the fp16 VMM.
    CHECK(select_matmul(dev, sh(1, 32, 2048, 2048), weight8(true), av, on)
              .coopvec_mblk == kCoopvecMBlk);
    CHECK(select_matmul(dev, sh(1, 128, 2048, 2048), weight8(true), av, on)
              .coopvec_mblk == kCoopvecMBlkWide);
}

void test_dp4a_routes() {
    const DeviceTraits dev = traits_dp4a();
    const MatmulAvailability av = dp4a_modules();
    const MatmulShape decode = sh(1, 1, 2048, 2048);

    MatmulKnobs on;
    on.dp4a_enabled = true;

    // Default OFF: the same device, availability and shape keep the byte WIDE
    // GEMV. This is the shipped behaviour and the reason the route is opt-in.
    MatmulPlan p = select_matmul(dev, decode, w8a8(), av, MatmulKnobs());
    CHECK_ROUTE(p, kKsplitW8Wide);

    // Opted in on a device with the packed form accelerated: DP4A wins, even
    // though the byte WIDE row would also apply (n >= 896). That ordering is
    // deliberate -- see the rule comment.
    p = select_matmul(dev, decode, w8a8(), av, on);
    CHECK_ROUTE(p, kKsplitW8A8Dp4a);
    CHECK(!p.wide);
    // Same block-floor walk as the byte WIDE kernel, in 4-column groups: n/4 =
    // 512 groups, and q walks down from 256 while UP_DIV(groups, q) stays under
    // the floor of 8 (2 -> 4 -> 8), landing on q = 64.
    CHECK(p.ksplit_q == 64);

    // An fp16 activation is the ordinary case: the DP4A gate must not claim it
    // even with the knob on.
    p = select_matmul(dev, decode, weight8(), av, on);
    CHECK_ROUTE(p, kKsplitW8Wide);

    // The int32 ceiling. The safe bound is K * 128 * 128 < 2^31, i.e.
    // K <= 131071; every K below is a multiple of 4 so the dot-word gate does
    // not mask the overflow gate. One -128 element makes a term 16384, and
    // 131072 of them reach 2^31 exactly.
    p = select_matmul(dev, sh(1, 1, 131068, 2048), w8a8(), av, on);
    CHECK_ROUTE(p, kKsplitW8A8Dp4a);
    p = select_matmul(dev, sh(1, 1, 131072, 2048), w8a8(), av, on);
    CHECK(p.route != MatmulRoute::kKsplitW8A8Dp4a);
    // 133148 sits INSIDE the published "K < 133152" window but already
    // overflows under the symmetric 127*127 bound (133145 is the last K that
    // fits with 127s), so a gate written to the published figure accepts it.
    p = select_matmul(dev, sh(1, 1, 133148, 2048), w8a8(), av, on);
    CHECK(p.route != MatmulRoute::kKsplitW8A8Dp4a);

    // Non-int8 weight (fp8 shares the byte kernels but is not a signed dot
    // product operand -- its bytes are a float encoding).
    MatmulFeatures f8 = w8a8();
    f8.weight = WeightKind::kFp8;
    CHECK(select_matmul(dev, decode, f8, av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // int8 weight with a float activation (weight-only quantization).
    CHECK(select_matmul(dev, decode, weight8(), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // 4-bit weight is not a byte operand at all.
    MatmulFeatures w4 = w8a8();
    w4.weight = WeightKind::kInt4;
    CHECK(select_matmul(dev, decode, w4, av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // Device without the feature (or without the accelerated packed form):
    // the flag alone must not route. This is the exact failure the old
    // api_version < 1.3 probe produced -- feature "on" nowhere, kernel
    // rejected at pipeline creation -- and the gate has to fail closed.
    DeviceTraits no_dot = traits_native_discrete();
    CHECK(select_matmul(no_dot, decode, w8a8(), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // Module missing (archive without the key, or the driver refused it): the
    // availability bit is what the op clears, and the table must fall through
    // rather than emit a route with nothing to dispatch.
    CHECK_ROUTE(select_matmul(dev, decode, w8a8(), int8_modules(), on),
                kKsplitW8Wide);

    // K and N must be whole dot-words (4 bytes each) -- the kernel reads one
    // 32-bit word per side.
    CHECK(select_matmul(dev, sh(1, 1, 2046, 2048), w8a8(), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);
    CHECK(select_matmul(dev, sh(1, 1, 2048, 2046), w8a8(), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // Decode-shaped only (batch * m <= 8), like every split-K GEMV row: past
    // it the tile owns the shape and a row-per-block kernel is the wrong
    // launch.
    CHECK(select_matmul(dev, sh(1, 9, 2048, 2048), w8a8(), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);
    // batch * m, not m alone: 2 x 3 = 6 is inside the window, 3 x 4 = 12 is
    // not.
    CHECK_ROUTE(select_matmul(dev, sh(2, 3, 2048, 2048), w8a8(), av, on),
                kKsplitW8A8Dp4a);
    CHECK(select_matmul(dev, sh(3, 4, 2048, 2048), w8a8(), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // K < 256 is not worth a dot loop (one block would cover the whole row).
    CHECK(select_matmul(dev, sh(1, 1, 128, 2048), w8a8(), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // transB: the DP4A module walks [K, N] rows like the WIDE kernels, so a
    // folded-transpose weight must stay on the 4-column split-K form.
    CHECK(select_matmul(dev, sh(1, 1, 2048, 2048), w8a8(true), av, on).route !=
          MatmulRoute::kKsplitW8A8Dp4a);

    // Odd N has no fused epilogue for the byte kernels either.
    MatmulKnobs on_odd = on;
    CHECK(select_matmul(dev, sh(1, 1, 2048, 2047), w8a8(), av, on_odd).route !=
          MatmulRoute::kKsplitW8A8Dp4a);
}

void test_mvk_routes() {
    const MatmulAvailability av = int8_modules();

    // AMD 560X: the byte GEMV keeps the whole split-K window, so m = 8 is
    // still a GEMV and m = 9 is the tile.
    const DeviceTraits amd = traits_mvk_amd();
    CHECK_ROUTE(select_matmul(amd, sh(1, 8, 2048, 2048), weight8(), av),
                kKsplitW8Wide);
    CHECK_ROUTE(select_matmul(amd, sh(1, 9, 2048, 2048), weight8(), av),
                kTiled);

    // fp16 crosses at m = 4 on that part, and 96 blocks already clear its
    // 32-block saturation target, so the tile takes m = 4 without a K split.
    MatmulPlan p = select_matmul(amd, sh(1, 4, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kTiled);
    CHECK(p.ks_n == 0);
    p = select_matmul(amd, sh(1, 3, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kKsplitWide);

    // Intel UHD 630: both crossovers sit past the window, so every row the
    // GEMV gate admits stays GEMV and the tile starts at 9.
    const DeviceTraits intel = traits_mvk_intel();
    CHECK_ROUTE(select_matmul(intel, sh(1, 8, 2048, 2048), fp16_w(), av),
                kKsplitWide);
    CHECK_ROUTE(select_matmul(intel, sh(1, 9, 2048, 2048), fp16_w(), av),
                kTiled);
}

// moltenvk-amd decode GEMV launch, as measured with benchmark/bench_route on
// the 560X (see the profile row in core/KernelSelect.cpp for the numbers).
void test_mvk_amd_decode() {
    const DeviceTraits amd = traits_mvk_amd();
    MatmulAvailability av = int8_modules();
    av.w8_wide512 = true;
    av.ksplit512 = true;
    struct Row { int k, n, q; } rows[] = {
        {2048, 1024, 8},    // k/v: the floor's q
        {2048, 2048, 16},   // q/o
        {2048, 12288, 64},  // fused gate/up
        {6144, 2048, 64},   // down: deep K
        {4096, 4096, 64},   // deep K, wider N
        {6144, 1024, 8},    // deep K, but q=64 would leave one block
        {2048, 151936, 64}, // lm_head: capped from 256
    };
    for (const Row &r : rows) {
        MatmulPlan p = select_matmul(amd, sh(1, 1, r.k, r.n), weight8(), av);
        CHECK_ROUTE(p, kKsplitW8Wide512);
        if (p.ksplit_q != r.q) {
            std::printf("  amd int8 K=%d N=%d: q=%d, want %d\n", r.k, r.n,
                        p.ksplit_q, r.q);
        }
        CHECK(p.ksplit_q == r.q);
    }
    // VKOP_KSPLIT512=0 still turns the profile default off.
    MatmulKnobs off;
    off.ksplit512_disabled = true;
    CHECK_ROUTE(select_matmul(amd, sh(1, 1, 2048, 2048), weight8(), av, off),
                kKsplitW8Wide);
    // fp16 weights keep the 512-lane builds opt-in on this part.
    CHECK(select_matmul(amd, sh(1, 1, 2048, 2048), fp16_w(), av).route !=
          MatmulRoute::kKsplitWide512);
    // Other profiles are untouched: no 512-lane default, q from the floor.
    MatmulPlan nd = select_matmul(traits_native_discrete(),
                                  sh(1, 1, 6144, 2048), weight8(), av);
    CHECK_ROUTE(nd, kKsplitW8Wide);
    CHECK(nd.ksplit_q == 16);

    // 4-bit: WIDE from N = 1024, lm_head q capped at 64.
    MatmulFeatures w4 = fp16_w();
    w4.weight = WeightKind::kInt4;
    w4.group_size = 64;
    CHECK_ROUTE(select_matmul(amd, sh(1, 1, 2048, 1024), w4, av), kKsplitW4Wide);
    MatmulPlan lm = select_matmul(amd, sh(1, 1, 2048, 151936), w4, av);
    CHECK_ROUTE(lm, kKsplitW4Wide);
    CHECK(lm.ksplit_q == 64);
    CHECK(select_matmul(amd, sh(1, 1, 2048, 12288), w4, av).ksplit_q == 32);

    const DeviceProfile &prof = device_profile_for(amd);
    CHECK(prof.attn_split_target_wgs == 64);
    CHECK(prof.attn_flash_min_rows == 8);
    // native-discrete carries its own measured attention numbers now (see
    // test_profiles); it no longer falls through to the generic defaults.
    const DeviceProfile &nd_prof = device_profile_for(traits_native_discrete());
    CHECK(nd_prof.attn_split_target_wgs == 64);
    CHECK(nd_prof.attn_flash_min_rows == 16);
}

void print_native_decode_table() {
    const DeviceTraits dev = traits_native_discrete();
    const MatmulAvailability av = int8_modules();
    struct Row {
        const char *name;
        int k, n;
        WeightKind w;
        bool transB;
    };
    const Row rows[] = {
        {"q/k/v/o", 2048, 2048, WeightKind::kFp16, false},
        {"gate/up", 2048, 6144, WeightKind::kFp16, false},
        {"down", 6144, 2048, WeightKind::kFp16, false},
        {"lm_head", 2048, 151936, WeightKind::kFp16, false},
    };
    std::printf("\nnative-discrete (GTX 1070) m=1 decode:\n");
    std::printf("%-9s %6s %6s %8s %6s %6s\n", "shape", "k", "n", "route", "q",
                "wide");
    for (const Row &r : rows) {
        MatmulFeatures f;
        f.fp16 = true;
        f.weight = r.w;
        f.transB = r.transB;
        const MatmulPlan p = select_matmul(dev, sh(1, 1, r.k, r.n), f, av);
        std::printf("%-9s %6d %6d %8s %6d %6d\n", r.name, r.k, r.n, p.tag,
                    p.ksplit_q, p.wide ? 1 : 0);
    }

    std::printf("byte weight:\n");
    for (const Row &r : rows) {
        MatmulFeatures f;
        f.fp16 = true;
        f.weight = WeightKind::kInt8;
        const MatmulPlan p = select_matmul(dev, sh(1, 1, r.k, r.n), f, av);
        std::printf("%-9s %6d %6d %8s %6d %6d\n", r.name, r.k, r.n, p.tag,
                    p.ksplit_q, p.wide ? 1 : 0);
    }
}

} // namespace

// Apple behind MoltenVK: the split-K GEMV keeps the whole batch*m <= 8 window
// for both dtypes, the tile takes m >= 9, and the byte WIDE floor is 32 blocks.
void test_mvk_apple_routes() {
    const DeviceTraits dev = traits_mvk_apple();

    // fp16 m = 3..8 used to fall to the tile on the generic profile.
    for (int m : {1, 2, 3, 4, 8}) {
        MatmulPlan p = select_matmul(dev, sh(1, m, 2048, 6144), fp16_w(),
                                     fp16_splitk());
        CHECK_ROUTE(p, kKsplitWide);
        p = select_matmul(dev, sh(1, m, 4096, 16384), fp16_w(), fp16_splitk());
        CHECK_ROUTE(p, kKsplitWide);
    }
    MatmulPlan p =
        select_matmul(dev, sh(1, 9, 2048, 6144), fp16_w(), fp16_splitk());
    CHECK(p.tiled);

    // int8: GEMV for m <= 8, tile from 9.
    const MatmulAvailability av8 = int8_modules();
    for (int m : {2, 3, 8}) {
        p = select_matmul(dev, sh(1, m, 2048, 151936), weight8(), av8);
        CHECK_ROUTE(p, kKsplitW8Wide);
    }
    p = select_matmul(dev, sh(1, 9, 2048, 6144), weight8(), av8);
    CHECK(p.tiled);

    // Byte WIDE floor 32: n = 8192 -> 512 16-col groups, q = 16 -> 32 blocks
    // (the generic floor 8 took q = 64 -> 8 blocks).
    p = select_matmul(dev, sh(1, 1, 2048, 8192), weight8(), av8);
    CHECK_ROUTE(p, kKsplitW8Wide);
    CHECK(p.ksplit_q == 16);
    p = select_matmul(dev, sh(1, 1, 2048, 32768), weight8(), av8);
    CHECK(p.ksplit_q == 64);
    // lm_head already clears 32 blocks at q = 256.
    p = select_matmul(dev, sh(1, 1, 2048, 151936), weight8(), av8);
    CHECK(p.ksplit_q == 256);

    // The env knob still overrides the profile.
    MatmulKnobs kn;
    kn.ksplit_floor = 8;
    p = select_matmul(dev, sh(1, 1, 2048, 8192), weight8(), av8, kn);
    CHECK(p.ksplit_q == 64);

    // Other classes keep floor 8.
    p = select_matmul(traits_native_discrete(), sh(1, 1, 2048, 8192),
                      weight8(), av8);
    CHECK(p.ksplit_q == 64);
}

// A bf16 weight holding |w| > 65504 (bf16_wide): every tile route stages B as
// half and would clamp it, so none of them may be picked on any device, shape
// or availability; the in-range bf16 weight still takes the tile.
// A bf16 ACTIVATION (MatmulFeatures::act_bf16) takes the route the fp16
// graph takes whenever that route has a bf16 build -- the GEMVs (256- and
// 512-lane, WIDE), fused, the tile family (64x64 / 128x128 / Apple coop8),
// tile-split-K, reduce_pack and attn_softmax -- and never a KHR
// cooperative-matrix route or the down_act fold. Every shape now has a kept
// route (odd N lands on reduce_pack, whose pack pass encodes bf16).
void test_bf16_act_routes() {
    const DeviceTraits devs[] = {traits_native_discrete(), traits_ada(),
                                 traits_mvk_apple(), traits_mvk_amd(),
                                 traits_mvk_intel()};
    MatmulAvailability all = coop_modules();
    all.ksplit512 = true;
    all.down_act = true;
    MatmulKnobs ks512;
    ks512.ksplit512_enabled = true;
    const MatmulAvailability avs[] = {fp16_only(), fp16_splitk(), all};
    int same = 0, diverted = 0;
    for (const auto &dev : devs) {
        for (const auto &av : avs) {
            for (const MatmulKnobs &kn : {MatmulKnobs{}, ks512}) {
                for (int m : {1, 3, 8, 16, 64, 130, 256}) {
                    for (int k : {64, 256, 1024}) {
                        for (int n : {7, 12, 64, 192, 2056, 4096}) {
                            for (bool tb : {false, true}) {
                                MatmulFeatures f16 = fp16_w(tb);
                                MatmulFeatures f = fp16_w(tb);
                                f.weight = WeightKind::kBf16;
                                f.act_bf16 = true;
                                MatmulPlan p = select_matmul(
                                    dev, sh(1, m, k, n), f, av, kn);
                                MatmulPlan q = select_matmul(
                                    dev, sh(1, m, k, n), f16, av, kn);
                                CHECK(matmul_route_takes_bf16_act(p.route));
                                CHECK(p.coop_split == 0);
                                if (matmul_route_takes_bf16_act(q.route)) {
                                    CHECK(p.route == q.route);
                                    CHECK(p.ks_n == q.ks_n);
                                    CHECK(p.ksplit_q == q.ksplit_q);
                                    ++same;
                                } else {
                                    // fp16 took a KHR coopmat route.
                                    ++diverted;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(same > 0 && diverted > 0);
    // The fused QK^T + softmax row kernel takes a bf16 K beside a bf16 Q.
    {
        MatmulFeatures f = fp16_w(true);
        f.weight = WeightKind::kBf16;
        f.act_bf16 = true;
        f.attn_softmax = true;
        f.epi_bias = true;
        MatmulPlan p = select_matmul(traits_mvk_apple(), sh(16, 1, 128, 512),
                                     f, fp16_only());
        CHECK(p.route == MatmulRoute::kAttnSoftmax);
        // ... but not a bf16 weight beside an fp16 activation.
        f.act_bf16 = false;
        p = select_matmul(traits_mvk_apple(), sh(16, 1, 128, 512), f,
                          fp16_only());
        CHECK(p.route != MatmulRoute::kAttnSoftmax);
    }
    // bf16_wide (|w| > 65504) keeps an fp16 activation off the tile routes,
    // but the _bf16 module's tiles decode B as bf16 and coop8 scales it.
    {
        MatmulFeatures f = fp16_w();
        f.weight = WeightKind::kBf16;
        f.bf16_wide = true;
        f.act_bf16 = true;
        MatmulPlan p = select_matmul(traits_mvk_apple(), sh(1, 256, 1024, 2048),
                                     f, fp16_only());
        CHECK(p.tiled);
    }
    // The WIDE GEMV family is format-agnostic at COMPILE time: its A decode is
    // unpackA2 and its store is ENC2, both driven by uPC.bf16 bits, and the
    // -DW8_WIDE entry reaches none of the #ifdef BF16 blocks (those are the
    // tile macros and epi_bias_at, which DCE drops from this module). So
    // -DFP16 and -DFP16 -DBF16 produce byte-identical SPIR-V for it and the
    // shipped _fp16 key serves a bf16 activation directly -- which is why these
    // routes are admitted here while the tile family needs its own _bf16 keys.
    for (MatmulRoute r :
         {MatmulRoute::kKsplit, MatmulRoute::kKsplitWide, MatmulRoute::kFusedFp16,
          MatmulRoute::kTiled, MatmulRoute::kTiledKs, MatmulRoute::kKsplit512,
          MatmulRoute::kKsplitWide512, MatmulRoute::kKsplitW4Wide,
          MatmulRoute::kKsplitW4Wide512, MatmulRoute::kKsplitW8Wide,
          MatmulRoute::kKsplitW8Wide512, MatmulRoute::kReducePack,
          MatmulRoute::kAttnSoftmax}) {
        CHECK(matmul_route_takes_bf16_act(r));
    }
    for (MatmulRoute r : {MatmulRoute::kCoopmat, MatmulRoute::kCoopmatSplitK,
                          MatmulRoute::kCoopmatInwg, MatmulRoute::kCoopmatSkLast,
                          MatmulRoute::kCoopmatI8, MatmulRoute::kDownActFold,
                          MatmulRoute::kQuad4, MatmulRoute::kKsplitW8A8Dp4a,
                          MatmulRoute::kTiledW8A8Dp4a}) {
        CHECK(!matmul_route_takes_bf16_act(r));
    }
    std::printf("bf16 activation routes: %d same as fp16, %d diverted from "
                "a KHR coopmat route\n",
                same, diverted);
}

void test_bf16_wide_routes() {
    const DeviceTraits devs[] = {traits_native_discrete(), traits_ada(),
                                 traits_mvk_apple(), traits_mvk_amd(),
                                 traits_mvk_intel()};
    const MatmulAvailability avs[] = {fp16_only(), fp16_splitk(),
                                      coop_modules()};
    int checked = 0;
    for (const auto &dev : devs) {
        for (const auto &av : avs) {
            for (int batch : {1, 3}) {
                for (int m : {1, 4, 8, 9, 16, 33, 64, 130, 256, 1024}) {
                    for (int k : {64, 256, 1024, 4096}) {
                        for (int n : {64, 96, 192, 2048, 6144, 151936}) {
                            for (bool tb : {false, true}) {
                                MatmulFeatures f = fp16_w(tb);
                                f.weight = WeightKind::kBf16;
                                f.bf16_wide = true;
                                MatmulPlan p = select_matmul(
                                    dev, sh(batch, m, k, n), f, av);
                                CHECK(!p.tiled);
                                CHECK(p.route != MatmulRoute::kTiled);
                                CHECK(p.route != MatmulRoute::kTiledKs);
                                CHECK(p.route != MatmulRoute::kCoopmat);
                                CHECK(p.ks_n == 0);
                                ++checked;
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(checked > 0);

    // Prefill on Apple: in range the tile (coop8) takes it; wide falls to the
    // column-parallel even-N kernel, which decodes bf16 to fp32.
    const DeviceTraits apple = traits_mvk_apple();
    MatmulFeatures in_range = fp16_w();
    in_range.weight = WeightKind::kBf16;
    MatmulPlan p = select_matmul(apple, sh(1, 64, 128, 64), in_range,
                                 fp16_splitk());
    CHECK(p.tiled);
    MatmulFeatures wide = in_range;
    wide.bf16_wide = true;
    p = select_matmul(apple, sh(1, 64, 128, 64), wide, fp16_splitk());
    CHECK_ROUTE(p, kFusedFp16);
    // Decode is untouched: the split-K GEMV already reads bf16 as fp32.
    p = select_matmul(apple, sh(1, 1, 2048, 6144), wide, fp16_splitk());
    CHECK_ROUTE(p, kKsplitWide);
    // The flag means nothing on a non-bf16 weight.
    MatmulFeatures fp16_flagged = fp16_w();
    fp16_flagged.bf16_wide = true;
    p = select_matmul(apple, sh(1, 64, 128, 64), fp16_flagged, fp16_splitk());
    CHECK(p.tiled);
}

// The Ada row, pinned from bench_route 2026-12-01 (RTX 4000 Ada, chain-timed
// and CPU-checked) plus in-model VKOP_SUBMIT_PROF on Qwen3-VL-2B and on H3's
// int8 text encoder. Each expectation is the route that sweep measured fastest.
void test_native_mma16_decode() {
    const DeviceTraits dev = traits_ada();
    const MatmulAvailability av = int8_modules();

    // Narrow byte shapes stay on the WIDE build (the threshold is still 896),
    // but the raised launch floor pulls q down so the grid clears 32 blocks
    // per slice: q=4 at N=1024/2048, 8 at 6144, 16 at 12288. That re-split is
    // the whole int8 win (int8 K=2048 N=2048 33.4 -> 16.6 us).
    MatmulPlan p = select_matmul(dev, sh(1, 1, 2048, 1024), weight8(), av);
    CHECK_ROUTE(p, kKsplitW8Wide);
    CHECK(p.ksplit_q == 4);
    p = select_matmul(dev, sh(1, 1, 2048, 2048), weight8(), av);
    CHECK_ROUTE(p, kKsplitW8Wide);
    CHECK(p.ksplit_q == 4);

    // Decode down_proj, K deep: same WIDE build at q=4.
    p = select_matmul(dev, sh(1, 1, 6144, 2048), weight8(), av);
    CHECK_ROUTE(p, kKsplitW8Wide);
    CHECK(p.ksplit_q == 4);
    // gate/up (N = 12288) walks q to 16.
    p = select_matmul(dev, sh(1, 1, 2048, 12288), weight8(), av);
    CHECK_ROUTE(p, kKsplitW8Wide);
    CHECK(p.ksplit_q == 16);
    // lm_head: q=256 already clears the floor, unchanged by it.
    p = select_matmul(dev, sh(1, 1, 2048, 151936), weight8(), av);
    CHECK_ROUTE(p, kKsplitW8Wide);
    CHECK(p.ksplit_q == 256);

    // 4-bit WIDE from N = 512: the plain w4 kernel splits K over 16 lanes and
    // cannot fill 48 SMs (2048x512 11.5 vs 40.4 us, 2048x1024 12.0 vs 39.0).
    MatmulFeatures w4 = fp16_w();
    w4.weight = WeightKind::kInt4;
    w4.group_size = 64;
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 512), w4, av),
                kKsplitW4Wide);
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 1024), w4, av),
                kKsplitW4Wide);
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 12288), w4, av),
                kKsplitW4Wide);
    // Below 512 it stays on the 4-column kernel.
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 256), w4, av), kKsplit);

    // fp16 is untouched by the byte/w4 bands: WIDE from 2048 as on every
    // other profile.
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 1024), fp16_w(), fp16_only()),
                kKsplit);
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 2048), fp16_w(), fp16_only()),
                kKsplitWide);

    // m > 8 leaves the split-K window exactly as on native-discrete: the tile
    // owns it.
    CHECK_ROUTE(select_matmul(dev, sh(1, 9, 2048, 2048), fp16_w(),
                              fp16_splitk()),
                kTiledKs);
}

// L20 (92 SMs, 96 MiB L2): the bench_matmul-measured decode launch fixes.
void test_l20_routes() {
    const DeviceTraits dev = traits_l20();
    MatmulAvailability av = int8_modules();
    av.ksplit512 = true;
    av.w8_wide512 = true;

    // fp16 WIDE uses the 512-lane build and the 64-block m=1 floor: q walks
    // down to q=8 at N=2048-6144 (q=4 at N=2048 measured slower, so q>=8),
    // q=16 at N=8192-16384, and keeps the default large q at K>=8192 or
    // N>16384 (lm_head 151936 q=256).
    struct F16Row { int k, n, m, q; MatmulRoute route; } f16_rows[] = {
        {2048, 2048, 1, 8, MatmulRoute::kKsplitWide512},
        {2048, 4096, 1, 8, MatmulRoute::kKsplitWide512},
        {2048, 6144, 1, 8, MatmulRoute::kKsplitWide512},
        {2048, 8192, 1, 16, MatmulRoute::kKsplitWide512},
        {2048, 12288, 1, 16, MatmulRoute::kKsplitWide512},
        {2048, 16384, 1, 16, MatmulRoute::kKsplitWide512},
        {6144, 2048, 1, 8, MatmulRoute::kKsplitWide512},
        {4096, 4096, 1, 8, MatmulRoute::kKsplitWide512},
        {2048, 65536, 1, 256, MatmulRoute::kKsplitWide512},
        {2048, 151936, 1, 256, MatmulRoute::kKsplitWide512},
        {8192, 16384, 1, 64, MatmulRoute::kKsplitWide512},
        // m > 1 keeps the default 32-block floor (floor only for m == 1).
        {2048, 4096, 4, 16, MatmulRoute::kKsplitWide512},
        // No 512-lane module: drops to the 256-lane WIDE with the same q.
        {2048, 8192, 1, 16, MatmulRoute::kKsplitWide},
    };
    MatmulAvailability no512 = int8_modules();
    for (const F16Row &r : f16_rows) {
        const MatmulAvailability &a =
            r.route == MatmulRoute::kKsplitWide ? no512 : av;
        MatmulPlan p = select_matmul(dev, sh(1, r.m, r.k, r.n), fp16_w(), a);
        check_route(p, r.route, __LINE__);
        if (p.ksplit_q != r.q) {
            std::printf("  l20 fp16 K=%d N=%d m=%d: q=%d, want %d\n", r.k, r.n,
                        r.m, p.ksplit_q, r.q);
        }
        CHECK(p.ksplit_q == r.q);
    }
    // fp16 wide-band m=7/8 stays on the GEMV (not the 0.16-0.31 ms tile);
    // Naive tile route would be tiled_ks/tiled. With no module and CUDA
    // unavailable in the selector, the fallback is the WIDE GEMV.
    CHECK_ROUTE(select_matmul(dev, sh(1, 7, 2048, 6144), fp16_w(), av),
                kKsplitWide512);
    CHECK_ROUTE(select_matmul(dev, sh(1, 8, 2048, 12288), fp16_w(), av),
                kKsplitWide512);
    // m=9 enters the tile band (CUDA bridge picks it up in the op).
    MatmulPlan p = select_matmul(dev, sh(1, 9, 2048, 6144), fp16_w(), av);
    CHECK_ROUTE(p, kTiledKs);
    CHECK(p.ks_n == 2);

    // int8: N<=4096 at batch*m<=2 uses the non-WIDE 512-lane kernel
    // (floor 64: q=4/8/16 at N=1024/2048/4096); m=4 and N>=6144 keep the
    // 256-lane WIDE build with q=8 (including the q8 cap up to N=16384).
    struct B8Row { int k, n, m, q; MatmulRoute route; } b8_rows[] = {
        {2048, 1024, 1, 4, MatmulRoute::kKsplit512},
        {2048, 2048, 1, 8, MatmulRoute::kKsplit512},
        {2048, 4096, 1, 16, MatmulRoute::kKsplit512},
        {2048, 1024, 4, 4, MatmulRoute::kKsplitW8Wide},
        {2048, 4096, 4, 8, MatmulRoute::kKsplitW8Wide},
        {2048, 6144, 1, 8, MatmulRoute::kKsplitW8Wide},
        {2048, 8192, 1, 8, MatmulRoute::kKsplitW8Wide},
        {2048, 12288, 1, 8, MatmulRoute::kKsplitW8Wide},
        {2048, 16384, 1, 8, MatmulRoute::kKsplitW8Wide},
        {2048, 65536, 1, 128, MatmulRoute::kKsplitW8Wide},
        {2048, 151936, 1, 256, MatmulRoute::kKsplitW8Wide},
        // lg m=4 on the narrow end takes the non-WIDE 512-lane build.
        {2048, 4096, 2, 16, MatmulRoute::kKsplit512},
    };
    for (const B8Row &r : b8_rows) {
        MatmulPlan bp =
            select_matmul(dev, sh(1, r.m, r.k, r.n), weight8(), av);
        check_route(bp, r.route, __LINE__);
        if (bp.ksplit_q != r.q) {
            std::printf("  l20 int8 K=%d N=%d m=%d: q=%d, want %d\n", r.k, r.n,
                        r.m, bp.ksplit_q, r.q);
        }
        CHECK(bp.ksplit_q == r.q);
    }
    // transB byte weights never take WIDE; the 512-lane non-WIDE build wins
    // the transB shape on L20 (0.0087 vs 0.0091 at 2048x2048; 0.0119 vs
    // 0.0133 at 5120x2048).
    p = select_matmul(dev, sh(1, 1, 2048, 2048), weight8(true), av);
    CHECK_ROUTE(p, kKsplit512);
    CHECK(p.ksplit_q == 8);

    // 4-bit WIDE shares the q floor/cap and min q 4: q=4 at N=1024,
    // q=8 at 2048-6144, q=16 at 12288-16384.
    MatmulFeatures w4 = fp16_w();
    w4.weight = WeightKind::kInt4;
    w4.group_size = 64;
    struct W4Row { int k, n, q; } w4_rows[] = {
        {2048, 1024, 4}, {2048, 2048, 4}, {2048, 4096, 8},
        {2048, 12288, 16}, {2048, 16384, 16}, {4096, 4096, 8},
        {6144, 2048, 8},
    };
    for (const W4Row &r : w4_rows) {
        MatmulPlan wp = select_matmul(dev, sh(1, 1, r.k, r.n), w4, av);
        CHECK_ROUTE(wp, kKsplitW4Wide);
        if (wp.ksplit_q != r.q) {
            std::printf("  l20 int4 K=%d N=%d: q=%d, want %d\n", r.k, r.n,
                        wp.ksplit_q, r.q);
        }
        CHECK(wp.ksplit_q == r.q);
    }
    // Other profiles keep the shipped defaults.
    const DeviceProfile &native = device_profile_for(traits_native_discrete());
    CHECK(native.wide_q_floor == 0);
    CHECK(native.byte_wide_q8_max_n == 0);
    CHECK(native.byte_ksplit512_max_n == 0);
    CHECK(native.ksplit512_w8_wide);
    CHECK(!native.ksplit512_fp16_wide);
    CHECK(native.cuda_min_rows == 0);
    CHECK(native.cuda_min_rows_wide == 0);
    CHECK(native.cuda_wide_n == 0);
    const DeviceProfile &generic_um =
        device_profile_for(traits_native_um_no_sint8());
    CHECK(generic_um.device_class == DeviceClass::kGeneric);
    CHECK(generic_um.cuda_min_rows == 0);
    CHECK(generic_um.cuda_min_rows_wide == 0);
    CHECK(generic_um.cuda_wide_n == 0);
}

// H20 (78 SMs, 60 MiB L2): bench_route 2026-12-24 decode launch and CUDA
// bridge policy.
void test_h20_routes() {
    const DeviceTraits dev = traits_h20();
    MatmulAvailability av = int8_modules();
    av.ksplit512 = true;
    av.w8_wide512 = true;

    // fp16 WIDE uses the 512-lane build from N>=1024. m=1 floor 64 with
    // q_max_mid=64 and min q 4: q=4 at N=1024/2048, q=16 at N=12288, q=64
    // at lm_head (best 175.6 vs q=256 225.4).
    struct F16Row { int k, n, m, q; MatmulRoute route; } f16_rows[] = {
        {2048, 1024, 1, 4, MatmulRoute::kKsplitWide512},
        {2048, 2048, 1, 4, MatmulRoute::kKsplitWide512},
        {2048, 12288, 1, 16, MatmulRoute::kKsplitWide512},
        {6144, 2048, 1, 4, MatmulRoute::kKsplitWide512},
        {2048, 151936, 1, 64, MatmulRoute::kKsplitWide512},
        // m>1 narrow shapes keep the total-workgroup floor (64 at m=2..7,
        // 128 from m=8), which lowers q vs the built-in 32-block floor.
        {2048, 1024, 2, 4, MatmulRoute::kKsplitWide512},
        {2048, 2048, 2, 8, MatmulRoute::kKsplitWide512},
        {6144, 2048, 2, 8, MatmulRoute::kKsplitWide512},
        {2048, 1024, 4, 8, MatmulRoute::kKsplitWide512},
        {2048, 2048, 4, 16, MatmulRoute::kKsplitWide512},
        {2048, 1024, 8, 8, MatmulRoute::kKsplitWide512},
        {2048, 2048, 8, 16, MatmulRoute::kKsplitWide512},
        {6144, 2048, 8, 16, MatmulRoute::kKsplitWide512},
        // Wide-N shapes keep the built-in 32-block floor.
        {2048, 12288, 2, 32, MatmulRoute::kKsplitWide512},
        {2048, 151936, 2, 256, MatmulRoute::kKsplitWide512},
        {2048, 12288, 8, 32, MatmulRoute::kKsplitWide512},
    };
    for (const F16Row &r : f16_rows) {
        MatmulPlan p = select_matmul(dev, sh(1, r.m, r.k, r.n), fp16_w(), av);
        check_route(p, r.route, __LINE__);
        if (p.ksplit_q != r.q) {
            std::printf("  h20 fp16 K=%d N=%d m=%d: q=%d, want %d\n", r.k, r.n,
                        r.m, p.ksplit_q, r.q);
        }
        CHECK(p.ksplit_q == r.q);
    }

    // int8: N<=4096 at batch*m<=2 uses the non-WIDE 512-lane kernel with the
    // 64-block floor at every m; m>=4 and N>=6144 use the 256-lane WIDE build
    // (q=32 cap on lm_head).
    struct B8Row { int k, n, m, q; MatmulRoute route; } b8_rows[] = {
        {2048, 1024, 1, 4, MatmulRoute::kKsplit512},
        {2048, 2048, 1, 8, MatmulRoute::kKsplit512},
        {6144, 2048, 1, 8, MatmulRoute::kKsplit512},
        {2048, 1024, 2, 4, MatmulRoute::kKsplit512},
        {2048, 2048, 2, 8, MatmulRoute::kKsplit512},
        {6144, 2048, 2, 8, MatmulRoute::kKsplit512},
        {2048, 1024, 4, 4, MatmulRoute::kKsplitW8Wide},
        {2048, 2048, 4, 4, MatmulRoute::kKsplitW8Wide},
        {2048, 12288, 1, 4, MatmulRoute::kKsplitW8Wide},
        {2048, 12288, 2, 4, MatmulRoute::kKsplitW8Wide},
        {2048, 12288, 4, 8, MatmulRoute::kKsplitW8Wide},
        {2048, 12288, 8, 16, MatmulRoute::kKsplitW8Wide},
        {2048, 151936, 1, 16, MatmulRoute::kKsplitW8Wide},
        {2048, 151936, 2, 32, MatmulRoute::kKsplitW8Wide},
        {2048, 151936, 8, 32, MatmulRoute::kKsplitW8Wide},
    };
    for (const B8Row &r : b8_rows) {
        MatmulPlan bp =
            select_matmul(dev, sh(1, r.m, r.k, r.n), weight8(), av);
        check_route(bp, r.route, __LINE__);
        if (bp.ksplit_q != r.q) {
            std::printf("  h20 int8 K=%d N=%d m=%d: q=%d, want %d\n", r.k, r.n,
                        r.m, bp.ksplit_q, r.q);
        }
        CHECK(bp.ksplit_q == r.q);
    }

    // int4: WIDE from N=1024; N<=2048 at batch*m<=4 takes the 512-lane build,
    // everything else the 256-lane build; lm_head keeps the large q=256 at
    // m>=2 (byte_wide_q_max does not leak into the 4-bit search).
    MatmulFeatures w4 = fp16_w();
    w4.weight = WeightKind::kInt4;
    w4.group_size = 64;
    struct W4Row { int k, n, m, q; MatmulRoute route; } w4_rows[] = {
        {2048, 1024, 1, 4, MatmulRoute::kKsplitW4Wide512},
        {2048, 2048, 1, 4, MatmulRoute::kKsplitW4Wide512},
        {6144, 2048, 1, 4, MatmulRoute::kKsplitW4Wide512},
        {2048, 12288, 1, 16, MatmulRoute::kKsplitW4Wide},
        {2048, 151936, 1, 64, MatmulRoute::kKsplitW4Wide},
        {2048, 1024, 2, 4, MatmulRoute::kKsplitW4Wide512},
        {2048, 2048, 2, 8, MatmulRoute::kKsplitW4Wide512},
        {6144, 2048, 2, 8, MatmulRoute::kKsplitW4Wide512},
        {2048, 1024, 4, 8, MatmulRoute::kKsplitW4Wide512},
        {2048, 2048, 4, 16, MatmulRoute::kKsplitW4Wide512},
        {6144, 2048, 4, 16, MatmulRoute::kKsplitW4Wide512},
        {2048, 1024, 8, 8, MatmulRoute::kKsplitW4Wide},
        {2048, 2048, 8, 16, MatmulRoute::kKsplitW4Wide},
        {2048, 12288, 2, 8, MatmulRoute::kKsplitW4Wide},
        {2048, 12288, 4, 16, MatmulRoute::kKsplitW4Wide},
        {2048, 12288, 8, 32, MatmulRoute::kKsplitW4Wide},
        {2048, 151936, 2, 256, MatmulRoute::kKsplitW4Wide},
        {2048, 151936, 4, 256, MatmulRoute::kKsplitW4Wide},
    };
    for (const W4Row &r : w4_rows) {
        MatmulPlan wp = select_matmul(dev, sh(1, r.m, r.k, r.n), w4, av);
        check_route(wp, r.route, __LINE__);
        if (wp.ksplit_q != r.q) {
            std::printf("  h20 int4 K=%d N=%d m=%d: q=%d, want %d\n", r.k, r.n,
                        r.m, wp.ksplit_q, r.q);
        }
        CHECK(wp.ksplit_q == r.q);
    }
    // 4-bit with the 512-lane knob on takes the W4 WIDE 512 route, never the
    // non-WIDE ksplit512 (whose -DKSPLIT512 main returns without writing for
    // uPC.w4 != 0).
    MatmulKnobs k512;
    k512.ksplit512_enabled = true;
    CHECK_ROUTE(select_matmul(dev, sh(1, 1, 2048, 2048), w4, av, k512),
                kKsplitW4Wide512);
    MatmulKnobs wide_off;
    wide_off.ksplit512_enabled = true;
    wide_off.wide_force = -1;
    const MatmulPlan woff =
        select_matmul(dev, sh(1, 1, 2048, 2048), w4, av, wide_off);
    CHECK(woff.route != MatmulRoute::kKsplit512);

    // NV coopmat pipeline present on the H20 driver is NOT auto-selected
    // (bench_route m=2 gate_up 157.9 us vs GEMV 26.2 us; m=16 coopmat 138-1710
    // us vs CUDA 39-1437 us). VKOP_FORCE_COOP still reaches it.
    const DeviceTraits nv = traits_h20_nv();
    const MatmulAvailability cav = coop_modules();
    MatmulPlan cp = select_matmul(nv, sh(1, 32, 2048, 2048), fp16_w(), cav);
    CHECK(cp.route != MatmulRoute::kCoopmat);
    MatmulKnobs force;
    force.force_coop = true;
    cp = select_matmul(nv, sh(1, 32, 2048, 2048), fp16_w(), cav, force);
    CHECK_ROUTE(cp, kCoopmat);

    // CUDA bridge owns m>=9 via cuda_min_rows (the selector still produces
    // the Vulkan fallback there); m=8 stays on the GEMV because the wide
    // CUDA early entry is off.
    CHECK_ROUTE(select_matmul(dev, sh(1, 8, 2048, 2048), fp16_w(), av),
                kKsplitWide512);
    CHECK_ROUTE(select_matmul(dev, sh(1, 9, 2048, 2048), fp16_w(), av),
                kTiledKs);
}

void test_device_profile_csv() {
    // CSV rows are consulted before the built-in table, in file order.
    const char *csv =
        "name,base,driver,vendor_id,coop_i8_min_m,byte_min_m\n"
        "csv-apple,moltenvk-apple,moltenvk,0x7777,99,\n"
        "csv-apple-first,moltenvk-apple,moltenvk,0x7777,11,\n"
        "csv-native,native-discrete,native,0x7777,,5\n";
    DeviceProfileTable table;
    std::string err;
    CHECK(parse_device_profile_csv(csv, &table, &err));
    CHECK(table.rows.size() == 3);
    if (table.rows.size() == 3) {
        CHECK(table.rows[0].profile.name == "csv-apple");
        CHECK(table.rows[0].profile.coop_i8_min_m == 99);
        CHECK(table.rows[0].profile.ksplit_floor == 32); // apple base
        CHECK(table.rows[2].profile.byte_min_m == 5);
        CHECK(table.rows[2].profile.fp16_min_m == 9); // native-discrete base
    }

    DeviceTraits mvk;
    mvk.driver_id = 14; // MoltenVK
    mvk.vendor_id = 0x7777;
    mvk.unified_memory = false;

    set_device_profile_table_override(&table);
    const DeviceProfile &first = device_profile_for(mvk);
    CHECK(first.name == "csv-apple"); // first matching row wins
    CHECK(first.coop_i8_min_m == 99);
    CHECK(first.ksplit_floor == 32); // inherited from base

    DeviceTraits native;
    native.driver_id = 4; // NVIDIA proprietary
    native.vendor_id = 0x7777;
    native.unified_memory = false;
    const DeviceProfile &nat = device_profile_for(native);
    CHECK(nat.name == "csv-native");
    CHECK(nat.byte_min_m == 5);
    CHECK(nat.fp16_min_m == 9);

    // A device no CSV row matches still resolves through the built-in table.
    CHECK(device_profile_for(traits_native_discrete()).name ==
          "native-discrete");

    // Removing the override restores the built-in table.
    set_device_profile_table_override(nullptr);
    CHECK(device_profile_for(mvk).name == "generic");
    CHECK(device_profile_for(traits_native_discrete()).name ==
          "native-discrete");

    // The class column overrides only the log label.
    DeviceProfileTable labelled;
    CHECK(parse_device_profile_csv(
        "name,base,class,driver,vendor_id\n"
        "labelled,generic,moltenvk-amd,native,0x7777\n",
        &labelled, &err));
    CHECK(labelled.rows.size() == 1);
    if (labelled.rows.size() == 1) {
        CHECK(labelled.rows[0].profile.device_class ==
              DeviceClass::kMoltenVkAmd);
    }

    // The L20 tuning columns round-trip through the CSV parser, including the
    // two bools (ksplit512_w8_wide / ksplit512_fp16_wide) and the CUDA row
    // gates.
    DeviceProfileTable tuned;
    CHECK(parse_device_profile_csv(
        "name,base,driver,vendor_id,wide_q_floor,wide_q_min,wide_q_floor_k,"
        "wide_q_floor_n,wide_q_max_mid,wide_q_m_floor_blocks,"
        "wide_q_m_floor_n,w4_wide_q_m_floor_blocks,"
        "w4_wide_q_m_floor_n,byte_wide_q_floor_blocks,byte_wide_q_max,"
        "w4_wide512_max_n,w4_wide512_max_rows,byte_wide_q8_max_n,"
        "byte_ksplit512_max_n,ksplit512_floor,ksplit512_w8_wide,"
        "ksplit512_fp16_wide,ksplit512_floor_m2,coop_fp16_auto,"
        "cuda_min_rows,cuda_min_rows_wide,cuda_wide_n\n"
        "tuned,native-h20,native,0x7777,64,4,8192,0,64,64,2048,384,12288,"
        "384,32,2048,4,16384,"
        "4096,64,0,1,1,0,9,6,4096\n",
        &tuned, &err));
    CHECK(tuned.rows.size() == 1);
    if (tuned.rows.size() == 1) {
        const DeviceProfile &tp = tuned.rows[0].profile;
        CHECK(tp.wide_q_floor == 64);
        CHECK(tp.wide_q_min == 4);
        CHECK(tp.wide_q_floor_k == 8192);
        CHECK(tp.wide_q_floor_n == 0);
        CHECK(tp.wide_q_max_mid == 64);
        CHECK(tp.wide_q_m_floor_blocks == 64);
        CHECK(tp.wide_q_m_floor_n == 2048);
        CHECK(tp.w4_wide_q_m_floor_blocks == 384);
        CHECK(tp.w4_wide_q_m_floor_n == 12288);
        CHECK(tp.byte_wide_q_floor_blocks == 384);
        CHECK(tp.byte_wide_q_max == 32);
        CHECK(tp.w4_wide512_max_n == 2048);
        CHECK(tp.w4_wide512_max_rows == 4);
        CHECK(tp.byte_wide_q8_max_n == 16384);
        CHECK(tp.byte_ksplit512_max_n == 4096);
        CHECK(tp.ksplit512_floor == 64);
        CHECK(!tp.ksplit512_w8_wide);
        CHECK(tp.ksplit512_fp16_wide);
        CHECK(tp.ksplit512_floor_m2);
        CHECK(!tp.coop_fp16_auto);
        CHECK(tp.cuda_min_rows == 9);
        CHECK(tp.cuda_min_rows_wide == 6);
        CHECK(tp.cuda_wide_n == 4096);
    }
    {
        DeviceProfileTable bad_tbl;
        std::string bad_why;
        CHECK(!parse_device_profile_csv(
            "name,base,driver,vendor_id,ksplit512_fp16_wide\n"
            "tuned,native-l20,native,0x7777,yes-please\n",
            &bad_tbl, &bad_why));
        CHECK(!parse_device_profile_csv(
            "name,base,driver,vendor_id,coop_fp16_auto\n"
            "tuned,native-h20,native,0x7777,maybe\n",
            &bad_tbl, &bad_why));
    }

    // Failure modes reject the whole file and leave the output untouched.
    DeviceProfileTable rejected;
    std::string why;
    CHECK(!parse_device_profile_csv("name,driver,vendor_id\nbad,native\n",
                                    &rejected, &why)); // missing column
    CHECK(!why.empty());
    CHECK(rejected.rows.empty());
    CHECK(!parse_device_profile_csv("name,bogus\nx,1\n", &rejected,
                                    &why)); // unknown column
    CHECK(!why.empty());
    CHECK(!parse_device_profile_csv(
        "name,base,driver,vendor_id\nx,no-such-base,native,1\n", &rejected,
        &why)); // unknown base
    CHECK(!parse_device_profile_csv(
        "name,base,driver,vendor_id,class\nx,generic,native,1,nope\n",
        &rejected, &why)); // unknown class
    CHECK(!parse_device_profile_csv(
        "name,base,byte_min_m\nx,generic,not-a-number\n", &rejected, &why));
    CHECK(!parse_device_profile_csv("name,base,byte_min_m\nx,generic,3\n",
                                    &rejected, &why)); // no match conditions
    // A header-only file is a valid empty table.
    CHECK(parse_device_profile_csv("name,driver,vendor_id\n", &rejected, &why));
    CHECK(rejected.rows.empty());
}

// The cm2 int8 prefill route (VKOP_CM2). The two things that make it safe to
// unlock are the DEVICE gate (both cm2 features enabled, not merely advertised)
// and the operand contract, which is identical to tiled_w8a8_dp4a's -- so every
// boundary below is one that, if it slipped, would run the tensor-addressing
// kernel on a shape or a device it cannot serve.
void test_coopmat_i8_cm2_route() {
    DeviceTraits dev = traits_dp4a();
    dev.coopmat2 = true;
    dev.coopmat2_max_workgroup = kCoopmatCm2WorkgroupSize;
    // Match the native-mma16 (Ada) profile row, which is the one carrying the
    // cm2 flags: DriverKind::kOther + discrete + the 16x16x16 fp16 tile.
    dev.coopmat = true;
    dev.coopmat_fp16_16x16x16 = true;
    // The cm2 flexible-dimensions geometry as Ada reports it FOR THIS KERNEL'S
    // WORKGROUP SIZE: wg=256 answers M%32 N%32 with K%32 for SINT8 (K%16 for
    // fp16), max dimension 1024. The selector gates on this, so a DeviceTraits
    // without it selects nothing -- which is the point of pinning it here
    // rather than hiding it behind a device call.
    //
    // Note these are the wg=256 numbers, not the wg=32 ones (M%16 N%16) that
    // the accessors used to return first. A 48-row tile is legal under M%16
    // and illegal under M%32, so the values below are what makes the tile
    // check mean something.
    dev.coopmat2_flex_m = 32;
    dev.coopmat2_flex_n = 32;
    dev.coopmat2_flex_k = 32;
    dev.coopmat2_flex_k_f16 = 16;
    dev.coopmat2_flex_max_dim = 1024;
    // The size these rows were read for. The table is keyed on it (Ada answers
    // wg=32 with M%16 N%16 and wg=256 with M%32 N%32), so a traits object that
    // does not carry a matching size must select nothing.
    dev.coopmat2_flex_wg = kCoopmatCm2WorkgroupSize;
    dev.coopmat2_int8_geometry = true;
    dev.coopmat2_fp16_geometry = true;
    MatmulAvailability av = dp4a_modules();
    av.coopmat2_i8 = true;
    const MatmulShape prefill = sh(1, 256, 2048, 2048);

    MatmulKnobs on;
    on.cm2_enabled = true;
    MatmulKnobs on_dp4a = on;
    on_dp4a.dp4a_enabled = true;

    // This device carries the profile flag, so the route is ON by default --
    // that is the flag's whole purpose (a class that measured it should not
    // need an env var). The kill switch is what turns it back off for an A/B.
    MatmulPlan def = select_matmul(dev, prefill, w8a8(), av, MatmulKnobs());
    CHECK_ROUTE(def, kCoopmatI8Cm2);
    MatmulKnobs km2_off;
    km2_off.cm2_auto_disabled = true;
    MatmulPlan off = select_matmul(dev, prefill, w8a8(), av, km2_off);
    CHECK(off.route != MatmulRoute::kCoopmatI8Cm2);
    // Opted in alongside dp4a: cm2 still wins, and it sits above that row.
    CHECK_ROUTE(select_matmul(dev, prefill, w8a8(), av, on_dp4a),
                kCoopmatI8Cm2);

    // The device gate is BOTH features. A device with tensor addressing but no
    // workgroup scope must not select: the kernel declares gl_ScopeWorkgroup on
    // every matrix, and DeviceTraits::coopmat2 is the AND.
    DeviceTraits no_wg = dev;
    no_wg.coopmat2 = false;
    MatmulPlan p = select_matmul(no_wg, prefill, w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // Odd N: the epilogue packs half2 straight into the output with no pack
    // pass to absorb a straddling row, so this is a correctness boundary, not
    // a preference. n=2047 and n=2049 must both refuse.
    for (int n : {2047, 2049}) {
        p = select_matmul(dev, sh(1, 256, 2048, n), w8a8(), av, on_dp4a);
        CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);
    }
    CHECK_ROUTE(select_matmul(dev, sh(1, 256, 2048, 2048), w8a8(), av,
                              on_dp4a),
                kCoopmatI8Cm2);

    // K % 32: the tensor-layout K walk steps by CK = 32 for int8.
    p = select_matmul(dev, sh(1, 256, 2049, 2048), w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // Decode-shaped rounds belong to the split-K GEMV, same split as dp4a
    // (batch*m > 8). m=8 is the last the GEMV keeps.
    p = select_matmul(dev, sh(1, 8, 2048, 2048), w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // int32 exactness has the same ceiling as dp4a.
    p = select_matmul(dev, sh(1, 256, 131072, 2048), w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // An fp16 activation must never reach it: the kernel reads int8 A.
    p = select_matmul(dev, prefill, weight8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // transB is refused -- the ONNX [N,K] layout has no tensor-layout spelling
    // here yet (see the shader's header).
    p = select_matmul(dev, prefill, w8a8(true), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // ---- the DeviceProfile arms -------------------------------------------
    // A class that has measured the route offers it WITHOUT VKOP_CM2. That is
    // the whole point of the profile flag, and it has to be asserted on both
    // dtypes: the flag is what makes ops/MatMul probe and build the module, so
    // a selector that ignored it would look for a pipeline nobody created (the
    // exact failure the fp16 arm hit before cm2_*_route_offered was shared).
    CHECK(device_profile_for(dev).coop_f16_cm2_auto);
    CHECK(device_profile_for(dev).coop_i8_cm2_auto);
    const MatmulKnobs plain;  // no VKOP_CM2
    CHECK(cm2_f16_route_offered(device_profile_for(dev), plain));
    CHECK(cm2_i8_route_offered(device_profile_for(dev), plain));
    // VKOP_NO_CM2_AUTO is the kill switch an A/B needs on such a class.
    MatmulKnobs killed;
    killed.cm2_auto_disabled = true;
    CHECK(!cm2_f16_route_offered(device_profile_for(dev), killed));
    CHECK(!cm2_i8_route_offered(device_profile_for(dev), killed));
    // And VKOP_CM2 forces it on regardless of the profile.
    MatmulKnobs forced;
    forced.cm2_enabled = true;
    CHECK(cm2_f16_route_offered(device_profile_for(dev), forced));

    // fp16 via the profile alone (no knob): the takeover only fires where the
    // cooperative path would have split K, so a shape with plenty of workgroups
    // keeps plain coopmat.
    MatmulAvailability f16av = coop_modules();
    f16av.coopmat2_f16 = true;
    CHECK_ROUTE(select_matmul(dev, sh(1, 256, 2048, 2048), fp16_w(), f16av,
                              plain),
                kCoopmatF16Cm2);

    // ---- the GEOMETRY gate ------------------------------------------------
    // Everything above ran on a device that lists M%16 N%16 K%32. The checks
    // below are the reason the granularities live in DeviceTraits at all, and
    // they are the difference between this and a comment.
    //
    // Ada's workgroup-scope rows stop at K%32, which is why the kernel's CK is
    // 32. A build with CK=64 measured 3.4% FASTER and numerically correct --
    // undefined behaviour that happened to agree. A device that only lists
    // K%32 must therefore NOT select a kernel specialized to CK=64; here the
    // kernel is CK=32 and the device lists K%64, which is fine, so instead
    // this pins the reverse: a device with NO enumerated geometry must refuse
    // even when every other gate passes.
    DeviceTraits no_geom = dev;
    no_geom.coopmat2_flex_k = 0;
    no_geom.coopmat2_int8_geometry = false;
    p = select_matmul(no_geom, prefill, w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // A granularity the tile cannot satisfy must also refuse: M%32 with the
    // kernel's WG_M = 64 still divides, so use a granularity that does not.
    DeviceTraits bad_m = dev;
    bad_m.coopmat2_flex_m = 48; // 64 % 48 != 0
    p = select_matmul(bad_m, prefill, w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // The dimension ceiling is part of the gate too: a 1024 max with a 64x64
    // tile is fine, but a device claiming a 32 ceiling cannot fit it.
    DeviceTraits small_dim = dev;
    small_dim.coopmat2_flex_max_dim = 32;
    p = select_matmul(small_dim, prefill, w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // And the pure predicate, directly: the shipped tile is legal, a K that is
    // not a multiple of 32 is not, and the dtype flag picks the right row --
    // the fp16 K granularity here is 16, so K=48 passes for fp16 while it
    // fails for SINT8.
    const uint32_t wg = kCoopmatCm2WorkgroupSize;
    CHECK(cooperative_matrix_geometry_ok(dev, 64, 64, 32, true, wg));
    CHECK(!cooperative_matrix_geometry_ok(dev, 64, 64, 48, true, wg));
    CHECK(cooperative_matrix_geometry_ok(dev, 64, 64, 48, false, wg));
    CHECK(!cooperative_matrix_geometry_ok(dev, 64, 64, 48, true, wg));

    // The workgroup-size dimension. Ada's table really is keyed on it -- wg=32
    // lists M%16 N%16, wg=256 lists M%32 N%32 -- so a kernel that runs 256
    // invocations must be checked against the 256 row. Both halves matter:
    // a traits object whose rows were read for another size must refuse, and
    // a geometry that only the narrower row admits must refuse at wg=256.
    DeviceTraits wrong_wg = dev;
    wrong_wg.coopmat2_flex_wg = 128; // rows were read for a different size
    CHECK(!cooperative_matrix_geometry_ok(wrong_wg, 64, 64, 32, true, wg));
    p = select_matmul(wrong_wg, prefill, w8a8(), av, on_dp4a);
    CHECK(p.route != MatmulRoute::kCoopmatI8Cm2);

    // No row was listed for this size at all.
    DeviceTraits unlisted_wg = dev;
    unlisted_wg.coopmat2_flex_wg = 0;
    CHECK(!cooperative_matrix_geometry_ok(unlisted_wg, 64, 64, 32, true, wg));

    // The Ada wg=256 granularities, which are what the shipped kernel must be
    // checked against: M%32 N%32 admits 64x64, rejects a 48-row tile that the
    // wg=32 row (M%16) would have accepted.
    DeviceTraits ada256 = dev;
    ada256.coopmat2_flex_m = 32;
    ada256.coopmat2_flex_n = 32;
    CHECK(cooperative_matrix_geometry_ok(ada256, 64, 64, 32, true, wg));
    CHECK(!cooperative_matrix_geometry_ok(ada256, 48, 64, 32, true, wg));
}

int main() {
    test_profiles();
    test_bf16_wide_routes();
    test_bf16_act_routes();
    test_apple_coop8_gate();
    test_mvk_apple_routes();
    test_decode_shapes_native();
    test_tiled_band_native();
    test_byte_weight_native();
    test_coopmat_gate();
    test_nv_coopmat_routes();
    test_coopmat_shape_holes();
    test_other_routes();
    test_fallthrough_bits();
    test_dp4a_routes();
    test_coopvec_vmm_route();
    test_coopvec_swiglu_route();
    test_coopvec_w8a8_route();
    test_mvk_routes();
    test_mvk_amd_decode();
    test_native_mma16_decode();
    test_l20_routes();
    test_h20_routes();
    test_coop_i8_auto_route();
    test_coop_shared_stride();
    test_coopmat_i8_cm2_route();
    test_device_profile_csv();
    print_native_decode_table();

    if (g_fail != 0) {
        std::printf("\n%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("\nall KernelSelect checks passed\n");
    return 0;
}
