/* Copyright (c) 2026 junka. All Rights Reserved. */
// device-profile: what the MatMul selector sees on THIS device
//
// Migrated to the tools/probes dispatcher (see matmul_ada_probe.cpp for the
// pattern): run_device_profile() keeps the original main() body verbatim --
// own device open, own env-free selection path, no teardown workaround --
// and the file now registers itself with the probes dispatcher.
//
// Prints the DeviceTraits it derives, the DeviceProfile row it lands on, and
// the route it picks for a set of shapes. This is the "is the device profile
// right?" check -- selection is a pure function of (traits, availability,
// shape), so printing all of them makes a wrong row (an iGPU falling into the
// generic or discrete row) visible immediately instead of only as a slow model.
//
//   probes device-profile              # traits + the built-in shape sweep
//   probes device-profile K N m [K N m ...]
//
// Needs Vulkan only. Nothing here builds a pipeline: MatmulAvailability is
// filled the way ops/MatMul fills it for a build that carries every module,
// and `coop_av.coopmat` (the actual built tile) is the one flag that changes
// with the shader archive -- it is reported separately so a selection that
// depends on it is not mistaken for a device-profile problem.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "core/KernelSelect.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"

#include "probe_common.hpp"

namespace vkop {
namespace probes {
namespace device_profile {

int run_device_profile(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto devices = vkop::VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (devices.empty()) {
        printf("no Vulkan device\n");
        return 2;
    }
    auto dev = std::make_shared<vkop::VulkanDevice>(devices[0]);
    printf("device: %s\n", dev->getDeviceName().c_str());

    const vkop::core::DeviceTraits t = vkop::core::device_traits_from(*dev);
    const vkop::core::DeviceProfile &p = vkop::core::device_profile_for(t);
    printf("\n-- traits --\n");
    printf("  vendor 0x%04x device 0x%04x driver 0x%08x sm_count=%u\n",
           t.vendor_id, t.device_id, t.driver_id, t.sm_count);
    printf("  unified_memory=%d coopmat=%d\n", (int)t.unified_memory,
           (int)t.coopmat);
    printf("  coopmat fp16 8x8x16=%d 16x16x16=%d | sint8 8x8x32=%d "
           "16x16x32=%d\n",
           (int)t.coopmat_fp16_8x8x16, (int)t.coopmat_fp16_16x16x16,
           (int)t.coopmat_sint8_8x8x32, (int)t.coopmat_sint8_16x16x32);
    printf("  coopvec=%d (fp16=%d int8=%d) cm2=%d subgroup=%u\n",
           (int)t.cooperative_vector, (int)t.coopvec_fp16, (int)t.coopvec_int8,
           (int)t.coopmat2, t.subgroup_size);
    printf("  float16=%d storage8=%d float8=%d float8_coopmat=%d "
           "dotprod_packed=%d\n",
           (int)t.shader_float16, (int)t.storage_buffer_8bit,
           (int)t.shader_float8, (int)t.shader_float8_coopmat,
           (int)t.integer_dot_product_packed);

    printf("\n-- profile row --\n");
    printf("  %s  (byte_min_m=%d fp16_min_m=%d wide_n=%d ks_target=%d)\n",
           p.name.c_str(), p.byte_min_m, p.fp16_min_m, p.wide_n,
           p.ks_target_blocks);

    // Availability as ops/MatMul fills it on a complete build. Everything is
    // "offered"; the selector's own gates (traits + profile) decide. coop_av is
    // false because no pipeline was built here -- that is the one flag a
    // pipeline-less probe cannot honestly claim, and it only matters for the
    // coopmat arms.
    vkop::core::MatmulAvailability av{};
    av.ksplit512 = true;
    av.w8_wide = true;
    av.w4_wide = true;
    av.w8_wide512 = true;
    av.tile_ks_split = true;
    av.tile_ks_fold = true;
    av.down_act = true;
    const vkop::core::MatmulKnobs kn = vkop::core::matmul_knobs();

    struct Shape {
        const char *what;
        int k, n, m;
        vkop::core::WeightKind w;
    };
    std::vector<Shape> shapes = {
        {"q/k/v/o fp16", 2048, 2048, 1, vkop::core::WeightKind::kFp16},
        {"q/k/v/o int8", 2048, 2048, 1, vkop::core::WeightKind::kInt8},
        {"gate/up fp16", 2048, 6144, 1, vkop::core::WeightKind::kFp16},
        {"down fp16", 6144, 2048, 1, vkop::core::WeightKind::kFp16},
        {"lm_head fp16", 2048, 151936, 1, vkop::core::WeightKind::kFp16},
        {"lm_head int8", 2048, 151936, 1, vkop::core::WeightKind::kInt8},
        {"prefill fp16", 4096, 4096, 256, vkop::core::WeightKind::kFp16},
        {"prefill fp16", 4096, 4096, 1024, vkop::core::WeightKind::kFp16},
        {"prefill int8", 4096, 4096, 256, vkop::core::WeightKind::kInt8},
    };
    // argv[0] is the probe's own name; the K N m triples start at argv[1].
    for (int i = 1; i + 2 < argc; i += 3)
        shapes.push_back({"argv", std::atoi(argv[i]), std::atoi(argv[i + 1]),
                          std::atoi(argv[i + 2]),
                          vkop::core::WeightKind::kFp16});

    printf("\n-- route selection (no pipelines built: coopmat arms absent) --\n");
    printf("  %-15s %6s %7s %5s  %-22s %4s %s\n", "shape", "K", "N", "m",
           "route", "ks", "wide");
    for (const Shape &s : shapes) {
        vkop::core::MatmulShape ms{};
        ms.k = s.k;
        ms.n = s.n;
        ms.m = s.m;
        vkop::core::MatmulFeatures mf{};
        mf.weight = s.w;
        const auto sel = vkop::core::select_matmul(t, ms, mf, av, kn);
        printf("  %-15s %6d %7d %5d  %-22s %4d %d  (%s)\n", s.what, s.k, s.n,
               s.m, sel.tag, sel.ksplit_q, (int)sel.wide,
               sel.route_reason ? sel.route_reason : "");
    }
    return 0;
}

REGISTER_PROBE("device-profile",
               "DeviceTraits / DeviceProfile row / MatMul route selection",
               nullptr, run_device_profile);

} // namespace device_profile
} // namespace probes
} // namespace vkop
