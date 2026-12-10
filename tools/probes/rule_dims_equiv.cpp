// Exactly one question: does the declarative RuleDims table change ANY route?
//
// Runs the real select_matmul() over a broad shape/feature/availability cross
// with the dims on, then again with VKOP_NO_RULE_DIMS=1 (which makes
// rule_dims_ok() always true), and diffs. Identical output = the dimensions
// only restate what the predicates already enforced; any difference is a row
// whose dims disagree with its predicate, i.e. a policy change.
//
// Usage:  rule_dims_equiv            (both passes in one process)
//   re-run this binary with VKOP_NO_RULE_DIMS=1 and diff the two outputs.
#include <cstdio>
#include <string>
#include <vector>

#include "core/KernelSelect.hpp"

using namespace vkop::core;

static DeviceTraits make_traits() {
    DeviceTraits t{};
    t.vendor_id = 0x10de;
    t.device_id = 0x27b2;
    t.driver_id = 1;
    t.coopmat = true;
    t.coopmat_fp16_16x16x16 = true;
    t.coopmat_sint8_16x16x32 = true;
    t.cooperative_vector = true;
    t.coopvec_fp16 = true;
    t.coopvec_int8 = true;
    t.subgroup_arithmetic = true;
    t.subgroup_size = 32;
    t.shader_float16 = true;
    t.storage_buffer_8bit = true;
    t.integer_dot_product_packed = true;
    t.coopmat2 = true;
    t.coopmat2_max_workgroup = 256;
    t.coopmat2_flex_m = 32;
    t.coopmat2_flex_n = 32;
    t.coopmat2_flex_k = 32;
    t.coopmat2_flex_k_f16 = 16;
    t.coopmat2_flex_max_dim = 1024;
    t.coopmat2_int8_geometry = true;
    t.coopmat2_fp16_geometry = true;
    t.coopmat1_fragments = true;
    return t;
}

int main() {
    const DeviceTraits t = make_traits();

    // Everything a real device could have built: the union, so every rule row
    // gets a chance to fire and a dims mistake has a route to change.
    MatmulAvailability av{};
    av.coopmat = true;
    av.coop_bm = 64;
    av.coop_bn = 64;
    av.coop_self_pack = false;
    av.coopmat_i8 = true;
    av.ksplit512 = true;
    av.w8_wide = true;
    av.w8_wide512 = true;
    av.w4_wide = true;
    av.w8a8_dp4a = true;
    av.w8a8_dp4a_tiled = true;
    av.w8a8_dp4a_tiled2 = true;
    av.w8a8_dp4a_tiled32 = true;
    av.tile_ks_split = true;
    av.tile_ks_fold = true;
    av.down_act = true;
    av.coopvec_vmm = true;
    av.coopvec_swiglu = true;
    av.coopvec_w8a8 = true;
    av.coopmat2_i8 = true;
    av.coopmat2_f16 = true;

    const WeightKind weights[] = {WeightKind::kFp16, WeightKind::kInt8,
                                  WeightKind::kInt4, WeightKind::kFp8,
                                  WeightKind::kNvfp4, WeightKind::kBf16};
    const int ms[] = {1, 8, 16, 64, 128, 256, 1024};
    const int ks[] = {64, 256, 1024, 2048};
    const int ns[] = {64, 128, 1024, 2048, 6144};
    const int batches[] = {1, 4};

    for (WeightKind w : weights)
        for (int transB = 0; transB < 2; ++transB)
            for (int ai = 0; ai < 2; ++ai)
                for (int b : batches)
                    for (int m : ms)
                        for (int k : ks)
                            for (int n : ns) {
                                MatmulFeatures f{};
                                f.fp16 = true;
                                f.transB = transB != 0;
                                f.a_int8 = ai != 0;
                                f.weight = w;
                                MatmulShape s{};
                                s.batch = b;
                                s.m = m;
                                s.k = k;
                                s.n = n;
                                const MatmulPlan plan =
                                    select_matmul(t, s, f, av, MatmulKnobs{});
                                std::printf("%d %d %d %d %d %d %d -> %s\n",
                                            static_cast<int>(w), transB, ai, b,
                                            m, k, n,
                                            matmul_route_tag(plan.route));
                            }
    return 0;
}
