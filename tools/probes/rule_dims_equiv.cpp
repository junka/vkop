// rule-dims-equiv: does the declarative RuleDims table change ANY route?
//
// Migrated to the tools/probes dispatcher (see matmul_ada_probe.cpp for the
// pattern): run_rule_dims_equiv() keeps the original main() body verbatim --
// synthetic traits, no device, no teardown workaround -- and the file now
// registers itself with the probes dispatcher.
//
// Runs the real select_matmul() over a broad shape/feature/availability cross
// with the dims on, then again with VKOP_NO_RULE_DIMS=1 (which makes
// rule_dims_ok() always true), and diffs. Identical output = the dimensions
// only restate what the predicates already enforced; any difference is a row
// whose dims disagree with its predicate, i.e. a policy change.
//
//   probes rule-dims-equiv
//
// Both passes run in ONE process, which is the only way the comparison is
// sound: matmul_knobs() is resolved once, so a second binary invocation with
// the env var set would re-resolve knobs rather than re-read them.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/KernelSelect.hpp"

#include "probe_common.hpp"

namespace vkop {
namespace probes {
namespace rule_dims_equiv {

using namespace vkop::core;

namespace {

DeviceTraits make_traits() {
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

// Everything a real device could have built: the union, so every rule row
// gets a chance to fire and a dims mistake has a route to change.
MatmulAvailability make_availability() {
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
    return av;
}

// One pass over the whole cross; prints the same lines either way so the two
// outputs are diffable line for line.
void sweep(const char *pass) {
    const DeviceTraits t = make_traits();
    const MatmulAvailability av = make_availability();
    const WeightKind weights[] = {WeightKind::kFp16, WeightKind::kInt8,
                                  WeightKind::kInt4, WeightKind::kFp8,
                                  WeightKind::kNvfp4, WeightKind::kBf16};
    const int ms[] = {1, 8, 16, 64, 128, 256, 1024};
    const int ks[] = {64, 256, 1024, 2048};
    const int ns[] = {64, 128, 1024, 2048, 6144};
    const int batches[] = {1, 4};

    std::printf("== %s ==\n", pass);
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
                                    select_matmul(t, s, f, av,
                                                  matmul_knobs());
                                std::printf("%d %d %d %d %d %d %d -> %s\n",
                                            static_cast<int>(w), transB, ai, b,
                                            m, k, n,
                                            matmul_route_tag(plan.route));
                            }
}

} // namespace

int run_rule_dims_equiv(int, char **) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // Pass 1: the table as written. rule_dims_ok() reads VKOP_NO_RULE_DIMS per
    // call, so flipping it between passes is enough -- no re-init needed.
    const char *had = std::getenv("VKOP_NO_RULE_DIMS");
    const std::string saved = had ? had : "";
    unsetenv("VKOP_NO_RULE_DIMS");
    sweep("dims on");

    // Pass 2: the same cross with the declarative constraints bypassed.
    setenv("VKOP_NO_RULE_DIMS", "1", 1);
    sweep("dims bypassed");
    if (had) {
        setenv("VKOP_NO_RULE_DIMS", saved.c_str(), 1);
    } else {
        unsetenv("VKOP_NO_RULE_DIMS");
    }
    std::printf("\ndiff the two passes: identical = the dimensions only restate\n"
                "what the predicates already enforce; any difference is a row\n"
                "whose dims disagree with its predicate (a policy change).\n");
    return 0;
}

REGISTER_PROBE("rule-dims-equiv",
               "RuleDims table vs predicates over a full MatMul cross",
               nullptr, run_rule_dims_equiv);

} // namespace rule_dims_equiv
} // namespace probes
} // namespace vkop
