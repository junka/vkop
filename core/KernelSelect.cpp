// Copyright 2025 @junka

#include "core/KernelSelect.hpp"

#include <algorithm>
#include <cstdlib>

#include "core/ProfileFile.hpp"
#include "vulkan/VulkanDevice.hpp"

namespace vkop {
namespace core {
namespace {

// ---------------------------------------------------------------------------
// Device classes
// ---------------------------------------------------------------------------

bool is_moltenvk(const DeviceTraits &t) {
    return t.driver_id == static_cast<uint32_t>(VK_DRIVER_ID_MOLTENVK);
}

// The matcher itself lives outside this anonymous namespace (device_matches is
// declared in the header); the per-device predicates it replaced are gone, and
// each device is now a DeviceMatch row in kBuiltinDeviceRows below.

DeviceProfile make_profile(DeviceClass cls, const char *name, int byte_min_m,
                           int fp16_min_m, int wide_n, int byte_wide_min_m,
                           int fp16_wide_min_m, int ks_target_blocks,
                           int ksplit_floor = 8, int wide_threshold_w4 = 0) {
    DeviceProfile p;
    p.device_class = cls;
    p.name = name;
    p.byte_min_m = byte_min_m;
    p.fp16_min_m = fp16_min_m;
    p.wide_n = wide_n;
    p.byte_wide_min_m = byte_wide_min_m;
    p.fp16_wide_min_m = fp16_wide_min_m;
    p.ks_target_blocks = ks_target_blocks;
    p.ksplit_floor = ksplit_floor;
    p.wide_threshold_w4 = wide_threshold_w4;
    // wide thresholds / cache_resident_bytes keep the shipped defaults from the
    // header. A device that measures differently overrides them here (one more
    // field, one more measurement).
    return p;
}

// One row per device class: a data matcher + the measured policy. Ordered,
// first match wins; the last row's matcher is all-wildcard, i.e. generic.
//
// This used to be kClassRules (one predicate function per device) paired with
// kProfiles (indexed by DeviceClass). Merging them lets a new device be a row
// -- and lets the CSV loader in core/ProfileFile.cpp insert rows in front of
// this table without a second code path.
struct DeviceProfileRow {
    DeviceMatch match;
    DeviceProfile profile;
};

const DeviceProfileRow kBuiltinDeviceRows[] = {
    // kMoltenVkAmd (RX 560X behind MVK): the byte GEMV wins the whole
    // batch*m <= 8 window (m=8 ties the tile, m=8/N=151936 wins 1.8x), so the
    // tile starts at 9. fp16 pays 2x the row bytes and crosses at m=4 (N=6144)
    // / m=6 (N=151936); 16 CUs saturate the tile at ~32 blocks.
    //
    // Decode GEMV launch, from bench_route (2026-11-30, Qwen3-VL-2B shapes,
    // chain-timed, CPU-checked; logs in tools/perf/logs/bench_route/):
    //   - 512-lane byte WIDE: k/v (K=2048 N=1024) 69 -> 59 us, q/o (N=2048)
    //     130 -> 96 us; gate_up (N=12288) unchanged.
    //   - deep K (>= 4096) wants q = 64 on that build: down (K=6144 N=2048)
    //     336 -> 272 us; K=4096 N=4096 382 -> 185 us; K=8192 N=2048 383 ->
    //     306 us. At K <= 2048 the floor's q stays best; at N=1024 q=64
    //     would leave one block and loses.
    //   - q capped at 64: lm_head (K=2048 N=151936) int8 picked q=256
    //     (4.16 ms); 512-lane q=64 is 4.04 ms. int4 lm_head q=256 2.47 ms ->
    //     q=64 2.21 ms.
    //   - 4-bit WIDE from N >= 1024: int4 k/v (N=1024) took the 4-column
    //     matmul16_w4_ksplit at 107 us in the model; WIDE runs it in 61 us.
    // Attention (KV-cache decode, 16 q / 8 kv heads, D=128): the default
    // 512-workgroup split target splits a 4k context 17 ways and 16k 32 ways
    // where 4-8 slices win by 12-19% (1k: 5 -> 4, 4%); 64 workgroups gives 4
    // slices for one query row x 16 heads. The tiled flash kernel beats the
    // row kernel from S = 8 against a 1k history (S=8 1.14 vs 1.36 ms, S=16
    // 1.15 vs 2.27 ms); at S=4 the split route is still faster than flash.
    {{DriverKind::kMoltenVk, 0x1002},
     [] {
         DeviceProfile p = make_profile(DeviceClass::kMoltenVkAmd,
                                        "moltenvk-amd", 9, 4, 65536, 9, 6, 32,
                                        8, 1024);
         p.ksplit512_byte = true;
         p.byte_wide_deep_k = 4096;
         p.byte_wide_deep_q = 64;
         p.quant_wide_q_max = 64;
         p.attn_split_target_wgs = 64;
         p.attn_flash_min_rows = 8;
         return p;
     }()},
    // kMoltenVkIntel (UHD 630 behind MVK): both crossovers land past the
    // split-K window, so the GEMV keeps every row its gate admits. 24 EUs
    // saturate near 32 blocks.
    {{DriverKind::kMoltenVk, 0x8086},
     make_profile(DeviceClass::kMoltenVkIntel, "moltenvk-intel", 9, 9, 0, 2, 3,
                  32)},
    // Alibaba PPU-ZW810E (vendor 0x1ae0, 64 SMs, 16x16x16 + SINT8 16x16x32
    // MMA, KHR cooperative matrix through tools/vulkan-icd-ppu). It has the
    // same tiles as kNativeMma16 (Ada) so it used to fall into that row and
    // inherit Ada's geometry order -- 4x4i first -- which is backwards here:
    // bench_route on an idle PPU (gong, fp16, K=N=4096, spread <=0.3%):
    //   m=1024   8x2   854 us  vs 4x4i 1043 us  (1.22x)
    //   m=2048   8x2  1493 us  vs 4x4i 1819 us  (1.22x)
    //   m=4096   8x2  2786 us  vs 4x4i 3591 us  (1.29x)
    // (all err 3.7e-04). So this row restores the generic 8x2-first order
    // and clears coop_wide_geo. The rest of the policy is unmeasured on this
    // part and stays at the native-mma16 values until a sweep says otherwise.
    {{DriverKind::kOther, 0x1ae0, kAnyId, /*unified_memory=*/0,
      /*coopmat=*/1, /*coopmat_fp16_8x8x16=*/-1,
      /*coopmat_fp16_16x16x16=*/1},
     [] {
         DeviceProfile p = make_profile(DeviceClass::kNativeMma16,
                                        "ppu-mma16", 9, 9, 6144, 9, 7, 128,
                                        32, 512);
         p.attn_split_target_wgs = 256;
         p.attn_flash_min_rows = 3;
         p.attn_gqa_merge = true;
         p.coop_shared_stride_align = 16;
         // cm2 is not available on this part (no tensor addressing); keep the
         // auto flags off so the selector never names a route the op cannot
         // dispatch here.
         p.coop_f16_cm2_auto = false;
         p.coop_i8_cm2_auto = false;
         // 256x128 (8x2) first; 128x256 (4x4i) is slower on every shape above.
         p.coop_big_geo = 1;
         p.coop_wide_geo = 0;
         return p;
     }()},
    // kNativeMma16 (RTX 4000 Ada, 48 SMs, ~350 GB/s sustained, 16x16x16 MMA).
    // Same split-K-GEMV-first decode as native-discrete -- the tile still owns
    // m >= 9 -- but the quantized launch parameters differ, because here the
    // GEMV is block-count limited rather than bandwidth limited: 48 SMs want
    // several blocks each, where the GTX 1070 row saturates at 8 blocks.
    //
    // From bench_route 2026-12-01 (chain-timed, CPU-checked) plus in-model
    // VKOP_SUBMIT_PROF on Qwen3-VL-2B and on H3's int8 text encoder:
    //   - ksplit_floor 32 (was 8) is the int8 fix, and it is the *only* knob
    //     that helps both models. q_byte_wide walks q down until the WIDE launch
    //     clears this floor, so at 8 the small decode projections ran 8-12
    //     blocks on a 48-SM part; at 32 they split K further. The plain byte
    //     GEMV already carries a literal 32-block floor in q_plain, which is
    //     why raising this one closes the gap. K=2048: N=1024 16.4 -> 7.4 us,
    //     N=2048 33.4 -> 16.6, N=4096 51.7 -> 27.9, N=6144 53.8 -> 39.7; K=6144
    //     N=2048 85.8 -> 41.2. In model: 2B int8 decode MatMul 17.2 -> 8.65 ms
    //     (floor 48 measured the same as 32 within noise), and H3's int8 text
    //     encoder 689 -> 623 ms (K 5120-25600, N 1024-25600, m=2).
    //   - wide_threshold_byte stays 896. Raising it to 32768 buys nothing on
    //     top of the floor above (8.50 vs 8.65 ms, inside the noise) and
    //     *costs* 23% on the H3 text encoder (623 -> 769 ms): that graph's
    //     deep-K large-N GEMVs really do want the 16-column WIDE form. A
    //     threshold that is right for a 2B decode model is wrong for a 32B
    //     text tower, so the profile keys on the launch floor, not on N.
    //   - ksplit512_byte stays off: +0.4% in-model. On the block-starved shapes
    //     the 512-lane build keeps one more block per K slice (q=8: gx 32 at
    //     256 lanes, 16 at 512) and wins about 10% at m>1 N=6144/12288, but it
    //     ties lm_head and loses the narrow shapes. Revisit if that band grows.
    //   - wide_threshold_w4 512 (was fp16's 2048): the 4-bit WIDE GEMV is 3.5x
    //     the plain w4 kernel at N=512 (11.5 vs 40.4 us), 3.3x at N=1024
    //     (12.0 vs 39.0) -- the plain w4 splits K over 16 lanes and cannot fill
    //     48 SMs. In-model this is the int4 k/v pair: 1.96 -> 0.51 ms per layer,
    //     decode MatMul 9.74 -> 6.80 ms.
    //   - attention (re-measured on b3 2026-12-17, bench_route on the KV-cache
    //     form, H=16 Hkv=8 D=128, fp16 cache, two interleaved rounds, the
    //     earlier 64/32 numbers predate the split-combine and flash-split
    //     rewrites and no longer hold): split-KV targets 256 workgroups, not
    //     64. At 64 the 16 decode rows are capped at 4 slices and leave the
    //     48 SMs mostly idle; 256 gives 5/9/16/16/16/16 slices at kv
    //     1k/2k/4k/8k/16k/32k and wins 1:2048 123 -> 82 us (-34%), 1:4096
    //     226 -> 131 (-44%), 1:8192 418 -> 209 (-51%), 1:16384 802 -> 382
    //     (-52%), 1:32768 1423 -> 672 (-53%), 1:1024 69 -> 64 (-6%). 512 is
    //     tied at 4k/16k, 5-8% behind 256 at 8k/12k (222 vs 210, 317 vs 293)
    //     and only ~2% ahead on the tiled route at S=128. The same target
    //     unblocks the tiled route's KV split for short chunks: flash_cache
    //     _split_eligible requires base_wgs * 2 < target, so at 64 an S=64 x
    //     16-head grid (32 blocks) stayed single-pass at 531 us where 256
    //     splits it to 154 us (-71%); S=128@4k 1466 -> 774 us (-47%).
    //     flash from 3 query rows instead of 32: with the split rescue below
    //     flash_min_wgs=16 no longer gates S=3..24, and those chunks were
    //     taking the row kernel at 261-553 us (1k) / 1071-2124 us (4k) where
    //     flash runs 82-108 / 245-320 us (-67%..-85%). S=4..24 want flash at
    //     every kv from 512 up (4@512 flash 75 vs split 81; 4@256 split 63 vs
    //     flash 71, the only corner where it loses). S=3: flash for kv >= 768
    //     (3@1k 81 vs split 107, 3@4k 243 vs 323, 3@8k 475 vs 553) and split
    //     below (3@512 68 vs 76, 3@256 51 vs 71); 3 is the aggregate winner.
    //     S=1..2 stays on split_kv (2@4k split 213 vs flash 244, 2@8k 394 vs
    //     471, 2@1k a tie).
    //     GQA head-pair on (attn_gqa_merge): the split decode form read every
    //     K/V row once per q head, so a 16/8-head decode moved 2x the unique
    //     K/V bytes. The pair module folds each K/V word into both q heads'
    //     dots (SCORE_DOT2/ACC_PAIR2), halving the reads. b3 2026-12-17,
    //     interleaved 2 rounds: 1:1024 67 -> 62 -> 48 us, 1:2048 87 -> 64,
    //     1:4096 139 -> 94 -> 81, 1:8192 220 -> 147, 1:16384 370 -> 249 ->
    //     241, 1:32768 440; err unchanged (2e-4..4e-4). The pair form also
    //     drops the duplicate-slice planning that used to dispatch 2x the
    //     workgroups (half of them empty), which is the second number.
    {{DriverKind::kOther, kAnyId, kAnyId, /*unified_memory=*/0,
      /*coopmat=*/1, /*coopmat_fp16_8x8x16=*/-1,
      /*coopmat_fp16_16x16x16=*/1},
     [] {
         DeviceProfile p = make_profile(DeviceClass::kNativeMma16,
                                        "native-mma16", 9, 9, 6144, 9, 7, 128,
                                        32, 512);
         p.attn_split_target_wgs = 256;
         p.attn_flash_min_rows = 3;
         p.attn_gqa_merge = true;
         // Ada's coopMatLoad returns a WRONG matrix, silently, when the int8
         // coop kernels' shared row stride is not a multiple of 16 bytes --
         // pad 4 (36 B) computes err 1.6e+00 against an fp32 reference on b3,
         // pad 16 (48 B) is 2.9e-03. Doing nothing here is what shipped a
         // wrong-answer kernel: the bank-conflict padding was measured on Thor,
         // whose driver accepts 36 B. See DeviceProfile's field comment; the
         // probe skips builds whose stride violates this, and the _p16 builds
         // are the ones that survive.
         p.coop_shared_stride_align = 16;
         // Measured on b3 (the RTX 4000 Ada this class is named for): cm2 beats
         // the split-K cooperative path by 1.2-7.3x on every shape that reaches
         // it, and ties or slightly loses to the non-split path. The takeover
         // is keyed on the engine's own split decision, so this flag only says
         // the class wants it -- see DeviceProfile::coop_f16_cm2_auto.
         p.coop_f16_cm2_auto = true;
         // int8: cm2 beats dp4a by 1.23-1.72x on every shape measured and the
         // shipped tiled fallback by 4.2-4.8x, with no shape band where it
         // loses -- see DeviceProfile::coop_i8_cm2_auto for the table.
         p.coop_i8_cm2_auto = true;
         // And the 16x16x16 geometry order: 8x2 is NOT the best tile here.
         // Measured on b3 at 4096^3 and the 1024-row prefill shapes, that
         // build is 1.34-1.47x behind 128x128 (4x2) and further behind 128x256
         // (4x4i) on every shape tried, including the square one it was tuned
         // on -- its 100-byte spill on 202 vector registers costs more than
         // the halved A traffic buys. See DeviceProfile::coop_big_geo for the
         // table. PPU measured the opposite, which is why this is per class.
         p.coop_big_geo = 0;
         // ... and the widest tile wins even more clearly: 128x256 (4x4i) is a
         // further 1.36-1.55x ahead of 4x2 on every shape measured, and 1.55x
         // ahead of its own contiguous-staging sibling. See
         // DeviceProfile::coop_wide_geo.
         p.coop_wide_geo = 1;
         // CUDA bridge from the tiled band up (m >= 9), plus the dense
         // 16-bit wide-N early entry at m >= 6 (N >= 4096). Measured on b3
         // (Ada, bench_matmul, gpu-med, 2026-12-24; see DeviceProfile for the
         // tables): dense bf16 and the quantized-weight arms win 1.2-8x on
         // cuda_* through M=9..127; dense fp16 wins broadly at K>=1536 and
         // its small-shape losses are gated in try_cuda; the m=6..8 wide-N
         // entry wins 1.02-5.8x across all measured shapes. M<9 stays on the
         // decode GEMV band and M>=128 already took the CUDA bridge.
         p.cuda_min_rows = 9;
         p.cuda_min_rows_wide = 6;
         p.cuda_wide_n = 4096;
         return p;
     }()},
    // kNativeUmSint8Mma (NVIDIA Thor GB10B: native iGPU, 59 GB unified, lists
    // the SINT8 16x16x32 tile and NOT 8x8x32). Starts from the kGeneric numbers
    // because this part has not been swept for the decode GEMV launch yet --
    // only the int8 crossover below is measured.
    //
    // coop_i8_min_m 17: bench_route 2026-12-04 on Qwen3-VL-2B's int8 shapes
    // (chain-timed, CPU-checked, min of 3). Above the MMA's 16-row tile the
    // W8A8 cooperative-matrix route beats the 64x64 tile on every prefill
    // projection: k/v (K=2048 N=1024) 737 vs 1266 us, q/o (N=2048) 1338 vs
    // 2513, gate_up (N=12288) 7994 vs 16006, down (K=6144 N=2048) 4018 vs
    // 7652 -- 1.7-2.0x. Below it the ranking inverts just as sharply, because
    // a decode row reads the weight once either way and the WIDE byte GEMV's
    // launch is better: m=1 is 22/37/133/98 us against coopmat_i8's
    // 139/162/788/473. 17 (not 16) keeps a hypothetical 1x16 batch*m on the
    // GEMV. In model, prefill 311 -> 544 tok/s at 1826 rows, decode unchanged
    // at 23.4 tok/s, tokens identical.
    //   - ksplit512_byte 17: the 512-lane byte WIDE build wins every decode
    //     shape on this part, unlike on Ada (+0.4%) or MoltenVK-AMD (where it
    //     lost narrow shapes). bench_route 2026-12-04, m=1, min of 3:
    //     k/v 21.9 -> 19.4 us, q/o 37.0 -> 30.1, gate_up 132.4 -> 108.3,
    //     down 98.5 -> 74.1 (11-25%). Both columns also agree on q for the
    //     shapes where the build changes the best launching: q/o walks 4 -> 16,
    //     down 4 -> 16. In model: decode MatMul 21.2 -> 19.2 ms per round,
    //     steady-state wall 22.1 -> 20.3 ms/token (an earlier A/B that
    //     averaged over the prefill round and its stragglers read this as a
    //     regression; the per-round series is the trustworthy one).
    //     Prefill is untouched (528 -> 526 tok/s, inside noise): above the
    //     16-row crossover this shape class routes to coopmat_i8 instead.
    {{DriverKind::kOther, kAnyId, kAnyId, /*unified_memory=*/1,
      /*coopmat=*/1, /*fp16_8x8x16=*/-1, /*fp16_16x16x16=*/-1,
      /*sint8_8x8x32=*/-1, /*sint8_16x16x32=*/-1, /*sint8_any=*/1},
     [] {
         DeviceProfile p = make_profile(DeviceClass::kNativeUmSint8Mma,
                                        "native-um-sint8-mma", 2, 3, 0, 2, 3,
                                        128);
         p.coop_i8_min_m = 17;
         p.ksplit512_byte = true;
         // Thor's driver accepts the 36-byte shared rows the pad-4 builds
         // produce, and pad 16 costs it 27% (44.4 vs 32.5 ms at 4096^3,
         // m=2048), so this class clears the requirement and keeps the pad-4
         // builds. Measured correct at pad 4 (err 2.8e-03); see
         // DeviceProfile::coop_shared_stride_align for the Ada counter-example
         // that makes this a per-device number rather than a vendor one.
         p.coop_shared_stride_align = 0;
         // coopvec VMM tile ladder. Measured here (N=K=2048, bench_route
         // --stat min, 2026-12-08): the crossover where the wider vector-MMA
         // starts winning is m=64 for the 64-wide rung and m=128 for the
         // 128-wide one, i.e. the optimum tracks min(m,128) over the swept
         // rows (see DeviceProfile's comment for the per-rung table). Below the
         // m=64 threshold the 32 rung stays, which is also the floor the shape
         // gate admits.
         p.coopvec_mblk_mid_min_m = 64;
         p.coopvec_mblk_wide_min_m = 128;
         // attn_split_target_wgs stays unset (the op default 512). Swept with
         // the fp8 cache on 2026-12-07 (bench_route --kv-kind fp8 --stat min,
         // 4 rounds, repeatable to 0.2%) and the selector's own choice wins at
         // both ends:
         //   dec@4k    4 -> 812 us, 8 -> 658, 16 -> 632, 17 (auto) -> 624
         //   dec@16k   4 -> 3174, 8 -> 2544, 16 -> 2385, 64 (auto) -> 2334
         // i.e. deeper than the workgroup-count target keeps helping here, so
         // there is nothing to retune -- do not "fix" this profile from a
         // sweep whose rows are the selector's own (the `*` line), which is
         // how an earlier version of this comment concluded the opposite.
         // fp16 and NVFP4 remain unswept on this part.
         // attn_gqa_merge stays false. The head-pair form halves a KV slice's
         // reads by holding it in cache between the two q heads, and this part
         // is an iGPU whose L2 cannot (the commit that added it measured the
         // merged form 22% slow to follow the un-merged read on a 2 MB L2).
         // Its module also costs 6 KiB more workgroup storage, charged per
         // workgroup even when the branch is not taken: with the code compiled
         // into the plain split build, 2144-token decode measured 10.11 ms
         // against 8.74 ms for the 8 KiB module (2026-12-07). Keeping the two
         // modules separate is what lets this row say "no" for free.
         return p;
     }()},
    // kMoltenVkApple (M5 Max, 40 cores, ~438 GB/s read, bench_matmul
    // 2026-11-21). The MSL tile's time is flat in m up to 64 (~135 GB/s of
    // fp16 weight read, far below the GEMV's ~435), so the split-K GEMV wins the whole
    // batch*m <= 8 window for both dtypes and every N measured:
    //   fp16 K=4096 N=16384 m=3/4/8: tile 984 us vs GEMV ~570/330/700-830
    //   fp16 K=2048 N=6144  m=3/8:   tile 187 us vs GEMV 81/120
    //   int8 K=2048 N=151936 m=2/8:  tile 4.84 ms vs GEMV 1.30/2.82 (wall)
    // and at m=9 the gate closes onto quad4 / column-parallel (2-4x slower
    // than the tile), so the tile starts at 9 and no wide band is needed.
    // ks_target_blocks keeps the generic 128 (not measured on this part).
    // ksplit_floor 32: at the old floor 8 the byte WIDE GEMV launched 8
    // blocks for every N <= 32768 (int8 K=2048 N=8192 123 us, N=32768 459 us);
    // floor 32 gives 47 / 170 us (2.6-2.7x), 64 ties, >= 128 regresses.
    // 4-bit WIDE from N >= 512 (fp16 keeps 2048): GLM-Edge-1.5B nf4 k/v_proj
    // (K=2048 N=512) on matmul16_w4_ksplit cost 34 us vs 24 us WIDE, and the
    // model's decode went 9.8 -> 8.2 ms/token, tokens identical. The same
    // threshold for fp16 measured 12.6 -> 13.0 ms/token on the fp16 model.
    {{DriverKind::kMoltenVk, 0x106B},
     make_profile(DeviceClass::kMoltenVkApple, "moltenvk-apple", 9, 9, 0, 9, 9,
                  128, 32, 512)},
    // kNativeDiscrete (GTX 1070: 256-bit GDDR5, ~224 GB/s measured read
    // ceiling, no coopmat). The byte GEMV wins the whole split-K window and
    // the tile takes over at 9. fp16 crosses at m=9 for narrow N and at m=7
    // for the wide band (N >= 6144), where the per-row weight re-read is 2x
    // the bytes. ks_target stays at the ARL/Ada 128: this part is bandwidth
    // bound, not block bound, and no measurement has shown a lower saturation
    // point.
    //
    // Attention, bench_route 2026-12-06 (Qwen3-2B, 16/8 heads, D=128):
    //   - split target 64 (not the generic 512): decode@1k/4k/16k picked
    //     5/17/32 slices and measured 68.6/226.4/968.4 us; 4 slices (64 WGS
    //     over the 16 decode rows) measured 62.3/204.6/781.2 us, i.e. 9.1/
    //     9.6/19.3% faster. dec@256 is capped at its 2 KV tiles either way.
    //   - flash from S=16 (not the generic 48): S=16 over a 1k history ran
    //     row 744.8 us vs flash 523.9 us (-29.7%). S=1 has to stay on split
    //     (flash is 7.6x slower on a decode row), and S=64 already took flash.
    // kNativeL20 (NVIDIA L20, AD102-class, 92 SMs, 96 MiB L2, sm_89): native
    // discrete, and the driver reports VK_NV_cooperative_matrix (the legacy NV
    // extension) with fp16 16x16x16 / sint8 16x16x32 tiles, but NOT
    // VK_KHR_cooperative_matrix -- and this driver SEGFAULTs in
    // vkCreateComputePipelines on KHR-compiled coopmat SPIR-V, so coopmat is
    // not usable here and this row MUST come before kNativeMma16 (which keys on
    // coopmat=1) and before the native-discrete wildcard. DeviceTraits::coopmat
    // stays false on this device (device_traits_from keys on the KHR extension),
    // so the selector routes it through the non-coopmat paths: CUDA bridge GEMM
    // and the split-K GEMV / tiled Vulkan cascade.
    //
    // Only the CUDA-bridge split-K wave budget is measured on this part
    // (gemm_f8x8_split_k, slots 184/184/276 for 92 SMs). The rest of the
    // profile starts from the native-discrete row's measured crossovers (the
    // non-coopmat dGPU class) with the SM-count-scale knobs raised for 92 SMs
    // (ks_target_blocks 2xSM = 184, attention split target 256) and the
    // ksplit_floor/wide_threshold_w4 pair borrowed from the native-mma16 row
    // (Ada, 48 SMs, the nearest measured block-count-limited dGPU); those
    // decode rows and attention values are UNMEASURED on L20 until
    // bench_route runs there. cache_resident_bytes is the 96 MiB L2 reported
    // by the device.
    {{DriverKind::kOther, 0x10de, 0x26ba, /*unified_memory=*/0,
      /*coopmat=*/0},
     [] {
         DeviceProfile p = make_profile(DeviceClass::kNativeL20, "native-l20",
                                        9, 9, 6144, 9, 7, 184, 32, 512);
         p.attn_split_target_wgs = 256;
         p.attn_flash_min_rows = 16;
         p.attn_gqa_merge = true;
         p.dp4a_ktile32 = true;
         p.cache_resident_bytes = 96ull << 20;
         // GEMV / CUDA launch (bench_matmul, gpu-med, 2026-12-22): 92 SMs
         // want 64-128 blocks per slice on the WIDE GEMV kernels (see
         // DeviceProfile's wide_q_floor / byte_wide_q8_max_n notes), and the
         // wide-band fp16 tile crossover at m=7 measured 0.16 ms (2048x6144)
         // / 0.31 ms (2048x12288) vs 0.057-0.086 ms on the CUDA bridge and
         // 0.06-0.13 ms on the GEMV -> keep fp16 on the GEMV through m=8.
         p.fp16_wide_min_m = 9;
         p.wide_q_floor = 64;
         p.wide_q_min = 8;
         p.wide_q_floor_k = 4096;
         p.wide_q_floor_n = 16384;
         p.wide_q_max_mid = 16;
         p.byte_wide_q8_max_n = 16384;
         p.byte_ksplit512_max_n = 4096;
         p.ksplit512_byte = true;
         p.ksplit512_w8_wide = false;
         p.ksplit512_floor = 64;
         p.ksplit512_fp16_wide = true;
         // CUDA bridge from the tiled band up (m >= 9), plus the dense
         // fp16/bf16 wide-N entry at m >= 6 (N >= 4096). See DeviceProfile.
         p.cuda_min_rows = 9;
         p.cuda_min_rows_wide = 6;
         p.cuda_wide_n = 4096;
         return p;
     }()},
    // kNativeH20 (NVIDIA H20, 78 SMs, 60 MiB L2, sm_90): native discrete,
    // legacy VK_NV_cooperative_matrix only (no KHR), device 0x2329. The
    // driver builds NV fp16 coopmat pipelines, but on this part the 16x16x16
    // tile is much slower than the split-K GEMV / CUDA bridge; bench_route
    // (2026-12-24) m=2 gate_up 157.9 us / lm_head 1648.6 us vs ksplit_wide512
    // 26.2 / 241.8 us, and m=16 k/v 137.9 / gate_up 163.4 / down 418.5 /
    // lm_head 1710 us vs CUDA bridge 39.2 / 137.9 / 93.8 / 1436 us.  So this
    // row turns the automatic fp16 coopmat path off (coop_fp16_auto=false,
    // opt-in via VKOP_FORCE_COOP) and starts the CUDA bridge at m=9.
    //
    // Decode GEMV launch (bench_route, GPU-med, 2026-12-24):
    //   fp16 m=1: k/v N=1024 best q=4 8.6 us (wide512), q/o N=2048 q=4 9.6,
    //     gate_up N=12288 q=16 20.9, down K=6144 N=2048 q=4 15.4, lm_head
    //     q=64 175.6.  q/o q=8 was 10.1, q=16 12.7; q=4 needs the 64-block
    //     floor with min q 4.  The m=1 floor is wide_q_floor=64, max 64,
    //     floor_k 8192 (covers down K=6144) and no N limit (so lm_head gets
    //     q=64); wide_q_min=4 keeps the 512-lane kernel at q=4 on N=1024-2048.
    //   int8 m=1-8: 512-lane non-WIDE wins N<=4096 at batch*m<=2 (k/v
    //     8.2/9.8 us, q/o 10.6/13.0, down 20.2/25.4); 256-lane WIDE wins
    //     gate_up (q=8 28.3/37.5/56.1/102.6 vs 101.6 auto) and lm_head
    //     (q=32 167.1/318.5/617/1183.8 vs q=256 393.6).
    //   int4: wide_threshold_w4=512 so N=1024 takes the 4-bit WIDE GEMV
    //     (k/v 9.0 vs plain ksplit 25.3, -64%); the shared wide q search
    //     gives q=4/4/16/4/64 (k/v/q-o/gate_up/down/lm_head) at m=1.
    // CUDA bridge: m>=9 uses cuda_f16_sk / cuda_s8_sk / cuda_int4_sk
    // (m=9/16 fp16 39/39/138/94/1437 us, int8 49/50/159/112/1616, int4
    // 49/50/170/118/1738); at m=8 the GEMV still beats it on every shape,
    // so the dense wide-N early entry stays off.
    {{DriverKind::kOther, 0x10de, 0x2329, /*unified_memory=*/0,
      /*coopmat=*/0},
     [] {
         DeviceProfile p = make_profile(DeviceClass::kNativeH20, "native-h20",
                                        9, 9, 6144, 9, 9, 156, 64, 512);
         p.attn_split_target_wgs = 64;
         p.attn_flash_min_rows = 16;
         p.attn_gqa_merge = true;
         p.dp4a_ktile32 = true;
         p.cache_resident_bytes = 60ull << 20;
         p.wide_threshold_fp16 = 1024;
         p.wide_q_floor = 64;
         p.wide_q_min = 4;
         p.wide_q_floor_k = 8192;
         p.wide_q_floor_n = 0;
         p.wide_q_max_mid = 64;
         p.wide_q_m_floor_blocks = 64;
         p.wide_q_m_floor_n = 2048;
         p.w4_wide_q_m_floor_blocks = 384;
         p.w4_wide_q_m_floor_n = 12288;
         p.byte_wide_q_floor_blocks = 384;
         p.byte_wide_q_max = 32;
         p.byte_ksplit512_max_n = 4096;
         p.ksplit512_byte = true;
         p.ksplit512_w8_wide = false;
         p.ksplit512_floor = 64;
         p.ksplit512_floor_m2 = true;
         p.ksplit512_fp16_wide = true;
         p.w4_wide512_max_n = 2048;
         p.w4_wide512_max_rows = 4;
         p.coop_fp16_auto = false;
         p.cuda_min_rows = 9;
         return p;
     }()},
    // Qualcomm Adreno -- the Android class. Keyed on the vendor rather than on
    // unified_memory: checkDeviceUnifiedMemoryAccess() calls a device UMA only
    // when it exposes a single heap, and Adreno reports more than one, so the
    // UMA flag is false here and a unified-memory row never matches.
    // Every number is the generic row's except the 4-bit WIDE floor, which is
    // measured: below wide_threshold_w4 the 4-bit GEMV is matmul16_w4_ksplit,
    // splitting K by whole scale groups over only 16 lanes. On a Redmi K40
    // (Adreno 650) that kernel runs an int4 N=1024 K=2048 m=1 GEMM at 74 ms
    // for a 1 MB weight (14 MB/s) where matmul16_w4_ksplit_wide takes a few
    // ms, and 4.08 s of a 4.36 s Qwen3-VL decode token sat in the 56
    // k_proj/v_proj levels that the fp16 default (2048) left below the line.
    // The same conclusion is what puts 512 on the native-h20 row.
    //
    // The floor is 8 -- i.e. the WIDE route is taken for every 4-bit shape the
    // predicate allows (n%8==0, k%group==0). The non-WIDE matmul16_w4_ksplit
    // never wins: it stays at ~14 MB/s all the way down, while the wide build
    // is 0.09-0.57 ms across N=8..896 (nf4 K=2048 M=1: N=8 0.088, N=128 0.122,
    // N=256 0.222, N=512 0.343, N=896 0.573, N=1792 1.13 ms; the non-wide
    // fallback at N=128..896 is 26-85 ms, ~100-300x slower, and N=896 M=3
    // 261 ms -> 1.59 ms). The earlier 1024 and 512 floors left the 512..1024
    // band (GLM-Edge k/v N=512) and everything below it on that path for
    // nothing. The predicate still requires n%8==0 and k%group==0, so a shape
    // with N not a multiple of 8 still falls back -- that is the kernel's
    // limit, not the floor's.
    {{DriverKind::kOther, 0x5143},
     make_profile(DeviceClass::kNativeAdreno, "native-adreno", 2, 3, 0, 2, 3, 128,
                  8, 8)},
    {{DriverKind::kOther, kAnyId, kAnyId, /*unified_memory=*/0},
     [] {
         DeviceProfile p = make_profile(DeviceClass::kNativeDiscrete,
                                        "native-discrete", 9, 9, 6144, 9, 7,
                                        128);
         p.attn_split_target_wgs = 64;
         p.attn_flash_min_rows = 16;
         // GQA head-pair (buffer_attention_split_fp16_sg_gqa): the register
         // form folds each loaded K/V word into BOTH q heads' dots/accumulators
         // (SCORE_DOT2 / ACC_PAIR2), so it halves the slice's reads without
         // relying on L2 to retain it between passes -- which is why this part
         // wins despite the 2 MB L2 (the removed outer-loop form, which did
         // rely on that, was the 22% loser). bench_route 2026-12-07, Qwen3-2B,
         // auto route: dec@1k 59.0 -> 50.6, dec@4k 192.5 -> 138.6, dec@16k
         // 749.4 -> 462.5 us (1.62x), err unchanged (3.5e-04).
         p.attn_gqa_merge = true;
         // The 64-row DP4A tile's 32-k stage is worth half the barriers here:
         // shared is not this part's occupancy limit. See DeviceProfile.
         p.dp4a_ktile32 = true;
         return p;
     }()},
    // kGeneric: native iGPU / unknown. ARL 8x8x16 and RTX 4000 Ada defaults.
    {{}, make_profile(DeviceClass::kGeneric, "generic", 2, 3, 0, 2, 3, 128)},
};

// ---------------------------------------------------------------------------
// MatMul rules
// ---------------------------------------------------------------------------

inline int up_div(int a, int b) { return (a + b - 1) / b; }

struct Ctx {
    const DeviceTraits *dev;
    const DeviceProfile *prof;
    const MatmulShape *s;
    const MatmulFeatures *f;
    const MatmulAvailability *av;
    const MatmulKnobs *kn;

    bool weight_byte = false;
    bool weight_4bit = false;
    // True when this node is on the DP4A-form fp8a8 contract (fp8 A + fp8 B).
    // Only coopmat_fp8_applies reads it; the other byte rows require a float A
    // and so are false on this node by construction (see a_int8 for the
    // sibling argument).
    bool a_fp8 = false;
    bool fused = false;
    bool tiled = false;
    bool tile128 = false;
    bool ksplit_ok = false;
    // True when the winning shape is a transB=1 byte or fp16 weight admitted
    // by the split-K GEMV's [batch, N, K] form. The WIDE variants keep their
    // [K, N]-only assumption, so w8_wide_ok and fp16_wide_ok exclude this.
    bool ksplit_transb = false;
    bool w8_quad = false;
    bool w4_quad = false;
    bool l2_resident = false;
    bool wide_disabled = false;
    bool wide_forced = false;
    bool ks512 = false;
    bool ks512_w8_wide = false;
    bool ks512_fp16_wide = false;
    // True when a 4-bit weight should take the 512-lane WIDE build (narrow
    // band profile gate or the VKOP_KSPLIT512 knob).
    bool ks512_w4_wide = false;
    int tiled_min_m = 0;
    int ks_n = 0;
    // Profile value unless a knob overrides it; resolved once in make_ctx so
    // the predicates never reach back into the knobs.
    int wide_thr_fp16 = 0;
    int wide_thr_byte = 0;
    int wide_thr_w4 = 0;
    int ksplit_floor = 0;
    // Configured by the winning row:
    int q = 16;
    bool wide = false;
};

int ks_target_blocks(const Ctx &c) {
    if (c.kn->ks_target_pin > 0) {
        return c.kn->ks_target_pin;
    }
    return c.prof->ks_target_blocks;
}

// MatMul::ks_target_n(): the tile-split-K depth that lifts `blocks` workgroups
// to the device's saturation target, rounded down to a power of two (the shader
// keeps slice widths a whole number of TILE_K where it can).
int ks_depth_for(const Ctx &c, long blocks) {
    if (c.kn->ks_n_pin > 0) {
        return c.kn->ks_n_pin;
    }
    const int target = ks_target_blocks(c);
    if (blocks >= target) {
        return 1;
    }
    long want = (target + blocks - 1) / blocks;
    long p = 1;
    while (p * 2 <= want) {
        p *= 2;
    }
    return p < 2 ? 2 : static_cast<int>(p);
}

Ctx make_ctx(const DeviceTraits &dev, const DeviceProfile &prof,
             const MatmulShape &s, const MatmulFeatures &f,
             const MatmulAvailability &av, const MatmulKnobs &kn) {
    Ctx c{};
    c.dev = &dev;
    c.prof = &prof;
    c.s = &s;
    c.f = &f;
    c.av = &av;
    c.kn = &kn;

    c.weight_byte = f.weight == WeightKind::kInt8 || f.weight == WeightKind::kFp8;
    // An fp8 activation is only meaningful with an fp8 weight, and only the fp8
    // cooperative-matrix row consumes it. Kept as a Ctx fact so rule_dims and
    // the predicate read one value.
    c.a_fp8 = f.a_fp8 && f.weight == WeightKind::kFp8;
    c.weight_4bit = f.weight == WeightKind::kInt4 || f.weight == WeightKind::kNvfp4;
    c.fused = f.fp16 && ((s.n & 1) == 0);

    const long long b_row_bytes =
        static_cast<long long>(s.n) * (c.weight_byte ? 1 : 2);
    const bool b_stride_pow2_big =
        b_row_bytes >= 65536 && (b_row_bytes & (b_row_bytes - 1)) == 0;
    const bool wide_band = prof.wide_n > 0 && s.n >= prof.wide_n;
    const int dtype_min_m =
        c.weight_byte
            ? (wide_band ? prof.byte_wide_min_m : prof.byte_min_m)
            : (wide_band ? prof.fp16_wide_min_m : prof.fp16_min_m);
    c.l2_resident =
        static_cast<long long>(s.k) * b_row_bytes <=
        static_cast<long long>(prof.cache_resident_bytes);

    const bool coop16 = av.coop_bm >= 32;
    c.tiled_min_m = b_stride_pow2_big
                        ? 12
                        : (c.weight_byte
                               ? dtype_min_m
                               : ((coop16 && c.l2_resident) ? 12 : dtype_min_m));

    // 4-bit weights join the tile through tile_load_b_w4, which folds the
    // group scale into the staged value. Its only alternatives above the
    // split-K GEMV's batch*m <= 8 are the column-parallel w4 kernel (one
    // decode per output row, K walked serially per thread: 2.7 s for an
    // 800-token Qwen3-VL-2B prefill against int8's 0.41 s), so the tile takes
    // every shape the GEMV does not, with no row floor beyond that.
    //
    // This once excluded the SwiGLU gate/up fold, because the tiled route
    // reported a handful of elements 13-56% off the split-K GEMV there (M=33
    // K=128 N=64 one element, M=33 K=512 three) while being exact on the same
    // weights without the fold. The cause was the loader's staging width, not
    // the route or the fold: it packed `code * group_scale` into half2, and
    // that product is not representable in fp16, so every staged weight lost
    // ~5e-4 relative. On a plain product the test's absolute floor absorbed
    // it; under silu a near-zero gate is multiplied by silu's slope and the
    // relative error blows up on exactly the few elements seen. Snapping the
    // group scale to a power of two -- making `code * 2^n` exact in fp16 --
    // made the error disappear, which is what pinned it to rounding rather
    // than to a decode or layout defect. tile_load_b_w4 now stages fp32 (see
    // tile_fma_n_w4); MatMulTest.MatMulW4SwigluGateUp covers all three nibble
    // formats across both routes.
    if (c.weight_4bit) {
        c.tiled_min_m = 1;
    }
    const bool w4_tile_ok =
        !c.weight_4bit ||
        (!f.transB && (s.n % 8 == 0) && f.group_size > 0 &&
         (s.k % f.group_size) == 0 &&
         static_cast<long long>(s.batch) * s.m > 8);
    const bool tiled_ok_n = (s.n % 64 == 0) || (s.n % 8 == 0);
    // A bf16 weight with elements past fp16's range: every tile route (the
    // SIMT tile, tile-split-K and the Apple coop8 GEMM, which the op reaches
    // through kTiled) converts B to half while staging and would clamp them to
    // +-65504. Keeping c.tiled off drops the shape onto the split-K GEMV
    // (batch*m <= 8) or the column-parallel fused/reduce kernels, which read
    // bf16 straight to fp32. ks_n and tile128 both hang off c.tiled.
    // Under a bf16 activation the _bf16 module's tiles decode B as bf16 (no
    // half stage) and coop8 scales it, so only an fp16-activation tile clamps.
    const bool bf16_wide =
        f.weight == WeightKind::kBf16 && f.bf16_wide && !f.act_bf16;
    c.tiled = c.fused && !kn.tile_disabled && w4_tile_ok && !bf16_wide &&
              (s.k % 16 == 0) && (s.m >= c.tiled_min_m) && !f.epi_bias &&
              tiled_ok_n &&
              (!c.weight_byte ||
               (!f.transB && (s.n % 4 == 0)) ||
               (f.transB && (s.k % 4 == 0)));
    // The 128x128 / 8x8-per-thread tile (MatMul's uPC.tile == 2) is worth about
    // 1.7x over the 64x64 tile once a block is not mostly padding. MatMul
    // enables it under these same conditions; mirror them here so the coopmat
    // gate can step aside for it (see coopmat_gate). The row floor falls as N
    // grows, because a 128-wide block only pays off once there are enough
    // columns to spread the fixed 64-row staging over. Measured on b3 / RTX
    // 4000 Ada (K=2048, min of 3, 20 reps), first m where the 128 tile beat
    // coopmat: N<=1536 never (out to m=320), N=2048 at m~256, N=3072 at
    // m~192, N>=4096 at m~128.
    const int t128_min_m = (s.n >= 4096)   ? 128
                           : (s.n >= 3072) ? 192
                           : (s.n >= 2048) ? 256
                                           : 1 << 30; // N<=1536: never
    c.tile128 = c.tiled && c.fused && !c.weight_byte &&
                !f.epi_bias && (s.n % 8 == 0) && (s.k % 16 == 0) &&
                !c.weight_4bit && (s.m >= t128_min_m) && (s.n >= 128);

    // The tile-split-K pair (TILED_KS_SPLIT/FOLD) has no quantized-B loader.
    if (c.tiled && !c.weight_byte && !c.weight_4bit && s.k >= 256) {
        const long blocks = static_cast<long>(s.batch) * up_div(s.n, 64) *
                            up_div(s.m, 64);
        const int want = ks_depth_for(c, blocks);
        if (want > 1) {
            int n_split = std::min<int>(want, s.k / 16);
            // Every slice must be a whole number of TILE_K (16) columns: the
            // deposit walks its range as `(kstop - k0) / 16` tiles and drops
            // the remainder, so a cut that is not a multiple of 16 silently
            // loses K. At K=5632 that is ks_n=64 (88 columns per slice) and
            // 128 (44), which measured 30-40% short in
            // MatMulSplitKGemvTransB; ks_n<=32 tiles exactly and passes.
            while (n_split > 1 && (s.k % (n_split * 16)) != 0) n_split >>= 1;
            c.ks_n = n_split;
        }
    }

    // Split-K GEMV admits transB=1 only for a BYTE weight with K % 4 == 0:
    // matmul16_w8_ksplit has an explicit [batch, N, K] form, and that is the
    // layout every ONNX-exported weight arrives in (the exporter keeps the
    // checkpoint's [OC, K] and sets transB=1 instead of materializing a
    // transpose). Without this the byte GEMV fell through to fused_fp16's
    // matmul16_w8_even_n, whose y grid is UP_DIV(batch*m, 16) -- 16 of 256
    // lanes busy at decode, i.e. 6.25% occupancy, which is where the 27B's
    // ~20 GB/s and 15x gap to the DRAM floor came from.
    //
    // The plain fp16 GEMV (matmul16_ksplit) has the same [N, K] form
    // (matmul16_ksplit_transb), which every --hf-checkpoint graph needs: it
    // keeps the checkpoint's [out, in] rows in place. K even is already
    // required below. The WIDE fp16 / byte kernels and the 4-bit ones still
    // have only the [K, N] form and stay gated on !transB (fp16_wide_ok and
    // w8_wide_ok test ksplit_transb).
    const bool transb_byte_ok =
        f.transB && c.weight_byte && (s.k % 4 == 0);
    // Not the attention QK^T forms (epi_bias / attn_softmax): the split-K
    // fold (ks_store_flat_at) applies neither epilogue, and those transB
    // shapes keep the column kernels that do.
    const bool transb_fp16_ok =
        f.transB && !c.weight_byte && !c.weight_4bit && !f.down_act &&
        !f.epi_bias && !f.attn_softmax;
    const bool ksplit = c.fused &&
                        (!f.transB || transb_byte_ok || transb_fp16_ok) &&
                        (s.n % 4 == 0) && ((s.k % 2) == 0) &&
                        (s.batch * s.m <= 8) && (s.k >= 256);
    c.ksplit_ok = ksplit && !c.tiled;
    c.ksplit_transb = c.ksplit_ok && f.transB;

    c.w8_quad = c.fused && c.weight_byte && !f.transB && (s.n % 4 == 0);
    c.w4_quad = c.fused && c.weight_4bit;

    c.wide_disabled = kn.wide_force < 0;
    c.wide_forced = kn.wide_force > 0;
    // Diagnostic override for A/B runs: VKOP_WIDE_FORCE=1 forces the WIDE
    // route on every shape the predicate allows (-1 forces it off). It exists
    // because the profile's narrow band (byte_ksplit512_max_n) plus the
    // N threshold can leave a whole class of shapes on the non-WIDE kernel
    // with no way to measure what the WIDE one would have cost.
    if (const char *wf = std::getenv("VKOP_WIDE_FORCE")) {
        c.wide_forced = wf[0] == '1';
        c.wide_disabled = wf[0] == '-';
    }
    c.wide_thr_fp16 = kn.wide_threshold_fp16 > 0 ? kn.wide_threshold_fp16
                                                 : prof.wide_threshold_fp16;
    c.wide_thr_byte = kn.wide_threshold_byte > 0 ? kn.wide_threshold_byte
                                                 : prof.wide_threshold_byte;
    c.wide_thr_w4 = kn.wide_threshold_w4 > 0     ? kn.wide_threshold_w4
                    : prof.wide_threshold_w4 > 0 ? prof.wide_threshold_w4
                                                 : c.wide_thr_fp16;
    c.ksplit_floor = kn.ksplit_floor > 0 ? kn.ksplit_floor : prof.ksplit_floor;
    // ks512 covers 4-bit as well: the -DW8_WIDE module's main() already
    // branches to matmul16_w4_ksplit_wide, and the -DKSPLIT512 build of it
    // carries the same branch, so the 512-lane int4 kernel is the same archive
    // entry the int8 WIDE route resolves. Only the fp16 WIDE *predicate*
    // (fp16_wide_ok) excludes 4-bit -- that one must keep excluding it, since
    // its kernel reads B with unpackHalf2x16.
    c.ks512 = !kn.ksplit512_disabled &&
              (kn.ksplit512_enabled || (prof.ksplit512_byte && c.weight_byte));
    c.ks512_w8_wide = c.ks512 &&
                      (kn.ksplit512_enabled || prof.ksplit512_w8_wide);
    c.ks512_fp16_wide =
        !kn.ksplit512_disabled && !c.weight_byte && !c.weight_4bit &&
        (kn.ksplit512_enabled || prof.ksplit512_fp16_wide);
    // 4-bit may also use the 512-lane WIDE build, but only on the narrow
    // band the profile measured (DeviceProfile::w4_wide512_max_n/-rows) or
    // under the explicit VKOP_KSPLIT512 knob.
    c.ks512_w4_wide =
        !kn.ksplit512_disabled && c.weight_4bit &&
        (kn.ksplit512_enabled ||
         (prof.w4_wide512_max_n > 0 && s.n <= prof.w4_wide512_max_n &&
          s.batch * s.m <= prof.w4_wide512_max_rows));
    return c;
}

using Pred = bool (*)(const Ctx &);
using Configure = void (*)(Ctx &);

// Declarative constraints a rule row can carry, so a predicate does not have
// to spell the same handful of shape/dtype tests out as an && chain.
//
// WHY THIS EXISTS: every route used to be one hand-written `*_applies` with
// its own && chain over the same dimensions. Fifteen of them meant fifteen
// copies of "fp16? transB? which weight kind? which Ctx flag?", each free to
// drift -- and they did: `coopmat_applies` silently forgot transB (which the
// transB parity bug then hid), the bf16 whitelist and the route-equality test
// disagreed for months, and an int8 route keyed on the wrong switch became
// unreachable. A row that states its dimensions in one place cannot drift
// against a sibling row that states them in the same place.
//
// These are HARD constraints checked before `applies`, so `applies` stays the
// only place with real logic (measured crossovers, device gates, module
// availability) and the dimensions are visible in the table.
//
// Sentinels follow DeviceMatch's convention: -1 means "either" for the tri-state
// bools, and a WeightKind of kAnyWeight means "any weight kind".
struct RuleDims {
    // tri-state: 0 = require false, 1 = require true, -1 = don't care.
    int8_t transB = -1;
    int8_t fused = -1;      // c.fused: fp16 activation, even N
    int8_t tiled = -1;      // c.tiled
    int8_t ksplit_ok = -1;  // c.ksplit_ok
    int8_t weight_byte = -1;
    int8_t weight_4bit = -1;
    int8_t l2_resident = -1;
    // Minimum batch*m; 0 = no floor. The decode/crossover split, which several
    // predicates currently repeat as `s.batch * s.m <= 8` (max) or `> 8` (min).
    int min_batch_m = 0;
    int max_batch_m = 0;  // 0 = no ceiling
};

struct MatmulRule {
    MatmulRoute route;
    const char *tag;
    RuleDims dims;
    Pred applies;
    Configure configure;
};

// Checks the declarative part. Returns false the moment a required dimension
// disagrees, so `applies` never runs for a row that cannot match.
bool rule_dims_ok(const RuleDims &d, const Ctx &c) {
    // VKOP_NO_RULE_DIMS=1 bypasses the declarative constraints. It exists for
    // exactly one purpose: an A/B that proves the table is behaviour-preserving
    // (the route must be identical with the dims on and off). It is NOT a
    // tuning knob and must not be shipped as one -- with the dims off a row can
    // match on a shape its predicate was written to exclude.
    static const bool off = [] {
        const char *e = std::getenv("VKOP_NO_RULE_DIMS");
        return e != nullptr && e[0] == '1';
    }();
    if (off) return true;
    const auto want = [](int8_t v, bool have) {
        return v < 0 || (v != 0) == have;
    };
    if (!want(d.transB, c.f->transB)) return false;
    if (!want(d.fused, c.fused)) return false;
    if (!want(d.tiled, c.tiled)) return false;
    if (!want(d.ksplit_ok, c.ksplit_ok)) return false;
    if (!want(d.weight_byte, c.weight_byte)) return false;
    if (!want(d.weight_4bit, c.weight_4bit)) return false;
    if (!want(d.l2_resident, c.l2_resident)) return false;
    if (d.min_batch_m > 0 || d.max_batch_m > 0) {
        const long long bm =
            static_cast<long long>(c.s->batch) * c.s->m;
        if (d.min_batch_m > 0 && bm < d.min_batch_m) return false;
        if (d.max_batch_m > 0 && bm > d.max_batch_m) return false;
    }
    return true;
}


bool attn_softmax_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    // B is the K cache (an activation): fp16, or bf16 beside a bf16 Q.
    const bool b16 = f.weight == WeightKind::kFp16 ||
                     (f.act_bf16 && f.weight == WeightKind::kBf16);
    return f.attn_softmax && f.fp16 && ((s.n & 1) == 0) && b16 && s.n > 0 &&
           s.n <= 16384 && s.k <= 1024;
}

bool coopvec_vmm_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    // The module must have built and the device must have the fp16 coopvec
    // combo (the op folds both into av->coopvec_vmm). This is the whole
    // "device capability" half of the auto-selection; VKOP_NO_COOPVEC is the
    // only way out.
    if (c.kn->coopvec_disabled || !c.av->coopvec_vmm) {
        return false;
    }
    // fp16 weight only. A byte/fp8/4-bit weight has no coopvec path here.
    if (f.weight != WeightKind::kFp16 || !f.fp16) {
        return false;
    }
    // transB == 1 is required: the route reads W as [N, K] row-major, which is
    // the transB=1 layout. The transB=0 [K, N] form would need
    // coopVecMatMulNV(transpose=true), measured wrong on Thor.
    if (!f.transB) {
        return false;
    }
    // batch == 1: the kernel dispatches ONE z layer and reads B as a single
    // matrix, so a batched A would compute only slice 0 and silently ignore
    // the rest. (The op's dispatch arm used to assert this was already
    // guaranteed, but nothing enforced it -- a batched shape reached the route
    // and ran the single-slice kernel.)
    if (s.batch != 1) {
        return false;
    }
    // No epilogue carries over: the kernel computes the plain product only.
    if (f.down_act || f.epi_bias || f.attn_softmax || f.swiglu || f.a_int8 ||
        f.act_bf16 || f.bf16_wide) {
        return false;
    }
    // Shape gates the kernel geometry needs, all hard requirements:
    //   m % 32 == 0      the workgroup is 32 lanes and coopVecMatMulNV is
    //                    collective; a partial workgroup (m=16) put lanes on
    //                    either side of it and returned garbage (measured: m=16
    //                    wrong output / DEVICE_LOST under the sweep)
    //   n % M_BLK == 0   the band is M_BLK rows, for at least one rung
    //   k % K_BLK == 0   K is walked in K_BLK steps
    //   k >= 2*K_BLK     one accumulating step past the seeding step
    if (s.m < kCoopvecLXSize || s.m > 16384) {
        return false;
    }
    if ((s.m % kCoopvecLXSize) != 0) {
        return false;
    }
    // The n gate is per-rung: coopvec_mblk_rung() widens n's divisor from the
    // base 32 to Mid/Wide where the device profile's thresholds allow, so a
    // shape whose n is a multiple of 32 but not of 128 is still admitted -- as
    // long as SOME rung divides n, the ladder lands on a legal M_BLK (the base
    // divides whatever the wider rungs do). n % kCoopvecMBlk != 0 means no rung
    // fits and the shape falls back to the engine's own route.
    if (coopvec_mblk_rung(s.n, s.m, c.prof->coopvec_mblk_mid_min_m,
                          c.prof->coopvec_mblk_wide_min_m) <= 0) {
        return false;
    }
    if ((s.k % kCoopvecKBlk) != 0 || s.k < 2 * kCoopvecKBlk) {
        return false;
    }
    return true;
}

// The coopvec SwiGLU fold: the shared-matrix VMM geometry with the gate/up
// pair assembled and silu(g)*u applied inside the kernel. It shares every
// geometric requirement with coopvec_vmm_applies() -- same workgroup shape,
// same lane==row mapping, same M_BLK ladder -- and adds the two facts the
// kernel's ABI assumes:
//
//   * the node is a swiglu fold (f.swiglu), and what reaches B is the
//     converter's interleaved [2*n_up, K] transB=1 weight;
//   * the folded output width n_up is a multiple of M_BLK/2, because one
//     M_BLK-row weight band produces M_BLK/2 output columns (each output
//     column consumes a gate row AND its up row). A n_up that is not a
//     multiple of M_BLK/2 leaves a partial trailing band the kernel cannot
//     write, and n_up % 4 == 0 is the converter's own fold precondition.
//
// Deliberately does NOT reuse coopvec_vmm_applies()'s full body: that one
// rejects f.swiglu outright, and here swiglu is the whole point. The shared
// shape gate is restated rather than factored out, because the two routes will
// drift independently as the kernel changes.
bool coopvec_swiglu_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    if (c.kn->coopvec_disabled || !c.av->coopvec_swiglu) {
        return false;
    }
    // A folded node's MatMul carries the interleaved pair weight as B; only the
    // fp16 transB=1 form is the layout coopvec reads row-major.
    if (f.weight != WeightKind::kFp16 || !f.fp16 || !f.transB) {
        return false;
    }
    // batch == 1, same hard requirement as coopvec_vmm_applies: one z layer.
    if (s.batch != 1) {
        return false;
    }
    // SwiGLU fold, and nothing stacked on it: a column bias, down_act or an
    // attention epilogue needs a different kernel, and the byte/bf16 flavours
    // have their own folds. (epi_bias is the attention QK^T path -- a swiglu
    // there would be a different node entirely.)
    if (!f.swiglu || f.down_act || f.epi_bias || f.attn_softmax || f.a_int8 ||
        f.act_bf16 || f.bf16_wide) {
        return false;
    }
    // n is the PRE-fold width (2*n_up); the kernel's grid walks it as weight
    // rows. m % 32 and the m/K envelope are coopvec_vmm_applies()'s.
    if (s.m < kCoopvecLXSize || s.m > 16384) {
        return false;
    }
    if ((s.m % kCoopvecLXSize) != 0) {
        return false;
    }
    // The band extent is the whole interleaved width 2*n_up = s.n, and the
    // output width is n_up = s.n/2. Both must be M_BLK-aligned: the band for
    // the grid (coopvec_mblk_rung divides s.n), the output for the half-width
    // store. n_up % (M_BLK/2) is the same statement as s.n % M_BLK, restated
    // against the quantity the kernel actually writes.
    if ((s.n & 1) != 0) {
        return false;
    }
    const int n_up = s.n / 2;
    if ((n_up % (kCoopvecMBlk / 2)) != 0) {
        return false;
    }
    if (coopvec_mblk_rung(s.n, s.m, c.prof->coopvec_mblk_mid_min_m,
                          c.prof->coopvec_mblk_wide_min_m) <= 0) {
        return false;
    }
    if ((s.k % kCoopvecKBlk) != 0 || s.k < 2 * kCoopvecKBlk) {
        return false;
    }
    return true;
}

// The int8 coopvec W8A8 route: the shared-matrix VMM with the activation
// quantized to int8 at RUNTIME, matching the engine's DEFAULT int8 contract
// (coopmat_i8) -- A is fp16, quantized per output row in the kernel, the int8
// weight's per-column scale leaves the inner loop, out is fp16.
//
// It is the int8 sibling of coopvec_vmm_applies() and shares its geometric
// requirements (32-lane workgroup, lane==row, M_BLK ladder, K_BLK stepping),
// with three differences, all kernel facts:
//
//   * the weight is int8 (WeightKind::kInt8), not fp16;
//   * transB is NOT required. The converter re-lays byte weights as [K, N]
//     transB=0 (KnWeightLayout), and the kernel reads that as an N x K
//     COLUMN-MAJOR matrix -- transpose=true with RowMajor is spec-illegal, so
//     column-major is how the stored [K, N] is reachable. Both layouts work:
//     transB=1 is the [N, K] row-major form, transB=0 the [K, N] column-major
//     one, and the kernel's W_KN selects between them.
//   * no epilogue may stack (no swiglu/down_act/epi_bias/attn_softmax): the
//     kernel computes the plain product, and its built-in scale epilogue is
//     the weight's own dequant, not a fold.
//
// A must NOT be int8: an already-int8 A is the opt-in W8A8/dp4a contract, and
// this route quantizes fp16 A itself (feeding it int8 bytes would read them as
// fp16 exponents). f.a_int8 excludes it, and the dp4a rule keeps its own shape.
bool coopvec_w8a8_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    if (c.kn->coopvec_disabled || !c.av->coopvec_w8a8) {
        return false;
    }
    // int8 weight, fp16 activation and output -- the coopmat_i8 contract.
    if (f.weight != WeightKind::kInt8 || !f.fp16) {
        return false;
    }
    // An int8 activation belongs to the dp4a route, not here.
    if (f.a_int8) {
        return false;
    }
    // batch == 1: one z layer, same hard requirement as the fp16 VMM.
    if (s.batch != 1) {
        return false;
    }
    // No fused epilogue: the kernel's own scale multiply is the weight's
    // dequant, and anything stacked after it needs a different kernel.
    if (f.down_act || f.epi_bias || f.attn_softmax || f.swiglu || f.act_bf16 ||
        f.bf16_wide) {
        return false;
    }
    // Same geometry the fp16 VMM requires: m % 32 (collective op, one whole
    // workgroup per 32 rows), the M_BLK ladder for n, and K in K_BLK steps.
    if (s.m < kCoopvecLXSize || s.m > 16384) {
        return false;
    }
    if ((s.m % kCoopvecLXSize) != 0) {
        return false;
    }
    if (coopvec_mblk_rung(s.n, s.m, c.prof->coopvec_mblk_mid_min_m,
                          c.prof->coopvec_mblk_wide_min_m) <= 0) {
        return false;
    }
    if ((s.k % kCoopvecKBlk) != 0 || s.k < 2 * kCoopvecKBlk) {
        return false;
    }
    // Int32 accumulator, same HARD overflow bound as the dp4a route: every term
    // is at most 128*128 (int8 encodes -128), so K <= kDp4aMaxK keeps the sum
    // inside 2^31. Past it the accumulator wraps to plausible garbage with no
    // error, so the gate fails closed. Real models sit far below.
    if (s.k > kDp4aMaxK) {
        return false;
    }
    return true;
}

bool coopmat_i8_applies(const Ctx &c) {
    const MatmulFeatures &f = *c.f;
    // transB is allowed now: matmul_coop_i8.comp stages B into a shared
    // [K_BLOCK][BN] tile either way and only the source address changes, so
    // the [batch, N, K] layout ONNX exports (keeps the checkpoint's [OC, K])
    // reaches the MMA without a materialized transpose.
    //
    // This matters more than the rule-table comment suggests. That comment
    // ("the MMA saves no weight bandwidth and loses to the weight-only GEMV at
    // decode") assumed the GEMV it competed with was efficient; for a transB
    // byte weight it was matmul16_w8_even_n, whose y grid is
    // UP_DIV(batch*m, 16) -- 16 of 256 lanes at decode. With transB gated out
    // here, the earlier "VKOP_COOP_I8 measured no gain" result was a false
    // negative: this route never ran.
    if (!f.fp16 || f.weight != WeightKind::kInt8 || f.down_act ||
        (c.s->n % 8) != 0 || !c.av->coopmat_i8) {
        return false;
    }
    // An int8 activation means the graph folded a QuantizeLinear into this
    // node, and the DP4A tile serves exactly that contract. It measures 2.6x
    // faster than this route on the same shapes (Thor, 4096x4096: m=256 1662
    // vs 4395 us, m=1024 6190 vs 16409), because the cooperative-matrix path
    // spends ~36% of every K iteration in coopMatLoad while the dp4a tile
    // reads shared directly. Step aside when VKOP_DP4A actually enabled it.
    // (Availability is deliberately not consulted here: if the dp4a tile's
    // pipeline turns out to be missing, rule 4e returns false on its own and
    // the table falls back to this row, so gating on w8a8_dp4a_tiled would
    // only re-introduce the order dependency this exists to remove.)
    if (f.a_int8 && c.kn->dp4a_enabled) {
        return false;
    }
    if (c.kn->coop_i8_enabled) return true;
    // Auto form is per-device policy, not a property of the route: the
    // tile-vs-GEMV crossover is a number in DeviceProfile, like every other
    // crossover in this table. 0 = never auto (the shipped default for every
    // class that has not measured one), which is why the test is `> 0` and
    // not merely `>= min_m`: at min_m 0 the latter would fire on every shape.
    if (c.kn->coop_disabled || c.prof->coop_i8_min_m <= 0) return false;
    return static_cast<long long>(c.s->batch) * c.s->m >= c.prof->coop_i8_min_m;
}

// fp8a8: an fp8 weight AND an fp8 activation (the graph folded the Q/DQ pair).
// Returns true only when BOTH byte operands are fp8 and the device advertises
// the fp8 cooperative-matrix MMA.
//
// The gate is deliberately narrow, because there is no float fallback for a
// byte A at this node: ops/Matmul.hpp throws if an fp8 A reaches a route that
// cannot read it (the same argument as the int8-A guard). So every condition
// the kernel needs has to hold HERE -- the converter's fold is only a hint that
// this node COULD be fp8a8, and selection is what decides.
//
// Why it is not folded into coopmat_i8_applies: the two consume different As.
// The int8 route takes an fp16 A and quantizes it per row inside the kernel; an
// fp8 A on that route would be read as packed halves. The converse is equally
// wrong. They only share a weight KIND (byte + per-column scale).
bool coopmat_fp8_applies(const Ctx &c) {
    const MatmulFeatures &f = *c.f;
    // fp8 weight (kFp8) with an fp8 A. `f.fp16` gates whether this op runs at
    // all (an fp8 payload only exists on the fp16 path); it is not the A's
    // element type here, which is what f.a_fp8 states.
    if (!f.fp16 || !f.a_fp8 || f.weight != WeightKind::kFp8) {
        return false;
    }
    // Odd N is unrepresentable: the scratch is flat fp32 and the pack pass
    // halves it, but the kernel's epilogue writes a full [row, col] word per
    // element, so any N works there -- what does NOT is N not a multiple of 4,
    // which misaligns the word staging into shared (measured: N=70 fails
    // wholesale, N=72 is exact). n % 8 == 0 is stricter than the kernel needs
    // and matches the pack pass's own assumption.
    if ((c.s->n % 8) != 0) {
        return false;
    }
    // The kernel has no down-act / attention epilogue and stages both operands
    // through its own shared tiles, so it cannot serve a SwiGLU fold or the
    // QK^T epi_bias form.
    if (f.down_act || f.epi_bias) {
        return false;
    }
    if (c.kn->coop_disabled) {
        return false;
    }
    // Device: the fp8 MMA half of VK_EXT_shader_float8 must be enabled AND the
    // module must have been built and accepted by the driver. Availability is
    // the op's answer to "did resolve_spv + vkCreateComputePipelines succeed";
    // the traits bit is what lets the module exist at all.
    if (!c.dev->shader_float8_coopmat || !c.av->coopmat_fp8) {
        return false;
    }
    // No crossover, unlike int8: this route is ALWAYS taken when the device
    // can run it. The int8 row defers to a GEMV below coop_i8_min_m because a
    // decode row reads the weight once either way and the GEMV's launch is
    // better. There is no such arm here -- an fp8 A has no consumer on any
    // other route (ops/Matmul.hpp throws rather than reinterpret the bytes),
    // so "below the crossover" would not pick a slower kernel, it would fail
    // the node. A wrong-but-running kernel is a measurement question; a
    // throw on every decode row is not, so the narrow tile runs everywhere
    // until a faster fp8 GEMV exists to hand the small rows to.
    return true;
}

bool coopmat_gate(const Ctx &c) {
    // Opt-in bypass for PoC — forces coopmat regardless of shape thresholds.
    if (c.kn->force_coop) return true;
    // A class whose NV coopmat tile measured behind the GEMV/CUDA cascade
    // (H20) keeps the route opt-in only. See DeviceProfile::coop_fp16_auto.
    if (!c.prof->coop_fp16_auto) return false;
    // The 128x128 fp16 SIMT tile vs cooperative matrices, re-measured after
    // the coopMatLoad stride fix (see matmul_coop16.comp): the tile only wins
    // where coopmat would have SPLIT K, and loses badly everywhere else.
    //
    // b3 / RTX 4000 Ada, K=2048, fp16, m=64..512 x N=2048..8192, one run,
    // default vs VKOP_NO_TILE:
    //
    //   coopmat's path       tile128    coopmat     winner
    //   sklast (cs > 1)      463-1132   357-1132    wash, or tile by 2.4x at
    //                                              m=256/N=2048 (the one row
    //                                              where coopmat was still
    //                                              splitting)
    //   plain (cs == 1)      470-2521   202-1193    coopmat by 1.6-3.5x, in
    //                                              25 of the 26 rows
    //
    // The old unconditional `if (c.tile128) return false;` came from a
    // measurement taken while matmul_coop16.comp returned a WRONG matrix, so
    // the "tile wins by 1.2-2.1x" it recorded was a comparison against a broken
    // kernel. Deferring only on the split-K condition keeps the one case the
    // tile really does win and hands back everything else.
    //
    // `cs > 1` is the same test coopmat_select_smart uses: the tile grid cannot
    // fill the device. Computed here from the probed tile so the gate and the
    // selector cannot disagree about what "cannot fill" means.
    // Defer ONLY when coopmat would split K -- that is the one case the tile
    // measurably wins. Above the target the tile grid fills the device, coopmat
    // takes the plain path, and the tile loses by 1.6-3.5x.
    const MatmulShape &s = *c.s;
    if (c.tile128) {
        const long waves =
            static_cast<long>(up_div(s.n, c.av->coop_bn > 0 ? c.av->coop_bn : 64)) *
            up_div(s.m, c.av->coop_bm > 0 ? c.av->coop_bm : 32) * s.batch;
        if (waves < ks_target_blocks(c)) {
            return false;
        }
    }
    if (c.av->coop_bm < 32) {
        // 8x8x16: a 16x32 workgroup tile. Below one full TILE_M of rows the
        // shared-memory tile pads most of its block, so coop keeps that band;
        // past it the tile's 64x64 traffic ratio wins.
        return s.batch * s.m > 8 && (s.m < 64 || !c.tiled);
    }
    // 16x16x16: a 32-row workgroup M, so m=2..7 pads for free; it wins from m=2
    // on DRAM-bound weights and only needs the block count to clear one wave
    // on cache-resident ones.
    if (s.batch * s.m > 8 || (s.m >= 2 && !c.l2_resident)) {
        return true;
    }
    if (c.av->coop_bm <= 0 || c.av->coop_bn <= 0) {
        return false;
    }
    return s.m >= 8 &&
           up_div(s.n, c.av->coop_bn) * up_div(s.m, c.av->coop_bm) * s.batch >= 96;
}

// The self-packing coop module (matmul_coop.comp's DEFAULT build, all the
// 8x8x16 geometry variants) forms each output half2 word from (col, col+1) of
// ONE row, at word (row*N + col) >> 1. With even N the pair is always
// flat-adjacent and lands in the right halves. With odd N, row*N alternates
// parity, so every other row's pair sits one half-word off and clobbers the
// neighbouring row's element -- silently wrong output, no error. The
// scratch+pack family (coop16.comp) buffers flat fp32 and lets the pack pass
// re-pair words, so it is odd-N safe by construction.
//
// A SwiGLU-folded node needs the scratch+pack family for a second reason: the
// activation is applied by the pack pass (matmul_pack.comp's swiglu mode), and
// a self-packing module never runs it. Treat it like odd N and require the
// scratch route.
bool coop_n_ok(const Ctx &c) {
    return ((c.s->n & 1) == 0 && !c.f->swiglu) || !c.av->coop_self_pack;
}

bool coopmat_applies(const Ctx &c) {
    const MatmulFeatures &f = *c.f;
    // !down_act: a folded node's MatMul carries Wg/Wu as inputs 2/3 and its
    // result is silu(x.Wg)*(x.Wu).Wd. No cooperative-matrix module has those
    // bindings or that epilogue, so routing one here computes a plain down
    // GEMM over the folded node's inputs -- silently wrong, not merely slow.
    // The rule table states the same thing by ordering kDownActFold above the
    // coop rows; this predicate states it in the one place every coop route
    // (including the smart selector, which runs BEFORE the table) consults.
    return f.fp16 && f.weight == WeightKind::kFp16 && !c.kn->coop_disabled &&
           c.av->coopmat && !f.epi_bias && !f.down_act && coop_n_ok(c) &&
           coopmat_gate(c);
}

// coopmat + split-K hybrid: only when explicitly opted in via VKOP_COOP_SPLITK
// or VKOP_COOP_SPLITK_FORCE. Reuses the same coopmat eligibility as kCoopmat
// (fp16, no epi_bias, gate passes) but additionally requires K deep enough to
// split across (K >= 32, so each of 2+ slices still gets >= 1 MMA tile).
// Returns true only if EITHER forced depth >=2 AND valid for K, OR auto-split
// computes depth >=2.
bool coopmat_splitk_applies(const Ctx &c) {
    const MatmulFeatures &f = *c.f;
    const MatmulShape &s = *c.s;
    // coop_split 语义: 0 = off, -1 = auto (env opt-in), >= 2 = forced depth.
    if (c.kn->coop_split == 0) return false;
    if (c.kn->coop_split == 1) return false;
    if (!f.fp16 || f.weight != WeightKind::kFp16) return false;
    if (c.kn->coop_disabled || !c.av->coopmat) return false;
    if (!c.dev->coopmat) return false; // KHR-only dispatch path, no NV build
    if (f.epi_bias || f.down_act) return false;
    if (s.k < 32) return false;
    // NOTE: no N-parity guard here. This route's DEPOSIT pass writes flat fp32
    // to scratch and the FOLD pass reduces it and re-pairs words, so odd N is
    // safe -- unlike the self-packing DEFAULT build (see coop_n_ok). It also
    // has no dispatch branch in ops/Matmul.hpp, so the smart selector never
    // emits it; the guard would be untested either way.
    if (!coopmat_gate(c)) return false;

    // Forced depth: must be valid for K.
    if (c.kn->coop_split >= 2) {
        int n = c.kn->coop_split;
        // Each slice needs >= BK (=16) to do at least one MMA.
        return n >= 2 && n <= s.k / 16;
    }

    // Auto: compute depth the same way coop_splitk_configure would, and reject
    // if it came out <2 (grid already saturated on plain coopmat).
    const int bm = c.av->coop_bm > 0 ? c.av->coop_bm : 16;
    const int bn = c.av->coop_bn > 0 ? c.av->coop_bn : 32;
    long coop_blocks = static_cast<long>(s.batch) * up_div(s.n, bn) *
                       up_div(s.m, bm);
    int want = ks_depth_for(c, coop_blocks);
    int max_by_k = s.k / 16;
    int depth = std::min<int>(want, max_by_k);
    return depth >= 2;
}

// Configure coopmat_splitk: resolve the split-K depth. Same occupancy logic
// as ks_depth_for (tiled_ks) but gated by coop_split knob.
void coop_splitk_configure(Ctx &c) {
    const MatmulShape &s = *c.s;
    // Forced from env.
    if (c.kn->coop_split >= 2) {
        c.ks_n = c.kn->coop_split;
        return;
    }
    // Auto: same heuristic as ks_depth_for, but the coopmat grid counts the
    // coop workgroups (one tile per BMxBN output block) rather than tiled's
    // 64x64 tiles.
    const int bm = c.av->coop_bm > 0 ? c.av->coop_bm : 16;
    const int bn = c.av->coop_bn > 0 ? c.av->coop_bn : 32;
    long coop_blocks = static_cast<long>(s.batch) * up_div(s.n, bn) *
                       up_div(s.m, bm);
    const int want = ks_depth_for(c, coop_blocks);
    // But also constrained by K / BK (each slice needs >= BK). BK=16 for all
    // listed coop tiles (8x8x16 CK=16, 16x16x16 CK=16).
    const int max_by_k = s.k / 16;
    c.ks_n = std::min<int>(want, max_by_k);
    if (c.ks_n < 2) c.ks_n = 0; // 退化为不分
}

// coopmat + split-K in-workgroup (opt-in via VKOP_COOP_INWG / VKOP_COOP_INWG_K).
// Single dispatch, no global scratch — coop_split serial passes of the K loop
// inside one workgroup, cross-pass fp32 accumulate in shared memory. Shared
// coop_split knob with splitk (same env-driven cs value), but applies is
// stricter: ACC_M==ACC_N==1 only (Ada 2x2/2x1 variants have no INWG build,
// and the cross-pass accumulator assumes a single fp32 tile per subgroup
// matching CM=CN), N even (scatter_tile_half2 guard), and K/cs >= 2*K_BLOCK
// (each slice must have >= 2 MMA tiles or serial-pass overhead swallows gain).
bool coopmat_inwg_applies(const Ctx &c) {
    // DISABLED while shader + host dispatch branch land together. Re-enable
    // after (a) Ada & ARL both ship -DSPLITK_INWG SPIR-V, (b) Matmul.hpp
    // has the kCoopmatInwg dispatch branch: single dispatch,
    // grid = (⌈N/BN⌉, ⌈M/BM⌉, batch), uPC.ksplit = cs, half2 epilogue
    // directly to uOutput, no scratch / barrier / pack.
    (void)c;
    return false;
}
#if 0
{
    // Full applies body — re-enable below by removing #if 0 once dispatch lands
    ...(existing full logic)...
}
#endif

void coop_inwg_configure(Ctx &c) {
    const MatmulShape &s = *c.s;
    if (c.kn->coop_split >= 2) {
        // Forced cs, clamp to [2, 8] and verify K/cs >= 2*K_BLOCK (= 32).
        int n = std::min<int>(c.kn->coop_split, 8);
        n = std::max<int>(n, 2);
        if (n > s.k / 32) n = std::max<int>(s.k / 32, 0);
        c.ks_n = n;
    } else {
        // Auto: reuse splitk occupancy heuristic, clamp [2, 8], verify K.
        const int bm = c.av->coop_bm > 0 ? c.av->coop_bm : 16;
        const int bn = c.av->coop_bn > 0 ? c.av->coop_bn : 32;
        long coop_blocks = static_cast<long>(s.batch) * up_div(s.n, bn) *
                           up_div(s.m, bm);
        int want = std::min<int>(ks_depth_for(c, coop_blocks), 8);
        want = std::max<int>(want, 2);
        int max_by_k = s.k / 32; // K / (2 * K_BLOCK) — each slice needs >= 2 tiles
        c.ks_n = std::min<int>(want, max_by_k);
    }
}

// coopmat + split-K "last block reduce" — true parallel K split via
// grid.z = batch * SK, each slice writes fp32 partials to a global buffer,
// one designated tail block in the tile reduces and writes half2 directly.
//
// Host-side guards mirror INWG but for grid parallelism:
//   * SK ∈ [2, 8] capped (8 subgroups is arbitrary; shader clamp matches)
//   * K/SK >= 2*K_BLOCK (= 32) so every slice does >= 2 MMA tiles
//   * N even (scatter_tile_half2 requires it)
//   * ACC_M = ACC_N = 1 only (larger geometries have no SK_LAST build)
//   * fp16, no epi_bias, coopmat_gate passes — same as INWG / splitK
//   * coop_split knob must be valid — user opted in via VKOP_COOP_SK or
//     VKOP_COOP_SK_LAST (sets coop_split = forced value or -1 for auto).
// SPIR-V key availability is checked in dispatch (Matmul.hpp), not here:
// the selector must produce a plan even on devices without the key, so the
// caller can fall through to splitK / plain coopmat without re-running.
bool sk_last_applies(const Ctx &c) {
    const MatmulFeatures &f = *c.f;
    const MatmulShape &s = *c.s;
    if (c.kn->coop_split == 0) return false;
    if (c.kn->coop_split == 1) return false;
    if (!f.fp16 || f.weight != WeightKind::kFp16) return false;
    if (c.kn->coop_disabled || !c.av->coopmat) return false;
    // SkLast's modules are KHR-compiled only; the legacy NV backend has no
    // SkLast build, so a device with coopmat_nv must never route here.
    if (!c.dev->coopmat) return false;
    if (f.epi_bias || f.down_act) return false;
    if (!coopmat_gate(c)) return false;
    // N even — scatter_tile_half2 requires it for the HALF2_EPI variant;
    // the fp32 fallback also writes flat fp32 to binding 3 regardless.
    // Keep N-even as guard because half2 direct is the primary performance
    // path for this route (otherwise splitK DEPOSIT/FOLD is always faster).
    if ((s.n & 1) != 0) return false;
    // K deep enough to split into SK pieces each with >= 2 MMA tiles.
    if (c.kn->coop_split >= 2) {
        int n = std::min<int>(c.kn->coop_split, 8);
        if (n > s.k / 32) return false;
        return true;
    }
    // Auto: compute SK the same way splitk does, clamp [2, 8], verify K.
    const int bm = c.av->coop_bm > 0 ? c.av->coop_bm : 16;
    const int bn = c.av->coop_bn > 0 ? c.av->coop_bn : 32;
    long coop_blocks = static_cast<long>(s.batch) * up_div(s.n, bn) *
                       up_div(s.m, bm);
    int depth = std::min<int>(ks_depth_for(c, coop_blocks), 8);
    depth = std::max<int>(depth, 2);
    if (depth > s.k / 32) return false;
    return true;
}

void sk_last_configure(Ctx &c) {
    const MatmulShape &s = *c.s;
    if (c.kn->coop_split == 1) {
        c.ks_n = 1; // user explicitly opted for no split — sklast dispatched
                    // with cs=1, useful for comparing MMA against DEFAULT
        return;
    }
    if (c.kn->coop_split >= 2) {
        int n = std::min<int>(c.kn->coop_split, 8);
        n = std::max<int>(n, 2);
        if (n > s.k / 32) n = std::max<int>(s.k / 32, 0);
        c.ks_n = n;
    } else {
        const int bm = c.av->coop_bm > 0 ? c.av->coop_bm : 16;
        const int bn = c.av->coop_bn > 0 ? c.av->coop_bn : 32;
        long coop_blocks = static_cast<long>(s.batch) * up_div(s.n, bn) *
                           up_div(s.m, bm);
        int want = std::min<int>(ks_depth_for(c, coop_blocks), 8);
        want = std::max<int>(want, 2);
        int max_by_k = s.k / 32;
        c.ks_n = std::min<int>(want, max_by_k);
    }
}

bool down_act_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    // No N cap: the down/reduce passes walk N in 2048-column strides (see
    // the MatMul host's sel_feat.down_act note).
    // No bf16 read in matmul_down_act.comp: a bf16 fold must not match (the
    // op refuses it before selection; this keeps the table honest on its own).
    return f.down_act && c.av->down_act && f.fp16 && !f.transB &&
           f.weight != WeightKind::kBf16 && s.n_up >= 0 &&
           (s.n % 4 == 0) && (s.n_up % 4 == 0) && s.k >= 1;
}

bool tiled_ks_applies(const Ctx &c) {
    return c.tiled && c.ks_n > 1 && c.av->tile_ks_split &&
           c.av->tile_ks_fold;
}

bool tiled_applies(const Ctx &c) { return c.tiled; }

bool w8_wide_ok(const Ctx &c) {
    // The WIDE (16 columns/lane) kernels read [batch, K, N] only, so a transB
    // byte weight must not reach them; it takes the 4-column split-K form.
    // A profile may also keep a narrow band on the non-WIDE 512-lane kernel
    // (byte_ksplit512_max_n): L20 m=1-2, N<=4096 measured faster there.
    const bool narrow512 =
        c.ks512 && c.av->ksplit512 && !c.wide_forced &&
        c.prof->byte_ksplit512_max_n > 0 &&
        c.s->batch * c.s->m <= 2 &&
        c.s->n <= c.prof->byte_ksplit512_max_n;
    return c.ksplit_ok && !c.ksplit_transb && !c.wide_disabled &&
           !narrow512 && c.weight_byte && (c.s->n % 16 == 0) &&
           (c.wide_forced || c.s->n >= c.wide_thr_byte);
}

bool ksplit_w8_wide512_applies(const Ctx &c) {
    return w8_wide_ok(c) && c.ks512_w8_wide && c.av->w8_wide &&
           c.av->w8_wide512;
}

bool ksplit_w8_wide_applies(const Ctx &c) {
    return w8_wide_ok(c) && c.av->w8_wide;
}

bool fp16_wide_ok(const Ctx &c) {
    // The WIDE route now serves 4-bit as well, through the uPC.w4 branch added
    // to that module's main(). It is the faster shape for a nibble-packed
    // weight: one uint32 holds the lane's whole eight-column octet at one k,
    // where the plain w4 kernel reads 4 columns over 2 k. Measured from
    // compiled SPIR-V: 4.30 ops/MAC against 8.00.
    //
    // 4-bit has its own row (kKsplitW4Wide) and its own kernel
    // (matmul16_w4_ksplit_wide) in the same -DW8_WIDE module. It must not fall
    // into this one: matmul16_ksplit_wide reads B with unpackHalf2x16, which
    // turns packed nibbles into plausible-looking garbage.
    return c.ksplit_ok && !c.ksplit_transb && !c.weight_4bit &&
           !c.wide_disabled && !c.weight_byte && (c.s->n % 8 == 0) &&
           (c.wide_forced || c.s->n >= c.wide_thr_fp16);
}

bool ksplit_wide512_applies(const Ctx &c) {
    return fp16_wide_ok(c) && c.ks512_fp16_wide && c.av->ksplit512;
}

bool ksplit_wide_applies(const Ctx &c) { return fp16_wide_ok(c); }

// The 4-bit WIDE GEMV, split out of fp16_wide_ok above. Three things differ:
// the weight is nibble-packed, the kernel is matmul16_w4_ksplit_wide in the
// same -DW8_WIDE module, and its launch is eight columns per lane (so the host
// dispatches UP_DIV(n/8, q) rather than the int8 WIDE kernels' 16).
//
// Group size must be set: the kernel scales once per group boundary, and a
// zero group would divide by zero in its ngroups computation.
bool ksplit_w4_wide_applies(const Ctx &c) {
    const MatmulFeatures &f = *c.f;
    return c.weight_4bit && c.ksplit_ok && !c.wide_disabled &&
           !c.weight_byte && (c.s->n % 8) == 0 && f.group_size > 0 &&
           (c.s->k % f.group_size) == 0 &&
           (c.wide_forced || c.s->n >= c.wide_thr_w4);
}

// The 512-lane 4-bit WIDE GEMV. Same module as the 256-lane one
// (-DW8_WIDE's main() branches on uPC.w4), just built with -DKSPLIT512, which
// doubles KS_LANES and therefore everything q and n_slice can be.
//
// The lever is the q * n_slice == KS_LANES identity: at 256 lanes a wide-N
// projection can have a deep per-lane K walk (large q) or many blocks (many
// n_slice), never both. Measured on b3 with the 256-lane build, N=34816
// K=5120: q=128 / 34 blocks is the balance point found by the 32-block floor,
// q=64 / 68 blocks is 13% slower and q=256 / 9 blocks is 50% slower. 512 lanes
// lifts that constraint rather than moving along it.
bool ksplit_w4_wide512_applies(const Ctx &c) {
    return ksplit_w4_wide_applies(c) && c.ks512_w4_wide && c.av->ksplit512;
}

bool ksplit_512_applies(const Ctx &c) {
    // The -DKSPLIT512 kernel returns immediately for uPC.w4 != 0 (its host
    // module is for non-w4 ksplit dispatches only), so a 4-bit weight on this
    // route would silently leave the output untouched. 512-lane 4-bit has its
    // own WIDE row (kKsplitW4Wide512) above; never fall through to here.
    return c.ksplit_ok && c.ks512 && c.av->ksplit512 && !c.weight_4bit;
}

bool ksplit_applies(const Ctx &c) { return c.ksplit_ok; }

// int32 exactness ceiling for the packed dot product. Every product term is at
// most |a|*|b|, and the accumulator sums K of them, so the bound is
// K * max|a| * max|b| < 2^31.
//
// Two candidate maxima, and the strict one is used because it costs nothing:
//   - symmetric quantization guarantees |v| <= 127 (127*127 = 16129), which
//     allows K <= 133144;
//   - int8 can still ENCODE -128, and one such element makes the term
//     128*128 = 16384, which allows only K <= 131071.
// The published "K < 133152" figure is NOT safe: 133151 * 16129 = 2147592479,
// already past 2^31, so it would admit the last ~7 values of its own interval
// into a silent signed wrap. This is a HARD constraint -- an overflowing
// accumulator returns plausible garbage with no error anywhere -- so the gate
// fails closed at the strict bound. Real models sit far below it (K <= ~20k),
// so the tighter limit changes no route.
// kDp4aMaxK itself is declared in KernelSelect.hpp (the coopvec W8A8 gate uses
// it too).

bool ksplit_w8a8_dp4a_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    return c.kn->dp4a_enabled &&                // opt-in, off by default
           c.fused &&                           // fp16 out, even N
           !f.transB &&                         // [K, N] weight rows
           f.weight == WeightKind::kInt8 &&     // signed 8-bit weights
           f.a_int8 &&                          // int8 activations
           s.k <= kDp4aMaxK &&                  // int32 stays exact
           c.dev->integer_dot_product_packed && // feature + acceleration
           (s.n % 4 == 0) && (s.k % 4 == 0) &&  // whole dot words
           (s.batch * s.m <= 8) &&              // decode-shaped launch
           (s.k >= 256) &&                      // one dot per block
           c.av->w8a8_dp4a;                     // module built
}

// The prefill form of the DP4A route: the 64x64x16 shared-memory tile with the
// packed dot product inner loop. Same operand contract as the GEMV (int8 A
// from the graph's QuantizeLinear, int8 B, per-tensor a_scale in uPC.epi_scale,
// per-column weight scale in the epilogue), and the same int32-exactness bound;
// what changes is the launch: a 64x64 output tile per block, so the weight is
// staged once per 64 rows instead of once per output row.
//
// It sits after the GEMV row and the two predicates are disjoint (<= 8 vs > 8),
// so decode keeps the GEMV and prefill gets the tile. The geometry gates
// (K % 16 == 0 for the K walk, N % 4 == 0 for the weight word quads) are the
// tile's own; the fp32 tile beside it is what the fp16-A fallback uses.
bool tiled_w8a8_dp4a_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    return c.kn->dp4a_enabled &&
           !c.kn->tile_disabled &&   // VKOP_TILE=0 / the bench's no_tile arm
           c.fused &&
           !f.transB &&
           f.weight == WeightKind::kInt8 &&
           f.a_int8 &&
           s.k <= kDp4aMaxK &&
           c.dev->integer_dot_product_packed &&
           (s.n % 4 == 0) && (s.k % 16 == 0) &&
           (s.batch * s.m > 8) &&   // the GEMV owns the decode-shaped rounds
           (s.k >= 256) &&
           c.av->w8a8_dp4a_tiled;
}

// The same 64-row tile built with a 32-k stage. Offered only where the device
// profile says the extra 4.6 KB of shared is worth half the barriers; every
// other gate is the 16-k form's, so the operand contract is unchanged.
bool tiled_w8a8_dp4a_k32_applies(const Ctx &c) {
    return tiled_w8a8_dp4a_applies(c) && c.prof->dp4a_ktile32 &&
           c.av->w8a8_dp4a_tiled32;
}

// The 128-row, double-buffered form of the same route. Same operand contract
// and exactness bound; the differences are launch geometry (n/64, m/128,
// batch) and one weight read per 128 output rows instead of 64.
//
// The block floor is the load-bearing part: doubling the M tile halves the
// grid in y. At m = 128 that means a single M block, so a narrow N would drop
// from 32 blocks to 16 on a 15-SM part and lose more to the tail than the
// reuse gains. Requiring 32 blocks keeps every measured winner and falls back
// to the 64-row tile on the shapes where the halved grid would starve.
bool tiled_w8a8_dp4a2_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    return c.kn->dp4a_enabled &&
           c.kn->dp4a_tile2 &&
           !c.kn->tile_disabled &&
           c.fused &&
           !f.transB &&
           f.weight == WeightKind::kInt8 &&
           f.a_int8 &&
           s.k <= kDp4aMaxK &&
           c.dev->integer_dot_product_packed &&
           (s.n % 4 == 0) && (s.k % 16 == 0) &&
           (s.batch * s.m > 8) &&
           (s.k >= 256) &&
           (s.m >= 128) &&
           up_div(s.n, 64) * up_div(s.m, 128) >= 32 &&
           c.av->w8a8_dp4a_tiled2;
}

// Is the cm2 family available for selection at all? Two ways in:
//   - VKOP_CM2, the opt-in switch, which works on any device that exposes the
//     features and is how a new class is measured before it has a profile row
//     of its own;
//   - the class's DeviceProfile, once that class has run the measurement.
// Kept as one function so the two routes into the family cannot drift apart,
// and so a profile can never enable a route on a device whose feature bits are
// missing (every caller still ANDs coopmat2 + the module availability after it).
//
// Only the fp16 route has a profile flag so far: it is the one with a measured
// competitor to displace (the split-K cooperative matrix). The int8 route's
// competitor is the dp4a tile, it is still opt-in for the same reason, and it
// gets its flag when it has that table.
bool cm2_route_enabled(const Ctx &c) {
    return cm2_f16_route_offered(*c.prof, *c.kn);
}

// The int8 arm's own enable. Kept separate because a class can have measured
// one dtype and not the other.
bool cm2_i8_route_enabled(const Ctx &c) {
    return cm2_i8_route_offered(*c.prof, *c.kn);
}

// The cm2 int8 prefill route: int8 x int8 with the tensor-addressing load and a
// workgroup-scope accumulator.
//
// It shares tiled_w8a8_dp4a's operand contract exactly -- int8 A from the
// graph's QuantizeLinear with a per-tensor a_scale, int8 B, per-column weight
// scale applied once in the epilogue, packed half2 out -- which is what makes
// those two the pair to A/B. It does NOT compete with coopmat_i8: that route
// takes an fp16 A and quantizes it per row inside the kernel, so the two cannot
// claim the same node (this one needs f.a_int8, that one needs a float A).
//
// Gates, in the order they can fail:
//   GEOMETRY        (kCoopmatI8Cm2TileM, kCoopmatI8Cm2TileK, kCoopmatI8Cm2TileN)
//                   is a multiple of the device's cm2 flexible-dimensions
//                   granularities -- checked first, because every other gate is
//                   meaningless if the tile itself is not listed
//   cm2_enabled     opt-in (VKOP_CM2) until a DeviceProfile row carries the
//                   shape gate; see MatmulKnobs::cm2_enabled
//   coopmat2        BOTH device features enabled (tensor addressing AND
//                   workgroup scope) -- the module cannot even be created
//                   without them
//   coopmat2_i8     the module built and the driver accepted it
//   a_int8 + weight int8, no transB, fp16 output     the operand contract
//   n % 2 == 0      the epilogue packs half2 straight into the output and has
//                   no fp32 scratch + pack pass to absorb a straddling row.
//                   THIS is stricter than dp4a's n % 4, and it is a real
//                   correctness boundary, not a tuning choice.
//   k % 32 == 0     the K walk steps by CK (32 for int8); a partial tail tile
//                   would need the layout's clamp to zero-fill, which it does,
//                   but the host gate keeps the fast path exact
//   k <= kDp4aMaxK  the int32 accumulator stays exact: K * 127 * 127 < 2^31
//   batch*m > 8     the split-K GEMV owns the decode-shaped rounds; cm2's 64x64
//                   tile stages the whole weight per block and loses badly there
bool coopmat_i8_cm2_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    // The GEOMETRY gate. Being specialized to (64, 32, 64) is only legal if the
    // device's flexible-dimensions table lists granularities that divide it --
    // and "it ran and gave the right answer" is NOT evidence, because a
    // geometry the driver did not list is undefined behaviour that can silently
    // agree. A -DCK=64 build of this very kernel was 3.4% faster and
    // numerically correct on Ada, whose workgroup-scope rows stop at K%32.
    //
    // Checked against the kernel's own compile-time tile, so a WG_M/WG_N/CK
    // change the table does not cover fails here instead of at dispatch.
    if (!cooperative_matrix_geometry_ok(*c.dev, kCoopmatI8Cm2TileM,
                                        kCoopmatI8Cm2TileN,
                                        kCoopmatI8Cm2TileK,
                                        /*sint8=*/true,
                                        kCoopmatCm2WorkgroupSize)) {
        return false;
    }
    return cm2_i8_route_enabled(c) &&
           c.dev->coopmat2 &&
           c.av->coopmat2_i8 &&
           c.fused &&                    // fp16 out, even N (see below)
           !f.transB &&
           f.weight == WeightKind::kInt8 &&
           f.a_int8 &&
           s.k <= kDp4aMaxK &&
           (s.n % 2) == 0 &&             // half2 packing, hard requirement
           (s.k % 32) == 0 &&
           (s.batch * s.m > 8) &&
           (s.k >= 256);
}

// The fp16 sibling of coopmat_i8_cm2: same kernel (-DF16W), same workgroup-
// scope tile, K=16 instead of 32 because that is the fp16 granularity the
// device lists.
//
// Gates differ from the int8 route in exactly the places the dtype does:
//   - weight kind is kFp16, and A must be a float activation (there is no
//     f.a_int8 here -- the operands carry real values, not quantized codes)
//   - NO (s.n % 2) restriction beyond what kFused already implies? It still
//     applies: the epilogue packs half2 directly, exactly as the int8 build
//     does, so even N remains a hard requirement.
//   - K % 16 (the fp16 tile's K), not K % 32
//   - the int32-exactness ceiling does not apply: fp16 operands accumulate in
//     fp32, so there is no signed-32-bit overflow boundary to respect
// It competes with coopmat_sklast / the 128x128 tile, which is the shipped
// fp16 prefill route, not with dp4a.
bool coopmat_f16_cm2_applies(const Ctx &c) {
    const MatmulShape &s = *c.s;
    const MatmulFeatures &f = *c.f;
    if (!cooperative_matrix_geometry_ok(*c.dev, kCoopmatI8Cm2TileM,
                                        kCoopmatI8Cm2TileN,
                                        kCoopmatF16Cm2TileK,
                                        /*sint8=*/false,
                                        kCoopmatCm2WorkgroupSize)) {
        return false;
    }
    return cm2_route_enabled(c) &&
           c.dev->coopmat2 &&
           c.av->coopmat2_f16 &&
           c.fused &&                  // fp16 out, even N
           !f.transB &&
           f.weight == WeightKind::kFp16 &&
           !f.a_int8 &&
           !f.epi_bias &&              // no bias slot in this kernel
           !f.down_act &&              // no Wg/Wu bindings
           !f.swiglu &&                // no epilogue for the fold
           (s.n % 2) == 0 &&           // half2 packing, hard requirement
           (s.k % kCoopmatF16Cm2TileK) == 0 &&
           (s.batch * s.m > 8) &&
           (s.k >= 256);
}

void q_dp4a(Ctx &c) {
    // Same block-count reasoning as the byte WIDE kernel: four columns per
    // lane's dot word, so a block covers 4*q of them and the profile floor is
    // the only constraint on how far to split K.
    int q = c.kn->ksplit_q;
    if (q <= 0) {
        q = 256;
        while (q > 4 && up_div(c.s->n / 4, q) < c.ksplit_floor) {
            q /= 2;
        }
    }
    c.q = q;
    c.wide = false;
}

bool quad4_applies(const Ctx &c) { return c.fused && (c.w8_quad || c.w4_quad); }

bool fused_applies(const Ctx &c) { return c.fused; }

bool reduce_pack_applies(const Ctx &c) { return c.f->fp16; }

bool reduce_applies(const Ctx &) { return true; }

// q search: the block floor is the only reason to split K, so take the
// shallowest split that clears it, starting from the route's natural depth.
//
// The transB (weight [N, K]) form additionally caps q at 8. Its lanes are
// mapped slice = lane % n_slice with n_slice = 256/q, so a warp's 32 lanes span
// n_slice consecutive K words: q = 8 makes n_slice 32 and one warp reads
// exactly one 128-byte line per issue. The mapping stays CORRECT for any larger
// q (consecutive lanes still walk consecutive words) but a warp then splits
// into 64-byte or 32-byte runs, so the cap buys a full line at no cost -- a
// smaller q is strictly more blocks, and block count is the only reason this
// kernel splits K at all. See matmul16_w8_ksplit_transb in
// shaders/buffer/matmul.comp.
void q_plain(Ctx &c) {
    int q = c.kn->ksplit_q > 0 ? c.kn->ksplit_q : 16;
    if (c.ksplit_transb) {
        // Upper bound only: a pin may still ask for a SMALLER q (more blocks).
        q = std::min(q, 8);
    }
    // The 512-lane build may carry a higher m=1 block floor (DeviceProfile).
    int floor = 32;
    if (c.ks512 && c.av->ksplit512 &&
        (c.s->batch * c.s->m == 1 ||
         (c.prof->ksplit512_floor_m2 && c.s->batch * c.s->m <= 2)) &&
        c.prof->ksplit512_floor > 0) {
        floor = c.prof->ksplit512_floor;
    }
    while (q > 4 && up_div(c.s->n / 4, q) < floor) {
        q /= 2;
    }
    c.q = q;
    c.wide = false;
}

void q_fp16_wide(Ctx &c) {
    int q = c.kn->ksplit_q;
    if (q <= 0) {
        // Shallow K is the one exception: K < 1024 regressed 23% at q=256.
        q = (c.s->k >= 1024) ? 256 : 16;
        // The 4-bit WIDE GEMV shares this launch; a device may cap it (see
        // DeviceProfile::quant_wide_q_max).
        if (c.weight_4bit && c.prof->quant_wide_q_max > 0) {
            q = std::min(q, c.prof->quant_wide_q_max);
        }
        // A device may ask for more blocks per slice on the moderate
        // K/N band (DeviceProfile::wide_q_floor).
        const DeviceProfile &p = *c.prof;
        const bool mid_floor =
            p.wide_q_floor > 0 && c.s->batch * c.s->m == 1 &&
            (p.wide_q_floor_k <= 0 || c.s->k <= p.wide_q_floor_k) &&
            (p.wide_q_floor_n <= 0 || c.s->n <= p.wide_q_floor_n);
        const bool m_floor =
            p.wide_q_m_floor_blocks > 0 && c.s->batch * c.s->m > 1 &&
            (p.wide_q_m_floor_n <= 0 || c.s->n <= p.wide_q_m_floor_n);
        const bool w4_mid_floor =
            c.weight_4bit && p.w4_wide_q_m_floor_blocks > 0 &&
            c.s->batch * c.s->m > 1 &&
            (p.w4_wide_q_m_floor_n <= 0 || c.s->n <= p.w4_wide_q_m_floor_n);
        if (m_floor) {
            // Total workgroups at m >= 2 (DeviceProfile::wide_q_m_floor_blocks).
            // H20: fp16 wants 64 blocks at m=2..7 and 128 at m>=8 (each extra
            // row re-reads the weight); 4-bit carries half the bytes and
            // measured 128 blocks already from m=2.
            const long rows = static_cast<long>(c.s->batch) * c.s->m;
            long target = static_cast<long>(p.wide_q_m_floor_blocks);
            if (c.ks512_w4_wide) {
                // The 512-lane 4-bit build wants the fp16-sized target
                // (64 total blocks): q=4/8/16 at N=1024/2048 for m=1..4.
            } else if (c.weight_4bit || rows >= 8) {
                target *= 2;
            }
            while (q > 4 &&
                   static_cast<long>(up_div(c.s->n / 8, q)) * rows < target) {
                q /= 2;
            }
        } else if (w4_mid_floor) {
            // Moderate-N 4-bit total-workgroup floor (see DeviceProfile::
            // w4_wide_q_m_floor_blocks).
            const long rows = static_cast<long>(c.s->batch) * c.s->m;
            const long target =
                static_cast<long>(p.w4_wide_q_m_floor_blocks);
            while (q > 4 &&
                   static_cast<long>(up_div(c.s->n / 8, q)) * rows < target) {
                q /= 2;
            }
        } else if (mid_floor) {
            if (p.wide_q_max_mid > 0) {
                q = std::min(q, p.wide_q_max_mid);
            }
            const int minq =
                (p.wide_q_min > 0 && !c.weight_4bit) ? p.wide_q_min : 4;
            while (q > minq && up_div(c.s->n / 8, q) < p.wide_q_floor) {
                q /= 2;
            }
        } else {
            while (q > 4 && up_div(c.s->n / 8, q) < 32) {
                q /= 2;
            }
        }
    }
    c.q = q;
    c.wide = true;
}

void q_byte_wide(Ctx &c) {
    int q = c.kn->ksplit_q;
    if (q <= 0) {
        // 16 columns per lane, so the byte WIDE block count is UP_DIV(n/16, q)
        // and the profile's floor (8) is the only constraint.
        q = 256;
        const DeviceProfile &p = *c.prof;
        // A profile-level total-workgroup floor supersedes the per-row-slice
        // ksplit_floor search: at large batch*m the per-row floor saturates
        // early and launches too few workgroups for the part (see
        // DeviceProfile::byte_wide_q_floor_blocks).
        const long rows = static_cast<long>(c.s->batch) * c.s->m;
        if (p.byte_wide_q_floor_blocks > 0) {
            while (q > 4 &&
                   static_cast<long>(up_div(c.s->n / 16, q)) * rows <
                       p.byte_wide_q_floor_blocks) {
                q /= 2;
            }
        } else {
            while (q > 4 && up_div(c.s->n / 16, q) < c.ksplit_floor) {
                q /= 2;
            }
        }
        // Moderate-N shapes want more blocks than the floor's q gives on a
        // many-SM part (DeviceProfile::byte_wide_q8_max_n). Only lowers q,
        // never raises a narrow shape's q=4 (N=1024 q=4 0.0115 vs q=8 0.0152).
        if (p.byte_wide_q8_max_n > 0 && c.s->batch * c.s->m == 1 &&
            c.s->n <= p.byte_wide_q8_max_n && q > 8) {
            q = 8;
        }
        // Deep K: fewer, longer K slices per column (DeviceProfile).
        if (p.byte_wide_deep_k > 0 && c.s->k >= p.byte_wide_deep_k &&
            q < p.byte_wide_deep_q &&
            up_div(c.s->n / 16, p.byte_wide_deep_q) >= 2) {
            q = p.byte_wide_deep_q;
        }
        if (p.quant_wide_q_max > 0) {
            q = std::min(q, p.quant_wide_q_max);
        }
        // Separate byte-only cap (see DeviceProfile::byte_wide_q_max): the
        // 256-lane byte WIDE GEMV on a many-SM part wants many blocks per
        // slice, while the 4-bit sibling prefers the larger q at lm_head.
        if (p.byte_wide_q_max > 0) {
            q = std::min(q, p.byte_wide_q_max);
        }
    }
    c.q = q;
    c.wide = true;
}

// Order matters and is the entire policy. The comments name the constraint that
// keeps an earlier row out of a later row's territory.
const MatmulRule kMatmulRules[] = {
    // 1. The fused QK^T+Softmax epilogue owns the dispatch; it pre-empts
    //    coopmat (which cannot reduce a row) and the split-K GEMV.
    {MatmulRoute::kAttnSoftmax, "attn_softmax", {-1, 1, -1, -1, 0, -1, -1, 0, 0}, attn_softmax_applies, nullptr},
    // 2. W8A8 SINT8 MMA. Opt-in with VKOP_COOP_I8 on any device; otherwise
    //    auto above 16 rows, where it beats the 64x64 tile on Thor by 1.7-2.0x
    //    and below which the WIDE byte GEMV wins by 2-6x. See
    //    coopmat_i8_applies for the measured table and the crossover.
    {MatmulRoute::kCoopmatI8, "coopmat_i8", {-1, -1, -1, -1, 1, -1, -1, 0, 0}, coopmat_i8_applies, nullptr},
    // 2b. fp8a8 cooperative matrix: an fp8 weight AND an fp8 activation, both
    //     produced/imported as bytes. Its predicate requires the fp8 A, so it
    //     cannot shadow row 2 (which needs a float A) or any float route; the
    //     two byte routes are disjoint by operand contract, not by priority.
    //     Placed here so a node that satisfies both a byte weight and the fp8
    //     A takes the fp8 MMA rather than falling through to a float tile that
    //     would read the byte A as halves.
    {MatmulRoute::kCoopmatFp8, "coopmat_fp8", {-1, -1, -1, -1, 1, -1, -1, 0, 0}, coopmat_fp8_applies, nullptr},
    // 3. SwiGLU down fold: a different module and a different shape mapping,
    //    so it must pre-empt coopmat. A folded node's MatMul carries Wg/Wu as
    //    bindings 7/8 and its result is silu(x.Wg)*(x.Wu) . Wd -- the coopmat
    //    descriptor layout has neither the bindings nor the epilogue, so
    //    letting it win here computes a plain down GEMM at a folded node and
    //    returns silently wrong logits. That only bites once the shape is
    //    large enough for coopmat to apply (M >= the tile minimum) -- at
    //    M <= 8 the table fell through to here by accident and was right.
    {MatmulRoute::kDownActFold, "down_act_gemv", {0, -1, -1, -1, -1, -1, -1, 0, 0}, down_act_applies, nullptr},
    // 4. fp16 cooperative-matrix routes. Priority order (first match wins):
    //    SK_LASTBLOCK (parallel grid.z) > INWG (workgroup serial) > splitK
    //    (DEPOSIT/FOLD two dispatch) > plain coopmat (catch-all).
    //    SK_LAST currently disabled (applies returns false) while the shader
    //    lands; when enabled, it takes priority over INWG.
    // 4a. coopmat + split-K grid-parallel "last block reduce" (opt-in via
    //     VKOP_COOP_SK_LAST / VKOP_COOP_SK).
    {MatmulRoute::kCoopmatSkLast, "coopmat_sklast", {-1, -1, -1, -1, -1, -1, -1, 0, 0}, sk_last_applies,
     sk_last_configure},
    // 4b. coopmat + split-K in-workgroup (opt-in via VKOP_COOP_INWG / _K).
    {MatmulRoute::kCoopmatInwg, "coopmat_inwg", {-1, -1, -1, -1, -1, -1, -1, 0, 0}, coopmat_inwg_applies,
     coop_inwg_configure},
    // 4c. coopmat + split-K DEPOSIT/FOLD hybrid (opt-in via VKOP_COOP_SPLITK
    //     / _FORCE). Split across grid.z + global scratch round-trip.
    {MatmulRoute::kCoopmatSplitK, "coopmat_splitk", {-1, -1, -1, -1, -1, -1, -1, 0, 0}, coopmat_splitk_applies,
     coop_splitk_configure},
    // 4d. Plain coopmat, no K split.
    {MatmulRoute::kCoopmat, "coopmat", {-1, -1, -1, -1, -1, -1, -1, 0, 0}, coopmat_applies, nullptr},
    // 4f. coopvec shared-matrix VMM (auto: device capability + shape gate).
    //     Placed above the tile rows on purpose: its gate is narrow (fp16 x
    //     transB=1, m >= 32, N/K tile-aligned) and it must reach a prefill shape
    //     before the coopmat rows that own that band. Not above the coopmat rows
    //     because it measured ~90 GB/s at m=64 against the engine's own
    //     coopmat_sklast 13-15 GB/s. The m=1 case stays on the split-K WIDE
    //     GEMV -- the m>=32 gate enforces that.
    // 4f. coopvec shared-matrix VMM. NOT reachable through this walk in
    //     practice: select_matmul() pre-empts the smart coopmat selector with
    //     coopvec_vmm_applies(), because the shape class it targets (m>=32 fp16
    //     prefill, transB=1) is exactly the one coopmat_select_smart claims
    //     before the walk runs. The row stays so matmul_route_tag() and any
    //     future walk-based reach have a home; an entrance here would only fire
    //     on a shape the pre-empt did not take, which is harmless (it means the
    //     pre-empt's gate was narrower).
    {MatmulRoute::kCoopvecVmm, "coopvec_vmm", {1, -1, -1, -1, 0, 0, -1, 0, 0}, coopvec_vmm_applies, nullptr},
    // 4g. The SwiGLU-folded sibling. Like kCoopvecVmm, in practice reached via
    //     the pre-empt in select_matmul() (the smart selector owns the m>=128
    //     fp16 prefill band), not this walk. It must sit ABOVE the coopmat rows
    //     for the same reason: a folded node that the coopmat selector claimed
    //     would compute a plain GEMM over a folded node's inputs.
    {MatmulRoute::kCoopvecSwiglu, "coopvec_swiglu", {1, -1, -1, -1, 0, 0, -1, 0, 0}, coopvec_swiglu_applies,
     nullptr},
    // 4h. The int8 coopvec W8A8 route. Above the coopmat rows because
    //     coopmat_i8 is its direct competitor and owns the same band (int8
    //     weight, m>8 prefill); measured 1.8-2.1x faster than coopmat_i8 on
    //     Thor across m=64..1024. Auto: device int8 coopvec combo + shape gate.
    {MatmulRoute::kCoopvecW8A8, "coopvec_w8a8", {-1, -1, -1, -1, 1, -1, -1, 0, 0}, coopvec_w8a8_applies, nullptr},
    // 4d-cm2. The cm2 prefill route. Same operand contract and same shape band
    //     as 4e, so the two are direct competitors; it sits FIRST only because
    //     both are opt-in (VKOP_CM2 vs VKOP_DP4A) and a run that sets both is
    //     explicitly asking to compare them. It must stay ABOVE the tile rows
    //     for the same reason 4e does: c.tiled is true for exactly these
    //     shapes, so kTiled would claim them before the flag could fire.
    {MatmulRoute::kCoopmatI8Cm2, "coopmat_i8_cm2", {-1, -1, -1, -1, -1, -1, -1, 0, 0}, coopmat_i8_cm2_applies,
     nullptr},
    // The fp16 sibling, in the same opt-in band and for the same reason: it is
    // measured-adjacent to coopmat_sklast, not yet swept. Both read
    // VKOP_CM2, so one switch turns the family on for an A/B.
    {MatmulRoute::kCoopmatF16Cm2, "coopmat_f16_cm2", {-1, -1, -1, -1, -1, -1, -1, 0, 0}, coopmat_f16_cm2_applies,
     nullptr},
    // 4e. The prefill form of the DP4A route: the same int8 x int8 gate with
    //     the 64x64 tile launch. It has to sit ABOVE the tile rows -- c.tiled
    //     is true for exactly these shapes (m > 8, byte weight), so the fp32
    //     tile would claim them first and the flag would never fire at prefill.
    //     Disjoint from the GEMV row in 6a by construction (<= 8 vs > 8 rows),
    //     so decode keeps the split-K GEMV.
    // 4e. The 128-row double-buffered form (VKOP_DP4A_TILE2). Listed first so
    //     it wins over the 64-row tile when the opt-in is set and the grid
    //     floor holds; every other int8-A shape falls to 4e1 unchanged.
    {MatmulRoute::kTiledW8A8Dp4a2, "tiled_w8a8_dp4a2",
     {-1, -1, 1, -1, 1, -1, -1, 0, 0}, tiled_w8a8_dp4a2_applies, nullptr},
    {MatmulRoute::kTiledW8A8Dp4aK32, "tiled_w8a8_dp4a_k32",
     {-1, -1, 1, -1, 1, -1, -1, 0, 0}, tiled_w8a8_dp4a_k32_applies, nullptr},
    {MatmulRoute::kTiledW8A8Dp4a, "tiled_w8a8_dp4a",
     {-1, -1, 1, -1, 1, -1, -1, 0, 0}, tiled_w8a8_dp4a_applies, nullptr},
    // 5. The shared-memory tile, split across K when the grid is too shallow.
    {MatmulRoute::kTiledKs, "tiled_ks", {-1, -1, 1, -1, -1, -1, -1, 0, 0}, tiled_ks_applies, nullptr},
    {MatmulRoute::kTiled, "tiled", {-1, -1, 1, -1, -1, -1, -1, 0, 0}, tiled_applies, nullptr},
    // 6. Split-K GEMV. The WIDE variants are per-N auto-enabled; a driver that
    //    refused their module falls through to the 4-column kernel below.
    //
    //    6a. DP4A (opt-in, VKOP_DP4A): int8 x int8 with the packed 4x8 dot
    //    product. It sits ABOVE the byte WIDE rows on purpose. Every route
    //    below it is a superset for this shape class -- WIDE auto-enables at
    //    n >= 896, so placing DP4A after it would make the flag a no-op on
    //    every shape the model actually has, and the one measurement it exists
    //    for (weights spilling out of VRAM) would never run. Its gate is
    //    narrow enough (batch*m <= 8, both dtypes int8, K < 133152, module
    //    built) that it cannot reach a tile, coopmat or fp16 shape. Default
    //    off, so this ordering only decides what happens when an operator asks
    //    for it by name.
    {MatmulRoute::kKsplitW8A8Dp4a, "ksplit_w8a8_dp4a", {0, -1, -1, 1, 1, -1, -1, 0, 0}, ksplit_w8a8_dp4a_applies,
     q_dp4a},
    {MatmulRoute::kKsplitW8Wide512, "ksplit_w8wide512",
     {-1, -1, -1, 1, 1, -1, -1, 0, 0}, ksplit_w8_wide512_applies, q_byte_wide},
    {MatmulRoute::kKsplitW8Wide, "ksplit_w8wide", {-1, -1, -1, 1, 1, -1, -1, 0, 0}, ksplit_w8_wide_applies,
     q_byte_wide},
    // 4-bit WIDE, ahead of the fp16 WIDE row: both build from the -DW8_WIDE
    // module and both use an 8-column launch, so the 4-bit predicate has to be
    // reached first. fp16_wide_ok excludes weight_4bit, which keeps the two
    // from overlapping either way.
    {MatmulRoute::kKsplitW4Wide512, "ksplit_w4wide512",
     {-1, -1, -1, 1, 0, 1, -1, 0, 0}, ksplit_w4_wide512_applies, q_fp16_wide},
    {MatmulRoute::kKsplitW4Wide, "ksplit_w4wide", {-1, -1, -1, 1, 0, 1, -1, 0, 0}, ksplit_w4_wide_applies,
     q_fp16_wide},
    {MatmulRoute::kKsplitWide512, "ksplit_wide512", {-1, -1, -1, 1, -1, -1, -1, 0, 0}, ksplit_wide512_applies,
     q_fp16_wide},
    {MatmulRoute::kKsplitWide, "ksplit_wide", {-1, -1, -1, 1, -1, -1, -1, 0, 0}, ksplit_wide_applies, q_fp16_wide},
    {MatmulRoute::kKsplit512, "ksplit512", {-1, -1, -1, 1, -1, -1, -1, 0, 0}, ksplit_512_applies, q_plain},
    {MatmulRoute::kKsplit, "ksplit", {-1, -1, -1, 1, -1, -1, -1, 0, 0}, ksplit_applies, q_plain},
    // 7. Column-parallel fallbacks, one kernel per (dtype, N parity) pair.
    {MatmulRoute::kQuad4, "quad4", {-1, 1, -1, -1, -1, -1, -1, 0, 0}, quad4_applies, nullptr},
    {MatmulRoute::kFusedFp16, "fused_fp16", {-1, 1, -1, -1, -1, -1, -1, 0, 0}, fused_applies, nullptr},
    {MatmulRoute::kReducePack, "reduce_pack", {-1, 0, -1, -1, -1, -1, -1, 0, 0}, reduce_pack_applies, nullptr},
    {MatmulRoute::kReduce, "reduce", {-1, -1, -1, -1, -1, -1, -1, 0, 0}, reduce_applies, nullptr},
};

// --------------------------------------------------------------------------
// Cooperative-matrix smart selector. Replaces the old fixed-order rule-table
// walk for the four coopmat variants with a two-stage heuristic:
//   1. Tile/BM/BN selection — pure shape heuristic, no hardware order
//      assumptions. "Floor by divides, then waste."
//   2. K-split (cs) decision — parallelism-driven, min viable cs rather
//      than max cs. cs==1 short-circuits to plain coopmat.
//   3.形态选择 — cs>1 时才进 SkLast / SplitK / INWG 顺序。INWG
//      硬禁用（host 未 wiring）自动跳过。
//
// If this function returns an empty plan (route == kReduce), the caller
// falls back to the original rule-table walk below. That preserves every
// non-coopmat route (attn_softmax, down_act_fold, i8 coopmat, tiled, etc.)
// exactly as before.
// --------------------------------------------------------------------------

static int sm_estimate(const DeviceTraits &t) {
    // Env override wins. Cached: select_matmul() runs on every MatMul record.
    static const int env_sm = [] {
        const char *e = std::getenv("VKOP_SM_ESTIMATE");
        return e ? std::atoi(e) : 0;
    }();
    if (env_sm > 0) return env_sm;
    // A driver-reported SM count (VK_NV_shader_sm_builtins) beats the vendor
    // guess: b3 48, L20 92, Thor 20 -- the table below only knows one Ada-like
    // number per vendor.
    if (t.sm_count > 0) return static_cast<int>(t.sm_count);
    // Vendor_id-based table. Intel ARL ~8, NVIDIA Ada ~48.
    switch (t.vendor_id) {
    case 0x8086: return 8;   // Intel Arc / UHD / Iris Xe
    case 0x10DE: return 48;  // NVIDIA Ada Lovelace
    case 0x1002: return 32;  // AMD RDNA (conservative)
    default:     return 16;  // Generic conservative default
    }
}

// Tile candidate — BM/BN pair + shape metrics used by the selector.
struct TileCandidate {
    int bm;
    int bn;
    long work;
    double waste_m;
    double waste_n;
};

static TileCandidate make_tc(int m, int n, int batch, int bm, int bn) {
    long wm = up_div(m, bm);
    long wn = up_div(n, bn);
    double wm_frac = (double)(wm * bm - m) / (double)m;
    double wn_frac = (double)(wn * bn - n) / (double)n;
    return TileCandidate{bm, bn, wm * wn * batch, wm_frac, wn_frac};
}

static const char *kReasonPlain =
    "plain coopmat: cs=1 (parallelism saturated or K too shallow for K-split)";
static const char *kReasonSkLast =
    "coopmat SkLast: cs>1, N even, parallelism-driven K-split, grid.z parallel";

// Main entry point. Returns an empty plan (route=kReduce) if coopmat should
// fall through to the original rule table.
static MatmulPlan coopmat_select_smart(Ctx &c) {
    // Gate 0: basic coopmat applicability — same as the existing rule.
    if (!coopmat_applies(c)) {
        return {};  // fall through
    }
    const MatmulShape &s = *c.s;
    const DeviceTraits &t = *c.dev;

    // --- Stage 1: SM estimate + parallelism target ---
    const int sm = sm_estimate(t);
    const int target = sm * 2;

    // --- Stage 2: BM/BN tile selection ---
    // The hardware-listed fp16 shape drives the candidate set. ARL has
    // 8x8x16; Ada has 16x16x16 + 16x8x16 + 16x8x8. The BM/BN workgroup tile
    // depends on which shape we'll dispatch — but since we always probe
    // kFp16Modules (largest-shape-first, archive+driver must have it), we
    // use coop_bm/coop_bn from availability as the "actual BM/BN this op
    // has modules for". Fall back to per-shape static pairs if zero.
    std::vector<TileCandidate> candidates;
    const bool have_16 = t.coopmat_fp16_16x16x16 || t.coopmat_nv_fp16_16x16x16;
    const bool have_arl = t.coopmat_fp16_8x8x16;

    if (have_16) {
        if (t.coopmat_nv) {
            // Legacy NV backend: the NV shader family ships the 16x16x16
            // (32x64) and 16x8x16 (32x32) workgroup footprints only. Offering
            // the KHR ACC 64x128 size here would make the selector name a
            // tile no NV module has, so dispatch would log a miss and fall
            // back to 32x64 anyway.
            candidates.push_back(make_tc(s.m, s.n, s.batch, 32, 64));
            candidates.push_back(make_tc(s.m, s.n, s.batch, 32, 32));
        } else {
            // Ada: BM/BN = {32x64 (SG2xSG4 ACC1x1), 32x32 (SG2xSG4 half-width),
            //                64x128 (SG2xSG4 ACC2x2), 32x64 16x8x16 variant}
            candidates.push_back(make_tc(s.m, s.n, s.batch, 32, 64));
            candidates.push_back(make_tc(s.m, s.n, s.batch, 32, 32));
            candidates.push_back(make_tc(s.m, s.n, s.batch, 64, 128));
            candidates.push_back(make_tc(s.m, s.n, s.batch, 32, 32));  // 16x8x16 same footprint
        }
    }
    if (have_arl) {
        // ARL: BM/BN = {16x32 (default), 8x64 (SG1xSG8), 32x16 (SG4xSG2),
        //                64x8 (SG8xSG1)}
        candidates.push_back(make_tc(s.m, s.n, s.batch, 16, 32));
        candidates.push_back(make_tc(s.m, s.n, s.batch, 8, 64));
        candidates.push_back(make_tc(s.m, s.n, s.batch, 32, 16));
        candidates.push_back(make_tc(s.m, s.n, s.batch, 64, 8));
    }
    if (candidates.empty()) {
        return {};
    }

    // Pick tile by strict priority order (from Step C spec):
    //   1. Divide-first: candidates with N%BN==0 preferred, among those
    //      choose lowest (waste_m + waste_n).
    //   2. M≈N: pick more square (BM≈BN) if shapes are near-square.
    //   3. Degenerate M==1: lock BM=8/BN=64 (SG1xSG8).
    //   4. Tiebreak: largest BN for wide-N benefit.
    TileCandidate best = candidates.front();
    if (s.m == 1 && have_arl) {
        // Degenerate M==1: force SG1xSG8 (BM8xBN64) from ARL set.
        for (auto &tc : candidates) {
            if (tc.bm == 8 && tc.bn == 64) { best = tc; break; }
        }
    } else {
        // Filter: candidates where N%BN==0 (no N-waste from row masking).
        std::vector<TileCandidate> div_candidates;
        for (auto &tc : candidates) {
            if (s.n % tc.bn == 0) div_candidates.push_back(tc);
        }
        std::vector<TileCandidate> &pool =
            div_candidates.empty() ? candidates : div_candidates;

        // Minimize total waste (waste_m + waste_n).
        double best_waste = 1e9;
        for (auto &tc : pool) {
            double w = tc.waste_m + tc.waste_n;
            if (w < best_waste - 1e-6 ||
                (std::abs(w - best_waste) < 1e-6 && tc.work < best.work - 1)) {
                best_waste = w;
                best = tc;
            } else if (std::abs(w - best_waste) < 1e-6 &&
                       std::abs(tc.work - best.work) < 2 && tc.bn > best.bn) {
                best = tc;  // tiebreak: wider BN
            }
        }
    }

    // --- Stage 3: cs decision (split-K depth) ---
    long w = best.work;
    int cs = 1;
    if (w < target) {
        // Need K-split. cs must satisfy (a) W*cs >= target, (b) K/cs >= 2*K_BLOCK
        // (min 2 MMA tiles per slice — K_BLOCK depends on the shape we'll use;
        // use max(16, device-listed K) as floor).
        int k_block_min = have_16 ? 16 : 16;  // both ARL & Ada fp16 K=16
        int min_k_per_slice = 2 * k_block_min;  // 32
        for (int try_cs : {2, 4, 8}) {
            if (try_cs * w >= target && s.k >= min_k_per_slice * try_cs &&
                (s.k % (try_cs * k_block_min) == 0 ||
                 s.k - (s.k / (try_cs * k_block_min)) * try_cs * k_block_min >= 32)) {
                // K/cs divides cleanly OR remainder still >= 32 (one MMA row
                // beyond the last aligned tile). Pick smallest viable cs.
                cs = try_cs;
                break;
            }
        }
    }

    // --- Stage 4: route + coop_split + reason + BM/BN tile ---
    MatmulPlan p;
    p.tiled = c.tiled;
    p.tiled_min_m = c.tiled_min_m;
    p.device = c.prof;
    p.coop_split = cs;
    // ks_n stays 0 — only kCoopmatSplitK / kCoopmatSkLast paths use it,
    // and we carry cs in coop_split (same as existing convention).
    p.ksplit_q = c.q;
    p.wide = c.wide;
    // Tile chosen by Stage 2. ops/MatMul dispatches coopmat routes with
    // these dimensions when set.
    p.bm = best.bm;
    p.bn = best.bn;

    if (cs == 1) {
        p.route = MatmulRoute::kCoopmat;
        p.tag = "coopmat";
        p.route_reason = kReasonPlain;
        return p;
    }

    // cs > 1 means the tile grid could not fill the device, so this shape is
    // bound for the split-K cooperative matrix -- which is the ONE form cm2
    // measurably beats (1.2-7.3x; against the non-split form above it is a wash
    // or a small loss). Take the shape here, at the decision that identifies it,
    // rather than from a rows threshold that cannot separate the two groups
    // (see DeviceProfile::coop_f16_cm2_auto for the table).
    //
    // Gated on the class having measured it, so the default behaviour is
    // unchanged and VKOP_CM2 remains the opt-in.
    if (c.prof->coop_f16_cm2_auto && coopmat_f16_cm2_applies(c)) {
        p.route = MatmulRoute::kCoopmatF16Cm2;
        p.tag = "coopmat_f16_cm2";
        p.route_reason = "cm2 replaces split-K coopmat (waves below target)";
        return p;
    }

    // cs > 1 but SplitK dispatch path in ops/Matmul.hpp is not wired
    // (kCoopmatSplitK has no dispatch branch + no pipeline init). The rule
    // table's applies() check would let it win and then dispatch would run
    // plain coopmat underneath a route tag that lies. Guard here: only emit
    // SkLast (has full dispatch wiring), or fall back to plain coopmat.
    // SkLast has only the KHR-compiled matmul_coop16_sklast* modules; the NV
    // backend must stay on plain coopmat when it cannot fill the grid (the
    // plain route ignores coop_split, so reset it below).
    const bool sklast_ok =
        t.coopmat &&        // KHR backend only (NV has no SkLast module)
        (s.n & 1) == 0 &&   // N even (SK_LASTBLOCK half2 epilogue needs it)
        s.k >= 32 * cs &&   // K/cs >= 32 min per-slice K for SkLast fp32 path
        !c.f->epi_bias;     // no epilogue bias (both split-K routes need this)

    if (sklast_ok) {
        p.route = MatmulRoute::kCoopmatSkLast;
        p.tag = "coopmat_sklast";
        p.route_reason = kReasonSkLast;
    } else {
        // cs>1, not SkLast-eligible, and SplitK dispatch unavailable →
        // fall back to plain coopmat. coop_split reset to 1 so dispatch
        // treats it as plain. Route reason explains the gap.
        p.coop_split = 1;
        p.route = MatmulRoute::kCoopmat;
        p.tag = "coopmat";
        p.route_reason =
            "plain coopmat (SplitK dispatch path not wired in ops/Matmul.hpp)";
    }

    return p;
}

MatmulPlan apply_rule(Ctx &c, const MatmulRule &rule) {
    if (rule.configure != nullptr) {
        rule.configure(c);
    }
    MatmulPlan p;
    p.route = rule.route;
    p.tag = rule.tag;
    p.ksplit_q = c.q;
    p.wide = c.wide;
    p.tiled = c.tiled;
    p.tiled_min_m = c.tiled_min_m;
    p.device = c.prof;
    p.ks_n = (rule.route == MatmulRoute::kTiledKs) ? c.ks_n : 0;
    // coopmat-split-K and coopmat-inwg both carry their depth in coop_split,
    // not ks_n (configure wrote it to c.ks_n, we move it here).
    p.coop_split =
        (rule.route == MatmulRoute::kCoopmatSplitK ||
         rule.route == MatmulRoute::kCoopmatInwg ||
         rule.route == MatmulRoute::kCoopmatSkLast)
            ? c.ks_n
            : 0;
    return p;
}

} // namespace

int coopvec_mblk_rung(int n, int m, int mid_min_m, int wide_min_m) {
    // Widest first: a rung is eligible when the device profile says m has
    // reached its threshold (a threshold of 0 disables the rung) and it divides
    // n exactly. Drop one rung at a time; kCoopvecMBlk is the floor and is
    // always a divisor when any rung was, so the loop returns the base rather
    // than 0 for every shape the gate admitted.
    if (wide_min_m > 0 && m >= wide_min_m && (n % kCoopvecMBlkWide) == 0) {
        return kCoopvecMBlkWide;
    }
    if (mid_min_m > 0 && m >= mid_min_m && (n % kCoopvecMBlkMid) == 0) {
        return kCoopvecMBlkMid;
    }
    if ((n % kCoopvecMBlk) == 0) {
        return kCoopvecMBlk;
    }
    return 0;
}

const char *device_class_name(DeviceClass cls) {
    switch (cls) {
    case DeviceClass::kMoltenVkAmd:
        return "moltenvk-amd";
    case DeviceClass::kMoltenVkIntel:
        return "moltenvk-intel";
    case DeviceClass::kNativeAdreno:
        return "native-adreno";
    case DeviceClass::kNativeDiscrete:
        return "native-discrete";
    case DeviceClass::kNativeMma16:
        return "native-mma16";
    case DeviceClass::kNativeUmSint8Mma:
        return "native-um-sint8-mma";
    case DeviceClass::kMoltenVkApple:
        return "moltenvk-apple";
    case DeviceClass::kNativeL20:
        return "native-l20";
    case DeviceClass::kNativeH20:
        return "native-h20";
    case DeviceClass::kGeneric:
    default:
        return "generic";
    }
}

bool device_matches(const DeviceMatch &m, const DeviceTraits &t) {
    const bool mvk = is_moltenvk(t);
    if (m.driver == DriverKind::kMoltenVk && !mvk) {
        return false;
    }
    if (m.driver == DriverKind::kOther && mvk) {
        return false;
    }
    if (m.vendor_id != kAnyId && t.vendor_id != m.vendor_id) {
        return false;
    }
    if (m.device_id != kAnyId && t.device_id != m.device_id) {
        return false;
    }
    // -1 wildcard, 0 requires false, 1 requires true.
    const auto want = [](int8_t v, bool have) { return v < 0 || (v != 0) == have; };
    if (!want(m.unified_memory, t.unified_memory)) {
        return false;
    }
    if (!want(m.coopmat, t.coopmat)) {
        return false;
    }
    if (!want(m.coopmat_fp16_8x8x16, t.coopmat_fp16_8x8x16)) {
        return false;
    }
    if (!want(m.coopmat_fp16_16x16x16, t.coopmat_fp16_16x16x16)) {
        return false;
    }
    if (!want(m.coopmat_sint8_8x8x32, t.coopmat_sint8_8x8x32)) {
        return false;
    }
    if (!want(m.coopmat_sint8_16x16x32, t.coopmat_sint8_16x16x32)) {
        return false;
    }
    if (!want(m.coopmat_sint8_any,
              t.coopmat_sint8_8x8x32 || t.coopmat_sint8_16x16x32)) {
        return false;
    }
    return true;
}

const DeviceProfile *builtin_device_profile(const std::string &name) {
    for (const DeviceProfileRow &row : kBuiltinDeviceRows) {
        if (row.profile.name == name) {
            return &row.profile;
        }
    }
    return nullptr;
}

bool device_class_from_name(const std::string &name, DeviceClass *out) {
    for (int i = 0; i < static_cast<int>(DeviceClass::kCount); ++i) {
        const DeviceClass cls = static_cast<DeviceClass>(i);
        if (name == device_class_name(cls)) {
            if (out != nullptr) {
                *out = cls;
            }
            return true;
        }
    }
    return false;
}

const DeviceProfile &device_profile_for(const DeviceTraits &traits) {
    // CSV rows are consulted first, in file order; the built-in table is the
    // fallback. Both are ordered, first match wins.
    if (const DeviceProfileTable *table = active_device_profile_table()) {
        for (const ProfileDeviceRow &row : table->rows) {
            if (device_matches(row.match, traits)) {
                return row.profile;
            }
        }
    }
    for (const DeviceProfileRow &row : kBuiltinDeviceRows) {
        if (device_matches(row.match, traits)) {
            return row.profile;
        }
    }
    // The last built-in row is all-wildcard; this is unreachable.
    return kBuiltinDeviceRows[sizeof(kBuiltinDeviceRows) /
                                  sizeof(kBuiltinDeviceRows[0]) -
                              1]
        .profile;
}

bool device_supports_apple_coop8(const DeviceTraits &traits) {
    return is_moltenvk(traits) && traits.vendor_id == 0x106B; // Apple
}

DeviceTraits device_traits_from(VulkanDevice &dev) {
    DeviceTraits t;
    // Query the driver/subgroup chain directly instead of going through
    // VulkanDevice::getProperties(): that is private and re-runs the legacy
    // tile-profile if-chain on every call. Only the physical-device handle is
    // needed, and it is public. Call once per device, cache the result.
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    driver.pNext = &subgroup;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = &driver;
    vkGetPhysicalDeviceProperties2(dev.getPhysicalDevice(), &props);

    t.vendor_id = props.properties.vendorID;
    t.device_id = props.properties.deviceID;
    t.driver_id = static_cast<uint32_t>(driver.driverID);
    t.sm_count = dev.shader_sm_count();
    t.unified_memory = dev.is_unified_memory();
    t.coopmat = dev.is_support_cooperate_matrix() &&
                dev.coopmat_supported_stages() != 0;
    t.coopmat_fp16_8x8x16 = dev.supports_coopmat_fp16_tile(8, 8, 16);
    // Legacy NV coopmat (pre-KHR drivers, e.g. L20/535): only the NV backend
    // when the KHR extension is absent. Its tile list is the NV property table
    // (checked by the NV queries), not the KHR one; expose the same trait bits
    // so the smart selector can build candidates, while keeping t.coopmat
    // (KHR) false to fence off KHR-only routes.
    t.coopmat_nv = !dev.is_support_cooperate_matrix() &&
                   dev.is_support_nv_coopmat();
    t.coopmat_nv_fp16_16x16x16 =
        t.coopmat_nv && dev.supports_nv_coopmat_fp16_tile(16, 16, 16);
    t.coopmat_nv_sint8_16x16x32 =
        t.coopmat_nv && dev.supports_nv_coopmat_sint8_tile(16, 16, 32);
    // Keep the t.coopmat_*_tile fields KHR-only too (profile matching in
    // device_matches keys on them and must keep L20 on native-l20). The smart
    // selector reads coopmat_nv_* for the NV candidate set.
    t.coopmat_fp16_16x16x16 = dev.supports_coopmat_fp16_tile(16, 16, 16);
    t.coopmat_sint8_8x8x32 = dev.supports_coopmat_sint8_tile(8, 8, 32);
    t.coopmat_sint8_16x16x32 = dev.supports_coopmat_sint8_tile(16, 16, 32);
    t.subgroup_arithmetic = dev.supportsSubgroupArithmetic();
    t.subgroup_size = subgroup.subgroupSize;
    t.max_storage_buffer_range = props.properties.limits.maxStorageBufferRange;
    // Enabled-on-the-device view of the shader-level probes; see DeviceTraits.
    const ShaderCapabilities &sc = dev.shader_caps();
    t.f32_global_atomic_add = sc.f32_global_atomic_add.enabled;
    t.f32_shared_atomic_add = sc.f32_shared_atomic_add.enabled;
    t.f16x2_global_atomic_add = sc.f16x2_global_atomic_add.enabled;
    t.shader_float16 = sc.shader_float16.enabled;
    t.storage_buffer_8bit = sc.storage_buffer_8bit.enabled;
    t.subgroup_rotate = sc.subgroup_rotate.enabled;
    t.wmem_explicit_layout = sc.wmem_explicit_layout.enabled;
    t.zero_init_wmem = sc.zero_init_wmem.enabled;
    t.shader_float8 = sc.shader_float8.enabled;
    t.shader_float8_coopmat = sc.shader_float8_coopmat.enabled;
    t.integer_dot_product_packed = dev.supports_dot_product_packed_signed();
    // VK_NV_cooperative_matrix2: both enabled halves, ANDed. See
    // DeviceTraits::coopmat2 for why the other five feature bits are not
    // consulted -- they are never enabled on the device, so a gate that read
    // them would admit a route the feature chain turned off.
    t.coopmat2 = dev.is_support_cm2_tensor_addressing() &&
                 dev.is_support_cm2_workgroup_scope();
    t.coopmat2_max_workgroup = dev.cm2_workgroup_scope_max_workgroup_size();
    // The geometry the kernel may be specialized to, from the cm2
    // flexible-dimensions table (NOT the KHR property list -- see
    // DeviceTraits::coopmat2_flex_m). Read unconditionally: the accessors
    // return 0 when nothing was enumerated, which
    // cooperative_matrix_geometry_ok() treats as "no geometry", so a device
    // without cm2 needs no separate branch.
    //
    // Keyed on the kernel's own local_size_x, because the table is per
    // workgroup size: Ada answers wg=32 with M%16 N%16 and wg=256 with
    // M%32 N%32, so reading the first row would check the wrong granularity
    // for a 256-invocation kernel.
    t.coopmat2_flex_wg = kCoopmatCm2WorkgroupSize;
    t.coopmat2_flex_m = dev.cm2_flex_m_granularity(t.coopmat2_flex_wg);
    t.coopmat2_flex_n = dev.cm2_flex_n_granularity(t.coopmat2_flex_wg);
    t.coopmat2_flex_k =
        dev.cm2_flex_k_granularity(/*sint8=*/true, t.coopmat2_flex_wg);
    t.coopmat2_flex_k_f16 =
        dev.cm2_flex_k_granularity(/*sint8=*/false, t.coopmat2_flex_wg);
    t.coopmat2_flex_max_dim = dev.cm2_flexible_max_dimension();
    t.coopmat2_int8_geometry = t.coopmat2_flex_k != 0;
    t.coopmat2_fp16_geometry = t.coopmat2_flex_k_f16 != 0;
    // VK_EXT_cooperative_matrix_maintenance1's three fragment bits, ANDed --
    // the same "enabled, not advertised" rule as coopmat2 above, and the same
    // reason: an OpCapability is module-wide, so a bit the device chain left
    // off makes the module uncreatable even though the extension enumerates.
    // NOT derived from coopmat2: see DeviceTraits::coopmat1_fragments.
    t.coopmat1_fragments = dev.is_support_cm1_fragments();
#ifdef VK_NV_cooperative_vector
    t.cooperative_vector = dev.is_support_cooperative_vector();
    // The fp16 weight-GEMV combo (Thor combo 0): F16 in/matrix/bias/result.
    // A TYPE match only -- see the DeviceTraits comment for why the property's
    // transpose bit must not gate this. The fp8 combo (14) is deliberately not
    // keyed on: it is unusable here, because fp8 matrixInterpretation requires
    // an optimal layout (VUID-10090) and this driver's InferencingOptimal
    // expands ANY type to 2 B/elem, so an "fp8" weight costs as much as fp16.
    t.coopvec_fp16 =
        sc.cooperative_vector.enabled &&
        dev.supports_coopvec_types(VK_COMPONENT_TYPE_FLOAT16_KHR,
                                   VK_COMPONENT_TYPE_FLOAT16_KHR,
                                   VK_COMPONENT_TYPE_FLOAT16_KHR,
                                   VK_COMPONENT_TYPE_FLOAT16_KHR);
    // The SINT8 x SINT8 combo (row 1): S8 in/matrix, S32 bias/result.
    t.coopvec_int8 =
        sc.cooperative_vector.enabled &&
        dev.supports_coopvec_types(VK_COMPONENT_TYPE_SINT8_KHR,
                                   VK_COMPONENT_TYPE_SINT8_KHR,
                                   VK_COMPONENT_TYPE_SINT32_KHR,
                                   VK_COMPONENT_TYPE_SINT32_KHR);
#endif
    return t;
}

const char *matmul_route_tag(MatmulRoute route) {
    switch (route) {
    case MatmulRoute::kReduce:
        return "reduce";
    case MatmulRoute::kReducePack:
        return "reduce_pack";
    case MatmulRoute::kFusedFp16:
        return "fused_fp16";
    case MatmulRoute::kQuad4:
        return "quad4";
    case MatmulRoute::kKsplit:
        return "ksplit";
    case MatmulRoute::kKsplit512:
        return "ksplit512";
    case MatmulRoute::kKsplitWide:
        return "ksplit_wide";
    case MatmulRoute::kKsplitW4Wide:
        return "ksplit_w4wide";
    case MatmulRoute::kKsplitW4Wide512:
        return "ksplit_w4wide512";
    case MatmulRoute::kKsplitWide512:
        return "ksplit_wide512";
    case MatmulRoute::kKsplitW8Wide:
        return "ksplit_w8wide";
    case MatmulRoute::kKsplitW8Wide512:
        return "ksplit_w8wide512";
    case MatmulRoute::kKsplitW8A8Dp4a:
        return "ksplit_w8a8_dp4a";
    case MatmulRoute::kTiledW8A8Dp4a:
        return "tiled_w8a8_dp4a";
    case MatmulRoute::kTiledW8A8Dp4a2:
        return "tiled_w8a8_dp4a2";
    case MatmulRoute::kTiledW8A8Dp4aK32:
        return "tiled_w8a8_dp4a_k32";
    case MatmulRoute::kCoopmatI8Cm2:
        return "coopmat_i8_cm2";
    case MatmulRoute::kCoopmatF16Cm2:
        return "coopmat_f16_cm2";
    case MatmulRoute::kTiled:
        return "tiled";
    case MatmulRoute::kTiledKs:
        return "tiled_ks";
    case MatmulRoute::kCoopmat:
        return "coopmat";
    case MatmulRoute::kCoopmatSplitK:
        return "coopmat_splitk";
    case MatmulRoute::kCoopmatInwg:
        return "coopmat_inwg";
    case MatmulRoute::kCoopmatSkLast:
        return "coopmat_sklast";
    case MatmulRoute::kCoopmatI8:
        return "coopmat_i8";
    case MatmulRoute::kCoopmatFp8:
        return "coopmat_fp8";
    case MatmulRoute::kDownActFold:
        return "down_act_gemv";
    case MatmulRoute::kAttnSoftmax:
        return "attn_softmax";
    case MatmulRoute::kCoopvecVmm:
        return "coopvec_vmm";
    case MatmulRoute::kCoopvecSwiglu:
        return "coopvec_swiglu";
    case MatmulRoute::kCoopvecW8A8:
        return "coopvec_w8a8";
    }
    return "reduce";
}

MatmulKnobs matmul_knobs_from_env() {
    MatmulKnobs k;
    if (const char *e = std::getenv("VKOP_KSPLIT_FLOOR")) {
        const int v = std::atoi(e);
        if (v >= 1) {
            k.ksplit_floor = v;
        }
    }
    if (const char *e = std::getenv("VKOP_KSPLIT_Q")) {
        const int v = std::atoi(e);
        if (v > 0) {
            k.ksplit_q = v;
        }
    }
    if (const char *e = std::getenv("VKOP_KSPLIT_WIDE")) {
        if (e[0] == '\0') {
            k.wide_force = 0;
        } else if (e[0] == '0') {
            k.wide_force = -1;
        } else {
            k.wide_force = 1;
        }
    }
    if (const char *e = std::getenv("VKOP_KSPLIT_WIDE_N")) {
        if (e[0] != '\0') {
            const int v = std::atoi(e);
            if (v >= 0) {
                k.wide_threshold_fp16 = v;
                k.wide_threshold_byte = v;
                k.wide_threshold_w4 = v;
            }
        }
    }
    if (const char *e = std::getenv("VKOP_KSPLIT512")) {
        k.ksplit512_enabled = (e[0] == '1');
        k.ksplit512_disabled = (e[0] == '0');
    }
    if (const char *e = std::getenv("VKOP_KS_N")) {
        k.ks_n_pin = std::atoi(e);
    }
    if (const char *e = std::getenv("VKOP_KS_TARGET")) {
        k.ks_target_pin = std::atoi(e);
    }
    auto flag = [](const char *name) {
        const char *e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    };
    k.tile_disabled = flag("VKOP_NO_TILE");
    k.coop_disabled = flag("VKOP_NO_COOP");
    k.coop_i8_enabled = flag("VKOP_COOP_I8");
    // Opt-in only: unset parses as false, which is the shipped default. See
    // MatmulKnobs::dp4a_enabled for why this is not auto-enabled.
    k.dp4a_enabled = flag("VKOP_DP4A");
    k.dp4a_tile2 = flag("VKOP_DP4A_TILE2");
    k.force_coop = flag("VKOP_FORCE_COOP");
    // coopvec is auto-selected (see MatmulKnobs::coopvec_disabled): the route
    // wins big at m>=32 where the engine's own coopmat_sklast gets 13-15 GB/s,
    // and the m>=32 gate already excludes the m=1 regime where the split-K WIDE
    // GEMV wins. So the default is ON; VKOP_NO_COOPVEC is the kill switch.
    k.coopvec_disabled = flag("VKOP_NO_COOPVEC");
    // The cm2 int8 route is opt-in while its shape gate is being pinned; see
    // MatmulKnobs::cm2_enabled. VKOP_NO_CM2 is a different switch: it keeps the
    // features off the device (VulkanDevice), so with it set the module cannot
    // build and this flag has nothing to select.
    k.cm2_enabled = flag("VKOP_CM2");
    k.cm2_auto_disabled = flag("VKOP_NO_CM2_AUTO");
    if (const char *e = std::getenv("VKOP_COOP_SPLITK_FORCE")) {
        const int v = std::atoi(e);
        if (v >= 0) {
            // >= 2 means "force K-split to this depth"; 0 or 1 means "off but
            // the generic opt-in flag can still enable auto-split".
            k.coop_split = v;
        }
    }
    if (k.coop_split == 0 && flag("VKOP_COOP_SPLITK")) {
        // Bare opt-in: selector picks the K depth from occupancy.
        k.coop_split = -1; // sentinel: "auto-split allowed, actual depth decided by selector"
    }
    // VKOP_COOP_INWG takes priority over VKOP_COOP_SPLITK because INWG has
    // stricter guards and is a single-dispatch variant. When both are set,
    // the route table entry for kCoopmatInwg wins (listed first), and we
    // write coop_split here so the selector uses that depth for both routes'
    // configure phases — splitK's configure ignores INWG-only guards, so
    // shapes that fail INWG's N-even guard will still fall through to splitK.
    if (const char *e = std::getenv("VKOP_COOP_INWG_K")) {
        const int v = std::atoi(e);
        if (v >= 2 && v <= 8) {
            k.coop_split = v; // force cs ∈ [2, 8]
        }
    }
    if (flag("VKOP_COOP_INWG") && k.coop_split == 0) {
        k.coop_split = -1; // auto depth
    }
    // VKOP_COOP_SK_LAST takes highest priority. Parsed last so it overwrites
    // coop_split set by SPLITK or INWG; the route table orders SkLast first,
    // so applies/configure resolve the correct depth here. When both SK_LAST
    // and INWG are set, SkLast wins the route and coop_split carries the SK
    // value; INWG's applies will see coop_split > 1 but fall through because
    // SkLast wins first — but if SK_LAST is disabled (applies false), INWG's
    // own applies will pick up that coop_split and route correctly.
    if (const char *e = std::getenv("VKOP_COOP_SK")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 8) {
            k.coop_split = v;
        }
    }
    if (flag("VKOP_COOP_SK_LAST") && k.coop_split == 0) {
        k.coop_split = -1; // auto depth
    }
    // VKOP_KERNEL_DEBUG: trace the rule walk. Purely diagnostic; the chosen
    // plan is identical with or without it.
    k.trace = flag("VKOP_KERNEL_DEBUG");
    return k;
}

namespace {
const MatmulKnobs *g_knobs_override = nullptr;
} // namespace

void set_matmul_knobs_override(const MatmulKnobs *k) { g_knobs_override = k; }

const MatmulKnobs &matmul_knobs() {
    if (g_knobs_override != nullptr) {
        return *g_knobs_override;
    }
    static const MatmulKnobs knobs = matmul_knobs_from_env();
    return knobs;
}

bool matmul_route_takes_bf16_act(MatmulRoute route) {
    switch (route) {
    case MatmulRoute::kKsplit:
    case MatmulRoute::kKsplitWide:
    // The 4-bit and byte WIDE GEMVs are the SAME -DW8_WIDE module (main()
    // branches on uPC.w4), and its bf16 handling is entirely runtime: the A
    // decode is unpackA2 (uPC.bf16 bit 1) and the store is ENC2 (bit 1), so
    // -DFP16 and -DFP16 -DBF16 compile to byte-identical SPIR-V for that entry
    // (the #ifdef BF16 blocks are the tile macros and epi_bias_at, which SPIR-V
    // DCE drops from this module). There is therefore no _bf16 key to resolve:
    // the shipped buffer_matmul_w8_wide_fp16 serves a bf16 activation as is.
    // Without these two rows a bf16-activation nf4/uint4/int8 node fell to the
    // 4-column GEMV (kKsplit) while its fp16 twin got the 8-/16-column form.
    case MatmulRoute::kKsplitW4Wide:
    case MatmulRoute::kKsplitW4Wide512:
    case MatmulRoute::kKsplitW8Wide:
    case MatmulRoute::kKsplitW8Wide512:
    case MatmulRoute::kFusedFp16:
    // The tile route covers the Apple coop8 GEMM (scaled bf16 staging), the
    // 128x128 tile and the 64x64 tile; all three decode bf16 in the _bf16
    // module.
    case MatmulRoute::kTiled:
    // Their own -DBF16 builds: buffer_matmul_tiled_ks_{split,fold}_bf16 and
    // buffer_matmul_ksplit512_bf16.
    case MatmulRoute::kTiledKs:
    case MatmulRoute::kKsplit512:
    case MatmulRoute::kKsplitWide512:
    // Odd N: the reduce kernel reads A/B through load_a/load_b and the pack
    // pass encodes bf16 (MatMulPackPC::swiglu bit 1).
    case MatmulRoute::kReducePack:
    // The fused QK^T + softmax row kernel: load_a/load_b, the bf16 mask
    // decode and an -inf-safe row max.
    case MatmulRoute::kAttnSoftmax:
        return true;
    default:
        return false;
    }
}

MatmulPlan select_matmul(const DeviceTraits &traits, const MatmulShape &shape,
                         const MatmulFeatures &features,
                         const MatmulAvailability &availability,
                         const MatmulKnobs &knobs) {
    const DeviceProfile &profile = device_profile_for(traits);
    Ctx c = make_ctx(traits, profile, shape, features, availability, knobs);
    if (features.act_bf16) {
        // No smart coopmat pass and no rule outside the bf16 set: the first
        // kept rule that applies wins, exactly as it would in the full walk.
        for (const MatmulRule &rule : kMatmulRules) {
            if (!matmul_route_takes_bf16_act(rule.route)) {
                continue;
            }
            const bool a = rule_dims_ok(rule.dims, c) && rule.applies(c);
            if (knobs.trace) {
                std::fprintf(stderr, "[ksel] bf16 rule %s -> %d\n", rule.tag,
                             a);
            }
            if (a) {
                return apply_rule(c, rule);
            }
        }
        // Nothing bf16-capable fits (odd N, ...): fall through to the full
        // table so the op can name the route it would have needed.
        MatmulFeatures plain = features;
        plain.act_bf16 = false;
        return select_matmul(traits, shape, plain, availability, knobs);
    }
    if (knobs.trace) {
        std::fprintf(stderr, "[ksel] m=%d n=%d k=%d fp16=%d weight_fp16=%d coop_split=%d force_coop=%d coopmat_av=%d\n",
                     shape.m, shape.n, shape.k, features.fp16,
                     features.weight == WeightKind::kFp16, knobs.coop_split,
                     knobs.force_coop, availability.coopmat);
    }
    // --- coopvec pre-empts the smart coopmat selector (auto, device+shape) ---
    // The smart selector owns the m>=16 fp16 prefill band (coopmat_sklast /
    // tiled), which is exactly where the coopvec VMM measured 5-7x faster. The
    // preemption records the reason in the log so bench_route's sweep prints
    // why the shape left the engine's own route. It sits before the walk and
    // before coopmat_select_smart so it actually wins the shape.
    //
    // This is auto-selected, not opt-in: coopvec_vmm_applies() already carries
    // the device capability (av->coopvec_vmm) and the shape gate, whose m>=32
    // floor excludes the m=1 regime where the route loses to WIDE GEMV.
    // VKOP_NO_COOPVEC is the kill switch.
    if (coopvec_vmm_applies(c)) {
        if (knobs.trace) {
            std::fprintf(stderr,
                         "[ksel] COOPVEC preempts smart selector m=%d n=%d k=%d\n",
                         shape.m, shape.n, shape.k);
        }
        MatmulPlan p;
        p.route = MatmulRoute::kCoopvecVmm;
        p.tag = "coopvec_vmm";
        p.device = c.prof;
        // The tile rung, from the device profile's thresholds and the shape.
        // coopvec_vmm_applies() has already proven one exists.
        p.coopvec_mblk = coopvec_mblk_rung(
            shape.n, shape.m, profile.coopvec_mblk_mid_min_m,
            profile.coopvec_mblk_wide_min_m);
        if (knobs.trace) {
            std::fprintf(stderr, "[ksel] coopvec_vmm M_BLK=%d\n",
                         p.coopvec_mblk);
        }
        return p;
    }
    // --- coopvec SwiGLU fold pre-empts the smart coopmat selector (same
    // reason as kCoopvecVmm: the smart selector owns the m>=128 prefill band
    // this route measured 2.4-2.9x faster on). The gate is the plain VMM gate
    // plus the swiglu-specific shape requirements, so a folded node the coopvec
    // kernel cannot express still falls through to the engine's own swiglu
    // routes (WIDE GEMV / coop8 / pack) unchanged.
    if (coopvec_swiglu_applies(c)) {
        if (knobs.trace) {
            std::fprintf(stderr,
                         "[ksel] COOPVEC_SWIGLU preempts smart selector "
                         "m=%d n=%d k=%d\n",
                         shape.m, shape.n, shape.k);
        }
        MatmulPlan p;
        p.route = MatmulRoute::kCoopvecSwiglu;
        p.tag = "coopvec_swiglu";
        p.device = c.prof;
        // The weight band is 2*n_up wide (interleaved gate/up); the rung is
        // chosen on that, since the kernel's grid counts weight rows. n here is
        // the folded node's INPUT width 2*n_up (MatmulShape::n is pre-fold), so
        // it is exactly the band extent coopvec_mblk_rung() must divide.
        p.coopvec_mblk = coopvec_mblk_rung(
            shape.n, shape.m, profile.coopvec_mblk_mid_min_m,
            profile.coopvec_mblk_wide_min_m);
        if (knobs.trace) {
            std::fprintf(stderr, "[ksel] coopvec_swiglu M_BLK=%d\n",
                         p.coopvec_mblk);
        }
        return p;
    }
    // --- int8 coopvec W8A8 pre-empts the smart coopmat selector ---
    // The smart selector owns the int8 weight band (it picks coopmat_i8 at every
    // m on Thor), which is exactly where this route measured 1.8-2.1x faster.
    // Same shape of pre-emption as kCoopvecVmm: the gate carries the device
    // capability (av->coopvec_w8a8) and the shape requirements, and its m>=32
    // floor keeps it out of the decode regime (where coopmat_i8 is not what the
    // smart selector picks anyway). VKOP_NO_COOPVEC is the kill switch.
    if (coopvec_w8a8_applies(c)) {
        if (knobs.trace) {
            std::fprintf(stderr,
                         "[ksel] COOPVEC_W8A8 preempts smart selector "
                         "m=%d n=%d k=%d\n",
                         shape.m, shape.n, shape.k);
        }
        MatmulPlan p;
        p.route = MatmulRoute::kCoopvecW8A8;
        p.tag = "coopvec_w8a8";
        p.device = c.prof;
        p.coopvec_mblk = coopvec_mblk_rung(
            shape.n, shape.m, profile.coopvec_mblk_mid_min_m,
            profile.coopvec_mblk_wide_min_m);
        if (knobs.trace) {
            std::fprintf(stderr, "[ksel] coopvec_w8a8 M_BLK=%d\n",
                         p.coopvec_mblk);
        }
        return p;
    }
    // --- cm2 pre-empts the coopmat smart selector -------------------------
    // The smart selector below claims the m>=16 fp16 prefill band, which is
    // exactly where coopmat_f16_cm2 wants to compete -- so its rule-table row
    // is never consulted without this. That is the same reason the coopvec
    // arms above sit here.
    //
    // Both dtypes are pre-empted from one place so a single switch (VKOP_CM2)
    // turns the family on and an A/B of "cm2 vs the shipped route" needs no
    // second flag. The int8 arm would otherwise be reachable through the table
    // (tiled_w8a8_dp4a sits above the tile rows), but routing it through the
    // same door keeps one ordering to reason about.
    if (coopmat_f16_cm2_applies(c)) {
        if (knobs.trace) {
            std::fprintf(stderr,
                         "[ksel] CM2 preempts smart selector m=%d n=%d k=%d\n",
                         shape.m, shape.n, shape.k);
        }
        MatmulPlan p;
        p.route = MatmulRoute::kCoopmatF16Cm2;
        p.tag = "coopmat_f16_cm2";
        p.device = c.prof;
        return p;
    }
    // --- Coopmat smart selector runs before the fixed-order rule table ---
    // If it produces a plan, return it directly; otherwise fall through to
    // the original walk which handles every non-coopmat route unchanged.
    MatmulPlan smart = coopmat_select_smart(c);
    if (smart.route != MatmulRoute::kReduce) {
        if (knobs.trace) {
            std::fprintf(stderr, "[ksel] SMART CHOSE %s coop_split=%d reason=%s\n",
                         smart.tag, smart.coop_split,
                         smart.route_reason ? smart.route_reason : "(none)");
        }
        return smart;
    }
    for (const MatmulRule &rule : kMatmulRules) {
        bool a = rule_dims_ok(rule.dims, c) && rule.applies(c);
        if (knobs.trace) {
            std::fprintf(stderr, "[ksel] rule %s -> %d\n", rule.tag, a);
        }
        if (a) {
            MatmulPlan p = apply_rule(c, rule);
            if (knobs.trace) {
                std::fprintf(stderr, "[ksel] CHOSE %s coop_split=%d ks_n=%d\n",
                             rule.tag, p.coop_split, p.ks_n);
            }
            return p;
        }
    }
    // The last row is unconditional; reaching this is a table bug.
    return MatmulPlan();
}

} // namespace core
} // namespace vkop
