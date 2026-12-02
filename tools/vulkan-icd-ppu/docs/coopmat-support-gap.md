# Cooperative matrix on PPU: what is reported vs. what the hardware declares

Three levels, and the gap between them is the point of this document. A shape
must clear **all three** to be usable from Vulkan, and only those are reported.

1. **Declared** — an `llvm.ppu.mma.*` intrinsic exists in the PPU SDK's llc and
   has a matching `v.mma...` asm mnemonic. Measured 2026-12-01 by dumping
   `strings llc`: 339 intrinsics total, of which **211 dense** (non-sparse), 128
   sparse/dsparse, 19 block-scaled (mx), 160 saturating variants.
2. **Lowerable** — the emitter can produce that intrinsic from SPIR-V (fragment
   register layout derived and implemented).
3. **Selectable** — the PPU **instruction selector** (DAG->DAG Pattern ISel)
   actually lowers the intrinsic to `v.mma`. This is the hard gate: the verifier
   accepts every signature, but the selector only has patterns for a subset. A
   shape the selector lacks aborts llc with `Cannot select: intrinsic ...` the
   moment the result is consumed. A dead-call test passes and LIES — always
   test with a live (stored) result.

## Currently reported (clear all three, verified numerically on device)

| shape | A/B | C/Result | intrinsic | status |
|---|---|---|---|---|
| 16x16x16 | fp16 | fp32 | `mma.f32.f16.m16n16k16` | reported, max abs err 0 |
| 8x16x16  | fp16 | fp32 | `mma.f32.f16.m8n16k16`  | reported, max abs err 0 |
| 16x16x16 | int8 | int32 | `mma.i32.i8.i8.m16n16k16` | reported, max abs err 0 |
| 16x16x32 | int8 | int32 | `mma.i32.i8.i8.m16n16k32` | reported, max abs err 0; unlocks vkop int8 coop kernel |

## Declared + lowerable + SELECTABLE, but not yet reported

These run on hardware (selector has a pattern) and the header has the
component-type enums, so they could be reported after the emitter gains a
layout + a numeric check:

| shape | A/B | C/Result | intrinsic | note |
|---|---|---|---|---|
| 16x16x8 | fp16 | fp32 | `mma.f32.f16.m16n16k8` | K=8, fp16 A words 2 |
| 16x16x8 | tf32 | fp32 | `mma.f32.tf32.m16n16k8` | needs `VK_COMPONENT_TYPE`? tf32 has no KHR enum — not reportable |
| 16x16x8 | fp32 | fp32 | `mma.f32.f32.m16n16k8` | fp32 input, reportable (FLOAT32) |
| 16x16x16 | f16 | f16 | `mma.f16.f16.m16n16k16` | fp16 accumulator; FLOAT16 all slots |
| 16x16x16 | bf16 | bf16 | `mma.bf16.bf16.m16n16k16` | bf16 — header has NO bf16 component type, not reportable |
| 16x16k* int8 | int8 | int32 | `mma.i32.i8.i8.{m16n16k32,m8n16k32,...}` | k32/k64 variants select, reportable |

## Declared but NOT selectable (backend gap, cannot report)

| family | shapes | why |
|---|---|---|
| fp8 e4m3/e5m2 | m16n16k16/k32, m16n8k16/k32 (all 4 A/B combos, f16 & f32 acc) | **Cannot select** for every one, though the asm names exist |
| fp16 m16n8k16 | m16n8k16, m16n8k8, m8n16k8 | Cannot select / no matching ABI found |
| int8 k16 m16n8 | m16n8k16, m16n8k32 | Cannot select |
| all `sat.*` dense | saturating variants | not tested per-shape; the non-sat forms are what wmma uses |
| sparse / dsparse | 128 intrinsics | structured-sparse MMA, no SPIR-V coop lowering path |
| mx / mx.scale | 19 intrinsics | block-scaled fp4/fp8, no SPIR-V coop lowering path |

## Header / extension gates (independent of the backend)

- **bf16** (`VK_COMPONENT_TYPE_BFLOAT16_KHR`): absent from every header we have
  — system 1.3.275, NDK 1.3.275, NVIDIA thor 1.3.290. It arrives with
  `VK_KHR_shader_bfloat16` (2025), newer than 1.3.290. So bf16 MMA is
  *selectable* but *not reportable* until the repo vendors a 1.4.x header.
- **tf32**: no `VkComponentTypeKHR` value exists for tf32 at all (Vulkan models
  it as FLOAT32 with a flag), so a tf32 coop config cannot be described.
- **fp8 (e4m3/e5m2)**: `VkComponentTypeKHR` has no fp8 value in 1.3.275 either;
  needs `VK_KHR_shader_float8`. Moot anyway — not selectable.

So the reportable ceiling today is **{fp16, fp32, int8, uint8}** input/accum
types. Within that: fp16→fp32 has 3 selectable shapes (1 reported + 1 more
m16n16k8), int8→int32 has several k32/k64 selectable shapes (1 reported).

## Bottom line

- Declared: 211 dense + 147 sparse/mx intrinsic families.
- Selectable by the backend: a small subset — fp16/bf16/tf32/f32 k16/k8
  m16n16, fp16 m8n16, the non-sat int8 family. NOT fp8, NOT m16n8 fp16.
- Reportable through KHR (header enums exist): fp16, fp32, int8, uint8.
- Actually reported now: 3 configs (2 fp16→fp32, 1 int8→int32), all device-verified.

The largest single gap is **fp8**: the hardware instruction + verifier accept
it, but instruction selection is unimplemented in this PPU LLVM build, so no
fp8 GEMM can run through the Vulkan path at all.

## Kernel-tile coverage (does reporting a shape actually help bench_route?)

vkop's coop kernels need specific tiles. A reported shape only helps if a
`kFp16Modules` / `kI8Modules` entry uses it AND the backend can select it:

| vkop kernel tile | key(s) | backend | reported | bench_route |
|---|---|---|---|---|
| 16x16x16 fp16 | matmul_coop16 | selectable | yes | **in use** |
| 16x8x16 fp16 | coop16_16x8x16 | Cannot select | - | unreachable |
| 8x8x16 fp16 | matmul_coop* (4 variants) | m8n8k16 SEGFAULT | - | unreachable |
| 16x16x32 int8 | coop_i8_16x16x32 | selectable | **yes** | **in use (2.4-2.9x)** |
| 16x8x32 int8 | coop_i8_16x8x32 | **Cannot select (live result)** | - | unreachable |
| 8x8x32 int8 | coop_i8 | m8n8k32 SEGFAULT | - | unreachable |
| 8x8x32 u8 | coop_u8 | not selectable (non-sat) | - | unreachable |
| 16x16x32 u8 | coop_u8_16x16x32 | sat form selectable | no (u8 input unsupported) | candidate |
| 16x8x32 u8 | coop_u8_16x8x32 | m16n8 live result likely Cannot select | - | unreachable |

Measured int8 m=64 (qwen3-2b, VKOP_COOP_I8=1) with the reported 16x16x32 tile:
k/v 360us vs 1056 tiled (2.9x), q/o 447 vs 1073 (2.4x), down 1237 vs 3232
(2.6x), lm_head 18574 vs 21050 (1.13x); gate_up 2115 vs 1960 (0.93x, slightly
slower). So unlocking the int8 tile is a broad 2-3x win on the quantized decode
projections except gate_up.

Remaining reachable-but-not-reported: int8 16x8x32 and u8 16x16x32 / 16x8x32
(the sat intrinsic selects, glslc emits the SPIR-V). Each needs its own
fragment-layout derivation + numeric check before reporting; u8 additionally
needs the emitter to accept unsigned 8-bit inputs.

## Reported set vs. what vkop's kernels use

The ICD reports exactly what the hardware can run through this emitter, not
just what vkop currently uses. Of the four reported tiles, two have a matching
vkop kernel:

- fp16 16x16x16  -> `matmul_coop16` (used)
- int8 16x16x32  -> `coop_i8_16x16x32` (used)
- fp16 8x16x16   -> **no vkop kernel entry** (kFp16Modules has 16x8x16 and
  8x8x16, not 8x16x16); reported for any other consumer, unused by vkop
- int8 16x16x16  -> **no vkop kernel entry** (kI8Modules is all K=32); reported
  for generality, unused by vkop

This is deliberate: the report reflects hardware capability, so a consumer with
a different kernel set (or a future vkop kernel) can use the extra tiles. It is
not trimmed to vkop's current kernels.
