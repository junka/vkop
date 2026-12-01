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
