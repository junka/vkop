# PPU cooperative-matrix MMA: register ABI per shape
Ground truth for `llvm.ppu.mma.*`: every entry below was verified by declaring
the intrinsic with that exact signature and having `llc -march=ppu` accept and
lower it (a wrong signature is rejected with "Intrinsic has incorrect argument
type"). Verified 2026-12-01 on gong device 3.

Notation: `R` = accumulator/result registers, `A`/`B` = input fragment
registers, `args` = total intrinsic parameters (4 = `(A,B,R,i32)`, 3 =
`(A,B,R)` with no flags word).

## STATUS: declared vs. actually selectable

The verifier accepts every signature below, but the **instruction selector**
(PPU DAG->DAG Pattern Instruction Selection) only lowers a subset. A shape in
the table that the selector rejects aborts llc with `Cannot select: intrinsic`
**as soon as the result is consumed** (stored/used) -- a dead-call test passes
and misleads. Measured on gong device 3 with a consumed result:

| shape | verifier | selector -> v.mma |
|---|---|---|
| `f32.f16.m16n16k16` | ok | **YES** |
| `f32.f16.m8n16k16`  | ok | **YES** |
| `f32.bf16.m16n16k16`| ok | **YES** |
| `f32.tf32.m16n16k8` | ok | **YES** |
| `f32.f32.m16n16k8`  | ok | **YES** |
| `f16.f16.m16n16k16` | ok | **YES** |
| `sat.i32.i8.i8.m16n16k32` | ok | **YES** |
| `sat.i32.i8.i8.m8n16k32`  | ok | **YES** |
| `f32.f16.m16n8k16`  | ok | no (Cannot select) |
| `f32.e4m3.e4m3.m16n16k32` | ok | no (Cannot select) |
| `sat.i32.i8.i8.m16n8k32`  | ok | no (Cannot select) |

Note `f16.f16.m16n16k16`, the int8 `sat.i32` shapes, and the fp8 `f16.e4m3`
shapes are selectable-vs-not as shown. The emitter's shape table enables:
- `f32.f16.m16n16k16` and `f32.f16.m8n16k16` (fp16 -> fp32)
- `i32.i8.i8.m16n16k16` (int8 -> int32)

all three verified numerically end to end on device (max abs error 0). fp8 is
NOT advertised: every fp8 shape (e4m3/e5m2, k16/k32, f16 or f32 accumulator)
is rejected by the selector with "Cannot select" even though the verifier
accepts the intrinsic and llc carries the `v.mma.f16.f8.e4m3...` asm names.

Shapes that are selectable but NOT reachable / not yet verified for reporting:
- `m16n16k8` (fp16/fp32 k8): glslc's coopmat emits only K=16 (fp16) / K=32
  (int8) tiles; the k8 intrinsic is the hardware splitting a K=16 tile, so no
  SPIR-V expresses it.
- `f16.f16.m16n16k16` (fp16 accumulator): selectable, but its per-lane
  accumulator layout is the A/B column pattern, and the store map produced
  column-permuted output on the random-data check (all-ones passed). Needs a
  verified per-element store path before reporting.
- int8 `m16n16k32`: glslc can express it, but the 4-word fragment's per-slot
  (row,col) grouping differs from k16; a slot-driven load gave wrong results
  (272 vs 528 on an all-ones probe, i.e. only half of K summed). Deferred.

## int8 fragment layout (m16n16k16, verified on device)

Each A/B i32 word packs 4 int8 bytes. With r0=l/4, t=l%4, r8=r0+8:
- A word w (w=0,1): row = r0 + 8*w, cols = 4t .. 4t+3 (K-contiguous, one row).
- B word w: rows = 4t .. 4t+3, col = r0 + 8*w (K strided one per row).
- C (i32) m16n16: same as the fp16 m16n16 accumulator map:
  j0..3=(r0, cg+4j), j4..7=(r0+8, cg+4(j-4)).

## Float accumulators (f32 result)

| intrinsic | R | A | B | args |
|---|---|---|---|---|
| `mma.f32.f16.m16n16k16` | `<8 x float>` | `<4 x i32>` | `<4 x i32>` | 4 |
| `mma.f32.f16.m16n8k16`  | `<4 x float>` | `<4 x i32>` | `<2 x i32>` | 4 |
| `mma.f32.f16.m8n16k16`  | `<4 x float>` | `<2 x i32>` | `<4 x i32>` | 4 |
| `mma.f32.f16.m16n16k8`  | `<8 x float>` | `<2 x i32>` | `<2 x i32>` | 4 |
| `mma.f32.bf16.m16n16k16`| `<8 x float>` | `<4 x i32>` | `<4 x i32>` | 4 |
| `mma.f32.bf16.m16n8k16` | `<4 x float>` | `<4 x i32>` | `<2 x i32>` | 4 |
| `mma.f32.bf16.m8n16k16` | `<4 x float>` | `<2 x i32>` | `<4 x i32>` | 4 |
| `mma.f32.tf32.m16n16k8` | `<8 x float>` | `<4 x float>` | `<4 x float>` | 4 |
| `mma.f32.f32.m16n16k8`  | `<8 x float>` | `<4 x float>` | `<4 x float>` | 4 |
| `mma.f32.e4m3.e4m3.m16n16k32` | `<8 x float>` | `<4 x i32>` | `<4 x i32>` | 4 |
| `mma.f32.e4m3.e4m3.m16n8k32`  | `<4 x float>` | `<4 x i32>` | `<2 x i32>` | 4 |

## Half/bf16 accumulators

| intrinsic | R | A | B | args |
|---|---|---|---|---|
| `mma.f16.f16.m16n16k16` | `<4 x i32>` | `<4 x i32>` | `<4 x i32>` | 4 |

## Integer accumulators (`sat.` prefix, 3 args, no flags word)

| intrinsic | R | A | B | args |
|---|---|---|---|---|
| `mma.sat.i32.i8.i8.m16n16k32` | `<8 x i32>` | `<4 x i32>` | `<4 x i32>` | 3 |
| `mma.sat.i32.i8.i8.m16n8k32`  | `<4 x i32>` | `<4 x i32>` | `<2 x i32>` | 3 |
| `mma.sat.i32.i8.i8.m8n16k32`  | `<4 x i32>` | `<2 x i32>` | `<4 x i32>` | 3 |
| `mma.sat.i32.i8.i8.m16n16k64` | `<8 x i32>` | `<4 x i32>` | `<4 x i32>` | 3 |
| `mma.sat.i32.u8.u8.m16n16k32` | `<8 x i32>` | `<4 x i32>` | `<4 x i32>` | 3 |

## Notes / patterns
- Register count follows the mma shape: `R` elements = M*N/32 (float acc) or
  M*N/32 i32 words (i32/f16 acc packed). `A`/`B` word count grows with K and
  with element width: k16 fp16 = 4 i32 (8 halves) for the big tile, 2 for the
  narrow one.
- int8 MMA carries a **`sat.` (saturating)** prefix and takes **3** arguments
  (no trailing flags i32). MATLAB-style shapes m16n8k32 / m8n16k32 map to PPU
  with **no** plain m16n16k16/k16 int8 variant (only k32 / k64 exist).
- PTX `mma.sync.m16n8k16.f16` lowers to PPU `llvm.ppu.mma.f32.f16.m8n16k16`
  (PTX m/n are swapped vs the PPU intrinsic name), so do not translate PTX
  shape names directly.
- The older 16x16x16 fp16 shape is the ONLY one the vkop ICD emitter currently
  lowers (see ppu-icd-coopmat-khr-lowering); the rest need their own fragment
  lane maps and lowering branches.
