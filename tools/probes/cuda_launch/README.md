# VK_NV_cuda_kernel_launch — feasibility and a cp.async GEMM

> **Kernel files have been pruned (2026-12-15).** Only three `.cu` files remain in
> `kernels/`: `gemm_tcgen05_2sm.cu` (the delivered tcgen05 kernel and
> the production `cuda_f16_tc` route), plus `gemm_f16_swz.cu` and `gemm_tma.cu`,
> which CMake compiles **into `vkop` itself** for the cp.async and TMA fallback
> routes. Every other `kernels/*.cu` named below was an iteration step or a
> standalone probe and has been removed from the tree — the experiment record and
> its numbers are preserved here, and each file can be recovered from git history.
> Read a filename below as "the build that produced this row", not as a file you
> can run. The two dead ends (`v22_overlap`, `v24_persist`) are described here with
> their wedge notes for the same reason: so they are not retried.

Two things live here:

1. `cuda_launch_probe.cpp` — the minimal proof that a CUDA kernel can run inside
   a Vulkan command buffer on this hardware, against vkop-style BDA buffers, with
   no CUDA context. (Verified 2026-12-10, b3 = RTX 4000 Ada, driver 620.73.04.)
2. `gemm_cpasync_kernel.cu` + `gemm_bridge_probe.cpp` — a cp.async pipelined
   fp16 GEMM, compiled to PTX, loaded through the same extension, and run
   end-to-end on device-local buffers. It reaches **54-58 TF/s** at 4096^3,
   matching the native CUDA build and beating vkop's Vulkan coopmat path
   (~40 TF/s). This is the point of the whole exercise: the MatMul ceiling on
   the Vulkan side comes from `coopMatLoad`'s synchronous gather, and cp.async's
   asynchronous global->shared pipeline is what closes it.

## Results (b3, RTX 4000 Ada)

| path | 4096^3 fp16 | note |
|---|---|---|
| cuBLAS (ceiling) | 96.4 TF/s | `cublas_baseline.cu` |
| pure-MMA (no loads) | 105-107 TF/s | `mma_peak.cu`, 8 independent accumulators |
| cp.async GEMM, native CUDA | 57.4 TF/s | `gemm_cpasync_probe.cu -DBN=128 -DWTN=32` |
| **cp.async GEMM, tuned** | **61.0 TF/s** | tile 128x256x32 wt64x64 s3 |
| **cp.async GEMM via Vulkan + PTX** | **54-58 TF/s** | `gemm_bridge_probe.cpp`, device-local |
| vkop Vulkan coopmat (prior) | ~40 TF/s | for reference |

The only thing that mattered for performance was **buffer placement**: the same
kernel run on host-visible (PCIe) buffers measured 11 TF/s. vkop tensors are
device-local, so the end-to-end number that counts is the 54-58 one.

### Tuning the gap to cuBLAS (61 vs 96)

Measured what the remaining ~35 TF/s is, and what it is not:

- **Not DRAM bandwidth.** A pure device copy runs at 303 GB/s aggregate; 96
  TF/s only needs ~150 GB/s of read traffic at this recurrence. The GEMM is at
  ~37% of achievable DRAM, nowhere near a bandwidth wall.
- **Not issue-slot contention.** ~~Warp specialization (2-6 producer warps owning
  `cp.async`, 8 consumer warps doing ldmatrix+mma, asymmetric `bar.arrive`/
  `bar.sync`) *lost*: 44 TF/s vs 61.~~ A second attempt with real mbarriers
  (`gemm_ws_probe.cu`: 4 producer warps posting
  `cp.async.mbarrier.arrive.noinc`, 8 consumer warps waiting
  `mbarrier.test_wait.parity`, zero `__syncthreads` in the K loop) beats the
  same-tile barrier probe by 14-18% (71.8 vs 62.8 at 4096^3) but **still loses
  to the shipped kernel**.

  **WS applied to the shipped kernel itself (`-DWS_PRODUCERS=2`, same source
  file, same 128x128x32 tile) loses by 69%:** 46.4 vs 80.5 TF/s at 4096^3 and
  40.1 vs 54.7 at 1024^3, paired per-round in one process (`jit_pair.cu`), both
  arms at 2 CTA/SM and 0 spills. This is the comparison that settles it -- the
  earlier probe numbers compared a 128x256 entry against the 128x128 shipped
  one, so they were never the same tile.

  Why it loses, in the order the measurements eliminated things:
  1. *Not occupancy from the extra warps.* 6 warps at `MINBLK=2` still reaches
     2 CTA/SM (168 regs, 0 spill) -- 12 warps/SM against the uniform kernel's 8.
     It loses anyway.
  2. *Not the local-memory phase array.* The probe kept `int phase[STAGES]`,
     which ptxas puts in local memory (24 B stack frame, `ld.local`/`st.local`
     inside the loop). Replacing it with a computed parity
     (`(n / STAGES) & 1`, since `test_wait.parity(bar, p)` asks whether phase p
     has COMPLETED -- verified by `mbar_sem.cu`) removed the array and the stack
     frame. No change to the gap.
  3. *Not the poll's backoff.* Redeclaring the parity wait as a bare software
     poll instead of `cp.async.wait_group` is a real structural loss: the
     uniform kernel's `DEPBAR` is a hardware scoreboard that deschedules the
     warp, while `mbarrier.test_wait` is a load-and-branch loop that stays
     eligible. 64/256/1024 ns backoff all measure the same; 4096 ns collapses
     the kernel to 17.9 TF/s, which says the consumer is *always* waiting.
  4. *It is that the consumer is always waiting.* Deepening the ring is the
     decisive probe: at `STAGES=6` the gap falls from 68% to 18% (67.4 vs 56.5).
     So the producer is not far enough ahead, and the 3-stage ring -- which is
     what the shipped tile size and smem budget allow -- cannot be made deeper
     without dropping to 1 CTA/SM.

  **Hybrid (`-DWS_BARRIER=1`) gets most of it back, still loses.** Keeping the
  split but making *every* wait hardware -- producer waits `cp.async.wait_group`
  (DEPBAR), stage-full and stage-empty are named barriers (`bar.arrive` /
  `bar.sync`, both descheduled) -- takes 4096^3 from 46.4 to 62.7 TF/s. That is
  -21% instead of -69%, so the software poll was worth ~20 points and is
  confirmed as the main cost. It still loses because the ring cannot be deep
  enough: at 5 stages WS is only 2.7% behind a 5-stage uniform arm, but a
  5-stage uniform arm is itself 14% slower than the shipped 3-stage one (80 KiB
  costs the second CTA). Note this is *not* the asymmetric-barrier attempt
  recorded above as 44 vs 61 -- that one arrived right after issue, publishing
  bytes that were still in flight; here the arrival sits after the DEPBAR.

  Conclusion: warp specialization buys a stage-granular handoff, and on this
  shape and this stage count the handoff costs more than the uniform
  `DEPBAR` + `__syncthreads` it replaces. The shipped 128x128x32 / 4-uniform-warp
  shape is already getting what WS would buy. Details and the full table:
  `docs/spirv-opt-and-ada-gemm-ceiling.md` section 2.
- **Vulkan has no equivalent, twice over (`split_barrier_probe.cpp`).** The
  obvious shader-side hope is `VK_EXT_shader_split_barrier`: the extension and
  its feature bit are both present on b3 (`splitBarrierReservedSharedMemory=0`),
  and a module using `OpControlBarrierArriveEXT`(6142) /
  `OpControlBarrierWaitEXT`(6143) runs. But it fails on both counts:
  1. *It cannot partition.* Neither op takes a thread count. The spec says
     behavior is undefined unless all invocations in `Execution` scope execute
     the same dynamic instance of it, and the escape hatches (`Subgroup` scope,
     or client-defined `Invocation` scope) do not cover a producer-warp ->
     consumer-warp handoff across subgroups. CUDA's `bar.arrive id, count`
     *declares how many participants there are*; nothing in Vulkan does.
  2. *It is slower than `barrier()`* — 10.6x at 64 sync points, 14.4x at 256
     (~1.8 us per arrive+wait pair vs ~0.11 us per `OpControlBarrier`; 256x512
     invocations, two runs each, stable to 1%). So even if a partition were
     expressible, it would not pay.

  `OpNamedBarrierInitialize`/`OpMemoryNamedBarrier` (the OpenCL-shaped answer)
  need capability `NamedBarrier`, which requires `Kernel` → unavailable in
  Vulkan. What shaders/ actually uses, `barrier()`, is the whole menu.

  Toolchain, since "does a newer glslc help" comes up: **no** (glslang only
  implemented `GL_EXT_split_barrier` in 16.5.0, 2026-07; this box has shaderc
  2023.8), but **`spirv-as` can emit these opcodes today under the INTEL
  spelling** — `SPV_EXT_split_barrier` is a promotion of
  `SPV_INTEL_split_barrier`, same 6142/6143, same operands — and the b3 driver
  runs what it produces. `SPLIT_MODULE=<path.spv>` loads such a module.
- **It is copy/mma latency hiding.** Compute-only (loads elided) = 79.5 TF/s vs
  full = 61.0 for the same tile: the global->smem pipeline costs 23% even with
  the best tile. Deeper stages do not recover it — not because they do not fit
  (see the corrected note below: the Vulkan path allows up to ~99 KiB, and a
  BK=16 4-6 stage pipeline fits 48 KiB at 2 CTA/SM), but because they do not
  help: measured 4/5/6 stages are *slower* than 3. One CTA/SM at 255 registers
  makes it irreducible without a shared-memory tile smaller than the reuse
  wants. **The mbarrier split above is the exception that proves this rule:**
  it recovers ~10 of those 18.5 TF/s (62.8 -> 72), because handing the staging
  to warps that never run an MMA lets the loads issue during compute instead of
  around it. What is left of the copy/mma cost after that is the 8192^3
  regression -- once the operands leave L2 the producer cannot stay ahead of a
  stage-granular barrier, and that needs TMA (sm_90+) to close.
- Ruled out by sweep: tile geometry (128x128/192/256/512, wt32/48/64/128), stage
  count 2-6, BK=64, 2-CTA low-register builds (`--maxrregcount=128`), and
  issuing the next tile *before* compute (late-issue is correct: 61 vs 52).

60 TF/s is 63% of cuBLAS and 1.5x the vkop Vulkan coopmat path — enough to
establish that the bridge works and pays. Closing the last 35 is not a pipeline
problem: the winner (swizzled 128x128x32, 2 CTA/SM) is at 213 registers with a
91 TF/s mma-only ceiling for its shape, so it needs fewer live operands — a
smaller accumulator tile or a register-budgeted epilogue (the cuBLAS structure)
— not more stages or more smem.

**The same ablation at the SHIPPED tile, re-measured in one clock window**
(`ablate_shipped.py`; cuBLAS bracketed the run and read 96.0-96.2 throughout):

| arm | TF/s | vs cuBLAS 96.2 |
|---|---|---|
| cuBLAS fp16 → f16 | **96.2** | — |
| shipped `vkop_gemm_f16_swz` | 81.2 | 84% |
| staging elided (`noload`) | 91.3 | 95% |
| ldmatrix elided (`noldsm`) | 93.6 | 97% |
| both elided (mma only) | **102.8** | **107%** |
| `mma_peak` issue floor | 106.7 | 111% |

**The memory-free version of this kernel beats cuBLAS.** So the gap is entirely
memory/MMA overlap, split about evenly between the staging and the smem→fragment
read (10 and 12 points), and the two overlap so poorly that removing both
gives 21.6 points rather than their sum. The knobs you would reach for are spent:
a stage is 16 KiB, so 3 stages × 2 CTAs = 96 KiB of Ada's ~99 useable — a
fourth stage breaks the second CTA; and registers are not the limit at all
(201 live, two 128-thread CTAs fit with headroom, `__launch_bounds__(, 2)` still
achieved 2 CTA/SM). What is left is the schedule *inside* the stage: how the
cp.async issue, the wait and the ldmatrix interleave with the mma — the same
conclusion the 128×256 probe reached by another route.

**One shot at that schedule, and it loses (`-DBPAIR`).** Reading the SASS killed
the "reorder the instructions" idea before it cost a build: ptxas has already
hoisted the next stage's `LDGSTS` to the top of the loop body and interleaved
every `HMMA` with the next k16's `LDSM`, so a C-level reorder is just a
suggestion it ignores. What it cannot rewrite is the *instruction count*, and
that is lopsided: B moves the same 4 KiB per warp per stage as A but in 8
`x2.trans` reads against A's 4 `x4` — twice the LDSM for the same bytes.

`ldmatrix.x4.trans` fetches two n8 groups where `x2.trans` fetches one, and
`ldsm_x4_trans_probe.cu` shows the register mapping is *swizzle-independent*:
`{r0,r1}` is always the fragment this lane addressed (lanes 0-15) and `{r2,r3}`
the one the lane 16 above it addressed (lanes 16-31), however the XOR swizzle
ordered the columns. So the pairing is expressible, and it does cut LDSM from 24
to 16 per stage per warp.

It still measures **2.0% slower** at 4096^3 (interleaved, 9 rounds, cuBLAS
bracketed at 96.0-96.5): 201 registers becomes 211, because the per-iteration
`(a0,a1)` select is new live state and B already carries an 8-entry address
table where A carries 4 coarse indices. Two traps on the way there, both worth
knowing: indexing the table with the runtime `lanehi` spilled it to local memory
(`STACK:32`, 3.7% loss), and the spill was only visible as a slowdown until
`cuobjdump -res-usage` was compared. This is the register-budget wall the
occupancy analysis predicted: at 211 registers and 2 CTA/SM there is no room to
trade instructions for state.

### Two rewrite hypotheses closed by measurement (2026-12-16)

Both came from disassembling what cuBLAS *actually launches* on b3. CUPTI shows
it is `ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_nn` out of
`libcublasLt.so.12` — not the `sm80_xmma_*` cubins in libcublas that the earlier
analysis used. Its SASS is checked in as `cbref/cublas_k.nn.sass`; the probe that
identifies it is `cbname.cu`.

Two things in that SASS looked like the explanation for 81 vs 96, and both were
implemented and benchmarked. Both are dead:

| hypothesis | change | loop instructions | measured |
|---|---|---|---|
| copy cuBLAS's load path (LDG+STS, no cp.async) | `-DLDG_STAGE=1 -DSTAGES=2` | 260 -> 226 | **-13.3%** |
| copy its instruction shape (m16n8k8, twice the HMMA) | `hmma_shape.cu` | — | **±0%** |

The second one is the important negative: `hmma_shape.cu` runs HMMA and nothing
else and measures m16n8k16 at 105.7, m16n8k8 at 103.7, and an explicit
k8-issued-twice body at 104.9 TF/s. **The two shapes have the same MAC
throughput.** cuBLAS's "1.41 instructions per HMMA" is a counting artefact of its
halved K, so the rewrite plan that followed from it (switch shape, restage B as
[N][K]) has no throughput argument behind it.

The third hypothesis — spend the 55 spare registers on a second tile of
fragments, so every LDSM is a whole tile of MMA away from its consumer — is
built as `-DFRAG_DB=1` and is the **one positive result at production
occupancy**: 228 registers, no spill, shipped 48 KiB smem, still 2 CTA/SM, and
`+0.7 %` / `+1.3 %` in two interleaved runs. Small, and it removes a cost rather
than closing the gap, but its loop is *longer* than the shipped one (265 vs 260
instructions, 2 barriers vs 1) and still faster — scheduling, not instruction
count, again.

It does not need STAGES=4: `cp.async.wait_group 0` at the shipped 3 stages
already drains the ring before the preload. Building it at 4 stages to leave a
group in flight is what produced a first measurement of -24.8 %, and an unchanged
kernel at 4 stages already loses 2.8 % — so most of that was the stage count.

Pairing it with B-fragment pairing (`-DFRAG_DB=1 -DBPAIR=1`) is the **best
configuration measured**, and the only one more than 2 % up:

| arm | loop LDSM | registers | vs shipped |
|---|---|---|---|
| shipped | 24 | 201 | — |
| `-DBPAIR=1` alone | 16 | ~211 | -2.4 % |
| `-DFRAG_DB=1` alone | 24 | 228 | +1.3 % |
| **both** | **16** | **228** | **+2.4 % / +2.5 %** |

The combination beats the sum of its parts by a wide margin, so the two really do
complement rather than just net out. Still the shipped 48 KiB and 2 CTA/SM —
both levers spend only registers.

**Caveat worth knowing before trusting the older BPAIR4 numbers anywhere in this
file:** `BPAIR4` is inert. Its consumer `mma_f16_2` is never called, so enabling
the flag changes `colB`'s table size and nothing else — the SASS is identical. Any
`-DBPAIR4=1` measurement was an unmodified kernel. `BPAIR` (nt/nt+1) is the one
that works, because its x4.trans lands contiguously over two adjacent 2-element
arrays and feeds the plain mma wrapper.

What survives from the comparison: cuBLAS reaches 96.5 against a 106 TF/s
arithmetic-only ceiling (91%), the shipped kernel reaches 81 against the same
ceiling (76%). It is not occupancy — cuBLAS runs the same 2 CTA/SM (234 registers,
32 KiB smem) the shipped kernel does — and it is not the instruction count, which
has now been cut five different ways without moving the result. It is how well
the memory path and the MMA path overlap inside the same register and smem
budget, which is the conclusion the ablation table above reached from the other
direction.

### Decomposition of the full-kernel gap (gemm_cpasync_probe.cu)

Each mechanism elided in isolation (4096^3, tile 128x256x32 wt64x64 s3):

| variant | TF/s | what it removes |
|---|---|---|
| full | 59.8 | — |
| `-DNOLDSM` (loads on, no ldmatrix) | 79.2 | the smem read path |
| `-DNOLOAD` (ldmatrix on, no cp.async) | 79.5 | the global->smem path |
| `-DNOLDSM -DNOLOAD` (mma only) | 89.4 | both |
| pure-MMA (`mma_peak.cu`, no smem at all) | 105-107 | everything |

Read it as: loads and ldmatrix each cost ~20 TF/s *when the other is present*,
and ~10 TF/s each when both are present — i.e. they overlap well. The surprise
is that the **mma-only ceiling for this tile is only 89.4, not 107**, and it is
occupancy-bound:

| mma-only tile | regs | warps | TF/s |
|---|---|---|---|
| 128x256 wt64x64 | 138 | 8 (1 CTA) | 89.4 |
| 128x128 wt64x32 | 74 | 8 (1 CTA) | 91.4 |
| 64x128 wt64x32 | 74 | 4 | 98.8 |
| 64x64 wt64x32 | 74 | 2 | **102.7** |

So 8 warps at 211 registers (1 CTA/SM, 16.7% occupancy) cannot hide mma+load+
ldsm latency simultaneously. But the small tiles that reach 2 CTAs and the mma
ceiling lose on reuse (53-55 TF/s full), and forcing 2 CTAs onto the good tile
via `__launch_bounds__(..., 2)` spills 444 B and collapses to 24.5 TF/s.

**The binding constraint is occupancy vs tilesize, and it is a real wall on
Ada for this kernel shape**: 128x256 wants 211 regs (1 CTA); 2 CTAs needs <=128
regs which does not fit the 128 accumulators + fragments. Padding is already
optimal (SB stride 256+8 beats +0 by 13 TF/s; +16/+24 no better), so it is not
bank conflicts. The staged path to cuBLAS would be a cubin with a swizzled
layout that drops the padded stride and frees smem for stages, or an absract
epilogue that lets the accumulator tile shrink. Neither is a dispatch change.

Also confirmed there is no **tail effect** to chase: 3072 -> 61.1, 3584 -> 56.7,
4096 -> 60.7, 6656 -> 54.3, 8192 -> 54.0 TF/s — the dip at 3584 is the non-
multiple-of-grid boundary, not a systematic tail.

### Probe 2: XOR swizzle + 2 CTA/SM — 65 TF/s (gemm_swz_probe.cu)

The occupancy conclusion above says the fix is a small warp-tile (low registers)
AND a conflict-free layout that does not eat smem with padding. cuBLAS does the
latter with an XOR swizzle. Built it:

```
chunk' = (chunk & ~3) | ((chunk ^ row) & 3)     // 64-byte (4x 16B) groups
```

A 16-byte-chunk XOR within each 64-byte group of a row. Valid when the row is a
multiple of 64 B (BK, BN a multiple of 32 halfs). This makes ldmatrix reads
conflict-free with **zero padded stride**, so the whole smem budget is real.

| config | smem | regs | CTA/SM | 4096^3 |
|---|---|---|---|---|
| 128x256x32 wt64x64, padded stride (probe 1) | 81408 | 211 | 1 | 60.2 |
| 128x128x**64** swizzle, no pad | 98304 | 130 | 1 | 58.9 (plain row-major: 28.7) |
| **128x128x32 swizzle 64B, `__launch_bounds__(...,2)`** | **49152** | **126** | **2** | **64.9** |
| 128x128x32 swizzle, same tile, MINBLK=1 | 49152 | 126 | 1 | 50.4 |
| 64x64x32 swizzle, 4 CTA/SM | 24576 | 96 | 4 | 46.7 |

**64.9 TF/s = 67% of cuBLAS**, and the A/B is clean: the identical tile gets
50.4 at 1 CTA and 64.9 at 2 CTA. The swizzle is load-bearing too (58.9 swizzled
vs 28.7 plain at BK=64 — a 2x swing that padding was hiding).

So the earlier "padding compression loses" result was only true because plain
row-major without padding has brutal conflicts (40.5 TF/s). With an XOR swizzle
the compression works: 2 CTA/SM **and** conflict-free, +15 TF/s over the
best-padded big tile. This is the cuBLAS direction and it lands.

What is still not cuBLAS: the sweep shows 3-4 CTA/SM is slower (reuse drops
faster than occupancy helps: 46.7 at 64x64/4-CTA), 2 CTA/SM is the sweet spot,
and 3 stages is the best stage count (s4 at 65536 B drops to 1 CTA -> 55.4; a
BK=16 pipeline that keeps 2 CTA at 4-6 stages fits but is slower still, 54-56).
Reaching 96 needs the real cuBLAS structure — per-warp 64x64 tiles with a
register-budgeted epilogue, split-K/stream-K to fill the machine at every M —
not more tuning of this shape. But the *direction* is now confirmed: swizzle +
occupancy beats padded big-tile, 65 vs 60.

### Probe 3: per-warp 64x64 + split-K (gemm_swz_splitk.cu)

**per-warp 64x64** (4-warp CTA, 213 reg, 128 accumulators/warp, still 2 CTA/SM
because 4x213x32x2 = 54528 < 65536): **66.8 TF/s** at 4096^3, vs 63.1 for the
64x32 warp tile. Small but real. The 8-warp variant spills 456 B -> 22.8.

**split-K** (grid.z = KS, fp32 partials + a `reduce_k` pass; KS=1 writes fp16 C
directly to avoid the round trip). It is a *targeted* fix, not a general win —
it only pays when the block grid underfills the machine. Ada: 24 SMs x 2 CTA =
48 resident blocks.

| shape | blocks (KS=1) | KS=1 | KS=2 |
|---|---|---|---|
| M=128, N=K=4096 | 32 (< 48, underfilled) | 31.9 | **48.1** (+51%) |
| M=256 | 64 (>= 48) | 53.5 | 45.0 |
| M=1024 | 256 | 63.8 | 52.3 |
| M=4096 (full) | 1024 | **65.2** | 52.9 |

At M=128 the grid is 32 blocks so half the SM slots idle; KS=2 -> 64 blocks
fills them, +51%. At M>=256 the grid already fills and split-K only adds the
partial/reduce cost (-15 to -20%). So the router should enable KS=2 (or 4) only
when `(N/BN)*(M/BM) < 2*num_SMs` — i.e. the tall-N skinny-M lm_head shape,
which is exactly where vkop's coopmat path was weak anyway.

Honest ceiling: 66-67 TF/s (69% of cuBLAS) is where this kernel family tops out.
The remaining 30 needs the parts I did not build — a register-budgeted 64x64
epilogue and stream-K (work-stealing K across the whole grid, not a fixed
KS slice). Those are a rewrite of the producer/consumer structure, not a probe.

## Wired into the engine (core/CudaBridge, ops/Matmul.hpp)

The probe kernel is now a shipped MatMul route. Anatomy:

- `tools/probes/cuda_launch/kernels/gemm_f16_swz.cu` — the device-only source
  (the probe harness stripped; entries renamed `vkop_gemm_f16_swz` /
  `vkop_gemm_bf16_swz` / the quantized arms; the legacy `vkop_gemm_*_red`
  entries are kept in the PTX but nothing dispatches them any more). CMake compiles it to PTX at build time (nvcc, arch
  `VKOP_CUDA_ARCH`, default sm_89) and `tools/ptx_to_header.py` embeds it as a
  C header, so no CUDA runtime is linked — the PTX is the artifact, the driver
  JITs it. Gated by `-DVKOP_CUDA_BRIDGE=ON` (needs nvcc at configure time);
  off (default) leaves the header's stubs, exactly like MetalBridge. A second
  kernel, `kernels/gemm_tma.cu`, is compiled the same way against
  `VKOP_CUDA_ARCH_TMA` (defaults to `VKOP_CUDA_ARCH`) and embedded beside it;
  see "TMA staging" below.
- `core/CudaBridge.{hpp,cpp}` — `supported()` (device has one of the two
  extensions that load a CUDA module, and the module compiled),
  `gemm_f16_eligible(M,N,K,ks)` (the 128x128x32 geometry contract), and
  `gemm_f16()`, which records the launch(es) into the op's own VkCommandBuffer.
  Unlike MetalBridge there is no foreign queue or semaphore handoff: the launch
  records into the same buffer the op is already recording into. Module/function
  are created once per VkDevice and cached. **Two driver APIs are resolved
  here**: `VK_NV_cuda_kernel_launch` (`vkCreateCudaModuleNV` family, Ada-class
  x86) and its older sibling `VK_NVX_binary_import` (`vkCreateCuModuleNVX`
  family, which Tegra/Thor exposes *instead*). `VulkanDevice` picks which and
  enables that extension; the structures differ only in type, so one launch
  path feeds both. See "Thor / Tegra" below.
- `ops/Matmul.hpp::try_cuda` — the route. Two operand families (rank-2,
  unquantized, no folded epilogue): **dense fp16/bf16** (a matched
  `(A, B, out)` 16-bit triple, no scale) and **byte weight** (fp16 A, int8 /
  fp8-e4m3 / fp8-e5m2 B, a per-output-column fp32 scale — the op's quantized
  contract). The dense pair additionally takes `transB == 1`, i.e. B as the
  checkpoint's `[N, K]`; the byte/4-bit arms still require `transB == 0` (no
  `[N][K]` staging in those bodies). Gated at `VKOP_CUDA_MIN_ROWS` (default 128)
  so decode keeps its GEMV. Split-K is chosen per shape by
  `cuda::gemm_f16_split_k` (`core/CudaBridge.hpp`), a pure wave-cost model
  fitted on b3 against a full ks sweep (see its comment): it picks ks=3 for
  128-256 and 512-640-row shapes, ks=1 where the tile grid already fills an
  exact wave (384/768 rows) or the K loop is short (`K/32 < 16*ks`), and
  ks=4/5 on very small grids. The slot budget is 2 CTAs/SM x the device's
  reported SM count (`VK_NV_shader_sm_builtins` shaderSMCount: 48 on b3, 92
  on L20), and `gemm_f8x8_split_k` takes the same `sm` argument (2*sm slots
  for the 128x64 and 64x64 [K][N] walks, 3*sm for the 64x64 [N][K] walk).
  `VKOP_CUDA_FULL_GRID` overrides the dense model's slot count (default
  `2*sm` = 96 on b3) for A/B runs. `VKOP_CUDA=0` turns
  the whole route off. Route tags `cuda_f16[_sk]` / `cuda_bf16[_sk]` /
  `cuda_s8[_sk]` / `cuda_e4m3[_sk]` / `cuda_e5m2[_sk]` by dtype. A separate
  **TMA arm** (dense 16-bit, `ks == 1`, `VKOP_CUDA_TMA=1`, sm_90+ builds only)
  can serve the same shape; see "TMA staging" below. It keeps the same route
  tags because it is still the fp16/bf16 dtype, not a new path.

Two things the wiring had to get right, both invisible in the probe:

1. **Split-K is a single fused launch (no reduce kernel).** Each split of an
   output tile serializes in its epilogue on a per-tile uint32 counter in
   `ws` (`splitk_wait` / `splitk_read_add` / `splitk_release` in the kernel):
   split z spins on an acquire load until z-1 released, reads the fp16/bf16
   tile already in C, adds its fp32 sum, stores back and bumps the counter;
   the last split resets it to 0. The old fp32-partials + `vkop_gemm_f16_red`
   two-launch form was slower (its partial write + reduce cost more than the
   tail wave) AND racy: two CUDA launches inside one command buffer are not
   ordered by vkCmdPipelineBarrier. The `_red` entries remain in the PTX but
   nothing dispatches them.
2. **The counter workspace is device-local and zeroed once.** `cuda_ws_` is
   `ceil(M/128)*(N/128)` uint32 words (not `ks*M*N*4` fp32), allocated
   DEVICE-LOCAL and zeroed at allocation with vkCmdFillBuffer on a one-shot
   command buffer. Because the kernel's last split resets every counter, a
   buffer zeroed once stays valid across every later launch and replay round.

**b3-validated (2026-12-10).** `bench_matmul` with `VKOP_MATMUL_ROUTE=1` picks
`cuda_f16` / `cuda_f16_sk`, and the exact-equality probe (A all-ones, B[k][j] =
wpat(j), so every output must be `K*wpat(j)` bit-exact) matches the coopmat
route on every shape tried — 4096³, 1024³, the skinny-M lm_head shapes, and the
narrow-N ones. Interleaved A/B, same binary, `VKOP_CUDA=0` to force coopmat:

| shape (M,N,K) | route (cuda) | cuda ms | coopmat ms | speedup |
|---|---|---|---|---|
| 4096,4096,4096 | cuda_f16 | 2.541 | 5.222 | **2.06x** |
| 1024,4096,4096 | cuda_f16 | 0.710 | 1.391 | **1.96x** |
| 256,4096,4096 | cuda_f16_sk | 0.318 | 0.401 | 1.26x |
| 128,2048,8192 | cuda_f16_sk | 0.152 | — | — |
| 256,2048,2048 | cuda_f16_sk | 0.123 | — | — |
| 2048,2048,512 | cuda_f16 | 0.160 | 0.191 | 1.19x |
| 1024,4096,256 | cuda_f16 | 0.122 | 0.104 | **0.85x** |

4096³ lands at **54.1 TF/s** (stable across repeats), matching the standalone
probe's 54-58 and 56% of cuBLAS, where the coopmat route sits at ~40 TF/s
(2.06x here). The one loss is K=256 (0.85x): a shallow K does not amortise the
pipeline warm-up, and both are submit-bound at that size (0.12 ms kernel on a
0.0075 ms empty submit), so the router could raise `VKOP_CUDA_MIN_ROWS` or gate
on K, but the shapes that matter (the projection GEMMs, lm_head) are deep-K.

**The wiring trap the probe could not have shown: `VKOP_CUDA_BRIDGE` must be a
PUBLIC compile definition on the `vkop` target, not PRIVATE.** `ops/Matmul.hpp`
switches on the macro to choose `core/CudaBridge.hpp`'s real declarations over
its inline stubs, and every TU that includes Matmul.hpp (`OperatorFactory`, the
benchmarks, the tests) compiles that header. As PRIVATE, libvkop carried the
real bridge while `try_cuda` in the consumer TU saw only the stubs — so
`cuda::supported()` was a constant `false`, the route never fired, and the
bench printed the *coopmat* route with no error anywhere. The b3 symptom was a
`[route] custom coopmat_f16_cm2 ...` line with `VKOP_CUDA_BRIDGE=ON` in the
build; `VKOP_CUDA_DIAG=1` (prints the declining gate) is what localised it.

Verified locally: builds with `-DVKOP_CUDA_BRIDGE=ON` and `OFF`; on a device
without the extension (Intel ARL) the route declines and every existing MatMul
route is untouched (`bench_matmul` and the MatMulTest suite route identically —
`MatMulSplitKGemvTransB` and `MatMulInt8SwigluGateUp` fail at baseline HEAD
`fc8be39` too, pre-existing ARL flakies). `MatMulTest.CudaBridgeGeometryGate`
pins the 128x128x32 eligibility contract.

### Multi-precision: bf16 beside fp16 (2026-12-10)

The kernel is now templated on the 16-bit operand type, and bf16 rides the same
body as fp16. The reason is that on the device side the two are the *same
tile*: b3's coopmat table offers fp16 and bf16 both as 16x16x16, and for a
hand-written mma kernel the geometry is byte-identical too — `mma.m16n8k16`,
the same `ldmatrix.x4` (A, `[M][K]`) and `ldmatrix.x2.trans` (B, `[K][N]`)
fragments, the same XOR swizzle, 2-byte operands. **Only the mma mnemonic
(`...f16.f16.f32` vs `...bf16.bf16.f32`) and the output conversion differ**, so
one templated body serves both (`gemm16_body<E,OUT>`); the fp16 entry's PTX is
unchanged (the reduce kernel diffs byte-identical against HEAD; the main
kernel's only delta is instruction scheduling in the pipeline tail).

`GemmF16` grew a `dtype` field (`cuda::GemmDType::kF16 | kBF16`), the module
loader creates both function pairs, and `try_cuda` accepts a matched
`(A, B, out)` triple of `kFloat16` *or* `kBFloat16` — which is exactly what the
`--act bf16` form produces (A, B and the output all bf16, nothing quantized).
Wired 2026-12-10; the `dtype_probe.cpp` correctness run on b3 (module loads,
launch, compare against a reference computed from the same rounded operands):

| shape (M,N,K) | ks | dtype | result |
|---|---|---|---|
| 256,256,128 | 1 | f16 | ok (0/2000, 2.4e-04) |
| 256,256,128 | 2 | f16 | ok (0/2000, 2.4e-04) |
| 512,512,256 | 1 | bf16 | ok (0/2000, 2.0e-03) |
| 512,512,256 | 2 | bf16 | ok (0/2000, 2.0e-03) |
| 256,256,256 | 4 | bf16 | ok (0/2000, 3.4e-03) |
| 1024,1024,512 | 1 | bf16 | ok (0/2000, 3.6e-03) |
| 128,4096,4096 | 1 | bf16 | ok (0/2000, 3.8e-03) |
| 128,4096,4096 | 8 | bf16 | ok (0/2000, 3.8e-03) |
| 128,151936,4096 | 1 | bf16 | ok (0/2000, 3.7e-03) |

bf16's worst relative error is ~4e-3 against fp16's ~2.4e-04, which is the
dtype's 8-bit mantissa, not the kernel.

**In-engine A/B (b3, 2026-12-10), `bench_matmul` with `VKOP_MATMUL_ROUTE=1`,
interleaved in one binary** (`BENCH_ACT_BF16=1` makes A/B/out all bf16;
`VKOP_CUDA=0` forces the Vulkan route). The bench's own probe — A all-ones,
B = ramp, so every output must equal `K*wpat(j)` exactly — passed on every row:

| shape (K, N) | M | fp16 cuda | fp16 coopmat | bf16 cuda | bf16 Vulkan | bf16 win |
|---|---|---|---|---|---|---|
| 4096,4096 | 4096 | 2.48 | 5.35 (2.16x) | 2.48 | 17.31 (tiled128) | **7.0x** |
| 4096,4096 | 1024 | 0.70 | 1.41 (2.02x) | 0.70 | 5.06 (tiled128) | **7.2x** |
| 4096,4096 | 256 | 0.31 | 0.40 (1.29x) | 0.32 | 1.72 (tiled128) | **5.4x** |
| 4096,4096 | 128 | 0.19 | 0.21 (1.10x) | 0.19 | 0.94 (tiled128) | **4.8x** |
| 4096,2048 | 1024 | 0.37 | 0.71 (1.94x) | 0.37 | 2.58 (tiled128) | **7.0x** |
| 4096,2048 | 128 | 0.09 | 0.16 (1.72x) | 0.09 | 0.88 (tiled_ks) | **9.6x** |

The bf16 win is far larger than fp16's because the Vulkan side has **no coopmat
route for bf16 activations** — it falls all the way to the scalar `tiled128`
tile (17.3 ms vs fp16-coopmat's 5.35 at 4096³). The bridge runs bf16 at *fp16
speed* (the same kernel, the same tile), so it lands 4.8-9.6x ahead of what the
engine does without it. fp16 is unregressed: same routes, same times as the
2026-12-10 table above.


### Byte weights (int8 / fp8-e4m3 / fp8-e5m2), 2026-12-10

The 8-bit family, and why it is *not* an 8-bit mma. The op hands the bridge a
**quantized weight**, not a dense 8-bit activation: the contract is
`[A_fp16, B_byte, scale(N)]` — A is fp16, B is one byte per element `[K, N]`,
and `scale` is one fp32 per output column (`ops/Matmul.hpp:915`, and the header
of `shaders/buffer/matmul_coop_i8.comp`). So after dequantization the mma is
**still fp16 (`m16n8k16`)**, and the kernel is the fp16 body with two changes:

- B is staged as **raw bytes** (cp.async, half the fp16 traffic) and dequantized
  into the *same* XOR-swizzled fp16 tile the fp16 kernel builds — so the
  ldmatrix/mma path is byte-for-byte the fp16 one (`gemm_byte_body<FMT>`,
  `FMT` = s8 / e4m3 / e5m2). The dequant is `__int2half_rn` for s8 and the
  `cuda_fp8.h` casts for e4m3/e5m2, applied to 8 bytes -> one `uint4` per thread
  chunk.
- the per-column scale folds into the **epilogue** (one multiply per output
  element, out of the K loop), which is the whole point of separating it. Split-K
  is linear in the scale, but the scale is applied only once, by the last
  split: the quantized arms accumulate on the fp32 plane described above
  (fp16 read-add lost 2-10% on cancelled partials), and the last split runs
  `store_epi` with the scale on the summed plane. The nibble/NVFP4 and
  int8xint8 arms use the same fp32 plane.

The 8-bit mma (`m16n8k32`) is **not** used and would be the wrong tool: it needs
*both* operands 8-bit, and the activation here is fp16. (Its fragment layout is
also hostile — B wants `ldmatrix.x2` non-transposed over an `[N][K]` tile, which
forces an uncoalesced offline-transpose of a `[K][N]` weight; verified 0/128 bad
for the fp16-style `x2.trans`, and a `[K][N]` layout mis-aligns.)

smem: a byte stage is A(8K) + B_raw(4K) + B_fp16(8K) = 20 KiB, so the byte body
has its own stage knob (`BSTAGES`, default 2). The loop is a one-barrier
pipeline with NA_SLOTS_B = BSTAGES + 1 A slots (same shape as the nibble arm),
so default 2 = 3*8K + 2*4K + 2*8K = 48 KiB (the in-command-buffer route cap,
2 CTA/SM; 3 would be 72 KiB). Register use 214-216, zero spills.

**Why it matters: the shipped int8/fp8 prefill route is *scalar*.** With a byte
weight and no int8 A, the engine falls to the `tiled` fp32 kernel. The opt-in
arms (`VKOP_COOP_I8`, `VKOP_DP4A`, `VKOP_CM2`) need an **int8 A** the default
contract does not carry, so none of them touch this.

**In-engine A/B (b3, 2026-12-10), `bench_matmul` with `VKOP_MATMUL_ROUTE=1`,
`BENCH_INT8=1` (int8) / `bench_matmul_fp8` (e4m3), K=N=4096, interleaved in one
binary** (`VKOP_CUDA=0` forces the Vulkan `tiled` route). The bench's own ramp
probe passed on every row:

| shape (K, N) | M | dtype | cuda ms | `tiled` ms | speedup |
|---|---|---|---|---|---|
| 4096,4096 | 4096 | int8 | 2.986 | 26.836 | **9.0x** |
| 4096,4096 | 1024 | int8 | 0.810 | 6.955 | **8.6x** |
| 4096,4096 | 128 | int8 | 0.178 | 1.049 | **5.9x** |
| 4096,4096 | 1024 | fp8-e4m3 | 0.817 | 7.259 | **8.9x** |
| 4096,4096 | 128 | fp8-e4m3 | 0.212 | 1.151 | **5.4x** |

Against fp16 the byte weight is ~20% *slower* at the same shape (2.99 vs 2.48 ms
at 4096³) — expected: half the B traffic, but the extra dequant pass and the
20 KiB/stage budget cost more than the bytes save at this size. The point is the
9x over what the engine does *today* for a quantized weight.

`byte_probe.cpp` pins the contract (A fp16, B byte, scale fp32[N]; reference in
double from the same bytes). Correctness on b3 — 0/2000 bad on every row:

| shape (M,N,K) | ks | fmt | worst rel |
|---|---|---|---|
| 256,256,128 | 1 | s8 | 4.8e-04 |
| 256,256,128 | 2 | s8 | 4.8e-04 |
| 512,512,256 | 1 | e4m3 | 4.7e-04 |
| 512,512,256 | 2 | e4m3 | 4.7e-04 |
| 256,256,256 | 4 | e5m2 | 0 |
| 128,4096,4096 | 1 | s8 | 6.6e-04 |
| 128,4096,4096 | 8 | e4m3 | 0 |


### NVFP4 weights (E2M1 nibbles, two scale levels), 2026-12-11

The byte family's shape with two differences, both on B. The op's contract is
`[A_fp16, B_nibble, block_scale, global_scale]` (`ops/Matmul.hpp:918`):

- **B is E2M1 nibbles**, two per byte along N (element 2i in the low nibble,
  2i+1 in the high — ONNX `FLOAT4E2M1` order), `[K][N/2]` bytes. The decode is
  the 16-entry table the Vulkan kernels share; here it is arithmetic (below).
- **Two scale levels.** One fp32 for the whole tensor, and one e4m3 **byte** per
  (16-value K block, column) in a `[K/16][N]` table. Both fold into the *dequant*,
  not the epilogue: unlike the byte family's per-column scale, an NVFP4 block
  scale **varies with K**, so it has to multiply the decoded weight before the
  mma. The 16-K block boundary never straddles the BK=32 stage (32 % 16 == 0).

So B is staged as packed nibbles (`[BK][BN/2]` bytes, half the byte family's raw
stage) and dequantized into the *same* swizzled fp16 tile; the block scale is
looked up per 8-column chunk inside that dequant (`gemm_nvfp4_body`,
`deq4_8`). smem per stage = A(8K) + B_raw(2K) + B_fp16(8K) = 18 KiB (`NVSTAGES`,
default 2 = 36 KiB), plus one extra A slot (`NA_SLOTS = NVSTAGES + 1`, 8 KiB)
for the one-barrier pipeline of 2026-12-22 -> 44 KiB, plus 2 x 512 B staged
group-scale rows for the 2026-12-24 direction-2 tuning -> 45 KiB (46080 B, still
2 CTAs/SM).
The one-barrier pipeline and the int4 dequant rewrite are described under
"Packed-nibble arm: one-barrier pipeline + dequant rewrite (2026-12-22)".

**THE TRAP this cost: a `const float cb[16]` E2M1 table indexed by a per-lane
code lowers to LOCAL memory on nvcc** (161 `ld.local`/`st.local` in the PTX),
which made the whole GEMM local-memory-bound — it ran *slower* than the very
`tiled` route it replaces (2.87 vs 1.79 ms at M=1024). The fix is arithmetic:
the magnitude is `E1E0.M` with bias 1, so the fp32 fields slide directly
(`exp = (m>>1)+126`, mantissa `m&1`), `e ? norm : 0.5*m` is one `selp`, and the
sign is code bit 3. Local memory dropped to 0 and the kernel beat Vulkan by 5x+.
A per-kernel `grep -c ld.local` on the PTX is the check — this table pattern is
the same shape of bug `lowbit_decode.comp` notes for the Metal WIDE GEMV.

**In-engine A/B (b3, 2026-12-11), `bench_matmul` with `BENCH_W4=nvfp4`,
`VKOP_MATMUL_ROUTE=1`, interleaved in one binary** (`VKOP_CUDA=0` = Vulkan
`tiled`). The bench's ramp probe passed on every row (O[1]=1024, O[N-1]=-12288,
`down` 3072/-36864 — identical to `tiled`, so the decode is column-exact):

| shape (K, N) | M | cuda ms | `tiled` ms | speedup |
|---|---|---|---|---|
| 2048,2048 | 128 | 0.088 | 0.335 | **3.8x** |
| 2048,151936 | 128 | 2.722 | 16.070 | **5.9x** |
| 2048,2048 | 1024 | 0.335 | 1.785 | **5.3x** |
| 2048,151936 | 1024 | 18.44 | 94.00 | **5.1x** |
| 2048,2048 | 4096 | 1.072 | 6.828 | **6.4x** |
| 2048,6144 | 4096 | 2.979 | 18.17 | **6.1x** |

Against fp16 the NVFP4 weight is ~1.6x *slower* at the same shape (0.335 vs
0.207 ms at 1024/K=2048/N=2048) — the dequant does two scale multiplies and a
`selp` decode per element, and the halved B traffic does not repay it at these
sizes. The point is the 5-6x over what the engine does *today* for an NVFP4
weight (the scalar `tiled` fp32 kernel).

`nvfp4_probe.cpp` pins the contract (A fp16, B nibbles, block table, global
scale; reference in double from the same codes and scales). Correctness on b3 —
0/2000 bad on every row, including odd N=384 and all four split-K values:

| shape (M,N,K) | ks | worst rel |
|---|---|---|
| 256,256,128 | 1 | 6.9e-04 |
| 256,384,256 | 2 | 7.0e-04 |
| 512,512,512 | 8 | 7.2e-04 |
| 384,256,256 | 4 | 7.5e-04 |
| 128,128,64 | 1 | 6.7e-04 |


### L2 workgroup swizzle (default, band 16), 2026-12-11

Every main kernel takes a runtime `l2swiz` (band width in N tiles, 0 = the
plain row-major launch). The mapping is `vk_cooperative_matrix_perf`'s
`swizzleWorkgroup()` with `gl_WorkGroupID/gridN/gridM` -> `blockIdx/gridDim`;
band 16 is also that project's `--swizzle` default.

Why it helps: row-major launches x-fastest, so one wavefront of CTAs spans
many N tiles over few M rows. A given B column block is then read by every M
row, but evicted long before the next row arrives — B is re-read once per M
tile, a factor of the grid's M extent. Remapping a concurrent band onto a
compact `gridM x band` rectangle keeps that B block resident across the M
rows.

`GemmF16::l2swiz` carries it; `try_cuda` sets 16 for every dtype (each kernel
body has the swizzle compiled in) and `VKOP_CUDA_L2SWIZ=<n>` overrides
(0 disables, for A/B).

b3 / RTX 4000 Ada, `bench_matmul`, GPU lock held, band 0 vs 16, ms:

| dtype | K, N, M | band 0 | band 16 | |
|---|---|---|---|---|
| fp16 | 2048, 151936, 2048 | 31.44 | **23.76** | 1.32x (lm_head-like) |
| fp16 | 4096, 16384, 1024 | 3.50 | **2.60** | 1.35x |
| fp16 | 4096, 12288, 512 | 1.29 | **0.96** | 1.35x |
| fp16 | 4096, 4096, 4096 | 2.51 | 2.51 | 1.00x, B resident |
| fp16 | 4096, 2048, 32768 | 9.69 | 9.70 | 1.00x, A-heavy |
| fp16 | 2048, 4096, 128 | 0.115 | 0.118 | 0.97x |
| bf16 | (the three above) | | | 1.28–1.35x / 1.00x |
| int8 | 2048, 151936, 1024 | 15.15 | 14.33 | 1.06x (3 runs each) |
| int8 | 4096, 4096, 4096 | 2.96 | 2.99 | 0.99x |
| nvfp4 | 4096, 16384, 1024 | 3.99 | 3.89 | 1.03x |

Two measurements worth keeping:

- **Band 2 is the only width that loses.** An earlier version keyed the
  swizzle on "B does not fit L2" (a 32 MiB `cache_resident_bytes` budget) and
  defaulted to band 2; square grids then measured 27% slower (K4096 N8192
  M8192: 9.90 -> 12.59 ms). Bands 4, 8 and 16 all tie or win there (9.70,
  9.71, 9.70). So the L2-capacity gate was measuring the band width, not the
  cache — at band 16 there is no losing regime to gate on.
- **The mapping is a bijection.** Exhaustively checked over 21528
  `(gridM, gridN, band)` combinations up to 39x69x8: every tile is visited
  exactly once.

Correctness is bit-identical with the swizzle on — the probes take `l2swiz`
as a trailing argument (default 0, so recorded probe numbers stay comparable)
and report the same error either way: f16 4.76e-04, bf16 3.77e-03, s8
4.77e-04, fp8 0.00e+00, nvfp4 8.14e-04, 0/2000 bad on all.

### Plain 4-bit weights (int4 / uint4 / nf4), 2026-12-11

The other half of the 4-bit family, and the reason NVFP4's body was templated.
The op's contract is `[A_fp16, B_nibble, scale(n_groups*N)]` -- the same packed
nibbles as NVFP4 (`[K][N/2]`, element 2i low, 2i+1 high), but a **single** scale
level: one **fp32** per (K group, column) in a `[K/group][N]` row-major table
(group % 32 == 0, so one BK=32 stage never straddles a group). Only the decode
differs between the three:

- **int4**: signed nibble `[-8, 7]` (two's complement, sign-extend);
- **uint4**: unsigned `[0, 15]`, zero point 0 (scale carries absmax/15);
- **nf4**: an INDEX into the 16-value NF4 codebook (normal-distribution quantiles).

All three ride `gemm_nib_body<FMT>` -- one body, three `FMT` policies that
supply `dec()` (nibble -> float) and `scale8()` (the fp32 row -> 8 column
factors). The kernel folds the group scale into the dequant exactly like NVFP4;
since a stage's group is constant, it is a per-column multiply either way.
smem and stage count are NVFP4's (18 KiB/stage + the A slot -> 44 KiB by default). 220-221
registers, zero spills.

**The local-memory trap, second form.** NF4 needs a 16-entry codebook, and the
E2M1 fix (arithmetic, no table) does not exist for an arbitrary codebook. A
file-scope `__device__ const float k_nf4_cb[16]` indexed by a runtime code
lowers to a **`.global` constant read -- 0 `ld.local`**, whereas a function-local
`const float cb[16]` spills to local memory (5 `ld.local` in the isolation
test, the 161-op regression NVFP4 hit). Verified per kernel: all four nibble
entries (`nvfp4/int4/uint4/nf4`) report `local=0` on the built PTX.

**In-engine A/B (b3), `bench_matmul` `BENCH_W4=int4|uint4|nf4`, M=1024,
K=N=4096, interleaved (`VKOP_CUDA=0` = `tiled`).** The shipped route today is
the scalar `tiled` kernel, the same one NVFP4 replaced:

| fmt | cuda-ahead `tiled` ms | expected bridge (nvfp4 proxy) |
|---|---|---|
| int4 | 1.52 | ~0.33 |
| uint4 | 1.52 | ~0.33 |
| nf4 | 1.72 | ~0.33 |

`nib_probe.cpp` pins all four contracts (same reference harness as
`nvfp4_probe`, `fmt` and `group` as trailing args). Correctness on b3 --
0/2000 bad on every row, group 32/64/128, odd N=384, all split-K:

| fmt | group | shape (M,N,K) | ks | worst rel |
|---|---|---|---|---|
| int4 | 64 | 256,256,128 | 1 | 4.7e-04 |
| int4 | 64 | 256,384,256 | 2 | 4.8e-04 |
| uint4 | 64 | 256,256,128 | 1 | 4.7e-04 |
| uint4 | 128 | 512,512,512 | 8 | 4.7e-04 |
| nf4 | 64 | 256,256,128 | 1 | 6.8e-04 |
| nf4 | 32 | 384,256,256 | 4 | 6.6e-04 |
| nvfp4 | 16 | 256,256,128 | 1 | 6.9e-04 |

### Against cuBLAS: there is no int4 GEMM to compare to (2026-12-16)

`cublas_int4_probe.cu`. The question "does the bridge's int4 arm beat cuBLAS's
int4?" has no direct answer on this board, and the reason is structural rather
than a performance result: **int4 is not a compute type anywhere in cuBLAS**.
`CUDA_R_4I` is a storage marker with no kernel behind it (`cublasGemmEx` ->
NOT_SUPPORTED/INVALID_VALUE), and Ada's tensor core has no 4-bit MMA — the
smallest integer shape is `mma.sync.m16n8k32.s8.s8.s32`. The bridge is in
exactly the same position: `deq_nib8<FMT,E>` decodes each nibble to `E` and
scales it by its column factor, then runs the **fp16/bf16** `m16n8k16` MMA
(`gemm_f16_swz.cu:1065`, `:1196`). So both implementations treat int4 as a
storage format and compute in a 16-bit float — the comparison is like-for-like
on that axis, and the interesting number is the gap in the *decode* half.

Measured, M=1024 N=7168 K=5376 (H3 DiT), b3, min of 20, GPU lock held:

| implementation | ms | TF/s | note |
|---|---|---|---|
| cuBLAS bf16 dense (`CUBLAS_COMPUTE_32F`) | **0.886** | 89.1 | the ceiling |
| cuBLAS fp16 dense | 0.898 | 87.3 | |
| cuBLAS int8 x int8 -> s32 | 1.823 | 43.3 | requires M % 128 == 0 |
| cuBLAS int4 -> unpack kernel -> int8 GEMM | 2.193 | 36.0 | unpack alone 0.308 ms |
| **bridge `cuda_bf16` (dense)** | **1.328** | 58.0 | 67% of cuBLAS, matches the 4096^3 figure |
| **bridge `cuda_int4` (nibble decode + fp16 MMA)** | **2.050** | 37.6 | |
| bridge `cuda_nvfp4` | 2.192 | 35.1 | |
| bridge `cuda_s8` (byte weight, fp16 MMA) | 1.679 | 46.9 | |

Two things fall out of this table, and both contradict the obvious reading of
the question:

1. **The int4 arm is slower than the dense bf16 arm on the same kernel**
   (2.050 vs 1.328 ms). Every CTA re-decodes its own B tile: 4 nibbles-to-float
   converts plus 8 multiplies per 8-column chunk, over `K*BN` bytes per stage,
   while the weight traffic it saves (19.3 MB vs 77.1 MB, and a 77.1 MB read
   takes 0.233 ms at the measured 331 GB/s) is much smaller than the decode it
   adds. int4 wins only where the kernel is DRAM-bound *and* the decode is
   hidden — i.e. the low-M decode regime, which is why the shipped route there
   is `bf16_w4_coop`/WIDE GEMV, not this arm (m=128: 0.446 ms vs 0.449 ms
   dense, a wash; M=512 already 1.21 vs 0.70).

2. **A faster int8 MMA does not make a faster int8 GEMM here.** Raw issue rate
   is `m16n8k32.s8` = 212.7 TF/s vs `m16n8k16.f16` = 106.3 TF/s on this board
   (2.0x, `peak.cu`), yet cuBLAS's int8 GEMM is **half** the speed of its bf16
   one (1.823 vs 0.886 ms). cuBLAS's int8 kernels carry a 32-bit accumulator
   (`m16n8k32` yields s32, twice the epilogue traffic of an fp16 output) and its
   supported configurations are narrow: `CUBLAS_COMPUTE_32I` with an **int32**
   output is the only combination that runs (out=fp16 and compute=32F both
   return NOT_SUPPORTED), and `M % 128 == 0` is mandatory. The H3 body's real
   m=1018 misses that by 6 rows. The same trade sets the bridge's `s8x8` arm:
   it is gated to `s8x8_blocks < 96` (small grids only) and wins 2-2.9x there
   against the byte arm's split-K, but at a full grid it ties or loses — so
   "compute int4 weights as int8" is not a free 2x; it moves the cost into the
   epilogue and into the eligibility rules.

Practical upshot for H3: the body is not losing to cuBLAS on the quantization
axis — it is losing on the dense-GEMM axis (1.328 vs 0.886, the cp.async/gemm
structure the README's first section is about), and int4's decode takes another
0.72 ms on top. What the int4 arm actually buys is **memory**: 19.3 MB per
weight against 77.1 MB for dense bf16, which is the difference between H3's
DiT fitting in 20 GB and not. That is the trade, and it is worth stating
plainly: the bridge's int4 is 4x lighter and 1.5x slower than the same kernel
on dense bf16, while cuBLAS can do neither at all on sm_89 (it refuses an int4
operand outright and has no 4-bit MMA to run). Against the route it replaced
(`bf16_w4_coop`, Vulkan coopmat: 9.35 ms at this shape) it is 4.6x faster —
which is why the body went 5961 -> 1427 ms end to end — but it is not a
cuBLAS-beating number and should not be reported as one.

### cuBLAS *does* support fp8 on Ada — in exactly one shape (2026-12-16)

`cublas_fp8_probe.cu`. Unlike int4, fp8 is a real compute type here and the
hardware has it: `mma.sync.aligned.m16n8k32.f32.e4m3.e4m3.f32` assembles for
sm_89 and peaks at **203.9 TF/s** (the fp16 `m16n8k16` peak on the same probe
is 106.3). Getting cuBLAS to use it takes three specific things:

1. **`cublasLt`, not `cublasGemmEx`.** `cublasGemmEx` with `CUDA_R_8F_E4M3`
   operands returns INVALID_VALUE for every output/compute-type combination.
2. **E4M3 only.** E5M2 has no kernel in any layout (`NOT_SUPPORTED`).
3. **The TN layout only** — `TRANSA=T, TRANSB=N`. The other three sign/order
   combinations all return `NOT_SUPPORTED` from
   `cublasLtMatmulAlgoGetHeuristic`, with no scale-pointer or output-type
   variation changing that.

| M=1024 N=7168 K=5376, cublasLt, TN | ms | TF/s |
|---|---|---|
| fp16 dense (control, same harness) | 0.878 | 89.9 |
| **fp8 e4m3 -> fp16** | **0.584** | **135.0** |

Scaling across shapes, same harness, fp16 -> fp8 e4m3:

| shape | fp16 TF/s | fp8 TF/s | ratio |
|---|---|---|---|
| 1024^3 | 62.0 | 98.5 | 1.59x |
| 2048^3 | 85.8 | 131.3 | 1.53x |
| 4096^3 | 99.2 | 138.6 | 1.40x |
| H3 1024x7168x5376 | 90.7 | 134.5 | 1.48x |

So the answer to "does cuBLAS support fp8" is yes, ~1.5x faster than its own
fp16 GEMM at every shape measured. The TN constraint is the interesting part:
vkop stores the activation row-major `[M,K]` and the weight `[K,N]`, which read
as column-major is precisely A=K-major (T) and B=N-row (N) — the natural vkop
layout *is* cuBLAS's only fp8 layout. A plain `cublasGemmEx` caller holding the
same buffers would not find an algorithm at all.

**But this is cuBLAS's number, not the engine's.** The engine's shipped fp8
coopmat route is measured separately (`tools/float8_probe`, see
`fp8-coopmat-gemm-rate-measured`): on b3 at 4096^3 its MMA-only rate is 141
TF/s but the *staged GEMM* is **20.1 TF/s** — the same staging wall that caps
int8 coopmat. cuBLAS reaches 138.6 on that shape. The 6.9x between them is
staging (word-wise staging, conflict-free B stride, double buffering), not the
fp8 format; the format itself is 2x, and cuBLAS has already spent it. Do not
quote the cuBLAS fp8 rate as an engine rate.

### bf16 activation on the quantized arms (int4 / byte / nvfp4 / nf4), 2026-12-14

Every quantized arm above is `[A, B_code, scale]` with an **fp16** A and an
fp16 output; the weight is a code, so its own "type" is whatever the dequant
produces. The `--act bf16` form of a node makes A and the output **bf16**
instead, and until now no quantized arm could read it -- the byte/nibble bodies
were typed `__half` throughout (`sA`, `sB`, the dequant pack, the mma, the
epilogue). The bridge therefore declined every bf16-activation int4 node, which
is the MiniMax-H3 DiT's whole population.

The bodies are now templated on the activation/output element type `E`, exactly
as `gemm16_body<E,OUT>` already was for dense fp16/bf16:

- `sA`, `sB`, the dequant destination and `store_epi<E>` become `E`;
- the dequant pack (`deq8<E>` / `deq_nib8<FMT,E>`) uses `f2e16<E>` (fp16's
  `__float2half_rn` or bf16's `__float2bfloat16`);
- the mma picks `mma_bf16` vs `mma_f16` (`mma_e<E>`).

The fp16 instantiation is the shipped one and compiles to the same instructions
(it is `gemm_byte_body<FMT, __half>` / `gemm_nib_body<FMT, __half>`, the old
default-argument form). Seven new entries carry the bf16 form:
`vkop_gemm_{s8,e4m3,e5m2,nvfp4,int4,uint4,nf4}_bf16_swz`. The host routes them
via `GemmF16::act_bf16` -> `Module::qbf_idx`. Split-K is fused in each body's
epilogue (read-add of the previous split's tile in the SAME output element type),
so no separate reduce entry is involved.

**The engine gate had to open as well (nf4 / uint4).** A bridge arm is only
reachable if the node survives `core/Bf16Gate.cpp::bf16_int8_weight_slot`, which
runs at `Operator::onExecute` (and at `Runtime::LoadModel`) BEFORE any dispatch.
Its quantized-weight slot listed only `kInt8`/`kInt4`, so a bf16-activation nf4
or uint4 node threw `mixes bfloat16 activations with a nf4 input 1` no matter
what the CUDA and native kernels supported -- on both paths, since one gate
covers both. All three plain 4-bit formats share the `[A, W_4bit, scale fp32]`
contract, so admitting them is one predicate (`kUint4`/`kNF4` added beside
`kInt8`/`kInt4`); no payload logic changes. The native `matmul.comp` decode was
already format- and bf16-aware (`unpack_w4` / `w4_lut` / `tile_load_b_w4` /
`W4_WIDE_GROUPS`), so nothing under `shaders/` moved. `MatMulNf4WeightMatchesFp32`
and `MatMulUint4WeightMatchesFp32` are the regression tests: without the gate
change they fail on exactly that message.

**The WIDE routes needed no new build.** Opening the gate exposed a second
gap: `core/KernelSelect.cpp::matmul_route_takes_bf16_act` did not list
`kKsplitW4Wide` / `kKsplitW4Wide512` (nor the byte `kKsplitW8Wide*`), so a
bf16-activation 4-bit node fell to the 4-column GEMV at every N while its fp16
twin got the 8-column form. The obvious fix -- a `-DBF16` variant of the
`-DW8_WIDE` build -- is unnecessary: that module's whole bf16 story is the
runtime push-constant bit (`unpackA2` reads `uPC.bf16 & 2`, `ENC2` writes bit
1), and the `#ifdef BF16` blocks are the tile macros and `epi_bias_at`, which
SPIR-V DCE drops from this entry. Measured:

```
shaders/buffer/matmul.comp -DFP16 -DW8_WIDE           3c7b4c2416b818f05c3ea097b72f7afd
                           -DFP16 -DBF16 -DW8_WIDE    3c7b4c2416b818f05c3ea097b72f7afd

same file, general module (the control):
                           -DFP16                     1aed5d269924f3f0304ec889c95b5587
                           -DFP16 -DBF16              9613627eed366dcf76cd4425bea02c12
```

Byte-identical for `-DW8_WIDE`, `-DW8_WIDE -DKSPLIT512`, `-DW8_WIDE -DBDA` and
`-DW8_WIDE -DFP8_HW` (the last two on a b3 glslc that has
`GL_EXT_float_e4m3`); the general module differs, which is what makes this a
measurement and not an assumption. So the shipped `buffer_matmul_w8_wide_fp16`
and `buffer_matmul_ksplit512_w8_wide_fp16` serve a bf16 activation directly,
and the fix is the four route rows plus their `KernelSelectTest` expectations.

**Why H3 reaches it now.** An earlier analysis claimed H3's int4 weights are
`[N][K]` and the nibble arms (which stage `[K][N]` by compile-time walk) could
not read them. That is wrong: the int4 converter's
`_flip_transposed_4bit_weights` (optimizer.py) re-lays every `Transpose`-fed
`[N][K]` weight as `[K][N]` and clears `transB`, so by the time a node reaches
`MatMul` its B is `[K][N]` with `transB=0` -- the layout the nibble body already
stages. `try_bf16_w4_coop` requires `!transB_`, and the measured H3 run is
`bf16_w4_coop`, which is proof the nodes are `[K][N]`. So the bf16 A was the
only missing piece.

**Correctness (`bf16_act_probe.cu`).** Six arms (int8/e4m3/e5m2/int4/uint4/nf4)
x {M=128, M=130 tail}, each run as the bf16 build **and** the fp16 build on the
same operands: **0/12 bad** against an fp64 reference (tolerance
`rtol*|ref| + max(atol, slack*Σ|a·b|)`, the Bf16ActivationTest bar), and the
bf16 output is within tolerance of the fp16 one on every case (worst 0.79 tol).
The E-pack is exact where the code's value is a 16-bit float: over every int8
and every finite e4m3 code the bf16 pack is bit-identical to the fp16 pack, so
the arm adds no numeric change beyond the activation/output type itself.

**In-engine (b3, `bench_matmul` `BENCH_M=128 BENCH_ACT_BF16=1`, H3 DiT shapes).**
The bridge (`cuda_int4_sk`) takes over from the shipped `bf16_w4_coop`, with the
whole-row probe exact (`O[1]=K`, `O[N-1]=-K`):

| K | N | `bf16_w4_coop` | `cuda_int4` (bf16 A) | GB/s |
|---|---|---|---|---|
| 5376 | 7168 | 1.257 ms | **0.446 ms** | 15.3 -> 43.2 (**2.8x**) |
| 5376 | 5376 | 0.955 ms | **0.315 ms** | 15.1 -> 45.9 (**3.0x**) |
| 5376 | 28672 | 4.884 ms | **1.283 ms** | 15.8 -> 60.1 (**3.8x**) |

The bf16 path runs at fp16 speed (0.446 vs 0.441 ms on the same shape), as it
should -- the mma throughput and bytes are identical. The int8-weight byte arm
under a bf16 activation likewise moves from `tiled` to `cuda_s8_sk` (95 GB/s),
and the dense bf16 pair is unchanged (`cuda_bf16_sk`).

Note this is a **prefill** win gated by `min_rows` (128 rows, `rows = batch*m`);
a decode step (m=1) still declines the bridge and keeps `bf16_w4_coop`, as
before. The H3 DiT's 2050-row and 672-row rounds reach it now that the M
remainder is handled (see the M-remainder section above).

### int8 x int8 (W8A8) GEMM, 2026-12-14


The byte arm's mma is fp16: it dequantizes a quantized WEIGHT and keeps an fp16
activation. This is the other contract -- the graph's own int8 activation times
an int8 weight, `mma.m16n8k32.s32.s8.s8.s32` -- so both operands cost one byte
and the tensor cores run at their int8 rate. The scale is linear, so the
per-tensor `a_scale` and the per-column weight scale both fold into the
epilogue and split-K's fp32 partials go through the existing reduce.

`gemm_s8x8_body` / entry `vkop_gemm_s8x8_swz` (12 params, `a_scale` by value).
Same 128x128 tile / 64x64 warp / BK=32 / 3 stages as the fp16 body, because
m16n8k32 covers 32 K per instruction. Operand staging is *simpler* than the
byte arm's: a 16-byte int8 chunk of A is `(m, khalf)` and of B `[N, K]` is
`(n, khalf)`, so both cp.async straight into a plane and ldmatrix reads them at
16-byte strides with no swizzle. 8 KiB per stage -> 24 KiB for three, i.e. two
CTAs/SM on a 48 KiB-class device.

**B must be `[N, K]`.** The `[K][N]` form needs a shared->shared byte transpose
(what the scratch prototype used), which costs 2x; the checkpoint layout is the
fast path, so this arm is gated on `transB == 1` (same as the fp16 `_tb` arm).
That gate is load-bearing, not a tuning choice: the kernel addresses B as
`B[n*K + k]`, so a `[K][N]` weight would return a wrong answer with no error --
it is refused, never staged. The converter does not emit that yet --
`W8A8ActivationFold` refuses `transB != 0` and `KnWeightLayout` re-lays byte
weights to `[K, N]` -- so today the kernel is reachable from `bench_route
--weight int8 --w8a8 --transb`; the converter change is the follow-up. The arm
is also opt-in on `VKOP_CUDA_W8A8`: on Ada the same nodes have a measured
winner in cm2/dp4a, and enabling this by default would move them unmeasured.

Correctness (b3, CPU reference in double, scales folded): 11 shapes incl. odd
tile counts, K=160/224, and ks=1/2/4/8 -- 0 bad on all (worst rel 4.9e-04, fp16
output rounding; ks=8 5.0e-03 from summing eight fp32 partials).

Speed vs the shipped byte arm, pure kernel, min of 10-30 launches, band 16:

| shape | s8_w fp16A | s8x8 | ratio |
|---|---|---|---|
| 128x1024x2048 | 0.080 | 0.034 | **2.4x** |
| 128x2048x2048 | 0.081 | 0.035 | **2.3x** |
| 128x2048x6144 | 0.234 | 0.086 | **2.7x** |
| 128x4096x4096 | 0.158 | 0.070 | **2.3x** |
| 512x1024x2048 | 0.081 | 0.040 | **2.0x** |
| 512x2048x2048 | 0.089 | 0.075 | 1.19x |
| 4096x4096x4096 | 2.009 | 1.862 | 1.08x |
| 128x12288x2048 | 0.091 | 0.113 | 0.81x |
| 512x151936x2048 | 4.602 | 4.630 | 1.00x |

The band is the **grid fill**, not N: at `(N/128)*(M/128) < 96` the shipped arm
is latency-bound and the engine compensates with a split-K reduce, which the
int8 mma does not need -- so the engine-applied comparison is 2.2-2.9x
(256x2048 0.093 vs 0.041, 128x4096x4096 0.125 vs 0.068). At a full grid the
picture is mixed rather than a tie: the int8 arm trades 2x mma rate for 2x the
B bytes per output tile, so it wins where A is reused (2048x4096x4096 0.92 vs
1.03, 1024x4096x8192 0.96 vs 1.08, 256x4096 0.075 vs 0.090) and loses where
the tile is N-narrow and A-light (512x6144 0.206 vs 0.176, 1024x4096x1024 0.17
vs 0.136). `try_cuda` therefore takes the small-grid band and leaves the full
grid to the shipped arms.

**In-engine (b3, `bench_route --weight int8 --w8a8 --transb`, m=128, min of
samples, err vs fp32 reference):**

| shape | s8x8 on | s8x8 off (selector) | speedup | err on/off |
|---|---|---|---|---|
| 2048x1024 | 45.0 us `cuda_s8x8` | 132.8 us `coopvec_w8a8` | **3.0x** | 2.9e-03 / 2.9e-03 |
| 2048x2048 | 53.2 us `cuda_s8x8` | 206.3 us `coopvec_w8a8` | **3.9x** | 3.0e-03 / 2.6e-03 |
| 2048x4096 | 91.3 us `cuda_s8x8` | 360.3 us `coopvec_w8a8` | **3.9x** | 3.3e-03 / 3.3e-03 |

Against the fp32 tile the same runs are 254.9 / 372.1 / 558.9 us. With the
`--transb` flag dropped the route is `coopmat_i8_cm2` and `cuda_s8x8` never
appears -- the `[N, K]` gate is what keeps a `[K, N]` weight off the kernel.
(`s8x8_probe` is the correctness pass, `s8x8_bench` the kernel A/B above; both
`#include "kernels/gemm_f16_swz.cu"` and build with plain `nvcc -arch=sm_89`.)

**Split-K loses for this kernel.** ks=2 gained only at 128x2048 (0.030 vs
0.034); at every other measured shape ks=2/4/8 is slower (256x6144 0.111 ->
0.286 at ks=8). So the engine keeps ks=1, with that one shape taking ks=2.

### Transposed weights: B as [N, K] (dense 16-bit), 2026-12-14

A checkpoint stores a Linear weight `[OC, K]`, so a MatMul whose Transpose got
folded in carries `transB == 1` and B is `[N, K]`. Until now every bridge arm
declined that (`try_cuda`'s `transB_` gate), which left those nodes on the
coopmat path: measured on b3, `4096x4096x4096` cuda 344 us vs coopmat 2431 us,
`2048x12288x2048` 442 vs 2641.

`gemm16_body<E, OUT, TRANSP_B>` now stages both layouts. The point is that
**no transpose is performed**: mma.m16n8k16 wants B column-major, and an
`[N, K]` source row *is* a column of the product, so the shared tile is
`[BN][BK]` and the B fragment is one plain `ldmatrix.x2` — the `.trans`
instruction the `[K][N]` path needs is *removed*. `SB_STAGE = BK*BN` either
way, so the shared-memory budget is unchanged, and the cp.async walk stays
fully coalesced (a 16-byte chunk of an `[N, K]` row is one output column's
8 K-values).

Fragment recipe proven first in a single-warp probe
(`$CLAUDE_JOB_DIR/tmp/tbprobe/f16_b_nk.cu`, M=16/N=8/K=16, scalar reference):
`[N, K]` + non-trans x2 and `[K, N]` + x2.trans both 0/128 bad. Then the real
body (`gemm_tb_probe.cu`, five shapes incl. odd tile counts and K=160/224),
fp16 0/327680 bad, bf16 0/327680 bad.

Speed, pure kernel, same tile/grid/smem, `[K][N]` vs `[N][K]` arm of the same
body on b3, min of 10-30 launches, at the shipped band 16 (ms):

| shape (M,N,K) | [K][N] | [N][K] | ratio |
|---|---|---|---|
| 4096, 4096, 4096 | 1.596 | 1.612 | 1.01 |
| 2048, 12288, 2048 | 1.170 | 1.156 | 0.99 |
| 8192, 2048, 2048 | 0.807 | 0.780 | 0.97 |
| 128, 4096, 4096 | 0.093 | 0.094 | 1.01 |
| 2048, 2048, 8192 | 0.882 | 0.899 | 1.02 |
| 512, 32768, 2048 | 0.784 | 0.956 | **1.22** |

So the arm is neutral where the weight fits L2 and loses only when it does not.
The losing row is a 128 MiB weight: the `[N, K]` walk issues 4 chunks per row
(64 B) where `[K][N]` issues 16 (256 B), so DRAM-bound shapes see shorter
bursts. That is the one band to watch; it is also why `trans_b` is a per-call
flag rather than the default (a caller with an already-`[K, N]` weight should
say so).

Routing: `GemmF16::trans_b`; the entries are `vkop_gemm_f16_tb_swz` /
`vkop_gemm_bf16_tb_swz`, loaded as *optional* functions so an older embedded
PTX still loads (the `[K][N]` entries stay required). `try_cuda` admits
`transB == 1` only for the dense 16-bit pair (`tb_ok`); the byte and 4-bit
bodies have no `[N][K]` staging, and the TMA / libcuda-fallback arms decline a
transposed B explicitly (their descriptors and imports assume `[K, N]`).

### M remainder: a tail tile smaller than 128 rows, 2026-12-14

Every arm used to require `M % 128 == 0`, so a model whose row count is not a
multiple of the tile reached **no** bridge arm at all. H3's DiT runs 2050 rows
(2050 % 128 == 2) and its reduced shape 672 (672 % 128 == 32); both fell back
to the Vulkan coopmat path, which is ~4x slower than the bridge on Ada.

The kernel now pads M up to whole 128-row tiles in the *launch* (`gy =
ceil(M/128)`) and handles the overhang in the last tile:

  * **A staging** compares each chunk's source row against the tile's valid
    count and stages zeros for rows past M instead of a cp.async. It is a
    predicate, not a branch around cp.async, because an unbalanced async group
    would corrupt the `wait_group` count; zeros are also what keep the K sum
    honest (the mma still consumes those rows, and a zero keeps its
    contribution at 0).
  * **Epilogues** write only the valid rows: `store_epi` bounds its stream-out
    loop by `rows_left` instead of `BM`, and the s8x8 / split-K direct stores
    test the fragment's row halves.
  * B needs no mask — `N % 128 == 0` is still required, a partial *column*
    block would need B and every epilogue masked, and no measured shape needed
    it.

The whole tail path is behind `const bool tail = bm + BM > M`, which is
false for every CTA of an aligned launch, so the aligned code compiles to the
same instructions it did before (the hoisted A walk that was worth 66 -> 74
TF/s is untouched on that path). Split-K is **refused** when `M % 128 != 0`
(`gemm_f16_eligible`): the partials table is `[ks, M, N]` and masking it per
split is a cost no measured shape needed, so a tail runs `ks=1`. The TMA arm
also declines a tail (it is the identity single-stage kernel with no mask).

Correctness, `m_tail_probe.cu`, 7 M values (2050, 672, 129, 128, 256, 257,
1151) x 6 arms (fp16 `[K][N]`, fp16 `[N][K]`, bf16, int8 weight, int4, int8 x
int8), CPU reference: **0 bad on all 42 cases** (fp16/bf16/s8x8 worst rel
1e-03, int8 weight 3e-03; int4's absolute error is 3e-03 on a ~8 refmax -- its
report's relative column is against a near-zero denominator). The M=128 rows
confirm the aligned path is unchanged.

In-engine on b3 (`bench_route`, fp16/int8/int4 weights, selector auto), the
tail arms engage and the gains are large because the shape previously ran the
Vulkan coopmat path:

| shape (N=2048) | weight | selector | vs no-bridge |
|---|---|---|---|
| m 2050 (H3) | fp16 | `cuda_f16` | **+54%** |
| m 2050 (H3) | int4 | `cuda_int4` | **+75%** |
| m 2050 | int8 (fp16 A) | `cuda_s8` | **+83%** |
| m 672 (H3) | fp16 | `cuda_f16` | **+51%** |
| m 672 | int4 | `cuda_int4` | **+62%** |
| m 129..1151 | int8 x int8 | `cuda_s8x8` | **+74..89%** |

`err` is unchanged from the aligned shapes at every dtype (fp16 2.7e-04,
int4 2.9e-04, int8 weight ~4e-04, s8x8 2.4e-03/2.9e-03), and the reference
covers all M rows, so the tail rows themselves are checked. The mask is
essentially free: m=2050 (17 tiles, last 2 rows) 606 us vs m=2176 (17 full
tiles) 619 us at fp16/2048x4096. `VKOP_CUDA_TMA=1` still answers correctly at
m=2050 because the TMA gate drops a tail and the cp.async path takes it. The
int8 x int8 arm keeps its `VKOP_CUDA_W8A8` opt-in and its `< 96` block gate, so
a wide tail (e.g. N=2048, m=2050 = 272 blocks) declines it by design and the
fp16-A byte arm runs instead.

### Thor / Tegra (nv118): the NVX sibling, 2026-12-10

Thor (GB10B, `cc 10.1`, 14 SM, driver 581.4.0, standard Vulkan 1.4.311) does
**not** expose `VK_NV_cuda_kernel_launch` — but it does expose
`VK_NVX_binary_import`, the older API for the same driver path. Probe:
`vkCreateCuModuleNVX` / `vkCreateCuFunctionNVX` / `vkCmdCuLaunchKernelNVX` load
and run the *same* PTX inside a normal command buffer, exactly like the NV
path (a `scale2` kernel and the shipped cp.async GEMM both work, the GEMM
bit-exact). So the bridge resolves whichever the device has; `VulkanDevice`
enables NV when present, else NVX, and `VKOP_NO_CUDA_LAUNCH=1` keeps both out.

`bench_matmul` on Thor, `VKOP_MATMUL_ROUTE=1`, interleaved A/B in one binary
(`VKOP_NO_CUDA_LAUNCH=1` forces the Vulkan routes; N=K=4096 fp16):

| m | cuda route | cuda ms | Vulkan route (ms) | speedup |
|---|---|---|---|---|
| 128 | cuda_f16_sk | 0.392 | 4.456 (coopmat_sklast) | **11.4x** |
| 256 | cuda_f16_sk | 0.768 | 1.686 (coopmat) | **2.2x** |
| 1024 | cuda_f16 | 1.743 | 7.032 (coopmat) | **4.0x** |
| 4096 | cuda_f16 | 6.731 | 25.979 (coopmat) | **3.9x** |
| 128,151936 | cuda_f16 | 8.572 | 28.526 (coopmat) | **3.3x** |
| 1024,151936 | cuda_f16 | 67.868 | 241.063 (coopmat) | **3.6x** |

Absolute throughput is **~19-21 TF/s** at 4096³, against a *pure-mma* ceiling of
**41.5-43 TF/s** measured on the same 14-SM part (8 independent accumulators,
no loads; 14/28/42-block grids all land at 41.5-42, so it is SM-count x clock,
not issue or occupancy). That is the expected shape for this device: Thor is a
UMA iGPU, so the same 128x128x32 / 3-stage kernel that hits 54-58 TF/s on a
24-SM Ada sits at ~47% of its own mma ceiling. The comparison that matters is
against vkop's own Vulkan routes, where the cuda path wins by 2-11x.

**There is no smem headroom to buy more.** The NVX path's dynamic shared memory
is capped by the Vulkan `maxComputeSharedMemorySize` = **49152 B** on this
device — *not* CUDA's `sharedMemPerBlockOptin` = 228 KiB (that is the
cuLaunchKernel path's, and Vulkan does not honour it). A `STAGES=4` build
(65536 B) is a hard `VK_ERROR_DEVICE_LOST` (-4) at `vkQueueSubmit`; 3 stages
fits exactly. So the 4096³ number cannot be raised by a deeper pipeline here —
only by the fewer-live-operands route b3 already identified. Correctness uses the same bit-exact probe
(A all-ones, B[k][j]=wpat(j) → `K*wpat(j)`): 0 bad samples on every shape,
`ks=1` and `ks=2`.

Note the A/B has to run with a **fresh `vkop_shaders.bin`** pushed to the
board. The Thor tree's archive was a month stale; with it, the *Vulkan* coopmat
routes returned `-7024..` instead of `-12288..` (the class of silent-wrong-answer
from a stale shader archive), which initially looked like a bridge
regression. Rebuild `make shader_archive` and push it before reading any Thor
A/B.

`MINBLK` (CTA/SM via `__launch_bounds__`) does **not** transfer: b3's winner
was `MINBLK=2` (2 CTA/SM, 64.9 vs 50.4), but on Thor `MINBLK=2` measures
19.8 TF/s vs 20.7 for the shipped `MINBLK=1`. The shipped kernel keeps
`MINBLK=1`; a per-arch override would be the follow-up if Thor prefill ever
becomes a target.

### TMA staging (sm_90+ only), 2026-12-11

`kernels/gemm_tma.cu` is a second, arch-guarded kernel that stages both tiles
with `cp.async.bulk.tensor.2d` + `mbarrier` instead of the `cp.async.cg` walk.
The whole file is inside `#if __CUDA_ARCH__ >= 900`, so an **sm_89 (b3/Ada)
build compiles it to nothing**: the embedded PTX has no `.entry`, the bridge's
function-create fails, and b3 stays on the cp.async kernel with zero TMA code
(verified: b3's binary has no `vkop_gemm_tma_*` entry, and its 1024x4096x4096
time is flat at 0.716 ms with `VKOP_CUDA_TMA` 0 or 1).

**Routing through the real bridge (not the probe).** `gemm_f16` dispatches the
TMA kernel for dense fp16/bf16 when all of: `VKOP_CUDA_TMA` is set, the TMA
module loaded (`createModule(tma)` + both entries succeed, so only on a device
whose build embedded an sm_90+ blob), and `ks == 1` (the kernel has no split-K
arm). It builds the two `CUtensorMap`s on the host with `cuTensorMapEncodeTiled`
from a lazily-`dlopen`'d `libcuda.so.1` — a runtime dependency the NVX cp.async
path does not have, so it is loaded **only** on an explicit request. Any failure
(no libcuda, more than one CUDA device, or a BDA the driver will not take as a
CUDA pointer) falls straight back to cp.async with no state changed. Descriptors
use `SWIZZLE_NONE` (identity row-major shared), the layout the kernel was
validated against.

**Validated on Thor (nv118, cc 10.1, NVX):** bit-exact on the `bench_matmul`
probe (`A` all ones, `B[k][j]=wpat(j)` → `K*wpat(j)`) for fp16 and bf16 at
m=1024 and 2048, N=K=4096: `O[0]=-12288, O[1]=-8192, O[N-1]=-12288`, exactly
`4096*(0,1,6 mod 7 - 3)`. Not split-K, so the route tag stays `cuda_f16` /
`cuda_bf16` (no `_sk`).

**It is a correctness milestone, not a perf win yet.** Identity layout at a
single stage measures **9.0-9.3 TF/s** at 4096³ vs the shipped cp.async
pipeline's **19.3 TF/s** (measured back-to-back on the same board) — bank
conflicts in the unswizzled shared tile and no copy/compute overlap. The
measured TMA swizzles (A 64 B rows `seg ^= (row>>1)&3`, B 128 B rows
`seg ^= row&7`) and a multi-stage mbarrier pipeline are the step that would make
it a route; that pipelined draft was not bit-clean and is not shipped.

**Building the TMA PTX for Thor uses `sm_90`, not `sm_101`.** nvcc has no
`sm_101` target (CUDA 13.3 tops out at sm_100/103/110/120), and a `.version 8.0
/ .target sm_90` blob JITs to cc 10.1 correctly — that is the exact artifact
validated on the board. So `-DVKOP_CUDA_ARCH=sm_89 -DVKOP_CUDA_ARCH_TMA=sm_90`.
The `.version 8.7` ceiling (the driver's embedded ptxas) applies to *every*
target including sm_89; CUDA 12.0's `-ptx` emits `.version 8.0`, which loads
fine.

### What the cuBLAS level actually is: tcgen05, and why NVX cannot reach it (2026-12-11)

The question "what can cp.async and TMA reach *against cuBLAS*" has a clean
answer once you measure cuBLAS on the board (`tools/probes/cuda_launch/cublas_baseline.cu`,
fp16 in / f16 out, 4096³):

| path | toolchain | 4096³ fp16 | note |
|---|---|---|---|
| **cuBLAS** (cublasGemmEx → cublasLt) | libcuda stream | **~130 TF/s** | Blackwell tcgen05 |
| mma.sync pure peak (8 indep. accum.) | libcuda | 43.6 TF/s | legacy HMMA (swings to 22 at low clock) |
| this cp.async GEMM (shipped) | NVX | 19–21 TF/s | |
| TMA swizzled 2-stage, BN=128 | NVX | 19.0 TF/s | bit-exact |
| TMA swizzled 2-stage, BN=192 | NVX | 21.5 TF/s | N%192==0 |

**The gap is the tensor-core instruction, not the copy engine.** cuBLAS's fp16
GEMM is `libcublasLt`'s `cutlass3x_sm100_bstensorop_s256x256x64gemm`, shipped
**compressed** in the `.cask_resource` section (154 MB; `cuobjdump -xelf` only
sees the 16 MB `.nv_fatbin`, which is stub/legacy `cutlass_80_*` HMMA kernels —
do not conclude from a `-sass` dump that cuBLAS uses HMMA; it does not for the
dense fp16 path). `sm100_bstensorop` = Blackwell **tcgen05 / UMMA**, which issues
~1.5 `256x256x16` MMAs per cycle/SM against HMMA's 0.5 `m16n8k16`. Interleaved
in one process/clock window: **cuBLAS 134–137 vs mma.sync 43.6 = ~3.1×**.

> **Corrected 2026-12-15.** This line used to read "132.6 vs 22.8 = 5.8×". The
> 22.8 was the *low-clock* end of the HMMA range, while the cuBLAS beside it was
> measured at the high clock — so 5.8× compared two different clock states, not
> one window. Measured properly (interleaved, same process) the ratio is **3.1×**,
> and it is stable across runs (43.6 TF/s every time on this boot). The old
> `peak_cuda.cubin` source was never committed, which is how the number drifted
> away from anything reproducible; `mma_peak.cu`'s `cublas` mode now carries the
> kernel in its own TU. The HMMA absolute peak still swings (22–44) with the SM clock — that
> part of the note stands — but only the *ratio* was ever meant to be quoted, and
> the ratio is 3.1×.

**tcgen05 works through libcuda, not through the NVX path.** Measured directly.
The two layers of the stack reject it in *different* places, which is why the
earlier write-up blamed the wrong one:

| load path | what happens |
|---|---|
| `cuModuleLoad` **PTX** via **libcuda** | **218 `CUDA_ERROR_INVALID_PTX`** — the driver JIT (581.1.0) refuses to compile the tcgen05 *instruction*, even though the header (`.version 8.7 / .target sm_101a`) is byte-identical to a plain kernel it accepts |
| `cuModuleLoad` **cubin** via **libcuda** | ok — nvcc's offline `ptxas` already compiled it; runs, TMEM alloc base=0 |
| `vkCreateCuModuleNVX` **PTX** | **-3** at module create |
| `vkCreateCuModuleNVX` **cubin** | module 0, function 0, **submit → -4 DEVICE_LOST** at queue wait |
| either loader, plain sm_101a **cubin/PTX** (control) | 0/0/0, works |

**So there are two independent walls, both stack, not silicon:**
1. **The driver's PTX JIT cannot compile tcgen05.** `libnvidia-ptxjitcompiler.so.581.1.0`
   ships `tcgen05.*` parsetables and `sm_100/101` in its target list, yet it
   emits `INVALID_PTX` for every tcgen05 op — `alloc`, `dealloc`, and even the
   `fence`/`wait`. I bisected to single-instruction kernels: all rejected;
   `trivial` with the same header accepted. This happens inside `libcuda`, the
   same library cuBLAS uses. cuBLAS is unaffected only because it bypasses the
   JIT entirely with precompiled SASS in its `.cask_resource`.
2. **The NVX (Vulkan) loader won't run a precompiled tcgen05 cubin.** It *loads*
   it (module/function 0) but the queue dies with `DEVICE_LOST` at submit. Even
   if the JIT could compile tcgen05, the path vkop launches through would not
   execute it.

**vkop launches inside a Vulkan command buffer via NVX, so the bridge cannot
run tcgen05 on Thor at all** — its ceiling is the legacy-HMMA one, and 19–21
TF/s already sits close
to that (the shipped kernel pipelines HMMA well; there is little left above it
on this path). Reaching cuBLAS's 130 would need a separate CUDA-stream bridge
that abandons the same-command-buffer property (see the header comment).

> Correction to the earlier note above: "tcgen05 is runtime-unavailable on
> Thor" was **wrong**. It was a deadlock in the probe — `tcgen05.alloc` is
> warp-wide (`.sync.aligned`) and I had run it under `tid==0`, so the warp hung
> and was killed by the timeout, reporting DEVICE_LOST. Run the alloc with all
> 32 lanes and it completes on libcuda. The real limitation is NVX, not the
> hardware.

**Reproducing the table (host cross-compile, aarch64 board).** The Thor board
has no nvcc; build the probes on the x86 host with `aarch64-linux-gnu-g++` and
the CUDA-12.8 SDK's aarch64 stubs, then scp. `SDK=/opt/gwm/nv_sdk/thoru/thoru-x86_64/cuda/usr/local/cuda-12.8`:

```
# cuBLAS + interleaved mma.sync peak (numbers are only comparable in one run).
# One self-contained .cu: the mma.sync kernel is in the same TU, no cubin.
$THOR_SDK/bin/nvcc -ccbin aarch64-linux-gnu-g++ -O2 -std=c++17 -arch=sm_101a \
  -o mma_peak mma_peak.cu \
  -L$SDK/thor/targets/aarch64-linux/lib/stubs -lcublas -lcublasLt \
  -L$SDK/targets/aarch64-linux/lib -lcudart
# tcgen05 path probe (NVX): needs libvulkan for aarch64, from the PDK
$THOR_SDK/bin/nvcc -ccbin aarch64-linux-gnu-g++ -O2 -std=c++17 -arch=sm_101a \
  -o tc_nvx_probe tc_nvx_probe.cu \
  -L/opt/gwm/nv_sdk/thoru/thoru-aarch64/drive-linux/lib-target -lvulkan
```

`./mma_peak cublas` runs cuBLAS and a plain mma.sync kernel round-robin in one
process so both see the same SM clock — this part throttles, so absolute TF/s
swings 22–44 run to run and only the ratio is trustworthy. `./mma_peak` alone
(the default, no argv) reports the absolute HMMA peak. `tc_nvx_probe` takes a `.ptx` or `.cubin` and prints the module/
function/submit results above; run it with
`VK_ICD_FILENAMES=$HOME/vkstdlib14/nvidia.json LD_PRELOAD=$HOME/vkstdlib/libvulkan.so.1`.

### The libcuda fallback bridge: proven end to end (2026-12-11)

The NVX path is capped at `maxComputeSharedMemorySize = 49152` and cannot run
tcgen05, so its best GEMM tops out at the legacy-HMMA range. A **last-resort**
bridge can escape both: launch the SAME cp.async kernel from a real libcuda
context (a separate CUDA stream), which has the full `sharedMemPerBlockOptin`
(228 KiB) and can run `tcgen05` from a precompiled cubin. The whole chain is
proven on Thor; the probes are here so it can be re-run.

**The one hard problem was memory, not compute.** A libcuda context has its
own GPU page tables, so it cannot touch a Vulkan BDA address directly — the two
runtimes happen to share physical UMA, but not virtual addresses:

| approach | result |
|---|---|
| libcuda kernel writes a **Vulkan BDA address** | ✗ `cuCtxSynchronize` = **700 `ILLEGAL_ADDRESS`** |
| Vulkan dmabuf → CUDA **legacy** `cuImportExternalMemory` | ✗ **201 `INVALID_VALUE`** |
| Vulkan dmabuf → CUDA **VMM** `cuMemImportFromShareableHandle` | ✓ imports, bytes match |
| CUDA dmabuf (VMM `cuMemCreate` + export) → Vulkan `vkAllocateMemory` import | ✓ imports, bytes match |

So **both directions of dmabuf sharing work through the VMM API**; only the
legacy `cuImportExternalMemory` entry point is broken on this driver. That means
the fallback can use vkop's existing device buffers in place (no copy): the
buffer is allocated exportable (`VkExportMemoryAllocateInfo`,
`DMA_BUF`), `vkGetMemoryFdKHR` gives an fd, and libcuda imports it with
`cuMemImportFromShareableHandle` + `cuMemAddressReserve`/`cuMemMap`/
`cuMemSetAccess`. Buffers must be **2 MiB-aligned** (`cuMemGetAllocationGranularity`).

**The payload — `fallback_e2e.cpp` — is the shipped kernel, unchanged.** It
exports A/B/C from Vulkan as dmabuf, imports them into libcuda, and runs
`vkop_gemm_f16_swz` (the shipped cp.async kernel, compiled to a cubin) at
`STAGES=4`:

```
Vulkan exportable buffers: A fd=26(2 MiB) B fd=27 C fd=28
CUDA imported A=0xfb1800000 B=0xfb1a00000 C=0xfb1c00000
launch(smem=65536)=0
RESULT gemm_swz_s4.cubin M=512 N=512 K=512 smem=65536: bad=0 maxerr=0.0000
FALLBACK END-TO-END OK
```

That launch uses **65536 B of dynamic shared memory — which NVX rejects with
DEVICE_LOST** (its cap is 49152). So the fallback's concrete win over the
current bridge is the deeper pipeline the smem cap forbade, not a new kernel;
it is bit-identical because it is the same code. (tcgen05 through libcuda is
possible too — a precompiled cubin runs — but the shipped kernel does not use
it; that would be a separate kernel. **Measured below: it is NOT what closes
the gap to cuBLAS's 130 TF/s.**)

### The tcgen05 offline-cubin path, measured: 9% of cuBLAS, and why (2026-12-14)

Path 1 of the "can tcgen05 reach cuBLAS" question: correct tcgen05 fp16 GEMMs,
compiled to a cubin offline and loaded through libcuda (bypassing the JIT wall
above), timed interleaved with cuBLAS in one process. The two kernels this step
used (`kernels/gemm_tcgen05.cu` single-stage, `kernels/gemm_tcgen05_pipe.cu`
two-stage double buffer) were removed in the 2026-12-15 cleanup along with the
rest of the v1-v24 iterations; the surviving attributing probe is `microbench.cu`
(host and device in one TU). 128×128 CTA tile, BK=64.

**First, the two ceilings, measured in isolation (microbench.cu):**

| probe | result |
|---|---|
| HBM bandwidth (float4 copy, read+write) | **250 GB/s** |
| tcgen05 instruction, 1 CTA | 12.4 TF/s |
| tcgen05 instruction, all 14 SMs | **173 TF/s** |
| cuBLAS dense fp16 | 133.9 TF/s |

So **the instruction is not the limit — it reaches 173, above cuBLAS's 133.**

**The GEMM is 8–11× slower than cuBLAS, and double-buffering barely moves it:**

| shape | single-stage | pipelined (2-stage) | cuBLAS | pip ratio |
|---|---|---|---|---|
| 1024³ | 6.8 TF/s | 7.5 | 59.2 | 13% |
| 2048³ | 9.9 TF/s | 11.6 | 126.9 | 9% |
| 4096³ | 11.8 TF/s | **14.5** | 133.9 | 11% |

Correctness (max-abs vs fp32 CPU reference, tight tol): **bad=0** on every shape
tested — 128², 128×256, 256², 512², 512×1024, 1024×512, K up to 512.

**The gap is arithmetic intensity + L2 reuse, not the instruction and not merely
"no pipeline".** A 128×128 tile is exactly **64 FLOP/byte** (only M×N sets it,
not BK). 4096³ uses 4096 tiles, so A and B are each re-read `grid` times →
**~2 GB of raw traffic**. The pipelined kernel does 4096³ in 9.5 ms = **211 GB/s,
84% of the measured HBM copy bandwidth** — it is moving essentially the full raw
traffic through DRAM. The decisive check: **cuBLAS does the same shape in 1.03 ms,
8× faster than the zero-L2-reuse DRAM floor (~8 ms at 250 GB/s)** — so cuBLAS
*must* be cutting the traffic with its **24 MB L2**. Double buffering only buys
+23% because overlapping load with MMA hides *latency*, not *volume*.

cuBLAS's 133 therefore comes from all of: **256×256 2-CTA cluster** (intensity
64→128 FLOP/byte), **TMA** (frees registers / issue slots), and **L2-aware CTA
rasterization** (adjacent CTAs share the same B tile in L2).

#### Step 2: the 256×256 tile, and what the cluster probe found (2026-12-14)

The direct consequence of "intensity is the lever": raise the tile to 256×256.
That doubles FLOP/byte to 128, which does **not** need a 2-CTA cluster to get —
one CTA can run an M=128,N=256 `cta_group::1` atom tiled twice in M over 512
TMEM columns. `kernels/gemm_tcgen05_256.cu`:

| shape | 128 tile, 2-stage | **256 tile, 2-stage** | cuBLAS | gain |
|---|---|---|---|---|
| 1024³ | 7.5 TF/s | 6.5 | 59.2 | (small-N overhead) |
| 2048³ | 11.6 | **14.4** | 126.9 | +24% |
| 4096³ | 14.5 | **21.6** | 133.9 | **+49%** |

Correct (bad=0) at 512³, 1024³. So **raising arithmetic intensity alone bought
1.49× at 4096³** — the first real step toward cuBLAS, and it needed no cluster.

Two further measurements, both clean negatives/positives:
- **L2 rasterization: zero effect, both tile sizes.** Swept 4×4 / 8×8 / 4×8 /
  8×4 / 16×16 group orders at 4096³; every one landed within 1% of the default
  (128-tile: 14.4; 256-tile: 21.0). Reason: at 132 KiB smem each SM holds only
  **one** CTA, so 14 CTAs run ~14 tiles with no co-resident reuse to reorder;
  L2 reuse is already saturated by the default order.
- After the 256-tile, the kernel is **no longer DRAM-bound**: 4096³ at 21.6 TF/s
  moves ~1.07 GB in 6.4 ms = 168 GB/s (67% of the 250 ceiling) and 1.5 TF/s per
  CTA (12% of the 12.4 instruction ceiling). It is now **latency/stall-bound**,
  which is precisely where a deeper prefetch ring should help.

**What the cluster path needs, probed before committing to it** (`cluster_probe.cu`,
`dsmem_probe.cu` — the first of which is now a self-contained binary): Thor *does* launch `cta_group::2` clusters — `cuLaunchKernelEx`
with `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` works, `%cluster_ctarank` pairs
correctly, and CTA0 can signal an mbarrier in CTA1's shared memory through
`mapa.shared::cluster` (the exact mechanism 2-SM UMMA relies on, verified with a
deterministic low-bit readback). So the 2-CTA cluster + TMA route is *open*, but
the 256×256 single-CTA tile already captures the intensity half of its benefit
without the risk.

**A 3-stage ring prefetch (`gemm_tcgen05_256_s3.cu`) is BROKEN — it deadlocks and
wedges the board; do not run it.** It used per-slot barriers with *conditional*
waits and a drain loop; that divergence from the proven protocol is the fault.

**`gemm_tcgen05_256_s3b.cu` is the low-risk rewrite: correct on hardware, but
the deeper prefetch does NOT help — it is 3–4% slower.** It keeps the *exact*
single-mbarrier discipline proven in `gemm_tcgen05_256.cu` — one `tcgen05.commit`
per iteration and one `wait_bar` of MMA(c-1) at the top of the next, so the
barrier has ≤1 outstanding arrival and flips once per chunk — and only adds a
third buffer + prefetch distance 2 (stage chunk c+2 into the slot MMA(c-1) just
freed, three cp.async groups in flight, `wait_group 2` retires chunk c).
`pipeline_sim.cpp` validates the data-ready (D) and slot-free (S) invariants for
nchunks ∈ {1,2,3,4,5,8,64}; SASS has 72 `LDGSTS.E.128`, 3 `LDGDEPBAR`,
`DEPBAR.LE` 2/1/0, 15 `UTCHMMA`. **Measured (bad=0, K∈{192,256,512,1024,4096}):**

| shape | 2-stage | s3b (distance 2) |
|---|---|---|
| 1024³ | 6.4 TF/s | 6.2 |
| 2048³ | 14.3 | 13.7 |
| 4096³ | 21.0 | 20.3 |

So the kernel is **not** load-depth-latency bound; a third stage only costs
shared memory (192 vs 128 KiB). This closes the "deeper ring will lift the
21.6 TF/s" hypothesis as a negative. (The real ceiling remains the DRAM/L2 story
above; cuBLAS stays at 132 TF/s.) Note the bench `tile` arg: run the 256-tile
kernels with a trailing `0 0 256`, or the grid is 4×4 instead of 2×2 and every
result is garbage — that alone produced a false "bad=123 regression" once.

#### Step 3: coalesced staging — +41%, and the single-CTA roofline reached (2026-12-14)

**The staging loads were scattered and wasting ~2× DRAM traffic.**
`gemm_tcgen05_256.cu` (and every earlier kernel) assigned each thread a fixed
stride of the global tile (`idx = threadIdx.x * per`), so at any instant a
warp's 32 cp.async requests were 2·K·2 bytes apart for A and 512 bytes apart
for B — 32 distinct 32 B sectors, 16 of 32 B used per sector. `gemm_tcgen05_256_coal.cu`
assigns the flat global chunk index round-robin (`g = it*kThreads + lane`), so
consecutive lanes fetch consecutive 16 B chunks of the same row: two full 128 B
lines per warp step. The swizzled smem target is applied per element exactly as
before, so the descriptor is unchanged (bad=0). Measured:

| shape | 256-tile (scattered) | **coalesced** | gain |
|---|---|---|---|
| 1024³ | 6.4 TF/s | 7.5 | +17% |
| 2048³ | 14.3 | 18.0 | +26% |
| 4096³ | 21.0 | **29.6** | **+41%** |

**Read-only HBM is 245 GB/s** (new `bwread` microbench mode), the same as the
copy r+w number, so there is no hidden read headroom. At 4096³ the coalesced
kernel is 29.6 TF/s and moves 228 GB/s of raw traffic — which *looked* like 93%
of the 245 ceiling with zero L2 reuse, suggesting a single-CTA roofline of
245·128 ≈ 31.4 TF/s. **That conclusion is wrong — see Step 4: the shipped
cp.async kernel reaches 36 TF/s = 2.0× the "ceiling" effective bandwidth on the
same board, by running 3 CTAs/SM.** A single CTA that owns all of TMEM and
128 KiB of smem cannot hide load latency and cannot share L2 across co-resident
tiles, so it is latency/occupancy bound, not at a bandwidth wall.

#### Step 4: the shipped cp.async (mma.sync) kernel is FASTER — occupancy is the lever (2026-12-14)

The shipped `gemm_f16_swz.cu` (mma.sync m16n8k16, 128×128 CTA tile, 4 warps,
64 KiB smem at STAGES=4) beats the tcgen05 kernel on this board, at every size:

| shape | shipped cp.async s4 | shipped + l2swiz | coalesced tcgen05 |
|---|---|---|---|
| 2048³ | 28.7 TF/s | — | 18.0 |
| 4096³ | 31.5 | **36.0** | 29.0 |

Two independent, borrowable reasons:

1. **Occupancy: the shipped kernel runs 2 CTAs/SM; a tcgen05 CTA is 1 CTA/SM.**
   The shipped kernel uses 254 regs × 128 thr = 32512 regs/CTA → 2 CTAs fit
   (65536/32512), and 64 KiB smem also allows 3; MINBLK=1 vs 3 measured
   identically (so it is 2, set by registers — the `__launch_bounds__` hint does
   not change ptxas's allocation). Its 494 GB/s effective at 4096³ =
   **2.0× the 245 GB/s HBM ceiling** comes from L2 reuse across those 2
   co-resident CTAs; ours, at 1 CTA/SM, gets 228 GB/s = 0.9×.

2. **l2swiz (L2-aware CTA rasterization): +14% on the shipped kernel** (31.5→36.0
   at 4096³; bands 2..16 all ~36). Ported verbatim to the tcgen05 kernel
   (`gemm_tcgen05_256_coal.cu` uses the same `swizzleWorkgroup` band mapping,
   band = argv[9]) it gives only **~3%** (29.0→29.9) with 1 CTA/SM. (Our earlier
   raster attempt used a different group-tile mapping that did nothing.)

#### Step 5: tcgen05 is HARD-CAPPED at 1 CTA/SM — occupancy via co-residency is impossible (2026-12-14)

Acting on step 4, `gemm_tcgen05_128x256.cu` halves the tile to 128×256 (256 TMEM
columns, 96 KiB smem) specifically to fit two CTAs. It is **correct (bad=0)** but
the occupancy never materializes:

- `cuOccupancyMaxActiveBlocksPerMultiprocessor` returns **1** at every smem size
  (114000, 120000) — and still 1 with `kTmemCols` cut to 128. Registers are
  trivial (54/thread).
- Measured 1 CTA/SM (smem 120000) vs 2 CTA/SM (114000) is **identical**
  (4096³ 25.6 vs 25.6; 1024³ 8.9 vs 8.9).

So **a tcgen05 TMEM allocation reserves the whole SM**; the driver will not
co-schedule a second TMEM-using CTA. This is precisely why the shipped kernel can
run 2 CTAs/SM — mma.sync uses no TMEM. Consequences:

- The 128×256 tile is a net loss (25.6 vs the 256×256's 29.6 at 4096³): its
  intensity is M·N/(M+N) = 85 FLOP/B vs 128, i.e. more DRAM traffic, and it did
  **not** gain occupancy. Do not shrink the tile to "fit two CTAs" — it cannot.
- **Occupancy for tcgen05 can only come from inside one CTA** (multiple in-flight
  MMAs via per-slot barriers — the CUTLASS sm100 pipeline scheme) or from a
  **2-CTA cluster** (`cta_group::2`: 256 FLOP/B + DSMEM, the CUTLASS
  `s256x256x64` design; full protocol in the `tcgen05-2sm-cluster-protocol`
  memory note). The cluster is the higher-value target.

**Bugs that wedged the board (now 6 reboots), all recorded:** (1) `cute::gemm`'s SM100
atom self-elects **one lane per warp**, so a 4-warp issue loop fires the MMA 4×
and arrives a barrier init'd for 1 four times — parity never flips;
one warp + bounded `try_wait`. (2) The epilogue wrote C at the *tile* width row
stride instead of `N`: right only at N=128, corrupts N>128. In the 256-tile
epilogue the M-tile mode must be walked with a hand-built `(128,256)` tmem tensor
at column offset +256 per tile (`tC(_,mi,0)` collapses to rank-1 and
`partition_S` rejects it; `tensor<0>` covers only mi=0). (3) A runtime
`Tensor t = cond ? tA1 : tA0` selecting a CUTE smem tensor **drops the swizzle
pointer flag → bad UMMA descriptor → engine fault → channel wedge**; rebuild from
the raw stage pointer each iteration (`mkA(stage)`). A bounded mbarrier wait
cannot save you from faults or `__syncthreads` deadlocks — a bad descriptor or a
ring-sync mistake still wedges the whole board. (4) A **wedged board is not a
degraded GPU**: after a bad kernel leaves a `[tcgen05_gemm_be]` thread in D state,
every later CUDA context (even a known-good kernel, even a no-arg run) blocks in
D at init — `timeout` cannot reap D-state processes. `ps -eo pid,stat,cmd | awk
'$2~/D/'` shows it; only a reboot clears it. The single-stage kernel is bit-exact
(bad=0, maxerr=0.0000) on a fresh boot, so a "regression" in a known-good kernel
is almost always the harness (check the bench `tile` arg before suspecting the
GPU).

#### Step 6: the 2-CTA cluster protocol is PROVEN on Thor — bit-exact (2026-12-14)

The higher-value target from step 5 is now validated end to end.
`umma2sm_probe.cu` (host and device in one TU) launches **one** 2-CTA cluster
(`grid=(2,1,1)`, `cluster=(2,1,1)`) computing a single 256×256×64 fp16 GEMM with
`SM100_MMA_F16BF16_2x1SM_SS` (`cta_group::2`), and check it against a CPU
reference. Result on a fresh boot (`nv118`):

```
launch=0 grid=2 cluster=2
progress CTA0=6 CTA1=6   (both cleared all milestones; 60 would be a wait-timeout)
2SM UMMA PROBE 256x256x64: samples=1024 bad=0 maxerr=0.0000
```

So on Thor: cluster launch works, both CTAs `tcgen05.alloc.cta_group::2` at the
same offset and get the same base, the leader's single
`tcgen05.mma.cta_group::2.kind::f16` reads both CTAs' smem halves, the
`.multicast::cluster` commit (`mask=0b11`) flips **both** full barriers, and each
CTA reads its own 128-row × 256-col TMEM slab back bit-exact. The mechanics the
full GEMM depends on all hold; only the K-pipeline (per-slot full/empty barriers)
remains to be added.

**Three bugs that each hung a fresh boot (only the first is the milestone-3
stall that motivated this probe):**

1. **B staging used K as the coalescing modulus.** The 16-byte `cp.async` chunks
   must step by 8 along the tensor's *fast* axis so every smem dst is 16 B
   aligned. A is K-major (`c = g%kK`); B is MN-major, so N — not K — is the fast
   axis (`n = g%kNhalf, kk = g/kNhalf`). Writing `n = g/kK, kk = g%kK` makes `n`
   step by 1, so `&b(n,kk)` lands on a 2 B-aligned shared address; a 16 B
   `cp.async` to a misaligned dst **never retires**, `cp.async.wait_group 0`
   spins forever, and both CTAs sit at milestone **3** (before "staged") with no
   Xid — `progress CTA0=3 CTA1=3`. (The 1-SM 256 kernel already had the right
   `kk = g/kN, n = g%kN`.)
2. **`make_tiled_mma` must pin `Tile<_256,_256,_64>`.** The bare
   `make_tiled_mma(MMA_Atom<2SM>{})` folds K to the atom's 16, so the issue loop
   runs `size<2>(fA)=1` and computes only K=64/16 of the chunk → silently wrong
   C. Verify offline with `nvcc -ptx`: exactly **4** `tcgen05.mma.cta_group::2`
   for a K=64 chunk.
3. **A cluster barrier is required between staging and the MMA.** The 2-SM MMA
   reads *both* CTAs' smem halves, but `__syncthreads` only orders this CTA; the
   leader can issue before the follower's staging lands and read stale peer
   smem. CUTLASS doubles the full barrier's tx-bytes across the pair; a bare pair
   just needs `barrier.cluster.arrive.release.aligned` +
   `barrier.cluster.wait.acquire.aligned` after staging.

Non-issues confirmed against CUTLASS: `Allocator2Sm::free` is a plain per-CTA
`tcgen05.dealloc.cta_group::2` (the `mapa` handshake is only the pipeline's
TmemBarrier path — the probe deallocs without it and does not wedge), and the
readback is the same 128-row `Stride<_65536,_1>` tmem tensor the 1-SM 128-row
kernels use (do not go through 2SM `partition_C`; its fragment rank trips a
CUTE assert).

**Reboot recipe (documented because `setstate Restart` silently did nothing):**
`smtool setstate Restart` was killed by the ssh-session timeout before it fired.
Use `smtool machinerestart`, launched detached —
`setsid nohup /gwm/adcos/tools/smtool machinerestart >/tmp/r.log 2>&1 </dev/null &`
— and confirm the reboot by `cat /proc/uptime` resetting to a small value
(not by ssh returning).

#### Step 7: the full pipelined 2SM GEMM is correct — and the cluster still loses (2026-12-14)

Building on the probe, `kernels/gemm_tcgen05_2sm.cu` (256×256 cluster tile) and
`kernels/gemm_tcgen05_2sm_512.cu` (256×512, each CTA's full 512-col TMEM, two
256-N atoms at accumulator offset `+ni*256`), driven by a per-shape bench
(grid `(2, N/tile, M/256)`, cluster `(2,1,1)`) that was retired with those
kernels — `gemm_tcgen05_2sm_tma_bench` is the one that survived, and it runs v25.
Both are **bit-exact** (bad=0, maxerr=0) at 1024³ and 4096³. Speed at 4096³:

| kernel | cluster tile | intensity FLOP/B | TF/s | % HBM |
|---|---|---|---|---|
| 2SM cluster | 256×256 | 128 | 20.2 | 64% |
| 2SM cluster | 256×512 | 170 | **24.6** | 59% |
| single-CTA tcgen05 (step 3) | 256×256 | 128 | **29.6** | 94% |
| shipped cp.async mma.sync (step 4) | — | — | **36** | — |
| cuBLAS | — | — | 134 | — |

**The surprise: raising intensity (256×512, 128→170 FLOP/B) did not close the
gap** — it helped (20.2→24.6) but the wide tile is *still* slower than a single
256 CTA, and it runs at only **59% of HBM** (144 GB/s) while the single CTA hits
94%. So the cluster is **not DRAM-bound**: it's latency/sync-bound.

The overhead is the **per-chunk `barrier.cluster` round-trip** — mandatory,
because the 2-SM MMA reads the peer CTA's smem half, and a tcgen05 CTA is
hard-capped at 1 CTA/SM (step 5), so there is no co-resident CTA to fill the
bubbles while the two SMs rendezvous. The A/B proved the barrier is not optional
overhead you can drop: **compiling it out (flags bit 0) wedges the board** —
`CU 719 LAUNCH_FAILED` plus a D-state thread, not a fast-but-wrong answer.

How cuBLAS escapes this: it does **not** use a standalone cluster barrier. Its
`PipelineTmaUmmaAsync` full barrier is armed with `TmaTransactionBytes`
**doubled** across the pair — both CTAs' TMA arrivals report to the *leader's*
full barrier, so the MMA's own completion signal already implies "both halves
landed," with no separate rendezvous. Reproducing that means a TMA (or
async-proxy mbarrier-with-tx-count) pipeline, not the bare `barrier.cluster`
used here. That is the only remaining route to close the cluster gap; the naive
hand-written cluster pipeline measured here cannot beat the shipped 2-CTA/SM
mma.sync kernel.

**Implementation bugs hit building the pipelined version (all fixed):**
`Tensor a = mkA(), b = mkB();` on one line lets CTAD deduce `b` with `a`'s
layout type → compile error (split the declarations); the readback slab needs a
**tmem iterator** (`tCbase.data() + ni*256`), not a raw `uint32_t` base
(`make_tensor(uint32_t,...)` triggers "Dynamic owning tensors not supported");
the wide tile stages 3× 16 KiB per K-step (A + two B atoms), so 2 stages = 96
KiB + 1024 slack.

Full notes: `tcgen05-kernel-protocol-gotchas` / `tcgen05-1sm-floor-measured-thor` /
`tcgen05-2sm-cluster-protocol` memory files.

#### Step 8: CUTLASS's own SM100 kernel MATCHES cuBLAS on Thor (2026-12-14)

Step 7's hand-written cluster pipeline loses because it treats the copy engine,
the tensor-core instruction, and L2 locality as separate problems, and syncs
with a bare `barrier.cluster`. **cuBLAS's `cutlass3x_sm100_bstensorop_s256x256x64gemm`
solves all three together** — TMA feeding UMMA (`PipelineTmaUmmaAsync`, doubled
tx-bytes, no standalone cluster barrier), warp specialization, and L2-aware CTA
rasterization. The prior "TMA and tcgen05 are different" framing is the wrong
lesson: they must be used *together*, and the missing ingredient was
rasterization, not compatibility.

So we built CUTLASS's actual kernel for Thor and swept tile/cluster/stages/
swizzle (`cutlass_sm100_sweep.cu`, one binary, 7 configs). **With the 2×2 cluster
and a per-shape swizzle it matches or beats cuBLAS at every size:**

| shape | best config | CUTLASS SM100 | cuBLAS | % |
|---|---|---|---|---|
| 2048³ | 256×256 2SM **2×2**, swz 2–8 | 122.9–125.0 TF/s | 126–127 | **97–99%** |
| 4096³ | 256×256 2SM **2×2**, swz **4** | 125.7 TF/s | 131 | **96–98%** |
| 8192³ | 256×256 2SM **2×2**, swz **16** | 96.1 TF/s | 95.2 | **101%** |

All `bad=0`. Against the shipped cp.async mma.sync route (36 TF/s) this is
**3.4×**. Two measured levers:

1. **cluster 2×2 beats 2×1** — at 4096³ swz4, 2×1 = 121.5 (95%), 2×2 = 125.7–127
   (96–98%): the 4-CTA cluster reuses L2 better.
2. **the optimal swizzle is shape-dependent and non-monotonic** — 2048→2–8,
   4096→**4** (swz6 collapses to 61%, swz8 83%), 8192→**16** (swz4 only 80%,
   swz12 73%, swz24 57%). This is exactly what cuBLAS autotunes internally; a
   wrong swizzle drops below the shipped kernel, so it must be chosen per shape.

Other configs at 4096³ swz4 (all `bad=0`): 256×128 2SM 2×1 = 87.3 (65%),
128×128 1SM 1×1 = 70.4 (53%), 128×256 1SM = 86.3 (65%); explicit `StageCount<4/5>`
≈ auto (121); stages >5 exceed smem at this tile. **Only the full 256×256 tile
with a 2-SM 2×2 cluster is the right shape.**

(An intermediate run — 2×1 cluster, fixed swizzle — measured 92% at 4096³ and
84% at 8192³; those were superseded by the 2×2 + per-shape-swizzle numbers
above. A separate early `bad=233` was my own B-layout bug, fixed — see traps.)

**Getting CUTLASS to build and run on Thor (the actual work):**

1. **The TVM-bundled CUTLASS is gutted** — only `include/`, and every
   `builders/*.inl`, all of `util/`, and the examples are stripped, so
   `collective_builder.hpp` cannot compile. Install the complete one:
   `pip download --no-deps nvidia-cutlass==4.2.0.0`, unzip the wheel; headers are
   in `cutlass_library/source/include`, utils in `.../tools/util/include`, and
   `examples/71_blackwell_gemm_with_collective_builder` is the canonical
   construction to copy.
2. **CUTLASS 4.2 natively supports sm_101a** — `CUTLASS_ARCH_MMA_SM101A_ENABLED`
   is auto-defined from `__CUDA_ARCH_FEAT_SM101_ALL` and gates
   `TCGEN05_TMEM` / `TMA_SM100` / `LDSM` / `S8`.
3. **Cross-compile host+device as ONE `.cu`** with
   `nvcc -ccbin aarch64-linux-gnu-g++ -arch=sm_101a …`. A `.cpp` fails (device
   intrinsics `threadIdx` / `__syncthreads` are undefined). The aarch64 ELF
   embeds precompiled SASS, so it runs tcgen05 without the driver JIT that
   returns 218 `INVALID_PTX` (the wall from step "cuBLAS level").
   `build_cutlass_sm100.sh` is the exact recipe.
4. **Drive the standard device adapter** —
   `GemmUniversalAdapter<GemmUniversal<Shape<int,int,int,int>, CollectiveMainloop,
   CollectiveEpilogue>>`: host builds `Gemm::Arguments`, then `can_implement` →
   `initialize` (creates the TMA descriptors) → `run` (cluster launch). No manual
   `CUtensorMap` or `cuLaunchKernelEx`. Types: `arch::Sm100`,
   `OpClassTensorOp`, half/half, `LayoutA=RowMajor`, `LayoutB=ColumnMajor`,
   acc float, `MmaTileMNK=Shape<_256,_256,_64>`, `ClusterShapeMNK=Shape<_2,_1,_1>`,
   `KernelTmaWarpSpecialized2SmSm100`.

**Traps hit (all fixed, all recorded in the probe):** B must be stored
**`[N][K]` column-major** (`LayoutB=ColumnMajor` → UMMA `Major::K`); feeding a
`[K][N]` row-major buffer gave `bad=233` with values partly right — after
storing `[N][K]` it is `bad=0`. `make_cute_packed_stride` lives in
`tools/util/include`, not `include/`. A type alias does not emit into the cubin;
add an `extern "C" __global__` wrapper that forward-calls
`cutlass::device_kernel<GemmKernel>` (params `CUTLASS_GRID_CONSTANT`) to get a
launchable symbol. Swizzle is `arguments.scheduler.max_swizzle_size` (0 = none;
4–8 optimal, 16+ collapses to 46%).

Regression fix note: an earlier run reported `bad=233` at 4096³ and 60 TF/s —
that was the wrong B layout test, not the kernel; once B was `[N][K]` the same
tile went `bad=0` and, with swizzle 4, 122.9 TF/s.

Full notes: `cutlass-sm100-tma-umma-reaches-cublas-thor` /
`tcgen05-2sm-cluster-protocol` / `tcgen05-1sm-floor-measured-thor` memory files.

#### Step 9: the hand-written kernel's gap is STAGING ISSUE, not bandwidth or L2 (2026-12-14)

The question after step 8: can the *hand-written* CUDA kernel (no CUTLASS) reach
the same cuBLAS level? Steps 4–7 already closed the easy levers (swizzle +3–14%,
stage depth +/−0, tile 256×512 +intensity). To find what actually remains, measure
**feed efficiency in isolation** — a *single* 256×256 tile with very deep K, so
there is one cluster, operands stream once (no re-read, ~42 GB/s = **17 % of HBM**),
and bandwidth cannot be the limit. Then compare the achieved time to the pure
MMA time at the measured instruction ceiling (12.4 TF/s/CTA from `microbench.cu`;
2-CTA cluster ceiling ≈ 24.8 TF/s, i.e. 0.338 µs for a 256×256×64 chunk):

| kernel (1 tile, deep K) | K | measured | ideal MMA | **feed eff** | stall/chunk |
|---|---|---|---|---|---|
| v3 (4-stage ring, swz0) | 65536 | 1.642 ms | 0.346 ms | **21.1 %** | 1.27 µs |
| v3 | 262144 | 6.382 ms | 1.385 ms | **21.7 %** | 1.22 µs |
| v3 S=6 (5-deep lookahead) | 131072 | 3.34 ms | 0.69 ms | ~21 % | — |

**Decisive:** with infinite bandwidth headroom (17 % of HBM) and operands fully
streamed, the tensor core is still idle **~79 %** of every chunk, at a *fixed*
~1.2 µs stall. The stall does not shrink with deeper lookahead (S=6 ≈ S=4), so the
kernel is **not** latency-starved. It is **staging-issue bound**: each chunk every
one of the 128 threads issues **16 `cp.async`** (2048 LDGSTS/CTA to move 32 KiB/CTA),
then `__syncthreads`, then a `cluster_sync`, *before* the next `tcgen05.mma` can
issue. At ~1.5 GHz that staging burst is ~0.34 µs of pure issue plus latency — and
a tcgen05 CTA is hard-capped at **1 CTA/SM** (step 5), so there is no co-resident
CTA to hide it. The MMA itself is already async (PTX shows 4 `tcgen05.mma` then a
`commit` to an mbarrier, no per-instruction block); the serialization is the
*producer* side, not the consumer.

Cross-check that this is not the cluster barrier specifically: the **single-CTA**
coalesced kernel (`gemm_tcgen05_256_coal.cu`, *no* `barrier.cluster` at all) runs
29.6 TF/s = **17 % tensor-core busy per SM** (29.6/14 / 12.4), the *same* ~80 %
idle. So the cluster rendezvous is not the main cost either — the staging issue
loop is. (Attempting the same single-tile deep-K sweep on that single-CTA kernel
**wedged the board** into a D-state `[tcgen05_gemm_be]` partway through, the known
unrecoverable mode; rebooted. Use the 2SM kernel — which tolerates deep K — for
this measurement; the single-CTA number above is its normal 4096³ result.)

**Why cuBLAS/CUTLASS escape it — and why it needs the CUTLASS structure, not a
parameter:** cuBLAS reaches **72 %** tensor-core busy at 4096³. It does *not* issue
staging from the compute warps at all. Its `CollectiveMma` uses a dedicated **TMA
load warp** — one TMA instruction per stage (hardware copies the whole tile, no
per-thread LDGSTS issue), reported to an mbarrier with doubled tx-bytes, so the
UMMA consumer warp never blocks on staging issue and never needs a standalone
cluster barrier (step 7). That is the structural gap: **TMA + warp specialization
moves the 2048-instruction staging burst off the critical path entirely**, which
`cp.async` issued by the same 128 threads cannot do. No amount of swizzle, stage
depth, or tile-shape tuning replaces it — each was swept here and tops out at
12–17 % tensor-core busy.

**Honest conclusion:** the hand-written `cp.async` + tcgen05 kernel **cannot reach
cuBLAS with parameter tweaks**; it is staging-issue-bound at ~21 % feed efficiency
(24 TF/s), while CUTLASS's TMA-producer / UMMA-consumer pipeline reaches 96–101 %
of cuBLAS (step 8). Closing the gap *by hand* means re-implementing the TMA
producer + warp-specialized pipeline (the `PipelineTmaUmmaAsync` scheme) — i.e.
arriving back at CUTLASS. The shipped route therefore is: use the CUTLASS SM100
kernel (already at/above cuBLAS) rather than a hand-rolled `cp.async` cluster.

#### Step 10: TMA lifts the hand-written kernel — but the limiter is `cluster_sync`, not staging (2026-12-14)

Step 9 measured the *cp.async* ceiling; TMA is a different staging engine and a
different ceiling, so it deserves its own measurement. `kernels/
gemm_tcgen05_2sm_v5_tma.cu` is v3 with **only** the staging swapped: each CTA's
thread 0 issues two `cp.async.bulk.tensor` (A-half + B-half) with hardware
mbarrier tx-byte completion, instead of 2048 `cp.async` LDGSTS issued by all 128
threads. Same 256×256 tile, same 2×1 cluster, same tcgen05 MMA, same epilogue.
**Bit-exact (`bad=0`).**

| hand-written | 4096³ | % cuBLAS | single-tile feed |
|---|---|---|---|
| cp.async + tcgen05 (v3) | 25.0 TF/s | 19% | 21% |
| **TMA + tcgen05 (v5)** | **30.2 TF/s** | **23%** | **26.5%** |

So TMA does move the ceiling (+21%, per-chunk stall 1.27→0.94 µs). Two TMA
details that are required and cost a bug each:
- **TN layout**: make A *and* B K-major (A `[M][K]`, store B `[N][K]`), both with
  `Layout_K_SW128_Atom`, so each is one contiguous TMA box. B as MN-major
  interleaves its two 64-wide atoms every 1024 B → a single box writes garbage
  (`bad=196`).
- **SW128 box ≤ 64-half.** `cuTensorMapEncodeTiled` with `SWIZZLE_128B` rejects a
  128-element inner box (256 B); the inner box must be ≤ 128 B (64 half). Verified
  by encoding descriptors on-device (an encode touches no engine, so it's
  wedge-safe).

**Where the remaining stall goes (`kernels/gemm_tcgen05_2sm_v6_time.cu`,
`clock64` per phase, one cluster, deep K).** Per chunk ≈ 1.15 µs:

| phase | µs | removable by |
|---|---|---|
| TMA tx-arrival wait | 0.10 | already tiny (TMA is async) |
| **`__syncthreads` + `cluster_sync`** | **0.55** | **48 % — CUTLASS's doubled-tx full barrier** |
| MMA issue | 0.20 | — |
| mma-wait + refill TMA | 0.30 | deeper pipeline |

So a **dedicated TMA producer warp would not be the main win** — the tx-wait it
would hide is already 0.10 µs. The dominant cost is the **bare `barrier.cluster`
per chunk**. CUTLASS removes it by arming the leader's per-stage full barrier
with `size(AtomThrShapeMNK)=2`× the tx bytes, so both CTAs' TMAs report to the
*leader's* full barrier and one `consumer_wait` implies both halves landed — no
standalone cluster barrier.

**The clincher — same cluster shape, CUTLASS gets 92 %.** Running CUTLASS's own
sweep at 2×1 (its config 0, the identical cluster/tile to v5) gives **122.7 TF/s**
vs v5's 30.2. So the 4× gap is **not** tile, cluster shape, or TMA — it is the
pipeline *structure*: producer/consumer warp specialization, a deep multi-stage
async pipeline, and L2-aware scheduling, together. Isolating just the barrier
(v7 `gemm_tcgen05_2sm_v7_noclustersync.cu`, leader mapa-waits the peer's tx_bar)
**wedged the board** — the phase/arming order across the two CTAs is subtle, and
the only safe way to get it right is to reuse CUTLASS's `PipelineTmaUmmaAsync`
rather than hand-roll the full/empty dance.

**Bandwidth fact at 4096³:** v5 runs at 230–236 GB/s ≈ 96 % of HBM with **zero L2
reuse** (raw 1.07 GB / 4.55 ms). cuBLAS at 125 TF/s needs ~988 GB/s = 4× HBM, only
possible with ~4× L2 reuse. A 2-D super-group rasterization on v5 did **nothing**
(G 2/4/8 all ≈ 30 TF/s) because with a 2×1 cluster only **7 clusters** are
co-resident — too few to form a reuse group. L2 is 24 MB (queried). That reuse is
the *other* half of the gap, and it too comes from CUTLASS's scheduler.

#### Step 11: Reproducing `PipelineTmaUmmaAsync` — `cluster_sync` gone, and the wall is now purely HBM/L2 (2026-12-14)

Step 10 left the barrier as the top per-chunk cost and warned that hand-rolling
the full/empty dance wedged a board (v7). The right move is to reproduce the
**actual CUTLASS mechanism** first, then build on it. `kernels/
gemm_tcgen05_2sm_v8_2smtma.cu` does exactly that, as a minimal transform of v5:

- **The key that v7 missed:** CUTLASS's 2-SM TMA is not `SM90_TMA_LOAD`. It is
  `cp.async.bulk.tensor.2d.**cta_group::2**` (`SM100_TMA_2SM_LOAD[_2D]`), and it
  **masks the mbarrier pointer with `Sm100MmaPeerBitMask = 0xFEFFFFFF`** — that
  clears the peer bit, so *both* CTAs' transaction bytes update **CTA0's** own
  barrier. The leader then `mbarrier.try_wait`s *its own* `full_bar[p]`, and that
  single wait already implies the peer's half landed. That hardware aggregation
  is precisely what `cluster_sync` emulated in software.
- v7 wedged because it made the leader `mapa` to the peer's barrier and
  `mbarrier.try_wait` it *remotely* — but `try_wait.parity` is `.shared::cta`; it
  can only observe the executing CTA's own smem window, so a remote wait never
  flips. CUTLASS never waits a remote barrier; it redirects the *writes* instead.
- Leader-only `arrive_and_expect_tx` with the **doubled** count (`2·(A+B)=64 KiB`
  = `size(AtomThrShapeMNK)·(A+B)`), the faithful `TmaTransactionBytes`.
- Empty barrier unchanged: leader's `tcgen05.commit.cta_group::2…
  multicast::cluster` to mask `0x3` releases both CTAs.
- Both waits stay **bounded** (8000 `try_wait` retries), so a barrier bug fails
  out instead of wedging — the property that makes v5/v8 safe.

SASS confirms the recipe landed: `UTMALDG.2D.2CTA`, `UTCHMMA.2CTA`,
`UTCBAR.2CTA.MULTICAST`, and `ULOP3.LUT …, 0xfefffff8` (the peer-bit mask).

| hand-written | 4096³ | % cuBLAS | bad |
|---|---|---|---|
| v5 TMA + `cluster_sync` | 30.2 TF/s | 23% | 0 |
| **v8 TMA + 2SM-TMA aggregation** | **34.1–36.2 TF/s** | **26–27%** | 0 |

So `cluster_sync` was real (≈ +12 %) but **not** the big gap. **v9**
(`gemm_tcgen05_2sm_v9_time.cu`, `clock64` on v8) decomposes the leader's per
chunk: at 4096³ `full_bar` wait 0.41 µs / MMA issue 0.20 / empty wait 0.14; at
2048³ all three shrink to 0.14 / 0.20 / 0.14. The tracked stalls are now small
and balanced — nothing like the old 0.55 µs `cluster_sync`.

**Why it's still 26 %, and why it isn't the pipeline any more.** Bandwidth, not
structure:

| size | bytes if zero-reuse | measured | working set | regime |
|---|---|---|---|---|
| 1024³ | 16.8 MB | 81 GB/s | 4 MB | wave/occupancy (16 tiles ÷ 7 clusters) |
| 2048³ | 134 MB | 166 GB/s | 16 MB (fits 24 MB L2) | latency |
| 4096³ | 1074 MB | **265 GB/s ≈ 100 % HBM** | 128 MB | **DRAM-bound, zero L2 reuse** |

At 4096³ v8 reads the raw 1.07 GB at HBM peak with **zero reuse** (4.05 ms ≈
1.07 GB / 265 GB/s). cuBLAS does it in 1.04 ms, which needs reading only ~256 MB
→ **~4× L2 reuse**. Deeper stages (S=4 vs 6) change nothing; a 2-D super-group
rasterization changes nothing (G 2/4/8/16 all ≈ 34–36 TF/s) because a 2×1 cluster
puts only **7 clusters** co-resident — too few to form a reuse group.

**The clincher, now re-confirmed on the same boot:** CUTLASS's own 2×1 reference
(identical cluster, tile, 2SM MMA, TMA) runs **122.6 TF/s = 93 %** of cuBLAS at
4096³ (`cutlass_sm100_bench 4096 4096 4096 10 4`), `bad=0`. Same primitives as
v8, 3.6× the throughput. The entire remaining gap is CUTLASS's **persistent,
L2-aware tile scheduler** — the rasterization that keeps A/B panels resident
across the tile grid. The barrier topology (reproduced here) and the staging
engine (TMA) are necessary but not sufficient; the scheduler is the rest.

**Verdict (updated):** a hand-written TMA + tcgen05 kernel with the faithful
`PipelineTmaUmmaAsync` 2-SM-TMA barrier reaches **26–27 %** of cuBLAS, bit-exact,
no wedge. The path to 90 %+ is now purely the **persistent L2-tiled scheduler**,
not the pipeline — a clean, separate next stage (stage C-2).

#### Step 12: The real limiter was the *epilogue* (local-memory spill), not L2 — 26 % → 40 % (2026-12-14)

Chasing "L2 reuse" first (a persistent kernel, `gemm_tcgen05_2sm_v10_persist.cu`)
**regressed** (29 vs 34 TF/s) — round-robin tile assignment plus a per-tile
`epi_bar`+`cluster_sync` that bought no reuse. That sent me back to *measure*
instead of assume. Two probes reframed everything:

**(a) Read-only HBM bandwidth** (`bw_probe.cu read`, pure streaming reads):
243 GB/s at 1 GiB and 128 MiB (the real HBM *read* peak), but **803 GB/s at 16
MiB** (fits the 24 MB L2). So L2 gives ~3.3× — and the 4096³ working set (128 MB)
does *not* fit, but 2048³'s (16 MB) does.

**(b) Epilogue isolation** (`gemm_tcgen05_2sm_v11_noepi.cu`, `-DNOEPI` skips the
global store):

| 4096² | epi | **no-epi** | epi share |
|---|---|---|---|
| K=64 | 2.50 ms | 0.37 ms | **85 %** |
| K=4096 | 4.04 ms | 2.33 ms | **43 %** |

Even at K=4096 the epilogue was **43 % of wall time**, and with it removed the
mainloop already runs 2.33 ms = **59 TF/s**. So v8's 34 TF/s was *not* a DRAM
wall — the epilogue was.

**Root cause:** v8's epilogue loaded the whole 128×256 accumulator slab into
`rAcc` = 256 floats/thread (1 KiB). `ptxas -v` shows it **spilled as a 1040-byte
stack frame** (local memory) → a fully serial TMEM→local→gmem path at ~6.7 µs/tile,
and the register→gmem map is uncoalesced (lanes own different rows).

**Fix** (`gemm_tcgen05_2sm_v12_epi.cu`): chunk the epilogue along N (64-col steps),
TMEM→regs in small pieces, convert to fp16 and **stage through the now-free smem
ring**, then a coalesced 16-byte-vector global store. `ptxas`: 1040 → **16-byte
stack, 0 spills**, 88 regs. Cost: epilogue 2.13 ms → 0.36 ms (K=64), i.e. **~6×**;
stack/coalescing, not the tensor-core path, was the whole story.

| size | v8 (spilled epi) | **v12 (fixed epi)** | % cuBLAS |
|---|---|---|---|
| 1024³ | 10.4 (17 %) | **24.0** | 41 % |
| 2048³ | 21.2 (17 %) | **45.5** | 36 % |
| 4096³ | 34.1 (26 %) | **49.5–50.4** | **40 %** |

Bit-exact (`bad=0`) everywhere, no wedge. **One epilogue fix: 26 % → 40 % of
cuBLAS** (2.5× over the original cp.async v3). The remaining walls are now
distinct and small: the mainloop is ~1.8× L2 reuse already (no-epi runs 1 GB /
2.33 ms = 439 GB/s > 243 HBM peak, from the 7 co-resident clusters sharing A
rows), and 50→59 TF/s is the last 19 % of epilogue-overlap. Pushing past 59 needs
the true persistent L2-tiled scheduler; the epilogue fix was the prerequisite
that makes its payoff real.

**The swizzle comes back — it was masked by the spill.** Once the epilogue no
longer dominates, the 2-D super-group rasterization that "did nothing" in Step 10
now bites hard. `l2swiz` = G (a G×G group of tiles visited contiguously so its
A-rows and B-cols stay in L2):

| size | G=0 | best G | TF/s | % cuBLAS |
|---|---|---|---|---|
| 2048³ | 45.4 | any | 45.4–45.6 | 36 % |
| **4096³** | 50.4 | **2** | **63.0–63.3** | **50 %** |
| **8192³** | 47.0 | **2** | **58–60.5** | **63 %** |

2048³ is swizzle-insensitive because its whole A+B (16 MB) already fits the 24 MB
L2. For 4096³/8192³ the working set exceeds L2, and G=2 beats row-major by ~25 %
(7 co-resident clusters + a 2×2 group ⇒ each group's 4 tiles share one A row and
one B col). G grows worse (8/16) because a bigger group overruns the 7-cluster
concurrency. This mirrors Step 10's CUTLASS observation (optimal swizzle is
shape-dependent, non-monotone) — it only looked inert while the epilogue spilled.

**Persistent variant** (`gemm_tcgen05_2sm_v13_persist_epi.cu` = v10 + v12's fixed
epilogue) was tried and still loses to non-persistent (45.9–48.7 vs 63 at 4096³):
per-tile `epi_bar`+`cluster_sync` cost plus round-robin round-trips exceed the
reuse a good per-launch swizzle already recovers. **The shipped recipe is
non-persistent v12 + shape-chosen swizzle (G=2 for 4096/8192, G=0 for 2048).**

Net hand-written arc: **cp.async v3 19 % → TMA v5 23 % → 2SM-TMA barrier v8 26 %
→ fixed epilogue v12 40 % → +swizzle 50 % @4096³ (63 % @8192³)**, all bit-exact,
no wedges. The last big lever left is a *true* persistent tile scheduler with
per-tile epilogue overlap (accumulator pipeline); the epilogue-spill fix and the
swizzle re-discovery above are the two that moved the needle most.

#### Step 13: Finishing the epilogue — coalesced store + wide TMEM load (50 % → 65 % @4096³)

With the swizzle in place, the epilogue was still the top cost (no-epi 77.5 vs
epi 62.7 TF/s at G=2). Decomposed with staged builds:

| 4096³ G=2 | TF/s | added cost |
|---|---|---|
| no-epi (v11) | 77.5 | — |
| + TMEM read + smem fill (v15) | 72.5 | 0.12 ms |
| + gmem store (v14) | 62.7 | **0.30 ms** |

Two fixes, both purely about memory-instruction shape:
- **Warp-coalesced store (v16).** v14 gave each *thread* a whole row, so a warp's
  32 lanes wrote 32 rows `N·2`=8 KiB apart → 32 scattered sectors at 112 GB/s.
  v16 has each *warp* cover one row (lane `l` writes vector `l, l+32, …`), so a
  warp touches 512 B of one contiguous row. Store cost collapses; epilogue
  0.42 → 0.21 ms. (v14 itself — fewer `__syncthreads` — was a **no-op**: the
  serialization, not the sync count, was the cost.)
- **Wide TMEM load (v17).** `SM100_TMEM_LOAD_32dp32b1x` is 1 float per
  instruction (256/thread/tile). `32dp32b16x` does 16 → ~16× fewer TMEM
  instructions, 76 regs, no spill.

| size (best G, S=4) | v12 | **v17** | % cuBLAS |
|---|---|---|---|
| 2048³ | 45.4 | **69.2** | 55 % |
| **4096³** | 63.0 | **81.8** | **65 %** |
| **8192³** | 60.5 | **73.4** | **78 %** |

v17 at 4096³ now runs right up against where v11's (still-spilled) dummy epilogue
sat. But v11's "no-epi" still did the old spilled `32dp32b32x` TMEM read — it was
never a clean mainloop number. `gemm_tcgen05_2sm_v18_mainlooponly.cu` (`-DNOEPI`
skips the *entire* epilogue) gives the true ceiling:

| 4096³ G=2 S=4 | TF/s | ms |
|---|---|---|
| **mainloop only (v18)** | **91.5** | 1.502 |
| with epilogue (v17) | 81.3–81.8 | 1.690 |

So the epilogue still costs ~11 % (0.19 ms) of wall time even with the wide load
and coalesced store — it is *not* fully hidden, because it runs after the
mainloop with nothing to overlap against in a non-persistent kernel. The mainloop
ceiling itself is 91.5 TF/s = **73 % of cuBLAS**, limited by ~2.5× L2 reuse at G=2
(vs cuBLAS's ~4×) and per-SM MMA occupancy. (No-epi at 2048³/without swizzle sits
lower still — wave quantization.) Next levers, largest first: (a) epilogue overlap
needs a persistent kernel with double-buffered TMEM accumulators (accumulator
pipeline) — but the naive persistent variant regressed because round-robin tile
assignment destroyed swizzle locality, so it must use contiguous-chunk assignment;
(b) 2×2 cluster for more reuse. Everything bit-exact `bad=0`, no wedges.

#### Step 14: The dedicated TMA producer warp — 98–100 TF/s (75 % @4096³), and the true ceiling is 88 % (2026-12-14)

Step 13's remaining 11 % "epilogue" cost was a symptom; the cure is the same one
CUTLASS uses: **warp specialization**. `gemm_tcgen05_2sm_v19_time2.cu` timed the
v8 loop and found the mainloop itself stalling ~0.29 µs/chunk on the `full_bar`
(TMA arrival) — the single-threaded loop paid that *plus* a `__syncthreads` and
the refill's `mma_bar` wait, all on the MMA-issue critical path. `v20_prodwarp.cu`
splits the roles:

- **warp 1** (both CTAs) is a dedicated TMA producer, gated only on the slot's
  `mma_bar` (empty);
- **warp 0** (leader of the pair) is the MMA consumer, gated only on `full_bar`;
- a dedicated `done_bar` (`tcgen05.commit.cta_group::2…multicast` mask `0x3`)
  releases the epilogue. No `__syncthreads` in the loop, so MMA issue never
  blocks on refill.

The win is real and stage-depth-sensitive (`gemm_v20` at 4096³, G=2, interleaved
with cuBLAS in the same run):

| 4096³ G=2 | TF/s | vs cuBLAS (≈130) |
|---|---|---|
| v17 (single loop), S=4 | 81.3 | 62 % |
| v20 producer warp, S=3 | 86.8 | 67 % |
| v20 producer warp, S=4 | 96–98 | 74 % |
| **v20 producer warp, S=6** | **100.4** | **76 %** |

(Percentage-vs-cuBLAS moves run to run with the board clock; absolute TF/s is the
stable signal. The committed d610d15 run read 98.6 TF/s = 80 % because cuBLAS
caught a lower-clock baseline that pass — same kernel, same 96–100 TF/s band.)

`v21_noepi.cu` (`-DNOEPI` on the v20 producer-warp kernel) gives the **true**
mainloop ceiling with the producer warp in place:

| 4096³ G=2 S=4 | TF/s | vs cuBLAS |
|---|---|---|
| **mainloop only (v21)** | **111.3** | **88 %** |
| with epilogue (v20) | ~98 | ~76 % |

So the producer warp lifted the *mainloop* to 88 % of cuBLAS — the staging/issue
gap is essentially closed — and the residual ~12 % is the epilogue that still runs
**after** the mainloop with nothing to overlap against in a non-persistent kernel.
That is exactly what the double-TMEM-accumulator overlap (pending `v22`) targets;
the naive persistent variant without contiguous-chunk tile assignment is a
deferred dead end (Step 13 note).

Shape sweep at S=6 (best stage depth for this kernel):

| size | G | TF/s | vs cuBLAS |
|---|---|---|---|
| 2048³ | 2 | 85.8 | 68 % |
| **4096³** | **2** | **100.4** | **76 %** |
| 8192³ | 2 | 79.7 | 80 % |
| 4096³ | 4 | 98.9 | 77 % |
| 4096³ | 0 | 59.3 | 45 % |

Swizzle still matters (G=0 halves throughput at 4096³); S=6 (192 KiB smem, launch
`smem = 6·32768+1024 = 197632`) beats S=4 by ~4 %. All builds bit-exact `bad=0`.

#### Step 15: Persistent double-accumulator epilogue overlap (v22) — a DEAD END (2026-12-14)

The last 12 % is the epilogue running after the mainloop with nothing to overlap.
`v22_overlap.cu` attempts the cure: persistent, 2 TMEM accumulator stages
(cols 0–255 / 256–511), a dedicated epilogue warpgroup (warps 4–7) so tile t's
epilogue drains while tile t+1's MMA issues. It is **correct** (`bad=0`) but
**slower, 34–57 TF/s vs v20's 100** — no configuration rescues it:

| v22 config (4096³) | TF/s |
|---|---|
| contiguous chunks, G=2 | 34 |
| round-robin over swizzled order, G=2/4/8/16 | 57 / 57 / 57 / 55 |
| nclusters = ntiles (1 tile/cluster == v21's work), NOEPI | **56.8** |
| (v21 reference, 128 threads, NOEPI) | **111.3** |

The nclusters=ntiles row is decisive: with *identical* per-cluster work and the
epilogue switched off, v22's mainloop is still half of v21's. So the loss is
**not** persistence, tile assignment, or swizzle — it is the **256-thread / 8-warp
structure** itself: four epilogue warps busy-poll `acc_ready` through the whole
mainloop and the MMA/producer share an SM with them. (Round-robin over the
*swizzled* linear order was still needed to recover L2 locality from 34→57; unlike
v13's mistake of round-robining the raw index.)

Two mechanical bugs in the first v22 attempt **wedged the board** (needed
`smtool machinerestart`, ×3 this session) and are fixed in the committed file:
1. **smem overflow** — v22's epilogue runs *concurrently* with the producer, so it
   cannot alias the stage ring; it must live *after* it. The ring at S=4 is already
   128 KiB, so the 64 KiB epilogue buffer started out of bounds → OOB smem writes.
   Launch smem must be `NSTAGES*32768 + 65536 + 2048` (S=4 = 198656), not 132096.
2. **thread count** — the epilogue is warps 4–7 (TMEM datapath needs a
   warpgroup-aligned 128) and `bar.sync 1,128` needs all four; a 192-thread launch
   leaves warps 6–7 nonexistent → that named barrier never completes → permanent
   hang. Hard-required 256 threads.
3. the "bounded" wait was 8000×1 ms = **2.2 h** (indistinguishable from a wedge);
   now 400×1 ms = 0.4 s, so a logic bug fails out fast.

**Conclusion: v20 (producer warp) is the deliverable** — 4096³ ~76 %, 8192³ 80 %,
true mainloop ceiling 88 %. Epilogue overlap would need the epilogue to *not* cost
an SM's issue bandwidth (e.g. fewer epilogue warps, or draining through the MMA
warp's idle slots), which is a larger redesign than this probe justifies.

#### Step 16: TMA store for the epilogue (v23) — correct, but the 9 % is HBM-write-bound, not instructions (2026-12-15)

CUTLASS's SM100 epilogue does SMEM→GMEM with `SM90_TMA_STORE` (one thread issues a
`cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` the DMA engine drains),
not 128 per-lane vector stores. `v23_tmastore.cu` is v20 with exactly that swap:
the epilogue's existing smem tile (`epi_smem`, row-major fp16) is published with
`fence.proxy.async.shared::cta` then moved by one bulk-tensor copy per chunk; the
host builds a `td` tensor map {N:64, M:128, SWIZZLE_NONE} per N-chunk. Correct,
`bad=0`, no wedge (74 regs, 0 spill). **But throughput is unchanged from v20:**

| 4096³ G=2 S=6 | TF/s | vs cuBLAS |
|---|---|---|
| v20 (SIMT coalesced store) | 100.8 | 76 % |
| v23 (TMA store, serial: fill-all→1 store) | 101.0 | 76 % |
| v23b (TMA store, overlapped per-chunk) | 100.4 | 76 % |
| **v23 `-DSKIPSTORE` (fill only, no gmem write)** | **109.1** | **84 %** |
| mainloop ceiling (v21 no-epi) | 111.3 | 88 % |

The `-DSKIPSTORE` row is the attribution: the **TMEM→reg→smem fill is nearly free**
(109 vs the 111 ceiling), and the gmem store costs **109 → 100 = ~9 %**. The
arithmetic says why: the output is 4096²×2 B = 32 MiB written once; the added
0.110 ms is 32 MiB / 0.110 ms = **305 GB/s ≈ HBM write bandwidth**. So the epilogue's
residual cost is the *unavoidable HBM write of the output*, not store instruction
overhead — TMA store does it with ~4 instructions instead of thousands, but the
bytes still cross the same bus. In a **non-persistent** kernel that write happens
*after* the MMA with nothing to hide it under, so it is fully exposed. cuBLAS pays
the same bytes but hides them under the next tile's MMA (persistent + accumulator
pipeline) — which is precisely v22's *idea*; v22 failed on *structure* (4 idle
epilogue warps polling), not concept. Recovering the last 9 % therefore requires a
correct persistent overlap, not a better store instruction.

**v24 (persistent overlap) — DEADLOCKED, do not run.** Built exactly that: v23
made persistent (128 threads, same warp split, single accumulator, only the TMA
store deferred across tiles) so tile t's write drains under tile t+1's mainloop.
Single-tile behavior is byte-identical to v23, but the **second tile in a cluster
deadlocks** and wedges the board (needs `smtool machinerestart`) — reproduced 4
ways, all deadlocking:

| v24 variant | outcome |
|---|---|
| continuous global chunk index (`gc`), phase toggles carried across tiles | deadlock |
| per-tile barrier re-init + `cluster_sync` in the loop | deadlock |
| divergence-free `fail_flag` (no mid-block break) | deadlock |
| per-tile phase-array reset (valid since `nchunks % kStages == 0`) | deadlock |

The failure is specifically in **re-running the 2SM warp-specialized mainloop for
a second tile within one cluster launch** — not the store overlap, not phases per
se (the single-tile path proves the per-tile code). Root cause not yet isolated.
Note the bounded-wait safety net (`wait_bar` ~0.2 s) does **not** save it: the
deadlock is in a hardware barrier / cluster handshake, not a `mbarrier.try_wait`,
so the kernel spins in D-state regardless. That is why every attempt cost a
machine restart. **Status: parked.** v20 (76 %) + v23 (TMA store) stand; the last
9 % needs a from-scratch accumulator-pipeline like CUTLASS's `AccumulatorPipeline`
with its own dedicated warp roles, which is a bigger redesign than warranted here
— and not safely iteratable on the shared board at ~4 min/restart.

#### Step 17: Dedicated warp roles + `AccumulatorPipeline` (v25) — the 9 % is recovered (2026-12-15)

Step 16's verdict was "the last 9 % needs a from-scratch accumulator pipeline with
dedicated warp roles". `kernels/gemm_tcgen05_2sm.cu` is that, and it
works. **4096³ 114-117 TF/s (87-92 % of cuBLAS), 2048³ 118 (94 %), 1024³ 67-70
(110-115 %), 8192³ 84 (84 %) — all `bad=0`.** vs v20's 100/85/—/79 that is
**+16 % at 4096³ and +38 % at 2048³**.

**Why v24 wedged (root cause, finally).** Not mysterious: v24 kept the 128-thread
v23 body and wrapped it in a per-tile loop, but its epilogue passes
`__syncthreads()` **once per N-chunk (4×/tile)** while the producer/MMA warps pass
it **once per tile**. Same physical barrier 0, expected count 128, different
per-tile pass counts → generations desynchronize after the first chunk and the
block hangs. No phase bookkeeping or barrier re-init fixes a mismatched-pass-count
barrier. v24 was architecturally unfixable, not subtly buggy.

**The architecture (mirrors `sm100_gemm_tma_warpspecialized.hpp`).** 256 threads:
warp 0 (leader CTA) = MMA issuer, warp 1 (both CTAs) = TMA producer, warps 2-3
parked, warps 4-7 (both CTAs) = 128-thread epilogue warpgroup (the TMEM
subpartition mapping). **No `__syncthreads` and no `bar.sync` in the steady state**
— each group synchronizes only on barriers it owns, so no group can be held
hostage by another's pass count.

`AccumulatorPipeline` = a ring of **TMEM accumulator stages** with full/empty
barriers (`PipelineUmmaAsync`). MMA warp: wait `acc_empty[s]` → K-loop → commit
`acc_full[s]` (tcgen05.commit multicast 0x3). Epilogue warpgroup: wait
`acc_full[s]` → read TMEM → arrive `acc_empty[s]` → *then* convert/stage/store.
The MMA warp therefore runs **up to 2 tiles ahead** of the epilogue.

**Correcting an earlier claim in this repo:** the stage count is **2**, not 1.
`sm100_umma_builder.inl:259` is `TotalTmem / (CtaTileM * CtaTileN)` and
`CtaTileShape = TileShape / AtomThrShapeMNK` = **128×256 per CTA** (not the
256×256 cluster tile), so `(128·512)/(128·256) = 2`, capped at 4. Two stages ×
256 columns = 512 = all of TMEM. So CUTLASS *does* double-buffer accumulators at
our exact shape.

**Release-before-store is the whole trick**
(`sm100_epilogue_tma_warpspecialized.hpp:886`): the accumulator stage is released
right after the **last TMEM load**, before the R→S copy and before the TMA store.
MMA(t+1) starts while the epilogue is still converting and DMA-storing tile t.
That is exactly the HBM-write exposure (`-DSKIPSTORE`: 109 vs 111 TF/s ceiling) that
v23 could not hide because it had nothing to hide it under.

**Phases are pure functions of the loop index** — never incremental, never relying
on "the ring returns to parity at tile boundaries" (one of v24's fragilities):
`full_bar/mma_bar` at global chunk `gg` → `(gg/kStages)&1`; `acc_full` at tile `t`
→ `(t/kAccStages)&1`; `acc_empty` → `1 ^ ((t/kAccStages)&1)` (it starts empty, so
the first two acquires pass).

**Per-shape swizzle matters more than before** (persistent, so each cluster owns a
whole strip): 8192³ is **84 % at G=2** but 67 % at G=4 — with K=8192 a row panel is
4 MiB and 7 live clusters × 2 panels > the 16 MiB L2, so only an aggressive tight
swizzle keeps the shared K-slice resident. 4096³ G=4 (87 %), 2048³/1024³ G=0.

**Harness traps paid for in board restarts (three of them):**
- The bench's legacy default smem (99 KiB) and default `nclusters=0` are wrong for
  a persistent kernel needing `ring + 64 KiB epi`: the epilogue writes **past the
  end of dynamic smem**, which is not a clean fault — it wedges the GPU in
  D-state. `isV25` now defaults smem to the cubin's `4·32768+65536+2048 = 198656`
  and nclusters to 7, and forces `nthreads=256`.
- The kernel now **self-checks** `kSmemFor > smem_size` (new 9th arg) and returns
  before touching any barrier; verified: prints `v25 ERROR: needs 198656 B` and
  exits with no D-state process. Never rely on a host-side constant matching the
  cubin — pass the real size in.
- DAG stop (`sudo systemctl stop gwm-em-daemon`, password `nvidia`) is needed
  before experiments, but the recovery tool `smtool` needs **that same daemon's
  StateManager socket**: `smtool machinerestart` fails with
  `Connect to StateManager failed` until you `systemctl start gwm-em-daemon`
  again. Binary is `/gwm/adcos/tools/smtool`, not `/gwm/adcos/bin/`.

Build (cubin must be aarch64 SASS; the driver PTX JIT rejects tcgen05):
```
SDK=/opt/gwm/nv_sdk/thoru/thoru-x86_64/cuda/usr/local/cuda-12.8
CL=/tmp/cutlass_pkg/unpack/cutlass_library/source/include
UTIL=/tmp/cutlass_pkg/unpack/cutlass_library/source/tools/util/include
$SDK/bin/nvcc -ccbin aarch64-linux-gnu-g++ -arch=sm_101a -std=c++17 \
  --expt-relaxed-constexpr --expt-extended-lambda -cubin -DNSTAGES=5 \
  -o v25s5.cubin kernels/gemm_tcgen05_2sm.cu \
  -I$CL -I$UTIL -I$SDK/targets/aarch64-linux/include
# run on the board:
./bench v25s5.cubin 4096 4096 4096 10 4 vkop_tcgen05_gemm_f16_2sm 231424 7
```
(`NSTAGES=4` → 198656 B is the default cubin; `NSTAGES=5` → 231424 B is the max
the 227 KiB opt-in allows, and is what the numbers above use.)

**Where the remaining 11 % actually is** (isolation builds, same boot, 4096³ G=4):

| build | TF/s | what it means |
|---|---|---|
| `-DNOEPI` (wait acc, release, no TMEM read / convert / store) | **124.3** | mainloop + accumulator-pipeline ceiling = 95.6 % of cuBLAS |
| `-DSKIPSTORE` (full epilogue, no gmem write) | **123.9** | the fill (TMEM→reg→smem) is essentially free |
| full | 115.8–116.9 | 89 % of cuBLAS |

So **the mainloop has no gap left** — its 124.3 matches CUTLASS's own 125.7 at this
shape. The whole residual is the output write: `SKIPSTORE` at 123.9 vs full at
116 means ~94 % of the 6.2 % exposure is the TMA store draining. Note the average
write rate over the run is only 28 GB/s (32 MiB / 1.18 ms), so this is **not**
bandwidth-bound — the stores are simply **bunched at the tile boundary**. If the
0.080 ms exposed window had to absorb them it would need 419 GB/s.

Two things tried and **rejected, with measurements**:
- **Hoisting the `fence.proxy.async` out of the chunk loop** (one per tile instead
  of four): **WRONG** — `bad=15/256`. The fence only orders smem writes that have
  already executed, so chunks 1..3 were still unwritten when their stores were
  issued. CUTLASS fences per subtile for exactly this reason. Throughput was
  unchanged anyway (116.9 vs 116.2, noise), so the fence is not the bottleneck.
  The per-chunk fence is restored and commented in the kernel.
- **Trading ring depth for a double-buffered epilogue buffer** (`S=3` + 2×64 KiB
  = the same 231424 B): `S=3` mainloop ceiling is only **119.2** vs `S=4`'s
  **124.0** and `S=5`'s **124.3**, so the lost stage costs more than a second
  epi buffer can win. Ring depth dominates: S=3 106.2, S=4 113.0, S=5 115.8 full.

**Ring depth must match the cubin.** Launching the S=5 cubin with a smaller smem
makes the kernel's `kSmemFor` self-check return immediately (by design), and the
bench then reports a nonsense 2421 TF/s because nothing ran. Build a matching
cubin per `NSTAGES` — the smem arg is not a tuning knob, it is a contract.

**8192³ is a different story** and not an epilogue problem: `-DNOEPI` there is
**94.4 at G=2 vs 72.8 at G=4**, i.e. the *mainloop itself* is L2-bound at K=8192,
and the full build's extra 64 MiB of output traffic squeezes L2 further (82-84).
cuBLAS is also only 100 at this shape.

##### 8192³ epilogue decomposition (four points, one boot, 2026-12-15)

Resolved at ncl=5, G=2 on a freshly-restarted board. All four builds have
distinct SASS, verified with `cuobjdump -sass` (the macro is easy to get wrong —
see the trap note below):

| build | ms | TF/s | SASS signal | what it holds constant |
|---|---|---|---|---|
| `-DNOEPI` | **10.87** | 101.4 | `LDTM=0 F2FP=0` | mainloop + accumulator pipeline only |
| `-DSKIPSTORE` | **10.82** | 101.4 | `LDTM=4 UTMASTG=0` | + full TMEM→reg→smem fill, no write |
| `-DEPI_STORE_EVERY` | **11.29** | 97.5 | `UTMASTG=1` | + 1/4 of the output bytes (`if (ci==0)`) |
| full | **12.02** | 90.8 | full | + all 4/4 output bytes |
| cuBLAS | 10.99 | 100.1 | — | — |

Two conclusions, both now measured rather than inferred:

1. **The fill is free** (10.82 vs the 10.87 ceiling) — TMEM→reg→smem hides under
   the mainloop, exactly as Step 16 found at 4096³.
2. **The whole ~1.2 ms exposure is the gmem write**, and it is *not* linear-free:
   the first quarter costs 0.47 ms and each further quarter ~0.24 ms. A standalone
   TMA-store probe (`tma_store_bw_probe.cu`) writes the same 128 MiB at **240
   GB/s / 0.56 ms** with as few as 10 CTAs and any box width (128 B rows ≈ 512 B
   rows, within 2 %), so the store instruction shape and the CTA count are both
   cleared. What it costs inside the kernel is the store competing with the
   mainloop for HBM, not a slow store path — so the remaining lever at K=8192 is
   *fewer output bytes per unit of compute* (i.e. a larger tile), not the epilogue.

**Trap: `-DSKIPSTORE` is not portable between these kernels.** In v23 the fill
survives (`__syncthreads()` keeps the smem write alive; `F2FP=32`), so its
"fill is free" reading is valid. In v25 the same macro also deletes the fill
(`F2FP=0`, `LDTM=0`) — a *second copy of NOEPI* — which silently invalidates the
attribution. Before trusting any isolation build here, confirm the opcode you
mean to keep is still in the SASS:

```
$SDK/bin/cuobjdump -sass <cubin> | grep -c -E 'UTMASTG.2D|LDTM|F2FP'
```

Expected: base `1/4/32`, SKIPSTORE `0/4/32`, EPI_STORE_EVERY `1/4/32`, NOEPI `0/0/0`.

**NODRAIN (drain isolation) is a no-op here.** Deleting the per-tile
`cp.async.bulk.wait_group.read 0` (a build with wrong results) moved 8192³ by
~0.1 ms, so the store drain genuinely hides under the next tile's mainloop and a
second epilogue smem buffer would buy nothing.

#### Step 17b: wiring v25 into the MatMul route — and why the device gate is a compute-capability query (2026-12-15)

`cuda::gemm_tcgen05` (`core/CudaBridge.cpp`) is the production entry point;
`ops/Matmul.hpp` calls it for a dense fp16, `transB=1`, 256/256/64-tiled shape
and tags the route **`cuda_f16_tc`** so a diag run can tell it from `cuda_f16`.

**It does NOT go through the CUDA-launch extensions, and that is structural, not
a shortcut.** Two independent blockers, both confirmed:

1. The in-command-buffer path caps dynamic smem at **49152 B**; v25 needs
   **231424 B** (5-stage ring + 64 KiB epilogue).
2. `VkCuLaunchInfoNVX` / `VkCudaLaunchInfoNV` have **no cluster dimension**, and
   v25 is a 2-SM `cta_group::2` cluster. Only `cuLaunchKernelEx` +
   `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` can express that.

(Step 18 independently measured that NVX *dies with `DEVICE_LOST`* on a tcgen05
cubin, which is the same wall from the other side.) So the route runs on the
libcuda context the dmabuf fallback already owns and uses `foreign_queue_hook`
exactly like `gemm_f16_fallback`, because otherwise in graph mode it would read
A/B before the producing dispatches ran. Its handoff is asynchronous when the
Vulkan device can export a timeline semaphore as an opaque fd AND libcuda
reports `CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED`: a dedicated
non-blocking CUDA stream waits on the submitted segment's exported timeline
(`cuWaitExternalSemaphoresAsync`), runs the kernel, signals a bridge-owned
exportable timeline (`cuSignalExternalSemaphoresAsync`), and the hook chains
that `done_sem`/`done_val` into the next Vulkan segment; there is no host wait
and no `cuCtxSynchronize`. Imported dmabuf mappings, the imported `after`
semaphore and the Vulkan buffers themselves stay in a bounded pending list and
are released from a CUDA completion event (`cuEventQuery`); a round/level drain
calls `cuda::reclaim_async`. Without that interop (or outside graph mode) the
old host-wait path remains.

**The device gate (the Ampere question).** `tcgen05.mma` does not exist before
Blackwell, so there is no cubin to load and no in-kernel fallback. Three
conditions, each a different failure mode kept distinguishable:

| gate | where | why |
|---|---|---|
| compute capability **exactly the arch the cubin was built for** | runtime, `cuDeviceGetAttribute(75/76)` | Vulkan exposes no SM version — `VkPhysicalDeviceProperties2` has vendor/device IDs and a driver version, none of which is a compute capability. CMake derives the expected `major.minor` from `VKOP_CUDA_ARCH_TCGEN05` and passes it as `VKOP_CUDA_TCGEN05_CC[_MINOR]`. **Exact, not "cc 10.x":** the `a` suffix is architecture-*specific* — `sm_101a` SASS does not run on an `sm_100` part (plain `sm_100` keeps cross-minor compatibility; `sm_100a` deliberately drops it). A family test would offer `sm_100` the route, the cubin load would fail, and a module-load error would be the real gate instead of the capability check. Ampere (8.0/8.6), Ada (8.9) and Hopper (9.0) all fail this comparison. |
| an embedded **sm_100a/101a CUBIN** | compile time, `-DVKOP_CUDA_ARCH_TCGEN05=sm_101a` | this is the one arm that cannot be PTX: the driver JIT rejects tcgen05. Without the arch flag CMake builds nothing, `VKOP_CUDA_TCGEN05_CUBIN_H` stays undefined, and the stubs make the route absent. |
| `VKOP_CUDA_TCGEN05=1` | runtime opt-in | new kernel, narrow shape range. |
| dmabuf-exportable buffers + libcuda, including `cuLaunchKernelEx` / `cuDeviceGetAttribute` / `cuTensorMapEncodeTiled` | runtime | `is_support_external_fd()`; checked directly rather than via `fallback_available()`, which would have made `VKOP_CUDA_FALLBACK` a hidden second switch. Those three are dlsym'd **optionally** (`get_opt`: a miss does not clear the shim's `ok`) because the cp.async fallback and the NVX path do not need them — so they are null-checked here, and `ok` alone must not be read as "they exist". |

Two ordering points that are easy to get wrong and were:
- In `ops/Matmul.hpp` **tcgen05 must be tried before the cp.async fallback**. Both
  claim the same dense16/`transB=1` shape and share one libcuda context, so with
  the fallback first, setting both opt-ins silently ran the 3.4x-slower kernel.
- The gate is a pure function of the shape; it does not consult any state built
  by a previous call, so a declined shape costs one `%` per operand and nothing
  else.

**Operand contract that silently corrupts if wrong:** the kernel's B tensor map
is **[N][K]** only (`transB=1`), while every other arm takes [K][N]. A [K][N] B
encodes without error and computes a different GEMM, so the route *requires*
`trans_b` rather than accepting both. A/M and N must be multiples of 256 and K of
64; anything else declines to the cp.async arm unchanged.

Build (the cubin is arch-locked; the system nvcc may be too old):
```
cmake -DVKOP_CUDA_BRIDGE=ON -DVKOP_CUDA_ARCH=sm_89 \
      -DVKOP_CUDA_ARCH_TCGEN05=sm_101a \
      -DVKOP_NVCC_EXECUTABLE=$THOR_SDK/bin/nvcc \
      -DVKOP_CUDA_CUTLASS_INCLUDE=<cutlass-4.2>/include
# CUDA 12.0's nvcc has no sm_101a; the Thor SDK's 12.8 does.
```
CMake derives the runtime gate's expected `major.minor` from that arch string
(`VKOP_CUDA_TCGEN05_CC[_MINOR]`), so the flag and the gate cannot disagree.

#### Step 17c: the route verified end-to-end on Blackwell (2026-12-15)

`tools/probes/cuda_launch/tcgen05_route_probe.cpp` is the piece the local x86
build could not supply. It links `libvkop` and calls `cuda::gemm_tcgen05` exactly
as `ops/Matmul` does — real dmabuf-exported `VkBuffer`s, the bridge's OWN tensor
maps, its OWN `cuLaunchKernelEx` config, its OWN `l2swiz` choice — then checks
against a CPU reference. `gemm_tcgen05_2sm_tma_bench.cpp` cannot do this: it
builds its own maps and launch config and so never touches the bridge. And unlike
`bench_matmul` the probe needs no shader archive, because the route is libcuda
only — which is what makes it runnable at all.

Cross-compiled `aarch64-linux-gnu-g++ -O2 -march=armv8.2-a+fp16` against an
aarch64 `libvkop.a`, run on Thor (nvgpu) with the PDK Vulkan stack:

```
export LD_LIBRARY_PATH=$HOME/vkstdlib:$LD_LIBRARY_PATH \
       VK_ICD_FILENAMES=$HOME/vkstdlib/nvidia.json
VKOP_CUDA_TCGEN05=1 VKOP_CUDA_DIAG=1 ./tcgen05_route_probe 4096 4096 4096 6
```

| shape | l2swiz picked | TF/s (min of 6) | correctness |
|---|---|---|---|
| 4096³ | 4 | **109.1** | bad=0, maxabs 0.031 (accum scale 16) |
| 2048³ | 0 | **87.6** | bad=0, maxabs ≤0.02 |
| 1024³ | 0 | 29.7 | bad=0 |
| 8192³ | 2 | 68.6 | bad=0, maxabs 0.061 (accum scale 22.6) |
| 512³ / 256×512×512 | 0 | 1.5–3.1 | bad=0 |

Those track the bench's numbers (Step 17) to within the probe's cold-start, so
the production wrapper costs nothing over the hand-driven bench. The `l2swiz`
column is the shape-dependent choice working as designed; it is now printed in
the diag line so a bad pick cannot hide.

**All three decline paths verified on hardware, not just on paper:**
- no `VKOP_CUDA_TCGEN05` → `tcgen05_available=0`, route not taken;
- `VKOP_CUDA_TCGEN05=1` but M=300 → `eligible=0`, route not taken;
- the local x86 host (Intel ARL, real `VkPhysicalDevice`, not a null pointer) →
  `tcgen05_available=0` with the diag line `decline: dev=1
  cuda_kernel_launch=0`.

**Two bugs the board run found, both silent in a local build:**
- `VulkanDevice` only turned on dmabuf-exportable allocation for
  `VKOP_CUDA_FALLBACK` / `VKOP_CUDA_EXPORTABLE`, so `VKOP_CUDA_TCGEN05=1` alone
  made the route decline on `allocate_exportable()==false` — the exact hidden
  second switch the route's own gate comment warns about. `VKOP_CUDA_TCGEN05`
  now turns it on too.
- A `Tensor` that was never `fillToCPU`'d has an empty host vector, and
  `copyToGPU(pool)` dereferences it for a buffer with a nonzero element count:
  segfault. The output tensor must be zero-filled before upload (the kernel
  overwrites it anyway) — a probe-only trap, but a sharp one.

The mirror-of-`cuda.h` structs (`CUlaunchAttribute`, `CUlaunchConfig`, the enum
values) are now pinned by `static_assert`s against the toolkit's real header, so
a layout drift is a compile error rather than a bad launch.

**Shape of the bridge, mirroring core/MetalBridge:** `VulkanCommandBuffer::
foreign_queue_hook` already closes the open Vulkan segment, runs foreign work
ordered after its timeline value, and makes the next segment wait on the
returned value — exactly the semaphore handoff a libcuda stream needs. The
fallback adds: a `cuCtx`/stream created once per device; import each operand's
dmabuf fd on the host before the launch; `cuLaunchKernel` on the CUDA stream,
which waits on the incoming Vulkan timeline semaphore (exported as a CUDA
external semaphore) and signals one the next Vulkan submit waits on. It is
strictly a fallback: only when the NVX route is unavailable or the shape wants
the deeper pipeline, and gated behind an env flag, so the shipped path is
unchanged.

#### Step 17d: async timeline-semaphore handoff verified on nv118 (2026-12-21)

Two probes exercise the async handoff without a full LLM model:

- `tools/probes/cuda_launch/tcgen05_async_probe.cpp` installs its own
  `foreign_queue_hook` mimicking `Runtime::Run()` graph mode (segment 1 writes
  A GPU-side via `copyStageBufferToBuffer`, so a host-sync handoff would read
  garbage; the hook chains `encode(after, after_val, &done_sem, &done_val)` into
  segment 2 which waits on the prev timeline). Supports `VKOP_PROBE_CHAIN=1`
  (two back-to-back launches per round) and `VKOP_PROBE_FALLBACK=1`
  (`gemm_f16_fallback`, B as [K][N], `trans_b=0`).
- `tools/probes/cuda_launch/tcgen05_graph_probe.cpp` loads a `.vkopbin` fixture
  of two consecutive `transB=1` fp16 MatMuls (256x256x256,
  `set_backend_buffer(true)`) and runs production `Runtime::Run()` in graph
  mode. `VKOP_GRAPH_SUBMIT=0` selects the non-hook host-wait path.

On nv118 (Thor GB10B, sm_101a, 14 SMs, PDK Vulkan stack), with an aarch64
`libvkop.a` built with `VKOP_CUDA_BRIDGE=ON` + `VKOP_CUDA_ARCH_TCGEN05=sm_101a`:

| probe / env | route | result |
|---|---|---|
| `tcgen05_route_probe` 1024³/2048³/4096³ | tcgen05 sync (no hook) | PASS, bad=0; 4096³ 123–128 TF/s on this run |
| `tcgen05_async_probe` 512³/1024³/4096³ | tcgen05 async | PASS, bad=0; `async enqueue` 0.013–0.05 ms; host waits only the final `done_sem` |
| `VKOP_PROBE_CHAIN=1` 256³/512³/1024³ | tcgen05 async, 2 launches/round | PASS, bad=0 (requires segments kept alive until after the host wait — destroying the exported-semaphore owner in flight hangs) |
| `VKOP_CUDA_FALLBACK=1 VKOP_PROBE_FALLBACK=1` 1024³ + chain | fallback async | PASS, bad=0; `async enqueue import` 0.10–0.17 ms |
| `tcgen05_graph_probe` `mm2_tb.vkopbin` `VKOP_CUDA_TCGEN05=1` | production Runtime graph mode, tcgen05 | 3 segments, 0 readback boundaries, both MatMuls `async enqueue` (0.005–0.05 ms), rounds 1–3 1.0 ms, PASS bad=0 |
| `tcgen05_graph_probe` `mm2_notb.vkopbin` `VKOP_CUDA_FALLBACK=1` | production Runtime graph mode, cp.async fallback ([K][N], `transB=0`) | PASS bad=0; both MatMuls `async enqueue import` (0.10–0.18 ms) |
| same two with `VKOP_GRAPH_SUBMIT=0` | non-hook host-wait path | PASS bad=0; diag shows synchronous `import + kernel` timing |

Both segments show `ext_timeline=1 exportable=1` from the device query. On
Thor the first `Run()` is ~22 s (PTX JIT for the NVX/fb module); warm rounds
are ~1 ms. Route ordering note: `VKOP_CUDA_FALLBACK=1` alone on a `transB=1`
fixture does not select the fallback arm (it declines `trans_b`); it runs the
NVX path (`createModuleNVX`), so the fallback test fixture uses `transB=0`
with [K][N] weights.

## THE TRAP (cost a whole session)

**The `VkDevice` MUST be created with at least one queue
(`queueCreateInfoCount >= 1`).** With a zero-queue device, `vkCreateCudaModuleNV`
returns `VK_ERROR_INITIALIZATION_FAILED` (-3) for *every* payload — PTX 6.0..9.2,
cubin, fatbin, with or without a live CUDA context. One compute queue flips it to
`VK_SUCCESS` and nothing else changes. The Khronos validation layer surfaced it:
`VUID-VkDeviceCreateInfo-queueCreateInfoCount-arraylength`.

Enable via: `VK_NV_cuda_kernel_launch` in device extensions +
`VkPhysicalDeviceCudaKernelLaunchFeaturesNV{cudaKernelLaunchFeatures=VK_TRUE}`
chained into `VkPhysicalDeviceFeatures2`.

Second trap, in the first GEMM version: `cp.async.wait_group` counts *committed*
groups, so skipping `commit` near the K tail made the wait a no-op and the last
tiles were read before their copy landed — a race that only showed at large K
(L2 hid it at small K). Commit unconditionally.

Third trap (or rather, NOT a trap — corrected 2026-12-10): the earlier note here
claimed the Vulkan path cannot exceed the 48 KiB default because
`cudaFuncSetAttribute(...Optin)` has no `VkCudaFunctionNV` equivalent. **That is
false, and this probe's own `gemm_bridge_probe` had been disproving it all
along**: it passes the 256x128x32 3-stage tile's 85.5 KiB straight through
`VkCudaLaunchInfoNV::sharedMemBytes` and runs (57.7 TF/s). The opt-in *is*
`sharedMemBytes` — `vkCmdCudaLaunchKernelNV` takes the dynamic size as a launch
parameter, so there is no separate attribute call to miss. Measured ceiling on
b3 (RTX 4000 Ada, `sharedMemPerBlockOptin` = 99 KiB, `sharedMemPerMultiprocessor`
= 100 KiB):

| smem requested | result |
|---|---|
| 85.5 KiB (256x128x32 s3) | ok, 57.7 TF/s |
| 92.5 KiB (128x128x32 s5) | ok, 50.1 TF/s |
| 114 KiB (256x128x32 s4) | **VK_ERROR_DEVICE_LOST** at queue wait |
| 142/171 KiB (s5/s6) | "runs" but returns garbage (silent corruption) |

So the real limit is the ~99 KiB device opt-in, not 48 KiB, and it fails hard
(`-4`) past it — worth knowing that the failure is DEVICE_LOST, not a clean
reject, and that some oversize configs corrupt silently instead.

But the deeper point is that **raising smem would not have helped**: the gap is
not stage depth. Decomposition of the winning config (128x128x32 swizzle, 2
CTA/SM, 65.7 TF/s) with each mechanism elided in isolation:

| variant | TF/s |
|---|---|
| full | 65.7 |
| no ldmatrix (loads on) | 74.7 |
| no cp.async (ldmatrix on) | 89.5 |
| neither (mma only) | 91.0 |
| pure-MMA no smem (`mma_peak.cu`) | 105-107 |

and a real 4-8 stage pipeline *that fits* — BK=16 rows with a 32-byte-group
swizzle, so 128x128 **4/5/6 stages = 32/40/48 KiB at 2 CTA/SM** — measures
55.7 / 54.1 / 55.9 TF/s, i.e. **below** the 3-stage 66.5. Same story with BK=32
at s2 vs s3 (60.0 vs 66.5): the win is 2→3 stages, and nothing beyond. So "the
last gap needs a 4+ stage pipeline inside 48 KiB" is doubly wrong: 4+ stages fit
(and the Vulkan path even allows >48 KiB), and they are slower.

What actually separates 66 from 96 is the ldmatrix path (65.7 → 74.7 without it,
~15%) and the cp.async issue path, both of which are register-pressure-bound:
the winner is **213 registers**, no spills, and the mma-only ceiling for this
tile is 91 — so this kernel shape cannot reach the 105-107 pure-MMA number no
matter the pipeline depth. Closing it needs fewer live operands (a smaller
accumulator tile or a register-budgeted epilogue), i.e. the cuBLAS structure,
not more stages.

## Build & run

Everything in this directory is now reachable from one script:

```bash
./build.sh                     # native: the host-only + cp.async set (11 targets)
./build.sh --thor              # cross-compile the aarch64 set for the board
./build.sh --thor --with-cutlass <unpack>/cutlass_library/source
                               # + umma2sm_probe, microbench, cutlass_sm100_*
```

`--out <dir>` changes the output directory (default `./build`), and each
target's compile log lands in that directory if it fails. The two CuTe-based
probes are opt-in because they need CUTLASS headers; the tcgen05 probes are
skipped automatically when the local nvcc has no `sm_101a`.

The historical recipes below still work and are kept because they name the exact
toolchains the recorded numbers came from.

### On b3 (RTX 4000 Ada)

```bash
INC=""; for d in /data2/wjjdata/cuda132/*/targets/x86_64-linux/include; do INC="$INC -I$d"; done
NVCC=/data2/wjjdata/cuda132/cuda_nvcc/bin/nvcc
CUDALIB=/data2/wjjdata/cuda132/cuda_cudart/targets/x86_64-linux/lib

# natives
$NVCC $INC -O3 -arch=sm_89 -std=c++17 -o gemm_cp gemm_cpasync_probe.cu -DBN=128 -DWTN=32 -L$CUDALIB -lcudart
$NVCC $INC -O3 -arch=sm_89 -std=c++17 -o cublas_base cublas_baseline.cu \
      -L$CUDALIB -L/data2/wjjdata/cuda132/libcublas/targets/x86_64-linux/lib -lcudart -lcublas

# the bridge
$NVCC $INC -ptx -arch=sm_89 -std=c++17 -o gemm_cpasync.ptx gemm_cpasync_kernel.cu
g++ -O2 -std=c++17 -DVK_ENABLE_BETA_EXTENSIONS nvx_probes_main.cpp \
    byte_probe.cpp dtype_probe.cpp nib_probe.cpp nvfp4_probe.cpp \
    gemm_bridge_probe.cpp -lvulkan -o nvx_probes

export LD_LIBRARY_PATH=$CUDALIB:/data2/wjjdata/cuda132/libcublas/targets/x86_64-linux/lib
./gemm_cp 4096 4096 4096 50            # native reference
./cublas_base 4096 4096 4096 50        # ceiling
./nvx_probes gemm-bridge gemm_cpasync.ptx 4096 4096 4096   # the point
#   memory: device-local (staged)
#   correctness: ok (0/800 bad, worst rel 1.60e-03)
#   gemm_bridge ...: 2.380 ms/launch 57.8 TF/s
```

The five NVX correctness probes are one binary (`nvx_probes`) with a name
registry, as in `tools/probes`: `./nvx_probes` lists them, `./nvx_probes <name>
args…` runs one, `./nvx_probes all <args…>` sweeps them. Each runs in a forked
child, so a probe's setup `exit()` cannot abort the sweep. The old standalone
names map by inserting the probe name: `./byte_probe gemm.ptx …` is now
`./nvx_probes byte gemm.ptx …`.

`VKOP_PROBE_HOSTVIS=1` forces host-visible buffers (the 11 TF/s contrast case).

## What is left for a shipped route

- PTX artifact pipeline: mirror `.comp -> .spv -> VKSP archive` with
  `.cu -> .ptx -> archive`, keyed the same way (`core/ShaderKeys.hpp`,
  `tools/spv_to_archive.py`). nvcc must run at convert time for the target's
  arch; the PTX is the portable artifact.
- No 48 KiB constraint on the Vulkan path after all: the launch's
  `sharedMemBytes` *is* the opt-in, good to the ~99 KiB device max (the 256x128
  tile's 85.5 KiB has always run). Requesting more is a hard
  VK_ERROR_DEVICE_LOST. So the tile choice is free; the limit that matters is
  occupancy.
- Kernel-side epilogue parity with the routes it replaces (bias, SwiGLU,
  low-bit weight decode, bf16).
- The remaining gap to cuBLAS (66 -> 96) is a register-pressure problem, not a
  pipeline or smem one: the winner is 213 regs with a 91 TF/s mma-only ceiling,
  so it needs a smaller accumulator tile / register-budgeted epilogue. See the
  corrected tuning notes above for what is ruled out.

#### Step 18: does the producer-warp structure transfer to mma.sync (the JIT path)? Measured: only at 1 CTA/SM (2026-12-15)

Step 17 finished the tcgen05 arc with dedicated warp roles. The obvious next
question is whether that *structure* — one warp owning the copy, mbarrier
hand-off, no `__syncthreads` in the K loop — is worth anything on the path vkop
can actually launch through `VK_NV(X)_cuda_kernel_launch`, i.e. the shipped
`mma.sync` + `cp.async` kernel that the driver JIT compiles. tcgen05 itself
cannot travel there (the JIT returns `INVALID_PTX` and NVX dies with
`DEVICE_LOST` on a tcgen05 cubin — Steps "cuBLAS level"), so this is the only
part of the arc that can.

That port was `kernels/gemm_f16_ws.cu` — the shipped geometry (128x128x32,
per-warp 64x64, XOR swizzle, the same `store_epi`) with the roles split. Warp
`NWC` waits `empty[s]`, issues the stage's `cp.async` burst with 32 lanes and
arms `full[s]` via `cp.async.mbarrier.arrive`; warps `0..NWC-1` wait `full[s]`
by parity, `ldmatrix`+`mma`, arrive `empty[s]`, and run the epilogue behind a
named barrier (`bar.sync 1, CONS`) so the producer warp is not dragged in.
Nothing in it needs sm_90+ except `mbarrier.try_wait`, which is spelled
`test_wait` on sm_89 (both are plain PTX; that is the whole point).

All numbers below are one binary, one clock window, interleaved, `bad=0` on the
whole-row ramp probe, on b3 (RTX 4000 Ada, 48 SM, 40 MiB L2).

**The source is gone; the numbers are kept because they are the reason not to
retry this.** `kernels/gemm_f16_ws.cu`, `ws_bench.cu` and `ws_s1_bench.cu` were
removed in the 2026-12-15 probe cleanup: the conclusion is a negative one and the
table below is all a reader needs. Recover the code from git history
(`496f066^`…`b5ee617`) if it ever has to be re-run.

**Two occupancy regimes, and the answer flips between them.**

| 4096³ | 2 CTA/SM | 1 CTA/SM |
|---|---|---|
| shipped (all warps stage+compute) | **88.3** | 69.1 (S=4) |
| warp-specialized | 50.8 (ws4_s3) | 65.3 (ws4_s4) |

The 2-CTA/SM column is the shipped configuration and warp specialization is a
**41 % loss** there. The 1-CTA/SM column is the occupancy tcgen05 is hard-capped
at (Step 5), and there it is within 5 % — but the shipped kernel at that same
occupancy is no worse, so the roles buy nothing per se. The whole difference is
that a second co-resident CTA already fills the staging bubbles, and splitting
the copy off a 4-warp consumer group removes too much compute issue.

**Where it does win: the 128x256 tile, which is 1 CTA/SM either way.** At that
tile the producer warp is free (no occupancy to lose), and the staged copy is
the thing that was on the critical path:

| shape | ctl8: all 8 warps stage+compute, S=4 | ws8_s4: 1 producer + 8 consumers, S=4 | |
|---|---|---|---|
| 4096³ | 74.9 | **82.6** | +10 % |
| 2048³ | 66.6 | **73.0** | +10 % |
| 8192x4096x4096 | 75.2 | **83.2** | +11 % |
| 2050 rows (tail) | 66.6 | **72.9** | +9 % |
| 1024x4096x4096 | 68.0 | **74.6** | +10 % |
| m=128, N=4096 | 25.7 | **28.3** | +10 % |

Two mechanism controls, both clean:
- **Producer width is irrelevant.** `-DWS_PWARPS=2` (two producer warps, half the
  cp.async per lane) measures 83.0 vs 82.8 — identical. So the win is not issue
  width; it is that the copy no longer sits between two `mma`s of the same warp.
- **Spin backoff** (`-DWS_SPIN=32/256`, `__nanosleep` between polls) buys ~1.7 %
  at 4096³ (84.3) and nothing elsewhere — the producer/consumer spin does not
  contend enough to matter.
- **Warp-elected `empty` arrive is SLOWER** than per-thread (65.3 vs 69.8 at
  ws4_s4): the 128 per-thread atomics spread over the stage's four K-steps,
  while a warp-elected arrive puts a `__syncwarp` right after the last `mma`.
  `WS_ELECT` defaults to 0.
- Stage depth is what S=3 → S=4 buys in the *control* (66 → 75 at ws8), i.e. the
  staged copy needed the extra buffer; the producer warp recovers that same gap
  without spending the smem.

**Thor (NVX, 49152 B dynamic-smem cap).** Same blob, loaded with
`vkCreateCuModuleNVX`: the shipped kernel runs 21.5-22.5 TF/s at 128/1024/2048
rows; the warp-specialized S=2 build runs 16.4-17.8, and its S=3 build cannot
launch at all (49152 dynamic + 96 B of static mbarriers is past the cap, which
is a hard `DEVICE_LOST`). Since Thor's own shipped route is 1 CTA/SM (the cap
forbids a second CTA) the expectation from the Ada table was "roughly a wash";
it is a loss, and the S=2 ring is the likelier cause than the roles. The board
is the wrong place to settle it — its ceiling is the `mma.sync` one either way,
and on Thor the win that does exist (CUTLASS's SM100 kernel, 96-101 % of cuBLAS)
is unreachable from a Vulkan command buffer.

**Verdict, and how it maps onto the route.**
1. *Do not* replace the shipped 128x128x32 arm with a warp-specialized one. The
   shipped 2 CTA/SM is faster than the architecture the tcgen05 work converged
   on, precisely because tcgen05 could not have a second CTA — the lesson from
   Step 4 does not transfer, it inverts.
2. The one shape where the structure pays on this path is the **128x256 / 1
   CTA/SM** configuration, +10 % at every measured size. That is a real
   candidate for a second shipped arm: it needs `N % 256 == 0`, one extra entry
   and a 98304 B launch, and the router already knows when a grid is big enough
   that 2 CTA/SM does not matter.
3. The last ~6 TF/s of the shipped kernel's own ceiling is still the
   register-budgeted epilogue (Probe 3's note), not the staging structure —
   the producer warp does not touch it.

Implementation traps worth keeping (all cost time):
- **`cp.async.mbarrier.arrive.noinc` is PTX 8.0 / sm_90+ on paper.** ptxas for
  sm_89 accepts it and the hardware then faults with "misaligned address" on the
  first launch. `-DWS_CPA_JOIN=1` swaps in the sm_80-safe spelling
  (`commit_group` + `wait_group 0` + a plain arrive); that one is bit-clean on
  both boards. It also has to be used on Thor for a different reason: `noinc` is
  what reads the barrier through the async proxy, and the NVX-launched kernel
  got wrong answers with it (`bad=439`) that `JOIN` removes (`bad=0`).
- **The producer's swizzle is a function of the shared TILE's row, not of the
  lane.** Hoisting `swz_chunk(chunk, row0)` out of the staging walk (which the
  shipped kernel can do only because all 32 of its iterations move the row by a
  multiple of 4) silently permuted every tile; the row must be recomputed per
  iteration when one warp covers 2 rows per step.
- **Static `__shared__` counts against the NVX dynamic cap.** 49152 B of ring
  plus 96 B of `uint64_t` mbarriers is rejected; that is why the Thor arm exists
  only as S=2.
- A launch whose dynamic smem exceeds the device opt-in fails with
  `VK_ERROR_DEVICE_LOST` and **poisons every later submit in the process**, so
  an arm list mis-attributes the failure to the arm that ran next. One arm per
  process, or keep every arm inside the cap.

#### Step 19: can the TMA-store epilogue (v23) be borrowed? Measured: the instruction is unreachable, and the thing it replaces costs 1-4 % (2026-12-15)

Step 16's finding was that v23 (TMA store) is correct but not faster, because the
residual is the HBM write itself, not the store instructions. The question here
is narrower: **on the JIT route, is a TMA store even reachable, and how much is
actually on the table?** Both answers came out negative.

**1. `cp.async.bulk` cannot enter the JIT route at all.** ptxas rejects it under
`-arch=sm_89` ("Feature 'cp.async.bulk' requires .target sm_90 or higher"), and a
hand-written `.target sm_90` module handed to `cuModuleLoadDataEx` on the Ada
device fails at load. The control arm in the same binary (`ret` only) loads fine,
so this is the instruction, not the blob:

| module | Ada cc 8.9 |
|---|---|
| `.target sm_89`, `ret` only | CUDA_SUCCESS |
| `.target sm_89`, `cp.async.bulk` | INVALID_PTX (218) |
| `.target sm_90`, `ret` only | INVALID_PTX (218) |
| `.target sm_90`, `cp.async.bulk` | INVALID_PTX (218) |

Tried `.version` 8.0/8.6/8.8 for each: same result. A `.target sm_90` blob is
only accepted where the device is cc >= 9.0, i.e. **Thor, not b3** — and Thor is
1 CTA/SM with a 49 KiB cap, where Step 18 already measured the structure as a
loss. So TMA store is a tcgen05-arc-only tool on this bridge; the cp.async arm
has no path to it.

**2. What the shipped epilogue actually costs: 1-4 % at GEMM-sized K.** Same
binary, interleaved, `epi_ab.cu`: the shipped entry beside a copy whose final
`uint4` streaming loop is compiled out (the smem fill and both `__syncthreads`
stay). b3, 2 CTA/SM, `bad=0` on the full arm and exactly zero written bytes on
the fill-only arm:

| shape | full | fill only | epilogue share |
|---|---|---|---|
| 4096³ | 88.3 | 89.4 | **1.3 %** |
| 2048³ | 78.9 | 80.5 | 2.0 % |
| 8192x4096x4096 | 89.0 | 92.1 | 3.5 % |
| 4096x4096x1024 | 85.1 | 88.4 | 3.9 % |
| 8192²x512 (C = 128 MiB) | 82.1 | 89.0 | 8.4 % |

At the 1 CTA/SM control (`-DSTAGES=4`, 65536 B) the same delta is **2.1-4.1 %** —
so unlike the producer warp, the epilogue does **not** flip with occupancy. The
reason is the one thing this kernel has that the tcgen05 arc did not: **a
co-resident CTA**. The second CTA's MMA fills the window in which the first is
draining its store. Thor shows the same 0.9-1.9 % (NVX, `thor_epi.ptx`), which
confirms it is not an L2 artifact of the big card.

**3. The store costs a fixed ~3 us per tile, so it only matters at tiny K.**
Pushing K down until the tile's MMA no longer covers the drain:

| 8192² | full | fill only | share |
|---|---|---|---|
| K=512 | 82.1 TF/s | 89.0 | 8.4 % |
| K=256 | 73.2 | 85.1 | 16.2 % |
| **K=128** | **39.3** | **78.2** | **99 %** |

`4096²x128` fails the same way (46.9 vs 72.8, +55 %). So for a thin-K GEMM the
launch is store-latency-bound, and that — not the 4096³ shape — is where any
epilogue work would pay.

**4. `__stcs` is the one borrowable piece, and only for thin K.** A streaming
(evict-first) store is the closest JIT-compilable relative of a TMA store: it
tells the cache not to retain C, which is what "the DMA engine owns this" means
in practice. Results, same harness:

| shape | plain | `__stcs` | `__stwt` |
|---|---|---|---|
| 4096³ | 88.3 | 88.2 | 88.3 |
| 8192x4096x4096 | 89.0 | **90.5 (+1.7 %)** | 90.1 |
| 8192²x512 | 82.1 | **83.9 (+2.2 %)** | 81.9 |
| 8192²x256 | 73.2 | **75.9 (+3.8 %)** | 73.2 |
| 8192²x128 | 39.3 | **42.8 (+9.1 %)** | 39.3 |
| 4096²x128 | 46.9 | 46.5 | 46.8 |

`__stcs` is free-to-positive everywhere and buys ~9 % exactly where the store is
exposed. `__stwt` (write-through, no L2 allocation at all) is neutral — it does
not help, so the win is the eviction policy, not bypassing the cache.

The obvious risk is the *next* op reading C: evict-first could make the consumer
slower. Checked with a paired `gemm + full read of C` harness (`stcs_consumer.cu`):

| shape | plain pair | `__stcs` pair |
|---|---|---|
| 4096³ (C = 32 MiB, fits L2) | 1.657 ms | 1.668 (**+0.7 %**) |
| 8192²x512 (C = 128 MiB) | 1.295 | 1.288 (-0.5 %) |
| 8192²x256 | 0.924 | 0.925 (0.0 %) |
| 8192²x128 | 0.855 | 0.838 (**-2.1 %**) |

So it is safe in a chain and still a win at thin K. That is the recommendation:
**`__stcs` in `store_epi`, unconditionally** (bounded by +0.7 % in the worst
measured case, and C is 128 MiB against a 40 MiB L2 in that case anyway).

**Verdict.**
1. TMA store: **not reachable** on the JIT route (symbol-level, proven above).
   The tcgen05 arc keeps it; the cp.async arm cannot have it.
2. The epilogue it would replace is **1-4 %** at usable K, and does not get
   worse at 1 CTA/SM — the second CTA is already hiding it. There is no 9 % to
   recover here, unlike v23's 4096³.
3. The real exposure is **thin K**, where the tile's MMA is shorter than the
   store's latency (~3 us/tile). `__stcs` recovers 9 % there and nothing else in
   this document touches that regime.
4. Instruction-level epilogue work (wide TMEM loads, per-warp store rotation,
   accumulator pipelines) is all tcgen05/TMEM-shaped. On `mma.sync` the
   epilogue is already smem-staged and coalesced; there is nothing left to
   restructure, only a hint to add.

Reproduce: `epi_ab.cu` (2 CTA/SM), `-DSTAGES=4 -DLAUNCH_SMEM=65536`
(1 CTA/SM), `epi_ab4.cu` (4-arm store-policy sweep), `stcs_consumer.cu`
(pair with a consumer), `jit_bulk.cpp` (JIT acceptance of `.target sm_90`),
`thor_epi.ptx` + the epilogue arms of `thor_bench.cu` (NVX). All in
`$CLAUDE_JOB_DIR/tmp/epi` for this run; the two kernels they diff against are
`kernels/gemm_f16_swz.cu` (unchanged) and a `uint4`-loop-disabled copy.

#### Step 20: kernel cleanup — 7 intermediate iterations retired (2026-12-15)

The `gemm_tcgen05_2sm_v*` series had accumulated every iteration of the arc. Kept
only files that carry a distinct, still-useful measurement or a production role;
deleted the pure stepping stones (all recovered from git history if ever needed):

| removed | why it is not worth a file |
|---|---|
| `v2` | single-variable rasterization test; result folded into v5/v8 |
| `v3`, `v4` | the 4-stage-ring staging iteration, superseded by `v5_tma` (TMA staging) |
| `v14_epi2` | epilogue chunking before the coalesced-store + wide-load fix (`v16`/`v17`) |
| `v15_epi_ldonly` | fill-only probe of that same superseded epilogue |
| `v16_epi3`, `v17_epi4` | the coalesced store / wide TMEM load, subsumed by v20-v25 |

Kept (each is load-bearing): `v5_tma` (the TMA staging pivot), `v8_2smtma` (the
2SM-TMA barrier that removed `cluster_sync`), `v12_epi` (the spill fix — the single
biggest epilogue win), `v20_prodwarp` (the producer-warp structure v25 is built
on), `v22_overlap` + `v24_persist` (the two **dead ends**, with their wedge notes —
the negative evidence that keeps them from being retried), and `v23_tmastore`
(the TMA-store epilogue, whose `SKIPSTORE` is the valid isolation v25's is not).

The `-DEPI_EVICT_FIRST` arm was removed from v25: `createpolicy ... L2::evict_first`
on the store bought 1 % (14.30 → 14.23 ms at 8192³), i.e. the epilogue write is not
disturbing mainloop L2 residency, so the hint is not worth its complexity.

#### Step 21: v25 without CuTe — the tcgen05 arm no longer needs CUTLASS (2026-12-15)

> **This is the shipping implementation.** The earlier steps describe the
> incremental CuTe revision and what it had to get right for the same schedule;
> that revision has been removed. The equivalent bit-level facts are now in the
> kernel's own header comment.

Until now the production tcgen05 build depended on an **external CUTLASS tree**:
the kernel was written against CuTe headers (layouts, `TiledMMA`, TMEM copy
atoms), which are not vendored here, so CMake required `VKOP_CUDA_CUTLASS_INCLUDE`
pointing at an unpacked CUTLASS 4.2 wheel. A clean checkout could not build the
`cuda_f16_tc` route at all.

`kernels/gemm_tcgen05_2sm.cu` removes that dependency entirely: it
needs only `<cuda_fp16.h>` and inline asm. Nothing about the schedule changed —
same warp roles, same `AccumulatorPipeline`, same release-before-store, same
bounded waits — only the five things CuTe used to generate. Each was derived from
CUTLASS 4.2 source **and cross-checked by disassembling the CuTe build's SASS**,
not from memory:

| CuTe construct | what it really is | how it is written now |
|---|---|---|
| `SM100_MMA_F16BF16_2x1SM_SS::fma` | one `tcgen05.mma.cta_group::2.kind::f16` | `mma_f16_2sm()`, one lane issues all 4 k-blocks |
| `make_instr_desc<f16,f16,float,256,256,K,K>` | constant **`0x10400010`** | `kInstrDesc` (c=F32=1<<4, n_dim=32<<17, m_dim=16<<24) |
| `make_umma_desc<Major::K>` on 128x64 SW128 | `hi=0x40004040` (SBO 64, version 1, SWIZZLE_128B 2), `lo=LBO(1)<<16 \| addr>>4` | `smem_desc_k()`; k-block stride is `+2` u128 |
| `SM100_TMEM_LOAD_32dp32b16x` | one `tcgen05.ld...32x32b.x16` | `tmem_ld_32dp32b16x()`; warp w covers rows 32w..32w+31, 4 issues at +0/16/32/48 |
| `cluster_sync()` | `barrier.cluster.arrive` + `.wait` | `cluster_sync_raw()` |

The two descriptor constants were read straight out of the CuTe build's SASS
(`desc = 0x40004040_00010000`, `idesc = 0x10400010`), which is what makes the
claim "identical semantics" checkable rather than asserted.

**Verified on Thor, all `bad=0`** (same numbers as the CuTe build):

| shape | no-CuTe v25 | cuBLAS | ratio |
|---|---|---|---|
| 1024³ | 0.034 ms | — | 107–115 % |
| 2048³ | 0.147 ms | — | 93 % |
| 4096³ | 1.19 ms | — | 89 % |
| 8192³ | 12.1 ms | 11.0 | 91 % |

Two bugs found and fixed during the port (both would be silent wrong answers):
1. The epilogue destination row already offsets by N-chunk inside the chunk
   buffer, so adding the chunk's column base again wrote past the 16 KiB block —
   `bad=150/256` until removed.
2. `__floats2half2_rn(lo, hi)` argument order (lo is the low half).

**Clean-build check:** `nvcc -cubin -arch=sm_101a -DNSTAGES=5` with *no* `-I` to
any CUTLASS succeeds, and `tools/cubin_to_header.py` embeds the 48552-byte CUBIN;
CMake's `cuda_tcgen05` target no longer passes `-I${VKOP_CUDA_CUTLASS_INCLUDE}`.
The CuTe version has been removed from the tree (`gemm_tcgen05_2sm_v25_warpspec.cu`,
recoverable from git history). The remaining pure-CUDA kernel was renamed
`gemm_tcgen05_2sm.cu` / `vkop_tcgen05_gemm_f16_2sm` (was `..._v25_nocute.cu` /
`vkop_tcgen05_gemm_f16_2sm_v25`; "v25" is retired), and its tile raster was
replaced by the serpentine band raster described in the kernel header.


## Packed-nibble arm: one-barrier pipeline + dequant rewrite (2026-12-22)

`gemm_nib_body<FMT,E>` (int4/uint4/nf4/nvfp4, both fp16 and bf16 entries) had
two structural inefficiencies in its K loop, independent of tile shape:

1. **Two-barrier, serialized K loop.** Shipped loop: wait stage n, barrier,
   dequant(n), barrier, compute(n), then issue stage n+1. Every warp had to
   finish the decode before any warp could start MMA (barrier between dequant
   and compute), and the next cp.async batch was issued only after compute, so
   its latency was exposed at the next wait. Patched loop uses ONE barrier per
   stage and overlaps dequant(n) with compute(n-1): wait, barrier, issue(n+1),
   commit, dequant(n) into sB[n%2], compute(n-1) from sA[(n-1)%3]/sB[(n-1)%2].
   Dequant and compute touch disjoint buffers, so warps free-run from the
   decode ALU into the tensor pipe. The A ring needs a third slot
   (`NA_SLOTS = NVSTAGES + 1`): 3*8K + 2*2K + 2*8K = 44 KiB, still
   under the 48 KiB in-command-buffer cap and still 2 CTAs/SM (255 regs).
   `core/CudaBridge.cpp` `kSmemBytesNvfp4` and the four probes
   (`bf16_act_probe.cu`, `nib_probe.cpp`, `nvfp4_probe.cpp`, `m_tail_probe.cu`)
   updated 36864 -> 45056.

   **Tuning 2026-12-24 (bf16 direction 2, int4 x bf16 4096x7168x5376):**
   (a) the K loop now runs `compute(n-1)` BEFORE `dequant(n)` (disjoint
   buffers, bit-identical output, same SASS count 405 / 0 spill); a paired
   interleaved A/B PTX run measured ~+5-6 % wall in both arm orders at 4096^3
   and 4096x7168. (b) For the group-scale FAST path (kScaleElem == 4) the
   stage's scale row (BN fp32 = 512 B) is staged into shared memory through the
   SAME cp.async group as A/B (`cpa16`, tid < BN/4) and read back with two
   LDS.128 instead of two LDG.128; the scale group index is threaded through
   `issue()` as `sc_grp` (the old `kt / grp_G` per issue cost an integer
   division inside the K loop). That needs 2 x 512 B more dynamic smem:
   45056 -> **46080 B** in `core/CudaBridge.cpp` `kSmemBytesNvfp4` and the four
   probes. Full loop SASS: 424 instrs, 255 regs, 8 B stack spill OUTSIDE the
   K loop (STL/LDL at 0xa600/0xc880, main loop 0x15f0-0x3060). A/B vs the
   pre-change kernel: paired interleaved b3 run 4096x7168x5376 +9.5 % (and
   +10-12 % in another clock regime), 4096^3 +7-9 %, 4096x28672x5376 +3.6-4.6 %;
   in-engine bench_matmul (HEAD binary vs this build, alternating, 3 rounds,
   one GPU lock) 4096x7168x5376 4.15 -> 3.90 ms (+6.3 %), 4096^3 1.84 -> 1.75
   (+5 %), 1024x7168x5376 1.14 -> 1.10 (+3 %), 1024x28672x5376 4.85 -> 4.79
   (+1 %), 4096x28672x5376 +1.5 %; L20 (tx) paired A/B is ~noise-level (0..+4 %
   fwd, mixed signs reversed) — no regression.
   Rejected in the same sweep (do not retry): unsigned-xor+PRMT decode (72-80
   SASS instrs vs 64 baseline), shift-extract signed decode (64, tie),
   magic-bit fp32 decode (425/443 loop instrs, wrong output anyway — dropped);
   ablations showed the decode ALU itself is only ~0.4 % of wall, the cost is
   the dequant phase's scale LDG (8.3 %) and LDS/STS scheduling (the remaining
   ~9 % of the 17 % `skip-dequant` ceiling).

2. **Dequant per-chunk overhead (group-scale formats).** The old lambda loaded
   8 fp32 scales per 8-column chunk on EVERY row of the stage (8 scalar LDGs
   each), computed `(kblock0+r)/group` per chunk (a ~25-instr MUFU.RCP integer
   division in the inner loop), and read the packed bytes with four LDS.U8.
   For group % 32 == 0 the whole BK=32 stage sits in one scale row, so the
   patched lambda takes a running `stage_grp` counter (no division), and the
   FAST path (kScaleElem==4 && BK==32 && BN==128 && WARPS==4) hoists the scale
   row load to ONCE per stage (two LDG.128 via `scale8`), reads one LDS.32 per
   4-byte chunk (`deq_nib8_u32`), and writes the same swizzled uint4 tile. The
   int4 `dec()` became `(int)(n ^ 8) - 8` (two ops, no branch/select).
   NVFP4 keeps the generic path (its 16-K scale block is shorter than BK).

B fragment loads: pairs of `ldsm_x2_trans` replaced by `ldsm_x4_trans` with the
lane-hi/lane-lo address select (same trick as dense BPAIR).

**Measured (interleaved in-process, same cuModule loaded twice/cubin, tx L20
sm_89 92 SM / cuBLAS f16 4096^3 109.9 TF/s; b3 GPU was occupied all session —
pid 3376086 llm_serve held 19.6 of 20 GB, so absolute ms are L20, ratios are
the tuning signal):** M=16384 N=28672 K=5376 grp=128, 7-15 rounds:
shipped median 93.75 ms (53.9 TF/s) -> patched 83.1-87.7 ms (57.6-60.8 TF/s),
ratio 0.87-0.89; at full M=75904: gate/up 428.9 -> 392.9 ms (54.6 -> 59.6
TF/s, ratio 0.942, 12 rounds), qkv 102.8 -> 96.7 ms (ratio 0.955), out
116.8 -> 96.3 ms (ratio 0.815), down 221.0 -> 196.6 ms (ratio 0.935). Noisy
shared GPU, but the patched arm wins every round-median. SASS K-loop body
604 -> 387 instructions (HMMA 64, LDSM 16 x4, LDGSTS 9, FMUL 32, F2FP 16,
I2FP 32, IMAD 98, 1 bar). Ablations (compute is ~64% of the loop; dequant
~8%; issue+dequant combined ~2-8% when removed): the win is from barrier
removal/overlap, not from a DRAM reduction.

**Correctness:** `bf16_act_probe` (on final kernel) ALL OK incl. int4/uint4/nf4
at 128x128 & 130x128; `ref_probe` fp64 reference ALL OK for int4/uint4/nf4 x
{bf16, fp16} x M={128,130} x grp={32,64,128} x K={256,384,1024} x
KS={1,2,3,4,6}; `nvfp4_probe` ALL OK; multi-arm cross-check vs shipped cubin at
M={1,64,127,128,129,130,256}: 0 bad, maxabs 0 (bit-identical). Variants tried
and rejected (all slower or neutral): 8 warps / 256x128 / 128x256 tiles,
NVSTAGES=3/4 (occupancy 2->1 CTA/SM), 128x64 & 64x128, BPAIR4, L2 band
{0,4,8,32,64} (16 kept), preload/ring/swap tweaks. Host `cuda_int4` route
(ops/Matmul.hpp) unchanged: `min_rows=128` with `VKOP_CUDA_MIN_ROWS`, group%32
and k%group gates, split-K unchanged.
