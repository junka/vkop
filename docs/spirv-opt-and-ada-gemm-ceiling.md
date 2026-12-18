# spirv-opt -O over the shader archive, and where the Ada GEMM ceiling actually is

Measured 2026-12-15 on `b3` (RTX 4000 Ada, driver 620.73.04, shaderc v2026.4,
spirv-tools 2023.6 on the dev box / v2026.4 on b3).

Two questions, one answer each:

1. Does `spirv-opt -O` over every archived module buy anything on Ada?
2. How far is the CUDA-bridge GEMM from what cuBLAS reaches on the same card?

## 1. `-O` and the build

### It could not be turned on before

`glslc` refuses to optimize what it just compiled when the target is spelled as
a bare SPIR-V version:

```
$ glslc -c matmul_coop16.comp -fshader-stage=compute --target-spv=spv1.3 -O
shaderc: internal error: compilation succeeded but failed to optimize:
Invalid SPIR-V binary version 1.3 for target environment SPIR-V 1.0
```

`--target-spv=spv1.3` implies a Vulkan **1.0** environment, and shaderc's own
optimizer then rejects a 1.3 module. `--target-env=vulkan1.1` selects the same
SPIR-V 1.3 and the optimizer accepts it. The two forms emit the same code: a
word-for-word diff over seven shaders (including the coop16 GEMM) shows one
differing word, the `OpModuleProcessed` string `target-env vulkan1.0` vs
`vulkan1.1`. That is why the tree had only 6 of 177 variant builds carrying
`-O`, and only the ones that already passed `--target-env=vulkan1.1|1.3`.

### What the pass does to the hot modules

| module | before | after | note |
|---|---|---|---|
| `buffer_matmul_coop16_bda` | 85,404 B | 77,032 B (-9.8%) | 1941 -> 1342 instrs |
| `buffer_matmul_coop_bda` | 38,972 | 32,268 (-17.2%) | |
| `buffer_matmul_coop16_8x2` | 108,812 | 99,680 (-8.4%) | |
| `buffer_attention_flash_coop8` | 163,956 | 107,608 (-34.4%) | |
| `buffer_matmul_coop_f16_cm2` | 10,944 | 13,348 (+22.0%) | grows |

Instruction histogram for `matmul_coop16_bda`: `OpLoad` 325 -> 60,
`OpStore` 185 -> 17, `OpFunctionCall` 18 -> 0 (every helper inlined),
`OpVariable` 165 -> 13, `OpPhi` 6 -> 62. The module gets smaller and flatter,
which is what you want to hand a driver.

120 of 578 modules **grow** under `-O` (the scalar-heavy ones: `fused_elemwise`,
`attention_flash_*_hd256`, `matmul_lowbit_kq*_r4`, `conv2d`, `gridsample`).
Inlining costs more than it saves there. This is why the pass is a knob and
not unconditional.

### Wiring

`VKOP_SPIRV_OPT` (default OFF) optimizes **once, at archive pack time**, not
at the 32 compile sites. `cmake/spirv_opt_one.cmake` derives each module's
target environment from its own SPIR-V header word (1.3 -> vulkan1.1, 1.6 ->
spv1.6), because the archive mixes both and spirv-opt rejects a module newer
than its environment. Modules carrying capabilities the installed spirv-tools
does not know (Float8EXT 4212, BFloat16CooperativeMatrixKHR 5116, DecodeVector)
are copied through unoptimized rather than dropping the key from the archive.

Verified: `-DVKOP_SPIRV_OPT=ON` configures, `shader_archive` builds 543 entries
(this box's glslc cannot emit the fp8/coopvec/cm2 modules b3's does), and the
packed `buffer_matmul_coop16_bda` is 77,036 B against 85,404 unoptimized.

### The performance question: answered, and the answer is zero

The interesting part is whether Ada's own driver compiler already does this
work. It does. `-O` is **free of benefit on this device**: every route measured
within +-1% of unoptimized, and the residue is a stable *slight* slowdown, not
a gain.

Getting that number required abandoning the cross-process method. This card
(RTX 4000 Ada) sits at P5/1500 MHz (max 3105) and a fresh process lands in a
different clock state from the last one, so two processes cannot be compared at
all -- not even when they run the same code. What settled it:

* the `cuda_f16` route, which reads no SPIR-V whatsoever, measured 540.6 vs
  317.4 us between two adjacent processes (-41.3%), each with 0.0% internal
  spread;
* an A/A null -- the *same* archive on both sides -- produced a +27.2% pair at
  2048^3.

There is no passwordless sudo on `b3`, so the clocks cannot be pinned. The fix
is to put both arms in **one process** and alternate them: `bench_route
--archives A,B` builds the whole knob grid once per archive, pins each op with
`Op::set_shader_archive()` (the hook `Runtime` uses, resolved inside
`set_runtime_device`), and samples the two arms' matching grid cells adjacent
in time. The unit of evidence is the per-round pair delta `B/A - 1`, taken from
the same round of the interleaved list.

Results (5 rounds per cell, all `bad=0`, device otherwise idle):

| shape | diet | route | default | `-O` | delta | per-round mean\|d\| |
|---|---|---|---|---|---|---|
| 2048^3 | m=2048 fp16 | `coopmat` | 650.7 us | 656.3 us | **+0.9%** | 0.71% |
| 4096^3 | m=2048 fp16 | `coopmat` | 2182.9 | 2193.5 | **+1.0%** | 1.06% |
| 2048x2048 | m=1 fp16 | 10 GEMV cells | -- | -- | **+0.04%** | 1.32% |
| 4096x4096 | m=1 fp16 | 14 GEMV cells | -- | -- | **-0.02%** | 1.56% |
| 4096x4096 | m=1 int4 | 14 lowbit cells | -- | -- | **-0.03%** | 1.79% |

The arms really do dispatch different bytes: over the two archives 551 of 578
keys differ, `buffer_matmul_coop16_bda` 85,404 -> 77,032 B and
`buffer_matmul_coop16_16x8x16` 83,928 -> 74,404 B. The zero is not two arms
silently falling back to the same module.

The `m=1` GEMV and int4 rows are the controls that matter for the *growing*
modules, where inlining is theoretically harmful: `buffer_matmul_lowbit_kq3_r4`
nearly triples (72,572 -> 210,400 B) and `buffer_matmul_fp16` / `_bda_fp16`
grow 1.6x, and none of it shows up at run time either. Ada's compiler is
normalizing all of it -- the pass it undoes is one it already performs.

So the knob stays **OFF**, and the reason is measured rather than assumed. It
remains useful where the driver does *not* re-optimize: MoltenVK (SPIR-V -> MSL),
the PPU ICD, and any target where the SPIR-V is close to the shipped ISA. Re-run
the same `--archives` A/B on those before enabling it there.

### How to reproduce

```sh
# Build the two archives (one tree, one with the option on).
cmake -S . -B build      -DYOLO_USE_FREETYPE=OFF
cmake -S . -B build_opt  -DVKOP_SPIRV_OPT=ON -DYOLO_USE_FREETYPE=OFF
cmake --build build     --target shader_archive -j16
cmake --build build_opt --target shader_archive -j16

# On b3, both arms inside ONE process -- the only form that resolves here.
VKOP_CUDA=0 VKOP_NO_CM2_AUTO=1 VKOP_NO_COOPVEC=1 \
  ./bench_route --weight fp16 --m 2048 --shapes 2048x2048,4096x4096 \
  --rounds 5 --target-ms 25 \
  --archives archive_default.bin,archive_opt.bin --csv ab.csv
```

`bench_route` exits with SIGSEGV on this box *after* printing everything
(the known EGL atexit fault, see `b3-bench-harness-crosscompile`); the numbers
are in the output and CSV regardless. Run under `stdbuf -oL` so the buffers are
not lost in the crash.


## 2. Warp specialization + mbarrier on Ada: the probe wins, the shipped kernel loses

**Bottom line: WS does not close the gap to cuBLAS. Applied to the production
kernel's own tile it is 69 % slower at 4096^3.** The subsections below are the
probe work that led there; "Against the production kernel, same source file"
is the result that counts.

`tools/probes/cuda_launch/gemm_ws_probe.cu`. The shipped cp.async kernel
(`gemm_cpasync_probe.cu`) has every warp both staging and computing, and pays
two `__syncthreads()` per K tile. This kernel splits them:

* **4 producer warps** do nothing but `cp.async.cg` and never touch a tensor
  core. Each posts one `cp.async.mbarrier.arrive.noinc` covering its own
  chunks, so `full[stage]` completes when the bytes *land*, not when the
  issue retires.
* **8 consumer warps** do nothing but `ldmatrix` + `mma`. They wait
  `mbarrier.test_wait.parity` on `full[stage]` and post `mbarrier.arrive` on
  `empty[stage]` when their last `ldmatrix` of the stage is done.
* **Zero `__syncthreads()` in the K loop** (SASS: one `BAR.SYNC`, in the
  barrier-init prologue only).

Same tile as the baseline (128x256x32, warp tile 64x64, `mma.sync.m16n8k16`),
so the only difference is the schedule.

### There is no `.parity` on sm_90-only forms

Ada (sm_89) has no `mbarrier.try_wait.parity` -- ptxas says "Feature
'mbarrier.try_wait.parity' requires .target sm_90 or higher". It does have
`mbarrier.test_wait.parity` (the blocking poll form), which is what this uses.
The plain `mbarrier.test_wait` takes a phase *token*, not a bit, and assembles
on neither.

### Producer count is the whole game

A stage is 27,136 B (128xB K=32 A-tile + 32x256 B-tile) = 1,696 16B chunks. One
producer warp issues 53 `cp.async` per stage and becomes the bottleneck; the
kernel is entirely producer-bound until there are enough of them:

| producer warps | total warps | regs (spill) | 4096^3 |
|---|---|---|---|
| 1 | 9 | 165 (24 B) | 33.3 TF/s |
| 2 | 10 | 165 (24 B) | 55.2 |
| 3 | 11 | 165 (24 B) | 65.8 |
| **4** | **12** | **165 (0)** | **70.5-72.0** |
| 5 | 13 | 128 (312 B) | 22.6 |
| 6 / 8 | 14 / 16 | 128 (312 B) | 22.4 |

P=4 -> P=5 is a cliff, not a slope: `__launch_bounds__(THREADS, 1)` forces the
register budget down as the block grows, and at 13 warps ptxas drops from 165
to 128 registers and spills 312 B. The spill lands in the consumer's MMA loop,
which is exactly what must not spill. **4 is the last producer count before
that cliff.**

### Against the *probe's* barrier kernel (NOT the shipped one)

**Read the next subsection before using these numbers.** This table compares two
probe kernels with the same 128x256x32 tile, so it isolates the schedule and
nothing else -- which is why it was run. It is NOT a comparison against what the
engine ships: the production kernel is a different tile (128x128x32) and reaches
80 TF/s, faster than both of these.

| shape | probe barrier kernel | WS (P=4, S=3) | delta | cuBLAS |
|---|---|---|---|---|
| 1024^3 | 33.4 TF/s | **39.3** | +18% | 60.0 |
| 2048^3 | 51.9 | **61.0** | +18% | 86.5 |
| 4096^3 | 62.8 | **71.8** | +14% | 99.5 |
| 8192^3 | 54.1 | 43.3 | **-20%** | 103.4 |

Correctness: worst relative error 3.9e-4 on every shape (fp16 in, fp32
accumulate, checked against a CPU dot on a sampled band).

The gain over a same-tile barrier kernel is real and comes entirely from the
producer warps. It does not transfer to the shipped kernel, which already gets
more out of 8 uniform warps.

### Why 8192^3 goes backwards

At 8192^3 each operand is 128 MiB against 48 MB of L2, so almost every read is
a DRAM miss. Under DRAM latency the producer/consumer split *hurts*: an
mbarrier advances a whole stage at a time, so once a stage's fill takes longer
than that stage's compute the ring drains and both sides idle between stages.
The barrier kernel has the same stall but its `cp.async.wait_group` lets the
whole CTA re-synchronize on a finer grain and keep all 8 warps issuing loads.
Shrinking the tile to BN=128 and deepening the ring to 5 stages made it worse
(40.2 TF/s), so this is not a tile-shape problem -- it is the stage-granular
handoff against DRAM latency. Closing it needs either more ring depth than
100 KiB of smem allows at this tile, or TMA (`cp.async.bulk.tensor`, sm_90+)
so one instruction moves a stage and the mbarrier tracks a byte count instead
of 1,696 per-chunk arrivals.

**So the honest statement is: warp specialization + mbarrier beats a same-tile
barrier *probe* by 14-18% while the operands fit L2 and loses 20% once they do
not, but it does not beat the kernel the engine actually ships** (next
subsection: 68-71 vs 78-80 TF/s at 4096^3). The idea is sound; it is simply not
the binding constraint on this kernel.

### The bridge loads PTX, and that is a real constraint

`VK_NV_cuda_kernel_launch` takes **PTX**, not a cubin: the driver JITs it at
`vkCreateCudaModuleNV` time. Everything above was measured from an nvcc cubin.
`tools/probes/cuda_launch/jit_ws.cu` loads the same PTX through the driver API
and runs it, which is the bridge's path.

What it establishes (and what it does not yet):

* **JIT accepts the kernel.** `cuModuleLoadDataEx` on the sm_89 PTX succeeds on
  b3, so `mbarrier.test_wait.parity` + `cp.async.mbarrier.arrive.noinc` are
  fine in JITed PTX.
* **The driver API needs the smem opt-in too.** Without
  `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` the
  first launch returns `invalid argument` (1) for 81,456 B -- the same ceiling
  the runtime API hides. The bridge must do this on the `CUfunction` it gets
  back from the module, or any tile above 48 KiB silently fails to launch.
* **JIT vs cubin: equivalent.** Measured with both arms in one idle window,
  best of five releases each (`spread` printed, because a foreign job appearing
  mid-run poisons every later launch):

  | shape | nvcc cubin | PTX JIT (what the bridge uses) | spread |
  |---|---|---|---|
  | 2048^3 | 61.8 TF/s | 61.2 | 2.9% |
  | 4096^3 | 67.5 | 67.3 | 6.5% |

  So the driver's JIT of this PTX is within 1% of nvcc's own SASS, and the WS
  win survives the bridge's load path unchanged -- no cubin pipeline needed.
  An earlier run showed 42.6 vs 71.8 and looked like a 40% JIT penalty; that
  was a shared-GPU artifact -- a `minimax_h3` inference job held the card at
  100% utilization / 122 W through it, and the *native* binary measured alone in
  the same window also fell from 71.8 to 38 TF/s. **On this box, never compare
  two GPU numbers taken in different windows.**

### Against the production kernel, same source file: WS LOSES, and here is why

The version above compared the WS *probe* (128x256x32, 12 warps) against the
production kernel (128x128x32, 4 warps) -- two different tiles. The comparison
that actually answers "can WS close the gap to cuBLAS" puts the split inside
`kernels/gemm_f16_swz.cu` itself, behind `-DWS_PRODUCERS=N`, so both arms share
one kernel body and only the schedule differs. `WS_PRODUCERS=0` is required to
produce byte-identical PTX (verified: `diff` of the PTX with comments stripped
is empty), and it does; `=1` is now rejected by a `static_assert` (see below).

Two things the first attempt got wrong and this one fixes:

* **KTP is the number of K tiles a block walks** (`for n = 0; n < KTP`), not the
  tile's K width. Passing 32 at K=4096 computes a quarter of the reduction: it
  answers wrong *and* runs 4x fast, which is how a probe once reported 319 TF/s
  against a 105 TF/s instruction ceiling. The launch passes `K/BK/KS = 128`.
* **Both arms must be timed through PTX JIT, interleaved, per round, in one
  process** (`jit_pair.cu`). Cross-window comparison on this box is invalid --
  an A/A null run measured +27 % from clock state alone.

Result, 2 producer warps, both arms verified (rel 3.5e-4) before timing:

| shape | uniform `vkop_gemm_f16_swz` | + WS (2 producers) | B/A |
|---|---|---|---|
| 1024^3 | 54.7 TF/s | 40.1 | 1.36 (36 % slower) |
| 4096^3 | 80.5 TF/s | 46.4 | 1.69 (69 % slower) |

Both arms at 2 CTA/SM (`MINBLK=2`, 168 regs, 0 spill), so WS even gets *more*
warp slots: 12 warps/SM against 8. It still loses by 69 %.

The elimination, in the order the numbers forced it:

| hypothesis | test | result |
|---|---|---|
| Extra warps cost occupancy | 6 warps @ `MINBLK=2` | 168 regs, 0 spill, 2 CTA/SM -- **eliminated** |
| `phase[]` array spills to local | computed parity `(n/STAGES)&1` | stack frame 24 B -> 0, `ld.local` gone -- **no effect** |
| Poll backoff is wrong | 64 / 256 / 1024 / 4096 ns | flat to 1024, then collapses to 17.9 TF/s at 4096 |
| Producer not far enough ahead | `STAGES=6` ring | gap 68 % -> **18 %** (67.4 vs 56.5) |

So the cost is not occupancy, not local memory, not the spin policy: it is that
the consumer is *always* waiting, and the 4096 ns row is the tell (a kernel whose
consumer is usually ready barely notices a 4 us poll interval; this one lost 78 %
of its throughput). Deepening the ring confirms the mechanism from the other
side -- with 6 stages the handoff has enough slack to fall to 18 % -- but 6
stages of this tile is 96 KiB, which drops the uniform kernel to 4 warps/SM
(1 CTA), so it cannot be bought at the shipped tile size.

The structural statement: `cp.async.wait_group` is a hardware scoreboard
(`DEPBAR` in SASS -- the warp is descheduled and costs nothing while waiting),
whereas `mbarrier.test_wait.parity` on sm_89 is the only parity wait available
(there is no `try_wait` below sm_90) and it is a **software poll**: load, branch,
still eligible, repeat. Replacing a zero-cost hardware wait with a software one
is only worth it if what it waits *for* arrives sooner, and at 3 stages on a
128x128x32 tile it does not.

### Hybrid: hardware scoreboard + named barriers (`-DWS_BARRIER=1`)

The mbarrier result above points at exactly one thing -- the software poll -- so
the natural next step is a handoff where *nothing* polls. `WS_BARRIER=1` keeps
the split and replaces both waits with hardware:

| wait | mechanism | SASS |
|---|---|---|
| bytes landing | `cp.async.wait_group` on the producer | `DEPBAR` |
| stage full | producer `bar.arrive` -> consumer `bar.sync` | `BAR.SYNC.DEFER_BLOCKING` |
| stage empty | consumer `bar.arrive` -> producer `bar.sync` | `BAR.SYNC.DEFER_BLOCKING` |

This is not the asymmetric-barrier attempt the README records as a 44-vs-61
failure: that one arrived immediately after *issue*, publishing a stage whose
bytes were still in flight. Here the producer's `bar.arrive` sits strictly after
the DEPBAR for that stage.

It is correct at 512^3 through 3072^3 and at 4096^3 once one accounting bug was
fixed (below), and it **recovers most of the mbarrier loss without beating the
shipped kernel**:

| 4096^3 | TF/s | vs uniform |
|---|---|---|
| uniform, 3 stages, 2 CTA/SM (**shipped**) | 79.4 | -- |
| mbarrier WS (poll) | 46.4 | -42 % |
| **named-barrier WS**, 3 stages, 2 CTA/SM | 62.7 | **-21 %** |
| named-barrier WS, 5 stages, 1 CTA/SM | 64.6 | -19 % |
| *uniform* 5 stages, 1 CTA/SM (for reference) | 68.6 | -14 % |

Same ordering at 2048^3 (-30 %) and 1024^3 (-32 %). So the poll was worth ~20
points, and what is left is the ring depth: with 5 stages the WS gap collapses
to 2.7 % against a 5-stage uniform arm -- but a 5-stage uniform arm is itself 14 %
*slower* than the shipped 3-stage one, because 5 stages of this tile is 80 KiB
and costs the second CTA. The shipped kernel is at the vertex of that trade, and
the split cannot buy stages it does not have.

Two things this round established that are worth keeping:

* **The `cp.async` group accounting is load-bearing.** The first version committed
  only when it issued, so on the final laps the group left outstanding by
  `wait_group<STAGES-2>` was the very stage being published. It verified at
  KTP <= 64 and produced rel 4e-2 at KTP = 128. The uniform kernel is safe
  because it commits *every* lap, empty group included; the WS loop has to do the
  same. `WS_BARRIER_WAIT_ALL` (`wait_group 0`) is the diagnostic that isolated
  this -- if a WS variant is correct with it and wrong without, the group
  arithmetic is off by one.
* **Named barriers also arrive on `bar.sync`**, so a barrier one side only syncs
  on still counts that side. Both ring barriers must be sized for the whole CTA;
  sizing them per role makes the counts drift and deadlocks on lap 2.

What the exercise did establish, and what stays useful:

* The driver JITs `mbarrier` + `cp.async.mbarrier.arrive.noinc` correctly, within
  1 % of nvcc SASS.
* `test_wait.parity(bar, p)` means **phase p has COMPLETED** -- established
  empirically by `mbar_sem.cu`, not from docs. Reading it as "the phase the
  barrier is in" inverts the pipeline and produces a silently wrong matrix.
* The hoisted cp.async walk computes each thread's swizzle XOR once, which is
  only sound if the per-thread row stride is a multiple of 4. One producer warp
  (32 threads) gives B a stride of 2 rows and yields rel 0.95 -- a wrong answer,
  not a slow one. `-DWS_PRODUCERS=1` is now a compile error.

### The Vulkan side: what a shader can and cannot express

The CUDA hybrid above only works because `bar.arrive id, count` takes an explicit
**thread count**, so the producer and consumer can be different instruction
streams. The obvious question is whether a Vulkan shader can do the same thing.
It cannot, and the answer is measured rather than argued
(`tools/probes/cuda_launch/split_barrier_probe.cpp`):

**1. The only split-barrier instruction takes a scope, not a count.**
`VK_EXT_shader_split_barrier` is present on b3 (extension yes, feature bit TRUE,
`splitBarrierReservedSharedMemory=0`), and a module using
`OpControlBarrierArriveEXT`(6142) + `OpControlBarrierWaitEXT`(6143) runs. But
neither op has a thread-count operand, and the spec is explicit about who must
execute them (SPV_EXT_split_barrier rev 1):

> When *Execution* is Workgroup or larger, behavior is undefined unless **all
> invocations within Execution execute the same dynamic instance** of this
> instruction. When *Execution* is Subgroup or Invocation, the behavior of this
> instruction in non-uniform control flow is defined by the client API.

A partitioned barrier is therefore not forbidden outright -- it needs either the
scope narrowed to `Subgroup`, or Vulkan to define `Invocation`-scope split
barriers under non-uniform control flow. Neither serves the CUDA hybrid:

* `Subgroup` scope syncs *within* a subgroup; the handoff is producer warps ->
  consumer warps, i.e. across subgroups, which requires `Workgroup` scope and so
  the all-invocations rule.
* Vulkan defines no `Invocation`-scope split-barrier behaviour for compute.

CUDA's `bar.arrive id, count` sidesteps all of it by *declaring a participant
count*, which is exactly what lets producer and consumer be different instruction
streams. Nothing in Vulkan declares one.

The alternatives are also closed: `OpNamedBarrierInitialize` /
`OpMemoryNamedBarrier` need capability `NamedBarrier`, which requires `Kernel`,
which Vulkan does not provide. `barrier()` (`OpControlBarrier`) is a full
rendezvous -- the whole menu.

**2. Even if it could partition, a split barrier is slower than `barrier()`.**
Three arms, register-only body (an earlier global-memory version measured
contention, not barriers), 256x512 invocations, two runs each:

| sync points | no barrier | `OpControlBarrier` | arrive+wait | split / barrier |
|---|---|---|---|---|
| 64 | 0.0034 ms | 0.0096 | 0.1034 | 10.6x |
| 256 | 0.0035 ms | 0.0317 | 0.4575 | 14.4x |

Per pair that is ~1.8 us for arrive+wait against ~0.11 us for `barrier()`. The
split barrier is not a cheaper handoff waiting for a partitioning scheme; it is
the expensive one.

So the Vulkan path has nothing to gain here on either axis. Whatever closes the
Ada GEMM gap has to do it inside the uniform kernel (fewer live operands, a
register-budgeted epilogue), not by handing the staging to other warps.

#### The toolchain: what can actually emit these opcodes

Worth recording because the first pass at this got it wrong. Asking "does a newer
glslc help" splits into two answers:

* **glslc/glslang: no, not at any version available here.** `GL_EXT_split_barrier`
  landed in glslang **16.5.0 (2026-07-31)**; this box's glslc is shaderc 2023.8,
  which has no such builtin in the binary (`strings glslc | grep -i
  split_barrier` finds nothing, and the GLSL front-end rejects the extension).
  Upstream's spelling is `controlBarrierArrive(exec, mem, storage, semantics)` /
  `controlBarrierWait(...)` under `#extension GL_EXT_split_barrier : require`.
  b3 has no glslc, glslangValidator, spirv-as or slangc installed at all.
* **spirv-as: yes, today, under the INTEL spelling.** 6142/6143 are the same
  opcodes with the same operands -- `SPV_EXT_split_barrier` is an explicit
  *promotion of* `SPV_INTEL_split_barrier` -- but the tabulated grammar on this
  box (SPIRV-Tools v2025.1, headers dated Feb 2025) predates the EXT name and
  only knows `OpControlBarrierArriveINTEL` / `OpControlBarrierWaitINTEL`:

  ```
  OpCapability SplitBarrierINTEL
  OpExtension "SPV_INTEL_split_barrier"
  OpControlBarrierArriveINTEL <exec> <mem> <semantics>
  OpControlBarrierWaitINTEL   <exec> <mem> <semantics>
  ```

  `spirv-val --target-env vulkan1.2` accepts that module, and the b3 driver runs
  it. So `SPLIT_MODULE=<path.spv>` loads a spirv-as-built module in place of the
  generated one. The hand-emitted generator in the probe exists for the *timing*
  fixture (three arms, unrolled bodies, one source), not because the bytes are
  unreachable.

#### Two traps in hand-assembling that probe

Both produce a **segfault in the driver**, never an error message, so `spirv-val`
is the only usable feedback loop. Set `SPLIT_DUMP=1` to write `module_<kind>.spv`
and validate it.

* **The header's ID bound must exceed every id used.** It said 100 while the
  unrolled body allocated ids from 200 up -- so every module with more than zero
  sync points was invalid, and "the control arm ran" was not evidence of
  anything. `spirv-val`: `Result <id> '200' must be less than the ID bound '100'`.
* **SSA: each `OpAccessChain`/`OpLoad` needs its own id**, including for the same
  address in the epilogue. `spirv-val`: `Id 17 is defined more than once`.

(Also: b3's `spirv-val` is old enough to name capability 6141 `SplitBarrierINTEL`
and reject the `SPV_EXT_split_barrier` extension string. That is a validator
version artifact -- the same number is `SplitBarrierEXT` in the current grammar,
and the module runs on the driver either way. Validate the *structure*, ignore
that one line.)

### The earlier probe-vs-production number

Kept for the record because it is the measurement the section above supersedes:
against the *probe*'s 128x256 tile, WS was 69.0/68.1/71.3 TF/s where the
production kernel measured 78.6/78.2/80.0 -- ~12 % slower, which is a much
smaller penalty than the same-source 69 %. The difference between those two
numbers is itself informative: at 128x256 both arms are at 1 CTA/SM already, so
WS's occupancy cost is nil, and the schedule's own penalty is ~10 %. At the
shipped 128x128 tile the uniform kernel gets 2 CTA/SM and WS's 3-stage ring
cannot follow it -- that occupancy *is* the 69 %.

## 3. cuBLAS ceiling on this card

> **Correction (2026-12-17):** the cuBLAS figures below (and the 96.6-100 TF/s
> ceiling used throughout this document) were measured on zero/one-filled
> operands, which hold a higher SM clock than random data. On the same data,
> k8+TAIL_OUT vs cuBLAS 4096^3 is 0.7-1 % (see "The 20 % gap was a clock
> artifact" near the end). Read the TF/s columns below as zero-data rates.

`lt2.cu` (cuBLASLt heuristic, 8 algorithms each, fp32 accumulate, correctness
checked by filling both operands with 1.0 and requiring `C[0][0] == K`):

| M,N,K | ms | TF/s |
|---|---|---|
| 1024^3 | 0.036 | 60.0 |
| 2048^3 | 0.199 | 86.5 |
| 4096^3 | 1.381 | 99.5 |
| 8192^3 | 10.63 | 103.4 |
| 128 x 4096 x 4096 | 0.056 | 76.3 |
| 512 x 4096 x 4096 | 0.191 | 89.7 |
| 1024 x 4096 x 4096 | 0.375 | 91.7 |

The pure-MMA ceiling on this part is 105-107 TF/s (`mma_peak.cu`, 8 independent
accumulators), so cuBLAS is within ~4% of the instruction issue floor at
8192^3. Note this supersedes the 96.4 TF/s in
`tools/probes/cuda_launch/README.md`: that was a single `cublasGemmEx`
algorithm, where this sweeps the heuristic's set and keeps the best.

For reference, from the same directory: the cp.async bridge kernel runs
54-58 TF/s end-to-end on device-local buffers, and the tuned native build of
the same kernel 61.0 TF/s.

### Where the 4096^3 gap actually sits, re-measured in one window

The numbers above are from separate sessions. Re-measured on the shipped
128x128x32 / 3-stage / 2-CTA kernel and on cuBLAS in one clock window
(`jit_pair` interleaves arms per round; cuBLAS bracketed before and after, and
it read 96.0-96.2 in every bracket):

| arm | best ms | TF/s | vs cuBLAS |
|---|---|---|---|
| cuBLAS fp16 -> f16 | 1.429 | **96.2** | — |
| shipped kernel, as built | 1.693 | 81.2 | 84% |
| `-DNOLOAD` (staging emits nothing) | 1.506 | 91.3 | 95% |
| `-DNOLDSM` (ldmatrix results are constants) | 1.468 | 93.6 | 97% |
| no staging AND no ldmatrix (mma only) | 1.337 | 102.8 | **107%** |
| pure-MMA ceiling (`mma_peak`, 192+ blocks) | — | 106.7 | 111% |

Read it as: **the memory-free kernel is not merely competitive, it beats
cuBLAS.** So the entire gap is memory/MMA overlap, and it splits almost evenly
between the two halves -- staging alone is worth 10 points, the smem->fragment
read alone 12, and they overlap so poorly that removing both (22 points'
worth) yields 21.6. cuBLAS sits at 96.2; this kernel's memory-free ceiling is
106.7; the pipeline is delivering 81.2 of the 106.7 the mma issue allows.

That is the same conclusion the section above reached by a different route (a
128x256 probe: 59.8 full, 89.4 mma-only), and it now holds at the shipped tile.

Two budgets explain why the obvious knobs are already spent:

* **smem.** A stage is A(8 KiB) + B(8 KiB) = 16 KiB. Three stages is 48 KiB per
  CTA, and two CTAs is 96 KiB against Ada's ~99 KiB useable. Five stages is
  80 KiB per CTA, 160 KiB for two -> 1 CTA/SM. There is no room for a fourth
  stage at 2 CTA/SM: 4 x 16 = 64 KiB, 128 KiB for two, over the cap. Confirmed
  by the earlier sweep (3 stages best; `s4` at 65536 B drops to 1 CTA -> 55.4).
* **registers.** 201 live, so 65536/201 = 326 threads/SM worth of budget: two
  128-thread CTAs fit (50 KiB of the 64 KiB register file) with 100+ spare
  registers' worth of headroom -- and `__launch_bounds__(, 2)` still got 2
  CTA/SM, so registers are *not* what limits this tile. Occupancy is 8 of 64
  warps (12.5%), and it is smem and the 128x128 tile's reuse, not registers.

The remaining Vulkan gap is the kernel's own structure -- how the staging and
the smem reads interleave with mma. *(Correction, 2026-12-16: the clause
"not instruction count" that stood here is wrong; see the SASS comparison
below. Stage depth and CTA/SM remain at the vertex of the trade.)*

### The gap is instruction issue, measured against cuBLAS's own SASS

The cuBLAS that actually runs here is `sm80_xmma_*` (Ada has no sm_89 cubin), so
its SASS can be read directly. It ships a kernel with **the same shape as this
one** -- `nn_tilesize160x128x32_stage3_warpsize2x2x1_tensor16x8x16`, i.e. 4
warps, BK=32, 3 stages, 1 CTA/SM, 55296 B -- which is a direct instruction-level
control. Its inner loop, counted between the loop label and its backward branch:

| | ours 128x128 | ours 160x128 | cuBLAS 160x128x32 |
|---|---|---|---|
| instructions per HMMA | 4.06 | 3.88 | **2.08** |
| LEA | 25 | 26 | **0** |
| IMAD family | 57 | 51 | **0** |
| LOP3 | 15 | 15 | 1 |
| LDSM | 24 (16 x2 + 8 x4) | 26 | 18 (8 x4.t + 10 x4) |
| measured TF/s | 81.2 (2 CTA/SM) | 60.2 | ~96 |

The mechanism is address formation. cuBLAS writes `LDSM [R0+UR5+0x800]`: the
per-lane part in R0, the stage offset in a **uniform** register, the mt step as
an **immediate**. All three are combined by the addressing mode, so the loop
issues no integer work for them. This kernel forms the same address in ALU:
`LOP3` (the XOR swizzle) -> `IMAD *8` -> `LEA +UR5`, once per k16 per nt.

Two changes follow from that, both implemented and both **negative** as
standalone wins, which is itself the informative part:

* **`-DBPAIR4`** pairs the B fragments at stride NT/2 instead of stride 1.
  `swz_chunk` is a permutation inside each 4-chunk group, so
  `swz(c+4k,r) == swz(c,r)+4k` exactly (0/192 failures), which makes the
  partner a constant +64 B and lets the whole pairing ride the setup-time
  `colB` table with no per-lane select. It does what it claims -- B's LDSM goes
  16 x2.trans -> 8 x4.trans and the loop drops 20 % of its instructions
  (310 -> 249 at 160x128, 3.88 -> 3.11 per HMMA). Measured: **+0.7 % at
  160x128, -0.9 % at 128x128.** A 20 % instruction reduction buying 0.7 % says
  issue count is not the binding constraint at 2 CTA/SM.
* **160x128 CTA** (80x64 warp tile, the cuBLAS shape, `NVSTAGES=3` so the
  epilogue scratch fits): **-22.3 %**. Same instruction stream per HMMA, same
  smem class, but it drops to 1 CTA/SM -- 4 warps/SM, one per scheduler.

Together those two bracket the answer: at 1 CTA/SM a warp is alone on its
scheduler and must hide every latency itself, and this kernel cannot; at
2 CTA/SM it can, and halving the instruction count barely registers.

### What the instruction count is actually worth: nothing, measured four ways

The section above opened the door to "reduce the per-HMMA instruction count".
That hypothesis has now been tested four independent ways and is **dead**:

| change | loop insts | per HMMA | measured |
|---|---|---|---|
| `-DBPAIR4` (B fragments x4 instead of x2) | 260 -> 249 | 4.06 -> 3.89 | **+0.7 %** |
| `-DSMEM_ADDR32` (cp.async dst base in shared space) | 260 -> 254 | 4.06 -> 3.97 | **+0.2 %** |
| both | — | — | inside the noise |
| `-DMT_OUTER` (nt-outer mma nesting, the cuBLAS order) | identical SASS | — | **0.0 %** |

The last row is the useful one: swapping the mma loop nesting to match cuBLAS
produces **byte-identical SASS**, so ptxas already normalises that choice. The
first two shave instructions without moving the clock. cuBLAS issues 2.08
instructions per HMMA and measures 96.5 TF/s (1.424 ms, confirmed against the
`cublasGemmEx` path this box actually loads, v12.3); this kernel issues 4.06 and
measures ~76-81. The ratio of instruction counts (1.95) is close to the ratio of
times (1.24) only by coincidence -- the experiments above say the instructions
are not what is being paid for.

### What is being paid for: warp availability, not prefetch depth

Hold the PTX fixed and change only the dynamic-smem request (`jit_pair`'s
`JIT_PAIR_PAD_x`, which inflates the request without the kernel touching it):

| same 128x128x32 s3 PTX | TF/s |
|---|---|
| 2 CTA/SM (8 warps/SM) | 77.1 |
| 1 CTA/SM (4 warps/SM) | **60.3 (-21.3 %)** |

and the native 160x128 arm (1 CTA/SM by construction) lands at 60.2-65.8, i.e.
the same place. **The 16-% larger tile buys nothing at equal occupancy; all of
its 22 % loss is occupancy.**

Ablating the two memory halves at *equal* occupancy (both arms padded to
1 CTA/SM, base = 67.7):

| arm | TF/s | gain |
|---|---|---|
| staging deleted | 81.5 | +21.7 % |
| ldmatrix deleted | 79.2 | +17.3 % |
| both deleted (mma only) | 102.8 | +52 % |

At 2 CTA/SM the same two ablations were worth 10-12 points each, so the second
CTA absorbs part of the memory latency but nowhere near all of it.

Deepening the ring does not help: at 1 CTA/SM, STAGES=4 measures 64.0 and
STAGES=5 measures 65.6 against 67.7 for STAGES=3. So it is not prefetch depth.

### BK=64: the one positive result, and why it cannot be cashed in

At **equal occupancy** (both 1 CTA/SM) BK=64 s3 beats BK=32 s3 by **8.9 %**
(70.8 vs 64.3). The earlier "-11 %" for BK=64 was an occupancy confound: it is
96 KiB, so it runs 1 CTA/SM against the shipped arm's 2.

The mechanism is not in-flight bytes. Holding smem equal at 96 KiB and occupancy
at 1 CTA/SM:

| config | in-flight | __syncthreads over K=4096 | TF/s |
|---|---|---|---|
| BK=32, STAGES=6 | 80 KiB | 128 | 65.4 |
| BK=64, STAGES=3 | 64 KiB | **64** | **71.7** |

More bytes in flight, fewer TF/s. What BK=64 halves is the synchronisation
count -- and with one CTA resident, a `__syncthreads` parks every warp on the
SM. That is the same effect that makes 8 warps in one 256x128 CTA (68.6) lose
to the same 8 warps split across two CTAs (81.2).

Cashing it in needs BK=64 *and* 2 CTA/SM, which the smem budget forbids: 32 KiB
per stage means 2 stages is 64 KiB/CTA, 128 KiB for two. The only 2-CTA/SM
BK=64 shape that fits is BM=64, and it measures **-21 %** (60.3 vs 76.6): halving
the CTA's M halves the per-warp reuse, which costs more than the barriers save.

### The right kernel to compare against (the earlier analysis used the wrong one)

Everything above compared against `sm80_xmma_*` cubins pulled out of
`libcublas.so.12`. **cuBLAS does not run those on this box.** Asking CUPTI which
kernel it actually launches for 4096^3 fp16->fp16 (`tmp/cbname.cu`, kernel
activity, non-zero operands):

```
ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_nn
  grid=(32,32,1) block=128  smem_dyn=0  smem_static=32768  regs=234
```

That symbol lives in **libcublasLt.so.12**, not libcublas, and its SASS is in
`cblt12.2958.sm_80.cubin` (Ada has native sm_89 cubins in the same fatbin, but
that kernel only ships for sm_75/80/90, so sm_80 is what runs). The xmma cubins
were a red herring throughout.

The real configuration is **closer to ours than the xmma one**: 128x128 CTA tile,
**4 warps**, 8 warps/SM after occupancy (smem 32 KiB -> 3 CTAs' worth, registers
234 -> 2 CTAs, so 2 CTA/SM). Same occupancy as the shipped kernel. It reaches
96.5 TF/s.

Its main loop is `0x1380..0x1eb0`, a backward `BRA` at `0x1ec0`:

| | cuBLAS (real) | ours |
|---|---|---|
| loop body | **180** instructions | 260 |
| HMMA | 128 x `HMMA.1688` (m16n8k8) | 64 x `HMMA.16816` (m16n8k16) |
| MACs per loop | 4,194,304 | 4,194,304 |
| instructions per HMMA | 1.41 | 4.06 |
| ldmatrix | 8 x x4.trans (A) + 8 x x4 (B) = **16** | 16 x2.trans + 8 x4 = **24** |
| global load | 8 x `LDG.E.LTC128B.128.CONSTANT` | 12 x `LDGSTS` (cp.async) |
| store to smem | 8 x `STS.128` | (folded into LDGSTS) |
| address/misc | 7 IADD3 + 6 IADD3.X + 2 LOP3 + 2 R2P = **17** | ~**172** |
| sync | 1 `BAR.SYNC.DEFER_BLOCKING` | 1 `BAR.SYNC.DEFER_BLOCKING` + DEPBAR |

Both loops do the same 4.19 M MACs. cuBLAS spreads them over twice as many MMA
instructions, which is most of why its ratio is lower -- **that ratio is not a
measure of efficiency**, and the section after the item-1 measurement shows the
two instruction shapes have identical throughput on this hardware.

The part that is real: cuBLAS spends **17** instructions on addressing where this
kernel spends about **172**, and it gets its fragments out in **16** ldmatrix
where this kernel needs **24**.

Three structural facts follow, all of which contradict earlier assumptions here:

1. **It does not use cp.async at all.** `smem_dyn=0` and there is no `LDGSTS`.
   The staging is `LDG` (global -> register, `.CONSTANT` because the operand is
   `__restrict__` const) then `STS.128` (register -> shared). No DEPBAR, no
   multi-stage async pipeline bookkeeping in the loop.
2. **It uses m16n8k8**, not m16n8k16. Half the K per instruction means twice the
   MMA instructions for the same arithmetic -- and the accumulator set is reused
   twice as densely, which is why 128 HMMA fit in 180 instructions. (Measured
   later: the two shapes run at the same MAC rate, so this buys instruction
   density, not throughput.)
3. **B is read with a plain x4 `LDSM`** (`.M88.4`, no `.trans`) on the `nn`
   layout, and A with `x4.trans` -- 16 ldmatrix for the same work this kernel
   does with 24.

So the gap is not "cuBLAS has some clever prefetch we lack", and (measured below)
it is not the instruction shape either. What is left of it: cuBLAS's loop is
**almost pure MMA** -- 128 MMAs against 52 instructions of everything else, while
this kernel's is 64 MMAs against 196. At 8 warps/SM and 2 CTA/SM the difference
is issue bandwidth spent on things that
are not arithmetic.

### Item 1 attempted: LDG+STS instead of the cp.async ring -- **it is 13 % slower**

*(Correction, later in this document: that -13.3 % is the raw arm. It was
never combined with `BPAIR`, still carried a cp.async prologue, and used 2
stages against a 3-stage ring. With `-DBPAIR=1` the same arm is **faster than
shipped** (+1.8 %, and +4.1 % with `EPI_SPLIT=4`). See "The wait form unified:
LDG_STAGE+BPAIR" below. The -13.3 % below stands for the arm as measured then.)*

The plan that followed from the table above was to reproduce cuBLAS's load path
first: replace the cp.async stage ring with LDG->register then STS.128, one
barrier per K tile. That is implemented as `LDG_STAGE` in
`tools/probes/cuda_launch/kernels/gemm_f16_swz.cu` (default OFF; the shipped PTX
is byte-identical, verified with `diff` against `git show HEAD:`).

The implementation does reach the SASS shape it was aiming at. The numbers below
are after the second round of work on it, which also replaced the per-tile global
address recomputation with pointer advance (that alone took 254 -> 226):

| | cuBLAS | shipped (cp.async) | `LDG_STAGE` |
|---|---|---|---|
| loop instructions | 180 | 260 | **226** |
| instructions per k16-equiv HMMA | 1.41 | 4.06 | **3.53** |
| registers | 234 | 201 | **234** |
| `LDGSTS` | 0 | 12 | **0** |
| `LDG.E.128.CONSTANT` | 8 | 0 | **12** |
| `STS.128` | 8 | 0 | **8** |
| barriers per K tile | 1 | 1 + DEPBAR | **1** |
| spills / local memory | 0 | 0 | **0** |

and it is **13.3 % slower**: 9 interleaved rounds x 20 iters at 4096^3, both arms
at 2 CTA/SM (dynamic smem request equal),

```
base (cp.async, STAGES=3)   median 1.801 ms / 76.3 TF/s
LDG_STAGE (two buffers)     median 2.050 ms / 67.0 TF/s   B/A median 1.1330
```

The pointer-advance round is worth recording separately because it is a clean
test of the instruction-count hypothesis on its own: 254 -> 226 instructions
(-11 %) moved 65.9 -> 67.0 TF/s (+1.7 %), and the arm stayed 13 % slower. That is
the fifth independent measurement landing in the same place.

Two things this settles.

**The cp.async ring was not costing what the instruction count suggested.** The
register-buffered form removes the async bookkeeping, the DEPBAR, and 34
instructions per loop, and pays for it with the overlap the ring was buying. The
trade is negative even though extra stages beyond 3 measure worthless -- so what
the ring is worth is not its depth, it is having any asynchronous copy at all.

**The fragment-gather reading of the 254-vs-180 gap is also wrong.** The obvious
next inference was "the remaining difference is ldmatrix and address arithmetic",
but the next section measures the ceiling for that directly and it does not exist.

### The instruction-shape hypothesis, measured to its floor

The remaining structural difference against cuBLAS is that it issues 128
m16n8k8 HMMA per loop where this kernel issues 64 m16n8k16 -- same MACs, twice
the instructions, so its loop gets to be "almost pure MMA" for free. Items 2 and
3 of the rewrite plan were premised on that being worth something.

`tmp/hmma_shape.cu` strips everything except HMMA: no LDSM, no LDG, no STS, no
barrier inside the loop, 16 accumulators in all three variants, so register
pressure is comparable.

```
warps/CTA=4  1 CTA/SM : k16 105.7  k8 103.7  k8x2 104.9 TF/s
warps/CTA=4  2 CTA/SM : k16 106.3  k8 105.5  k8x2 105.9 TF/s
warps/CTA=8  1 CTA/SM : k16 106.4  k8 105.9  k8x2 106.4 TF/s
warps/CTA=8  2 CTA/SM : k16 106.6  k8 106.4  k8x2 106.6 TF/s
```

**The two shapes have identical MAC throughput.** m16n8k8 is not a better
instruction on this hardware; it is the same rate expressed as twice as many
instructions. So "2.08 instructions per HMMA" is not a measure of efficiency at
all -- it is an artefact of counting per k8 instead of per k16. Items 2 and 3
are dead as *throughput* arguments; they would only be interesting as a way to
change register allocation, and item 1 already showed that trimming this loop
does not pay.

(Updated later: the shape does pay on the LDG_STAGE arm, +2.7 % over ldgbp4
and +6.2 % over shipped -- see "MMA_K8: the HMMA shape does line up" below. It
is still not a throughput argument: it pays only when the schedule changes,
and loses 8.3 % on the cp.async ring.)

The numbers that do line up are these: pure MMA 106 TF/s, cuBLAS 96.5, this
kernel 76-81. cuBLAS achieves 91 % of the arithmetic-only ceiling; this kernel
achieves 73-77 %. The gap is in overlapping the memory path with the MMA path,
not in either path by itself -- which the ablation table above already showed
from the other direction (noload +12 %, noldsm +15 %, both +27 %, at 2 CTA/SM),
and the reason both are worth about the same is that they compete for the same
128 bytes/thread of registers and 32 KiB of smem.

### The register-budget experiment: fragments double-buffered across the barrier

The one lever the analysis above left untouched was the 55 spare registers the
shipped kernel has (201 of the 256 a 2-CTA/SM launch allows). If the gap is
LDSM-to-MMA distance, spending registers on a second tile of fragments is the
direct way to buy it, so it was built: `FRAG_DB` in `gemm_f16_swz.cu`.

Mechanism per lap n: mma tile n out of fragments already in registers, then
preload tile n+1's fragments. Every LDSM then has a whole tile of HMMA between it
and its consumer instead of the shipped kernel's `p0=23`.

It places in **228 registers, 0 spill, 0 local memory** at STAGES=3 (232 at
STAGES=4). The usual estimate of 128 accumulators + 2 x 64 fragment registers =
256 overshoots, because ptxas keeps only the live half of each fragment pair.

**It is a small positive result: +0.7 % and +1.3 % in two separate interleaved
runs, both arms at 2 CTA/SM.**

```
run 1 (7 rounds x 15 iters)  base median 74.2 TF/s  FRAG_DB 74.6   B/A 0.9933
run 2 (15 rounds x 15 iters) base median 69.2 TF/s  FRAG_DB 69.6   B/A 0.9872
```

That is the first configuration change since BK=64 to measure positive at
production occupancy, and the only one that does so without spending smem. It is
also small enough that the honest reading is "removes a small cost, does not
close the gap". Its loop is *longer* than the shipped one (265 vs 260
instructions, 2 `BAR.SYNC` vs 1) and still slightly faster, which says the gain
is scheduling, not instruction count -- consistent with everything above.

### Pairing two register-only levers: FRAG_DB + BPAIR is the best measured arm

BPAIR and FRAG_DB both spend registers and nothing else, and they attack different
halves of the same cost -- BPAIR halves B's ldmatrix count, FRAG_DB moves what is
left a tile away from its consumer. Measured individually and together, all at
the shipped 48 KiB / 2 CTA/SM:

| arm | loop LDSM | registers | vs shipped |
|---|---|---|---|
| shipped | 24 | 201 | -- |
| BPAIR alone | 16 | ~211 | **-2.4 %** |
| FRAG_DB alone | 24 | 228 | **+1.3 %** |
| **FRAG_DB + BPAIR** | **16** | **228** | **+2.4 % / +2.5 %** |

The combination beats the sum of its parts by a wide margin (-2.4 + 1.3 would
predict -1.1), which is the interesting part: fewer B fragments in flight leaves
FRAG_DB less read traffic to hide, so the two do not compete for the same slack.
Two runs (7 and 15 rounds) agree to a tenth of a point.

**A correction that matters for reading older numbers here:** `BPAIR4` -- the
form the comments always recommended, and the one credited with "+0.7 %" -- is
inert. Its consumer, `mma_f16_2`, is defined but **never called from anywhere**,
so enabling the flag only shrinks `colB`'s table (8 entries to 4) and leaves the
generated code identical. Any earlier measurement of `-DBPAIR4=1` was measuring
an unmodified kernel. The working pairing is `BPAIR` (nt/nt+1), whose x4.trans
result lands contiguously over two adjacent 2-element arrays and therefore feeds
the plain mma wrapper -- that one really does take LDSM 24 -> 16, and it is what
the timings above use.

Three findings from building FRAG_DB:

1. **The obvious source order defeats the purpose.** Writing `load_frag(n+1)`
   before `mma_frag()` makes ptxas schedule the LDSMs into the gap just ahead of
   the mma, and the measured distance comes out *shorter* than the shipped loop
   (`p0=10` vs 23). Preloading *after* the mma is what produces the separated
   shape (64 HMMA in one run, then DEPBAR, then all 24 LDSM).
2. **STAGES=4 is what costs, not the scheme.** At STAGES=4 the preload needs two
   groups in flight (64 KiB, 1 CTA/SM) and measures -24.8 %. But a plain
   STAGES=4 build of the *unchanged* kernel already measures -2.8 % at equal
   occupancy, so ~22 of those points are FRAG_DB's own; the rest is the stage
   count. At STAGES=3 -- the shipped 48 KiB, 2 CTA/SM -- the same scheme measures
   **+1.3 %**.
3. **A first attempt faulted with an illegal memory access** because `jit_pair`'s
   smem request follows its own `stages` default (3) rather than the PTX's build
   flag; the STAGES=4 arm was launched with 49152 B while the kernel indexed 64 KiB.
   The per-arm `bm_stages` args (positions 16/17) fix it. Worth knowing for any
   future arm that changes STAGES.

### How far from cuBLAS, measured cleanly: 82.9 vs 96.6 TF/s, and it is staging

Cross-process comparison is unreliable on this box (the clock swings 210 <-> 2205
MHz), and measuring cuBLAS *interleaved* with our kernel in one process makes
cuBLAS read 78 instead of 95 -- the two contend, so that direction is also
invalid. What is valid: `cublas_baseline` standalone reads **96.6 TF/s** (1.423
ms) and `cbforms` confirms the same call from a second binary reads 94.8, while
the kernel arms are timed interleaved against each other.

Clean numbers at 4096^3, all 2 CTA/SM, 48 KiB:

| | ms | TF/s | vs cuBLAS |
|---|---|---|---|
| cuBLAS (`cublasGemmEx`, f16 out) | 1.368-1.423 | **96.6-100.4** | -- |
| shipped | 1.705-1.775 | 78-82 | -25 % |
| **FRAG_DB + BPAIR** | 1.704-1.735 | 79-82 | **-24 %** |
| pure HMMA floor (`hmma_shape.cu`) | -- | 106 | +10 % |

So the two register-only levers close ~1-2 points of a 22-point gap. The
instruction-level comparison explains why: the whole cuBLAS kernel is 1056
instructions and ours is 1058 -- **the instruction counts are the same**. What
differs is allocation: cuBLAS spends 128 of them on m16n8k8 HMMA (half the MACs
each, so the same work) and keeps its epilogue off the main loop's critical path,
while this kernel spends 64 on m16n8k16 HMMA and has to move the same tiles
through the same 48 KiB.

(The epilogue detail matters less than the line above suggests, and it was
wrong in an earlier draft: cuBLAS does route C through the pipeline smem too,
just 16 KB at a time over four passes. See the SASS section below.)

Ablating the combination settles where the time goes (`ablate_shipped.py` against
the combined source):

| arm | TF/s | vs combo |
|---|---|---|
| combo | 82.9 | -- |
| staging elided (`noload`) | **95.9** | **+15.7 %** |
| ldmatrix elided (`noldsm`) | 90.9 | +9.7 % |
| both elided | 91.8 | +10.7 % |
| epilogue elided (`EPI_SKIP`) | 82.9 | **0.1 % (zero)** |

Deleting only the cp.async staging reads 95.9 TF/s, cuBLAS's own number. On its
face that says the whole remaining gap is the global->shared move, and not
ldmatrix, not the epilogue, not the instruction count (1058 vs 1056), not the mma
shape (same throughput), and not occupancy (both 2 CTA/SM).

**That reading does not survive the SASS, and the ablation numbers above should
be treated as an upper bound rather than an attribution.** Two things break it.

First, `noload` does not remove the staging's cost, it removes the state machine
that schedules it. The substituted body is `(void)sa; (void)g;` -- ptxas then
dead-codes the address arithmetic *and* deletes the twelve `LDGSTS`, which is
what makes the loop 182 instead of 260. But the arm still carries
`DEPBAR.LE SB0, 0x1` and `LDGDEPBAR` in its loop body, now with **no cp.async
group left to wait on**. So it measures a compute loop that has been detached
from memory, not one whose memory is free.

Second, the four arms are not monotone. An additive model requires
`both >= max(noload, noldsm)`; on the shipped source that holds (102.8 >= 93.6),
on the combined source it fails (91.8 < 95.9 by 4.1 points). Ablations whose
interaction is larger than either main effect are not measuring separable parts.
The interaction is the scheduling: eliding one half lets ptxas re-time the
other, so the "cost" attributed to each half moves.

What the numbers do support is narrower and still useful: **the arithmetic that
feeds the staging is a large, real cost -- larger than the moves it feeds.**
Removing the cp.async instructions themselves while keeping the addresses is what
LDG_STAGE does, and it is 13 % *slower*; removing the addresses along with them
is 15.7 % *faster*. So the ordering is staging-address-arithmetic > staging-moves
> ldmatrix > epilogue (= zero), and the thing to attack is the walk, not the
copy.

### What the SASS says cuBLAS does, and why this kernel cannot copy it

The PTX question has a short answer: **there is no PTX for this GEMM.**
`libcublasLt.so.12` does embed 536 `.entry` blobs (`.target sm_52` x1, `sm_89`
x23, `sm_90` x85), but enumerating their names turns up only legacy and auxiliary
kernels -- `sgemm_lS`, `cgemm_lV`, `dgemm_l_`, `zgemm_l`, `gemmk1_kernel<...>`,
`magma_sgemmEx_kernel<...>`, `cuda_reorder_awq_weight`. The kernel that actually
runs, `ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_nn`, is
SASS-only. So "how does cuBLAS do it" has to be read from
`cbref/cublas_k.nn.sass`, not from PTX.

Read from SASS, the main loop is 181 instructions for 128 HMMA:

| | cuBLAS | shipped | FRAG_DB+BPAIR | LDG_STAGE |
|---|---|---|---|---|
| loop instructions (steady path) | **181** | 215 | 203 | 201 |
| loop instructions (whole body, any path) | 181 | 260 | 248 | 226 |
| HMMA per loop | 128 (1688) | 64 (16816) | 64 | 64 |
| loop per 128 HMMA of work | **181** | 430 | 406 | 402 |
| non-work instructions | **20** | 116 | 111 | 96 |
| LDSM | 16 | 24 | 16 | 24 |
| global moves | 8 LDG | 8 LDGSTS | 8 | 8 LDG |
| registers | 234 | 201 | 228 | 232 |

**Read the "steady path" row, not the body row.** This kernel's loop contains
three mutually exclusive paths -- 167 (last K tile, no staging), **215 (steady
state)** and 244 (M-remainder, with the out-of-bounds zero-store) -- so the
260-instruction figure that stood here earlier was the *union* and overstates
what executes by 21 %. cuBLAS has exactly one path. Earlier claims in this
document that depended on the union are corrected in place where they appear;
for 4096^3 (`M % 128 == 0`) the tail path never runs and the steady path is the
one to compare.

(The 128-vs-64 HMMA is not a difference in work: `m16n8k8` and `m16n8k16` have
identical MAC throughput, measured on `hmma_shape.cu` at 105.7 vs 105.6 TF/s, so
one cuBLAS iteration and two of ours both cover K=32 on a 64x64 warp tile.)

The 20 non-work instructions are the whole trick, and they come from three
decisions that only work together:

**1. Two stages, so the stage index is a bit.** cuBLAS switches buffers with
`LOP3.LUT R129, R129, 0x4000` for the STS base, `LOP3.LUT R166, R166, 0x4000`
for the second STS base, and `ULOP3.LUT UR8, UR8, 0x4000, URZ, 0x3c` for the
LDSM base -- one XOR per buffer per loop, and the LDSM one rides a *uniform*
register, so every fragment address is `[Rn + UR8 + immediate]`. This kernel
runs STAGES=3, and 3 is not a power of two: the ring index needs
`n % 3`, which ptxas emits as the magic-number divide
`IMAD.WIDE.U32 R2, R36, -0x55555555` / `UIMAD.WIDE UR4, UR6, 0x55555556`, and
every fragment base has to be re-derived each iteration instead of toggled.

STAGES=2 is unreachable here because of the epilogue: `store_epi` reuses the
pipeline smem as a `BM x (BN+8)` half scratch, `128*136*2 = 34816 B`, which is
larger than a two-stage pipeline (`32768 B`), so the `static_assert` forces
STAGES>=3.

**cuBLAS hits the same wall and gets around it by passing four times.** Its
epilogue does use the pipeline smem as a transpose scratch -- but 16 KB at a
time, not 32 KB. The subroutine at `.L_x_639` is 32 scalar `STS` (`STS [R129]`,
`[R129+0x20]`, ... up to `+0x44e0`, i.e. 17632 B of address space) and it is
reached from four `CALL.REL` sites inside the epilogue (`0x2ce0`, `0x2f50`,
`0x31c0`, `0x3410`). 32 stores x 4 B x 128 threads = 16 KB per pass; four passes
move the whole 64 KB accumulator set through, and a single `BAR.SYNC` plus eight
`LDS.128` then reads the transposed result back. So the scratch is quarter-tiled
and time-multiplexed, which is what lets a 128x128 tile keep a 32 KB pipeline.

That is the concrete difference, and it is a sharper one than "cuBLAS has no
scratch": it is the same 64 KB that has to go through smem either way, but
cuBLAS pays it in four bursts that fit in the pipeline's footprint, at the cost
of 32 scalar stores (4 B) where this kernel does one 16 B-per-row-block pass.

Note the store width matches that choice: cuBLAS writes C with
`STG.E.EF.64` (8 B) in eight predicated stores, not 16 B vectors. With a
quarter-tile transpose the natural coalesced width is half a row group, and it
is enough -- the epilogue measures free on both kernels.

**2. Every fragment base is hoisted.** cuBLAS computes `R167`-`R172` once at
`0x0f70`-`0x10d0`, outside the loop; the loop body touches them only through
`+UR8+0x400`-style immediates. This kernel recomputes from `SR_TID.X` every
iteration (`S2R R176, SR_TID.X` is the first instruction of the loop body),
which drags in the `tid&3` / `tid>>4` / `(tid&31)>>4` chain and the per-row
swizzle for all 24 LDSM sites.

**3. Global pointers advance instead of being rebuilt.** cuBLAS: two `IADD3` per
pointer per iteration, with the stride in constant memory
(`c[0x0][0x178]`/`[0x17c]`). This kernel rebuilds the address from `kt` each
time, which at 12 copies is where most of the `IMAD.WIDE` population comes from.

The per-arm loop histogram makes the gap concrete -- `noload` (182) is within one
instruction of cuBLAS (181) while still doing the same 24 LDSM and 64 HMMA, which
is exactly the distance between "the staging is deleted" and "the staging is
free":

| arm | loop (steady) | work | overhead |
|---|---|---|---|
| cuBLAS | 181 | 161 | **20** |
| shipped | 215 | 99 | 116 |
| `noload` | 182 | 95 | 87 |
| `noldsm` | 125 | 75 | 50 |
| `both` | 92 | 71 | 21 |

(`work` counts HMMA + LDSM + LDGSTS/LDG + STS + the barriers; note cuBLAS's work
count is higher than its instruction total minus overhead only because its 128
HMMA are counted individually. The ablation arms also have two paths each; the
steady one is shown.)

Two more things in the SASS worth recording, neither of which is recoverable by
rewriting the source:

- **`LDSM.16.MT88.4` vs `MT88.2`.** cuBLAS reads A with eight `x4.trans` per
  stage; this kernel needs sixteen `x2.trans` plus eight `x4`, because the
  fragment shape of `m16n8k16` does not let a 64x64 warp tile fill an `x4` from
  one row group. That is what items 2 and 3 of the earlier plan were about, and
  it is why `noldsm` and `noload` are not independent: 24 LDSM vs 16 is a real
  difference in the gather, not just in the count.
- **`@!PT LDS RZ, [RZ]` filler.** Six of these in the steady path (fifteen on
  the M-remainder path, so the earlier "18, 7 %" figure was the union). They are
  never executed but occupy issue slots, and they disappear under `noload`.

None of this changes the ranking of the arms already measured. It does name the
next attempt precisely, and it is not another staging scheme:
**quarter-tile the epilogue scratch so a two-stage pipeline fits, then take the
two-stage form** (which is what makes the `ULOP3`-style stage toggle and the
hoisted fragment bases possible at all). Both halves already exist separately --
`LDG_STAGE` is a working two-stage staging walk and `store_epi` is a working
epilogue -- and the only thing that has been blocking their combination is a
`static_assert` about scratch size.

That is a real experiment and it has not been run. It is also not a guaranteed
win: `LDG_STAGE` at two stages is 13 % slower than the three-stage cp.async ring
on its own, and the argument for retrying it is that its 226-instruction loop
still carries 112 scalar instructions from address recomputation that a
`ULOP3`-toggled two-stage form would not need. Whether that lands is a
measurement, not an inference -- and per the section above, the ablation numbers
should not be read as promising 95.9 if it does.

### The address-formation experiment, run: two arms, both negative, and it says why

Two of the three address tricks above were implemented and measured on b3. Both
lost. The point of the pair is that the second one lost for a reason that
**predicts** the first one's null result, and that reason also explains why
cuBLAS can afford the shape it has.

**`-DPOINTER_ADV=1`** hoists the per-thread part of A's and B's global walk out
of `issue()` so the per-call address is `base + n*BK` instead of a rebuilt
64-bit chain. SASS: the steady path goes 215 -> 210 instructions, `IMAD` 19 -> 16.
Measured **+0.2 % slower** (7 rounds x 15, B/A median 1.0017) against an A/A
control that reads 0.9988 -- so it is a real but negligible regression, and
ptxas was already strength-reducing most of the chain. This matches the
LDG_STAGE record, where the same idea in isolation was worth +1.7 % while that
arm stayed 13 % behind: **address arithmetic is not what the kernel is paying
for.**

**`-DRING_UNROLL=1`** flattens the K loop by STAGES so the buffer index is a
compile-time literal inside the unrolled body. This is the strongest available
approximation of cuBLAS's `ULOP3` stage toggle on a 3-stage ring, and it works
exactly as designed: the unrolled body is **168 instructions per lap against the
rolled 215**, `LEA` drops 21 -> 2, `IMAD` 19 -> 6, and the magic-number `n % 3`
(`UIMAD.WIDE 0x55555556` / `ULEA.HI` / `UIMAD -0x3`) leaves the hot path. The
schedule is provably equivalent to the rolled one for every `KTP` from 1 to 12
(stage index, next-tile index and commit-group count all identical).

It is **5 % slower** (median B/A 1.048 and 1.055 in two runs).

Why, and this is the finding: the distance from each `LDSM` to the `HMMA` that
first reads it collapses.

| arm | loop insts | LDSM->HMMA p0 | p50 | mean | measured |
|---|---|---|---|---|---|
| shipped | 215 | 12 | 33.0 | 36.5 | baseline |
| `POINTER_ADV` | 210 | 11 | 32.5 | 36.2 | +0.2 % |
| `RING_UNROLL` | **168** | 10 | **22.5** | 27.2 | **-5.0 %** |
| cuBLAS | 181 | **33** | **42.0** | 48.8 | 96.4 TF/s |

The arm with the fewest instructions in this kernel's history has the worst
latency hiding. Unrolling put three stages of staging into one basic block, and
ptxas scheduled the extra `LDGSTS` right next to the `LDSM`s they compete with,
so the mma waits on a shared-memory read that was issued 22 instructions ago
instead of 33. Register pressure rose 201 -> 234 at the same time (cuBLAS's own
number), which is the same trade `FRAG_DB` makes deliberately and this change
makes accidentally.

cuBLAS is not exposed to this because its `p50 = 42` is *built in*: 128 `HMMA`
per iteration means every `LDSM` has twice as much arithmetic to hide behind
before its consumer arrives. Instruction count and latency hiding both come from
that one shape decision, and they cannot be separated in this kernel by
shortening the loop.

**What this rules out.** "Get the loop to cuBLAS's instruction profile" is now
measured dead three ways: `BPAIR4` (the one number that beat cuBLAS's count, and
it turned out to be an inert flag), `LDG_STAGE`'s pointer-advance round, and
`RING_UNROLL`. Every arm that approached 181 instructions lost. The quantity
that tracks the measurements is the LDSM-to-consumer distance, and the only
thing that raises it is more independent mma work per fragment -- i.e. more
accumulators, which `m16n8k16` at a 64x64 warp tile already spends 128 registers
on.

So the two-stage / quarter-tiled-epilogue experiment above should be re-ordered
in priority. It is still the only untried structural change, but the honest
reason to run it is **not** that it enables `ULOP3` and hoisted bases (that is
worth ~0.2 %, per `POINTER_ADV`); it is that a two-stage ring makes each lap
shorter, and the interesting question is whether the shorter lap raises or
lowers the LDSM distance. `RING_UNROLL` says do not assume it raises it.

That experiment has now been run. It also loses, and the distance measurement
says why in a way that closes this line of work.

### The quarter-tiled epilogue and the two-stage ring, built and measured

`-DEPI_SPLIT=N` is implemented in `store_epi`: the `BM x (BN+8)` transpose
scratch is divided into N row-bands and C passes through it one band at a time,
with a barrier pair per band -- structurally what cuBLAS's `.L_x_639` does with
four `CALL` sites and 16 KB per pass. At `EPI_SPLIT=4` the scratch is 8704 B, so
the `static_assert(EPI_BYTES <= SMEM_BYTES)` that had made `STAGES=2`
unbuildable is satisfied: **`-DEPI_SPLIT=4 -DSTAGES=2` compiles for the first
time.** `EPI_SPLIT=1` is the shipped path and disassembles to the identical 1056
instructions (verified by comparing the SASS text, not the PTX -- ptxas moves
the `bar.sync` past an unrelated shift when the source is reshaped).

Both arms were verified numerically on b3 by `jit_pair` (relative error 3e-4
against its fp64 reference, unchanged from the shipped kernel), then timed
5-7 rounds x 15 iters interleaved:

| arm | loop insts | LDSM->cons p0 | p50 | p75 | max | measured |
|---|---|---|---|---|---|---|
| shipped (s3, whole scratch) | 260 | 12 | 33.0 | 50 | 69 | baseline |
| `EPI_SPLIT=4` (s3) | 263 | 12 | **33.0** | 50 | 69 | **+1.1 % faster** |
| `EPI_SPLIT=4` + `STAGES=2` | 284 | 13 | **31.5** | 58 | 75 | **-10.2 % slower** |
| `-DRING_UNROLL` (for reference) | 168 | 10 | 22.5 | -- | -- | -5.0 % |

**The distance answer the experiment was run to get: the two-stage ring makes it
worse, not better.** The median falls (33.0 -> 31.5) but that is a distraction --
the tail is what the mma actually waits on, and it grows on every measure that
matters: p75 50 -> 58, max 69 -> 75. Two of the 24 ldmatrix now sit 70+
instructions from their consumer where none did before. The mechanism is the
same one `RING_UNROLL` exposed, arriving by a different route: a two-stage ring
gives the scheduler less to interleave, so the `LDGSTS` and the `LDSM` end up
more tightly coupled to their consumers, not less.

So the hypothesis that motivated the whole address-formation line -- "with two
stages, a `ULOP3` toggle and hoisted bases get us cuBLAS's loop" -- is dead, and
it is dead on the measurement rather than on an inference. Its two components
were worth +0.2 % (`POINTER_ADV`) and -10.2 % (this).

**The one thing that did work is the epilogue split itself, at three stages:**
+1.1 %, which is a real result and the only positive number in this section. It
is **not** a pure epilogue effect, though -- that was the first reading and the
SASS corrects it. `EPI_SPLIT=4` at s3 changes the *main loop* too: 260 -> 263
instructions, `IADD3` 16 -> 19, `IMAD.WIDE` 10 -> 7, registers 201 -> 202. The
LDSM distance distribution is unchanged (p50 33.0, p75 50, max 69 -- identical
to the shipped kernel), so it is not a latency-distance effect either. The
shared-memory *request* is unchanged at 48 KiB (`SMEM_REQ_BYTES` is
`SMEM_BYTES`, not the scratch), so the smaller-scratch-footprint explanation is
wrong too. What is left is that the banded epilogue emits 8 barrier pairs where
the shipped one emits 2 and ptxas rescheduled the loop's tail around them; the
1.1 % is real and repeatable but its cause is not identified. `EPI_SPLIT=1`
remains the shipped kernel exactly.

Worth stating plainly, because it is the fourth time: **every arm whose loop
approached cuBLAS's shape lost.** `BPAIR4` (inert flag, so never really tested),
`LDG_STAGE`'s pointer advance, `RING_UNROLL`, and now the two-stage ring. The
only arm that ever beat the baseline changed something outside the main loop (the
epilogue scratch, +1.1 %), or spent registers on latency distance (`FRAG_DB +
BPAIR`, +2.5 %). Those two are the measured direction, and neither is a
reconstruction of cuBLAS's loop.

### Where this leaves it

The shipped 128x128x32 s3 at 2 CTA/SM is at the vertex of the trade as
currently structured. Every remaining lever was measured and is negative:
smaller warp tile, larger CTA tile, more stages, fewer stages, larger BK, paired
B reads, shared-address staging, mma reordering, warp specialisation (69 % loss,
section 2), the hybrid barrier form, LDG+STS staging raw (-13.3 %; with BPAIR
it wins, see the last section), and the
instruction-shape rewrite that items 2 and 3 called for (flat to the floor,
above).

cuBLAS reaches 96.5 at the *same* occupancy this kernel has (2 CTA/SM, 234 vs
201 registers, 32 KiB vs 48 KiB smem), so it is not winning on occupancy either.
What is left is that it gets 91 % of the MMA ceiling out of a tile this size and
this kernel gets 75 %. No configuration tried here closes that, and the one
positive result (BK=64, +8.9 % at equal occupancy) cannot reach 2 CTA/SM.

### The two positive levers stacked: 3.6 % over the shipped kernel

The two arms that measured positive (`FRAG_DB + BPAIR` and `EPI_SPLIT=4`) were
built together and measured against the shipped kernel, all three at 4096^3,
5-7 interleaved rounds x 15 iters, on one box in one session. Both arms verify
identically (rel 3.456e-04 against `jit_pair`'s fp64 reference) so the
combination is correct as well as faster.

| arm | flags | B/A vs shipped | TF/s (median of best round) |
|---|---|---|---|
| `FRAG_DB + BPAIR` | `-DFRAG_DB=1 -DBPAIR=1` | +2.4 % | 77.0 vs 75.1 |
| `EPI_SPLIT=4` alone | `-DEPI_SPLIT=4` | +1.1 % | 75.3 vs 74.3 |
| **all three** | `-DFRAG_DB=1 -DBPAIR=1 -DEPI_SPLIT=4` | **+3.6 %** | 77.1 vs 74.2 |

The increment of `EPI_SPLIT=4` on top of `FRAG_DB + BPAIR` was also paired
directly (combo vs both, 7 rounds): **+1.5 %**. So the two add almost exactly
(+2.4 + 1.1 = 3.5 against 3.6 measured) -- they are independent, and on the SASS
evidence they are not even cleanly separate mechanisms: `EPI_SPLIT=4` at s3 also
reshapes the main loop (260 -> 263 instructions, `IADD3` 16 -> 19, `IMAD.WIDE`
10 -> 7, regs 201 -> 202) with the LDSM distance distribution unchanged. So the
additivity is empirical, not explained.

That is the first arm in this document to clear the shipped kernel by more than
a rounding error in the positive direction. It does not close the gap: 77.1
against 96.4 is still 80 %. But it is the measured answer to "what actually
helps" -- registers spent on latency distance and a banded epilogue -- not a
reconstruction of cuBLAS's loop.

One caveat to check before it ships: `EPI_SPLIT=4`'s +1.1 % is real and
repeatable (5 rounds against the shipped kernel, 7 rounds in a different pair showing
+1.5 % on top of combo, same sign both times) but its cause has not been
established -- see the SASS note above. Both arms were verified correct on
device with the same relative error as the shipped kernel (3.456e-04), and
`EPI_SPLIT=1` is the shipped kernel bit-for-bit (SASS text, 1056 instructions).

### The instruction-class comparison, re-checked under the toolchain b3 actually runs

Every SASS count in this document before this section came from the dev box's
`nvcc`/`nvdisasm`, which is **CUDA 12.0** (V12.0.140). b3's toolchain is
`/data2/wjjdata/cuda132` = **CUDA 13.2** (V13.2.86), and `jit_pair` hands the PTX
to the driver, which JITs it with its own ptxas. The two do not produce identical
output: the steady-path lengths and opcode mix agree (shipped 215, combo 203 on
both), but the barrier differs. Local 12.0 emits `BAR.SYNC 0x0`; b3's 13.2
emits `BAR.SYNC.DEFER_BLOCKING 0x0`. That was verified to be a real encoding
difference, not a disassembler naming change: the two cubins' `BAR` words
differ in the high control word (`0x000fe20000010000` for 13.2 vs
`0x000fec0000000000` for 12.0), and the same b3 `nvdisasm` disassembles the
12.0 cubin as plain `BAR.SYNC` and the 13.2 cubin as
`BAR.SYNC.DEFER_BLOCKING`. The driver's own JIT cache entries for the two L2HINT arms (produced by
`cuModuleLoadDataEx`; the `d3d8...bin` one carries `LDGSTS.E.BYPASS.LTC256B.128`,
the `279b...bin` one `LTC128B`) have the same `BAR.SYNC.DEFER_BLOCKING` word, so
the form is what the runtime sees too. (The local 12.0 `nvdisasm` cannot open a
13.2 cubin at all -- "does not contain Cuda architecture information" -- so the
cross-check only runs in the b3 direction.)

So the "our kernel has no `.DEFER_BLOCKING`" claim from the earlier comparison
was an artefact of the 12.0 toolchain, and is withdrawn. Under b3's compiler the
shipped loop has **1 `BAR.SYNC.DEFER_BLOCKING`** -- same form and same count as
cuBLAS's one barrier. (`FRAG_DB` and the stacked arm have **2**, because the
double-buffered fragment scheme adds a barrier per tile.)

The rest of the mismatch list stands, checked against the b3-compiled steady
paths (`base.ptx` -> 215, `combo` -> 203, `both` -> 208; cuBLAS steady = 181):

| class (steady path) | cuBLAS | shipped | FRAG_DB+BPAIR | stacked |
|---|---|---|---|---|
| HMMA | 128 x `1688` | 64 x `16816` | 64 | 64 |
| LDSM | 16 (x4/x4) | 24 (16 x2.t + 8 x4) | 16 (8 x4.t + 8 x4) | 16 |
| global load | 8 `LDG...CONSTANT` | 8 `LDGSTS.E.BYPASS.128` | 8 | 8 |
| store to smem | 8 `STS.128` | (in `LDGSTS`) | (in `LDGSTS`) | (in `LDGSTS`) |
| dependency wait | **0** | 1 `DEPBAR.LE` + 1 `LDGDEPBAR` | 1 + 1 | 1 + 1 |
| barriers | 1 (`DEFER_BLOCKING`) | 1 (`DEFER_BLOCKING`) | 2 | 2 |
| int/addr | 18 (7 `IADD3` + 6 `IADD3.X` + 2 `LOP3` + 2 `R2P` + 1 `ULOP3`) | 104 | 96 | 101 |
| registers | 234 | 201 | 228 | 230 |

Five points raised against the "matches cuBLAS" framing, each now resolved:

1. **HMMA count is half.** True and by construction: 64 `m16n8k16` = 128
   `m16n8k8` in MACs, and `hmma_shape.cu` measured identical throughput for the
   two shapes (105.7 vs 105.6 TF/s). It is a mismatch of instruction *shape*,
   not of work, and the shape is not expensive by itself.
2. **Global load lacks `.CONSTANT`.** True, and `cp.async` has no `.CONSTANT`
   form. The only arm that emits `LDG.E.128.CONSTANT` is `LDG_STAGE`, and it is
   13.3 % slower. What *was* untested was the other qualifier cuBLAS's load
   carries, `.LTC128B` (128-byte L2 prefetch hint): `cp.async.cg` accepts
   `.L2::128B`, and it was added as `-DL2HINT=128` and measured.
3. **A wait for the load should not exist.** True: cuBLAS has **zero**
   `DEPBAR`/`LDGDEPBAR` in the whole kernel, because its `LDG`->register is
   ordered by the register scoreboard and the single `BAR.SYNC` publishes the
   `STS.128`. Our `cp.async` ring pays `DEPBAR.LE` + `LDGDEPBAR` per tile
   because the copy is asynchronous in a separate queue. That is the price of
   owning the overlap via a stage ring; `LDG_STAGE` removes both and is 13.3 %
   slower.
4. **Store to smem differs.** True: cuBLAS is `LDG` + `STS.128`; ours folds the
   copy into `LDGSTS` (no `STS` in the steady path). The shipped steady path also
   carries 6 phantom predicated-off `@!PT LDS RZ, [RZ]` that cuBLAS does not.
5. **One extra barrier, without defer.** The "without defer" half is the 12.0
   artefact above and is withdrawn; the *count* is an extra barrier only in the
   two `FRAG_DB` arms (1 -> 2), and those arms are the ones that measured
   +2.4 %. The shipped kernel has the same single `DEFER_BLOCKING` barrier.

**The L2 prefetch hint, measured null.** `-DL2HINT=128` changes the cp.async to
`LDGSTS.E.BYPASS.LTC128B.128` (confirmed in SASS), and `-DL2HINT=256` to
`LDGSTS.E.BYPASS.LTC256B.128`. On b3:

```
L2HINT=128, 4096^3 (B fits L2)  7 rds x 15   B/A median 0.9972  (+0.3 %)
L2HINT=256, 4096^3              7 rds x 15   B/A median 1.0016  (-0.2 %)
L2HINT=128, 8192^3 (B > L2)     5 rds x  8   B/A median 0.9998  ( 0.0 %)
```

A same-session A/A control (base vs base, 7 rds x 15) reads **0.9973** -- the
same as the L2HINT=128 reading, so that arm is a null. The hint is free and does nothing on
this card. `L2HINT=0` keeps the PTX identical to the same-source build made
before the `L2HINT` patch -- the `base.ptx` all the timings use (`cmp`-verified)
-- and the f16 entry's SASS is instruction-identical to HEAD's default build
(1056 instructions). So `.CONSTANT` and the wait form remain the two irreducible
differences of the cp.async path, and the measured cost of the only alternative
(`LDG_STAGE`) is +13.3 %.

### The wait form unified: LDG_STAGE+BPAIR is the first arm that wins AND matches the sync form

The instruction-class comparison above left two irreducible load-path
differences for the cp.async ring: no `.CONSTANT`, and a `DEPBAR.LE` +
`LDGDEPBAR` wait. The alternative that removes both is `LDG_STAGE`, and it was
measured at -13.3 %. Reading *its* b3-compiled SASS showed the -13.3 % was
attributable to three defects in the arm, not to the wait form:

1. **It still had 24 LDSM.** `LDG_STAGE` was never combined with `BPAIR`, so the
   arm ran 16 x2.trans + 8 x4 like the shipped kernel -- comparing a 24-LDSM
   loader against a 24-LDSM loader and blaming the load path.
2. **The cp.async prologue still ran.** The `for (s < STAGES-1) issue(s);
   cpa_commit()` prologue sat under the same `#else` as the loop, so under
   `LDG_STAGE` it left 8 `LDGSTS` + a `LDGDEPBAR` group nothing ever waited on,
   once per CTA. Guarded with `#elif !LDG_STAGE` (worth ~0 %; outside the loop).
3. **Two stages of LDG ring were compared with three stages of cp.async ring.**

The steady path under `-DSTAGES=2 -DLDG_STAGE=1 -DBPAIR=1` is **146 instructions**
-- shorter than cuBLAS's 181, 69 fewer than shipped -- and its b3 13.2 SASS has
exactly the cuBLAS load/sync shape:

| steady path | cuBLAS | shipped | LDG_STAGE+BPAIR | + EPI_SPLIT=4 |
|---|---|---|---|---|
| loop instructions | 181 | 215 | **146** | 148 |
| HMMA (16816) | 128 x 1688 | 64 | 64 | 64 |
| LDSM | 16 (x4,x4) | 24 | **16 (8 x4.t + 8 x4)** | 16 |
| dependency wait | **0** | 2 | **0** | 0 |
| global load | 8 LDG.LTC128B.CONSTANT | 8 LDGSTS | **8 LDG.E.128.CONSTANT** | 8 |
| store to smem | 8 STS.128 | (in LDGSTS) | **8 STS.128** | 8 |
| barriers | 1 `DEFER_BLOCKING` | 1 | **1 `DEFER_BLOCKING`** | 1 |
| registers / CTA/SM | 234 | 201 / 2 | 236 / 2 | 237 / 2 |
| LDSM->HMMA p50 (cyc) | 46.0 | 24.0 | **30.5** | 30.5 |

Measured on b3, interleaved one process, 4096^3, both arms 2 CTA/SM, rel
3.456e-04 (identical to shipped):

```
LDG_STAGE+BPAIR vs shipped             B/A 0.9821  (+1.8 %, 7 rds x 15)
LDG_STAGE alone vs LDG_STAGE+BPAIR      B/A 0.8732  (+12.7 %, 5 rds x 15)
LDG_STAGE+BPAIR+EPI_SPLIT=4 vs shipped  B/A 0.9591  (+4.1 %, 15 rds x 15)
LDG_STAGE+BPAIR+EPI_SPLIT=4 vs
  FRAG_DB+BPAIR+EPI_SPLIT=4             B/A 0.9978  (tie, 7 rds x 15)
```

`-DLDG_L2HINT=128` (the `ld.global.nc.L2::128B` form, giving the exact
`LDG.E.LTC128B.128.CONSTANT` cuBLAS has) measured 1.0003 vs no hint -- null,
same as the cp.async hint.

So the answer to "unify the wait form" is **yes, and it is not slower**: the
DEPBAR form is not the cost. What remains after the unification is the last
~4 % vs the earlier best (tie) and the ~20 % vs cuBLAS: 146 instructions is
shorter than cuBLAS's 181 yet the loop is slower. Two residual claims were
tested directly, and both come back negative -- see the next section.

### ADDR_BYTE: the address form aligns, and it does not pay

The claim was that the loop still pays for per-iteration address arithmetic
(10 LEA + 7 IMAD.WIDE vs cuBLAS's 13 IADD3 + 2 LOP3). That is a ptxas codegen
question and it is solvable. The kernel keeps each thread's fragment base in
halfword units, so the uniform stage offset has to be added with `LEA R,
Rbase, UR, 0x1` per fragment per lap. Precomputing each thread's ldmatrix byte
address at setup (shared base + row + swizzle, `-DADDR_BYTE=1`) and adding only
the uniform stage offset in the loop makes ptxas emit **exactly cuBLAS's form**:

| steady path | cuBLAS | ldgbp4 | ldgbp4 + ADDR_BYTE |
|---|---|---|---|
| loop instructions | 181 | 148 | **132** |
| HMMA (.1688 x128 / .16816 x64) | 128 | 64 | 64 |
| LDSM with `[R+UR+imm]` | 16/16 | 0/16 | **16/16** |
| LEA + IMAD(.WIDE/SHL) | 0 + 17 (IADD3) | 11 + 12 | **2 + 9** |
| registers (b3 ptxas 13.2) | 234 | 237 | 240 |
| CTA/SM, spills | 2, 0 | 2, 0 | 2, 0 |

Measured on b3, interleaved one process, 4096^3, rel 3.456e-04 (same as
shipped):

```
LDG_STAGE+BPAIR+EPI_SPLIT=4 + ADDR_BYTE vs without   B/A 1.1217  (-12.2 %, 5 rds x 15)
shipped cp.async + ADDR_BYTE vs shipped              B/A 0.9992  (+0.1 %, 5 rds x 15)
   (8 of 24 LDSM become [R+UR], loop 215 -> 195)
```

So the address arithmetic **can** be aligned and doing so is 12 % slower on the
best arm. The SASS shows why: the aligned form puts 12 of the 16 LDSM in one
block at the top of the loop (positions 3..16, last LDSM at 42), where ldgbp4
spreads them 9..60. Same head batch, worse spread. Address arithmetic is not
what this kernel pays for; the previous sentence ("10 LEA + 7 IMAD.WIDE vs 13
IADD3 + 2 LOP3") is a real difference but not a cost.

### The LDSM-distance claim, re-measured in HMMA work

The "LDSM->HMMA p50 30.5 vs 46.0" comparison counted instructions, and the two
loops have different HMMA density: cuBLAS's 128 `HMMA.1688` per 181 instructions
against our 64 `HMMA.16816` per 146 -- the same MACs per lap, half the
instructions. Weighting each LDSM by the HMMA MACs issued between it and its
first consumer (in m16n8k8-equivalent units):

| loop | LDSM | unit distance min / p25 / p50 / max |
|---|---|---|
| cuBLAS | 16 | 30 / 32 / **32** / 45 |
| shipped (cp.async) | 24 | 2 / 18 / 27 / 72 |
| FRAG_DB+BPAIR (combo) | 16 | 2 / 14 / 58 / 114 |
| LDG_STAGE+BPAIR (ldgbp4) | 16 | 2 / 14 / 43 / 76 |

cuBLAS's distance is *narrow*: every one of its 16 LDSM sits 30-45 units from
its consumer. Ours is bimodal: the batch at the head of the loop is consumed
after 1-9 units, the rest after 34-76. So the median gap as originally stated
was an artefact of the unit; the real difference is the head-of-loop batch,
which `FRAG_DB` already moves (p50 27 -> 58 in work units) for the +1-2 % it
measured.

### MMA_K8: the HMMA shape does line up, and it pays on the LDG_STAGE arm

The one remaining instruction-class mismatch after the load path was unified
was HMMA shape: cuBLAS issues 128 `HMMA.1688.F32` per lap, we issue 64
`HMMA.16816.F32`. `-DMMA_K8=1` splits each m16n8k16 into two m16n8k8 using the
k8 halves of the fragments the existing ldmatrix calls already deliver (`a0,a1`
+ `b0` for k0-7, `a2,a3` + `b1` for k8-15), so no LDSM or shared tile changes.

On `LDG_STAGE+BPAIR+EPI_SPLIT=4` the non-HMMA instruction mix is **identical**
(84 instructions: LDSM 16, LDG 8, STS 8, BAR 1, ADDR 29, UINT 10, PRED 7,
BRA 5); only the HMMA count doubles to 128, which makes the steady path
`212` and the classes match cuBLAS's row for row:

| steady path (b3 ptxas 13.2) | cuBLAS | ldgbp4 (k16) | ldgbp4 + MMA_K8 |
|---|---|---|---|
| loop instructions | 181 | 148 | 212 |
| HMMA | 128 x `1688` | 64 x `16816` | **128 x `1688`** |
| LDSM / LDG / STS / BAR / waits | 16/8/8/1/0 | 16/8/8/1/0 | **16/8/8/1/0** |
| registers / CTA/SM / spills | 234 / 2 / 0 | 237 / 2 / 0 | 244 / 2 / 0 |
| LDSM->HMMA p50 (k8 units) | 32 | 43 | **32** |

Measured on b3, interleaved one process, 4096^3, rel 3.456e-04 (all four
quadrants identical to the k16 arm):

```
k8 (LDG_STAGE+BPAIR+EPI_SPLIT=4) vs ldgbp4  B/A 0.9760  (+2.4 %,  5 rds x 15)
                                            B/A 0.9732  (+2.7 %, 15 rds x 15)
k8 vs both (FRAG_DB+BPAIR+EPI_SPLIT=4)      B/A 0.9755  (+2.5 %,  7 rds x 15)
                                            B/A 0.9696  (+3.0 %, 15 rds x 15)
k8 vs shipped base                          B/A 0.9378  (+6.2 %,  7 rds x 15)
                                            B/A 0.9375  (+6.2 %, 15 rds x 15)
k8_combo vs both (cp.async FRAG_DB)         B/A 0.9958  (+0.4 %)
k8_base vs base (cp.async shipped shape)    B/A 1.0834  (-8.3 %,  7 rds x 15)
k8 + ADDR_BYTE vs k8                        B/A 1.2181  (-21.8 %, 5 rds x 15)
```

So the HMMA shape was the one item on the mismatch list that was *both* a real
difference and worth something: +6.2 % over the shipped kernel (+3.0 % over the
previous best), with the load/sync classes unchanged and the class counts now
matching cuBLAS except for the 15 control-flow instructions. It only pays on
the LDG_STAGE schedule: on the cp.async ring it loses 8.3 %, on FRAG_DB it is
neutral, and stacking ADDR_BYTE on top loses 21.8 % (the same schedule collapse
as before). The remaining distance distribution is still bimodal (1-12 head
batch, 52-70 tail vs cuBLAS's 30-45). Non-HMMA is 84 instructions against
cuBLAS's 53 (+31): ADDR 29 vs 15, UINT 10 vs 1, PRED 7 vs 3, BRA 5 vs 1 -- the
loop-guard branches and the 64-bit pointer step (`7 IMAD.WIDE` vs cuBLAS's
`7 IADD3 + 6 IADD3.X`).

### ROTATE: the loop rotation toward cuBLAS's cross-BAR schedule loses

The one structural difference left after MMA_K8 was the schedule order: k8's
steady path is three contiguous blocks, compute (16 LDSM at pos 9-57, then 107
consecutive HMMA) -> STS block -> BAR -> LDG block, while cuBLAS's 181-instruction
loop has HMMA on both sides of the BAR and interleaves STS, LDG and LDSM into
the HMMA stream (longest HMMA-free gap 1). `-DROTATE=1` (with LDG_STAGE, the
two-k16 loop only) rotates the iteration so the staging sits between the two
k16 halves: load k16=0, mma k16=0 while loading k16=1, sts/BAR/ldg, load next
tile's k16=0, mma k16=1. The last two tiles are peeled so the main loop carries
no `n+1 < KTP` / `n+2 < KTP` guards.

Measured on b3, interleaved one process, 4096^3, rel 3.456e-04 (same values),
0 spill, 2 CTA/SM:

| build | regs (b3 ptxas 13.2) | steady path | vs baseline |
|---|---|---|---|
| `rot_k8` vs k8 | 254 | 223 | B/A **1.0858** (-8.6 %, 7 rds) |
| `rot_k16` vs ldgbp4 | 255 | 163 | B/A **1.0072** (-0.7 %, 7 rds) |
| `rot_k8` + ADDR_BYTE vs `rot_k8` | 254 | 239 | tie (0.9993, 5 rds) |

(The first, unpeeled draft with the guards inside the loop was 21.3 % slower;
peeling recovered most of it and removed the branch/loop-counter overhead, but
the result is still negative.)

Why, from the b3 SASS: ptxas hoists `mma_k(0)` above the BAR (it touches no
shared memory), so the BAR ends up after the first half of the HMMA anyway, and
the only LDSM near the BAR is the post-BAR `load_k(0)`. Worse, the rotation
makes the per-lane swizzle/address chain rematerialise inside the loop for each
`load_k` call (ADDR 57 vs k8's 29; loop 223 vs 212), so the extra instructions
outweigh the overlap. The "interleaved" shape that does appear in the SASS is
STS/LDG before the first H64 and LDSM interleaved into the second H64, not
cuBLAS's HMMA-both-sides-of-BAR structure. The flag stays in the source as a
documented dead end.

### PEEL: hoisting the tail out of the loop reaches cuBLAS's interleaved shape and costs 25 %

If the ROTATE result was complicated by the guards it peeled anyway, the direct
experiment is to keep the unrotated staging order and simply remove the
`n+1 < KTP` / `n+2 < KTP` guards from the loop body: `-DPEEL=1` runs an
unconditional `for (n = 0; n + 2 < KTP; n++) { compute(n&1); sts(n+1); BAR;
ldg(); }` and peels the penultimate tile and the last tile.

Measured on b3, interleaved one process, 4096^3, rel 3.456e-04 (same values),
0 spill, 2 CTA/SM (254 regs):

| build | steady path | vs baseline |
|---|---|---|
| `peel_k8` vs k8 | 206 (ADDR 40, PRED 3, BRA 2) | B/A **1.2487** (-24.9 %, 7 rds) |
| `peel_k8` vs k8 (re-run) | 206 | B/A **1.2428** (-24.3 %, 7 rds) |
| `peel_k16` vs ldgbp4 | 163 | B/A **1.1915** (-19.2 %, 7 rds) |

(The reverse-order run confirmed it: B/A 0.8052 with the arms swapped.)

This is the most instructive negative result in the set, because it *does*
produce the shape cuBLAS has -- STS (pos 40-71) interleaved with LDG (56-66),
HMMA starting at 52 and continuing to 202, the BAR at 203 instead of after the
compute block -- and it is 25 % slower. The SASS says why: ptxas clusters all
16 LDSM at the loop top (14-39) instead of spreading them, and the LDG it now
issues early sits ~a full loop from its STS consumer (170-196 positions), so the
staging is scheduled into HMMA but not usefully overlapped. The stall-count sum
of the steady path drops (733 -> 657) while the runtime drops 25 %: the order
of the waits and scoreboard edges, not the instruction geometry, is what costs.

### STS_BYTE: XOR-toggling the STS base is a tie (and -1.7 % on k16)

The last address-formation difference in the steady path was the STS block's
9-instruction generic-to-shared + `(n & 1)` chain. `-DSTS_BYTE=1` hoists the
two STS bases to byte addresses and toggles them with one XOR per buffer (the
same `LOP3` idea as cuBLAS's two `LOP3.LUT R, R, 0x4000`), leaving the LDSM
addresses in the `compute()` form on purpose.

Measured on b3, interleaved one process, 7 rds x 15, 4096^3, rel 3.456e-04,
0 spill, 2 CTA/SM:

| build | regs | steady path | vs baseline |
|---|---|---|---|
| `sb_k8` vs k8 | 246 | 210 | B/A **0.9986** (tie) |
| `sb_k16` vs ldgbp4 | 239 | 146 | B/A **1.0165** (-1.7 %) |

The STS block does get shorter (two `LOP3` toggles at 180-181, single base
adds), but the toggled bases stay live in registers and ptxas adds
`UIADD3`/`ULDC`/`UISETP`/`PLOP3`/`IMAD.MOV` around the STS block, so total
ADDR rises 29 -> 37. Another null.

### UNROLL2 and PREFETCH_BOTH on k8: two more nulls

Two remaining knobs from the cp.async era were re-checked on the winning k8 arm:

| build | regs | result |
|---|---|---|
| `u2_k8` (`-DUNROLL2=1`: K loop unrolled by 2, buffer index compile-time) | 255, 68 B spill | B/A **1.2724** (-27.2 %, 5 rds) |
| `pb_k8` (`-DPREFETCH_BOTH=1`, unmodified helper) | -- | B/A **1.1938** (-19.4 %, 5 rds) |
| `pb2_k8` (PREFETCH_BOTH with the BPAIR branch added) | 216 | SASS identical to k8, tie (1.0002, 5 rds) |

UNROLL2's loop is 470 instructions (256 HMMA, 2 BAR, 24 LDG) and spills; the
folded stage-offset chain is not worth a doubled live set at 2 CTA/SM.
PREFETCH_BOTH on k8 only lost because its `#if PREFETCH_BOTH` branch had no
`BPAIR` case and silently fell back to 16 x2.trans + 8 x4 (24 LDSM; loop 293,
LDSM 24, LDG 12); adding the BPAIR branch makes ptxas emit the k8 SASS
instruction-for-instruction, i.e. a tie -- the same result PREFETCH_BOTH had on
the cp.async ring.

### Epilogue, occupancy and ablations, re-measured on k8

On the k8 arm a few previously-null items were re-checked:

| arm vs k8 | result |
|---|---|
| `EPI_SKIP=1` (C store elided) | +2.0 % (5 rds), **+1.1 %** (7 rds) |
| `EPI_SPLIT=2` | 0.2-0.4 % slower (7 rds) |
| `EPI_SPLIT=8` | -24.6 % (5 rds) -- scratch too small, occupancy/regs |
| `MINBLK=1` | tie (1.0012, 5 rds) |

The epilogue is now worth a measurable ~1-2 % on k8 (it was 0.1 % on the
cp.async combo). `EPI_SPLIT=4` is still the best split; 8 collapses, 2 is a tie.

The memory-only ablations on k8 (4096^3, one process, `JIT_PAIR_ALLOW_BAD=1`,
`kcmp` arms in `tmp/ablk8/`):

| arm | 15 rds B/A vs k8 | 7 rds | loop (steady) |
|---|---|---|---|
| `noload` (`__ldg` returns 0) | **0.8873** (+11.3 %) | 0.9625 | 170 (no LDG, STS 8, LDSM 16) |
| `noldsm` (ldmatrix returns 0) | 0.9669 (+3.3 %) | 0.9283 | 194 (no LDSM) |
| `noload_noldsm` (mma + STS only) | **0.8859** (+11.4 %) | 0.9540 | 150 (STS 8, no LDG/LDSM) |
| `ldgvol` (volatile asm load) | 1.0013 (tie) | | same 237-union SASS as base |

The additive picture breaks again on k8: `noload` and `noldsm` are each worth
4-11 %, `noload_noldsm` is worth only 11.4 % -- less than the sum, and the
`noldsm` result is noisy (7 rds said 7.2 %, 15 rds said 3.3 %). The A/A control
k8 vs k8 reads 0.9998 over 15 rds. The clean reading: on k8 the staging and the
smem read are both smaller costs than on the shipped kernel (shipped: noload
+15.7 %, noldsm +9.7 %), and most of the remaining gap to the 106 TF/s HMMA
floor sits in how the two overlap with each other and with the barrier.

### TAIL_OUT: hoisting the M-remainder branch out of the loop, +0.5-0.7 %

The last per-lap control-flow difference in k8's steady path was two `if (tail)`
branches (the M-remainder test inside `ldg_regs`, executed every lap). They
compile to a per-lap `PLOP3` with a 13-cycle fixed stall plus two branches over
the tail block, even when M % BM == 0. `-DTAIL_OUT=1` emits the K loop twice
(aligned / tail) via a compile-time bool tag and selects once per CTA.

| build | regs | steady path | stall sum | vs k8 |
|---|---|---|---|---|
| `to_k8` vs k8 | 244 | 210 (BRA 3 vs 5, PLOP3 3 vs 4) | 690 vs 733 | B/A **0.9931** (+0.7 %, 7 rds) |
| (15-round confirm) | | | | B/A **0.9946** (+0.5 %, 15 rds) |

Correctness rel 3.456e-04, quadrants identical, 2 CTA/SM. Small, consistent
across two runs, and the only strictly-positive control-flow change measured on
k8. The tail loop keeps the old 227-instruction shape.

### Where the k8 arm stands in-process

Interleaved in one process against cuBLAS (`JIT_PAIR_CUBLAS=1`, 15 rds x 15,
4096^3): cuBLAS 74.3 TF/s median vs k8 72.3, B/A median 0.9758 -- cuBLAS is
2.4 % faster in the same process. Standalone, k8's best round reads 81.0-81.3
TF/s and cuBLAS 96-100, so the in-process interleaving compresses the absolute
gap but preserves the ratio direction. The instruction-class counts now match
cuBLAS row for row (128 HMMA, 16 LDSM, 8 LDG, 8 STS, 1 BAR); the remaining
distance is in schedule, not inventory.

### Production merge: k8 + TAIL_OUT is now the default build

The k8 arm with TAIL_OUT was flipped into the kernel's defaults on 2026-12-17
(no `-D` flags in the CMake build). Default flags now:
`BM=128 BN=128 BK=32 WM=2 WN=2 WTM=64 WTN=64 STAGES=2 MINBLK=2 BPAIR=1
LDG_STAGE=1 EPI_SPLIT=4 MMA_K8=1 TAIL_OUT=1` (all other knobs 0).

Body isolation needed for the flip:

* `s8x8` used the shared `STAGES` macro, which became 2. It now has its own
  `S8STAGES=3` (preserving its old codegen; host `kSmemBytesS8x8 = 24576`).
* `mma_f16`/`mma_bf16` are split into the `MMA_K8` (m16n8k8) path and
  unconditionally emitted `mma_f16_k16`/`mma_bf16_k16`; `mma_e<E>` (the
  byte/nibble bodies on the cp.async ring, where `MMA_K8` measured -8.3 %)
  calls the k16 forms regardless.

Host assumptions updated for `STAGES=2`:

* `core/CudaBridge.cpp` `kSmemBytes` 49152 -> 32768; the libcuda fallback now
  accepts only `stages == 2` and launches `smem = kSmemBytes`.
* `core/CudaBridge.hpp` fallback doc, `ops/Matmul.hpp` (`/*stages=*/2`),
  `tools/probes/cuda_launch/dtype_probe.cpp` and `jit_ws.cu` prod SMEM.

Verification:

* `nvcc -ptx -arch=sm_89` default PTX: the five k8 entries are byte-identical
  to the measured `to_k8.ptx`; the other 15 entries are identical to an
  old-codegen build with only `EPI_SPLIT=4`.
* Local `cmake --build build --target vkop` regenerates `build/gemm_f16_swz.ptx`
  identical to that PTX.
* b3 probes rebuilt against the new default: `m_tail_probe_new` all OK (7 M
  values incl. tails x fp16 [K][N], fp16 [N][K], bf16, int8 weight, int4 weight,
  int8xint8), `bf16_act_probe_new` all OK (6 quantized arms at 128/130 rows),
  `s8x8_probe_new` all OK.
* b3 perf (shared, busy: absolute 42-45 TF/s): `k8 vs prod` 0.9971 (prod
  +0.3 %), `prod vs to_k8` 0.9872 / 1.0018 -- identical within noise, as
  expected from identical PTX.

### Scheduling-overlap experiments on the production arm: five negatives

All measured interleaved on b3 4096^3, 7-15 rounds x 15 iters, against the
production default (`m_base.ptx`, identical to `to_k8`).

| flag | idea | loop / regs | B/A median | verdict |
|---|---|---|---|---|
| `STS_UNCOND` | drop the per-lap `if (n+1<KTP)` branch; unconditional STS + BAR | 201 instr, 1 BRA, 0 PLOP3, 255 regs | 1.2303 (15 rds, quiet) | -23.0 % |
| `LDG_PREBAR` | issue next-tile LDGs before `__syncthreads` | 202 instr, 3 BRA, 0 PLOP3, 252 regs | 1.1822 (15 rds, quiet) | -18.2 % |
| `STS_UNCOND` + `LDG_PREBAR` | both | | 1.1738 (7 rds, busy) | -17.4 % |
| `PIPE_FRAG` | cuBLAS loop shape: LDSM for next tile after BAR, loop top pure HMMA | 255 instr, 246 regs | 1.3583 (15 rds, quiet) | -35.8 % |
| `PTR_ARRAY` | per-vector 64-bit pointers, IADD3/IADD3.X advance | 205 instr, 254 regs | 0.9923 / 0.9893 (B as pa); 1.0107 / 1.0117 (pa as A), 15 rds idle | **+0.8-1.1 %** |
| `LDG_L2HINT=128` | cuBLAS's `LDC128B` L2 prefetch hint | unchanged shape | 0.9993 (15 rds, idle) | tie |

Two idle-GPU re-runs (load 0 %, SM 1500 MHz, median A 1.8-1.9 ms / 73-77
TF/s) reproduce everything: negative arms sharpened (su -23.0/-23.9 %, pb
-18.2/-19.1 %, pf -35.8/-33.2 %), `PTR_ARRAY` consistent **+0.8-1.1 %** in six
interleaved runs across both argument orders, `LDG_L2HINT` a true tie, and
`k8` vs the production default +0.6-0.8 % in both orders. Correctness of the
`PTR_ARRAY=1` build on b3: `m_tail_probe_pa` (7 M values x 9 formats incl.
tails), `bf16_act_probe_pa` (6 quantized arms, 130-row tail), `s8x8_probe_pa`
all `ALL OK` (0 bad).

SASS comparison against cuBLAS's `ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_nn`
loop (185 instr) after `PTR_ARRAY` (steady aligned loop 210 -> 205 instr; the
other 128-HMMA loop shown below is the tail path):

| | cuBLAS | production k8+TAIL_OUT | + `PTR_ARRAY` |
|---|---|---|---|
| loop instructions | 185 | 210 | 205 |
| non-HMMA (ADDR/LEA/OTHER) | 21 | 46 (ADDR 35, LEA 11) | 41 (ADDR 34, LEA 7) |
| blocks | LDSM interleaved with HMMA from pos 1; STS@83-97 interleaved with HMMA (one per HMMA); BAR@103; LDG@108-156 (also interleaved) | LDSM@10-24 + HMMA@25-166 (one block); BRA@167; STS@177-186; BAR@187; BRA@188; LDG@190-204; BRA@209 | LDSM@8-19 + HMMA@20-160; BRA@161; STS@171-179; BAR@180; BRA@181; LDG@182-197; BRA@204 |
| LDG address form | IADD3/IADD3.X on per-vector pointers | 6 IMAD.WIDE in a chain | IADD3/IADD3.X + 4 IMAD.WIDE (B's N*BK step, imm), LDG block 190-204 -> 182-197 |
| LDSM->next HMMA gap | 1 (pipelined) | 1-10, median 3 | 1-10, median 3 |

So `PTR_ARRAY` narrows the address-form gap (LEA 11 -> 7, 5 fewer instrs,
LDG block 4 instrs shorter) but the essential difference remains: cuBLAS
interleaves STS/LDG/LDSM into the HMMA stream with single-instruction gaps,
while every source-level restructure tried here (ROTATE, PEEL, STS_UNCOND,
LDG_PREBAR, PIPE_FRAG) either gets re-serialised by ptxas or loses 14-36 %.

Why the negative ones fail (SASS): removing the 3-branch shape makes ptxas
predicate the staging region (`@!P0` STS/LDG interleaved into the HMMA block)
and rematerialise per-lane shared addresses (`IMAD` instead of `LEA R,R,UR7`);
the schedule collapse, not the instruction count, is the cost (same failure
mode as ADDR_BYTE). `PIPE_FRAG` gets the right loop shape but computing the 16
LDSM addresses after the barrier costs ~50 instructions in the loop and puts
the `@P0 BRA` guard into the HMMA block. `PTR_ARRAY` does reach cuBLAS's
address form (210 -> 205 instructions, 6 IMAD.WIDE -> IADD3/IADD3.X) and
measures flat: the scalar address chain is not on the critical path once the
loop is barrier/branch bound. All flags stay default 0 with the measurements
recorded beside them.


### The 20 % gap was a clock artifact: same-data comparison puts k8 within 0.5-1.5 % of cuBLAS

Correction (2026-12-17). Every "cuBLAS 96-100 TF/s vs this kernel 78-81 TF/s"
comparison in this document was taken on **different input data**: the cuBLAS
baselines (`cublas_baseline.cu`, `lt2.cu`) fill A/B with zeros or ones, while
`jit_pair` uses random fp16. On this Ada the SM clock depends on the data:
zero/one operands keep the power low enough to run 2310 MHz, random operands
draw the full 127 W and settle at ~1980 MHz (230 MHz = 11.6 % lower clock; both
measured with `nvidia-smi` sampling during a sustained run). cuBLAS on random
data standalone reads **71.5 TF/s (1.923 ms)** -- not 96.6 -- and our kernel on
zero data reads 97.6 TF/s. The fair test is both kernels on the SAME data in
one process, alternating:

`pair_data.cu` (in session scratch; same buffers, same stream, cuBLAS and the
PTX loaded from disk, 5 interleaved rounds, 50-60 iters each, 4096^3):

| data | arm | ms | TF/s | ratio (prod/cuBLAS) |
|---|---|---|---|---|
| zero | cuBLAS | 1.381-1.403 | 98.0-99.5 | -- |
| zero | production k8+TAIL_OUT | 1.402-1.417 | 97.0-97.6 | **1.009-1.014** (6 runs) |
| zero | + `PTR_ARRAY` | 1.400-1.405 | 97.8-98.1 | **1.002-1.006** |
| random | cuBLAS | 1.881-1.943 | 70.7-73.1 | -- |
| random | production k8+TAIL_OUT | 1.915-1.939 | 70.9-71.8 | **1.003-1.009** (6 runs, median 1.005; two earlier runs 1.015/1.021) |
| random | + `PTR_ARRAY` | 1.915-1.923 | 71.5-71.8 | **0.989-0.997** (6 runs, median 0.993) |

So the actual distance to cuBLAS on 4096^3 is **~0.5-1 %**, not ~20 %: the
kernel-class match (128 HMMA.1688, 16 LDSM, 8 LDG, 8 STS, 1 BAR) predicted
this, and the schedule difference (cuBLAS interleaving STS/LDG/LDSM into the
HMMA stream vs the three-block loop here) is worth only about that much.
`PTR_ARRAY` closes the remaining percent: on random data it beats cuBLAS in
6/6 runs (median 0.7 % faster) and is within 0.5 % on zero data. The
`jit_pair_l2 JIT_PAIR_CUBLAS=1` mode agrees in direction (cuBLAS faster by
0.7-1.4 % vs prod, ratio 0.986-0.993 with prod as A). The 106 TF/s
`hmma_shape` pure-MMA ceiling is unaffected: it is an instruction issue
figure, not a clock-conditioned kernel rate.

### Thin-M shapes: the real remaining gaps are 128-512 rows, and cuBLAS's own trick is 256x128

The same-data `pair_data` comparison across shapes (random operands, l2swiz=16
as production sets, one process alternating with cuBLAS):

| M x N x K | cuBLAS | production k8+TAIL_OUT | prod/cuBLAS | cuBLAS kernel |
|---|---|---|---|---|
| 4096^3 | 73.1 TF/s | 70.7 | 1.03 | 128x128x32x1 s1688 (same as ours) |
| 8192^3 | 69.0 | 67.5 | 1.02 | 128x128x32x1 s1688 |
| 2048x4096x4096 | 80.0 | 73.4 | 1.09 | -- |
| 1024x4096x4096 | 77.9 | 74.7 | 1.04 | -- |
| 768x4096x4096 | 79.4 | 80.1 | **0.99** | 128x128x32x1 s1688 |
| 640x4096x4096 | 78.0 | 74.1 | 1.05 | 128x128x32x1 s1688 |
| 512x4096x4096 | 78.4 | 57.1 | **1.37** | 128x128x32x1 s1688, **grid z=3** |
| 256x4096x4096 | 75.0 | 60.5 | **1.24** | -- |
| 128x4096x4096 | 73.6 | 43.0 (ks1) | **1.71** | 256x128x32x3 s16816 |
| 384x4096x4096 | 91.5 | 87.4 | 1.05 | 256x128x32x3 s16816 |

Two distinct causes:

* **512 rows**: cuBLAS runs the SAME 128x128 kernel at grid z=3 (split-K=3,
  384 CTAs), ours runs ks=1 because `blocks1 = 128 >= blocks_floor(96)`. 128
  CTAs on 48 SMs is 96 + 32: the second wave only fills a third of the machine.
  A quick `ks_probe` (kernel + reduce, random data, same process) on this
  shape: ks1 0.292 ms, ks2 0.304, ks3 0.331, ks4 0.402 -- **split-K loses** for
  our two-kernel form (the fp32 partials write + separate reduce cost more than
  the tail wave), even though cuBLAS's fused-in-kernel split-K wins at 0.214 ms.
  So this gap is not fixable by turning on `ks`; it needs the split reduction
  folded into the epilogue (or a different tile shape).
* **128-384 rows**: cuBLAS switches to `256x128` tile with 256 threads and
  3 stages (`s16816` family). Our kernel is fixed at 128x128 / 4 warps, so at
  M=128 it has grid=(32,1,1) = 32 CTAs for 48 SMs; `ks=2/3` only recovers
  52-58 TF/s (measured: ks1 43.0, ks2 51.7, ks3 57.7; cuBLAS 73.6), and ks=4/8
  collapse. A 256-wide M tile (or 256x128 CTA) is the only thing that can
  reach it, which is a new kernel geometry rather than a default flip.

Everything above is shape-dependent routing, not a schedule problem: the
4096^3 / 768-row numbers are already 0.99-1.03x.

### Update (2026-12-17): fused single-launch split-K closes the thin-M gap

The two-bullet diagnosis above was right about the cause and wrong about the
fix: split-K did NOT need a new tile geometry, it needed the reduction folded
into the epilogue of the SAME 128x128 kernel. That is now shipped: the K axis
is cut into `ks` uneven slices (the first `(K/32)%ks` slices take one extra K
tile, so ks=3 divides 128 K tiles 43/43/42 like cuBLAS), splits of one output
tile serialize in the epilogue on a per-tile uint32 counter in `ws` (spin on
acquire load until z-1 released, read-add the previous split's fp16/bf16 tile
already in C, store back, release; last split resets the counter to 0), and
there is no reduce launch and no vkCmdPipelineBarrier between two CUDA
launches (the driver does not order those -- the old two-launch form was also
racy).

`gemm_f16_split_k` (`core/CudaBridge.hpp`) picks ks per shape with a wave-cost
model on 96 CTA slots (48 SM x 2 CTA): `(full + F(rem)) * (kt/ks + 5) + 4*(ks-1)`,
where F(rem) is 0 / 0.85 / 1.0 for an empty / half-filled / nearly-full partial
wave, `kt = K/32`, and splits need at least 16 K tiles (`kt >= 16*ks`). The
5 is the measured per-CTA fixed cost (epilogue + split-K wait/release); the
earlier a=2 model split the T=256 K=2048 shapes (2048^3, 4096x1024x2048) and
measured 6-9% slower than ks=1. Over the 72-shape b3 sweep the model averages
1.232x cuBLAS against ks=1's 1.743x (80-shape held-out set: 1.212x); regret
>5% remains on 4 tiny/high-N edge shapes (<=6.8%).

Measured on b3 (idle GPU, random operands, interleaved with cuBLAS in one
process, l2swiz=16), fused single-launch kernel / cuBLAS:

| M x N x K | picked ks | fused/cuBLAS | ks=1/cuBLAS |
|---|---|---|---|
| 128x4096x4096 | 3 | **1.10** | 1.80 |
| 256x4096x4096 | 3 | **1.05** | 1.33 |
| 384x4096x4096 | 1 | **1.08** | 1.08 |
| 512x4096x4096 | 3 | **1.04** | 1.43 |
| 640x4096x4096 | 3 | **1.11** | 1.20 |
| 768x4096x4096 | 1 | **1.00** | 1.00 |
| 1024x4096x4096 | 3 | **1.10** | 1.11 |
| 2048x4096x4096 | 2 | **1.06** | 1.09 |
| 4096x4096x4096 | 1 | **1.02** | 1.02 |
| 2048x2048x2048 | 1 | **1.09** | 1.09 |
| 512x16384x4096 | 2 | **1.08** | 1.11 |
| 128x4096x512 | 1 | 1.22 | 1.22 (short K) |
| 128x1024x4096 | 5 | ~1.65 | 4.10 |

So the thin-M rows that needed 256x128 (128-256 rows) and the 512-row z=3 case
are now within 8-9% of cuBLAS with the same 128x128 kernel; the remaining
>1.1x rows are small-K shapes (memory-bound, where split-K does not help) and
very tiny grids (T=1-4, where cuBLAS's launch overhead floor is ~0.011 ms vs
our ~0.039 ms). Correctness: 0 bad on 128..2048 rows and on M tails
(2050/129/672/1151 rows at ks 2/3/4/8).

## Reproducing the cuBLAS table

`lt2.cu` and `mma_peak.cu` are in the session scratch dir, not the tree;
`lt2.cu` is the one worth keeping if the ceiling is re-measured. Both need
`-lcublas -lcublasLt` and must check every launch status: an unchecked
`cublasLtMatmul` failure makes the event pair time nothing, which is how the
first version of this probe reported 68,174 TF/s.
