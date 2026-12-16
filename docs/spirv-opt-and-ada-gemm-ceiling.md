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
the smem reads interleave with mma -- not instruction count, which is why `-O`
does not close it, and not stage depth or CTA/SM, which are already at the
vertex of the trade (`docs/spirv-opt-and-ada-gemm-ceiling.md` section 2).

## Reproducing the cuBLAS table

`lt2.cu` and `mma_peak.cu` are in the session scratch dir, not the tree;
`lt2.cu` is the one worth keeping if the ceiling is re-measured. Both need
`-lcublas -lcublasLt` and must check every launch status: an unchecked
`cublasLtMatmul` failure makes the event pair time nothing, which is how the
first version of this probe reported 68,174 TF/s.
