# PPU tensor-core reference kernels

Reference implementations and a ceiling measurement for the PPU (gong,
PPU-ZW810E). These exist so a vkop GEMM number has something to be compared
against that was not produced by vkop.

Nothing here is derived from `shaders/buffer/matmul_coop16.comp`; the only
shared contract is the numerical one (fp16 inputs, fp32 accumulate, row-major
`[M,K] x [K,N]`).

## What each file answers

| file | question |
|---|---|
| `geom_kernels.cu` | How well does a hand-written staging recipe feed each accumulator geometry? Sweep `1x1`..`8x4` per subgroup, 256 threads in a 2x4 grid, double-buffered over K. |
| `gemm_pipe.cu` | What does the same kernel do when the staging loads are issued before the MMAs instead of behind a barrier? This is the loop order vkop already uses, so it is the fair baseline. |
| `gemm_ablate.cu` | Where does the reference GEMM's time go? Same kernel with one stage at a time removed (stage / gather / mma). |
| `mma_peak.cu` | What is one MMA chain's latency? wmma loop over resident fragments, nothing else. |
| `make_peak_ir.py` | What is the MMA's throughput ceiling? Same loop as hand-written IR over `llvm.ppu.mma` with N independent chains. |
| `run_ref.cpp` | Host driver: loads the objects, launches, times with CUDA events, checks against a CPU reference. |
| `build-ref-kernel.sh` | Device compile. Documents the two codegen defects it works around. |

## Measured (gong device 3, 2026-12-07)

fp16 inputs, fp32 accumulate. Peak is a pure `v.mma` loop with no staging, so
a real GEMM cannot reach it; the gap is feed cost.

| | TFLOPS |
|---|---|
| MMA ceiling, 1 chain (latency) | 110.6 |
| **MMA ceiling, 4 chains (throughput)** | **137.1** |
| reference GEMM 8x2, barrier-before-mma, 2048³ | 40.0 |
| reference GEMM 8x2, barrier-before-mma, 4096³ | 37.6 |

4096 blocks x 256 threads holds 137-139 TFLOPS; the ceiling is flat across
device 3/4/5/7, so it is the machine's and not a warm-up artifact.

## Pipelining the staging (gemm_pipe.cu)

`geom_kernels.cu` issues the next tile's global loads and then immediately
barriers, which puts their latency in front of the MMAs instead of under
them. Reordering to global->registers, then MMA, then registers->shared, one
barrier per K tile (the order `shaders/buffer/matmul_coop16.comp` already
uses) is worth 1.1-1.2x at 8x2 and **2.2x at 4x4**:

| shape | 8x2 barrier-first | 8x2 pipelined | 4x4 pipelined |
|---|---|---|---|
| 2048³ | 40.1 | 42.9 | 73.0 |
| 2048x4096x4096 | 37.4 | 43.8 | 80.1 |
| 2048x8192x4096 | 44.7 | 44.7 | 84.2 |
| 4096³ | 38.4 | 44.6 | 84.8 |
| 1024x8192x8192 | 43.4 | 43.4 | 86.2 |

All rows check `maxabs 0.0` against a CPU reference. 4x8 and 8x4 (32
accumulators) spill and fall to 11-17 TFLOPS, so 4x4 is the register limit.

**This does not transfer to vkop.** The same 4x4 geometry through
`shaders/buffer/matmul_coop16.comp` measures 38.3 TFLOPS against 45.1 for vkop's
8x2 (m2048, n=k4096, `bench_route`, interleaved). Both reproduce 8x2 at 45, so
the measurement agrees; the 4x4 code vkop's emitter generates does not. The
difference is prefetch depth: vkop's 8x2 reaches `s.wait vldcnt(8..9)` on the
staging loads, its 4x4 only `vldcnt(5)`, so the wider B tile's loads expose
latency the 16 MMAs cannot cover.

Ruled out along the way, all at m2048 n=k4096 on an idle device:
`VK_PPU_NO_NCOM=1` changes nothing (1.797 vs 1.798 ms), neither geometry spills
(201 virtual registers, no `s.savepc`), both have 36 `vmem.fence.blk`, both
launch 256 blocks, and their inner loops are the same size with the same
16 `v.mma` / 8 `ncom` / ~19 `s.wait vldcnt`. The staging fetch macros are
already fully unrolled for 8 words (`FETCH_B_BODY`), so the shallow window is
coming from llc's scheduling of those loads, not from the shader source.

Trying this again on 2026-12-07 produced a *wrong* 4x4 (3.4 ms, no `+`
correctness mark) rather than the earlier 1.79 ms one, so the re-added
ACC_N=4 shader path was reverted rather than left in. Anyone picking this up
should start from the emitted object: `s.wait vldcnt` depth inside the K loop
is the single measurement that separates a working 4x4 from the current one.

## Stage attribution (gemm_ablate.cu)

8x2 at 4096³: full 3.66 ms, no_mma (stage+gather) 1.95, no_gather 2.22,
no_stage 2.59, mma_only 1.07. Marginal costs -- gather 1.53 ms (42%), stage
1.16 (32%), mma 1.07 (29%) -- sum to the total, i.e. in the barrier-first loop
nothing overlaps. The gather is the largest single cost, which is why the
pipelined loop above (which hides the stage under the MMAs) is what closes the
gap. Note this is measured on the barrier-first kernel; vkop's already-pipelined
loop does not have this failure mode.


## Running

```sh
tools/ppu-ref/build-and-run.sh gong 3 -- gemm 2048 2048 2048 5
tools/ppu-ref/build-and-run.sh gong 3 -- pipe 4096 4096 4096 5
tools/ppu-ref/build-and-run.sh gong 3 -- ablate 4096 4096 4096 5
tools/ppu-ref/build-and-run.sh gong 3 -- peak 20000 1024
tools/ppu-ref/build-and-run.sh gong 3 -- peak-ir mma_peak_ir.o 4 6000 1024 256
```

`build-and-run.sh` copies the sources to `gong:/tmp/ppu-ref`, builds, and runs.
`VK_PPU_DEVICE_INDEX` selects the accelerator; the box is shared, so check that
the device you pick is idle before trusting a number.

## Two SDK defects this works around

Both are recorded in `build-ref-kernel.sh`; they cost a day to find, so:

1. **hgcc cannot compile host code** on this box. It force-includes an x86
   intrinsic header whose declarations collide with the compiler's own
   builtins (~535 errors). `--device-c`, `-ccbin`, and `-D` guards all fail.
   Hence the split build and the header-free host driver.
2. **Non-inlined device calls fault on launch.** llc compiles a call to
   `s.savepc` + `simt.rcbr.t` and the return raises "KI out of range" (host
   sees CUDA 719). Ordinary helpers get inlined by llc and are fine; the SDK
   headers mark `__half2float` and friends `noinline`, so any kernel that
   converts a half used to die before its first conversion. Stripping
   `noinline` from the bitcode fixes it; the build asserts the object has no
   `s.savepc`.
