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
| reference GEMM 8x2, 2048³ | 40.0 |
| reference GEMM 8x2, 2048x4096x4096 | 36.9 |
| reference GEMM 8x2, 4096³ | 37.6 |

4096 blocks x 256 threads holds 137-139 TFLOPS; the ceiling is flat across
device 3/4/5/7, so it is the machine's and not a warm-up artifact.

## Running

```sh
tools/ppu-ref/build-and-run.sh gong 3 -- gemm 2048 2048 2048 5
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
