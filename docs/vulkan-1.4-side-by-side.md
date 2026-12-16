# Running a second Vulkan SDK side by side (for float8)

This note covers preparing a Vulkan toolchain newer than the 1.3.275 stack
that both the dev box and `b3` ship, without disturbing it, and using that
toolchain to exercise `VK_EXT_shader_float8`.

> The Vulkan *headers* are now vendored under `include/`
> (`vulkan-sdk-1.4.363.0`), so the "headers" row below describes the
> pre-vendoring state. The loader row still matters: a 1.3.275 loader caps the
> instance at 1.3, which is what this note's side-by-side setup is for when
> exercising 1.4 *core* features. Extension-only paths (DGC, float8) can still
> be reached through `vkGetDeviceProcAddr` on the old loader, as
> `vkop_probes dgc` does.

## What is actually missing

The driver is not the problem. NVIDIA 595.99.02 on the RTX 4000 Ada reports:

```
VK_EXT_shader_float8   extension revision 1
VkPhysicalDeviceShaderFloat8FeaturesEXT:
    shaderFloat8                  = true
    shaderFloat8CooperativeMatrix = true
VkCooperativeMatrixPropertiesKHR:
    fp8 config 16x16x32  A=E4M3 B=E4M3  C=fp16 / fp32
```

`vulkaninfo --text` against the SDK loader shows the same thing. What the
1.3.275 install lacks is three pieces of the *build and load* stack:

| piece | 1.3.275 (system) | 1.4.363.1 (SDK) |
|---|---|---|
| headers (`vulkan_core.h`) | no `VK_VERSION_1_4`, no `VK_EXT_shader_float8` | both present |
| loader (`libvulkan.so.1`) | 1.3.275, caps the instance at 1.3 | 1.4.363, instance can be 1.4 |
| shader compiler (`glslc`) | shaderc 2023.8 — rejects `GL_EXT_float_e4m3` | shaderc 2026.4 — accepts it |

**Version naming trap**: `1.4.317` is a *Vulkan-Headers* git tag, not a LunarG
SDK release. `https://vulkan.lunarg.com/sdk/versions.json` lists SDKs; the
lowest 1.4 release is `1.4.321.0` and the current latest is `1.4.363.1`.
Anything `>= 1.4.321.0` satisfies "1.4.317 or newer" for this purpose.

## Install (one command)

```bash
tools/float8_probe/setup_sdk.sh 1.4.363.1 ~/vulkan-sdk
```

It downloads the SDK tarball, extracts it under `~/vulkan-sdk/<version>/`,
compiles the two probe shaders, asserts the resulting SPIR-V really carries
`OpCapability Float8EXT` / `Float8CooperativeMatrixEXT`, and links the probe
against the SDK headers and loader. Nothing is installed system-wide.

On `b3` the SDK is already at `~/vulkan-sdk/1.4.363.1`; re-running with
`SKIP_DOWNLOAD=1` only rebuilds the probe.

### Why not just set `VULKAN_SDK` and rebuild vkop

The vkop CMake already honours `VULKAN_SDK` and `Vulkan_INCLUDE_DIRS`, so a
second build tree works:

```bash
cmake -S . -B /tmp/build_vk14 \
      -DVulkan_INCLUDE_DIRS=~/vulkan-sdk/1.4.363.1/x86_64/include \
      -DGLSLC_EXECUTABLE=~/vulkan-sdk/1.4.363.1/x86_64/bin/glslc \
      -DYOLO_USE_FREETYPE=OFF -DYOLO_USE_GLFW=OFF
cmake --build /tmp/build_vk14 -j
```

That build compiles cleanly (verified: all of `vulkan/`, `core/`, `ops/` and
the 103 standalone shaders). Do it as a *second* build directory; the default
`build/` stays on 1.3.275.

Two gotchas when pointing at the SDK:

- Use `Vulkan_INCLUDE_DIRS`, not `VULKAN_SDK` alone. `find_package(Vulkan)`
  finds the system `libvulkan.so` either way, so the *loader* at link time is
  still 1.3.275 unless you also put the SDK loader on `LD_LIBRARY_PATH`.
- The SDK ships `vk_video/` as a sibling of `include/vulkan/`, which
  `vulkan_core.h` includes as `"vk_video/..."`. Copying only `include/vulkan`
  into a scratch prefix fails; keep the SDK's `include/` root.

### Running a 1.4-built binary on a 1.3 loader

`VulkanInstance::createInstance` clamps the requested apiVersion to the
headers this build was compiled against *and* to what
`vkEnumerateInstanceVersion` reports. The consequence is intentional and
visible in the probe output:

| binary built with | loader on `LD_LIBRARY_PATH` | instance apiVersion |
|---|---|---|
| 1.3.275 headers | system 1.3.275 | 1.3.275 |
| 1.4.363 headers | system 1.3.275 | **1.3.275** (clamped by loader) |
| 1.4.363 headers | SDK 1.4.363 loader | **1.4.0** |

So a 1.4-built binary on the 1.3 loader still runs, but the feature gating in
`VulkanDevice::createFeatureDescriptors` takes the EXT path (subgroup rotate,
host image copy) instead of the 1.4-core structs. Put the SDK loader first
when you want the 1.4 paths exercised:

```bash
LD_LIBRARY_PATH=~/vulkan-sdk/1.4.363.1/x86_64/lib/VulkanLoader/lib ./your_binary
```

`VulkanInstance` creates the instance at `VK_MAKE_API_VERSION(0,1,4,0)` when
the loader supports it, and the existing `min(instance, device)` gating in
`VulkanDevice.cpp` then selects the `VkPhysicalDeviceVulkan14Features`
descriptor. On `b3` that moves `subgroup_rotate` from "not queried" (1.3
build) to `driver=yes device=yes`.

**This table does not apply to float8.** `VK_EXT_shader_float8` is an
extension, not one of the features promoted into the 1.4 core struct, so it is
enabled whenever the driver advertises it — the instance apiVersion is
irrelevant. Verified on `b3`: a 1.4-header build reports
`shader_float8 driver=yes device=yes` under both the system 1.3.275 loader and
the SDK's 1.4.363 one, and the fp8 hardware decode runs at the same speed in
both. What gates float8 is the *header* version at build time (the
`#ifdef VK_EXT_shader_float8` block compiles out against 1.3.275 headers) and
the glslc version, not the loader.


## float8 probe

```bash
LD_LIBRARY_PATH=~/vulkan-sdk/1.4.363.1/x86_64/lib/VulkanLoader/lib \
    /tmp/f8build/f8_probe /tmp/f8build/f8_storage.spv /tmp/f8build/f8_coopmat.spv
```

Two independent checks, because a device can support one without the other:

- **storage** (`f8_storage.comp`): `float -> floate4m3_t -> float` round trip
  through a storage buffer. Needs only `shaderFloat8`; covers
  `OpTypeFloat 8 Float8E4M3EXT` and the conversion constructors.
- **coopmat** (`f8_coopmat.comp`): one 16x16x32 E4M3 x E4M3 -> FP32 MMA.
  Needs `shaderFloat8CooperativeMatrix` too, and the exact tile must appear in
  `VkCooperativeMatrixPropertiesKHR`.

Both compare against a host-side integer reference and require *exact*
equality (all probe inputs are exactly representable in E4M3, so any error is
a real miscompute, not rounding). Expected output on Ada:

```
[f8probe] features: shaderFloat8=1 shaderFloat8CooperativeMatrix=1 cooperativeMatrix=1
[f8probe] coopmat fp8 config: 16x16x32 A=1000491002 B=1000491002 C=1 R=1 scope=3
[f8probe] storage RESULT PASS: 0/256 bad, maxerr=0
[f8probe] coopmat RESULT PASS: 0/256 bad, maxerr=0
[f8probe] OVERALL PASS
```

On the Intel ARL dev box it prints `SKIP: VK_EXT_shader_float8 not advertised`
and exits 0 — the extension is NVIDIA-only there.

## fp8 vs fp16 cooperative-matrix GEMM rate (measured 2026-12-15)

`f8_probe` above only proves one MMA is *correct*. It says nothing about rate,
and a driver is free to accept `coopMatMulAdd` and lower it to an emulation. The
question the routing decision turns on is whether an fp8 GEMM goes faster than
the fp16 one vkop already ships, so `f8_gemm_bench` measures exactly that:

```bash
# on b3 (RTX 4000 Ada, driver 620.73.04, glslc 2026.4)
GLSLC=/data2/wjjdata/vkop_probe/glslc
for f in 1 0; do
  $GLSLC --target-env=vulkan1.3 -fshader-stage=compute f8_gemm.comp \
      -o out/stage_$f.spv -DFMT_FP8=$f
  $GLSLC --target-env=vulkan1.3 -fshader-stage=compute f8_gemm.comp \
      -o out/mma_$f.spv   -DFMT_FP8=$f -DMMA_ONLY=1
done
./out/f8_gemm_bench out/stage_1.spv out/stage_0.spv      # full GEMM
./out/f8_gemm_bench out/mma_1.spv   out/mma_0.spv        # MMA issue rate
```

Two builds of `f8_gemm.comp` (`-DFMT_FP8=1` → E4M3 16x16x32, `-DFMT_FP8=0` →
fp16 16x16x16) run the *same* 2(M) x 4(N) subgroup staged GEMM, so the only
variable is the datatype. Every run checks five elements of the product against
an exact integer reference and reports `bad=N`; a route whose MMA is both
emulated and wrong is not a candidate.

| | 1024³ | 2048³ | 4096³ |
|---|---|---|---|
| **MMA issue rate** (staging free) | 39 / 39 TF/s | 79 / 71 | **141 / 73** |
| **fp8 / fp16 ratio** | 1.00x | 1.12x | **1.94x** |
| **full staged GEMM** | 16.8 / 14.5 TF/s | 18.8 / 16.1 | 20.1 / 16.6 |
| **fp8 / fp16 ratio** | 1.16x | 1.17x | 1.21x |

**The hardware advantage is real and large**: at 4096³ the fp8 MMA issues at
141 TF/s against fp16's 73, i.e. **1.94x**, stable from 5 to 40 dispatches and
across 2048³/4096³. At 1024³ both formats sit at ~39 TF/s because that grid is
too small to saturate the units — the ratio is not a property of the format
there.

**The full GEMM keeps only ~1.16-1.21x** (the 4096³ figure moves by a few
percent between runs), because these kernels are staging-bound, not MMA-bound:
at 4096³ staging leaves the MMA ~14% utilized. Three things moved that number
and all three matter for a production kernel:

- **Bank conflicts.** An fp8 B row of exactly 64 bytes is 16 words, and 16
  shares a factor with the 32-bank cycle → 16-way conflict, the same trap the
  shipped `matmul_coop_i8.comp` documents. Widening the fp8 B stride to 80 B
  (4-way) took the ratio from 0.84x to 0.94x on its own.
- **Word staging.** A per-element staging loop spends ~3 integer ops on index
  math per element and *was* the measured rate: both formats sat at 11 TF/s
  regardless of their 1.9x MMA gap until staging copied 32-bit words instead of
  elements (11 → 16-17 TF/s). This is why a per-element staging path is not a
  neutral implementation detail when the point is to compare MMAs.
- **Double buffering** (stage tile t+1 while tile t's MMA runs) helps modestly
  here; the bigger lever was the two above.

Two correctness traps this probe hit, both worth knowing before writing an fp8
kernel: `floate4m3_t(x)` is a **numeric conversion**, not a bit-cast, so reading
a byte stream needs `uintBitsToFloate4m3EXT(int8_t(byte))` on both the load and
the shared-store side (otherwise the MMA silently reads garbage and every output
is off by a factor). And `-DFMT_FP8=0` still *defines* the macro, so the format
switch must be `#if FMT_FP8`, never `#ifdef` — an `#ifdef` compiles both arms as
fp8, which the identical SPIR-V sizes betray.

## Shader syntax notes (glslang 11.1.0 / shaderc 2026.4)

The extension names and type names differ from the Vulkan-side naming, and
the cooperative-matrix declaration dropped the K parameter:

```glsl
#extension GL_EXT_float_e4m3 : require   // not GL_EXT_float8
#extension GL_EXT_float_e5m2 : require
floate4m3_t v;                          // not float8_e4m3_t

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require   // required by gl_ScopeSubgroup
coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> matA;  // 5 type params
coopmat<float,       gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC;
```

`coopmat` takes `type, scope, rows, cols, use`; K is inferred by
`coopMatMulAdd` from the operand types. Writing the 6-parameter
`type, scope, M, N, K, use` form gives `coopmat incorrect number of type
parameters`. A cooperative matrix also cannot be indexed (`matC[0][0]` is
rejected); read it back with `coopMatStore`.

## fp8 in vkop: what is wired up now

Two things were true before this work and are worth keeping straight:

- The **encoder** side was always software. `quantize_linear.comp` writes E4M3 /
  E5M2 bytes by hand, and `matmul.comp`'s `e4m3_val` / `e5m2_val` decode them by
  reassembling the exponent and mantissa. That is why fp8 works on 1.3.275 and
  on MoltenVK, neither of which has the extension.
- The **decode** is the expensive half. Measured on Ada at 896x4864, one byte
  per weight: int8 87 GB/s, fp8 with the software decode 38 GB/s. The field
  reassembly is most of the deficit.

### The hardware decode (implemented)

`shaders/buffer/matmul.comp` gained `-DFP8_HW`, which replaces
`e4m3_val`/`e5m2_val` with `uintBitsToFloate4m3EXT` / `...e5m2EXT` and converts
a whole 32-bit word at once:

```glsl
fe4m3vec4 v = fe4m3vec4(uintBitsToFloate4m3EXT(int8_t(word)), ...);
return vec4(v);          // one 32-bit load, one OpFConvert %v4float
```

It is a **separate module, not a runtime branch**: `OpCapability Float8EXT` is
module-wide, so a device without the extension rejects the module at pipeline
creation rather than falling back. Five keys are emitted, one per path a byte
weight can take:

| key | route |
|---|---|
| `buffer_matmul_fp8_hw_fp16` | general fp16 module |
| `buffer_matmul_w8_wide_fp8_hw_fp16` | WIDE GEMV (the decode-time path) |
| `buffer_matmul_w8_wide_bda_fp8_hw_fp16` | WIDE GEMV + BDA |
| `buffer_matmul_ksplit512_w8_wide_fp8_hw_fp16` | 512-lane WIDE (opt-in) |
| `buffer_matmul_ksplit512_w8_wide_bda_fp8_hw_fp16` | 512-lane WIDE + BDA |

Measured on Ada, 896x4864, min-of-3, all with the correctness check passing.
The software row is the same binary and archive with the five `_fp8_hw_` keys
stripped, so the two differ only in the decode instructions:

| route | GB/s |
|---|---|
| fp8 software decode | 38.0 |
| fp8 hardware, WIDE (E4M3) | 111.0 |
| fp8 hardware, WIDE (E5M2) | 127.9 |
| fp8 hardware, WIDE + BDA | 107.8 |
| fp8 hardware, 512-lane WIDE | 138.5 |
| int8 (reference) | 87.4 |

The hardware decode is ~3x the software one and ahead of int8: one vector
conversion beats int8's per-element XOR+convert. E5M2 runs ~8-12% ahead of
E4M3 on the same kernel; both grids compile into the same module and are
selected by `uPC.e5m2`, which the host sets from the weight tensor's
`elem_kind` — i.e. from the `.vkopbin`, exactly like the format a model was
quantized with.

### The three gates, and what each one costs

Both must hold, or the op keeps the software decode — a slowdown, never a wrong
answer.

1. **Device**: `shader_float8` enabled on the logical device. What this needs is
   a build against headers that carry `VkPhysicalDeviceShaderFloat8FeaturesEXT`
   — measured on b3, the extension enables fine under the **system 1.3.275
   loader** as well as the SDK's 1.4.363 one, because it is an extension and not
   gated on the instance's apiVersion. The `FeatureDescriptor` is behind
   `#ifdef VK_EXT_shader_float8`, which is the real gate: with 1.3.275 headers
   the whole block compiles out and the software decode stays.
2. **Build**: the archive carries the key. CMake probes this glslc for
   `GL_EXT_float_e4m3` at configure time (`VKOP_GLSLC_HAS_FLOAT8`) and skips the
   modules when the compiler is too old. `VKOP_ENABLE_FLOAT8=OFF` disables them
   outright.
3. **Model**: the `.vkopbin` was converted against an archive that had the key.
   A model converted earlier just lacks it; the host latches that per op and
   does not warn (it is the expected state on an old build).

### The fp8 cooperative matrix: fp8a8 route (implemented 2026-12-15)

`shader_float8_coopmat` is probed and enabled when the device reports it, and
the 16x16x32 E4M3 config is listed on Ada. It now has a consumer: the **fp8a8**
route (`MatmulRoute::kCoopmatFp8`, `shaders/buffer/matmul_coop_fp8.comp`), an
fp8 weight times a GRAPH-PROVIDED fp8 activation.

The contract is the DP4A one, not the int8-coop one: the converter's
`Fp8A8ActivationFold` folds a `QuantizeLinear`/`DequantizeLinear` pair into the
node, so **A arrives already quantized** and its scale rides in
`uPC.epi_scale`, exactly where the DP4A and cm2_i8 epilogues read theirs. The
kernel stages both byte operands through shared, accumulates, and applies
`acc * a_scale * weight_scale[col]` once per output element. There is no A-side
amax pass.

Four archive keys, one per (format x descriptor/BDA):

| key | route |
|---|---|
| `buffer_matmul_coop_fp8` | E4M3, descriptor |
| `buffer_matmul_coop_fp8_bda` | E4M3, buffer device address |
| `buffer_matmul_coop_fp8_e5m2` | E5M2, descriptor |
| `buffer_matmul_coop_fp8_e5m2_bda` | E5M2, BDA |

The two formats are separate **modules** (`FP8_T` is fixed at build time) and a
node's format comes from its tensors, so the host keeps BOTH pipelines when the
device lists both tiles and picks per node. Keeping only the first probed module
would make every E5M2 model throw.

The route is **unconditional** once the device can run it — there is no
`VKOP_COOP_FP8` knob and no `coop_i8_min_m`-style crossover. The int8 row defers
to a GEMV below its crossover because both arms can read an fp16 A; an fp8 A has
no consumer on any other route (`ops/Matmul.hpp` throws rather than reinterpret
the bytes), so "below the crossover" would not pick a slower kernel, it would
fail the node.

**The accumulate is narrower than it says.** On b3 / RTX 4000 Ada (driver
620.73.04) the module declares a `FLOAT32` accumulator, the SPIR-V agrees
(`OpTypeCooperativeMatrixKHR` with component type id 13 = fp32), and the driver
lists `A=E4M3 B=E4M3 C=FLOAT32` — but the running K sum loses precision as it
grows. Measured through `tools/float8_probe/f8_a8_matmul.cpp`:

| probe | result |
|---|---|
| K=32 (one MMA) | exact for every operand |
| K up to 16384, operands all 1.0 | exact |
| K up to 65536, A alternates sign (sum ~0) | exact |
| constant product c, large K | stops growing at `c * 2^14` (c=1 → 16384, c=4 → 65536) |

So the loss tracks the accumulator MAGNITUDE, not the term count, and it is the
device's accumulate chain, not the declared type. Real per-tensor-quantized
operands (a few units at most) reach ~1-2.4% relative error at K=4864 without a
workaround.

**The fix is in the kernel: segmented accumulate (`ACC_SEG`, default 16).**
Every 16 K-tiles the MMA accumulator is flushed to shared, added into a plain
fp32 register sum (ordinary ALU, no MMA in the path), and restarted from zero.
That caps the MMA-held partial at 16×32 = 512 products, far under the 2^13 where
the device starts shedding bits, while the outer sum stays IEEE fp32. Measured:
worst relative error at K=4864 goes from **2.44% to 0.014%**.

The cost is small but not zero once the kernel is measured at its real rate:

| 2048×4864×2048, alternating A/B | rate |
|---|---|
| `ACC_SEG=16` (shipped) | 17.55 TF/s |
| `ACC_SEG=0` | 19.34 TF/s |

About **10%**, against a 170× accuracy improvement. An earlier note called it
free because the measurement then ran through an engine path that was
scratch-placement-bound (see below) at ~2.9 TF/s — so far from the kernel's own
ceiling that removing work could not show. Re-measured with the staging in VRAM
it costs a few percent, which is the right trade either way.

**The 2.6-2.8 TF/s this route used to measure was NOT the kernel.** The same
SPIR-V, dispatched with the same grid, runs 16.2 TF/s standalone. The engine
was 5.4x slower because of where `MatMul` put its scratch buffer: the
scratch+pack routes rented a `HOST_VISIBLE|HOST_COHERENT` allocation with no
`DEVICE_LOCAL`, which on a discrete GPU resolves to system memory. A cooperative
GEMM deposits the whole `M*N*4` fp32 product there, so every dispatch paid the
product as a PCIe transfer.

Measured on b3 at 2048³ with only the scratch's memory type changed:

| scratch placement | rate |
|---|---|
| `DEVICE_LOCAL` (VRAM, type 1) | 16.23 TF/s |
| `HOST_VISIBLE\|COHERENT` (system RAM, type 3) | 1.02 TF/s |

The scratch is now device-local (`ActivationBufferPool::acquire_scratch`'s
`host_visible=false`, and the non-pooled allocation beside it); only the
tile-split-K control header, which the CPU maps, keeps a host-visible
allocation. End-to-end through `bench_matmul_fp8a8`:

| shape | before | after |
|---|---|---|
| 2048×2048×2048 | 2.77 TF/s | **14.90 TF/s** |
| 1024×2048×2048 | — | 14.13 TF/s |
| 256×2048×2048 | — | 10.97 TF/s |
| E5M2 2048³ | — | 14.99 TF/s |

Device-local is the right default regardless of what any one route measures:
a GPU-only scratch has no reason to live in host memory, and a device that
happens to be insensitive to it today (see below) is not a reason to ship the
placement that is 16x worse on the route that is sensitive. Every scratch+pack
route shared this allocation; only the fp8 route has been measured end to end
since the change. Two siblings were spot-checked and show no difference:

- fp16 `coopmat` prefers the SELF_PACK build of its geometry when the device
  ships one (`ops/Matmul.hpp`, the `coop_selfpack_ok` branch), which writes the
  packed output itself and skips the scratch + pack dispatch entirely. The
  fix does not reach it because it never deposits to scratch.
- int8 `coopmat_i8` does write the full `M*N` fp32 product to scratch
  (`shaders/buffer/matmul_coop_i8.comp`), but at 15-28 ms per dispatch on b3 it
  is nowhere near a bandwidth ceiling, so moving the deposit between VRAM and
  host memory measured inside the run-to-run noise (M=2048 K=2048 N=4096:
  15.4 vs 15.0 ms; M=8192 K=1024 N=2048: 28.7 vs 26.5 ms).

So the fp8 number above is the one case where the placement was the binding
constraint. The change is still made globally because it is the correct
placement for a GPU-written buffer, not because every route gains.

What remains above this is the staging wall the fp16 sibling also has: the fp8
MMA is 1.94x fp16 at 4096³ but a staging-bound GEMM realizes ~1.2x of it.

### What a converter must emit

Nothing new. The route keys on `elem_kind() == kFloat8E4M3FN` (or E5M2) on the
weight tensor, which the converter already sets. `fp8` / `fp8_e5m2` in the push
constants are unchanged; only the module the host binds differs.

