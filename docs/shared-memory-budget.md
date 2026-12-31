# Shared-memory budget across devices

Vulkan has no API to raise `VkPhysicalDeviceLimits::maxComputeSharedMemorySize`
(unlike CUDA's opt-in dynamic shared memory). The per-workgroup static shared
memory a compute module declares is fixed at pipeline creation, and devices
differ widely (mobile Adreno reports 32 KiB but accepted the old 48,384 B
matmul module; desktop GPUs range from 48 KiB to 228+ KiB).

vkop therefore treats the shared-memory limit as a **runtime capability** and
gives shaders two ways to adapt without recompiling SPIR-V per device.

## 1. Effective budget

- `VulkanDevice::maxComputeSharedMemorySize()` reports the raw limit.
- `VulkanDevice::sharedMemoryBudget()` is the effective budget:
  - `VKOP_SHARED_MEMORY_BYTES=<bytes>` overrides it exactly (testing, capping).
  - Otherwise it starts at the reported limit and `Runtime::LoadModel` runs
    `probeSharedMemoryLimit()` once when the model archive carries
    `buffer_smem_probe` (`shaders/buffer/smem_probe.comp`). The probe creates
    pipelines at ascending sizes of specialization constant 255 and keeps the
    largest accepted size; `VKOP_NO_SMEM_PROBE=1` disables it.
- `DeviceTraits::max_shared_memory` mirrors the effective budget and
  `[devcaps] shared_memory reported=... budget=... probed=...` prints it.

## 2. Specialization-constant ABI (one SPIR-V for every device)

Reserved `constant_id = 255` is `SC_SMEM_BYTES`, the effective shared-memory
budget in bytes (`vulkan/SpirvInfo.hpp`). A shader declares it and uses it
directly as (part of) a workgroup array size:

```glsl
layout(local_size_x = 256) in;
layout(constant_id = 255) const int SC_SMEM_BYTES = 32768;
shared uint stage[SC_SMEM_BYTES / 4];
```

`VulkanPipeline` detects the declaration (scans the module's `SpecId`
decorations) and appends the device's effective budget to
`VkSpecializationInfo` at pipeline creation. It merges with an explicit spec
(coop strides, FusedElemwise); an explicit constant 255 wins. glslc compiles
spec-constant-sized workgroup arrays (`OpSpecConstantOp` length), verified with
`spirv-val --target-env vulkan1.1`. The default value must be a safe size for
the smallest device because the module can still be built without special
sizing (e.g. before the probe runs).

Specialization is best for sizing staging arrays or depth parameters. Tile
geometry that needs compile-time unrolling still belongs in section 3.

## 3. Tiered archive variants (for geometry changes)

When a faster kernel needs a different tile shape/larger footprint, compile
the source at several budgets and archive the keys with a KiB suffix:

- `base_key` — the safe fallback that fits the smallest device.
- `base_key_sm32`, `base_key_sm48`, `base_key_sm64`, `base_key_sm96`,
  `base_key_sm128`, `base_key_sm160`, `base_key_sm192`, `base_key_sm224`,
  `base_key_sm256`.

At load time `core::shared_budget_variant_key(archive, budget, key)` picks the
largest `_smNN` tier with `NN*1024 <= budget` that exists in the archive, and
falls back to `key` on a miss (an optimization, never a load failure). Both
`Runtime` node lookup and `Operator::resolve_primary_spv` apply it before the
`_sg` subgroup check. The converter must ship the tier keys via
`shader_map._SECONDARY` for the op (same rule as every other secondary key);
`buffer_smem_probe` is injected separately in `onnx2vkop/cli.py`.

## 4. Diagnostics

`VulkanPipeline` includes `static_shared=<bytes> smem_budget=<bytes>` in the
`Failed to create compute pipeline` error. Static bytes are the module's
Workgroup variable total using default specialization values. The earlier
`Failed to create compute pipeline!-2 spv_bytes=554404` on Adreno was first
attributed to 81,216 B of static shared memory caused by a dead DOWN_ACT block
in `matmul.comp` carrying a 32 KiB `da_h` array; guarding it with
`#ifdef DOWN_ACT` drops the FP16 matmul modules to 48,448 B, but Adreno 650
accepted 128 KiB of static shared in a standalone probe and the failing shader
varied between loads (`buffer_matmul_fp16` vs `buffer_attention_fp16`). The
real cause was per-instance pipeline cost: Adreno charges tens of MB of device
memory for every compute pipeline even for identical SPIR-V, and a 405-node
graph creates ~1,600 pipeline instances. `VulkanPipeline` now shares one
immutable `PipelineCore` (pipeline, layouts) between instances with identical
creation parameters (`VKOP_NO_PIPELINE_SHARE=1` disables sharing;
`VKOP_PIPELINE_SHARE_DEBUG=1` logs hits/misses); descriptor pools stay per
instance.
