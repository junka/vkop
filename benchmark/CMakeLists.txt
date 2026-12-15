
add_executable(vkbench main.cpp)
target_link_libraries(vkbench vkop vload)

# Generic .vkopbin benchmark driver, model-agnostic. Where vkbench above is
# CNN-specific (needs a real image + label file to run and verify top-k),
# vkop-bench takes any .vkopbin, feeds dtype-matched pseudo-random data into
# every input (with concrete shapes from --shape for dynamic dims), and
# times Run() over N iterations reporting min/p50/p90/p99/max. Correctness
# is not verified; tools/vkop_vs_ort.py is the generic check (it drives this
# binary's --load-inputs/--save-outputs against an ONNX Runtime reference),
# llm_driver the LLM-specific one. Same deployment env knobs as llm_chat:
# VK_PIPELINE_CACHE, MESA_SHADER_CACHE_DISABLE.
add_executable(vkop_bench vkop_bench.cpp)
target_link_libraries(vkop_bench PRIVATE vkop vload)
set_target_properties(vkop_bench PROPERTIES OUTPUT_NAME vkop-bench)

# Native fp16 storage vs packed half2 storage, on the three qwen3_5 ops that
# ship both builds. Reports the ratio, not a verdict: see
# docs/fp16-storage-layouts.md for the measurement and its interpretation.
add_executable(fp16_layout_bench fp16_layout_bench.cpp)
target_link_libraries(fp16_layout_bench PRIVATE vkop vload)
target_compile_definitions(fp16_layout_bench PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")
add_dependencies(fp16_layout_bench shader_archive)

# Standalone MatMul microbenchmark — decode-shape fp16, buffer backend.
# Carries a per-shape correctness check (fp32 CPU reference).
add_executable(bench_matmul bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE vkop vload)
target_compile_definitions(bench_matmul PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")

# Same microbenchmark against the int8 weight-only MatMul routes.
add_executable(bench_matmul_i8 bench_matmul_i8.cpp)
target_link_libraries(bench_matmul_i8 PRIVATE vkop vload)
target_compile_definitions(bench_matmul_i8 PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")

# The fp8 arm of the same benchmark. Same shapes and routes; the weight tensor
# is float8e4m3fn instead of int8, so the difference against bench_matmul_i8 is
# exactly the byte-to-float step. Run it against an archive with the -DFP8_HW
# keys on a VK_EXT_shader_float8 device to see the hardware decode; on any
# other configuration it falls back to the software decode in the same module.
add_executable(bench_matmul_fp8 bench_matmul_fp8.cpp)
target_link_libraries(bench_matmul_fp8 PRIVATE vkop vload)
target_compile_definitions(bench_matmul_fp8 PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")

# fp8 x fp8 (both operands fp8): the kCoopmatFp8 route the converter's
# Fp8A8ActivationFold produces. Goes through ops::MatMul, so it checks route
# selection and the epilogue scale, not just the kernel the sibling bench above
# exercises one operand of.
add_executable(bench_matmul_fp8a8 bench_matmul_fp8a8.cpp)
target_link_libraries(bench_matmul_fp8a8 PRIVATE vkop vload)
target_compile_definitions(bench_matmul_fp8a8 PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")

# int8 3x3 stride-1 Conv2d: element path vs the register-blocked path, with a
# CPU-reference correctness check per shape. VKOP_CONV_ELEM_ONLY=1 pins the
# element path so both arms run on the same data.
# Float (fp32 / fp16) Conv2d at the Qwen-Image VAE decoder shapes: the
# implicit-GEMM route vs the direct kernels (VKOP_CONV_NO_IGEMM=1).
add_executable(bench_conv bench_conv.cpp)
target_link_libraries(bench_conv PRIVATE vkop vload)
target_compile_definitions(bench_conv PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")

add_executable(bench_conv_int8 bench_conv_int8.cpp)
target_link_libraries(bench_conv_int8 PRIVATE vkop vload)
target_compile_definitions(bench_conv_int8 PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")


# Fused Attention: the row kernel against the tiled many-row kernel, same
# process, interleaved GPU-timestamp samples, plus an error check against each
# other and an fp32 CPU reference (see the file header).
add_executable(bench_attention bench_attention.cpp)
# ops/Attention.hpp's cache-dtype lambda is instantiated for an 8-byte element
# that never reaches it (it throws first); clang still diagnoses the folded
# division in this target's flags. MSVC has no such flag and rejects it.
if(NOT MSVC)
    target_compile_options(bench_attention PRIVATE -Wno-division-by-zero)
endif()
target_link_libraries(bench_attention PRIVATE vkop vload)
target_compile_definitions(bench_attention PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")

# MatMul route sweep: every route the knobs can steer a shape to, chain-timed
# (GPU kept busy, working set past L2), CPU-checked, against the selector's
# pick. See the header of bench_route.cpp.
add_executable(bench_route bench_route.cpp)
target_link_libraries(bench_route PRIVATE vkop vload)
target_compile_definitions(bench_route PRIVATE
    VKOP_DEV_SHADER_ARCHIVE="${CMAKE_BINARY_DIR}/vkop_shaders.bin")
