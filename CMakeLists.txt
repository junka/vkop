cmake_minimum_required(VERSION 3.10)

project(vkop)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
#set(CMAKE_CXX_CLANG_TIDY clang-tidy)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_program(CCACHE ccache)
if(CCACHE)
    if(CMAKE_GENERATOR MATCHES "Makefiles")
        # RULE_LAUNCH_COMPILE / RULE_LAUNCH_LINK are private to the Makefile
        # generators.  Ninja silently ignores them, so the ninja tree would
        # compile without ccache unless it took the branch below.
        set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ${CCACHE})
        set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK ${CCACHE})
    else()
        # Generator-agnostic mechanism.  Leave a launcher the user picked
        # (command line, preset, sccache, distcc) untouched.  Linker launchers
        # keep parity with the Makefile branch, which launches links too.
        if(NOT CMAKE_C_COMPILER_LAUNCHER)
            set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE})
        endif()
        if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
            set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE})
        endif()
        if(NOT CMAKE_C_LINKER_LAUNCHER)
            set(CMAKE_C_LINKER_LAUNCHER ${CCACHE})
        endif()
        if(NOT CMAKE_CXX_LINKER_LAUNCHER)
            set(CMAKE_CXX_LINKER_LAUNCHER ${CCACHE})
        endif()
    endif()
endif(CCACHE)
if(ANDROID)
    # NDK targets do not enable f16c on x86_64 nor fp16 arith on armv8-a;
    # core/Tensor.hpp uses the portable conversion path on Android.
    set(FP16_CXX_FLAGS "")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(FP16_CXX_FLAGS "-mf16c")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(FP16_CXX_FLAGS "-march=armv8.2-a+fp16")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm|ARM")
    set(FP16_CXX_FLAGS "-mfp16-format=ieee")
else()
    message(WARNING "FP16 not supported on this architecture")
endif()

# ---- GCC + macOS libc++ ABI bridge -------------------------------------------
# PyTorch's macOS wheels are built against Apple's libc++ (std::__1 namespace).
# Homebrew GCC links against libstdc++ (std:: namespace), producing an ABI
# mismatch when objects compiled with GCC are linked against libtorch.
# Force GCC to use libc++ headers + libc++ runtime so all code shares the
# same C++ ABI as libtorch.
#
# Additionally, GCC's standalone -mf16c flag requires a matching -march and
# fails with "target specific option mismatch" when combined with the
# libc++ bridge.  Replace it with -march=native which implicitly enables
# FP16 on modern CPUs.
# -----------------------------------------------------------------------------
if(APPLE AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"
          AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    execute_process(
        COMMAND ${CMAKE_CXX_COMPILER} -dumpfullversion -dumpversion
        OUTPUT_VARIABLE GCC_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    message(STATUS "GCC detected on macOS (version ${GCC_VERSION})")

    if(GCC_VERSION VERSION_GREATER_EQUAL 15)
        message(FATAL_ERROR
            "GCC ${GCC_VERSION} + Apple libc++ is not supported because GCC 15 "
            "rejects the built-in traits (__decay, __add_pointer, ...) that "
            "modern Apple libc++ headers use in function signatures.\n"
            "\n"
            "Please choose one of these options:\n"
            "  1. Install GCC 14:    `brew install gcc@14` and rebuild with\n"
            "                        -DCMAKE_CXX_COMPILER=/usr/local/bin/g++-14\n"
            "  2. Use Apple clang:   -DCMAKE_CXX_COMPILER=/usr/bin/clang++\n"
            "  3. Use GCC 13 or older: -DCMAKE_CXX_COMPILER=/usr/local/bin/g++-13"
        )
    endif()

    execute_process(
        COMMAND xcrun --sdk macosx --show-sdk-path
        OUTPUT_VARIABLE APPLE_SDK_ROOT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT APPLE_SDK_ROOT)
        set(APPLE_SDK_ROOT "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
    endif()

    set(LIBCXX_INCLUDE_DIR       "${APPLE_SDK_ROOT}/usr/include/c++/v1")
    set(LIBCXX_SYSTEM_INCLUDE_DIR "${APPLE_SDK_ROOT}/usr/include")
    set(LIBCXX_LIB_DIR           "${APPLE_SDK_ROOT}/usr/lib")

    message(STATUS "Bridging to Apple libc++ ABI (GCC ${GCC_VERSION})")
    message(STATUS "  libc++ headers: ${LIBCXX_INCLUDE_DIR}")
    message(STATUS "  libc++ lib dir: ${LIBCXX_LIB_DIR}")

    # Use CMAKE_CXX_FLAGS (not add_compile_options) so these flags only
    # apply to C++ files, not to C files (shaders/*.c).
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -nostdinc++ -isystem ${LIBCXX_INCLUDE_DIR} -isystem ${LIBCXX_SYSTEM_INCLUDE_DIR}")
    add_link_options(
        "SHELL:-nostdlib++"
        "SHELL:-L${LIBCXX_LIB_DIR}"
        "SHELL:-lc++"
    )

    # GCC's standalone -mf16c requires a matching -march.  Replace with
    # -march=native which implicitly enables FP16 support on modern CPUs.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        set(FP16_CXX_FLAGS "-march=native")
    endif()
endif()
if(MSVC)
# /utf-8: sources are UTF-8 without a BOM; decoded as the GBK system codepage
# a trailing multibyte comment byte can swallow the newline and shift the
# parser, which surfaces as bogus "missing type specifier" errors.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Od /Zi /W3 /fp:fast /utf-8 /bigobj")
# /FS: /MP spawns several cl.exe per project that all write the same .pdb;
# without it every incremental rebuild loses the race (error C1041).
# /MP: MSBuild only parallelises across projects, so a target with many TUs
# (all_tests is one TU per test file) compiled them one cl.exe at a time --
# ~35 minutes on a cold all_tests build. /MP forks one cl.exe per core inside
# the project; the suite is memory-bound, so keep the job count around 6.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /FS /MP")
else()
if(ANDROID)
    # Device builds are shipped by Gradle in Release; -O0 makes inference
    # host-side loops (sampling, embedding lookup, chat rendering) far too slow.
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -g -Wall -Wextra -Werror -fno-omit-frame-pointer ${FP16_CXX_FLAGS}")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g -Wall -Wextra -Werror -fno-omit-frame-pointer ${FP16_CXX_FLAGS}")
endif()
if(ANDROID AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # NDK clang adds warnings over GCC that the existing codebase trips:
    # unused-private-field (same suppression as the Apple clang branch) and
    # unused-command-line-argument from the SDK's own flag assembly.
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unused-command-line-argument")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unused-private-field")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unused-lambda-capture")
endif()
if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Warnings clang adds over GCC that the codebase (and vendored VMA /
    # Vulkan headers) trip everywhere — -Werror from GCC's perspective is
    # still in effect for real issues:
    #  - nullability-completeness: Vulkan headers carry _Nullable/_Nonnull so
    #    clang infers it for every un-annotated pointer
    #  - unused-private-field / unused-lambda-capture: clang-only, GCC has no
    #    equivalent, so these fire on the brew-clang build only
    string(APPEND CMAKE_CXX_FLAGS " -Wno-nullability-completeness")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unused-private-field")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unused-lambda-capture")
    # clang 21+: fires on ~shared_ptr<ITensor> destroying Tensor<T>. ITensor's
    # dtor IS virtual, so polymorphic deletion is well-defined here.
    string(APPEND CMAKE_CXX_FLAGS " -Wno-delete-non-abstract-non-virtual-dtor")
endif()
endif()

# VK_EXT_shader_float8 support: the fp8 weight kernels can decode bytes with
# the hardware conversion instead of reassembling the fields by hand, but only
# on a device that exposes the extension AND with a shader compiler that knows
# GL_EXT_float_e4m3. ON builds the modules whenever this glslc can; the runtime
# gate still decides per device. See docs/vulkan-1.4-side-by-side.md.
option(VKOP_ENABLE_FLOAT8 "Build the VK_EXT_shader_float8 fp8 decode modules" ON)
# VK_NV_cooperative_vector: the coopVecMatMul vector MMA. Its kernel is its own
# module because OpCapability CooperativeVectorNV is module-wide. Built only
# when this glslc accepts GL_NV_cooperative_vector (shaderc >= 2026.4); the
# runtime gate still decides per device.
option(VKOP_ENABLE_COOPVEC "Build the VK_NV_cooperative_vector GEMV module" ON)
# Run spirv-opt -O over every archived module before it is packed.
#
# OFF by default, for a measured reason: on Ada (RTX 4000 Ada, driver 620.73.04)
# the driver's own compiler already does this work, and running the pass first
# changes nothing. Paired in-process A/B (`bench_route --archives A,B`, arms
# interleaved so clock drift cancels) over five route families:
#
#   2048^3 fp16 coopmat      +0.88%   m=1 GEMV x10   +0.04%
#   4096^3 fp16 coopmat      +0.44%   m=1 fp16 x14   -0.02%
#                                     m=1 int4 x14   -0.03%
#
# i.e. zero within the harness's ~1% resolution, and the sign is slightly
# negative. The archive really does change (551 of 578 keys differ;
# buffer_matmul_coop16_bda 85,404 -> 77,032 B), so this is not two arms
# resolving to the same module. See docs/spirv-opt-and-ada-gemm-ceiling.md.
#
# It remains worth having for targets where the driver does NOT re-optimize --
# MoltenVK (SPIR-V -> MSL) and the PPU ICD -- so re-run that same A/B there
# before turning it on.
#
# The optimization happens ONCE, at pack time, not at the ~30 compile sites:
# the archive rule already owns every module's path, and threading -O through
# each glslc invocation would have to be repeated (and kept in sync) at every
# one of them.
option(VKOP_SPIRV_OPT "Optimize every shader with spirv-opt -O before packing" OFF)
# Compile-time geometry of the coopvec shared-matrix VMM (matmul_coopvec_vmm).
# The selector's gates (core::kCoopvecMBlk / Mid / Wide, kCoopvecKBlk) and the
# op's dispatch must agree with these exactly. Every rung must stay <= the
# device's maxCooperativeVectorComponents (512 on Thor) and divide the model's
# N. MBLK is the base rung, always built; MID/WIDE are the ladder's wider steps,
# each built as its own module so a CMake series can drop one without touching
# the others.
set(VKOP_COOPVEC_MBLK 32 CACHE STRING "coopvec VMM base rows per invocation")
set(VKOP_COOPVEC_MBLK_MID 64 CACHE STRING "coopvec VMM mid rung rows")
set(VKOP_COOPVEC_MBLK_WIDE 128 CACHE STRING "coopvec VMM wide rung rows")
set(VKOP_COOPVEC_KBLK 256 CACHE STRING "coopvec VMM K step per vector MMA")
# cm2 MatMul workgroup tile. One definition feeds both sides: glslc gets
# -DWG_M/-DWG_N for the .spv the archive carries, and core/KernelSelect.hpp
# reads VKOP_CM2_TILE_* so the host's dispatch grid and geometry gate use the
# same numbers. They cannot drift, which is what a hand-synchronised pair
# would do -- and a drift silently skips or double-covers tiles.
set(VKOP_CM2_TILE_M 64 CACHE STRING "cm2 MatMul tile rows (WG_M)")
set(VKOP_CM2_TILE_N 64 CACHE STRING "cm2 MatMul tile columns (WG_N)")
# The cm2 kernel's local_size_x. A geometry input, not just a launch width:
# VK_NV_cooperative_matrix2's flexible-dimensions table is keyed on it (the spec:
# workgroupInvocations is "the number of invocations in the local workgroup when
# this combination of values is supported"), and the granularities differ per
# size -- Ada lists M%16 N%16 at 32/64 invocations, M%32 N%16 at 128 and
# M%32 N%32 at 256. So the shader's layout, the dispatch width and the geometry
# gate all have to read one number; a gate answered from another row's
# granularity is exactly the hole this closes.
set(VKOP_CM2_WG_SIZE 256 CACHE STRING "cm2 MatMul local_size_x")
# How many K steps the cm2 kernel unrolls per iteration (matmul_coop_i8_cm2's
# -DKUNROLL). Measured on b3 / RTX 4000 Ada (probe, warm, interleaved, clock
# flat at 1500 MHz, int8, WG 64x64, wrong=0 everywhere):
#
#   shape        m      u1      u2      u4      u8
#   2048x2048    256    95.8    89.0    86.0    84.7
#   2048x2048    1024   307.3   --      --      290.1
#   4096x4096    256    340.5   --      --      317.3
#   4096x4096    1024   1114.3  --      --      1079.1
#   512x8192     256    84.7    --      --      80.8
#
# 1.07-1.13x, saturating by 8. The win is that declaring the A/B fragments
# INSIDE the unrolled body makes consecutive loads independent instead of
# sharing one loop-carried pair, which is how llama.cpp's mul_mm_cm2.comp
# writes it (its author's note: the compiler is expected to stage these loads;
# it can only overlap them if they are independent). 1 keeps the original open
# loop and is byte-identical to the pre-KUNROLL module.
set(VKOP_CM2_KUNROLL 8 CACHE STRING "cm2 MatMul K-loop unroll factor")
# The SwiGLU sibling emits M_BLK/2 output columns per band (each output column
# pairs a gate row with its up row), so its result-vector width is M_BLK/2.
# Derived, not settable: a mismatch with M_BLK would fail the shader's own
# #error, but deriving it here keeps the two impossible to set out of step.
math(EXPR VKOP_COOPVEC_SWIGLU_OUT "${VKOP_COOPVEC_MBLK} / 2")
math(EXPR VKOP_COOPVEC_SWIGLU_OUT_MID "${VKOP_COOPVEC_MBLK_MID} / 2")
math(EXPR VKOP_COOPVEC_SWIGLU_OUT_WIDE "${VKOP_COOPVEC_MBLK_WIDE} / 2")

# Vulkan headers are vendored under include/ (vulkan-sdk-1.4.363.0) so the
# build does not follow whatever header package happens to sit next to the
# runtime loader. The loader is dlopen'd at runtime (VulkanLib.cpp), so newer
# headers only raise the compile-time ceiling: every capability still goes
# through the existing instance/device apiVersion gates and proc-addr checks.
# An explicit -DVulkan_INCLUDE_DIRS overrides the vendored copy; VULKAN_SDK and
# find_package stay as fallbacks for trees without it.
set(VKOP_VENDORED_VULKAN_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(DEFINED Vulkan_INCLUDE_DIRS)
    message(STATUS "Using custom Vulkan include directory: ${Vulkan_INCLUDE_DIRS}")
    set(Vulkan_FOUND TRUE)
    # Verify that the provided include path is valid
    if(NOT EXISTS ${Vulkan_INCLUDE_DIRS}/vulkan/vulkan.h)
        message(FATAL_ERROR "Vulkan header not found at ${Vulkan_INCLUDE_DIRS}/vulkan/vulkan.h")
    endif()
elseif(EXISTS ${VKOP_VENDORED_VULKAN_INCLUDE}/vulkan/vulkan.h)
    set(Vulkan_INCLUDE_DIRS ${VKOP_VENDORED_VULKAN_INCLUDE})
    set(Vulkan_FOUND TRUE)
    message(STATUS "Using vendored Vulkan headers: ${Vulkan_INCLUDE_DIRS}")
elseif(DEFINED ENV{VULKAN_SDK})
    set(VULKAN_SDK_PATH $ENV{VULKAN_SDK})
    message(STATUS "VULKAN_SDK env var found: ${VULKAN_SDK_PATH}")
    set(CMAKE_PREFIX_PATH ${VULKAN_SDK_PATH} ${CMAKE_PREFIX_PATH})
    # Use the VULKAN_SDK path to find Vulkan
    find_package(Vulkan QUIET PATHS ${VULKAN_SDK_PATH} NO_DEFAULT_PATH)
    if(NOT Vulkan_FOUND)
        message(STATUS "Vulkan config not found, using manual setup")
        if(EXISTS ${VULKAN_SDK_PATH}/include/vulkan/vulkan.h)
            set(Vulkan_INCLUDE_DIRS ${VULKAN_SDK_PATH}/include)
            set(Vulkan_FOUND TRUE)

            link_directories(${VULKAN_SDK_PATH}/lib)
        else()
            message(FATAL_ERROR "Cannot find Vulkan headers or libraries in ${VULKAN_SDK_PATH}")
        endif()
    endif()
else()
    # Fall back to system default paths
    find_package(Vulkan REQUIRED)
endif()
include_directories(${Vulkan_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Source files
file(GLOB_RECURSE SRC_FILES vulkan/*.cpp ops/*.cpp core/*.cpp)
# core/*Check.cpp are standalone verification programs: each defines main() and
# is built as its own executable below. Excluded from the library because a
# main() has no business in libvkop -- the GLOB above pulled them in and only a
# -Werror build noticed (their usage comments end lines with a backslash).
list(FILTER SRC_FILES EXCLUDE REGEX "/core/[^/]*Check\\.cpp$")
file(GLOB_RECURSE ALL_SOURCE_FILES vulkan/*.cpp vulkan/*.hpp ops/*.cpp core/*.cpp ops/*.hpp core/*.hpp)

option(VKOP_BUILD_SHADERS "Compile shaders and build the SPIR-V archive (needs glslc and Python 3)" ON)
if(VKOP_BUILD_SHADERS)
if(DEFINED GLSLC_EXECUTABLE)
    if(EXISTS ${GLSLC_EXECUTABLE})
        message(STATUS "Using custom glslc executable: ${GLSLC_EXECUTABLE}")
    else()
        message(FATAL_ERROR "Custom glslc executable not found at: ${GLSLC_EXECUTABLE}")
    endif()
else()
    find_program(GLSLC_EXECUTABLE NAMES glslc PATHS ENV VULKAN_SDK PATH_SUFFIXES bin)    
    if(NOT GLSLC_EXECUTABLE)
        # Try common installation paths
        find_program(GLSLC_EXECUTABLE NAMES glslc HINTS
            /usr/bin
            /usr/local/bin
            $ENV{VULKAN_SDK}/bin
            /opt/vulkan-sdk/bin
        )
    endif()
endif()

if(NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "glslc not found. Install Vulkan SDK or specify GLSLC_EXECUTABLE")
endif()

message(STATUS "Found glslc: ${GLSLC_EXECUTABLE}")

# Shader compilation
set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(SPIRV_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(GLOB_RECURSE SHADER_FILES ${SHADER_DIR}/*.comp ${SHADER_DIR}/*.vert)
# Exclude shared #include-only headers in shaders/common/ from standalone
# compilation (they are pulled in by image/ and buffer/ shaders).
list(FILTER SHADER_FILES EXCLUDE REGEX "/common/")
# The SwiGLU fold is built by its own rule below (a named key, no folder
# prefix); leaving it in the generic loop would register a second, unused
# module under the same key.
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_down_act\\.comp$")
# matmul_lowbit.comp has no meaningful default build: every key is a BITS/RM
# variant (vkop_shader_variant below).
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_lowbit\\.comp$")
# matmul_lowbit_coop.comp: likewise, every key is a TILE/BITS variant.
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_lowbit_coop\\.comp$")
# matmul_lowbit_tile.comp (SIMT kq GEMM): every key is a BITS/tile variant.
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_lowbit_tile\\.comp$")
# Native BF16 coopmat requires a newer compiler and is built conditionally.
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_bf16_w4_coop\\.comp$")
# The BF16 16x16x16 cooperative-matrix flash Attention: every build is an
# explicit key (the file has one entry point), and it needs the same newer
# compiler as matmul_bf16_w4_coop, so it is built by its own probed rule below.
list(FILTER SHADER_FILES EXCLUDE REGEX "/attention_flash_bf16_coop\\.comp$")
# The fp8 (E4M3) cooperative-matrix flash Attention: both of its builds are
# explicit keys, and the generic loop's --target-spv=spv1.3 rejects
# GL_EXT_float_e4m3 outright (the same reason matmul_coop_fp8.comp is excluded
# below).
list(FILTER SHADER_FILES EXCLUDE REGEX "/attention_flash_fp8_coop\\.comp$")
# The int8 (SINT8) cooperative-matrix flash Attention: its own two keys, and
# the generic loop's --target-spv=spv1.3 puts shaderc in a Vulkan 1.0
# environment that rejects the int8 cooperative-matrix load this kernel needs
# (the same reason matmul_coop_i8_cm2.comp is excluded).
list(FILTER SHADER_FILES EXCLUDE REGEX "/attention_flash_i8_coop\\.comp$")
# matmul_coop16_inwg.comp (a b3 SPLITK_INWG experiment) is dead: the host
# route is disabled (coopmat_inwg_applies returns false). Keep it out of the
# generic loop -- the explicit vkop_shader_variant entry below builds it with
# -DSPLITK_INWG, which the loop would otherwise compile without the flag.
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_coop16_inwg\\.comp$")
# matmul_coop16_sklast.comp carries the SK_LASTBLOCK (+ optional ENABLE_HALF2_EPI)
# implementation as a complete separate source -- it has its own STORE_C macro,
# scatter_tile helpers, and a three-way main() split. Generic loop exclusion
# lets sklast variants compile with -DSK_LASTBLOCK (and optionally -DENABLE_HALF2_EPI).
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_coop16_sklast\\.comp$")
# matmul_coop_fp8.comp (the fp8 x fp8 cooperative-matrix GEMM) needs
# GL_EXT_float_e4m3 AND GL_KHR_cooperative_matrix, and the generic loop's
# --target-spv=spv1.3 rejects the former outright, so leaving it to the GLOB
# would break every build. Built by its own capability-probed rule below, which
# compiles the real kernel (glslc exits 0 on a compile error, so the .spv's
# existence is the only reliable signal).
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_coop_fp8\\.comp$")
# argmax.comp is a kept reference kernel backing no engine op (GPU argmax
# rides TopK k=1, see the llm_chat target below), so the generic loop must
# not claim it into vkop_shaders.bin and nothing compiles it today. The FP16
# macro selects packed-fp16 vs fp32 logits reads.
list(FILTER SHADER_FILES EXCLUDE REGEX "/argmax\\.comp$")
# shaders/coopvec/*.comp need GL_NV_cooperative_vector, which the system glslc
# (shaderc 2023.8) rejects outright -- the recursive glob would pull them into
# the unconditional compile loop and hard-fail the default 1.3.275 build. They
# are built by their own capability-probed rule below instead. (The glob is
# GLOB_RECURSE, so a new shaders/ subdirectory is NOT safe from it by location
# alone; the exclusion has to be explicit, like the ones above.)
list(FILTER SHADER_FILES EXCLUDE REGEX "/coopvec/")
# matmul_coop_i8_cm2.comp is an UNWIRED prototype: it requires
# GL_NV_cooperative_matrix2, which the generic loop's --target-spv=spv1.3 rejects
# outright ("not supported for current targeted SPIR-V version"), so leaving it
# to the GLOB breaks every build. When it gets wired it must be built by its own
# capability-probed rule at a newer target-spv, like the coopvec modules.
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_coop_i8_cm2\\.comp$")
# matmul_decode_vec_w4.comp needs GL_NV_cooperative_matrix2 AND
# GL_NV_cooperative_matrix_decode_vector, both of which the generic loop's
# --target-spv=spv1.3 rejects. Built by its own capability-probed rule below.
list(FILTER SHADER_FILES EXCLUDE REGEX "/matmul_decode_vec_w4\\.comp$")

# glslc resolves #include but cmake does not track it, so editing a shared
# header would silently rebuild nothing. Track them explicitly.
file(GLOB SHADER_INCLUDES ${SHADER_DIR}/common/*.comp)

# Ensure SPIRV output directory exists
file(MAKE_DIRECTORY ${SPIRV_DIR})

# No USE_FP16 knob: fp16 kernels are per-shader dual builds (DUAL_FP16_SHADERS)
# selected from the tensor dtype in the operators, so a build flag cannot make
# a graph fp16 or fp32 any more. The caller picks the graph precision (the
# Runtime ctor's precision argument, defaulting to fp32).

find_package(Python3 COMPONENTS Interpreter REQUIRED)

# Compile shaders to SPIR-V. Nothing about a shader is linked into libvkop:
# libvkop carries no SPIR-V of its own, and each op resolves its shader by key
# from the archive the model's .vkopbin carries (Operator::resolve_primary_spv).
# Only the .spv files matter here, as inputs to the archive below. The key is
# folder-derived: shaders/image/relu.comp -> image_relu,
# shaders/buffer/unary.comp -> buffer_unary, so two same-named shaders in
# different folders never collide, and the same name ids the model's embedded
# subset (onnx2vkop copies from this archive at convert time).
#
# Development binaries that build ops without a model take this build tree's
# archive via include/dev_shaders.hpp; there is no env override, so a shipping
# run always executes the kernels its own file names.

foreach(SHADER ${SHADER_FILES})
    get_filename_component(SHADER_NAME ${SHADER} NAME_WE)
    file(RELATIVE_PATH SHADER_REL ${SHADER_DIR} ${SHADER})
    string(REPLACE "/" "_" SYM_BASE "${SHADER_REL}")
    get_filename_component(SYM_BASE "${SYM_BASE}" NAME_WE)
    # SPIRV outputs are folder-prefixed so two same-named shaders in different
    # folders (image/concat vs buffer/concat) don't collide.
    set(SPIRV_FILE ${SPIRV_DIR}/${SYM_BASE}.spv)

    # Both folders ship fp16 as a separate dual build (DUAL_FP16_SHADERS
    # below), so the base build here is always the fp32 variant — never pass
    # -DFP16 (it would make the base build the fp16 variant, which for the
    # image path silently re-types every accumulator to float16_t regardless of
    # the tensor dtype, since the image ops bind one module for all dtypes).
    add_custom_command(
        OUTPUT ${SPIRV_FILE}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER} -fshader-stage=compute -g --target-env=vulkan1.1 -o ${SPIRV_FILE}
        DEPENDS ${SHADER} ${SHADER_INCLUDES}
        COMMENT "Compiling ${SHADER_NAME} to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE})
endforeach()

# Some shaders keep separate fp32/fp16 SPIR-V builds (no runtime branch in
# the shader; the operator picks the right one at construction). Each entry is
# a path relative to SHADER_DIR (e.g. buffer/gather, buffer/unary). The fp16
# build is compiled with -DFP16 and archived as <folder>_<name>_fp16
# (folder-derived, same as the base build).
#
# fp16 buffer storage packs two half values per uint word, so the fp16 path
# must use a word-per-thread store pattern to avoid read-modify-write races.
# Transpose is non-contiguous (permuted) so its fp16 path reads each output
# element via the packed-half BUF_LOAD and packs two results per output word.
set(DUAL_FP16_SHADERS
    # The three qwen3_5 linear-attention ops. Their _fp16 build uses
    # float16_t storage; the extra _fp16_packed variant (built below) is the
    # two-halves-per-word convention the rest of this repo uses, kept so the
    # two can be measured against each other.
    buffer/cumsum
    buffer/conv1d
    buffer/linear_attention
    buffer/moe_gate_up
    buffer/moe_down
    buffer/gather
    buffer/sigmoid
    buffer/tanh
    buffer/atan
    buffer/softplus
    buffer/add
    buffer/sub
    buffer/mul
    buffer/div
    buffer/pow
    buffer/sqrt
    buffer/reduce
    buffer/globalaveragepool
    buffer/prelu
    buffer/reshape
    buffer/expand
    buffer/resize
    buffer/transpose
    buffer/concat
    buffer/split
    buffer/softmax
    buffer/matmul
    buffer/cos
    buffer/sin
    buffer/sincos
    buffer/neg
    buffer/erf
    buffer/relu
    buffer/floor
    buffer/conv2d
    buffer/rotary
    buffer/fused_elemwise
    buffer/rmsnorm
    buffer/layernorm
    buffer/attention
    # The tiled many-row (prefill) Attention kernel. fp16-only: its base
    # module is an empty stub, the _fp16 build is what AttentionBuffer::
    # flash_pipeline resolves.
    buffer/attention_flash
    buffer/slice
    buffer/scatter_elements
    buffer/scatter_rows_add
    buffer/min
    buffer/max
    buffer/mod
    # maxpool2d.comp has the FP16 packing path and ShaderKeys/shader_map
    # already declare the buffer fp16 variant; without this entry an fp16
    # buffer MaxPool2d (VKOP_BUFFER_BACKEND=1) had no key to resolve.
    buffer/maxpool2d
    # buffer/nms.comp reads both inputs through BUF_LOAD, so -DFP16 is the
    # same kernel over packed half2 words. The image NMS handles fp16 through
    # the image format; this is the buffer side of that, and without it an
    # fp16 tensor would be walked as fp32 words.
    buffer/nms
    # buffer/convtranspose.comp stores float16_t directly under -DFP16 (one
    # thread per output element, so there is no shared-word race and no pack
    # pass) and accumulates in fp32. Without this entry an fp16 ConvTranspose
    # would walk half-typed storage as fp32 words.
    buffer/convtranspose
    # buffer/clip.comp is the same kernel over packed half2 words under -DFP16
    # (one thread per uint word), and Clip's buffer op picks the build from the
    # tensor dtype. Without this entry an fp16 Clip would run the fp32 module
    # over half-typed storage.
    buffer/clip
    # buffer/instance_norm.comp reads x through BUF_LOAD and writes one packed
    # half2 WORD per thread, so -DFP16 is the same kernel over half2 words
    # (accumulation stays fp32 in both builds). ONNX InstanceNormalization is
    # what nn.GroupNorm exports to, and its tensors follow the graph's dtype.
    buffer/instance_norm
    # buffer/pad.comp is a word mover over BUF_LOAD; the -DFP16 build reads and
    # writes packed half2 words (one thread per output word), and without it an
    # fp16 VAE activation would be padded as fp32 words.
    buffer/pad
    # Image kernels accumulate in fp32 (ACC types in the .comp), so the fp16
    # variant only changes the load/store width. The op picks the module from
    # the tensor dtype; a fp32 graph must never land on the fp16 module.
    image/add
    image/conv2d
    image/maxpool2d
    image/softmax
)
foreach(DUAL_NAME ${DUAL_FP16_SHADERS})
    string(REPLACE "/" "_" DUAL_BASE "${DUAL_NAME}")
    set(SPIRV_FILE_FP16 ${SPIRV_DIR}/${DUAL_BASE}_fp16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_FP16}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/${DUAL_NAME}.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_FP16} -DFP16
        DEPENDS ${SHADER_DIR}/${DUAL_NAME}.comp ${SHADER_INCLUDES}
        COMMENT "Compiling ${DUAL_NAME} (fp16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_FP16})

    # The bf16 build: the same 16-bit storage and 32-bit arithmetic, with
    # bf16's 8-bit exponent instead of fp16's 5. It exists because a model
    # whose activations legitimately exceed fp16's 65504 (MiniMax-H3's do:
    # hidden states ~4200, and a 14336-wide accumulation crosses the ceiling)
    # otherwise has no half-width storage at all. See the BF16 block in
    # shaders/common/buffer_common.comp -- it shadows the two pack/unpack
    # built-ins, so this is one define over the identical source, not a second
    # kernel.
    #
    # buffer/gather is excluded: its bf16 build is a DIFFERENT thing, keyed
    # `buffer_gather_bf16` / `buffer_gather_bf16_fp16` further down this file
    # with -DBF16_TABLE (a bf16 TABLE read as raw words, output in the
    # activation dtype). Compiling it again here with -DFP16 -DBF16 would
    # produce the same archive name, and that name already means the table
    # role -- `spv_to_archive` refuses the duplicate entry.
    if(NOT DUAL_NAME STREQUAL "buffer/gather")
    set(SPIRV_FILE_BF16 ${SPIRV_DIR}/${DUAL_BASE}_bf16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_BF16}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/${DUAL_NAME}.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_BF16} -DFP16 -DBF16
        DEPENDS ${SHADER_DIR}/${DUAL_NAME}.comp ${SHADER_INCLUDES}
        COMMENT "Compiling ${DUAL_NAME} (bf16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_BF16})
    endif()
endforeach()

# A second fp16 build of buffer/matmul.comp, entered through that file's
# -DW8_WIDE entry point (the int8/fp8 weight-only WIDE GEMV). Same source, same
# push-constant layout, so the two modules can never drift apart; SPIR-V DCE
# drops every other kernel from each build. It is a separate module because
# MoltenVK cannot compile that one kernel: as part of the general fp16 module its
# pipeline creation failed and took every buffer MatMul down with it (see the
# W8_WIDE entry in shaders/buffer/matmul.comp and MatMulBuffer::w8_wide_pipeline).
set(SPIRV_FILE_W8WIDE ${SPIRV_DIR}/buffer_matmul_w8_wide_fp16.spv)
add_custom_command(
    OUTPUT ${SPIRV_FILE_W8WIDE}
    COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
            -fshader-stage=compute -g --target-spv=spv1.3
            -o ${SPIRV_FILE_W8WIDE} -DFP16 -DW8_WIDE
    DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
    COMMENT "Compiling buffer/matmul (int8 weight-only WIDE, fp16) to SPIR-V"
)
list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_W8WIDE})

# The fp8 hardware-decode module (-DFP8_HW on buffer/matmul.comp). Compiled
# ONLY when this glslc can emit GL_EXT_float_e4m3, because the shader requires
# that extension and an older shaderc rejects the source outright. This is the
# shader-compiler half of the VK_EXT_shader_float8 story; the device half is a
# separate runtime gate in VulkanDevice::createFeatureDescriptors, and the two
# must agree -- the host builds the pipeline only when both are present.
#
# The probe writes an empty .comp that requires the extension and checks
# whether a .spv came out: glslc exits 0 even on a compile error (measured on
# shaderc 2023.8), so the exit code cannot be the signal.
set(VKOP_GLSLC_HAS_FLOAT8 FALSE)
if(VKOP_ENABLE_FLOAT8)
    set(_f8_probe_src ${CMAKE_CURRENT_BINARY_DIR}/glslc_float8_probe.comp)
    set(_f8_probe_out ${CMAKE_CURRENT_BINARY_DIR}/glslc_float8_probe.spv)
    file(WRITE ${_f8_probe_src}
        "#version 460\n"
        "#extension GL_EXT_float_e4m3 : require\n"
        "layout(local_size_x = 32) in;\n"
        "void main() {}\n")
    file(REMOVE ${_f8_probe_out})
    execute_process(
        COMMAND ${GLSLC_EXECUTABLE} -c ${_f8_probe_src}
                -fshader-stage=compute -o ${_f8_probe_out}
        OUTPUT_QUIET ERROR_QUIET)
    if(EXISTS ${_f8_probe_out})
        set(VKOP_GLSLC_HAS_FLOAT8 TRUE)
        message(STATUS "glslc accepts GL_EXT_float_e4m3: building the fp8 hardware-decode module")
    else()
        message(STATUS "glslc rejects GL_EXT_float_e4m3 (shaderc too old): "
                       "the fp8 hardware-decode module is NOT built; fp8 weights "
                       "keep the software decode. Use a Vulkan SDK >= 1.4.321.")
    endif()

    # The fp8 COOPERATIVE-MATRIX module needs more than GL_EXT_float_e4m3: it
    # also needs GL_KHR_cooperative_matrix to accept an fp8 element type, and
    # the two together are what shaderc only learned in 2026.x. Probing the
    # real kernel is the only honest test -- a stub can satisfy the storage
    # extension and still fail on the coopmat operand types, and glslc exits 0
    # either way.
    if(VKOP_GLSLC_HAS_FLOAT8)
        # The output name carries a run-unique suffix and is removed first.
        # Both matter: glslc EXITS 0 AFTER PRINTING A COMPILE ERROR and leaves
        # whatever file was already at -o in place (measured: a stale
        # /tmp/probe.spv dated weeks earlier made this probe report "accepts
        # fp8 cooperative matrices" while the real compile printed "extension
        # not supported"). The existence test is only sound if the file cannot
        # have survived from an earlier run.
        string(RANDOM LENGTH 8 _f8_cm_rand)
        set(_f8_cm_probe_out
            ${CMAKE_CURRENT_BINARY_DIR}/glslc_float8_coopmat_probe_${_f8_cm_rand}.spv)
        file(REMOVE ${_f8_cm_probe_out})
        execute_process(
            COMMAND ${GLSLC_EXECUTABLE} -c
                    ${SHADER_DIR}/buffer/matmul_coop_fp8.comp
                    -fshader-stage=compute --target-env=vulkan1.3
                    -o ${_f8_cm_probe_out}
            OUTPUT_QUIET ERROR_QUIET)
        if(EXISTS ${_f8_cm_probe_out})
            set(VKOP_GLSLC_HAS_FLOAT8_COOPMAT TRUE)
            message(STATUS "glslc accepts fp8 cooperative matrices: building "
                           "the fp8x fp8 MatMul module")
        else()
            message(STATUS "glslc accepts fp8 storage but NOT fp8 cooperative "
                           "matrices: the fp8a8 MatMul is NOT built")
        endif()
        file(REMOVE ${_f8_cm_probe_out})
    endif()
endif()

# The packed 4x8 integer-dot-product module (-DDP4A on buffer/matmul.comp).
# Same shape of gate as the float8 one above, for the same reason:
# OpCapability DotProduct is module-level, so the kernel cannot ride in the
# general module -- a device that never enabled
# VK_KHR_shader_integer_dot_product rejects the WHOLE module at
# vkCreateComputePipelines, which would take every buffer MatMul down with it.
#
# Two independent things have to line up and they are checked in different
# places. The SHADER COMPILER half is here: GLSL_EXT_integer_dot_product (the
# only spelling glslang accepts -- not GL_KHR_..., not GL_EXT_shader_...) and
# dotPacked4x8EXT were added to shaderc after 2023.8, so the system glslc on a
# 1.3.275 SDK rejects the source outright. The DEVICE half is the host gate
# (DeviceTraits::integer_dot_product_packed, set from
# integerDotProduct4x8BitPackedSignedAccelerated in VulkanDevice), and the two
# must agree: the model only carries this key when the archive has it, and the
# host only builds the pipeline when the device advertises the feature.
#
# Probe mechanics copied from the float8 block: glslc exits 0 even when the
# compile fails, so the .spv's existence is the signal, not the exit code. The
# probe uses the same two-argument dotPacked4x8EXT the kernel calls, so it
# cannot pass on an extension that is present but does not expose that form.
set(VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT FALSE)
set(_dp4a_probe_src ${CMAKE_CURRENT_BINARY_DIR}/glslc_dp4a_probe.comp)
set(_dp4a_probe_out ${CMAKE_CURRENT_BINARY_DIR}/glslc_dp4a_probe.spv)
file(WRITE ${_dp4a_probe_src}
    "#version 450\n"
    "#extension GL_EXT_integer_dot_product : require\n"
    "layout(local_size_x = 32) in;\n"
    "layout(set = 0, binding = 0) readonly buffer A { uint d[]; } a;\n"
    "layout(set = 0, binding = 1) buffer B { int d[]; } b;\n"
    "void main() {\n"
    "  uint i = gl_GlobalInvocationID.x;\n"
    "  b.d[i] = dotPacked4x8EXT(int(a.d[i]), int(a.d[i + 1]));\n"
    "}\n")
file(REMOVE ${_dp4a_probe_out})
execute_process(
    COMMAND ${GLSLC_EXECUTABLE} -c ${_dp4a_probe_src}
            -fshader-stage=compute -o ${_dp4a_probe_out}
    OUTPUT_QUIET ERROR_QUIET)
if(EXISTS ${_dp4a_probe_out})
    set(VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT TRUE)
    message(STATUS "glslc accepts GL_EXT_integer_dot_product: building the "
                   "DP4A int8 GEMV module")
else()
    message(STATUS "glslc rejects GL_EXT_integer_dot_product (shaderc too "
                   "old): the DP4A int8 GEMV module is NOT built and "
                   "VKOP_DP4A is a no-op. Use a Vulkan SDK >= 1.4.321.")
endif()

if(VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT)
    # One module. Both weight layouts are branches inside the same entry
    # point (uPC.transB), exactly as the byte split-K GEMV does it in the
    # general module, so one archive key covers both -- the host has one
    # pipeline and does not have to pick a key per layout.
    set(SPIRV_FILE_DP4A ${SPIRV_DIR}/buffer_matmul_ksplit_w8a8_dp4a.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_DP4A}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_DP4A} -DFP16 -DDP4A
        DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul (DP4A int8 GEMV, fp16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_DP4A})

    # The prefill half: the same -DDP4A source with the tiled entry selected.
    # A second archive key for the same module-level reason as the GEMV build
    # (OpCapability DotProduct), and because the two entry points must never
    # share a pipeline: the GEMV's launch geometry is (column quads, rows) while
    # the tile's is (n/64, m/64, batch). The host probes this one separately and
    # keeps VKOP_DP4A opt-in for both.
    set(SPIRV_FILE_DP4A_TILED ${SPIRV_DIR}/buffer_matmul_dp4a_tiled_fp16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_DP4A_TILED}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_DP4A_TILED} -DFP16 -DDP4A -DDP4A_TILED
        DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul (DP4A int8 tiled, fp16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_DP4A_TILED})

    # The 32-k stage of the 64-row tile. Same source and launch; only the stage
    # size (and therefore the shared layout) differs. Built separately because
    # that choice is a device property (DeviceProfile::dp4a_ktile32) and must
    # not be baked into the module every device shares.
    set(SPIRV_FILE_DP4A_TILED32 ${SPIRV_DIR}/buffer_matmul_dp4a_tiled32_fp16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_DP4A_TILED32}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_DP4A_TILED32} -DFP16 -DDP4A -DDP4A_TILED -DDP4A_K32
        DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul (DP4A int8 tiled, 32-k stage) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_DP4A_TILED32})

    # 128x64 double-buffered form of the same prefill tile: half the weight
    # re-reads in M and one barrier per K step. Same capability trap, separate
    # launch geometry (n/64, m/128, batch).
    set(SPIRV_FILE_DP4A_TILED2 ${SPIRV_DIR}/buffer_matmul_dp4a_tiled2_fp16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_DP4A_TILED2}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_DP4A_TILED2} -DFP16 -DDP4A -DDP4A_TILED2
        DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul (DP4A int8 tiled2, fp16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_DP4A_TILED2})
endif()

if(VKOP_GLSLC_HAS_FLOAT8)
    # Two builds, one per entry point the host can select: the general fp16
    # module and the WIDE GEMV one. Same -DW8_WIDE split as the software
    # modules above, so the hardware decode reaches the path that actually runs
    # at decode time (ksplit_w8wide) and not just the fallback.
    set(SPIRV_FILE_F8 ${SPIRV_DIR}/buffer_matmul_fp8_hw_fp16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_F8}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_F8} -DFP16 -DFP8_HW
        DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul (fp8 hardware decode, fp16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_F8})

    set(SPIRV_FILE_F8_WIDE ${SPIRV_DIR}/buffer_matmul_w8_wide_fp8_hw_fp16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_F8_WIDE}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_F8_WIDE} -DFP16 -DW8_WIDE -DFP8_HW
        DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul (fp8 hardware decode, WIDE, fp16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_F8_WIDE})

    # The Conv2d fp8 hardware-decode module, in the two builds the op selects
    # between (fp32 and fp16 output). Same -DFP8_HW treatment as matmul: a
    # separate module because OpCapability Float8EXT is module-wide.
    set(SPIRV_FILE_CONV_F8 ${SPIRV_DIR}/buffer_conv2d_fp8_hw.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_CONV_F8}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/conv2d.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_CONV_F8} -DFP8_HW
        DEPENDS ${SHADER_DIR}/buffer/conv2d.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/conv2d (fp8 hardware decode) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_CONV_F8})

    set(SPIRV_FILE_CONV_F8_FP16 ${SPIRV_DIR}/buffer_conv2d_fp8_hw_fp16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_CONV_F8_FP16}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/conv2d.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_CONV_F8_FP16} -DFP16 -DFP8_HW
        DEPENDS ${SHADER_DIR}/buffer/conv2d.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/conv2d (fp8 hardware decode, fp16) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_CONV_F8_FP16})
endif()

# The coopVecMatMul fp16 GEMV (shaders/coopvec/matmul_coopvec.comp).
# OpCapability CooperativeVectorNV is module-wide, so the kernel is its own
# module and can only be BUILT when this glslc knows GL_NV_cooperative_vector
# (shaderc <= 2023.8 rejects the source outright). Same gate shape as the float8
# and dp4a blocks above: glslc exits 0 even on a compile error, so the .spv's
# existence is the signal, not the exit code. The probe uses the exact
# float16_t-matrix + F16-interpretation form the kernel does, so it cannot pass
# on an extension that is present but lacks the overload.
#
# The runtime half is a separate gate: DeviceTraits::cooperative_vector /
# coopvec_fp8 (see vulkan/VulkanDevice). The host only builds the pipeline when
# both the archive key and the device capability are present.
set(VKOP_GLSLC_HAS_COOPVEC FALSE)
if(VKOP_ENABLE_COOPVEC)
    set(_cv_probe_src ${CMAKE_CURRENT_BINARY_DIR}/glslc_coopvec_probe.comp)
    set(_cv_probe_out ${CMAKE_CURRENT_BINARY_DIR}/glslc_coopvec_probe.spv)
    file(WRITE ${_cv_probe_src}
        "#version 460\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n"
        "#extension GL_NV_cooperative_vector : require\n"
        "layout(local_size_x = 32) in;\n"
        "layout(set=0,binding=0) writeonly buffer O { float16_t o[]; } ob;\n"
        "layout(set=0,binding=1) readonly buffer A { float16_t a[]; } ab;\n"
        "layout(set=0,binding=2) readonly buffer W { float16_t w[]; } wb;\n"
        "void main() {\n"
        "  coopvecNV<float16_t,16> v; coopVecLoadNV(v, ab.a, uint(0));\n"
        "  coopvecNV<float16_t,16> t;\n"
        "  coopVecMatMulNV(t, v, gl_ComponentTypeFloat16NV, wb.w, uint(0),\n"
        "                  gl_ComponentTypeFloat16NV, 16u, 16u,\n"
        "                  gl_CooperativeVectorMatrixLayoutRowMajorNV, false,\n"
        "                  32u);\n"
        "  coopVecStoreNV(t, ob.o, uint(0));\n"
        "}\n")
    file(REMOVE ${_cv_probe_out})
    execute_process(
        COMMAND ${GLSLC_EXECUTABLE} -c ${_cv_probe_src}
                -fshader-stage=compute --target-spv=spv1.3 -o ${_cv_probe_out}
        OUTPUT_QUIET ERROR_QUIET)
    if(EXISTS ${_cv_probe_out})
        set(VKOP_GLSLC_HAS_COOPVEC TRUE)
        message(STATUS "glslc accepts GL_NV_cooperative_vector: building the "
                       "coopvec fp16 GEMV module")
    else()
        message(STATUS "glslc rejects GL_NV_cooperative_vector (shaderc too "
                       "old): the coopvec fp16 GEMV module is NOT built. Use a "
                       "Vulkan SDK >= 1.4.363.")
    endif()
endif()

if(VKOP_GLSLC_HAS_COOPVEC)
    set(SPIRV_FILE_COOPVEC ${SPIRV_DIR}/coopvec_matmul_coopvec.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_COOPVEC}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/coopvec/matmul_coopvec.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -o ${SPIRV_FILE_COOPVEC}
        DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec.comp
        COMMENT "Compiling coopvec/matmul_coopvec (fp16 GEMV) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_COOPVEC})
endif()

# The coopvec shared-matrix VMM (shaders/coopvec/matmul_coopvec_vmm.comp). Same
# glslc gate as the GEMV module above -- it needs GL_NV_cooperative_vector too.
# Its own module for two reasons: OpCapability CooperativeVectorNV is
# module-wide, and this kernel has a different descriptor contract (7 bindings,
# the op's own layout) from the probe GEMV (4 bindings).
#
# Three rungs: the same source compiled at M_BLK = base (32) / mid (64) / wide
# (128), each its own archive key. The selector widens the tile per shape from
# the device profile's ladder thresholds (core::coopvec_mblk_rung). The base is
# the fallback every gated shape can take; the wider pair only ever wins where
# N is a multiple of the rung.
if(VKOP_GLSLC_HAS_COOPVEC)
    set(SPIRV_FILE_COOPVEC_VMM ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_COOPVEC_VMM}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/coopvec/matmul_coopvec_vmm.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -DM_BLK=${VKOP_COOPVEC_MBLK} -DK_BLK=${VKOP_COOPVEC_KBLK}
                -o ${SPIRV_FILE_COOPVEC_VMM}
        DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec_vmm.comp
        COMMENT "Compiling coopvec/matmul_coopvec_vmm (shared-matrix VMM) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_COOPVEC_VMM})

    set(SPIRV_FILE_COOPVEC_VMM_MID ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_m64.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_COOPVEC_VMM_MID}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/coopvec/matmul_coopvec_vmm.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -DM_BLK=${VKOP_COOPVEC_MBLK_MID} -DK_BLK=${VKOP_COOPVEC_KBLK}
                -o ${SPIRV_FILE_COOPVEC_VMM_MID}
        DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec_vmm.comp
        COMMENT "Compiling coopvec/matmul_coopvec_vmm (mid rung M_BLK=${VKOP_COOPVEC_MBLK_MID}) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_COOPVEC_VMM_MID})

    set(SPIRV_FILE_COOPVEC_VMM_WIDE ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_m128.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_COOPVEC_VMM_WIDE}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/coopvec/matmul_coopvec_vmm.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -DM_BLK=${VKOP_COOPVEC_MBLK_WIDE} -DK_BLK=${VKOP_COOPVEC_KBLK}
                -o ${SPIRV_FILE_COOPVEC_VMM_WIDE}
        DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec_vmm.comp
        COMMENT "Compiling coopvec/matmul_coopvec_vmm (wide rung M_BLK=${VKOP_COOPVEC_MBLK_WIDE}) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_COOPVEC_VMM_WIDE})

    # The SwiGLU-folded sibling (shaders/coopvec/matmul_coopvec_vmm_swiglu.comp):
    # same geometry and the same M_BLK ladder, but it computes the gate/up pair
    # in one dispatch and stores silu(gate)*up. It reads the converter's
    # existing interleaved [2*N_up, K] weight, so it shares the VMM's ABI (7
    # storage bindings, GpuMatMulParam). M_OUT_BLK is M_BLK/2 -- the number of
    # output columns one M_BLK-row band produces -- and must be passed
    # explicitly because a coopvecNV template argument cannot be an expression.
    set(SPIRV_FILE_COOPVEC_SWIGLU ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_swiglu.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_COOPVEC_SWIGLU}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_swiglu.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -DM_BLK=${VKOP_COOPVEC_MBLK}
                -DM_OUT_BLK=${VKOP_COOPVEC_SWIGLU_OUT}
                -DK_BLK=${VKOP_COOPVEC_KBLK}
                -o ${SPIRV_FILE_COOPVEC_SWIGLU}
        DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_swiglu.comp
        COMMENT "Compiling coopvec/matmul_coopvec_vmm_swiglu (swiglu VMM) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_COOPVEC_SWIGLU})

    set(SPIRV_FILE_COOPVEC_SWIGLU_MID
        ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_swiglu_m64.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_COOPVEC_SWIGLU_MID}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_swiglu.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -DM_BLK=${VKOP_COOPVEC_MBLK_MID}
                -DM_OUT_BLK=${VKOP_COOPVEC_SWIGLU_OUT_MID}
                -DK_BLK=${VKOP_COOPVEC_KBLK}
                -o ${SPIRV_FILE_COOPVEC_SWIGLU_MID}
        DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_swiglu.comp
        COMMENT "Compiling coopvec/matmul_coopvec_vmm_swiglu (mid rung) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_COOPVEC_SWIGLU_MID})

    set(SPIRV_FILE_COOPVEC_SWIGLU_WIDE
        ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_swiglu_m128.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_COOPVEC_SWIGLU_WIDE}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_swiglu.comp
                -fshader-stage=compute -g --target-spv=spv1.3
                -DM_BLK=${VKOP_COOPVEC_MBLK_WIDE}
                -DM_OUT_BLK=${VKOP_COOPVEC_SWIGLU_OUT_WIDE}
                -DK_BLK=${VKOP_COOPVEC_KBLK}
                -o ${SPIRV_FILE_COOPVEC_SWIGLU_WIDE}
        DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_swiglu.comp
        COMMENT "Compiling coopvec/matmul_coopvec_vmm_swiglu (wide rung) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_COOPVEC_SWIGLU_WIDE})

    # The int8 W8A8 VMM: the shared-matrix geometry at int8 precision, with the
    # fp16 activation quantized per output row in the kernel and the int8
    # weight's per-column scale applied in a fp32 epilogue (fp16 output, no
    # scratch/pack -- unlike coopmat_i8). Six modules: three M_BLK rungs times
    # two weight layouts. W_KN=0 reads the [N, K] transB=1 row-major form;
    # W_KN=2 reads the converter's [K, N] transB=0 payload as an N x K
    # COLUMN-MAJOR matrix, which is the layout byte weights actually ship in
    # (optimizer.py KnWeightLayout). transpose=true + RowMajor is spec-illegal,
    # so column-major is the only way to reach [K, N].
    foreach(_w8a8_rung "MBLK;0" "MID;1" "WIDE;2")
        list(GET _w8a8_rung 0 _rung_name)
        list(GET _w8a8_rung 1 _rung_idx)
        if(_rung_idx EQUAL 0)
            set(_mb ${VKOP_COOPVEC_MBLK})
            set(_suf "")
        elseif(_rung_idx EQUAL 1)
            set(_mb ${VKOP_COOPVEC_MBLK_MID})
            set(_suf "_m64")
        else()
            set(_mb ${VKOP_COOPVEC_MBLK_WIDE})
            set(_suf "_m128")
        endif()
        foreach(_kn "row;0" "kn;2")
            list(GET _kn 0 _kn_name)
            list(GET _kn 1 _kn_val)
            if(_kn_val EQUAL 0)
                set(_kn_suf "")
            else()
                set(_kn_suf "_kn")
            endif()
            set(_w8a8_out
                ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}${_suf}.spv)
            add_custom_command(
                OUTPUT ${_w8a8_out}
                COMMAND ${GLSLC_EXECUTABLE} -c
                        ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_w8a8.comp
                        -fshader-stage=compute -g --target-spv=spv1.3
                        -DM_BLK=${_mb} -DK_BLK=${VKOP_COOPVEC_KBLK}
                        -DW_KN=${_kn_val}
                        -o ${_w8a8_out}
                DEPENDS ${SHADER_DIR}/coopvec/matmul_coopvec_vmm_w8a8.comp
                COMMENT "Compiling coopvec/matmul_coopvec_vmm_w8a8 (${_kn_name} ${_rung_name}) to SPIR-V"
            )
            list(APPEND SPIRV_OUTPUTS ${_w8a8_out})
        endforeach()
    endforeach()
endif()

# Two 512-lane split-K builds of buffer/matmul.comp (VKOP_KSPLIT512=1 host
# switch): the ksplit-only general module and the int8 WIDE module. Same source
# and push constants as the 256-lane builds; only local_size (32x16), the
# KS_LANES slice depth and the entry differ. Host probes each key and falls
# back to the 256-lane pipeline where the driver or the model archive refuses.
set(SPIRV_FILE_KS512 ${SPIRV_DIR}/buffer_matmul_ksplit512_fp16.spv)
add_custom_command(
    OUTPUT ${SPIRV_FILE_KS512}
    COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
            -fshader-stage=compute -g --target-spv=spv1.3
            -o ${SPIRV_FILE_KS512} -DFP16 -DKSPLIT512
    DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
    COMMENT "Compiling buffer/matmul (512-lane ksplit, fp16) to SPIR-V"
)
list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_KS512})
set(SPIRV_FILE_KS512_W8WIDE ${SPIRV_DIR}/buffer_matmul_ksplit512_w8_wide_fp16.spv)
add_custom_command(
    OUTPUT ${SPIRV_FILE_KS512_W8WIDE}
    COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
            -fshader-stage=compute -g --target-spv=spv1.3
            -o ${SPIRV_FILE_KS512_W8WIDE} -DFP16 -DW8_WIDE -DKSPLIT512
    DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
    COMMENT "Compiling buffer/matmul (512-lane int8 WIDE, fp16) to SPIR-V"
)
list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_KS512_W8WIDE})

# The tile-split-K pair for matmul16_tiled: one source, two modules. A K-range
# carried across workgroups needs a fold pass, and a pipeline binds exactly one
# entry point, so the same .comp is built twice - the deposit pass
# (-DTILED_KS_SPLIT) and the fold pass (-DTILED_KS_FOLD). The host dispatches
# split then fold with a storage barrier between them (MatMulBuffer::
# ks_split_pipeline / ks_fold_pipeline); either module missing leaves the plain
# per-tile kernel in charge.
set(SPIRV_FILE_KS_SPLIT ${SPIRV_DIR}/buffer_matmul_tiled_ks_split_fp16.spv)
add_custom_command(
    OUTPUT ${SPIRV_FILE_KS_SPLIT}
    COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
            -fshader-stage=compute -g --target-spv=spv1.3
            -o ${SPIRV_FILE_KS_SPLIT} -DFP16 -DTILED_KS_SPLIT
    DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
    COMMENT "Compiling buffer/matmul (tiled tile-split-K deposit, fp16) to SPIR-V"
)
list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_KS_SPLIT})
set(SPIRV_FILE_KS_FOLD ${SPIRV_DIR}/buffer_matmul_tiled_ks_fold_fp16.spv)
add_custom_command(
    OUTPUT ${SPIRV_FILE_KS_FOLD}
    COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul.comp
            -fshader-stage=compute -g --target-spv=spv1.3
            -o ${SPIRV_FILE_KS_FOLD} -DFP16 -DTILED_KS_FOLD
    DEPENDS ${SHADER_DIR}/buffer/matmul.comp ${SHADER_INCLUDES}
    COMMENT "Compiling buffer/matmul (tiled tile-split-K fold, fp16) to SPIR-V"
)
list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_KS_FOLD})

# The SwiGLU down-projection fold (-DDOWN_ACT): one MatMul that absorbs the
# gate and up projections and their elementwise glue, so the M*N_up activation
# never reaches memory. A module of its own for the same reason W8_WIDE is --
# the fold needs two descriptors no other build declares, and a separate module
# keeps the shared fp16 pipeline untouched if a driver refuses it. Missing key
# => MatMulBuffer::down_act_pipeline yields nothing and the op falls back to the
# three standalone GEMMs.
# Two keys from one source. DA_M1_ONLY trims the multi-row tile walk, which
# every M==1 dispatch skips anyway; carrying it in the module the decode fold
# runs measured 4.2 ms/step slower (2026-11-05), so the decode key is built
# without it and the host routes M>1 to the _multi key.
set(SPIRV_FILE_DOWN_ACT ${SPIRV_DIR}/buffer_matmul_down_act_fp16.spv)
add_custom_command(
    OUTPUT ${SPIRV_FILE_DOWN_ACT}
    COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/buffer/matmul_down_act.comp
            -fshader-stage=compute -g --target-spv=spv1.3 -DDA_M1_ONLY
            -o ${SPIRV_FILE_DOWN_ACT}
    DEPENDS ${SHADER_DIR}/buffer/matmul_down_act.comp ${SHADER_INCLUDES}
    COMMENT "Compiling buffer/matmul_down_act (SwiGLU fold, M==1) to SPIR-V"
)
list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_DOWN_ACT})

# Extra SPIR-V builds of one shader source under explicit archive keys. The
# host resolves these by the same key it sees in the executable (MatMul's
# coopmat shapes and geometries, see MatMulBuffer::build_coop_pipeline and
# coop_geo_pipeline); the keys cannot be folder-derived because several modules
# come from the same .comp. A macro, not a function, so the SPIRV_OUTPUTS and
# VARIANT_* appends land in this directory's scope and reach the archive below.
macro(vkop_shader_variant KEY SOURCE)
    set(SPIRV_FILE_VARIANT ${SPIRV_DIR}/${KEY}.spv)
    # --target-env=vulkan1.1, not --target-spv=spv1.3: both select SPIR-V 1.3,
    # but the bare-version spelling implies a Vulkan 1.0 environment, and
    # shaderc's optimizer then rejects the 1.3 module it just produced
    # ("Invalid SPIR-V binary version 1.3 for target environment SPIR-V 1.0").
    # Verified byte-identical on seven shaders apart from one OpModuleProcessed
    # string, so the environment form costs nothing and lets -O work anywhere.
    add_custom_command(
        OUTPUT ${SPIRV_FILE_VARIANT}
        COMMAND ${GLSLC_EXECUTABLE} -c ${SHADER_DIR}/${SOURCE}.comp
                -fshader-stage=compute -g --target-env=vulkan1.1
                -o ${SPIRV_FILE_VARIANT} ${ARGN}
        DEPENDS ${SHADER_DIR}/${SOURCE}.comp ${SHADER_INCLUDES}
        COMMENT "Compiling ${SOURCE} (${KEY}) to SPIR-V"
    )
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_VARIANT})
    list(APPEND VARIANT_SPV_KEYS ${KEY})
    list(APPEND VARIANT_SPV_FILES ${SPIRV_FILE_VARIANT})
endmacro()

# Group-wise 4-bit weight MatMul whose dequantization runs inside the
# cooperative-matrix load (shaders/buffer/matmul_decode_vec_w4.comp).
#
# It needs GL_NV_cooperative_matrix2 AND GL_NV_cooperative_matrix_decode_vector,
# both of which the generic loop's --target-spv=spv1.3 rejects outright, so it
# is excluded from SHADER_FILES above and built here. The probe compiles the
# real kernel (not a stub): as with the float8 / dp4a / coopvec / cm2 blocks,
# glslc exits 0 on a compile error, so the .spv's existence is the signal.
#
# MEASURED RESULT (b3, RTX 4000 Ada, driver 620.73.04): the direct form (decode
# into the fp16 UseB fragment, scales staged in shared) is CORRECT and beats the
# cm2 fp16-WEIGHT GEMM while reading 1/4 the weight bytes -- 4096x4096 m=64:
# 208 us vs 219 us. That is NOT the comparison that decides routing, and the
# one that does has since been run: against the shipped kq4 route
# (matmul_lowbit_coop) on identical weight bytes the direct form LOSES on every
# shape, 0.44-0.78x -- so kq4 must NOT route through decode_vector. See the
# probe header for the table. The driver declines DecodeVectorFunc (legal per
# the extension -- the scalar per-element callback does the work, and 208 us is
# that fallback's cost). No runtime route selects these
# keys yet; they are for tools/probes/decode_vec_probe and the A/B. Gated ON
# like the float8 / dp4a / coopvec / cm2 blocks so every build re-checks the
# toolchain and keeps the keys packed; switch this OFF to drop them.
option(VKOP_ENABLE_DECODE_VEC "Build the NV cooperative-matrix decode-vector MatMul" ON)
set(VKOP_GLSLC_HAS_DECODE_VEC FALSE)
if(VKOP_ENABLE_DECODE_VEC)
    set(_dv_probe_out ${CMAKE_CURRENT_BINARY_DIR}/glslc_decode_vec_probe.spv)
    file(REMOVE ${_dv_probe_out})
    execute_process(
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/matmul_decode_vec_w4.comp
                -fshader-stage=compute --target-env=vulkan1.3
                -o ${_dv_probe_out}
        OUTPUT_QUIET ERROR_QUIET)
    if(EXISTS ${_dv_probe_out})
        set(VKOP_GLSLC_HAS_DECODE_VEC TRUE)
        message(STATUS "glslc accepts GL_NV_cooperative_matrix_decode_vector: "
                       "building the decode-vector kq4 MatMul")
    else()
        message(STATUS "glslc rejects GL_NV_cooperative_matrix_decode_vector: "
                       "the decode-vector kq4 MatMul is NOT built")
    endif()
endif()

# The decode-vector kq4 MatMul builds (see the capability probe above). The
# DIRECT build (STAGE_B 0) decodes straight into the fp16 UseB fragment -- the
# fastest form, correct on the measured driver. The _staged build (STAGE_B 1)
# routes the decode through an fp32 accumulator and shared memory: a cross
# check with the same answer, slower. Written out rather than through
# vkop_shader_variant because that macro pins --target-spv=spv1.3, which glslc
# honours over --target-env and which rejects both extensions.
if(VKOP_GLSLC_HAS_DECODE_VEC)
    set(SPIRV_FILE_DECODE_VEC ${SPIRV_DIR}/buffer_matmul_decode_vec_w4.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_DECODE_VEC}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/matmul_decode_vec_w4.comp
                -fshader-stage=compute --target-env=vulkan1.3
                -DSTAGE_B=0 -DVEC_DECODE=1
                -o ${SPIRV_FILE_DECODE_VEC}
        DEPENDS ${SHADER_DIR}/buffer/matmul_decode_vec_w4.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul_decode_vec_w4 (decode_vector, direct) to SPIR-V")
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_DECODE_VEC})

    set(SPIRV_FILE_DECODE_VEC_STAGED
        ${SPIRV_DIR}/buffer_matmul_decode_vec_w4_staged.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_DECODE_VEC_STAGED}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/matmul_decode_vec_w4.comp
                -fshader-stage=compute --target-env=vulkan1.3
                -DSTAGE_B=1 -DVEC_DECODE=0
                -o ${SPIRV_FILE_DECODE_VEC_STAGED}
        DEPENDS ${SHADER_DIR}/buffer/matmul_decode_vec_w4.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul_decode_vec_w4 (decode_vector, staged) to SPIR-V")
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_DECODE_VEC_STAGED})
endif()

# Probe the actual shader, not just the extension directive: older glslc can
# accept a directive yet cannot emit BFloat16CooperativeMatrixKHR.
set(_bf16_coop_probe ${CMAKE_CURRENT_BINARY_DIR}/bf16_coop_probe.spv)
file(REMOVE ${_bf16_coop_probe})
execute_process(
    COMMAND ${GLSLC_EXECUTABLE} -c
            ${SHADER_DIR}/buffer/matmul_bf16_w4_coop.comp
            --target-env=vulkan1.3 -o ${_bf16_coop_probe}
    RESULT_VARIABLE _bf16_coop_result OUTPUT_QUIET ERROR_QUIET)
if(_bf16_coop_result EQUAL 0 AND EXISTS ${_bf16_coop_probe})
    # The BF16 x int4 MatMul kernel. Its original 32x32 workgroup block (SG 2x2
    # ACC 1x1) is the shipped build: a larger 64x64 block (SG 2x2 ACC 2x2) was
    # measured and is SLOWER in-graph on the 1080p DiT shapes (141.0 s vs
    # 133.5-134.4 s over the 318 MatMuls, two interleaved rounds), and a
    # rewritten 64-deep-K kernel with the same 32x32 footprint was slower still
    # (168.8 s). So the block size is not the lever here that the traffic model
    # suggested: A and B are served from L2, not DRAM.
    vkop_shader_variant(buffer_matmul_bf16_w4_coop
                        buffer/matmul_bf16_w4_coop --target-env=vulkan1.3 -O)
    # The BF16 cooperative-matrix flash Attention shares the compiler gate (it
    # needs the same BFloat16CooperativeMatrixKHR emission and GL_EXT_bfloat16
    # inside a coopmat). Its own probe reuses the verdict above, since it would
    # fail for exactly the same reason an older shaderc fails the MatMul.
    vkop_shader_variant(buffer_attention_flash_bf16_coop
                        buffer/attention_flash_bf16_coop
                        --target-env=vulkan1.3 -O)
    # Query-row tile BR=128 (8 subgroups x 16 rows = 256 lanes) halves the
    # K/V DRAM traffic per query row on long prefill shapes. Only the shared
    # build exists at this tile: its pool is 41.5 KiB (2656 uvec4 with the
    # STR=17 pitch), inside the 48 KiB workgroup limit. BR=256 shared would
    # need 78 KiB and is not built.
    vkop_shader_variant(buffer_attention_flash_bf16_coop_br128
                        buffer/attention_flash_bf16_coop
                        --target-env=vulkan1.3 -O -DATTN_BR=128)
    # The SAME kernel with the in-fragment softmax (-DATTN_FRAG_SOFTMAX, see
    # shaders/common/attn_softmax.comp): the row max / exp2 / bf16 P convert run
    # on the accumulator fragments through VK_EXT_cooperative_matrix_maintenance1
    # instead of through shared. A separate key because the module's
    # OpCapability set is wider (reductions + perElement + conversions), which
    # the op gates on DeviceTraits::coopmat1_fragments; an archive without this
    # key costs the route, not the build, and the op falls back to the key
    # above. Probed on the real source, like its sibling: glslc exits 0 on a
    # compile error, so the .spv's existence is the signal.
    set(SPIRV_FILE_ATTN_FRAG
        ${SPIRV_DIR}/buffer_attention_flash_bf16_coop_frag.spv)
    # The probe writes to its OWN scratch path (a random name under the build
    # dir, like the float8/dp4a probes). Pointing it at SPIRV_FILE_ATTN_FRAG
    # used to leave the probe's UNOPTIMIZED, no-debug-info SPIR-V sitting at
    # the final artifact path: the build rule saw a fresh mtime and never
    # recompiled, and the shipped frag module was the probe output (56708 B,
    # 28160 B shared mem vs the -O build's 152900 B, 26112 B; 1.02x slower).
    string(RANDOM LENGTH 8 _attn_frag_rand)
    set(_attn_frag_probe_out
        ${CMAKE_CURRENT_BINARY_DIR}/glslc_attn_frag_probe_${_attn_frag_rand}.spv)
    file(REMOVE ${_attn_frag_probe_out})
    execute_process(
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/attention_flash_bf16_coop.comp
                -fshader-stage=compute --target-env=vulkan1.3
                -DATTN_FRAG_SOFTMAX -o ${_attn_frag_probe_out}
        RESULT_VARIABLE _attn_frag_result OUTPUT_QUIET ERROR_QUIET)
    if(_attn_frag_result EQUAL 0 AND EXISTS ${_attn_frag_probe_out})
        vkop_shader_variant(buffer_attention_flash_bf16_coop_frag
                            buffer/attention_flash_bf16_coop
                            --target-env=vulkan1.3 -O -DATTN_FRAG_SOFTMAX)
        # The fragment-softmax builds of the wider tiles. Both Q-stage 64 rows
        # per chunk: BR=128 in two chunks, BR=256 in four (pool is SCR_O +
        # NSUB*64, zero P/A scratch on this path).
        vkop_shader_variant(buffer_attention_flash_bf16_coop_frag_br128
                            buffer/attention_flash_bf16_coop
                            --target-env=vulkan1.3 -O -DATTN_FRAG_SOFTMAX
                            -DATTN_BR=128)
        vkop_shader_variant(buffer_attention_flash_bf16_coop_frag_br256
                            buffer/attention_flash_bf16_coop
                            --target-env=vulkan1.3 -O -DATTN_FRAG_SOFTMAX
                            -DATTN_BR=256)
        # BC=64 KV tile of the fragment build: the tile stages 64 K/V rows and
        # runs the BC=32 compute as two 32-column sub-steps (same live
        # fragments, half the per-tile barriers). Only the fragment build has
        # the shared-memory budget: pool is 2*64*17 + NSUB*64 uvec4 (38912 B
        # at BR=64, 43008 B at BR=128), inside 48 KiB; the shared-softmax path
        # is BC=32 only. Opt-in via bf16_bc=64 / VKOP_ATTN_BF16_BC=64; a
        # missing key falls back to BC=32.
        vkop_shader_variant(buffer_attention_flash_bf16_coop_frag_bc64
                            buffer/attention_flash_bf16_coop
                            --target-env=vulkan1.3 -O -DATTN_FRAG_SOFTMAX
                            -DATTN_BC=64)
        vkop_shader_variant(buffer_attention_flash_bf16_coop_frag_br128_bc64
                            buffer/attention_flash_bf16_coop
                            --target-env=vulkan1.3 -O -DATTN_FRAG_SOFTMAX
                            -DATTN_BR=128 -DATTN_BC=64)
    else()
        message(STATUS "glslc cannot emit GL_EXT_cooperative_matrix_maintenance1: "
                       "the in-fragment softmax Attention build is NOT made "
                       "(bf16 Attention keeps the shared-memory path)")
    endif()
endif()

# Legacy GL_NV_cooperative_matrix builds of the fp16 and int8 coopmat MatMuls
# (shaders/buffer/matmul_coop16.comp and matmul_coop_i8.comp under -DCOOP_NV).
# Pre-KHR drivers (NVIDIA L20 on 535.x) expose ONLY VK_NV_cooperative_matrix
# and SEGFAULT inside vkCreateComputePipelines on KHR-compiled coopmat SPIR-V,
# so these modules are a separate key family selected by the host when
# DeviceTraits::coopmat_nv is set. Probed on the real source: shaderc before
# ~2024 has no GL_NV_cooperative_matrix, and glslc exits 0 on a compile error,
# so the existence of a freshly removed output file is the signal (same shape
# as the float8/dp4a/coopvec probes above). Both descriptor and BDA twins ship
# because MatMul probes the _bda key when BDA is ready.
set(VKOP_GLSLC_HAS_NV_COOP FALSE)
string(RANDOM LENGTH 8 _nv_coop_rand)
set(_nv_coop_probe_out
    ${CMAKE_CURRENT_BINARY_DIR}/glslc_nv_coop_probe_${_nv_coop_rand}.spv)
file(REMOVE ${_nv_coop_probe_out})
execute_process(
    COMMAND ${GLSLC_EXECUTABLE} -c
            ${SHADER_DIR}/buffer/matmul_coop16.comp
            -fshader-stage=compute -g --target-env=vulkan1.1
            -DCOOP_NV -DCM=16 -DCN=16 -DCK=16 -o ${_nv_coop_probe_out}
    OUTPUT_QUIET ERROR_QUIET)
if(EXISTS ${_nv_coop_probe_out})
    file(REMOVE ${_nv_coop_probe_out})
    set(_nv_i8_probe_out
        ${CMAKE_CURRENT_BINARY_DIR}/glslc_nv_coop_i8_probe_${_nv_coop_rand}.spv)
    file(REMOVE ${_nv_i8_probe_out})
    execute_process(
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/matmul_coop_i8.comp
                -fshader-stage=compute -g --target-env=vulkan1.1
                -DCOOP_NV -DCM=16 -DCN=16 -DCK=32 -DCOOP_STRIDE_RUNTIME
                -o ${_nv_i8_probe_out}
        OUTPUT_QUIET ERROR_QUIET)
    if(EXISTS ${_nv_i8_probe_out})
        set(VKOP_GLSLC_HAS_NV_COOP TRUE)
        message(STATUS "glslc accepts GL_NV_cooperative_matrix: building the "
                       "legacy NV coopmat MatMul modules")
    else()
        message(STATUS "glslc accepts GL_NV_cooperative_matrix but NOT "
                       "GL_NV_integer_cooperative_matrix: the NV fp16/int8 "
                       "coopmat MatMul modules are NOT built")
    endif()
    file(REMOVE ${_nv_i8_probe_out})
else()
    message(STATUS "glslc rejects GL_NV_cooperative_matrix (shaderc too old): "
                   "the legacy NV coopmat MatMul modules are NOT built; "
                   "NV-only devices like L20 keep their non-coopmat routes")
endif()

if(VKOP_GLSLC_HAS_NV_COOP)
    # fp16 16x16x16 and 16x8x16, with descriptor / BDA twins. The shapes are
    # the ones the NV property table lists (16x16x16 I/O = 32x64 workgroup,
    # 16x8x16 = 32x32); no ACC geometry or SkLast build exists for NV.
    vkop_shader_variant(buffer_matmul_coop16_nv buffer/matmul_coop16
                        -DCOOP_NV -DCM=16 -DCN=16 -DCK=16)
    vkop_shader_variant(buffer_matmul_coop16_nv_bda buffer/matmul_coop16
                        -DCOOP_NV -DCM=16 -DCN=16 -DCK=16 -DBDA)
    vkop_shader_variant(buffer_matmul_coop16_16x8x16_nv buffer/matmul_coop16
                        -DCOOP_NV -DCM=16 -DCN=8 -DCK=16)
    vkop_shader_variant(buffer_matmul_coop16_16x8x16_nv_bda buffer/matmul_coop16
                        -DCOOP_NV -DCM=16 -DCN=8 -DCK=16 -DBDA)
    # SINT8 / UINT8 16x16x32, 16x8x32, 8x8x32. The NV property table lists
    # all three; the host picks the largest listed tile. Strides are
    # specialization constants like the KHR runtime-stride builds (the NV
    # coopMatLoad takes the same padded row stride; L20 measured 48/80).
    foreach(_nv_i8
            "buffer_matmul_coop_i8_nv|8|8"
            "buffer_matmul_coop_i8_16x16x32_nv|16|16"
            "buffer_matmul_coop_i8_16x8x32_nv|16|8")
        string(REPLACE "|" ";" _nv_i8_parts "${_nv_i8}")
        list(GET _nv_i8_parts 0 _nv_key)
        list(GET _nv_i8_parts 1 _nv_m)
        list(GET _nv_i8_parts 2 _nv_n)
        vkop_shader_variant(${_nv_key} buffer/matmul_coop_i8
                            -DCOOP_NV -DCM=${_nv_m} -DCN=${_nv_n} -DCK=32
                            -DCOOP_STRIDE_RUNTIME)
        vkop_shader_variant(${_nv_key}_bda buffer/matmul_coop_i8
                            -DCOOP_NV -DCM=${_nv_m} -DCN=${_nv_n} -DCK=32
                            -DCOOP_STRIDE_RUNTIME -DBDA)
        string(REPLACE "_coop_i8" "_coop_u8" _nv_u8_key "${_nv_key}")
        vkop_shader_variant(${_nv_u8_key} buffer/matmul_coop_i8
                            -DCOOP_NV -DIS_SIGNED=0 -DCM=${_nv_m} -DCN=${_nv_n}
                            -DCK=32 -DCOOP_STRIDE_RUNTIME)
        vkop_shader_variant(${_nv_u8_key}_bda buffer/matmul_coop_i8
                            -DCOOP_NV -DIS_SIGNED=0 -DCM=${_nv_m} -DCN=${_nv_n}
                            -DCK=32 -DCOOP_STRIDE_RUNTIME -DBDA)
    endforeach()
endif()

# VK_NV_cooperative_matrix2 MatMul (shaders/buffer/matmul_coop_i8_cm2.comp).
# Probed rather than assumed, for the same reason the bf16 block above is: a
# glslc that cannot emit GL_NV_cooperative_matrix2 fails the compile, and the
# module simply is not in the archive. The route's gate already requires the
# device to have both cm2 features and the op latches a missing key, so an
# archive without this costs the route, not the build.
#
# NOT vkop_shader_variant: that macro hardcodes --target-spv=spv1.3, and glslang
# rejects GL_NV_cooperative_matrix2 at that target ("not supported for current
# targeted SPIR-V version"). Same reason the coopvec modules use their own
# add_custom_command with --target-env=vulkan1.3, which is also why this file is
# excluded from the generic SHADER_FILES loop above.
set(SPIRV_FILE_CM2 ${SPIRV_DIR}/buffer_matmul_coop_i8_cm2.spv)
file(REMOVE ${SPIRV_FILE_CM2})
execute_process(
    COMMAND ${GLSLC_EXECUTABLE} -c
            ${SHADER_DIR}/buffer/matmul_coop_i8_cm2.comp
            -fshader-stage=compute --target-env=vulkan1.3
            -DWG_M=${VKOP_CM2_TILE_M} -DWG_N=${VKOP_CM2_TILE_N}
            -DWG_SIZE=${VKOP_CM2_WG_SIZE} -DKUNROLL=${VKOP_CM2_KUNROLL}
            -o ${SPIRV_FILE_CM2}
    RESULT_VARIABLE _cm2_result OUTPUT_QUIET ERROR_QUIET)
if(_cm2_result EQUAL 0 AND EXISTS ${SPIRV_FILE_CM2})
    # The tile is -D'd from the cache values above so the .spv and the C++ side
    # read the same numbers (see VKOP_CM2_TILE_M). CK is deliberately NOT one of
    # them: 32 is the only K granularity Ada lists for SINT8, the shader
    # #errors on any other, and the geometry gate checks the same constant.
    add_custom_command(
        OUTPUT ${SPIRV_FILE_CM2}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/matmul_coop_i8_cm2.comp
                -fshader-stage=compute --target-env=vulkan1.3
                -DWG_M=${VKOP_CM2_TILE_M} -DWG_N=${VKOP_CM2_TILE_N}
                -DWG_SIZE=${VKOP_CM2_WG_SIZE} -DKUNROLL=${VKOP_CM2_KUNROLL}
                -o ${SPIRV_FILE_CM2}
        DEPENDS ${SHADER_DIR}/buffer/matmul_coop_i8_cm2.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul_coop_i8_cm2 (cm2 int8) to SPIR-V")
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_CM2})

    # The fp16 build of the same kernel (-DF16W). A separate archive key
    # because the element type is part of the module: ET becomes float16_t and
    # CK drops to 16 (the K granularity the device lists for fp16, against 32
    # for SINT8). Same source, same epilogue shape -- fp16 operands already
    # carry real values, so the int8 build's per-tensor activation scale does
    # not apply and uPC.epi_scale is ignored there.
    set(SPIRV_FILE_CM2_F16 ${SPIRV_DIR}/buffer_matmul_coop_f16_cm2.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_CM2_F16}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/matmul_coop_i8_cm2.comp
                -fshader-stage=compute --target-env=vulkan1.3 -DF16W
                -DWG_M=${VKOP_CM2_TILE_M} -DWG_N=${VKOP_CM2_TILE_N}
                -DWG_SIZE=${VKOP_CM2_WG_SIZE} -DKUNROLL=${VKOP_CM2_KUNROLL}
                -o ${SPIRV_FILE_CM2_F16}
        DEPENDS ${SHADER_DIR}/buffer/matmul_coop_i8_cm2.comp ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/matmul_coop_i8_cm2 (cm2 fp16) to SPIR-V")
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_CM2_F16})
    # Latched for the archive block much further down, which runs after
    # ARCHIVE_ARGS is initialised and cannot re-run this probe.
    set(VKOP_GLSLC_HAS_CM2 TRUE)
else()
    set(VKOP_GLSLC_HAS_CM2 FALSE)
    message(STATUS "glslc cannot emit GL_NV_cooperative_matrix2 (too old): "
                   "the cm2 int8 MatMul module is NOT built. VKOP_CM2 then has "
                   "no module to select and prefill keeps the dp4a tile.")
endif()

# The tiled Attention's wide head-dim envelope (-DATTN_HD_MAX=256). Qwen3.5-27B
# has head_dim 256, and both the register output tile (o[][]) and the V stage
# (sV) are sized at compile time, so a wider head needs its own module rather
# than a runtime knob. The <=128 build above is left exactly as it was, so it
# keeps its smaller register and shared-memory footprint; a 128-wide model
# never loads this one. AttentionBuffer::flash_pipeline picks by head_dim.
vkop_shader_variant(buffer_attention_flash_fp16_hd256
                    buffer/attention_flash -DFP16 -DATTN_HD_MAX=256)
vkop_shader_variant(buffer_attention_flash_bf16_hd256
                    buffer/attention_flash -DFP16 -DBF16 -DATTN_HD_MAX=256)
# Opt-in SIMT build (-DATTN_FAST, VKOP_ATTN_FAST=1) that stages Q once per
# workgroup, double-buffers K, and replaces the sRow shared reductions with
# 16-lane subgroup shuffles. Kept as a separate module so the shipped kernel
# stays byte-for-byte identical until the A/B says otherwise; it needs 36.25 KB
# of shared memory, so the host only selects it on devices that advertise it.
vkop_shader_variant(buffer_attention_flash_fp16_fast
                    buffer/attention_flash -DFP16 -DATTN_FAST)
# The reduction-only decomposition (-DATTN_SG, VKOP_ATTN_SG=1): sRow replaced
# by 16-lane shuffles, Q/K staging unchanged. 20.1 KB of shared memory, so it
# is the build that tests whether the shipped kernel is occupancy-limited.
vkop_shader_variant(buffer_attention_flash_fp16_sg
                    buffer/attention_flash -DFP16 -DATTN_SG)
# Register-pressure experiment (-DATTN_BR32, VKOP_ATTN_BR32=1): a 32-row tile
# with 2 rows per lane instead of 4, so the accumulator tile is halved. It
# doubles the grid and re-reads K/V per 32-row block, and the host grid uses
# the same tile size (AttentionBuffer::flash_row_tiles).
vkop_shader_variant(buffer_attention_flash_fp16_br32
                    buffer/attention_flash -DFP16 -DATTN_BR32)
# KV-split for the tiled route: the same 32-row kernel takes one KV slice per
# workgroup and writes (m, l, o[D]) partials; attention.comp's phase 2 combines
# them. Used when the tiled grid would leave the SMs idle.
vkop_shader_variant(buffer_attention_flash_fp16_split
                    buffer/attention_flash -DFP16 -DATTN_BR32 -DFLASH_SPLIT)
# 16-row tile (1 row per lane) for short chunks, where a 32-row block wastes
# half its rows. A/B via VKOP_ATTN_BR16=1.
vkop_shader_variant(buffer_attention_flash_fp16_br16
                    buffer/attention_flash -DFP16 -DATTN_BR16)
vkop_shader_variant(buffer_attention_flash_fp16_br16_split
                    buffer/attention_flash -DFP16 -DATTN_BR16 -DFLASH_SPLIT)

# The three qwen3_5 linear-attention ops ship TWO fp16 layouts so their cost can
# be compared on a real device:
#   <base>_fp16         float16_t storage (native half loads/stores)
#   <base>_fp16_packed  two halves per uint word, unpack/pack per access
# The dual-fp16 loop above already produces the native one; the packed build is
# an extra variant, reachable through VKOP_FP16_PACKED=<op,..> at run time (see
# ops/Operator.cpp's shader-key override). Same source, same bytes on disk --
# only the indexing and the thread-per-word discipline differ.
foreach(PACKED_NAME buffer/cumsum buffer/conv1d buffer/linear_attention)
    string(REPLACE "/" "_" PACKED_BASE "${PACKED_NAME}")
    vkop_shader_variant(${PACKED_BASE}_fp16_packed ${PACKED_NAME} -DFP16 -DPACKED_FP16)
    vkop_shader_variant(${PACKED_BASE}_bda_fp16_packed ${PACKED_NAME} -DFP16 -DBDA -DPACKED_FP16)
endforeach()

# Device-address builds of the shared sources listed here. Each is compiled
# with -DBDA (and -DFP16 -DBDA when it also has a dual fp16 base), producing
# <base>_bda / <base>_bda_fp16 -- exactly what
# Operator::try_build_bda_pipeline probes. The operator always keeps the
# descriptor pipeline as the per-dispatch fallback, so a model converted
# without these keys simply stays on descriptors.
set(BDA_SHADERS
    buffer/cumsum
    buffer/conv1d
    buffer/linear_attention
    buffer/neg
    buffer/sigmoid
    buffer/tanh
    buffer/erf
    buffer/sqrt
    buffer/atan
    buffer/cos
    buffer/sin
    buffer/softplus
    buffer/relu
    buffer/floor
    buffer/rmsnorm
    buffer/layernorm
    buffer/cast
    buffer/quantize_linear
    buffer/softmax
    buffer/reduce
    buffer/transpose
    buffer/globalaveragepool
    buffer/rotary
    buffer/embedding_forward
    buffer/prelu
    buffer/resize
    buffer/expand
    buffer/add
    buffer/sub
    buffer/mul
    buffer/div
    buffer/pow
    buffer/min
    buffer/max
    buffer/mod
    buffer/matmul
    # Generic address-table ops: the -DBDA build declares ONE table at binding
    # 0 (see Operator::bda_address_table_slots) and keeps the descriptor PC.
    buffer/attention
    buffer/concat
    buffer/conv2d
    buffer/equal
    buffer/fused_elemwise
    buffer/gather
    buffer/gemm
    buffer/maxpool2d
    buffer/reshape
    buffer/scatter_elements
    buffer/scatter_rows_add
    buffer/sincos
    buffer/scatternd
    buffer/slice
    buffer/split
    buffer/topk
    buffer/where
)
foreach(BDA_NAME ${BDA_SHADERS})
    string(REPLACE "/" "_" BDA_BASE "${BDA_NAME}")
    vkop_shader_variant(${BDA_BASE}_bda ${BDA_NAME} -DBDA)
    if(BDA_NAME IN_LIST DUAL_FP16_SHADERS)
        vkop_shader_variant(${BDA_BASE}_bda_fp16 ${BDA_NAME} -DFP16 -DBDA)
    endif()
endforeach()
# bf16 activation twins of the dual BDA builds. Only the two ops whose bf16
# tensors can cross the 4 GiB SSBO descriptor range are built today: a Slice
# reading a >INT_MAX-element bf16 MatMul output (H3 1080p fc1 [1,seq,28672])
# and FusedElemwise over a full-width tensor. The -DBF16 build decodes/packs
# bf16 words (buffer_common shadows the pack/unpack built-ins), and the host
# looks the key up as "<base>_bda_bf16" when fp16_ == 2.
vkop_shader_variant(buffer_slice_bda_bf16 buffer/slice -DFP16 -DBF16 -DBDA)
vkop_shader_variant(buffer_fused_elemwise_bda_bf16 buffer/fused_elemwise
                    -DFP16 -DBF16 -DBDA)
vkop_shader_variant(buffer_sincos_bda_bf16 buffer/sincos -DFP16 -DBF16 -DBDA)

# int64 shape-meta twins: separate keys the ops resolve by name, so they need
# their own -DBDA builds (no fp16 form). The host keeps the descriptor module
# as the fallback when the key is absent.
vkop_shader_variant(buffer_concat_int64_bda buffer/concat_int64 -DBDA)
vkop_shader_variant(buffer_equal_int64_bda buffer/equal_int64 -DBDA)
vkop_shader_variant(buffer_gather_int64_bda buffer/gather_int64 -DBDA)
# Gather over a bfloat16 table (a bf16 embedding weight): the table is read as
# raw bf16 words and the output is the activation dtype, fp32 or -DFP16. Keys
# the op resolves by name (ops/Gather.hpp ensure_bf16_pipeline); no BDA form.
vkop_shader_variant(buffer_gather_bf16 buffer/gather -DBF16_TABLE)
vkop_shader_variant(buffer_gather_bf16_fp16 buffer/gather -DFP16 -DBF16_TABLE)
# Gather whose OUTPUT is a bf16 activation (--act bf16): -DBF16_OUT stores
# uint16_t bf16 bits, from a bf16 table (bit copy), an fp16 table or an fp32
# table (RNE narrowing). ops/Gather.hpp ensure_bf16_out_pipeline; no BDA form.
vkop_shader_variant(buffer_gather_bf16_out_bf16 buffer/gather -DBF16_TABLE -DBF16_OUT)
vkop_shader_variant(buffer_gather_fp16_out_bf16 buffer/gather -DFP16 -DBF16_OUT)
vkop_shader_variant(buffer_gather_fp32_out_bf16 buffer/gather -DBF16_OUT)
vkop_shader_variant(buffer_where_int64_bda buffer/where_int64 -DBDA)
vkop_shader_variant(buffer_expand_int64_bda buffer/expand_int64 -DBDA)
# int64 -> fp32 Cast (position ids). Needs shaderInt64 for the ARITHMETIC, not
# the ivec2 view: this is the one int64 op that changes the element type.
vkop_shader_variant(buffer_cast_int64_bda buffer/cast_int64 -DBDA)
# int64 Transpose (the NonZero output). A pure ivec2 move, so unlike the Cast
# twin it does NOT need shaderInt64.
vkop_shader_variant(buffer_transpose_int64_bda buffer/transpose_int64 -DBDA)
# int64 elementwise binary (add/sub/mul/div). Unlike concat/where/gather/
# expand/transpose these are NOT byte moves: the result of two int64 operands
# is an int64, which needs real 64-bit arithmetic, so they require shaderInt64
# like the Cast twin. The host keeps its CPU path for devices without the
# feature (BufferBinaryFactory::cpuComputeInt64).
vkop_shader_variant(buffer_add_int64_bda buffer/add_int64 -DBDA)
vkop_shader_variant(buffer_sub_int64_bda buffer/sub_int64 -DBDA)
vkop_shader_variant(buffer_mul_int64_bda buffer/mul_int64 -DBDA)
vkop_shader_variant(buffer_div_int64_bda buffer/div_int64 -DBDA)
# int64 Range. A SEPARATE KEY from buffer_range on purpose: that module is the
# old host-era stub (four bound param buffers, 4-byte PC), and the archive a
# model carries was built against whichever version existed when it was
# converted. Host code that dispatches one and binds for the other produces
# all-zero output with no error — exactly the failure the old shader's header
# warns about. A distinct key means an old .vkopbin simply has no
# buffer_range_int64 and Range keeps its host generator, which is correct for
# both.
vkop_shader_variant(buffer_range_int64_bda buffer/range_int64 -DBDA)
# The GPU-shape indirect pre-pass (BufferBinaryFactory::submit_prepass), whose
# two bindings are the out-shape SSBO and the VkDispatchIndirectCommand buffer
# -- neither comes from the main kernel's objs_ list.
vkop_shader_variant(buffer_dispatch_from_shape_bda
                    buffer/dispatch_from_shape -DBDA)

# Host-only ops (NonZero/Range) and the reference argmax kernel back no engine
# dispatch, but their -DBDA builds are exercised directly by
# tests/DeadShaderBdaProbe.cpp so every shader in the tree has a BDA path.
vkop_shader_variant(buffer_nonzero_bda buffer/nonzero -DBDA)
vkop_shader_variant(buffer_range_bda buffer/range -DBDA)
vkop_shader_variant(buffer_argmax buffer/argmax)
vkop_shader_variant(buffer_argmax_bda buffer/argmax -DBDA)

# bf16-ACTIVATION builds (-DFP16 -DBF16) of the same-source MatMul secondary
# modules the --act bf16 routes dispatch: the 512-lane split-K GEMV and the
# tile-split-K deposit/fold pair. Same push constants and bindings as their
# _fp16 twins; the host picks the _bf16 key when the op runs its _bf16 module
# (fp16_ == 2). No BDA form: a bf16 op keeps its descriptor pipelines.
vkop_shader_variant(buffer_matmul_ksplit512_bf16 buffer/matmul
                    -DFP16 -DBF16 -DKSPLIT512)
vkop_shader_variant(buffer_matmul_tiled_ks_split_bf16 buffer/matmul
                    -DFP16 -DBF16 -DTILED_KS_SPLIT)
vkop_shader_variant(buffer_matmul_tiled_ks_fold_bf16 buffer/matmul
                    -DFP16 -DBF16 -DTILED_KS_FOLD)

# The M>1 build of the SwiGLU fold source (no DA_M1_ONLY): keeps the multi-row
# deposit walk that the M==1 module above compiles out.
vkop_shader_variant(buffer_matmul_down_act_multi_fp16 buffer/matmul_down_act)

# BDA address-table builds of the fold. The fold reads its nine data buffers
# through several element types (uint / uvec4 / uvec2), so its table carries
# one address per (buffer, view) at 16/8-byte-aligned slots; one 112 B table
# descriptor replaces all nine. Same -DDA_M1_ONLY split as the descriptor
# builds, and the host keeps both descriptor modules as the fallback.
vkop_shader_variant(buffer_matmul_down_act_bda_fp16 buffer/matmul_down_act
                    -DDA_M1_ONLY -DBDA)
vkop_shader_variant(buffer_matmul_down_act_multi_bda_fp16 buffer/matmul_down_act
                    -DBDA)

# BDA address-table builds of the same-source MatMul variants. Every one
# replaces the seven data descriptors with the single table descriptor; the
# host probes each key lazily and keeps the descriptor module as the fallback.
vkop_shader_variant(buffer_matmul_w8_wide_bda_fp16 buffer/matmul
                    -DFP16 -DW8_WIDE -DBDA)
vkop_shader_variant(buffer_matmul_ksplit512_bda_fp16 buffer/matmul
                    -DFP16 -DKSPLIT512 -DBDA)
vkop_shader_variant(buffer_matmul_ksplit512_w8_wide_bda_fp16 buffer/matmul
                    -DFP16 -DW8_WIDE -DKSPLIT512 -DBDA)
vkop_shader_variant(buffer_matmul_tiled_ks_split_bda_fp16 buffer/matmul
                    -DFP16 -DTILED_KS_SPLIT -DBDA)
vkop_shader_variant(buffer_matmul_tiled_ks_fold_bda_fp16 buffer/matmul
                    -DFP16 -DTILED_KS_FOLD -DBDA)
# The fp8 hardware-decode WIDE GEMV with BDA addressing. Without this key the
# BDA path keeps the software decode: the descriptor-buffer module is a
# different archive entry, so enabling BDA alone would silently drop the
# hardware conversion (measured: 113.8 -> 35.6 GB/s on Ada). Only defined when
# this glslc can compile the fp8 source at all.
if(VKOP_GLSLC_HAS_FLOAT8)
    vkop_shader_variant(buffer_matmul_w8_wide_bda_fp8_hw_fp16 buffer/matmul
                        -DFP16 -DW8_WIDE -DBDA -DFP8_HW)
    # 512-lane WIDE, with and without BDA. Same reasoning: these routes are
    # opt-in (VKOP_KSPLIT512=1) but must not silently fall back to the software
    # decode once enabled.
    vkop_shader_variant(buffer_matmul_ksplit512_w8_wide_fp8_hw_fp16
                        buffer/matmul -DFP16 -DW8_WIDE -DKSPLIT512 -DFP8_HW)
    vkop_shader_variant(buffer_matmul_ksplit512_w8_wide_bda_fp8_hw_fp16
                        buffer/matmul
                        -DFP16 -DW8_WIDE -DKSPLIT512 -DBDA -DFP8_HW)
endif()

# The fp8 x fp8 cooperative-matrix GEMM (shaders/buffer/matmul_coop_fp8.comp):
# the fp8a8 route. Written out rather than through vkop_shader_variant because
# that macro pins --target-spv=spv1.3, which glslc honours over --target-env
# and which rejects GL_EXT_float_e4m3 -- the same reason the decode-vector and
# cm2 modules have their own rules. Four keys: descriptor / BDA addressing
# crossed with E4M3 / E5M2, because the grid follows the weight tensor's
# elem_kind and the addressing is chosen at runtime.
#
# Each module carries OpCapability Float8EXT, which is MODULE-wide: a device
# without VK_EXT_shader_float8's cooperative-matrix half rejects the whole
# module at pipeline creation. So these keys exist only when the glslc probe
# above proved it can emit them, and the host additionally requires the device
# bit (DeviceTraits::shader_float8_coopmat) before resolving one.
if(VKOP_GLSLC_HAS_FLOAT8_COOPMAT)
    set(SPIRV_FILE_COOP_FP8 ${SPIRV_DIR}/buffer_matmul_coop_fp8.spv)
    set(SPIRV_FILE_COOP_FP8_BDA ${SPIRV_DIR}/buffer_matmul_coop_fp8_bda.spv)
    set(SPIRV_FILE_COOP_FP8_E5M2 ${SPIRV_DIR}/buffer_matmul_coop_fp8_e5m2.spv)
    set(SPIRV_FILE_COOP_FP8_E5M2_BDA
        ${SPIRV_DIR}/buffer_matmul_coop_fp8_e5m2_bda.spv)
    set(COOP_FP8_KEYS
        "buffer_matmul_coop_fp8|${SPIRV_FILE_COOP_FP8}|"
        "buffer_matmul_coop_fp8_bda|${SPIRV_FILE_COOP_FP8_BDA}|-DBDA"
        "buffer_matmul_coop_fp8_e5m2|${SPIRV_FILE_COOP_FP8_E5M2}|-DFP8_E5M2"
        "buffer_matmul_coop_fp8_e5m2_bda|${SPIRV_FILE_COOP_FP8_E5M2_BDA}|-DBDA -DFP8_E5M2")
    foreach(_v IN LISTS COOP_FP8_KEYS)
        string(REPLACE "|" ";" _parts "${_v}")
        list(GET _parts 0 _key)
        list(GET _parts 1 _out)
        list(GET _parts 2 _defs)
        separate_arguments(_def_args UNIX_COMMAND "${_defs}")
        add_custom_command(
            OUTPUT ${_out}
            COMMAND ${GLSLC_EXECUTABLE} -c
                    ${SHADER_DIR}/buffer/matmul_coop_fp8.comp
                    -fshader-stage=compute --target-env=vulkan1.3 -g
                    -o ${_out} ${_def_args}
            DEPENDS ${SHADER_DIR}/buffer/matmul_coop_fp8.comp
                    ${SHADER_INCLUDES}
            COMMENT "Compiling buffer/matmul_coop_fp8 (${_key}) to SPIR-V")
        list(APPEND SPIRV_OUTPUTS ${_out})
        # NOT appended to ARCHIVE_ARGS here: that variable is RESET at the
        # archive section below (set(ARCHIVE_ARGS "")), so an append at this
        # point would be discarded -- the .spv built fine while the archive
        # quietly went without it. The keys are collected and appended after
        # the reset, next to the other explicit-key blocks.
        list(APPEND COOP_FP8_ARCHIVE_KEYS ${_key})
        list(APPEND COOP_FP8_ARCHIVE_FILES ${_out})
    endforeach()

    # The fp8 cooperative-matrix flash Attention (attention_flash_fp8_coop.comp):
    # the attention half of the same fp8a8 route. Same reason for an explicit
    # rule as the MatMul above -- vkop_shader_variant pins --target-env=vulkan1.1,
    # which rejects GL_EXT_float_e4m3 -- and the same module-wide Float8EXT
    # capability, so it is built only when the probe a few hundred lines up
    # proved glslc can emit an fp8 cooperative matrix at all.
    #
    # TWO keys, MASK_BF16 crossed in: Q/K/V are E4M3, but the additive bias keeps
    # the activation dtype (fp16, or bf16 for the H3 domain), because a mask
    # spans 0 .. -65504 and cannot be stored in E4M3. The op picks the key from
    # its own build (fp16_ == 2 -> bf16), exactly as the SIMT flash kernel picks
    # its _bf16 variant.
    set(SPIRV_FILE_ATTN_FP8 ${SPIRV_DIR}/buffer_attention_flash_fp8_coop.spv)
    set(SPIRV_FILE_ATTN_FP8_BF16
        ${SPIRV_DIR}/buffer_attention_flash_fp8_coop_bf16.spv)
    add_custom_command(
        OUTPUT ${SPIRV_FILE_ATTN_FP8}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/attention_flash_fp8_coop.comp
                -fshader-stage=compute --target-env=vulkan1.3 -O
                -o ${SPIRV_FILE_ATTN_FP8}
        DEPENDS ${SHADER_DIR}/buffer/attention_flash_fp8_coop.comp
                ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/attention_flash_fp8_coop to SPIR-V")
    add_custom_command(
        OUTPUT ${SPIRV_FILE_ATTN_FP8_BF16}
        COMMAND ${GLSLC_EXECUTABLE} -c
                ${SHADER_DIR}/buffer/attention_flash_fp8_coop.comp
                -fshader-stage=compute --target-env=vulkan1.3 -O
                -DMASK_BF16 -o ${SPIRV_FILE_ATTN_FP8_BF16}
        DEPENDS ${SHADER_DIR}/buffer/attention_flash_fp8_coop.comp
                ${SHADER_INCLUDES}
        COMMENT "Compiling buffer/attention_flash_fp8_coop (bf16 mask) to SPIR-V")
    list(APPEND SPIRV_OUTPUTS ${SPIRV_FILE_ATTN_FP8}
         ${SPIRV_FILE_ATTN_FP8_BF16})
    list(APPEND COOP_FP8_ARCHIVE_KEYS buffer_attention_flash_fp8_coop)
    list(APPEND COOP_FP8_ARCHIVE_KEYS buffer_attention_flash_fp8_coop_bf16)
    list(APPEND COOP_FP8_ARCHIVE_FILES ${SPIRV_FILE_ATTN_FP8})
    list(APPEND COOP_FP8_ARCHIVE_FILES ${SPIRV_FILE_ATTN_FP8_BF16})
endif()

# The int8 (SINT8) cooperative-matrix flash Attention: the attention half of
# the w8a8 route, sibling of matmul_coop_i8.comp above. The tile is a property
# of the hardware and a shape the driver does not list must never be dispatched
# (Ada creates a pipeline for an unlisted 8x8x32 and returns zeros), so every
# shape is built and the host resolves the one its device lists:
#
#   8x8x32   Intel ARL (BR = 32 query rows per workgroup)
#   16x16x32 NVIDIA Ada and newer (BR = 64, 4x the outputs per MMA)
#
# Both work off ONE source: every softmax, flush and output offset is derived
# from CM/CN, because those steps already round-trip through shared memory by
# index. An earlier version fixed the tile at 16x16 -- the row reduction was
# written for "two lanes split the 32 columns" -- which made the route
# unavailable on ARL. Nothing about the algorithm needed that.
#
# The host gate checks the TILE the driver lists, not the module's capability
# set: glslang emits Float8CooperativeMatrixEXT into every 8-bit cooperative
# matrix module (measured: even a minimal 8x8x32 SINT8 probe carries capability
# 6022), so the SPIR-V does NOT prove what hardware the module needs.
#
# --target-env=vulkan1.3 and an explicit rule, not vkop_shader_variant: that
# macro pins --target-spv=spv1.3, which selects SPIR-V 1.3 but a Vulkan 1.0
# environment, and shaderc rejects the pointer/int8 staging this kernel uses
# there. Same reason the fp8 Attention above and matmul_coop_i8_cm2 have their
# own rules.
#
# The tile suffix is in the archive key because there IS more than one build
# now, mirroring matmul_coop_i8_cm2's ladder; the 16x16 key additionally keeps
# the unsuffixed alias the route shipped with, so an archive built before the
# 8x8 build still resolves.
#
# MASK_BF16 is crossed in: Q/K/V are int8, but the additive mask keeps the
# activation dtype (fp16, or bf16 for the H3 domain) because a mask spans
# 0 .. -65504 and cannot live on an int8 grid.
foreach(_i8_tile "8x8x32;8,8" "16x16x32;16,16")
    list(GET _i8_tile 0 _i8_suffix)
    string(REPLACE "," ";" _i8_dims "${_i8_tile}")
    list(GET _i8_dims 1 _i8_m)
    list(GET _i8_dims 2 _i8_n)
    foreach(_i8_mask "" ";bf16")
        if(_i8_mask STREQUAL "")
            set(_i8_defs "")
            set(_i8_masksuf "")
        else()
            set(_i8_defs -DMASK_BF16)
            set(_i8_masksuf "_bf16")
        endif()
        set(_i8_key "buffer_attention_flash_i8_coop_${_i8_suffix}${_i8_masksuf}")
        set(_i8_spv ${SPIRV_DIR}/${_i8_key}.spv)
        add_custom_command(
            OUTPUT ${_i8_spv}
            COMMAND ${GLSLC_EXECUTABLE} -c
                    ${SHADER_DIR}/buffer/attention_flash_i8_coop.comp
                    -fshader-stage=compute --target-env=vulkan1.3 -O
                    -DCM=${_i8_m} -DCN=${_i8_n} -DCK=32 ${_i8_defs}
                    -o ${_i8_spv}
            DEPENDS ${SHADER_DIR}/buffer/attention_flash_i8_coop.comp
                    ${SHADER_INCLUDES}
            COMMENT "Compiling buffer/attention_flash_i8_coop (${_i8_suffix}${_i8_masksuf}) to SPIR-V")
        list(APPEND SPIRV_OUTPUTS ${_i8_spv})
        list(APPEND COOP_I8_ARCHIVE_KEYS ${_i8_key})
        list(APPEND COOP_I8_ARCHIVE_FILES ${_i8_spv})
        # The unsuffixed key stays an alias of the 16x16 build (see above).
        if(_i8_m EQUAL 16)
            list(APPEND COOP_I8_ARCHIVE_KEYS
                 "buffer_attention_flash_i8_coop${_i8_masksuf}")
            list(APPEND COOP_I8_ARCHIVE_FILES ${_i8_spv})
        endif()
    endforeach()
endforeach()
# Pack pass: two direct addresses fit in the PC, so no table is needed.
vkop_shader_variant(buffer_matmul_pack_bda buffer/matmul_pack -DBDA)
# Primary coop pipelines: one table descriptor, same 128 B PC.
vkop_shader_variant(buffer_matmul_coop_bda buffer/matmul_coop -DBDA)
vkop_shader_variant(buffer_matmul_coop16_bda buffer/matmul_coop16 -DBDA)
# transB direct-load build: B comes straight from global with ColumnMajor
# instead of being assembled into shared (matmul_coop16.comp DIRECT_B_TRANSB,
# which documents the measurement -- bf16 1024^3, 3.9x, bitwise identical).
# A SEPARATE key so the default module keeps its byte-identical code; the op
# picks this one only for a transB weight and only when the run asks for it.
vkop_shader_variant(buffer_matmul_coop16_transb_direct_bda buffer/matmul_coop16
                    -DBDA -DDIRECT_B_TRANSB=1)
# Alternative coop tile geometries (same table layout).
vkop_shader_variant(buffer_matmul_coop16_16x8x16_bda buffer/matmul_coop16
                    -DCM=16 -DCN=8 -DCK=16 -DBDA)
vkop_shader_variant(buffer_matmul_coop_fp16_8x8x16_bm8bn64_bda buffer/matmul_coop
                    -DCM=8 -DCN=8 -DCK=16 -DSG_M=1 -DSG_N=8 -DBDA)
vkop_shader_variant(buffer_matmul_coop_fp16_8x8x16_bm32bn16_bda buffer/matmul_coop
                    -DCM=8 -DCN=8 -DCK=16 -DSG_M=4 -DSG_N=2 -DBDA)
vkop_shader_variant(buffer_matmul_coop_fp16_8x8x16_bm64bn8_bda buffer/matmul_coop
                    -DCM=8 -DCN=8 -DCK=16 -DSG_M=8 -DSG_N=1 -DBDA)

# Larger 16x16x16 coopmat workgroups (MatMulBuffer::coop_geo_pipeline): the same
# matmul_coop16.comp with more accumulator tiles per subgroup, so one 256-thread
# workgroup covers 64x64 or 64x128 instead of 32x64. The host picks one from the
# shape, the base build stays the 32x64 module, and an archive converted before
# a key existed just keeps the base (resolve_spv throws by name, the op records
# the miss and falls back).
# The bf16-ACTIVATION build of the Apple coopmat GEMM (matmul_coop8.comp
# -DACT_BF16): bf16 A/B staged into the fp16 fragments under exact
# power-of-two row/column scales, bf16 store. Its own module so the fp16 one
# is unchanged; MatMulBuffer::coop8_pipeline resolves it for a _bf16 op.
vkop_shader_variant(buffer_matmul_coop8_bf16 buffer/matmul_coop8 -DACT_BF16)
# The MoE grouped-GEMM build (route-table rows, per-expert B, ops/MoeFFN.hpp).
vkop_shader_variant(buffer_matmul_coop8_moe buffer/matmul_coop8 -DMOE_GROUPED)
# ...with 32-row tiles (one subgroup row): less padding when experts get few rows.
vkop_shader_variant(buffer_matmul_coop8_moe32 buffer/matmul_coop8 -DMOE_GROUPED -DSG_M=1)
# ...and 16- / 8-row tiles (WM 2 / 1 accumulator rows) for short prefills,
# where most experts get only a few rows (ops/MoeFFN.hpp choose_coop8_rows).
vkop_shader_variant(buffer_matmul_coop8_moe16 buffer/matmul_coop8 -DMOE_GROUPED -DSG_M=1 -DWM=2 -DBK=32)
vkop_shader_variant(buffer_matmul_coop8_moe8 buffer/matmul_coop8 -DMOE_GROUPED -DSG_M=1 -DWM=1 -DBK=32)
# bf16-activation build of the Apple coopmat flash attention (range-scaled
# fp16 staging; see attention_flash_coop8.comp ACT_BF16).
vkop_shader_variant(buffer_attention_flash_coop8_bf16 buffer/attention_flash_coop8 -DACT_BF16)
# K-major affine low-bit weight-only MatMul (core::ElemKind::kKq2/3/4): one
# module per code width, each with a single-row (decode) and a 4-row build.
# Built with spirv-opt (-O; it needs the matching vulkan1.1 env for spv1.3):
# the unoptimized module runs the gate/up-sized GEMVs ~8-10% slower through
# MoltenVK (benchmark/lowbit_gemv_probe/bench_real.cpp).
foreach(_kq_bits 2 3 4)
    vkop_shader_variant(buffer_matmul_lowbit_kq${_kq_bits} buffer/matmul_lowbit -DBITS=${_kq_bits} -DRM=1 -O --target-env=vulkan1.1)
    vkop_shader_variant(buffer_matmul_lowbit_kq${_kq_bits}_r4 buffer/matmul_lowbit -DBITS=${_kq_bits} -DRM=4 -O --target-env=vulkan1.1)
endforeach()
# Cooperative-matrix kq GEMM for prefill rows (MatMulBuffer::try_lowbit_coop):
# Apple 8x8x8 (MoltenVK) and KHR 16x16x16 builds per code width, each with a
# bf16-activation (range-scaled A) twin. The unsuffixed keys keep the original
# 24-byte push constants (-DPC_V1, direct dispatch only); the split-K builds
# are _ks (64 x 64) and _m32 (32 x 64 tile, SG_M=1, <= 32 rows), so an old
# host or an old model archive never meets the other ABI. Plain glslc, no extension probe: the
# KHR coopmat SPIR-V compiles everywhere and the host only builds the module
# on a device that lists 16x16x16 (the 8x8 one only on Apple / MoltenVK).
foreach(_kq_bits 2 3 4)
    foreach(_kq_tile 8 16)
        vkop_shader_variant(buffer_matmul_lowbit_coop${_kq_tile}_kq${_kq_bits} buffer/matmul_lowbit_coop -DTILE=${_kq_tile} -DBITS=${_kq_bits} -DPC_V1)
        vkop_shader_variant(buffer_matmul_lowbit_coop${_kq_tile}_kq${_kq_bits}_bf16 buffer/matmul_lowbit_coop -DTILE=${_kq_tile} -DBITS=${_kq_bits} -DACT_BF16 -DPC_V1)
        vkop_shader_variant(buffer_matmul_lowbit_coop${_kq_tile}_kq${_kq_bits}_ks buffer/matmul_lowbit_coop -DTILE=${_kq_tile} -DBITS=${_kq_bits})
        vkop_shader_variant(buffer_matmul_lowbit_coop${_kq_tile}_kq${_kq_bits}_bf16_ks buffer/matmul_lowbit_coop -DTILE=${_kq_tile} -DBITS=${_kq_bits} -DACT_BF16)
        vkop_shader_variant(buffer_matmul_lowbit_coop${_kq_tile}_kq${_kq_bits}_m32 buffer/matmul_lowbit_coop -DTILE=${_kq_tile} -DBITS=${_kq_bits} -DSG_M=1)
        vkop_shader_variant(buffer_matmul_lowbit_coop${_kq_tile}_kq${_kq_bits}_bf16_m32 buffer/matmul_lowbit_coop -DTILE=${_kq_tile} -DBITS=${_kq_bits} -DACT_BF16 -DSG_M=1)
    endforeach()
endforeach()
# Portable SIMT tiled kq GEMM for prefill rows (MatMulBuffer::try_lowbit_tiled,
# any Vulkan device): a 64x64 tile and a 32x64 tile with two K slices per
# workgroup (narrow N / few rows) per code width, each in the original 24-byte
# push-constant ABI (-DPC_V1) and a split-K one (_ks). -O as for the GEMV.
foreach(_kq_bits 2 3 4)
    vkop_shader_variant(buffer_matmul_lowbit_tile_kq${_kq_bits} buffer/matmul_lowbit_tile -DBITS=${_kq_bits} -DBM=64 -DBN=64 -DPC_V1 -O --target-env=vulkan1.1)
    vkop_shader_variant(buffer_matmul_lowbit_tile_kq${_kq_bits}_m32s buffer/matmul_lowbit_tile -DBITS=${_kq_bits} -DBM=32 -DBN=64 -DKSPLIT=2 -DPC_V1 -O --target-env=vulkan1.1)
    vkop_shader_variant(buffer_matmul_lowbit_tile_kq${_kq_bits}_ks buffer/matmul_lowbit_tile -DBITS=${_kq_bits} -DBM=64 -DBN=64 -O --target-env=vulkan1.1)
    vkop_shader_variant(buffer_matmul_lowbit_tile_kq${_kq_bits}_m32s_ks buffer/matmul_lowbit_tile -DBITS=${_kq_bits} -DBM=32 -DBN=64 -DKSPLIT=2 -O --target-env=vulkan1.1)
endforeach()

# Narrower-row builds of the Apple coopmat 3x3 conv (conv_coop8.comp, default
# 256 output pixels per workgroup): 128 and 64 pixels for 128/64-wide maps.
vkop_shader_variant(buffer_conv_coop8_p128 buffer/conv_coop8 -DSG_N=2)
vkop_shader_variant(buffer_conv_coop8_p64 buffer/conv_coop8 -DSG_N=1)
vkop_shader_variant(buffer_matmul_coop16_2x1 buffer/matmul_coop16
                    -DACC_M=2 -DACC_N=1)
vkop_shader_variant(buffer_matmul_coop16_2x2 buffer/matmul_coop16
                    -DACC_M=2 -DACC_N=2)
# 256x128 (8 accumulator rows x 2 columns per subgroup). 16 MMAs per K tile
# amortize the staging and halve the traffic per FLOP against 4x2's 128x128.
# The hand-written PPU kernel of this geometry measures 37.6/41.6/38.5 TFLOPS
# at 1024/2048/4096 cubed; this build reaches 19.3/21.5 on the same PPU
# (bench_route, N=K=4096, m=1024/2048). It spills 100 bytes on 202 vector
# registers, which is why VKOP_COOP_BIG=0 exists.
vkop_shader_variant(buffer_matmul_coop16_8x2 buffer/matmul_coop16
                    -DACC_M=8 -DACC_N=2)
# 128x128 (4 accumulator rows x 2 columns): the fallback when the 256-wide
# tile's grid is too narrow. 118 vector registers, no spill.
vkop_shader_variant(buffer_matmul_coop16_4x2 buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=2)
# 128x256 with interleaved staging. Each thread stages one word per step at
# stride NTHREADS so a warp walks one 128-byte line, instead of a contiguous
# per-thread run that spreads a warp over 32-byte strides. See the
# INTERLEAVED_STAGE note in matmul_coop16.comp.
#
# Measured on an idle PPU at m=2048 K=N=4096: interleaved 4x4 ties 8x2 at
# 1490 us / 46.1 TFLOPS, and the SAME geometry with contiguous staging takes
# 3369 us / 20.4. The 2.26x is entirely coalescing -- instruction counts do not
# separate them (2207 / 2041 / 2038, the slowest being the fewest). So this
# build is the usable one; the contiguous one below exists only to keep that
# comparison reproducible.
# 8x2 with interleaved staging. The live default geometry with the coalescing
# change that took 4x4 from 20.4 to 46.1 TFLOPS; if it transfers, this is the
# build that matters -- 8x2 is what vkop actually dispatches.
vkop_shader_variant(buffer_matmul_coop16_8x2i buffer/matmul_coop16
                    -DACC_M=8 -DACC_N=2 -DINTERLEAVED_STAGE)
vkop_shader_variant(buffer_matmul_coop16_8x2i_selfpack buffer/matmul_coop16
                    -DACC_M=8 -DACC_N=2 -DINTERLEAVED_STAGE -DSELF_PACK)
vkop_shader_variant(buffer_matmul_coop16_4x4i buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=4 -DINTERLEAVED_STAGE)
# The A/B control for the build above -- 2.26x SLOWER. Do not select this;
# it is here so "interleaved is required, not optional" stays testable.
vkop_shader_variant(buffer_matmul_coop16_4x4c buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=4)
# The SELF_PACK epilogue of the same geometry. Without it 4x4 falls back to
# scratch + the separate pack dispatch, which the 8x2 build avoids -- that pass
# costs the same whatever K is, so a K sweeps it out of the comparison.
vkop_shader_variant(buffer_matmul_coop16_4x4i_selfpack buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=4 -DINTERLEAVED_STAGE -DSELF_PACK)
# L2-scheduled twin of the two geometries that matter, for the swizzle A/B
# (common/swizzle.comp). SWIZ is the band width in N tiles; the host selects
# these only when asked (see pick_coop_geo), so the shipped modules above stay
# the identity schedule. Built because a swizzle is a scheduler change, not a
# tile change: it must be measured against the SAME geometry, which is why
# these are paired with 4x4i, not with a different ACC.
vkop_shader_variant(buffer_matmul_coop16_4x4i_s16 buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=4 -DINTERLEAVED_STAGE -DSWIZ=16)
vkop_shader_variant(buffer_matmul_coop16_4x4i_s16_selfpack buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=4 -DINTERLEAVED_STAGE -DSWIZ=16
                    -DSELF_PACK)
vkop_shader_variant(buffer_matmul_coop16_8x2_s16 buffer/matmul_coop16
                    -DACC_M=8 -DACC_N=2 -DSWIZ=16)
vkop_shader_variant(buffer_matmul_coop16_8x2_s16_selfpack buffer/matmul_coop16
                    -DACC_M=8 -DACC_N=2 -DSWIZ=16 -DSELF_PACK)
vkop_shader_variant(buffer_matmul_coop16_4x4c_selfpack buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=4 -DSELF_PACK)
# SELF_PACK builds of both: the epilogue packs half2 straight into the output
# instead of depositing flat fp32 in the scratch buffer for the separate pack
# pass. That pass is not free -- on PPU it measured 630 us of a 1763 us
# dispatch at m=1024, n=k=4096 (38 GB/s: one thread per output word re-reading
# what the GEMM just wrote), so fusing it removes 36% of the route's time and
# 48 MB of traffic. Only valid when N is even (a lane's output pairs must not
# straddle a row) and the output is fp16 half2, so the host keeps the scratch
# build for odd N, bf16 output and the SwiGLU fold.
vkop_shader_variant(buffer_matmul_coop16_8x2_selfpack buffer/matmul_coop16
                    -DACC_M=8 -DACC_N=2 -DSELF_PACK)
vkop_shader_variant(buffer_matmul_coop16_4x2_selfpack buffer/matmul_coop16
                    -DACC_M=4 -DACC_N=2 -DSELF_PACK)
# BDA table builds of the two ACC geometries.
vkop_shader_variant(buffer_matmul_coop16_2x1_bda buffer/matmul_coop16
                    -DACC_M=2 -DACC_N=1 -DBDA)
vkop_shader_variant(buffer_matmul_coop16_2x2_bda buffer/matmul_coop16
                    -DACC_M=2 -DACC_N=2 -DBDA)

# The cooperative-matrix tile shapes the runtime can probe for. matmul_coop16
# carries the fp16 f32-accumulate shapes (16x16x16 is the default build above),
# matmul_coop_i8 the SINT8 ones (8x8x32 is its default build). The host picks
# the largest listed shape, so the smaller ones only matter on a device that
# lists no larger one -- but an unlisted module is never dispatched, and a
# missing key just drops to the next shape, so every listed shape needs bytes.
# ARL's 8x8x16 tile is NOT built from this source: matmul_coop.comp already
# implements it and measured 10-36% faster (one 8x8 MMA per K tile gives the
# pipelined staging nothing to hide behind).
vkop_shader_variant(buffer_matmul_coop16_16x8x16 buffer/matmul_coop16
                    -DCM=16 -DCN=8 -DCK=16)
# The 16x8x8 variant (CK=8) was also registered but it is dead: 16x8x16
# already maps to BM=32/BN=32 and the host's alt-geo lookup keys on bm/bn
# only, so CK=16 always wins. Measured on Ada and it never outperformed
# CK=16 either, so drop it entirely instead of leaving a ghost entry in the
# archive.
vkop_shader_variant(buffer_matmul_coop_i8_16x16x32 buffer/matmul_coop_i8
                    -DCM=16 -DCN=16 -DCK=32 -DCOOP_STRIDE_RUNTIME)
vkop_shader_variant(buffer_matmul_coop_i8_16x8x32 buffer/matmul_coop_i8
                    -DCM=16 -DCN=8 -DCK=32 -DCOOP_STRIDE_RUNTIME)

# The shared row stride is a RUNTIME operand of coopMatLoad, so every live INT8
# module takes it from a SPECIALIZATION constant and over-allocates its shared
# tile to the widest padding it may be asked for (A_PAD_MAX = B_PAD_MAX = 16).
# That replaced the two-variant scheme: pad 4 is what Thor measured (-17.8% over
# no padding, and 27% faster than pad 16), while Ada's coopMatLoad computes
# WRONG values unless the shared row stride is a multiple of 16 BYTES (pad 4 =
# 36-byte rows -> err 1.6e+00, pad 16 = 48 -> err 2.9e-03). One module now
# serves both, and DeviceProfile::coop_shared_stride_align is the only thing
# that differs per device.
#
# Specialization, not a push constant: a push value costs 21% on Ada (b3,
# 2048x1024 584 -> 716 us) because the per-padding builds' literal stride is
# what lets the driver fold the load's address math. b3 measured the specialized
# form at 575-597 / 1156-1214 / 2756-2789 us, matching the _p16 builds
# (583 / 1152 / 2774) within noise, so it is a drop-in for them.
#
# The `_p16` builds below are the RETIRED two-variant form, kept so the two
# schemes can be A/B'd on one binary (VKOP_COOP_FORCE_P16 at runtime). Nothing
# selects them by default; delete them and the matching kI8Modules rows together
# once the runtime form has been measured on hardware this repo cannot reach.
vkop_shader_variant(buffer_matmul_coop_i8_p16 buffer/matmul_coop_i8
                    -DA_PAD=16 -DB_PAD=16)
vkop_shader_variant(buffer_matmul_coop_i8_16x16x32_p16 buffer/matmul_coop_i8
                    -DCM=16 -DCN=16 -DCK=32 -DA_PAD=16 -DB_PAD=16)
vkop_shader_variant(buffer_matmul_coop_i8_16x8x32_p16 buffer/matmul_coop_i8
                    -DCM=16 -DCN=8 -DCK=32 -DA_PAD=16 -DB_PAD=16)
vkop_shader_variant(buffer_matmul_coop_u8_p16 buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DA_PAD=16 -DB_PAD=16)
vkop_shader_variant(buffer_matmul_coop_u8_16x16x32_p16 buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DCM=16 -DCN=16 -DCK=32
                    -DA_PAD=16 -DB_PAD=16)
vkop_shader_variant(buffer_matmul_coop_u8_16x8x32_p16 buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DCM=16 -DCN=8 -DCK=32
                    -DA_PAD=16 -DB_PAD=16)

# UINT8→UINT32 variant of matmul_coop_i8.comp. ARL lists 8x8x32 UINT8 alongside
# SINT8 at the same tile. Ada's coopmatProps enumerate UINT8 at 16x16x32 /
# 16x8x32 — probe path (supports_coopmat_uint8_tile) picks them on Ada and the
# 8x8x32 entry stays filtered out there. Not measured on Ada yet.
# IS_SIGNED=0 flips both cooperative-matrix types (int8_t→uint8_t, int→uint)
# and the runtime quantize clamp (±127→0..255).
vkop_shader_variant(buffer_matmul_coop_u8 buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DCOOP_STRIDE_RUNTIME)
# Ada enumerates UINT8→UINT32 at 16x16x32 and 16x8x32 (ARL has neither).
# ARL's probe naturally filters them; Ada picks them up when available.
vkop_shader_variant(buffer_matmul_coop_u8_16x16x32 buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DCM=16 -DCN=16 -DCK=32
                    -DCOOP_STRIDE_RUNTIME)
vkop_shader_variant(buffer_matmul_coop_u8_16x8x32 buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DCM=16 -DCN=8 -DCK=32
                    -DCOOP_STRIDE_RUNTIME)

# BDA address-table builds of every SINT8/UINT8 coop module. Same runtime
# stride as their descriptor twins (the push struct is shared).
vkop_shader_variant(buffer_matmul_coop_i8_bda buffer/matmul_coop_i8 -DBDA
                    -DCOOP_STRIDE_RUNTIME)
vkop_shader_variant(buffer_matmul_coop_i8_16x16x32_bda buffer/matmul_coop_i8
                    -DCM=16 -DCN=16 -DCK=32 -DBDA -DCOOP_STRIDE_RUNTIME)
vkop_shader_variant(buffer_matmul_coop_i8_16x8x32_bda buffer/matmul_coop_i8
                    -DCM=16 -DCN=8 -DCK=32 -DBDA -DCOOP_STRIDE_RUNTIME)
vkop_shader_variant(buffer_matmul_coop_u8_bda buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DBDA -DCOOP_STRIDE_RUNTIME)
vkop_shader_variant(buffer_matmul_coop_u8_16x16x32_bda buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DCM=16 -DCN=16 -DCK=32 -DBDA
                    -DCOOP_STRIDE_RUNTIME)
vkop_shader_variant(buffer_matmul_coop_u8_16x8x32_bda buffer/matmul_coop_i8
                    -DIS_SIGNED=0 -DCM=16 -DCN=8 -DCK=32 -DBDA
                    -DCOOP_STRIDE_RUNTIME)

# coopmat + split-K hybrid: three -D entry points per source (DEFAULT = no
# -D, SPLITK_DEPOSIT, SPLITK_FOLD). Runtime picks SPLITK_DEPOSIT for the
# main pass (fp32 partials to scratch) and SPLITK_FOLD for the reduce pass
# (fp32-sums partials, packs half2 directly to binding 0). SPLITK_DEPOSIT
# reads uPC.ksplit as coop_split; SPLITK_FOLD reads it the same way.
# matmul_coop16.comp never implemented the SPLITK_* paths, so the old
# buffer_matmul_coop16_splitk_{deposit,fold} entries were byte-identical
# duplicates of the default 16x16x16 module; they were removed rather than
# kept as a misleading alias. Host guards keep 2x2/2x1/CN=8 variants, odd N,
# and K-too-shallow shapes on the DEFAULT path regardless.
vkop_shader_variant(buffer_matmul_coop_splitk_deposit buffer/matmul_coop
                    -DSPLITK_DEPOSIT)
vkop_shader_variant(buffer_matmul_coop_splitk_fold buffer/matmul_coop
                    -DSPLITK_FOLD)

# BDA builds of the dead-but-shipped routes. No host path dispatches them
# today (the routes are disabled), so they are validated by
# tests/DeadShaderBdaProbe.cpp with a raw table dispatch.
vkop_shader_variant(buffer_matmul_coop_splitk_deposit_bda buffer/matmul_coop
                    -DSPLITK_DEPOSIT -DBDA)
vkop_shader_variant(buffer_matmul_coop_splitk_fold_bda buffer/matmul_coop
                    -DSPLITK_FOLD -DBDA)

# SPLITK_INWG: split-K inside one workgroup, no global scratch, single
# dispatch. coop_split (uPC.ksplit, 1..8) serial passes over K-range slices,
# cross-pass reduction in shared memory. Both tile sizes ship a key; the host
# still treats the route as unavailable (KernelSelect's kCoopmatInwg retry),
# so the bytes are probe/bench-only until the dispatch branch lands. Host
# guard: ACC_M==ACC_N==1 + N even + K/cs >= 2*K_BLOCK. BDA twins match the
# descriptor keys one-for-one so the dead-route table dispatch in
# tests/DeadShaderBdaProbe.cpp can A/B them.
vkop_shader_variant(buffer_matmul_coop_inwg buffer/matmul_coop
                    -DSPLITK_INWG)
vkop_shader_variant(buffer_matmul_coop_inwg_bda buffer/matmul_coop
                    -DSPLITK_INWG -DBDA)
vkop_shader_variant(buffer_matmul_coop16_inwg buffer/matmul_coop16_inwg
                    -DSPLITK_INWG)
vkop_shader_variant(buffer_matmul_coop16_inwg_bda buffer/matmul_coop16_inwg
                    -DSPLITK_INWG -DBDA)

# ARL fp16 workgroup BM/BN variants over macroized matmul_coop.comp.
# All share the same MMA tile (CM=CN=CK=8/8/16); only SG_M/SG_N/BM/BN
# change, giving 4 ways to pack 8 subgroups x 32 threads = 256 into
# local_size_x=16, local_size_y=16. Host picks via MatmulPlan::bm/bn from
# the smart tile selector. Default BM=16/BN=32 (SG_M=2/SG_N=4) is the
# no -D build keyed as buffer_matmul_coop above.
vkop_shader_variant(buffer_matmul_coop_fp16_8x8x16_bm8bn64 buffer/matmul_coop
                    -DCM=8 -DCN=8 -DCK=16 -DSG_M=1 -DSG_N=8)
vkop_shader_variant(buffer_matmul_coop_fp16_8x8x16_bm32bn16 buffer/matmul_coop
                    -DCM=8 -DCN=8 -DCK=16 -DSG_M=4 -DSG_N=2)
vkop_shader_variant(buffer_matmul_coop_fp16_8x8x16_bm64bn8 buffer/matmul_coop
                    -DCM=8 -DCN=8 -DCK=16 -DSG_M=8 -DSG_N=1)

# SK_LASTBLOCK: serial in-workgroup split-K (single dispatch, grid.z = batch).
# Per-cs precompiled variants: SK_CS baked in at compile-time avoids glslc's
# register-allocator bug with runtime ints near coopMat accumulators.
# SK_CS=2,4,8 with SK_KFLOOR=256; runtime selects by cs. Half2 variants are
# byte-identical to fp32 (ENABLE_HALF2_EPI is dead for this path) so only
# fp32 registrations kept.
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32 buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs2 buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=2 -DSK_KFLOOR=256)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs4 buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=4 -DSK_KFLOOR=256)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs8 buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=8 -DSK_KFLOOR=256)
# BDA table builds of every cs variant (Ada-only route; the host keeps the
# descriptor modules as the per-dispatch fallback).
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_bda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DBDA)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs2_bda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=2 -DSK_KFLOOR=256 -DBDA)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs4_bda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=4 -DSK_KFLOOR=256 -DBDA)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs8_bda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=8 -DSK_KFLOOR=256 -DBDA)
# transB direct-load builds: B comes straight from global with ColumnMajor
# instead of being assembled into shared (DIRECT_B_TRANSB, see
# common/coop16_shared.comp). Same cs ladder, so whoever picks a cs build can
# pick its direct sibling. The transB-coop16 route measured 3.9x on the load
# path; the default builds stay byte-identical (the code is behind the #if).
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_dbda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DBDA -DDIRECT_B_TRANSB=1)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs2_dbda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=2 -DSK_KFLOOR=256 -DBDA -DDIRECT_B_TRANSB=1)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs4_dbda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=4 -DSK_KFLOOR=256 -DBDA -DDIRECT_B_TRANSB=1)
vkop_shader_variant(buffer_matmul_coop16_sklast_fp32_cs8_dbda buffer/matmul_coop16_sklast
                    -DSK_LASTBLOCK -DSK_CS=8 -DSK_KFLOOR=256 -DBDA -DDIRECT_B_TRANSB=1)

# Subgroup-arithmetic reductions (_sg) for the ops whose workgroup reduce sits
# in a hot loop or on every transformer block: attention's per-tile max/sum,
# the norm passes and softmax. -DSUBGROUP swaps the 256-slot shared-memory
# tree for subgroupAdd/subgroupMax plus one fold of the per-subgroup partials
# (see shaders/common/subgroup_reduce.comp). The base builds keep the tree and
# stay the fallback; the host prefers <key>_sg only when the device advertises
# VK_SUBGROUP_FEATURE_ARITHMETIC_BIT and the archive carries the key.
vkop_shader_variant(buffer_attention_sg buffer/attention -DSUBGROUP)
vkop_shader_variant(buffer_attention_fp16_sg buffer/attention -DFP16 -DSUBGROUP)
# Split-KV decode builds (attention.comp -DKV_SPLIT): one workgroup per
# (query row, KV slice) plus a combine pass. AttentionBuffer::split_pipeline
# picks the _sg one where subgroup arithmetic exists and keeps the row kernel
# when the archive has neither.
vkop_shader_variant(buffer_attention_split_fp16 buffer/attention -DFP16 -DKV_SPLIT)
vkop_shader_variant(buffer_attention_split_fp16_sg buffer/attention -DFP16 -DSUBGROUP -DKV_SPLIT)
# The same pair for a bf16 activation (-DFP16 -DBF16): AttentionBuffer::
# split_pipeline resolves these when the op runs its _bf16 module.
vkop_shader_variant(buffer_attention_split_bf16 buffer/attention -DFP16 -DBF16 -DKV_SPLIT)
vkop_shader_variant(buffer_attention_split_bf16_sg buffer/attention -DFP16 -DBF16 -DSUBGROUP -DKV_SPLIT)
# The GQA head-pair form (-DGQA_MERGE): one workgroup serves both q heads of a
# kv head's group so the K/V slice is read once. It carries 6 KiB more shared
# (sQ2/sS2/sAcc2), which is why it is a separate module rather than a branch
# inside the plain split build: the shared is charged per workgroup whether or
# not the branch is taken, and on a small-L2 iGPU the merged form loses anyway
# (Thor, 2144-token decode: 8.74 ms plain vs 10.11 ms with the code compiled
# in). The host picks these only for a device whose profile asks for the merge
# (DeviceProfile::attn_gqa_merge) and a plain (non-quantized) cache.
vkop_shader_variant(buffer_attention_split_fp16_gqa buffer/attention
                    -DFP16 -DKV_SPLIT -DGQA_MERGE)
vkop_shader_variant(buffer_attention_split_fp16_sg_gqa buffer/attention
                    -DFP16 -DSUBGROUP -DKV_SPLIT -DGQA_MERGE)
vkop_shader_variant(buffer_layernorm_sg buffer/layernorm -DSUBGROUP)
vkop_shader_variant(buffer_layernorm_fp16_sg buffer/layernorm -DFP16 -DSUBGROUP)
vkop_shader_variant(buffer_rmsnorm_sg buffer/rmsnorm -DSUBGROUP)
vkop_shader_variant(buffer_rmsnorm_fp16_sg buffer/rmsnorm -DFP16 -DSUBGROUP)
vkop_shader_variant(buffer_softmax_sg buffer/softmax -DSUBGROUP)
vkop_shader_variant(buffer_softmax_fp16_sg buffer/softmax -DFP16 -DSUBGROUP)
# MoE decode GEMV (mode 0): a 32-lane team per output row folds with one
# subgroupAdd when the subgroup is 32 wide instead of a 6-barrier shared tree.
vkop_shader_variant(buffer_moe_gate_up_sg buffer/moe_gate_up -DSUBGROUP)
vkop_shader_variant(buffer_moe_gate_up_fp16_sg buffer/moe_gate_up -DFP16 -DSUBGROUP)
vkop_shader_variant(buffer_moe_down_sg buffer/moe_down -DSUBGROUP)
vkop_shader_variant(buffer_moe_down_fp16_sg buffer/moe_down -DFP16 -DSUBGROUP)
# MatMul's fused attention row softmax (matmul16_softmax) reduces each row with
# the same two trees; the -DSUBGROUP build is the base module with only that
# function's reduce swapped, so the host may prefer it for every MatMul.
vkop_shader_variant(buffer_matmul_sg buffer/matmul -DSUBGROUP)
vkop_shader_variant(buffer_matmul_fp16_sg buffer/matmul -DFP16 -DSUBGROUP)
# The plain shared-memory tile with the L2 band schedule, for the swizzle A/B on
# the NON-coopmat path (common/swizzle.comp). Same -DFP16 as buffer_matmul_fp16,
# so the only difference from that module is the tile->workgroup map. Selected
# only when asked; the shader clamps the store to the real M/N either way, so a
# remapped dispatch computes the same output.
vkop_shader_variant(buffer_matmul_fp16_s16 buffer/matmul -DFP16 -DSWIZ=16)
# BDA builds of every subgroup variant. The runtime picks <key>_sg whenever
# the device advertises subgroup arithmetic and the archive has it, so the BDA
# path must offer the same reduction -- otherwise VKOP_BDA silently downgrades
# attention/norm/softmax/matmul to the shared-memory tree.
vkop_shader_variant(buffer_attention_sg_bda buffer/attention -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_attention_fp16_sg_bda buffer/attention
                    -DFP16 -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_layernorm_sg_bda buffer/layernorm -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_layernorm_fp16_sg_bda buffer/layernorm
                    -DFP16 -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_rmsnorm_sg_bda buffer/rmsnorm -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_rmsnorm_fp16_sg_bda buffer/rmsnorm
                    -DFP16 -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_softmax_sg_bda buffer/softmax -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_softmax_fp16_sg_bda buffer/softmax
                    -DFP16 -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_matmul_sg_bda buffer/matmul -DSUBGROUP -DBDA)
vkop_shader_variant(buffer_matmul_fp16_sg_bda buffer/matmul
                    -DFP16 -DSUBGROUP -DBDA)
# Image LayerNorm's three normalize shapes (W / HW / CHW) all fold sum and
# sum-of-squares through the vec4 tree; the fp32 module is the only build.
vkop_shader_variant(image_layernorm_sg image/layernorm -DSUBGROUP)

# ---------------------------------------------------------------------------
# SPIR-V external archive (vkop_shaders.bin).
#
# Every .spv produced above is packed into a single archive. It is the source
# onnx2vkop filters a model's own subset from (--master-archive) and the file
# the dev binaries read through include/dev_shaders.hpp. Keys inside the
# archive are the folder-derived names (buffer_add, image_add_fp16, ...), which
# are exactly the keys shader_key_for returns, so a lookup needs to know
# nothing about how CMake produced it.
# ---------------------------------------------------------------------------
set(ARCHIVE_ARGS "")
set(ARCHIVE_DEPS "")
foreach(SHADER ${SHADER_FILES})
    file(RELATIVE_PATH SHADER_REL ${SHADER_DIR} ${SHADER})
    string(REPLACE "/" "_" SYM_BASE "${SHADER_REL}")
    get_filename_component(SYM_BASE "${SYM_BASE}" NAME_WE)
    list(APPEND ARCHIVE_ARGS --spv ${SYM_BASE}:${SPIRV_DIR}/${SYM_BASE}.spv)
    list(APPEND ARCHIVE_DEPS ${SPIRV_DIR}/${SYM_BASE}.spv)
endforeach()
foreach(DUAL_NAME ${DUAL_FP16_SHADERS})
    string(REPLACE "/" "_" DUAL_BASE "${DUAL_NAME}")
    list(APPEND ARCHIVE_ARGS
         --spv ${DUAL_BASE}_fp16:${SPIRV_DIR}/${DUAL_BASE}_fp16.spv)
    list(APPEND ARCHIVE_DEPS ${SPIRV_DIR}/${DUAL_BASE}_fp16.spv)
    # Same exclusion as the compile loop above: gather's bf16 module is the
    # -DBF16_TABLE table build, archived under its own name later.
    if(NOT DUAL_NAME STREQUAL "buffer/gather")
    list(APPEND ARCHIVE_ARGS
         --spv ${DUAL_BASE}_bf16:${SPIRV_DIR}/${DUAL_BASE}_bf16.spv)
    list(APPEND ARCHIVE_DEPS ${SPIRV_DIR}/${DUAL_BASE}_bf16.spv)
    endif()
endforeach()
# The -DW8_WIDE build above is neither its own .comp nor a DUAL_FP16_SHADERS
# entry (it is a second define over buffer/matmul.comp), so neither loop picks it
# up. Without this key the archive would lack it and MatMulBuffer::
# w8_wide_pipeline would get a zero-length stub, losing the wide GEMV even
# on the devices whose driver compiles it fine.
list(APPEND ARCHIVE_ARGS
     --spv buffer_matmul_w8_wide_fp16:${SPIRV_FILE_W8WIDE})
list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_W8WIDE})
# Same story for the two 512-lane split-K builds above.
list(APPEND ARCHIVE_ARGS
     --spv buffer_matmul_ksplit512_fp16:${SPIRV_FILE_KS512}
     --spv buffer_matmul_ksplit512_w8_wide_fp16:${SPIRV_FILE_KS512_W8WIDE})
list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_KS512} ${SPIRV_FILE_KS512_W8WIDE})
# The DP4A int8 GEMV, when this glslc could build it. Like the fp8 group an
# absent key is the NORMAL state on an old shaderc, and the host treats it as
# "no bytes for this key": MatMulBuffer::dp4a_pipeline resolves to nullptr and
# an int8-activation MatMul is refused by name rather than run on a float
# kernel. VKOP_DP4A is opt-in, so a model without the key simply never takes
# the route.
if(VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT)
    list(APPEND ARCHIVE_ARGS
         --spv buffer_matmul_ksplit_w8a8_dp4a:${SPIRV_FILE_DP4A}
         --spv buffer_matmul_dp4a_tiled_fp16:${SPIRV_FILE_DP4A_TILED}
         --spv buffer_matmul_dp4a_tiled32_fp16:${SPIRV_FILE_DP4A_TILED32}
         --spv buffer_matmul_dp4a_tiled2_fp16:${SPIRV_FILE_DP4A_TILED2})
    list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_DP4A} ${SPIRV_FILE_DP4A_TILED}
         ${SPIRV_FILE_DP4A_TILED2})
endif()
# The fp8 hardware-decode modules, when this glslc could build them. Absent
# keys are the normal state on an old shaderc, and the host falls back to the
# software decode (MatMulBuffer::f8_hw_pipeline resolves to nullptr).
if(VKOP_GLSLC_HAS_FLOAT8)
    list(APPEND ARCHIVE_ARGS
         --spv buffer_matmul_fp8_hw_fp16:${SPIRV_FILE_F8}
         --spv buffer_matmul_w8_wide_fp8_hw_fp16:${SPIRV_FILE_F8_WIDE}
         --spv buffer_conv2d_fp8_hw:${SPIRV_FILE_CONV_F8}
         --spv buffer_conv2d_fp8_hw_fp16:${SPIRV_FILE_CONV_F8_FP16})
    list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_F8} ${SPIRV_FILE_F8_WIDE}
         ${SPIRV_FILE_CONV_F8} ${SPIRV_FILE_CONV_F8_FP16})
endif()
# The coopvec fp16 GEMV, when this glslc could build it. Absent key is the
# normal state on an old shaderc; the coopvec probe resolves it to nullptr and
# SKIPs rather than dispatching anything.
if(VKOP_GLSLC_HAS_COOPVEC)
    list(APPEND ARCHIVE_ARGS
         --spv coopvec_matmul_coopvec:${SPIRV_FILE_COOPVEC}
         --spv coopvec_matmul_coopvec_vmm:${SPIRV_FILE_COOPVEC_VMM}
         --spv coopvec_matmul_coopvec_vmm_m64:${SPIRV_FILE_COOPVEC_VMM_MID}
         --spv coopvec_matmul_coopvec_vmm_m128:${SPIRV_FILE_COOPVEC_VMM_WIDE}
         --spv coopvec_matmul_coopvec_vmm_swiglu:${SPIRV_FILE_COOPVEC_SWIGLU}
         --spv coopvec_matmul_coopvec_vmm_swiglu_m64:${SPIRV_FILE_COOPVEC_SWIGLU_MID}
         --spv coopvec_matmul_coopvec_vmm_swiglu_m128:${SPIRV_FILE_COOPVEC_SWIGLU_WIDE})
    list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_COOPVEC} ${SPIRV_FILE_COOPVEC_VMM}
         ${SPIRV_FILE_COOPVEC_VMM_MID} ${SPIRV_FILE_COOPVEC_VMM_WIDE}
         ${SPIRV_FILE_COOPVEC_SWIGLU} ${SPIRV_FILE_COOPVEC_SWIGLU_MID}
         ${SPIRV_FILE_COOPVEC_SWIGLU_WIDE})
    # The int8 W8A8 ladder: keys must match ops/Matmul.hpp's
    # coopvec_w8a8_archive_key() -- [N,K] row-major (transB=1) un-suffixed, the
    # converter's [K,N] column-major (transB=0) with _kn, rungs _m64 / _m128.
    foreach(_kn_suf "" "_kn")
        list(APPEND ARCHIVE_ARGS
             --spv coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}:${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}.spv
             --spv coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}_m64:${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}_m64.spv
             --spv coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}_m128:${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}_m128.spv)
        list(APPEND ARCHIVE_DEPS
             ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}.spv
             ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}_m64.spv
             ${SPIRV_DIR}/coopvec_matmul_coopvec_vmm_w8a8${_kn_suf}_m128.spv)
    endforeach()
endif()
# And the fp8 x fp8 cooperative-matrix MatMul (fp8a8): four explicit keys, so
# the SHADER_FILES loop cannot name them. Appended HERE, after the
# set(ARCHIVE_ARGS "") above, because an append at the compile-rule site earlier
# in this file would be discarded by that reset.
if(COOP_FP8_ARCHIVE_KEYS)
    list(LENGTH COOP_FP8_ARCHIVE_KEYS _f8_count)
    math(EXPR _f8_last "${_f8_count} - 1")
    foreach(_i RANGE ${_f8_last})
        list(GET COOP_FP8_ARCHIVE_KEYS ${_i} _k)
        list(GET COOP_FP8_ARCHIVE_FILES ${_i} _kfile)
        list(APPEND ARCHIVE_ARGS --spv ${_k}:${_kfile})
        list(APPEND ARCHIVE_DEPS ${_kfile})
    endforeach()
endif()
# And the int8 (SINT8) cooperative-matrix flash Attention: four keys (two tile
# shapes x two mask dtypes) whose names the SHADER_FILES loop cannot derive.
if(COOP_I8_ARCHIVE_KEYS)
    list(LENGTH COOP_I8_ARCHIVE_KEYS _i8_count)
    math(EXPR _i8_last "${_i8_count} - 1")
    foreach(_i RANGE ${_i8_last})
        list(GET COOP_I8_ARCHIVE_KEYS ${_i} _k)
        list(GET COOP_I8_ARCHIVE_FILES ${_i} _kfile)
        list(APPEND ARCHIVE_ARGS --spv ${_k}:${_kfile})
        list(APPEND ARCHIVE_DEPS ${_kfile})
    endforeach()
endif()
# And the two tile-split-K modules above: same .comp, two defines, so the
# SHADER_FILES loop cannot name them either.
list(APPEND ARCHIVE_ARGS
     --spv buffer_matmul_tiled_ks_split_fp16:${SPIRV_FILE_KS_SPLIT}
     --spv buffer_matmul_tiled_ks_fold_fp16:${SPIRV_FILE_KS_FOLD})
list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_KS_SPLIT} ${SPIRV_FILE_KS_FOLD})
# And the SwiGLU down fold.
list(APPEND ARCHIVE_ARGS
     --spv buffer_matmul_down_act_fp16:${SPIRV_FILE_DOWN_ACT})
list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_DOWN_ACT})
# And the cm2 int8 MatMul, when the build's glslc could emit it (see the
# capability probe above -- SPIRV_FILE_CM2 is unset / stale otherwise).
# VKOP_GLSLC_HAS_CM2 is the gate, NOT `EXISTS`: the .spv exists only after a
# build, so an `EXISTS` test here would depend on whether a previous configure
# happened to leave one behind -- which is exactly how the fp16 key was missing
# from a clean configure while the int8 one (built earlier) was present. The
# capability probe runs at configure time, so this is the condition that is
# actually true whenever the module will be built.
if(VKOP_GLSLC_HAS_CM2)
    list(APPEND ARCHIVE_ARGS
         --spv buffer_matmul_coop_i8_cm2:${SPIRV_FILE_CM2}
         --spv buffer_matmul_coop_f16_cm2:${SPIRV_FILE_CM2_F16})
    list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_CM2} ${SPIRV_FILE_CM2_F16})
endif()
# And the decode-vector kq4 MatMul, when its capability probe passed. No
# selector reads these keys yet (see the measured result at the probe): they
# are packed so a route -- or tools/probes/decode_vec_probe -- can be pointed
# at a build without a separate copy of the .spv.
if(VKOP_GLSLC_HAS_DECODE_VEC)
    list(APPEND ARCHIVE_ARGS
         --spv buffer_matmul_decode_vec_w4:${SPIRV_FILE_DECODE_VEC}
         --spv buffer_matmul_decode_vec_w4_staged:${SPIRV_FILE_DECODE_VEC_STAGED})
    list(APPEND ARCHIVE_DEPS ${SPIRV_FILE_DECODE_VEC}
         ${SPIRV_FILE_DECODE_VEC_STAGED})
endif()
# And for every vkop_shader_variant build: the macro paired each key with its
# .spv, so no per-key line is needed here.
list(LENGTH VARIANT_SPV_KEYS VARIANT_COUNT)
if(VARIANT_COUNT GREATER 0)
    math(EXPR VARIANT_LAST "${VARIANT_COUNT} - 1")
    foreach(VARIANT_INDEX RANGE ${VARIANT_LAST})
        list(GET VARIANT_SPV_KEYS ${VARIANT_INDEX} VARIANT_KEY)
        list(GET VARIANT_SPV_FILES ${VARIANT_INDEX} VARIANT_FILE)
        list(APPEND ARCHIVE_ARGS --spv ${VARIANT_KEY}:${VARIANT_FILE})
        list(APPEND ARCHIVE_DEPS ${VARIANT_FILE})
    endforeach()
endif()

set(VKOP_SHADER_ARCHIVE_FILE ${CMAKE_CURRENT_BINARY_DIR}/vkop_shaders.bin)
# VKOP_SPIRV_OPT: rewrite every module with spirv-opt -O before packing.
#
# ARCHIVE_ARGS is a flat list where "--spv" and "key:path" are SEPARATE
# elements, so this walks it pairwise and only substitutes the path half.
# Each module's target environment comes from its own SPIR-V header word
# (see cmake/spirv_opt_one.cmake): the archive mixes 1.3 and 1.6 modules, and
# spirv-opt refuses a module newer than the environment it is handed.
if(VKOP_SPIRV_OPT)
    find_program(VKOP_SPIRV_OPT_EXECUTABLE NAMES spirv-opt)
    if(NOT VKOP_SPIRV_OPT_EXECUTABLE)
        message(FATAL_ERROR "VKOP_SPIRV_OPT=ON but spirv-opt was not found. "
                            "It ships with spirv-tools (Vulkan SDK).")
    endif()
    set(SPIRV_OPT_DIR ${CMAKE_CURRENT_BINARY_DIR}/spv_opt)
    file(MAKE_DIRECTORY ${SPIRV_OPT_DIR})
    set(ARCHIVE_ARGS_OPT "")
    set(ARCHIVE_DEPS_OPT "")
    set(_expect_path FALSE)
    foreach(_arg IN LISTS ARCHIVE_ARGS)
        if(_expect_path)
            # "key:path" -- split on the FIRST colon only, since a path may
            # contain one.
            string(FIND "${_arg}" ":" _colon)
            string(SUBSTRING "${_arg}" 0 ${_colon} _key)
            math(EXPR _after "${_colon} + 1")
            string(SUBSTRING "${_arg}" ${_after} -1 _src)
            set(_dst ${SPIRV_OPT_DIR}/${_key}.spv)
            add_custom_command(
                OUTPUT ${_dst}
                COMMAND ${CMAKE_COMMAND}
                    -DSRC=${_src} -DDST=${_dst}
                    -DSPIRV_OPT=${VKOP_SPIRV_OPT_EXECUTABLE}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/spirv_opt_one.cmake
                DEPENDS ${_src}
                COMMENT "spirv-opt -O ${_key}"
                VERBATIM)
            list(APPEND ARCHIVE_ARGS_OPT --spv ${_key}:${_dst})
            list(APPEND ARCHIVE_DEPS_OPT ${_dst})
            set(_expect_path FALSE)
        elseif(_arg STREQUAL "--spv")
            set(_expect_path TRUE)
        else()
            list(APPEND ARCHIVE_ARGS_OPT ${_arg})
        endif()
    endforeach()
    if(_expect_path)
        message(FATAL_ERROR "dangling --spv in ARCHIVE_ARGS")
    endif()
    list(APPEND ARCHIVE_DEPS ${ARCHIVE_DEPS_OPT})
    message(STATUS "VKOP_SPIRV_OPT=ON: optimizing every archived module with "
                   "spirv-opt ${VKOP_SPIRV_OPT_EXECUTABLE}")
else()
    set(ARCHIVE_ARGS_OPT ${ARCHIVE_ARGS})
endif()
# The --spv list outgrows CreateProcess's 32767-char command line, so on Windows
# the packer reads the same arguments from a response file, one per line.
if(WIN32)
    set(ARCHIVE_RSP "${CMAKE_CURRENT_BINARY_DIR}/vkop_shaders.rsp")
    string(REPLACE ";" "\n" ARCHIVE_RSP_ARGS "${ARCHIVE_ARGS_OPT}")
    file(WRITE "${ARCHIVE_RSP}"
         "--output\n${VKOP_SHADER_ARCHIVE_FILE}\n${ARCHIVE_RSP_ARGS}\n")
    set(ARCHIVE_CLI_ARGS "@${ARCHIVE_RSP}")
else()
    set(ARCHIVE_CLI_ARGS --output "${VKOP_SHADER_ARCHIVE_FILE}" ${ARCHIVE_ARGS_OPT})
endif()
add_custom_command(
    OUTPUT ${VKOP_SHADER_ARCHIVE_FILE}
    COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/spv_to_archive.py
        ${ARCHIVE_CLI_ARGS}
    DEPENDS ${ARCHIVE_DEPS} ${CMAKE_CURRENT_SOURCE_DIR}/tools/spv_to_archive.py
    COMMENT "Packing SPIR-V shaders into vkop_shaders.bin archive"
)
add_custom_target(shader_archive ALL DEPENDS ${VKOP_SHADER_ARCHIVE_FILE})
add_dependencies(shader_archive compile_shaders)
else()
# Android/NDK builds ship the SPIR-V inside each model's .vkopbin and do not
# have glslc or Python on the target build side; keep the target names so the
# rest of the CMake graph resolves.
message(STATUS "VKOP_BUILD_SHADERS=OFF: skipping shader compilation and archive")
add_custom_target(compile_shaders)
add_custom_target(shader_archive)
set(VKOP_SHADER_ARCHIVE_FILE "")
endif()


# Metal bridges between Vulkan submits (Apple only; elsewhere the headers'
# inline stubs report unsupported). Two capability tiers, compiled
# independently:
#
#   Metal 3 (core/Metal3Bridge.mm): plain MSL 3 compute GEMV for decode-sized
#     MatMul. Runs on any Metal GPU (Intel/AMD Macs included) and needs only
#     the default Metal SDK, so it is built whenever an Objective-C++
#     compiler works. On the Intel-Mac g++-14 toolchain OBJCXX is pinned to
#     clang++ -- the C++ compiler stays g++, only the .mm files use clang.
#   Metal 4 (core/MetalBridge.mm): tensor-op kernels for Apple Silicon matrix
#     units (prefill-sized M). Needs a macOS 26+ SDK whose Metal headers
#     declare MTLLanguageVersion4_0 / MetalPerformancePrimitives; on older
#     SDKs the file does not compile at all and the header's stubs are used.
#     The runtime gate (@available(macOS 26.0), device tensor support) still
#     decides per device, so an Apple Silicon Mac on an older OS keeps Vulkan.
set(VKOP_METAL_BRIDGE OFF)
set(VKOP_METAL3_BRIDGE OFF)
if(APPLE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(_metal_objcxx "${CMAKE_CXX_COMPILER}")
    else()
        find_program(VKOP_METAL_OBJCXX_COMPILER NAMES clang++
            PATHS /usr/bin /Library/Developer/CommandLineTools/usr/bin NO_DEFAULT_PATH)
        if(NOT VKOP_METAL_OBJCXX_COMPILER)
            find_program(VKOP_METAL_OBJCXX_COMPILER NAMES clang++)
        endif()
        if(VKOP_METAL_OBJCXX_COMPILER)
            set(_metal_objcxx "${VKOP_METAL_OBJCXX_COMPILER}")
        endif()
    endif()
    if(_metal_objcxx)
        set(_metal_probe "${CMAKE_CURRENT_BINARY_DIR}/metal_objcxx_probe.mm")
        file(WRITE "${_metal_probe}"
            "#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\nint main(){return MTLCreateSystemDefaultDevice()?0:1;}\n")
        execute_process(COMMAND "${_metal_objcxx}" -fobjc-arc -fsyntax-only "${_metal_probe}"
            RESULT_VARIABLE _metal_probe_rc OUTPUT_QUIET ERROR_QUIET)
        if(_metal_probe_rc EQUAL 0)
            set(VKOP_METAL_OBJCXX_OK ON)
        endif()
    endif()
    if(VKOP_METAL_OBJCXX_OK)
        # The Objective-C++ compiler is the probed clang (same as C++ when
        # that is clang, /usr/bin/clang++ beside g++-14). An explicit
        # -DCMAKE_OBJCXX_COMPILER=... still wins.
        if(NOT CMAKE_OBJCXX_COMPILER)
            set(CMAKE_OBJCXX_COMPILER "${_metal_objcxx}" CACHE FILEPATH
                "Objective-C++ compiler for the Metal bridges")
        endif()
        enable_language(OBJCXX)
        set(VKOP_METAL3_BRIDGE ON)
        list(APPEND SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/core/Metal3Bridge.mm)
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/core/Metal3Bridge.mm
            PROPERTIES LANGUAGE OBJCXX
                       COMPILE_FLAGS "-fobjc-arc")
        set(_metal4_probe "${CMAKE_CURRENT_BINARY_DIR}/metal4_sdk_probe.mm")
        file(WRITE "${_metal4_probe}"
            "#import <Metal/Metal.h>\nint main(){return (int)MTLLanguageVersion4_0;}\n")
        execute_process(COMMAND "${_metal_objcxx}" -fobjc-arc -fsyntax-only "${_metal4_probe}"
            RESULT_VARIABLE _metal4_probe_rc OUTPUT_QUIET ERROR_QUIET)
        if(_metal4_probe_rc EQUAL 0)
            set(VKOP_METAL_BRIDGE ON)
            list(APPEND SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/core/MetalBridge.mm)
            set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/core/MetalBridge.mm
                PROPERTIES LANGUAGE OBJCXX
                           COMPILE_FLAGS "-fobjc-arc -fno-objc-msgsend-selector-stubs -fno-objc-msgsend-class-selector-stubs")
        endif()
        message(STATUS "Metal bridges: Metal3=${VKOP_METAL3_BRIDGE} Metal4=${VKOP_METAL_BRIDGE} (ObjC++: ${_metal_objcxx})")
    endif()
endif()
# Add executable
add_library(vkop ${SRC_FILES})
if(VKOP_METAL3_BRIDGE OR VKOP_METAL_BRIDGE)
    target_link_libraries(vkop PUBLIC "-framework Metal" "-framework Foundation" "-lobjc")
endif()
if(VKOP_METAL_BRIDGE)
    target_compile_definitions(vkop PUBLIC VKOP_METAL_BRIDGE=1)
endif()

# CUDA bridge (core/CudaBridge.cpp): compile the cp.async GEMM kernel to PTX
# with nvcc at build time and embed it as a header the bridge includes. The PTX
# is the portable artifact (the driver JITs it for the device); no CUDA runtime
# is linked, so the .cu source is never part of the library -- it is a
# custom-command input. gated on finding nvcc; -DVKOP_CUDA_BRIDGE=OFF (default)
# or a host without nvcc leaves the header's stubs, exactly like MetalBridge.
# Decode-attention kernel geometry. ATTN_REP is the GQA group size the PTX is
# compiled for (Qwen3-VL: 16 heads / 8 kv heads = 2); the host gate refuses any
# shape whose rep differs, so a mismatch costs the route, never an answer.
# ATTN_WARPS is KV rows in flight per workgroup and ATTN_CHUNK the rows scored
# per softmax rescale -- both measured on b3, see the kernel's header comment.
# The rep value reaches the host gate through a compile definition below.
set(VKOP_CUDA_ATTN_REP 2 CACHE STRING "GQA group size the decode-attention PTX serves")
set(VKOP_CUDA_ATTN_WARPS 8 CACHE STRING "warps per decode-attention workgroup")
set(VKOP_CUDA_ATTN_CHUNK 4 CACHE STRING "KV rows per softmax rescale")
set(VKOP_CUDA_ATTN_FLASH_M 16 CACHE STRING "Query (head,row) pairs per warp in the CUDA flash attention kernel")
if(VKOP_CUDA_BRIDGE)
    # VKOP_NVCC_EXECUTABLE may be given explicitly: the tcgen05 arm needs an
    # nvcc that knows sm_101a, which the system CUDA (12.0 here) does not --
    # only the Thor SDK's 12.8 does. The PTX arms do not care, so this stays an
    # override rather than a new default.
    if(NOT VKOP_NVCC_EXECUTABLE)
        find_program(VKOP_NVCC_EXECUTABLE nvcc)
    endif()
    if(NOT VKOP_NVCC_EXECUTABLE)
        message(FATAL_ERROR "VKOP_CUDA_BRIDGE=ON but nvcc was not found")
    endif()
    # The arch the PTX targets. sm_89 (Ada) is what the probe was validated on;
    # override on another target (the PTX JITs, but the .target decides which
    # instructions nvcc emits, and cp.async needs sm_80+).
    if(NOT VKOP_CUDA_ARCH)
        set(VKOP_CUDA_ARCH sm_89)
    endif()
    set(VKOP_CUDA_GEMM_PTX ${CMAKE_CURRENT_BINARY_DIR}/gemm_f16_swz.ptx)
    set(VKOP_CUDA_GEMM_PTX_H ${CMAKE_CURRENT_BINARY_DIR}/gemm_f16_swz_ptx.h)
    set(VKOP_CUDA_GEMM_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/probes/cuda_launch/kernels/gemm_f16_swz.cu)
    # nvcc from the split "cuda_nvcc" package does not carry the runtime headers
    # (cuda_runtime.h lives in cuda_cudart, cuda_fp16.h in cuda_cccl), so the
    # kernel's includes fail unless those sibling include/ dirs are on the
    # search path. The split layout is <root>/{cuda_nvcc,cuda_cudart,...}/bin
    # and .../targets/x86_64-linux/include; look two and three levels up from
    # the executable for both that and the unified <root>/targets/... form. A
    # normal unified toolkit already finds its own headers and needs nothing.
    get_filename_component(VKOP_CUDA_NVCC_BIN "${VKOP_NVCC_EXECUTABLE}" DIRECTORY)
    get_filename_component(VKOP_CUDA_NVCC_PKG "${VKOP_CUDA_NVCC_BIN}" DIRECTORY)
    get_filename_component(VKOP_CUDA_NVCC_ROOT "${VKOP_CUDA_NVCC_PKG}" DIRECTORY)
    set(VKOP_CUDA_INCLUDE_FLAGS "")
    set(VKOP_CUDA_SPLIT_INCLUDES "")
    foreach(_pkg cudart cccl crt)
        foreach(_base "${VKOP_CUDA_NVCC_ROOT}" "${VKOP_CUDA_NVCC_PKG}")
            set(_inc "${_base}/cuda_${_pkg}/targets/x86_64-linux/include")
            if(IS_DIRECTORY "${_inc}")
                list(APPEND VKOP_CUDA_SPLIT_INCLUDES "${_inc}")
            endif()
        endforeach()
    endforeach()
    # Split toolkits keep libcu++ (<cuda/atomic>, <cuda/ptx>) under cccl/.
    foreach(_base "${VKOP_CUDA_NVCC_ROOT}" "${VKOP_CUDA_NVCC_PKG}")
        set(_inc "${_base}/cuda_cccl/targets/x86_64-linux/include/cccl")
        if(IS_DIRECTORY "${_inc}")
            list(APPEND VKOP_CUDA_SPLIT_INCLUDES "${_inc}")
        endif()
    endforeach()
    if(VKOP_CUDA_SPLIT_INCLUDES)
        list(REMOVE_DUPLICATES VKOP_CUDA_SPLIT_INCLUDES)
        foreach(_inc ${VKOP_CUDA_SPLIT_INCLUDES})
            list(APPEND VKOP_CUDA_INCLUDE_FLAGS -I${_inc})
        endforeach()
        message(STATUS "CUDA bridge: extra headers from ${VKOP_CUDA_SPLIT_INCLUDES}")
    endif()
    add_custom_command(
        OUTPUT ${VKOP_CUDA_GEMM_PTX}
        COMMAND ${VKOP_NVCC_EXECUTABLE} -ptx -std=c++17 -arch=${VKOP_CUDA_ARCH}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -o ${VKOP_CUDA_GEMM_PTX}.raw ${VKOP_CUDA_GEMM_SRC}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_floor_version.py
                --input ${VKOP_CUDA_GEMM_PTX}.raw
                --output ${VKOP_CUDA_GEMM_PTX}
        DEPENDS ${VKOP_CUDA_GEMM_SRC}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_floor_version.py
        COMMENT "Compiling the CUDA GEMM kernel to PTX (${VKOP_CUDA_ARCH})"
    )
    add_custom_command(
        OUTPUT ${VKOP_CUDA_GEMM_PTX_H}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
                --input ${VKOP_CUDA_GEMM_PTX}
                --output ${VKOP_CUDA_GEMM_PTX_H}
                --array kGemmF16SwzPtx
        DEPENDS ${VKOP_CUDA_GEMM_PTX}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
        COMMENT "Embedding the GEMM PTX as a C header"
    )
    # TMA GEMM: a second PTX, compiled for an sm_90+ target only. Its source is
    # wrapped in `#if __CUDA_ARCH__ >= 900`, so an sm_89 build of it is empty --
    # that is intentional: b3 (Ada, sm_89) has no TMA and keeps the cp.async
    # kernel above. VKOP_CUDA_ARCH_TMA defaults to the same arch, so a b3 build
    # embeds nothing extra. For Thor (cc 10.1) set VKOP_CUDA_ARCH_TMA=sm_90:
    # nvcc has no sm_101 target (13.3 tops out at sm_100/103/110/120), and the
    # driver JITs a .version 8.0 / .target sm_90 blob to cc 10.1 correctly --
    # that is the exact artifact the TMA probe validated on the board. Both PTX
    # blobs are embedded; the bridge picks at runtime by whether the TMA entry
    # points exist and VKOP_CUDA_TMA is set.
    if(NOT VKOP_CUDA_ARCH_TMA)
        set(VKOP_CUDA_ARCH_TMA ${VKOP_CUDA_ARCH})
    endif()
    set(VKOP_CUDA_TMA_PTX ${CMAKE_CURRENT_BINARY_DIR}/gemm_tma.ptx)
    set(VKOP_CUDA_TMA_PTX_H ${CMAKE_CURRENT_BINARY_DIR}/gemm_tma_ptx.h)
    set(VKOP_CUDA_TMA_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/probes/cuda_launch/kernels/gemm_tma.cu)
    add_custom_command(
        OUTPUT ${VKOP_CUDA_TMA_PTX}
        COMMAND ${VKOP_NVCC_EXECUTABLE} -ptx -std=c++17 -arch=${VKOP_CUDA_ARCH_TMA}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -o ${VKOP_CUDA_TMA_PTX} ${VKOP_CUDA_TMA_SRC}
        DEPENDS ${VKOP_CUDA_TMA_SRC}
        COMMENT "Compiling the TMA GEMM kernel to PTX (${VKOP_CUDA_ARCH_TMA})"
    )
    add_custom_command(
        OUTPUT ${VKOP_CUDA_TMA_PTX_H}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
                --input ${VKOP_CUDA_TMA_PTX}
                --output ${VKOP_CUDA_TMA_PTX_H}
                --array kGemmTmaPtx
        DEPENDS ${VKOP_CUDA_TMA_PTX}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
        COMMENT "Embedding the TMA GEMM PTX as a C header"
    )
    add_custom_target(cuda_gemm_ptx DEPENDS ${VKOP_CUDA_GEMM_PTX_H}
                      ${VKOP_CUDA_TMA_PTX_H})
    # Decode attention (q_len == 1 over a KV cache). A GEMV, not a GEMM: the
    # Vulkan row kernel that serves it streams K/V at 50-91 GB/s where the
    # device's cold-cache ceiling is 294 GB/s (measured on b3, L=512..4096), so
    # the kernel is bandwidth-bound by construction and this one reaches 90-98%
    # of that ceiling. Built as its own PTX so a model without a cache pays
    # nothing for it beyond the embedded bytes.
    set(VKOP_CUDA_ATTN_PTX ${CMAKE_CURRENT_BINARY_DIR}/attn_decode_f16.ptx)
    set(VKOP_CUDA_ATTN_PTX_H ${CMAKE_CURRENT_BINARY_DIR}/attn_decode_f16_ptx.h)
    set(VKOP_CUDA_ATTN_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/probes/cuda_launch/kernels/attn_decode_f16.cu)
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_PTX}
        COMMAND ${VKOP_NVCC_EXECUTABLE} -ptx -std=c++17 -arch=${VKOP_CUDA_ARCH}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -DATTN_REP=${VKOP_CUDA_ATTN_REP}
                -DATTN_WARPS=${VKOP_CUDA_ATTN_WARPS}
                -DATTN_CHUNK=${VKOP_CUDA_ATTN_CHUNK}
                -DATTN_FLASH_M=${VKOP_CUDA_ATTN_FLASH_M}
                -o ${VKOP_CUDA_ATTN_PTX} ${VKOP_CUDA_ATTN_SRC}
        DEPENDS ${VKOP_CUDA_ATTN_SRC}
        COMMENT "Compiling the CUDA decode-attention kernel to PTX (${VKOP_CUDA_ARCH})"
    )
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_PTX_H}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
                --input ${VKOP_CUDA_ATTN_PTX}
                --output ${VKOP_CUDA_ATTN_PTX_H}
                --array kAttnDecodeF16Ptx
        DEPENDS ${VKOP_CUDA_ATTN_PTX}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
        COMMENT "Embedding the decode-attention PTX as a C header"
    )
    list(APPEND VKOP_CUDA_PTX_HEADERS ${VKOP_CUDA_ATTN_PTX_H})
    # bf16 cache-less flash attention (ATTN_REP=1, MHA): the same source
    # compiled again with -DATTN_BF16=1 for the bf16 mma and the REP=1 flash
    # geometry (BR=128). Its own PTX so the fp16 blob is untouched.
    set(VKOP_CUDA_ATTN_BF16_PTX ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16.ptx)
    set(VKOP_CUDA_ATTN_BF16_PTX_H
        ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16_ptx.h)
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_PTX}
        COMMAND ${VKOP_NVCC_EXECUTABLE} -ptx -std=c++17 -arch=${VKOP_CUDA_ARCH}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -DATTN_REP=1
                -DATTN_WARPS=${VKOP_CUDA_ATTN_WARPS}
                -DATTN_CHUNK=${VKOP_CUDA_ATTN_CHUNK}
                -DATTN_FLASH_M=${VKOP_CUDA_ATTN_FLASH_M}
                -DATTN_BF16=1
                -o ${VKOP_CUDA_ATTN_BF16_PTX} ${VKOP_CUDA_ATTN_SRC}
        DEPENDS ${VKOP_CUDA_ATTN_SRC}
        COMMENT "Compiling the CUDA bf16 flash-attention kernel to PTX (${VKOP_CUDA_ARCH})"
    )
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_PTX_H}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
                --input ${VKOP_CUDA_ATTN_BF16_PTX}
                --output ${VKOP_CUDA_ATTN_BF16_PTX_H}
                --array kAttnFlashBf16Ptx
        DEPENDS ${VKOP_CUDA_ATTN_BF16_PTX}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
        COMMENT "Embedding the bf16 flash-attention PTX as a C header"
    )
    list(APPEND VKOP_CUDA_PTX_HEADERS ${VKOP_CUDA_ATTN_BF16_PTX_H})
    # bf16 SASS arm: the same kernel compiled to a cubin. The driver's PTX
    # JIT schedules the same PTX noticeably worse than nvcc's own ptxas --
    # measured on b3 with identical PTX: 58.2 vs 66.9 TF/s at S=19804
    # (wait-stall 1.86 vs 1.23). The cubin is arch-locked, so the runtime
    # gate (attn_bf16_cubin_available) requires an exact compute-capability
    # match and otherwise falls back to the PTX blob.
    set(VKOP_CUDA_ATTN_BF16_CUBIN
        ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16.cubin)
    set(VKOP_CUDA_ATTN_BF16_CUBIN_H
        ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16_cubin.h)
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_CUBIN}
        COMMAND ${VKOP_NVCC_EXECUTABLE} -cubin -std=c++17 -arch=${VKOP_CUDA_ARCH}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -DATTN_REP=1
                -DATTN_WARPS=${VKOP_CUDA_ATTN_WARPS}
                -DATTN_CHUNK=${VKOP_CUDA_ATTN_CHUNK}
                -DATTN_FLASH_M=${VKOP_CUDA_ATTN_FLASH_M}
                -DATTN_BF16=1
                -o ${VKOP_CUDA_ATTN_BF16_CUBIN} ${VKOP_CUDA_ATTN_SRC}
        DEPENDS ${VKOP_CUDA_ATTN_SRC}
        COMMENT "Compiling the CUDA bf16 flash-attention kernel to SASS (${VKOP_CUDA_ARCH})"
    )
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_CUBIN_H}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
                --input ${VKOP_CUDA_ATTN_BF16_CUBIN}
                --output ${VKOP_CUDA_ATTN_BF16_CUBIN_H}
                --array kAttnFlashBf16Cubin
                --size kAttnFlashBf16CubinSize
        DEPENDS ${VKOP_CUDA_ATTN_BF16_CUBIN}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
        COMMENT "Embedding the bf16 flash-attention CUBIN as a C header"
    )
    list(APPEND VKOP_CUDA_PTX_HEADERS ${VKOP_CUDA_ATTN_BF16_CUBIN_H})
    # bf16 cache-less flash with the cp.async double-buffered K/V staging
    # (ATTN_DBUF=1): the MODE 3 fast_stage path needs 2*FlashShm = 69632 B of
    # dynamic shared memory, over the 49152 B cap of the in-command-buffer
    # launch route. It is built as its own PTX+CUBIN pair and consumed only by
    # the libcuda fallback in CudaBridge.cpp (cuFuncSetAttribute(8, 69632)).
    set(VKOP_CUDA_ATTN_BF16_DBUF_PTX
        ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16_dbuf.ptx)
    set(VKOP_CUDA_ATTN_BF16_DBUF_PTX_H
        ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16_dbuf_ptx.h)
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_DBUF_PTX}
        COMMAND ${VKOP_NVCC_EXECUTABLE} -ptx -std=c++17 -arch=${VKOP_CUDA_ARCH}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -DATTN_REP=1
                -DATTN_WARPS=${VKOP_CUDA_ATTN_WARPS}
                -DATTN_CHUNK=${VKOP_CUDA_ATTN_CHUNK}
                -DATTN_FLASH_M=${VKOP_CUDA_ATTN_FLASH_M}
                -DATTN_BF16=1
                -DATTN_DBUF=1
                -o ${VKOP_CUDA_ATTN_BF16_DBUF_PTX} ${VKOP_CUDA_ATTN_SRC}
        DEPENDS ${VKOP_CUDA_ATTN_SRC}
        COMMENT "Compiling the CUDA bf16 flash-attention dbuf kernel to PTX (${VKOP_CUDA_ARCH})"
    )
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_DBUF_PTX_H}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
                --input ${VKOP_CUDA_ATTN_BF16_DBUF_PTX}
                --output ${VKOP_CUDA_ATTN_BF16_DBUF_PTX_H}
                --array kAttnFlashBf16DbufPtx
        DEPENDS ${VKOP_CUDA_ATTN_BF16_DBUF_PTX}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
        COMMENT "Embedding the bf16 flash-attention dbuf PTX as a C header"
    )
    list(APPEND VKOP_CUDA_PTX_HEADERS ${VKOP_CUDA_ATTN_BF16_DBUF_PTX_H})
    set(VKOP_CUDA_ATTN_BF16_DBUF_CUBIN
        ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16_dbuf.cubin)
    set(VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H
        ${CMAKE_CURRENT_BINARY_DIR}/attn_flash_bf16_dbuf_cubin.h)
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN}
        COMMAND ${VKOP_NVCC_EXECUTABLE} -cubin -std=c++17 -arch=${VKOP_CUDA_ARCH}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -DATTN_REP=1
                -DATTN_WARPS=${VKOP_CUDA_ATTN_WARPS}
                -DATTN_CHUNK=${VKOP_CUDA_ATTN_CHUNK}
                -DATTN_FLASH_M=${VKOP_CUDA_ATTN_FLASH_M}
                -DATTN_BF16=1
                -DATTN_DBUF=1
                -o ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN} ${VKOP_CUDA_ATTN_SRC}
        DEPENDS ${VKOP_CUDA_ATTN_SRC}
        COMMENT "Compiling the CUDA bf16 flash-attention dbuf kernel to SASS (${VKOP_CUDA_ARCH})"
    )
    add_custom_command(
        OUTPUT ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
                --input ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN}
                --output ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H}
                --array kAttnFlashBf16DbufCubin
                --size kAttnFlashBf16DbufCubinSize
        DEPENDS ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
        COMMENT "Embedding the bf16 flash-attention dbuf CUBIN as a C header"
    )
    list(APPEND VKOP_CUDA_PTX_HEADERS ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H})
    string(REGEX MATCH "sm_([0-9]+)" _attn_bf16_arch_m "${VKOP_CUDA_ARCH}")
    if(NOT _attn_bf16_arch_m)
        message(FATAL_ERROR
            "VKOP_CUDA_ARCH ('${VKOP_CUDA_ARCH}') is not an sm_<digits> target.")
    endif()
    math(EXPR VKOP_CUDA_ATTN_BF16_CC "${CMAKE_MATCH_1} / 10")
    math(EXPR VKOP_CUDA_ATTN_BF16_CC_MINOR "${CMAKE_MATCH_1} % 10")
    # H3 fp8 (E4M3) self-attention: three entries in one source
    # (kernels/attn_flash_h3f8.cu) -- row-quantize Q/K, tile-transposed
    # quantize V, and the m16n8k32 e4m3 attention. Its own PTX+CUBIN (the
    # source has no relation to attn_decode_f16.cu's flash body). Consumed
    # only by the libcuda fallback (VKOP_CUDA_FALLBACK), like the dbuf arm:
    # the attention entry needs three launches in order on ONE stream.
    #
    # The E4M3 instructions need nvcc >= 12.8 for sm_89: the 12.0 ptxas
    # rejects cvt.e4m3x2 / mma.e4m3 with "requires .target sm_90 or higher",
    # while a newer toolkit publicises the same PTX for sm_89. Probe the
    # toolchain with a tiny kernel; when it cannot assemble the blob, leave
    # VKOP_CUDA_ATTN_H3F8_*_H undefined so CudaBridge compiles its stubs and
    # the route is never offered (the device/route gate then declines).
    set(_h3f8_probe_src ${CMAKE_CURRENT_BINARY_DIR}/h3f8_probe.cu)
    set(_h3f8_probe_out ${CMAKE_CURRENT_BINARY_DIR}/h3f8_probe.cubin)
    file(WRITE ${_h3f8_probe_src} "
#include <stdint.h>
__global__ void h3f8_probe(uint32_t *o, float a, float b) {
    uint16_t h;
    asm(\"{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\" : \"=h\"(h) : \"f\"(a), \"f\"(b));
    uint32_t x = h | ((uint32_t)h << 16);
    float d[4] = {0, 0, 0, 0};
    asm(\"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\"
        : \"+f\"(d[0]), \"+f\"(d[1]), \"+f\"(d[2]), \"+f\"(d[3])
        : \"r\"(x), \"r\"(x), \"r\"(x), \"r\"(x), \"r\"(x), \"r\"(x));
    o[0] = (uint32_t)d[0];
}
")
    file(REMOVE ${_h3f8_probe_out})
    execute_process(
        COMMAND ${VKOP_NVCC_EXECUTABLE} -cubin -std=c++17 -arch=${VKOP_CUDA_ARCH}
                ${VKOP_CUDA_INCLUDE_FLAGS}
                -o ${_h3f8_probe_out} ${_h3f8_probe_src}
        RESULT_VARIABLE _h3f8_probe_rc OUTPUT_QUIET ERROR_QUIET)
    if(_h3f8_probe_rc EQUAL 0 AND EXISTS ${_h3f8_probe_out})
        set(VKOP_CUDA_H3F8_AVAILABLE TRUE)
    else()
        set(VKOP_CUDA_H3F8_AVAILABLE FALSE)
        message(STATUS "H3 fp8 attention: not built (${VKOP_NVCC_EXECUTABLE} "
                       "cannot assemble E4M3 MMA for ${VKOP_CUDA_ARCH})")
    endif()
    file(REMOVE ${_h3f8_probe_src} ${_h3f8_probe_out})
    if(VKOP_CUDA_H3F8_AVAILABLE)
        set(VKOP_CUDA_ATTN_H3F8_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/probes/cuda_launch/kernels/attn_flash_h3f8.cu)
        set(VKOP_CUDA_ATTN_H3F8_PTX ${CMAKE_CURRENT_BINARY_DIR}/attn_h3f8.ptx)
        set(VKOP_CUDA_ATTN_H3F8_PTX_H
            ${CMAKE_CURRENT_BINARY_DIR}/attn_h3f8_ptx.h)
        add_custom_command(
            OUTPUT ${VKOP_CUDA_ATTN_H3F8_PTX}
            COMMAND ${VKOP_NVCC_EXECUTABLE} -ptx -std=c++17 -arch=${VKOP_CUDA_ARCH}
                    ${VKOP_CUDA_INCLUDE_FLAGS}
                    -o ${VKOP_CUDA_ATTN_H3F8_PTX} ${VKOP_CUDA_ATTN_H3F8_SRC}
            DEPENDS ${VKOP_CUDA_ATTN_H3F8_SRC}
            COMMENT "Compiling the CUDA H3 fp8 attention kernel to PTX (${VKOP_CUDA_ARCH})"
        )
        add_custom_command(
            OUTPUT ${VKOP_CUDA_ATTN_H3F8_PTX_H}
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
                    --input ${VKOP_CUDA_ATTN_H3F8_PTX}
                    --output ${VKOP_CUDA_ATTN_H3F8_PTX_H}
                    --array kAttnH3F8Ptx
            DEPENDS ${VKOP_CUDA_ATTN_H3F8_PTX}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_to_header.py
            COMMENT "Embedding the H3 fp8 attention PTX as a C header"
        )
        list(APPEND VKOP_CUDA_PTX_HEADERS ${VKOP_CUDA_ATTN_H3F8_PTX_H})
        set(VKOP_CUDA_ATTN_H3F8_CUBIN
            ${CMAKE_CURRENT_BINARY_DIR}/attn_h3f8.cubin)
        set(VKOP_CUDA_ATTN_H3F8_CUBIN_H
            ${CMAKE_CURRENT_BINARY_DIR}/attn_h3f8_cubin.h)
        add_custom_command(
            OUTPUT ${VKOP_CUDA_ATTN_H3F8_CUBIN}
            COMMAND ${VKOP_NVCC_EXECUTABLE} -cubin -std=c++17 -arch=${VKOP_CUDA_ARCH}
                    ${VKOP_CUDA_INCLUDE_FLAGS}
                    -o ${VKOP_CUDA_ATTN_H3F8_CUBIN} ${VKOP_CUDA_ATTN_H3F8_SRC}
            DEPENDS ${VKOP_CUDA_ATTN_H3F8_SRC}
            COMMENT "Compiling the CUDA H3 fp8 attention kernel to SASS (${VKOP_CUDA_ARCH})"
        )
        add_custom_command(
            OUTPUT ${VKOP_CUDA_ATTN_H3F8_CUBIN_H}
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
                    --input ${VKOP_CUDA_ATTN_H3F8_CUBIN}
                    --output ${VKOP_CUDA_ATTN_H3F8_CUBIN_H}
                    --array kAttnH3F8Cubin
                    --size kAttnH3F8CubinSize
            DEPENDS ${VKOP_CUDA_ATTN_H3F8_CUBIN}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
            COMMENT "Embedding the H3 fp8 attention CUBIN as a C header"
        )
        list(APPEND VKOP_CUDA_PTX_HEADERS ${VKOP_CUDA_ATTN_H3F8_CUBIN_H})
        add_custom_target(cuda_attn_h3f8
                          DEPENDS ${VKOP_CUDA_ATTN_H3F8_PTX_H}
                                  ${VKOP_CUDA_ATTN_H3F8_CUBIN_H})
    endif()
    add_custom_target(cuda_attn_ptx
                      DEPENDS ${VKOP_CUDA_ATTN_PTX_H} ${VKOP_CUDA_ATTN_BF16_PTX_H}
                              ${VKOP_CUDA_ATTN_BF16_CUBIN_H}
                              ${VKOP_CUDA_ATTN_BF16_DBUF_PTX_H}
                              ${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H})
    # tcgen05 (Blackwell SM100/SM101 UMMA): a CUBIN, not PTX. The driver's PTX
    # JIT rejects tcgen05 instructions, so this arm can only ship precompiled
    # SASS -- which makes it the one CUDA artifact here that is arch-locked.
    # VKOP_CUDA_ARCH_TCGEN05 must name a Blackwell target (sm_100a/sm_101a);
    # when it does not, nothing is built and VKOP_CUDA_TCGEN05_CUBIN_H is left
    # undefined, so CudaBridge compiles its stubs and the route is never
    # offered. That is the compile-time half of the device gate; the runtime
    # half is a compute-capability query (CudaBridge::tcgen05_available).
    if(VKOP_CUDA_ARCH_TCGEN05)
        # The kernel is SELF-CONTAINED: it needs only <cuda_fp16.h> and inline
        # asm. An earlier revision was written against CUTLASS's CuTe headers,
        # which are NOT vendored here, so the build had to be pointed at an
        # external CUTLASS 4.2 include/ tree; that revision has been removed.
        # The UMMA instruction, both descriptors and the TMEM read are now
        # spelled out directly (the kernel's header documents the derivation and
        # the SASS-verified constants), so no CUTLASS is required.
        set(VKOP_CUDA_TCGEN05_CUBIN
            ${CMAKE_CURRENT_BINARY_DIR}/gemm_tcgen05.cubin)
        set(VKOP_CUDA_TCGEN05_CUBIN_H
            ${CMAKE_CURRENT_BINARY_DIR}/gemm_tcgen05_cubin.h)
        set(VKOP_CUDA_TCGEN05_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/probes/cuda_launch/kernels/gemm_tcgen05_2sm.cu)
        # -cubin (SASS), not -ptx. NSTAGES=5 is the depth the 227 KiB smem
        # opt-in allows (5*32 KiB ring + 64 KiB epilogue + slack = 231424 B)
        # and is what the measured numbers in the cuda_launch README use.
        add_custom_command(
            OUTPUT ${VKOP_CUDA_TCGEN05_CUBIN}
            COMMAND ${VKOP_NVCC_EXECUTABLE} -cubin -std=c++17
                    -arch=${VKOP_CUDA_ARCH_TCGEN05}
                    -DNSTAGES=5
                    ${VKOP_CUDA_INCLUDE_FLAGS}
                    -o ${VKOP_CUDA_TCGEN05_CUBIN} ${VKOP_CUDA_TCGEN05_SRC}
            DEPENDS ${VKOP_CUDA_TCGEN05_SRC}
            COMMENT "Compiling the tcgen05 GEMM to SASS (${VKOP_CUDA_ARCH_TCGEN05})"
        )
        add_custom_command(
            OUTPUT ${VKOP_CUDA_TCGEN05_CUBIN_H}
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
                    --input ${VKOP_CUDA_TCGEN05_CUBIN}
                    --output ${VKOP_CUDA_TCGEN05_CUBIN_H}
                    --array kTcgen05Cubin
                    --size kTcgen05CubinSize
            DEPENDS ${VKOP_CUDA_TCGEN05_CUBIN}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
            COMMENT "Embedding the tcgen05 CUBIN as a C header"
        )
        list(APPEND VKOP_CUDA_TCGEN05_OUT ${VKOP_CUDA_TCGEN05_CUBIN_H})
        add_custom_target(cuda_tcgen05 DEPENDS ${VKOP_CUDA_TCGEN05_CUBIN_H})
        add_dependencies(vkop cuda_tcgen05)
        # The SASS is ARCHITECTURE-SPECIFIC: sm_101a code does not run on an
        # sm_100 part (the 'a' suffix explicitly drops the cross-minor
        # compatibility plain sm_100 keeps). Encode the arch this blob was built
        # for so the runtime gate can require an EXACT compute-capability match
        # instead of merely "cc 10.x" -- otherwise a cc 10.0 device would be
        # offered the route, the cubin load would fail, and the decline would
        # come from a module-load error rather than the capability check.
        string(REGEX MATCH "sm_([0-9]+)" _tcgen05_arch_m ${VKOP_CUDA_ARCH_TCGEN05})
        if(NOT _tcgen05_arch_m)
            message(FATAL_ERROR
                "VKOP_CUDA_ARCH_TCGEN05 ('${VKOP_CUDA_ARCH_TCGEN05}') is not "
                "an sm_<digits> target.")
        endif()
        math(EXPR VKOP_CUDA_TCGEN05_CC "${CMAKE_MATCH_1} / 10")
        math(EXPR VKOP_CUDA_TCGEN05_CC_MINOR "${CMAKE_MATCH_1} % 10")
        target_compile_definitions(vkop PRIVATE
            "VKOP_CUDA_TCGEN05_CUBIN_H=\"${VKOP_CUDA_TCGEN05_CUBIN_H}\""
            VKOP_CUDA_TCGEN05_CC=${VKOP_CUDA_TCGEN05_CC}
            VKOP_CUDA_TCGEN05_CC_MINOR=${VKOP_CUDA_TCGEN05_CC_MINOR})
        message(STATUS "tcgen05 GEMM: SASS for ${VKOP_CUDA_ARCH_TCGEN05}"
                       " (gate: cc ${VKOP_CUDA_TCGEN05_CC}."
                       "${VKOP_CUDA_TCGEN05_CC_MINOR} exactly)")
    else()
        message(STATUS "tcgen05 GEMM: not built (set "
                       "VKOP_CUDA_ARCH_TCGEN05=sm_101a to enable)")
    endif()
    # sm_90a TMA + wgmma fp16/bf16 GEMM (gemm_wgmma.cu): a CUBIN for a Hopper
    # target, like the tcgen05 arm above. wgmma is architecture-specific (the
    # 'a' suffix), and -arch=sm_90a alone emits the generic .target sm_90 image
    # that ptxas rejects for wgmma.fence; -gencode arch=compute_90a,code=sm_90a
    # is the accepted spelling. VKOP_CUDA_ARCH_WGMMA must name sm_90a; when it
    # is unset nothing is built and VKOP_CUDA_WGMMA_CUBIN_H stays undefined, so
    # CudaBridge compiles its stubs and the route is never offered. The runtime
    # half of the gate is an exact cc 9.0 match + VKOP_CUDA_WGMMA.
    if(VKOP_CUDA_ARCH_WGMMA)
        set(VKOP_CUDA_WGMMA_CUBIN
            ${CMAKE_CURRENT_BINARY_DIR}/gemm_wgmma.cubin)
        set(VKOP_CUDA_WGMMA_CUBIN_H
            ${CMAKE_CURRENT_BINARY_DIR}/gemm_wgmma_cubin.h)
        set(VKOP_CUDA_WGMMA_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/probes/cuda_launch/kernels/gemm_wgmma.cu)
        string(REGEX MATCH "sm_([0-9]+)" _wgmma_arch_m ${VKOP_CUDA_ARCH_WGMMA})
        if(NOT _wgmma_arch_m)
            message(FATAL_ERROR
                "VKOP_CUDA_ARCH_WGMMA ('${VKOP_CUDA_ARCH_WGMMA}') is not "
                "an sm_<digits> target.")
        endif()
        add_custom_command(
            OUTPUT ${VKOP_CUDA_WGMMA_CUBIN}
            COMMAND ${VKOP_NVCC_EXECUTABLE} -cubin -std=c++17
                    -gencode arch=compute_${CMAKE_MATCH_1}a,code=sm_${CMAKE_MATCH_1}a
                    ${VKOP_CUDA_INCLUDE_FLAGS}
                    -o ${VKOP_CUDA_WGMMA_CUBIN} ${VKOP_CUDA_WGMMA_SRC}
            DEPENDS ${VKOP_CUDA_WGMMA_SRC}
            COMMENT "Compiling the wgmma GEMM to SASS (${VKOP_CUDA_ARCH_WGMMA})"
        )
        add_custom_command(
            OUTPUT ${VKOP_CUDA_WGMMA_CUBIN_H}
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
                    --input ${VKOP_CUDA_WGMMA_CUBIN}
                    --output ${VKOP_CUDA_WGMMA_CUBIN_H}
                    --array kWgmmaCubin
                    --size kWgmmaCubinSize
            DEPENDS ${VKOP_CUDA_WGMMA_CUBIN}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/cubin_to_header.py
            COMMENT "Embedding the wgmma CUBIN as a C header"
        )
        add_custom_target(cuda_wgmma DEPENDS ${VKOP_CUDA_WGMMA_CUBIN_H})
        add_dependencies(vkop cuda_wgmma)
        # Exact-arch gate: sm_90a code is specific to cc 9.0 (not 9.x family).
        math(EXPR VKOP_CUDA_WGMMA_CC "${CMAKE_MATCH_1} / 10")
        math(EXPR VKOP_CUDA_WGMMA_CC_MINOR "${CMAKE_MATCH_1} % 10")
        target_compile_definitions(vkop PRIVATE
            "VKOP_CUDA_WGMMA_CUBIN_H=\"${VKOP_CUDA_WGMMA_CUBIN_H}\""
            VKOP_CUDA_WGMMA_CC=${VKOP_CUDA_WGMMA_CC}
            VKOP_CUDA_WGMMA_CC_MINOR=${VKOP_CUDA_WGMMA_CC_MINOR})
        message(STATUS "wgmma GEMM: SASS for ${VKOP_CUDA_ARCH_WGMMA}"
                       " (gate: cc ${VKOP_CUDA_WGMMA_CC}."
                       "${VKOP_CUDA_WGMMA_CC_MINOR} exactly)")
    else()
        message(STATUS "wgmma GEMM: not built (set "
                       "VKOP_CUDA_ARCH_WGMMA=sm_90a to enable)")
    endif()
    target_include_directories(vkop PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
    # PUBLIC, not PRIVATE: ops/Matmul.hpp switches on VKOP_CUDA_BRIDGE to pick
    # CudaBridge.hpp's real declarations over its inline stubs, and every
    # translation unit that includes Matmul.hpp (OperatorFactory, the
    # benchmarks, the tests) compiles that header. PRIVATE left those TUs on
    # the stubs, so try_cuda always saw cuda::supported() == false and the
    # route never fired even though libvkop carried the real bridge.
    target_compile_definitions(vkop PUBLIC VKOP_CUDA_BRIDGE=1)
    # The generated header path and the embedded PTX itself are only needed by
    # core/CudaBridge.cpp, so they stay PRIVATE.
    target_compile_definitions(vkop PRIVATE
        "VKOP_CUDA_GEMM_PTX_H=\"${VKOP_CUDA_GEMM_PTX_H}\"")
    target_compile_definitions(vkop PRIVATE
        "VKOP_CUDA_TMA_PTX_H=\"${VKOP_CUDA_TMA_PTX_H}\"")
    # Decode attention. Its PTX is embedded behind its own define so a build
    # that predates it (or a source tree without the kernel) still compiles --
    # the bridge then reports the entry absent and the op keeps the Vulkan row
    # kernel.
    target_compile_definitions(vkop PRIVATE
        "VKOP_CUDA_ATTN_PTX_H=\"${VKOP_CUDA_ATTN_PTX_H}\"")
    target_compile_definitions(vkop PRIVATE
        "VKOP_CUDA_ATTN_BF16_PTX_H=\"${VKOP_CUDA_ATTN_BF16_PTX_H}\"")
    target_compile_definitions(vkop PRIVATE
        "VKOP_CUDA_ATTN_BF16_CUBIN_H=\"${VKOP_CUDA_ATTN_BF16_CUBIN_H}\""
        "VKOP_CUDA_ATTN_BF16_DBUF_PTX_H=\"${VKOP_CUDA_ATTN_BF16_DBUF_PTX_H}\""
        "VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H=\"${VKOP_CUDA_ATTN_BF16_DBUF_CUBIN_H}\""
        VKOP_CUDA_ATTN_BF16_CC=${VKOP_CUDA_ATTN_BF16_CC}
        VKOP_CUDA_ATTN_BF16_CC_MINOR=${VKOP_CUDA_ATTN_BF16_CC_MINOR})
    if(VKOP_CUDA_H3F8_AVAILABLE)
        target_compile_definitions(vkop PRIVATE
            "VKOP_CUDA_ATTN_H3F8_PTX_H=\"${VKOP_CUDA_ATTN_H3F8_PTX_H}\""
            "VKOP_CUDA_ATTN_H3F8_CUBIN_H=\"${VKOP_CUDA_ATTN_H3F8_CUBIN_H}\"")
    endif()
    # The same rep the PTX was built with. CudaBridge's eligibility gate reads
    # it, so the two can never disagree (a mismatch would address the wrong
    # query head, silently).
    target_compile_definitions(vkop PRIVATE
        VKOP_CUDA_ATTN_REP_VAL=${VKOP_CUDA_ATTN_REP}
        VKOP_CUDA_ATTN_WARPS_VAL=${VKOP_CUDA_ATTN_WARPS}
        VKOP_CUDA_ATTN_FLASH_M_VAL=${VKOP_CUDA_ATTN_FLASH_M})
    add_dependencies(vkop cuda_gemm_ptx)
    if(VKOP_CUDA_ATTN_PTX_H)
        add_dependencies(vkop cuda_attn_ptx)
    endif()
    if(VKOP_CUDA_H3F8_AVAILABLE)
        add_dependencies(vkop cuda_attn_h3f8)
    endif()
endif()
if(MSVC)
    # The feature descriptors in VulkanDevice.cpp are built with designated
    # initializers; MSVC only accepts those under /std:c++20.
    target_compile_features(vkop PUBLIC cxx_std_20)
endif()

# Compiling the SPIR-V is not a dependency of the library (no shader bytes are
# linked in), but the archive below consumes it, and shader_archive is ALL.
if(VKOP_BUILD_SHADERS)
    add_custom_target(compile_shaders DEPENDS ${SPIRV_OUTPUTS})
    add_dependencies(vkop compile_shaders)
endif()

# FlatBuffers: generated schema header + vendored runtime headers live under
# model/generated. SYSTEM so -Wall/-Wextra/-Werror skip third-party code.
target_include_directories(vkop SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/model/generated)
target_link_libraries(vkop PRIVATE ${CMAKE_DL_LIBS})

add_subdirectory(model)

# Formatting is a manual `make format-code`, never a build dependency. The
# target has no OUTPUT, so as a vkop dependency it re-ran on every build and
# -i rewrote files in place, bumping mtimes and forcing needless recompiles.
find_program(CLANG_FORMAT "clang-format")
if(NOT CLANG_FORMAT)
    message(WARNING "clang-format not found, formatting step will be skipped.")
else()
    add_custom_target(
        format-code
        COMMAND ${CLANG_FORMAT} -style=file -i ${ALL_SOURCE_FILES}
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMENT "Formatting all C++ source and header files..."
    )
endif()

find_program(CPPLINT "cpplint")
if(NOT CPPLINT)
    message(WARNING "cpplint not found, linting step will be skipped.")
else()
    add_custom_target(
        lint-code
        COMMAND ${CPPLINT} --extensions=cpp,hpp --counting=detailed ${ALL_SOURCE_FILES}
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMENT "Running cpplint on all C++ source and header files..."
    )
    # add_dependencies(vkop lint-code)
endif()

target_compile_definitions(vkop PUBLIC VK_ENABLE_BETA_EXTENSIONS)
target_compile_definitions(vkop PRIVATE VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1)
# The coopvec VMM geometry must be identical in the shader (-DM_BLK/-DK_BLK), the
# selector's rung ladder (core::kCoopvecMBlk/Mid/Wide, coopvec_mblk_rung) and the
# op's dispatch grid. The CMake cache values feed all three so a sweep changes
# them together.
target_compile_definitions(vkop PUBLIC
    VKOP_COOPVEC_MBLK=${VKOP_COOPVEC_MBLK}
    VKOP_COOPVEC_MBLK_MID=${VKOP_COOPVEC_MBLK_MID}
    VKOP_COOPVEC_MBLK_WIDE=${VKOP_COOPVEC_MBLK_WIDE}
    VKOP_COOPVEC_KBLK=${VKOP_COOPVEC_KBLK}
    # Same reason as the coopvec rungs above: the shader, the geometry gate and
    # the dispatch grid must agree, so one cache value feeds all three.
    VKOP_CM2_TILE_M=${VKOP_CM2_TILE_M}
    VKOP_CM2_TILE_N=${VKOP_CM2_TILE_N}
    VKOP_CM2_WG_SIZE=${VKOP_CM2_WG_SIZE})

option(USE_VALIDATION_LAYERS "Enable validation layers" OFF)
option(USE_DEBUG_LAYERS "Enable debug layers" OFF)
option(USE_MEASURE_TIME "Enable measuring time" OFF)
option(USE_VMA "Enable usage of Vulkan Memory Allocator" OFF)
if(ANDROID)
    set(VKOP_HOST_TOOLS_DEFAULT OFF)
else()
    set(VKOP_HOST_TOOLS_DEFAULT ON)
endif()
option(ENABLE_EXAMPLE "Enable example" ${VKOP_HOST_TOOLS_DEFAULT})
option(ENABLE_BENCHMARK "Enable benchmark" ${VKOP_HOST_TOOLS_DEFAULT})
option(ENABLE_TESTS "Enable testing" ${VKOP_HOST_TOOLS_DEFAULT})
option(ENABLE_CUDA_LAUNCH "Enable cuda kernel launch" OFF)
# CUDA bridge (VK_NV_cuda_kernel_launch): cp.async GEMM kernels run inside the
# Vulkan graph to reach the tensor-core ceiling coopMatLoad's synchronous
# gather cannot. Needs nvcc at build time (the PTX is embedded, no CUDA runtime
# link) and VK_NV_cuda_kernel_launch on the device at run time. OFF leaves the
# header's stubs in place; see core/CudaBridge.hpp.
option(VKOP_CUDA_BRIDGE "Enable the VK_NV_cuda_kernel_launch GEMM bridge" OFF)
# Declared here, not next to llm_chat below: the tokenizer subdirectory is
# added under `if (ENABLE_LLM_CHAT)` before that block, and a fresh configure
# read the still-undefined option as OFF there (llm_chat then failed to link
# with "library 'tokenizer' not found").
option(ENABLE_LLM_CHAT "Build the LLM conversational driver (llm_chat)" ${VKOP_HOST_TOOLS_DEFAULT})
option(USE_PLATFORM_WAYLAND "Enable Wayland" OFF)
# Auto-enable XCB and XLIB on Linux — virtually all desktop systems have X11
# and Vulkan loader enumerates VK_KHR_xcb_surface / VK_KHR_xlib_surface.
# GLFW on Linux picks XCB (see glfwGetRequiredInstanceExtensions output).
# Android defines __linux__ too, but its WSI is VK_KHR_android_surface.
if(UNIX AND NOT APPLE AND NOT ANDROID)
    option(USE_PLATFORM_XCB "Enable XCB" ON)
    option(USE_PLATFORM_XLIB "Enable XLIB" ON)
else()
    option(USE_PLATFORM_XCB "Enable XCB" OFF)
    option(USE_PLATFORM_XLIB "Enable XLIB" OFF)
endif()
option(USE_PLATFORM_WIN32 "Enable WIN32" OFF)
if(ANDROID)
    option(USE_PLATFORM_ANDROID "Enable ANDROID" ON)
else()
    option(USE_PLATFORM_ANDROID "Enable ANDROID" OFF)
endif()
option(USE_PLATFORM_METAL "Enable Metal" OFF)

if(USE_VALIDATION_LAYERS)
    target_compile_definitions(vkop PRIVATE USE_VALIDATION_LAYERS)
endif()
if(USE_DEBUG_LAYERS)
    target_compile_definitions(vkop PRIVATE USE_DEBUG_LAYERS)
endif()
if(USE_MEASURE_TIME)
    target_compile_definitions(vkop PUBLIC USE_MEASURE_TIME)
endif()
if(USE_VMA)
    target_compile_definitions(vkop PUBLIC USE_VMA)
endif()
if (ENABLE_CUDA_LAUNCH)
    target_compile_definitions(vkop PUBLIC ENABLE_CUDA_LAUNCH)
endif()

if(USE_PLATFORM_WAYLAND)
    target_compile_definitions(vkop PUBLIC VK_USE_PLATFORM_WAYLAND_KHR)
endif()
if(USE_PLATFORM_XCB)
    target_compile_definitions(vkop PUBLIC VK_USE_PLATFORM_XCB_KHR)
endif()
if(USE_PLATFORM_XLIB)
    target_compile_definitions(vkop PUBLIC VK_USE_PLATFORM_XLIB_KHR)
endif()
if(USE_PLATFORM_WIN32)
    target_compile_definitions(vkop PUBLIC VK_USE_PLATFORM_WIN32_KHR)
endif()
if(USE_PLATFORM_ANDROID)
    target_compile_definitions(vkop PUBLIC VK_USE_PLATFORM_ANDROID_KHR)
endif()
if(USE_PLATFORM_METAL)
    target_compile_definitions(vkop PUBLIC VK_USE_PLATFORM_METAL_EXT)
endif()


option(ENABLE_ASAN "Enable AddressSanitizer" OFF)

if(ENABLE_ASAN)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 4.8)
            message(FATAL_ERROR "GCC >= 4.8 required for AddressSanitizer")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 3.1)
            message(FATAL_ERROR "Clang >= 3.1 required for AddressSanitizer")
        endif()
    else()
        message(WARNING "AddressSanitizer not supported for this compiler")
    endif()

    target_compile_options(vkop PUBLIC
        -fsanitize=address
        -fno-omit-frame-pointer
        -g
    )

    target_link_options(vkop PUBLIC
        -fsanitize=address
    )

    set(ENV{ASAN_OPTIONS} "detect_leaks=1")

    message(STATUS "AddressSanitizer enabled for target: your_target_name")
endif()

# The Qwen tokenizer ships its own CMake project under llm/tokenizer/. It is
# added HERE, before example/, because example/minimax_h3 links it for the
# --prompt path and a target added later in the file is not visible there.
# Adding it a second time under the ENABLE_LLM_CHAT block below is not an
# option: llm/tokenizer/tests/CMakeLists.txt declares a `copy_test_data`
# custom target, and CMake refuses the duplicate.
#
# Pulled in as a subdirectory its project() is locally scoped and
# enable_testing() is a no-op (the top level already called it), so its
# tokenizer_test joins the top-level ctest cleanly either way.
# Android builds also need the tokenizer target (the app's JNI library links
# it) even though the host-only llm_chat/llm_serve executables default off.
if ((ENABLE_LLM_CHAT OR ANDROID) AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer/CMakeLists.txt)
    add_subdirectory(llm/tokenizer llm_tokenizer)
endif ()
if (ENABLE_EXAMPLE)
add_subdirectory(example)
endif ()

if (ENABLE_BENCHMARK)
add_subdirectory(benchmark)
endif ()

# vkop_gpu_top -- rootless GPU utilization monitor for profiling runs. Reads
# cumulative per-client busy time from whatever the OS already accounts for
# without privileges: /proc/<pid>/fdinfo plus i915 GT sysfs on Linux (no
# perf_event, no root), the AGX GPU-client nodes in the IORegistry on macOS (no
# powermetrics, no root). In the style of intel_gpu_top / nvtop.
# Deliberately links nothing but libc (plus IOKit on macOS), so it builds and
# runs independently of the runtime and of the GPU stack.
if(NOT ANDROID)
add_executable(vkop_gpu_top tools/vkop_gpu_top.cpp)
if (APPLE)
    target_sources(vkop_gpu_top PRIVATE tools/gpu_top_darwin.cpp)
    target_link_libraries(vkop_gpu_top PRIVATE "-framework IOKit"
                                               "-framework CoreFoundation")
else()
    target_sources(vkop_gpu_top PRIVATE tools/gpu_top_linux.cpp)
endif()
endif()

if (ENABLE_TESTS)
enable_testing()
add_subdirectory(tests)
endif()

if(NOT ANDROID)
# Op probes: one dispatched binary instead of a separate executable per probe.
# Manual diagnostics rather than ctest tests, so they are listed separately
# from the suite above (see tools/probes/CMakeLists.txt).
add_subdirectory(tools/probes)

# Layer-paging verification programs. Each takes .vkopbin paths on argv and
# exits non-zero on a numerical disagreement; they are manual proofs, not ctest
# cases, because each needs a GPU plus fixtures generated on the machine (see
# the build recipe in each file's header).
foreach(check ArenaSeamPagingCheck WeightPagerCheck LevelHookPagingCheck
              UnloadedInitializerCheck)
    add_executable(${check} core/${check}.cpp)
    target_link_libraries(${check} PRIVATE vkop vload)
endforeach()

add_executable(ActivationReuseCheck EXCLUDE_FROM_ALL tests/ActivationReuseCheck.cpp)
target_link_libraries(ActivationReuseCheck PRIVATE vkop vload)

# MiniMax-H3 FL2VA/Ref2VA denoiser loop (ComfyUI checkpoint, see
# model/exporter/minimax_h3/h3_export_fl2va.py). Independent of ENABLE_EXAMPLE:
# it needs no tokenizer and no image codecs.
add_executable(minimax_h3_fl2va EXCLUDE_FROM_ALL example/minimax_h3/fl2va.cpp)
target_link_libraries(minimax_h3_fl2va PRIVATE vkop vload)
target_compile_features(minimax_h3_fl2va PRIVATE cxx_std_20)
# host-side VAE blending, RoPE tables and pixel unpacking: seconds at -O0
target_compile_options(minimax_h3_fl2va PRIVATE -O2)
endif()

# LLM conversational driver (Qwen3-VL, buffer backend). Text in → text out.
# Links vkop + vload (graph runtime + model loader) and the standalone Qwen
# tokenizer (BBPE encode/decode + chat template). The tokenizer ships its own
# CMake project under llm/tokenizer/; pulled in as a subdirectory its project()
# is locally scoped and enable_testing() is a no-op (the top level already
# called it), so its tokenizer_test joins the top-level ctest cleanly.
# vulkan is resolved at runtime via dlopen inside libvkop (VulkanLib.cpp), so
# no -lvulkan link is needed here.
if (ENABLE_LLM_CHAT)
    # llm/tokenizer was already added above, before example/, because
    # example/minimax_h3 links it -- see the comment there. Adding it again
    # here would run llm/tokenizer/tests/CMakeLists.txt twice and CMake
    # rejects the duplicate `copy_test_data` target.
    add_executable(llm_chat llm/exporter/driver/llm_chat.cpp llm/exporter/driver/conversation.cc)
    target_link_libraries(llm_chat PRIVATE vkop vload tokenizer)
    target_include_directories(llm_chat PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer)
    # GPU argmax rides the engine: llm_chat registers a TopK(k=1) post-process
    # op over the logits output (Runtime::RegisterPostProcess), so the kernel
    # ships in the model's own archive (onnx2vkop --extra-shaders TopK) and
    # there is nothing to embed in the driver. The reference two-stage reduce
    # shader stays at shaders/buffer/argmax.comp (FP16 macro picks fp16/fp32
    # logits), excluded from the engine archive glob — resurrect it only if
    # TopK k=1 ever loses to it.
    find_package(Threads REQUIRED)
    target_link_libraries(llm_chat PRIVATE Threads::Threads)
    # Ensure utf8proc is linked (tokenizer's PUBLIC dependency may not propagate in some configs).
    # macOS: utf8proc is typically installed via Homebrew.
    if(APPLE)
        execute_process(COMMAND brew --prefix utf8proc OUTPUT_VARIABLE BREW_UTF8_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(BREW_UTF8_PREFIX)
            target_link_directories(llm_chat PRIVATE ${BREW_UTF8_PREFIX}/lib)
            target_include_directories(llm_chat PRIVATE ${BREW_UTF8_PREFIX}/include)
        else()
            target_link_directories(llm_chat PRIVATE /opt/homebrew/lib)
            target_include_directories(llm_chat PRIVATE /opt/homebrew/include)
        endif()
    endif()
    # MSVC 下 tokenizer 目标已经把 utf8proc.lib 的绝对路径 PUBLIC 传下来，再链一次
    # 裸名字只会在链接期报 LNK1181（Windows 没有系统 utf8proc 搜索路径）。
    # A build that fell back to the vendored C sources (the Android NDK has no
    # pkg-config and no libutf8proc) links utf8proc_vendored through the
    # tokenizer target instead, and the bare name below would not resolve.
    if(NOT MSVC AND NOT TARGET utf8proc_vendored)
        target_link_libraries(llm_chat PRIVATE utf8proc)
    endif()

    # Line-protocol inference server: the HTTP/Anthropic/SSE layer lives in
    # Python (llm/server), which spawns this binary and talks role/text pairs
    # over two inherited fds. llm_chat, llm_serve and llm_bench are front ends
    # over one engine (driver/llm_engine.hpp): load, prefix reuse, chunked
    # prefill, MTP speculative decoding, sampling, KV window and prefix cache.
    add_executable(llm_serve llm/exporter/driver/llm_serve.cpp)
    target_link_libraries(llm_serve PRIVATE vkop vload tokenizer)
    target_include_directories(llm_serve PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer)
    target_link_libraries(llm_serve PRIVATE Threads::Threads)
    if(NOT MSVC)
        target_link_libraries(llm_serve PRIVATE utf8proc)
    endif()

    # Measurement modes over the same engine (speculative-verify timing),
    # kept out of the interactive driver.
    add_executable(llm_bench llm/exporter/driver/llm_bench.cpp
                   llm/exporter/driver/conversation.cc)
    target_link_libraries(llm_bench PRIVATE vkop vload tokenizer Threads::Threads)
    target_include_directories(llm_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer)
    if(APPLE AND BREW_UTF8_PREFIX)
        target_link_directories(llm_bench PRIVATE ${BREW_UTF8_PREFIX}/lib)
    endif()
    if(NOT MSVC)
        target_link_libraries(llm_bench PRIVATE utf8proc)
    endif()

    # Visual encoder probe: runs visual.vkopbin standalone to verify the visual
    # graph (incl. the patch_embed Conv3D) produces ORT-aligned outputs.
    add_executable(visual_probe llm/exporter/driver/visual_probe.cpp)
    target_link_libraries(visual_probe PRIVATE vkop vload)

    # MoE prefill GEMM M-sweep: is MatMul time linear in M, or is a fixed
    # per-dispatch / occupancy cost dominating?  Grouped (per-expert) GEMM can
    # only pay in the first case.  Standalone so it can be cross-compiled and
    # shipped to a benchmark host that has no compiler.
    add_executable(matmul_m_sweep llm/exporter/driver/matmul_m_sweep.cpp)
    target_link_libraries(matmul_m_sweep PRIVATE vkop vload)
    # libvkop ships no SPIR-V, so a binary that builds operators without a model
    # has to be handed the build tree's archive; see include/dev_shaders.hpp.
    add_dependencies(matmul_m_sweep shader_archive)
    target_compile_definitions(matmul_m_sweep PRIVATE
        "VKOP_DEV_SHADER_ARCHIVE=\"${VKOP_SHADER_ARCHIVE_FILE}\"")

    # qwen3_5 graph probe: loads an exported hybrid graph and checks that
    # every op resolves a kernel and no output goes non-finite. llm_chat's
    # consecutive-KV-name assumption does not hold for a model where only the
    # full_attention layers carry a cache, so this is the load-and-run check.
    add_executable(qwen35_probe llm/exporter/driver/qwen35_probe.cpp)
    target_link_libraries(qwen35_probe PRIVATE vkop vload)

    # KV-cache probe: runs a minimal attention+cache graph (see
    # /tmp/gen_cache_graph.py) for several rounds so the Attention op's cache
    # form is actually executed. VKOP_NO_FUSIONS=fuse_kv_cache_append on the
    # same binary is the rotation-vs-cache-form A/B.
    add_executable(cache_probe llm/exporter/driver/cache_probe.cpp)
    target_link_libraries(cache_probe PRIVATE vkop vload)

    # get_rope_index probe: verifies the C++ MRoPE position-id port against a
    # HF reference dump (dump_rope_ref.py). Header-only logic; links vkop only
    # because image_preproc.hpp -> core/Tensor.hpp pulls in VulkanLib symbols.
    add_executable(rope_probe llm/exporter/driver/rope_probe.cpp)
    target_link_libraries(rope_probe PRIVATE vkop vload)

    # npy-feed LLM driver: loads <dump_dir>/roundN/*.npy inputs, runs the model,
    # and compares 'logits' against reference_logits.npy (ORT ground truth).
    # Used for Qwen2/Qwen3 e2e correctness checks (fp16, fp8 KV, QDQ).
    add_executable(llm_driver llm/exporter/driver/llm_driver.cpp)
    target_link_libraries(llm_driver PRIVATE vkop vload)
endif()

# Image generation driver for Qwen-Image-2.1
option(ENABLE_IMAGE_GEN "Build the image generation driver (image_gen)" ${VKOP_HOST_TOOLS_DEFAULT})
if (ENABLE_IMAGE_GEN)
    # image_gen tokenizes the prompt itself (raw ChatML template -> ids -> text
    # tower), so it needs the same tokenizer library llm_chat uses. The
    # tokenizer subdirectory is added once, above example/ -- so by here the
    # target either exists or the option that would add it is off. Guard on the
    # target, not on ENABLE_LLM_CHAT: CMake rejects a repeated
    # add_subdirectory of the same source tree.
    if (NOT TARGET tokenizer AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer/CMakeLists.txt)
        add_subdirectory(llm/tokenizer llm_tokenizer)
    endif()
    add_executable(image_gen image/exporter/image_gen.cpp)
    target_link_libraries(image_gen PRIVATE vkop vload tokenizer)
    target_include_directories(image_gen PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer)
    # Resident line-protocol server over the same pipeline (qwen_image.hpp).
    add_executable(image_serve image/exporter/image_serve.cpp)
    target_link_libraries(image_serve PRIVATE vkop vload tokenizer)
    target_include_directories(image_serve PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer)
    add_executable(vae_gen image/exporter/vae_gen.cpp)
    target_link_libraries(vae_gen PRIVATE vkop vload)
    add_executable(te_gen image/exporter/te_gen.cpp)
    target_link_libraries(te_gen PRIVATE vkop vload)
endif()

# MiniMax-H3 FL2VA (minimax_h3_fl2va above) as a resident line-protocol
# server for the gateway (llm/server/video_backend.py). Tokenizes in-process, so it needs the
# tokenizer target (ENABLE_LLM_CHAT or ENABLE_IMAGE_GEN add it above).
if (TARGET tokenizer AND NOT ANDROID)
    add_executable(h3_serve EXCLUDE_FROM_ALL example/minimax_h3/h3_serve.cpp)
    target_link_libraries(h3_serve PRIVATE vkop vload tokenizer)
    target_include_directories(h3_serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/llm/tokenizer)
    target_compile_features(h3_serve PRIVATE cxx_std_20)
    # fl2va_core.hpp also carries the Ref2VA helpers the server does not use
    target_compile_options(h3_serve PRIVATE -O2 -Wno-unused-function)
endif ()
