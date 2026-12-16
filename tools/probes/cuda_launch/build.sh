#!/bin/bash
# Build every probe in tools/probes/cuda_launch.
#
# This directory had no build system at all until now: each probe carried its
# build line in its header comment, and the kernel-side probes were "compile the
# .cu to a .cubin, then run the .cpp driver by hand". That is how five targets
# ended up broken -- a kernel source was deleted while its driver still pointed at
# the cubin. Everything here is reachable from this one script.
#
# USAGE
#   ./build.sh                 # native (x86 host): everything that builds locally
#   ./build.sh --thor          # cross-compile the aarch64 set for the Thor board
#   ./build.sh --b3            # native, the subset that runs on the b3 Ada box
#   ./build.sh --with-cutlass <dir>   # opt in to the two CuTe probes
#   ./build.sh --out <dir>     # output directory (default: ./build)
#
# WHAT NEEDS WHAT
#   host-only (g++ + libvulkan)   byte/dtype/nib/nvfp4/gemm_bridge/cuda_launch
#                                 probes, cm2/cm2-family probes
#   nvcc, any sm_80+              the cp.async/mma.sync kernels (JIT-able PTX)
#   nvcc, sm_101a                 tcgen05 kernels: SASS only, the PTX JIT refuses
#                                 tcgen05 -- these must ship as cubins
#   nvcc + CUTLASS headers        umma2sm_probe, microbench (their CuTe A/B tiles)
#
# The TCGEN05_PROBES default to sm_101a and are skipped without --thor when the
# local nvcc has no sm_101a (system CUDA 12.0 does not; the Thor SDK 12.8 does).
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
MODE=native
OUT=$HERE/build
CUTLASS=
THOR_SDK=${THOR_SDK:-/opt/gwm/nv_sdk/thoru/thoru-x86_64/cuda/usr/local/cuda-12.8}
A64_VULKAN=${A64_VULKAN:-/opt/gwm/nv_sdk/thoru/thoru-aarch64/drive-linux/lib-target}

while [ $# -gt 0 ]; do
    case "$1" in
        --thor) MODE=thor ;;
        --b3) MODE=b3 ;;
        --with-cutlass) CUTLASS=$2; shift ;;
        --out) OUT=$2; shift ;;
        -h|--help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
mkdir -p "$OUT"

FAILED=
n_ok=0
run() {   # run <what> <command...>
    local what=$1; shift
    mkdir -p "$(dirname "$OUT/$what")"   # names may be subdirs (ablate/x.ptx)
    if "$@" >"$OUT/$what.log" 2>&1; then
        printf '  ok    %s\n' "$what"
        n_ok=$((n_ok + 1))
    else
        printf '  FAIL  %s   (see %s/%s.log)\n' "$what" "$OUT" "$what"
        FAILED="$FAILED $what"
    fi
}
skip() { printf '  skip  %s   (%s)\n' "$1" "$2"; }

# ---------------------------------------------------------------- host-only --
# These link libvulkan only and never contain device code, so any g++ builds
# them. They run anywhere the Vulkan loader does.
echo "host-only probes (g++ + libvulkan):"
CXX_EXTRA=
VK_LIBS="-lvulkan"
if [ "$MODE" = thor ]; then
    CXX_EXTRA="-march=armv8.2-a+fp16"
    # The board has no Vulkan loader library on the host, only the PDK's.
    VK_LIBS="-L$A64_VULKAN -lvulkan -Xlinker -rpath-link=$A64_VULKAN"
fi
CC_BIN=g++
if [ "$MODE" = thor ]; then CC_BIN=aarch64-linux-gnu-g++; fi
# The five NVX correctness probes are one binary with a registry, the same shape
# as tools/probes (REGISTER_NVX_PROBE, dispatch by name, one forked child per
# run). Separate copy of that idea because these link only libvulkan.
NVX_PROBES="byte_probe dtype_probe nib_probe nvfp4_probe gemm_bridge_probe"
run "nvx_probes" $CC_BIN -O1 -std=c++17 -DVK_ENABLE_BETA_EXTENSIONS $CXX_EXTRA \
    -I"$HERE" "$HERE/nvx_probes_main.cpp" \
    $(for p in $NVX_PROBES; do printf '%s ' "$HERE/$p.cpp"; done) \
    $VK_LIBS -o "$OUT/nvx_probes"
# cuda_launch_probe stays its own target: it predates the shared harness, is a
# one-off launch-ABI check rather than a correctness probe, and registers nothing.
run "cuda_launch_probe" $CC_BIN -O1 -std=c++17 -DVK_ENABLE_BETA_EXTENSIONS $CXX_EXTRA \
    -I"$HERE" "$HERE/cuda_launch_probe.cpp" $VK_LIBS -o "$OUT/cuda_launch_probe"

# cm2 and decode_vec own their VkDevice (different feature chains) and live in
# tools/probes, not here.
PROBES_DIR=$(cd "$HERE/.." && pwd)
for p in cm2_probe decode_vec_probe; do
    run "$p" $CC_BIN -O1 -std=c++17 $CXX_EXTRA "$PROBES_DIR/$p.cpp" \
        $VK_LIBS -o "$OUT/$p"
done

# ------------------------------------------------- cp.async / mma.sync PTX --
# JIT-able: the driver compiles these for whatever card it is on, so one PTX
# serves Ada and Thor. sm_89 is what the probes were validated on.
echo "cp.async / mma.sync PTX kernels (nvcc, sm_89):"
NVCC=nvcc
if [ "$MODE" = thor ]; then NVCC="$THOR_SDK/bin/nvcc"; fi
for p in gemm_cpasync_kernel gemm_f16_swz gemm_ws_probe; do
    src=$HERE/kernels/$p.cu
    [ -f "$src" ] || src=$HERE/$p.cu
    run "$p.ptx" $NVCC -ptx -std=c++17 -arch=sm_89 -I"$HERE" \
        -o "$OUT/$p.ptx" "$src"
done
# scale2 is cuda_launch_probe's DEFAULT kernel (g_kernel="scale2"), so it needs a
# PTX for the probe's no-argv invocation to work rather than fail to load.
run "scale2.ptx" $NVCC -ptx -std=c++17 -arch=sm_89 \
    -o "$OUT/scale2.ptx" "$HERE/scale2.cu"

# The memory ablation of the SHIPPED kernel (ablate_shipped.py documents it).
# Three copies that differ from production in one instruction each, so the
# staging-vs-ldmatrix split is measured at the tile that ships rather than the
# 128x256 probe tile. Run them by PTX JIT against base.ptx in one process:
#   JIT_PAIR_ALLOW_BAD=1 jit_pair base.ptx vkop_gemm_f16_swz 4 \
#       both.ptx vkop_gemm_f16_swz 4 4096 4096 4096 25 7
if command -v python3 >/dev/null 2>&1 && [ -f "$HERE/ablate_shipped.py" ]; then
    ABL=$OUT/ablate
    if python3 "$HERE/ablate_shipped.py" "$ABL" >/dev/null; then
        for v in base noload noldsm both; do
            run "ablate/$v.ptx" $NVCC -ptx -std=c++17 -arch=sm_89 \
                -DWS_PRODUCERS=0 -I"$HERE" -o "$ABL/$v.ptx" "$ABL/$v.cu"
        done
    else
        skip "ablate/*" "ablate_shipped.py failed to find the asm it patches"
    fi
else
    skip "ablate/*" "needs python3 and ablate_shipped.py"
fi

# ------------------------------------------------ self-contained binaries --
# The loaders that used to need a prebuilt cubin/PTX now compile their device
# half from the same source file: no second build step, no way to desync.
echo "self-contained probes (device code in the same TU):"
if [ "$MODE" = native ] || [ "$MODE" = b3 ]; then
    # sm_90, not sm_89: cluster identity + barrier.cluster need sm_90, and a
    # sm_90 cubin still runs on Ada (it is forward-compatible within a major).
    run "cluster_probe" nvcc -O2 -std=c++17 -arch=sm_90 "$HERE/cluster_probe.cu" \
        -o "$OUT/cluster_probe"
    # The pre-tcgen05 GEMM/probe kernels: plain CUDA C, nvcc + cudart, runnable
    # on any sm_80+ card. gemm_f16_swz.cu is the SHIPPED kernel, so these are the
    # arms that test the thing that actually ships.
    echo "  (native kernel probes)"
    for p in gemm_cpasync_probe gemm_ws_probe gemm_swz_probe gemm_swz_splitk gemm_rbstream \
             bw_probe s8x8_probe s8x8_bench m_tail_probe bf16_act_probe; do
        [ -f "$HERE/$p.cu" ] || continue
        run "$p" nvcc -O2 -std=c++17 -arch=sm_89 -I"$HERE" "$HERE/$p.cu" \
            -o "$OUT/$p"
    done
    # mma_peak: standalone HMMA ceiling AND `cublas` mode, the interleaved
    # cuBLAS-vs-mma.sync ratio (~3.1x on Thor) -- one source, one kernel.
    run "mma_peak" nvcc -O2 -std=c++17 -arch=sm_89 "$HERE/mma_peak.cu" \
        -lcublas -lcudart -o "$OUT/mma_peak"
    # The cubin of the same kernel, so launch_cubin's default entry
    # (_Z10peak_indepPfi) has something to load. -cubin emits device code only,
    # so it does not need cuBLAS headers at all.
    run "mma_peak.cubin" nvcc -cubin -std=c++17 -arch=sm_89 \
        "$HERE/mma_peak.cu" -o "$OUT/mma_peak.cubin"
    # Host-only libcuda loaders that take a .cubin/.ptx and a device call.
    for p in launch_cubin libcuda_gemm_runner pipeline_sim; do
        [ -f "$HERE/$p.cpp" ] || continue
        run "$p" nvcc -O2 -std=c++17 -arch=sm_89 "$HERE/$p.cpp" \
            -lcuda -lcudart -o "$OUT/$p"
    done
    # jit_ws: loads the warp-specialized GEMM the way the bridge does -- PTX
    # through the driver API -- so "does the driver JIT accept mbarrier" is
    # answered before any bridge wiring. Takes gemm_ws_probe.ptx from above.
    run "jit_ws" nvcc -O2 -std=c++17 -arch=sm_89 "$HERE/jit_ws.cu" \
        -lcuda -o "$OUT/jit_ws"
    # jit_pair: the SAME process alternates two PTX arms and reports the
    # per-round ratio. This exists because cross-process A/B is invalid on this
    # box (an A/A null run measured +27 % from clock state alone), and every
    # "WS is +61 %" / "JIT is 40 % slower" conclusion here came from comparing
    # numbers from different windows. Use it for any kernel-vs-kernel claim.
    run "jit_pair" nvcc -O2 -std=c++17 -arch=sm_89 "$HERE/jit_pair.cu" \
        -lcuda -o "$OUT/jit_pair"
    # mbar_sem: settles what mbarrier.test_wait.parity MEANS (the completed
    # phase, not the current one) by experiment. Run it before building any
    # hand-rolled mbarrier pipeline; getting it backwards is silently wrong.
    run "mbar_sem.cubin" nvcc -O2 -std=c++17 -arch=sm_89 -cubin \
        "$HERE/mbar_sem.cu" -o "$OUT/mbar_sem.cubin"
    run "mbar_sem" nvcc -O2 -std=c++17 -arch=sm_89 "$HERE/mbar_sem.cu" \
        -lcuda -o "$OUT/mbar_sem"
    # split_barrier_probe: does Vulkan have anything to say about the CUDA
    # hybrid? Three timed arms built from one source. Result:
    # VK_EXT_shader_split_barrier exists and runs, but it has no thread-count
    # operand (the spec requires all invocations in scope to execute it), and it
    # is 10-14x slower than barrier(). Both halves of the answer, no bridge.
    # glslc cannot help at any version here: GL_EXT_split_barrier only landed in
    # glslang 16.5.0 (2026-07), and this box ships shaderc 2023.8. spirv-as can,
    # under the INTEL naming -- see split_as.spv below.
    [ -f "$HERE/split_barrier_probe.cpp" ] && \
        run "split_barrier_probe" g++ -O2 -std=c++17 \
            -I"$HERE/../../../include" "$HERE/split_barrier_probe.cpp" \
            -lvulkan -o "$OUT/split_barrier_probe"
    # A split-barrier module from a real ASSEMBLER, not the probe's hand-emitted
    # words: proves the driver accepts tool output (the tabulated grammar predates
    # the EXT spelling, so this uses the INTEL names -- same 6142/6143, same
    # operands, and SPV_EXT_split_barrier is an explicit promotion of
    # SPV_INTEL_split_barrier). Run it with SPLIT_MODULE=$OUT/split_as.spv.
    if command -v spirv-as >/dev/null 2>&1; then
        cat > "$OUT/split_as.spvasm" <<'SPVASM'
               OpCapability Shader
               OpCapability SplitBarrierINTEL
               OpExtension "SPV_INTEL_split_barrier"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 256 1 1
       %uint = OpTypeInt 32 0
     %uint_2 = OpConstant %uint 2
   %uint_264 = OpConstant %uint 264
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpControlBarrierArriveINTEL %uint_2 %uint_2 %uint_264
               OpControlBarrierWaitINTEL %uint_2 %uint_2 %uint_264
               OpReturn
               OpFunctionEnd
SPVASM
        run "split_as.spv" spirv-as --target-env spv1.0 \
            "$OUT/split_as.spvasm" -o "$OUT/split_as.spv"
    else
        skip "split_as.spv" "needs spirv-as (SPIRV-Tools)"
    fi
    # cublas_baseline is cuBLAS's own ceiling on the same shape.
    run "cublas_baseline" nvcc -O2 -std=c++17 -arch=sm_89 \
        "$HERE/cublas_baseline.cu" -lcublas -lcudart -o "$OUT/cublas_baseline"
    # Vulkan<->CUDA interop: needs both loaders.
    for p in cuda_export_vk_import dmabuf_interop vk_export_cuda_vmm_import; do
        [ -f "$HERE/$p.cpp" ] || continue
        run "$p" g++ -O2 -std=c++17 "$HERE/$p.cpp" -lvulkan -lcuda -ldl \
            -o "$OUT/$p"
    done
    # fallback_e2e uses cudaEvent_* alongside the driver API, so it needs nvcc.
    run "fallback_e2e" nvcc -O2 -std=c++17 -arch=sm_89 \
        "$HERE/fallback_e2e.cpp" -lcuda -lcudart -lvulkan -o "$OUT/fallback_e2e"
else
    run "cluster_probe" $NVCC -ccbin aarch64-linux-gnu-g++ -O2 -std=c++17 \
        -arch=sm_101a -o "$OUT/cluster_probe" "$HERE/cluster_probe.cu" \
        -L/tmp/a64libs -Xlinker --allow-shlib-undefined -Xlinker -l:libcuda.so.1
fi
# tc_nvx_probe: PTX for the NVX loader (vkCreateCuModuleNVX takes PTX on b3).
# Needs sm_101a; the local toolchain may not have one, so it is part of the
# tcgen05 group below rather than the self-contained group.

# ------------------------------------------- tcgen05: SASS only (sm_101a) --
# These emit tcgen05, which the driver's PTX JIT rejects (INVALID_PTX), so each
# must be compiled to a cubin. That needs an nvcc that knows sm_101a.
#
# The bench drivers include <cublasLt.h> for their interleaved cuBLAS A/B. The
# Thor SDK ships no cuBLAS HEADERS (only the stubs), so the x86 system's 12.0
# headers get picked up -- and cublas_api.h then pulls /usr/include's 12.0
# driver_types.h, which collides with the SDK's 12.8 cuda_runtime_api.h
# (cudaAsyncCallback not declared, cudaGraphEdgeData undeclared). Copy the three
# cublas headers into the build dir with the quoted include made angle-bracketed,
# so driver_types.h resolves to the SDK's own copy.
CUBLAS_INC=
if [ ! -f "$THOR_SDK/targets/aarch64-linux/include/cublasLt.h" ] && \
   [ -f /usr/include/cublasLt.h ]; then
    CUBLAS_INC=$OUT/cublas_headers
    mkdir -p "$CUBLAS_INC"
    for h in cublasLt.h cublas_api.h cublas_v2.h cublasLt.h; do
        [ -f "/usr/include/$h" ] && cp "/usr/include/$h" "$CUBLAS_INC/$h"
    done
    sed -i 's|#include "driver_types.h"|#include <driver_types.h>|' "$CUBLAS_INC/cublas_api.h"
fi
NEED_THOR_ARGS="-ccbin aarch64-linux-gnu-g++ -arch=sm_101a -L/tmp/a64libs -Xlinker --allow-shlib-undefined -Xlinker -l:libcuda.so.1"
CUBLAS_ARGS="-L$THOR_SDK/thor/targets/aarch64-linux/lib/stubs -lcublas -lcublasLt"
if [ -n "$CUBLAS_INC" ]; then
    NEED_THOR_ARGS="$NEED_THOR_ARGS -I$CUBLAS_INC"
fi
if $NVCC -arch=sm_101a -cubin -x cu /dev/null -o /dev/null >/dev/null 2>&1; then
    echo "tcgen05 probes (nvcc, sm_101a):"
    # tma_store_bw_probe uses the runtime API and is fully self-contained.
    run "tma_store_bw_probe" $NVCC $NEED_THOR_ARGS -std=c++17 \
        "$HERE/tma_store_bw_probe.cu" -o "$OUT/tma_store_bw_probe"
    # tc_nvx_probe emits the tcgen05.alloc probe kernel; NVX loads it as PTX.
    run "tc_alloc_probe.ptx" $NVCC -ptx -std=c++17 -arch=sm_101a -I"$HERE" \
        -o "$OUT/tc_alloc_probe.ptx" "$HERE/tc_nvx_probe.cu"
    run "tc_nvx_probe" $NVCC $NEED_THOR_ARGS -std=c++17 -I"$HERE" \
        "$HERE/tc_nvx_probe.cu" -o "$OUT/tc_nvx_probe" \
        -L$A64_VULKAN -lvulkan -Xlinker -rpath-link=$A64_VULKAN
    # gemm_tcgen05_2sm_tma_bench is the one tcgen05 driver that survived the
    # kernel prune: it dispatches on the entry name and defaults to v25. The
    # older single-shape drivers targeted kernels that are no longer in the tree
    # (their code is in git history; the README keeps their numbers).
    run "gemm_tcgen05_2sm_tma_bench" $NVCC $NEED_THOR_ARGS -std=c++17 -I"$HERE" \
        "$HERE/gemm_tcgen05_2sm_tma_bench.cpp" $CUBLAS_ARGS \
        -o "$OUT/gemm_tcgen05_2sm_tma_bench"
    # The v25 kernel the driver above loads. CUBIN, not PTX: the driver's PTX
    # JIT rejects tcgen05. NSTAGES=5 is the depth the 227 KiB smem opt-in allows
    # (the shipped shape). The driver's entry default is v25, but its SMEM
    # default is the NSTAGES=4 size (198656 B) -- run the S=5 cubin with the
    # matching smem, or the epilogue writes past the buffer and wedges the board:
    #   ./gemm_tcgen05_2sm_tma_bench v25s5.cubin 4096 4096 4096 10 4 \
    #       vkop_tcgen05_gemm_f16_2sm_v25 231424
    run "v25s5.cubin" $NVCC -ccbin aarch64-linux-gnu-g++ -arch=sm_101a \
        -std=c++17 -cubin -DNSTAGES=5 -I"$HERE" \
        -o "$OUT/v25s5.cubin" "$HERE/kernels/gemm_tcgen05_2sm_v25_nocute.cu"
    run "gemm_tma.ptx" $NVCC -ptx -std=c++17 -arch=sm_90 -I"$HERE" \
        -o "$OUT/gemm_tma.ptx" "$HERE/kernels/gemm_tma.cu"
    # tcgen05_route_probe drives the PRODUCTION route through libvkop, so it needs
    # an aarch64 build of the library and the engine's headers. Point
    # VKOP_A64_LIB at that `libvkop.a` (see the README's cross-build recipe).
    if [ -n "${VKOP_A64_LIB:-}" ] && [ -f "$VKOP_A64_LIB" ]; then
        ROOT=$(cd "$HERE/../../.." && pwd)
        run "tcgen05_route_probe" $NVCC $NEED_THOR_ARGS -std=c++17 \
            -I"$ROOT" -I"$HERE" "$HERE/tcgen05_route_probe.cpp" \
            "$VKOP_A64_LIB" -L$A64_VULKAN -lvulkan \
            -Xlinker -rpath-link=$A64_VULKAN -o "$OUT/tcgen05_route_probe"
    else
        skip "tcgen05_route_probe" \
             "needs an aarch64 libvkop.a: set VKOP_A64_LIB=/path/to/libvkop.a"
    fi
else
    skip "tcgen05 probes" "this nvcc has no sm_101a; use --thor with the Thor SDK"
fi

# ------------------------------------------------------- CuTe-dependent ----
if [ -n "$CUTLASS" ]; then
    echo "CuTe probes (nvcc + CUTLASS at $CUTLASS):"
    CL=$CUTLASS/include
    UTIL=$CUTLASS/tools/util/include
    CUTE_ARGS="-I$CL -I$UTIL -I$THOR_SDK/targets/aarch64-linux/include --expt-relaxed-constexpr"
    # umma2sm_probe needs both a cubin (libcuda loads SASS) and the driver; both
    # come from the one source file.
    run "umma2sm_probe.cubin" $NVCC -ccbin aarch64-linux-gnu-g++ -arch=sm_101a \
        -std=c++17 $CUTE_ARGS -cubin -o "$OUT/umma2sm_probe.cubin" \
        "$HERE/umma2sm_probe.cu"
    run "umma2sm_probe" $NVCC $NEED_THOR_ARGS -std=c++17 $CUTE_ARGS \
        "$HERE/umma2sm_probe.cu" -o "$OUT/umma2sm_probe"
    run "microbench" $NVCC $NEED_THOR_ARGS -std=c++17 $CUTE_ARGS \
        "$HERE/microbench.cu" -o "$OUT/microbench"
    # CUTLASS's own reference GEMM, against the SM100 kernel builder.
    if [ -f "$HERE/build_cutlass_sm100.sh" ]; then
        run "cutlass_sm100_bench" "$HERE/build_cutlass_sm100.sh" "$CUTLASS" \
            "$OUT/cutlass_sm100_bench"
    fi
else
    skip "umma2sm_probe, microbench, cutlass_sm100_*" \
         "needs CUTLASS: --with-cutlass <unpack>/cutlass_library/source"
fi

echo
echo "$n_ok built into $OUT"
if [ -n "$FAILED" ]; then
    echo "FAILED:$FAILED"
    exit 1
fi
