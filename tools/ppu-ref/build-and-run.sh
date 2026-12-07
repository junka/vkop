#!/usr/bin/env bash
# Build and run the PPU tensor-core reference kernels.
#
# WHY THIS EXISTS
# ---------------
# Comparing vkop's cooperative-matrix GEMM against a hand-written CUDA kernel
# is the only way to tell a code-generation gap from a hardware limit, but a
# comparison is only worth as much as the reference. This script builds three
# things that answer different questions:
#
#   geom_kernels.cu     A GEMM geometry sweep (the same double-buffered staging
#                       recipe vkop uses, over AM x AN accumulator shapes per
#                       subgroup). What it answers: "is a given geometry being
#                       fed as well as a hand-written kernel feeds it?"
#
#   gemm_pipe.cu        The same sweep with the staging loads issued before the
#                       MMAs (no barrier in front of them). This is the loop
#                       order matmul_coop16.comp uses, so it is the fair
#                       reference: 4x4 reaches 85 TFLOPS here against 38
#                       through the emitter.
#
#   gemm_ablate.cu      The 8x2 kernel with one stage at a time removed, so a
#                       row's difference from `full` is that stage's cost.
#
#   mma_peak.cu         An MMA-only loop over shared-memory-resident fragments,
#                       written with wmma, one dependent chain. What it
#                       answers: "how fast is one MMA's latency?"
#
#   make_peak_ir.py     The same loop as hand-written IR over llvm.ppu.mma,
#                       with N independent chains. What it answers: "what is
#                       the instruction's throughput ceiling?" A real GEMM can
#                       never reach it -- that is the point of measuring it
#                       separately. Without it, a TFLOPS number has no
#                       denominator.
#
# Measured on gong device 3 (2026-12-07), fp16 in / fp32 accumulate:
#
#   peak, 1 chain (mma_peak.cu)           110.6 TFLOPS   latency-bound
#   peak, 4 chains (make_peak_ir.py)      137.1 TFLOPS   throughput ceiling
#   geom 8x2, barrier before the mma      40.0 TFLOPS    29% of ceiling
#   geom 8x2, mma over the loads          44.6 TFLOPS    33%
#   geom 4x4, mma over the loads          84.8 TFLOPS    62%
#
# The 4x4 result does NOT reproduce through vkop's emitter (38 TFLOPS there);
# see the README.
#
# BUILD PATH (why it is not just `hgcc file.cu -o file`)
# ------------------------------------------------------
# The hgcc in the PPU SDK (2025-12-31) cannot compile host code on this box:
# it force-includes an x86 intrinsic header from <built-in>, and every
# declaration in it conflicts with the compiler's own builtin of the same
# name (__builtin_ia32_pcmpestrm128 etc.), producing ~535 errors before any of
# our source is read. --device-c, -ccbin with gcc/g++/clang, and -D guards on
# the header all fail the same way; it is the force-include, not our code.
#
# Device code does compile: `hgcc --bc` emits LLVM bitcode for the ppu target.
# Host code does not, so this script splits the two. build-ref-kernel.sh holds
# the device half and documents the two codegen defects it works around; the
# host driver is run_ref.cpp, which does its own dlopen("libcuda.so.1") +
# dlsym (the same header-free approach as tools/vulkan-icd-ppu/src/runtime.hpp)
# so it never needs the CUDA headers either.
#
# Usage: tools/ppu-ref/build-and-run.sh [host] [device-index] [-- args]
#   e.g. tools/ppu-ref/build-and-run.sh gong 3 -- gemm 2048 2048 2048 5
#        tools/ppu-ref/build-and-run.sh gong 3 -- peak-ir mma_peak_ir.o 4 6000 1024 256
set -euo pipefail

host="${1:-gong}"
device_index="${2:-3}"
shift $(( $# > 2 ? 2 : $# )) || true
# `-- args` is the documented form but a bare `args` works too; drop the
# separator so both spellings reach run_ref identically.
[ "${1:-}" = "--" ] && shift

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
remote="/tmp/ppu-ref"
sdk="/usr/local/PPU_SDK"
libs="${sdk}/CUDA_SDK/lib64:${sdk}/lib:${sdk}/sailSHMEM/lib"

echo "== copying sources to ${host}:${remote} =="
ssh "${host}" "rm -rf '${remote}' && mkdir -p '${remote}'"
scp -q "${here}"/geom_kernels.cu "${here}"/gemm_pipe.cu "${here}"/gemm_ablate.cu \
  "${here}"/mma_peak.cu "${here}"/run_ref.cpp "${here}"/build-ref-kernel.sh \
  "${here}"/make_peak_ir.py "${host}:${remote}/"

echo "== building device objects + host driver on ${host} =="
ssh "${host}" "cd '${remote}' && \
  export LD_LIBRARY_PATH='${libs}' && \
  PPU_SDK='${sdk}' ./build-ref-kernel.sh geom_kernels.cu && \
  PPU_SDK='${sdk}' ./build-ref-kernel.sh gemm_pipe.cu && \
  PPU_SDK='${sdk}' ./build-ref-kernel.sh gemm_ablate.cu && \
  PPU_SDK='${sdk}' ./build-ref-kernel.sh mma_peak.cu && \
  python3 make_peak_ir.py --chains 4 > mma_peak_ir.ll && \
  '${sdk}'/bin/llc -march=ppu -filetype=obj mma_peak_ir.ll -o mma_peak_ir.o && \
  g++ -O2 -std=c++17 -o run_ref run_ref.cpp -ldl"

echo "== device ${device_index} =="
ssh -t "${host}" "cd '${remote}' && VK_PPU_DEVICE_INDEX='${device_index}' \
  LD_LIBRARY_PATH='${libs}:/opt/accl-p' ./run_ref $*"
