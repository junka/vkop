#!/bin/sh
# Build the kq tile probe: the engine's matmul_lowbit_tile.comp builds
# (t<BITS>_64 = 64x64, t<BITS>_32s = 32x64 two K slices), the matmul_lowbit.comp
# GEMVs it replaces at prefill row counts (g<BITS>_r1 / _r4), the coop GEMM
# (c<BITS>_8 = 64x64 Apple 8x8 build, c<BITS>_8_32 = 32x64 tile, c<BITS>_16 =
# KHR 16x16), and the host. OUT=<dir> puts everything there (default: here).
#   ./probe 256 2560 6144 3 128 1 0 g3_r4.spv:g:4 t3_64.spv:t:64:64 \
#     t3_32s.spv:t:32:64 c3_8.spv:c:1:64:64 c3_8.spv:c:4:64:64
set -e
cd "$(dirname "$0")"
S=$PWD/../../shaders/buffer
H=$PWD/probe.cpp
O=${OUT:-.}
mkdir -p "$O"
cd "$O"
F="-c -fshader-stage=compute --target-spv=spv1.3 -O --target-env=vulkan1.1"
C="-c -fshader-stage=compute --target-spv=spv1.3"
for b in 2 3 4; do
  glslc $F -DBITS=$b -DRM=1 $S/matmul_lowbit.comp -o g${b}_r1.spv
  glslc $F -DBITS=$b -DRM=4 $S/matmul_lowbit.comp -o g${b}_r4.spv
  glslc $F -DBITS=$b -DBM=64 -DBN=64 $S/matmul_lowbit_tile.comp -o t${b}_64.spv
  glslc $F -DBITS=$b -DBM=32 -DBN=64 -DKSPLIT=2 $S/matmul_lowbit_tile.comp -o t${b}_32s.spv
  glslc $C -DBITS=$b -DTILE=8 $S/matmul_lowbit_coop.comp -o c${b}_8.spv
  glslc $C -DBITS=$b -DTILE=8 -DACT_BF16 $S/matmul_lowbit_coop.comp -o c${b}_8_bf16.spv
  glslc $C -DBITS=$b -DTILE=8 -DSG_M=1 $S/matmul_lowbit_coop.comp -o c${b}_8_32.spv
  glslc $C -DBITS=$b -DTILE=16 $S/matmul_lowbit_coop.comp -o c${b}_16.spv
done
clang++ -O2 -std=c++20 -I/opt/homebrew/include "$H" -L/opt/homebrew/lib -lvulkan -o probe
