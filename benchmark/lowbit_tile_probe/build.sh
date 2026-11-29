#!/bin/sh
# Build the kq tile probe: the engine's matmul_lowbit_tile.comp builds
# (t<BITS>_64 = 64x64, t<BITS>_32s = 32x64 two K slices), the matmul_lowbit.comp
# RM=4 GEMV it replaces at prefill row counts (g<BITS>_r4), and the host.
#   ./probe 256 2560 6144 3 128 1 0 g3_r4.spv:g:4 t3_64.spv:t:64:64 t3_32s.spv:t:32:64
set -e
cd "$(dirname "$0")"
S=../../shaders/buffer
F="-c -fshader-stage=compute --target-spv=spv1.3 -O --target-env=vulkan1.1"
for b in 2 3 4; do
  glslc $F -DBITS=$b -DRM=4 $S/matmul_lowbit.comp -o g${b}_r4.spv
  glslc $F -DBITS=$b -DBM=64 -DBN=64 $S/matmul_lowbit_tile.comp -o t${b}_64.spv
  glslc $F -DBITS=$b -DBM=32 -DBN=64 -DKSPLIT=2 $S/matmul_lowbit_tile.comp -o t${b}_32s.spv
done
clang++ -O2 -std=c++20 -I/opt/homebrew/include probe.cpp -L/opt/homebrew/lib -lvulkan -o probe
