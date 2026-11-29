#!/bin/sh
# Build the low-bit GEMV probe (shaders + host) in this directory.
set -e
cd "$(dirname "$0")"
glslc -O --target-env=vulkan1.2 -DLUT4 gemv.comp -o gemv_lut4.spv
glslc -O --target-env=vulkan1.2 -DBITS=4 gemv.comp -o gemv_b4.spv
glslc -O --target-env=vulkan1.2 -DBITS=3 gemv.comp -o gemv_b3.spv
glslc -O --target-env=vulkan1.2 -DBITS=2 gemv.comp -o gemv_b2.spv
glslc -O --target-env=vulkan1.2 -DBITS=3 -DB3N gemv.comp -o gemv_b3n.spv
clang++ -O2 -std=c++20 -I/opt/homebrew/include probe.cpp -L/opt/homebrew/lib -lvulkan -o probe
for b in 4 3 2; do for r in 4 2; do
  glslc -O --target-env=vulkan1.2 -DBITS=$b -DR=$r gemv_kmajor.comp -o gemv_k${b}_r${r}.spv
done; done
