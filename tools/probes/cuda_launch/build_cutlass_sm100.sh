#!/bin/bash
# Build the CUTLASS SM100 (TMA + tcgen05, 2-SM) fp16 GEMM reference for Thor
# (aarch64, sm_101a). Reaches cuBLAS 92% at 4096^3 with swizzle 4-8.
#
# Requires the COMPLETE CUTLASS 4.2 (the TVM-bundled copy at
# ~/.venv/.../tvm/3rdparty/cutlass is gutted: no builders/, no util/):
#   pip download --no-deps nvidia-cutlass==4.2.0.0 -d /tmp/cutlass_pkg
#   cd /tmp/cutlass_pkg && python -c "import zipfile,glob; \
#     zipfile.ZipFile(glob.glob('*.whl')[0]).extractall('.')"
# headers:   <unpack>/cutlass_library/source/include
# util:      <unpack>/cutlass_library/source/tools/util/include
#
# The host+device driver is ONE .cu compiled with -ccbin aarch64 g++ (a .cpp
# fails: device intrinsics like __syncthreads/threadIdx are undefined). The
# resulting aarch64 ELF embeds precompiled SASS, so it runs tcgen05 without the
# driver PTX JIT (which returns 218 INVALID_PTX for tcgen05 PTX).
#
# Usage: ./build_cutlass_sm100.sh <cutlass_unpack_dir> [out]
#   then on the board:  ./cutlass_sm100_bench 4096 4096 4096 10 4
#   (args: M N K reps swizzle; swizzle 4-8 is optimal at 4096)
#
# Two binaries come out, sharing the same flags:
#   cutlass_sm100_bench  one canonical config (256x256 2SM), the reference
#   cutlass_sm100_sweep  the same kernel at 7 tile/cluster/stage configs, picked
#                        by argv[1] -- the source of the "2x2 cluster reaches
#                        cuBLAS" result in the README
# With [out] given, they are <out> and <out>_sweep.
set -e
UNPACK=${1:?need cutlass unpack dir, e.g. /tmp/cutlass_pkg/unpack/cutlass_library/source}
OUT=${2:-/tmp/cutlass_sm100_bench}
SWEEP=$(dirname "$OUT")/$(basename "$OUT")_sweep
HERE=$(cd "$(dirname "$0")" && pwd)
SDK=/opt/gwm/nv_sdk/thoru/thoru-x86_64/cuda/usr/local/cuda-12.8
CL=$UNPACK/include
UTIL=$UNPACK/tools/util/include

CFLAGS="-ccbin aarch64-linux-gnu-g++ -arch=sm_101a -std=c++17 \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -I$CL -I$UTIL -I$SDK/targets/aarch64-linux/include"
LIBS="-L$SDK/thor/targets/aarch64-linux/lib/stubs -lcublasLt -lcublas \
  -L$SDK/targets/aarch64-linux/lib -lcudart"

$SDK/bin/nvcc $CFLAGS -o "$OUT" "$HERE/cutlass_sm100_bench.cu" $LIBS
echo "built $OUT"
$SDK/bin/nvcc $CFLAGS -o "$SWEEP" "$HERE/cutlass_sm100_sweep.cu" $LIBS
echo "built $SWEEP"
