#!/usr/bin/env bash
# Compile one .cu to a loadable PPU object, split around the broken host path.
#
# See build-and-run.sh for why: hgcc's host compilation is unusable on the PPU
# box (force-included x86 intrinsic header conflicts with the compiler's own
# builtins), but its device compilation works. So:
#
#   hgcc --bc      device bitcode for the ppu target
#   llvm-dis       to text, so the `noinline` strip below can run
#   sed            drop `noinline` (see DEVICE CALLS below)
#   opt -globaldce remove internal helpers that are unreachable from the kernel
#                  but still reference __hggc_reflect, which llc cannot lower
#   llc            PPU object, loadable with cuModuleLoadData
#
# DEVICE CALLS DO NOT WORK ON THIS DEVICE
# ---------------------------------------
# Any call that reaches llc still un-inlined becomes `s.savepc` + `simt.rcbr.t`
# (return to a runtime-saved PC), and that return faults on launch: the device
# raises "Exception KI out of range" and the host sees CUDA error 719. Nothing
# in the callee runs.
#
# llc runs its own inliner, so ordinary helpers are fine: gemm_ref (called from
# seven wrappers) and the mma_peak helpers all get inlined and their objects
# contain zero `s.savepc`. What it will NOT inline is anything marked
# `noinline` -- and the SDK's CUDA headers mark the __half conversions that way
# (`__device__ ... __attribute__((noinline)) float __half2float(__half)`).
# Every kernel that touches a half therefore emitted a real call and faulted
# before reaching its first conversion.
#
# Stripping the attribute lets opt/llc inline them; the result is correct
# (half<->float round trip bad=0/256, geom sweep maxabs 0.0). This is why the
# old direct-hgcc `best7` binary worked and the split build did not: hgcc's own
# pipeline apparently drops the attribute, and its host half is what is broken.
#
# The check at the bottom asserts the property directly -- no `s.savepc` in the
# object -- because that is the defect, not "the IR has a call statement".
#
# Usage: PPU_SDK=/usr/local/PPU_SDK ./build-ref-kernel.sh geom_kernels.cu
set -euo pipefail

src="${1:?usage: build-ref-kernel.sh <file.cu>}"
sdk="${PPU_SDK:-/usr/local/PPU_SDK}"
base="${src%.cu}"

"${sdk}/bin/hgcc" -O3 -arch=ppu001 --bc "${src}" -o "${base}.bc"

"${sdk}/bin/llvm-dis" "${base}.bc" -o "${base}.raw.ll"
sed 's/ noinline//g' "${base}.raw.ll" > "${base}.ni.ll"

# The bitcode carries libdevice-style helpers (fp div slow paths, etc.) that
# nothing in the kernel calls. They survive because they are `internal`, not
# because they are live, and llc fails on the __hggc_reflect calls inside them.
# globaldce removes exactly the unreachable ones; -O3 re-runs the reachability
# analysis after that removal.
"${sdk}/bin/opt" -O3 -globaldce "${base}.ni.ll" -S -o "${base}.opt.ll"

if grep -q __hggc_reflect "${base}.opt.ll"; then
  echo "error: ${base}.opt.ll still references __hggc_reflect after globaldce" >&2
  exit 1
fi

"${sdk}/bin/llc" -march=ppu -filetype=obj "${base}.opt.ll" -o "${base}.o"

# A surviving device call would build but fault at launch, so refuse to hand
# back an object that has one. `s.savepc` is that call's signature (llc only
# emits it for a non-inlined call's return address).
if "${sdk}/bin/llvm-objdump" -d "${base}.o" | grep -q 's\.savepc'; then
  echo "error: ${base}.o contains a device call (s.savepc); it would fault at" >&2
  echo "launch with 'KI out of range'. Some callee is still not inlined --" >&2
  echo "check for an attribute other than noinline keeping it out." >&2
  exit 1
fi

echo "built ${base}.o ($(stat -c%s "${base}.o") bytes)"
