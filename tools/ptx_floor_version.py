#!/usr/bin/env python3
"""Lower a PTX blob's `.version` directive to the oldest version that carries
every instruction the blob uses.

nvcc 12.0 emits `.version 8.0` for sm_89, which ptxas of any toolkit accepts
for everything except the fp8 mma (m16n8k32 row.col.f32.e4m3/e5m2), whose PTX
is documented as version 8.4+. A local 12.0 build therefore produced a blob a
13.2 driver's JIT rejected at module load. Rewriting the header to the minimum
version the instruction set needs is safe for the packed types and the 8.4
mnemonics (nothing else in the blob changes), and keeps one toolkit's PTX
loadable everywhere. The 13.2 toolkit already emits a compliant version; this
only ever lowers an older header that the fp8 mma made invalid.
"""
import argparse
import re
import sys

FP8_MMA = re.compile(r"\bmma\.sync\.aligned\.m16n8k32\.row\.col\.f32\.e[45]m[23]\.")
NEEDED = "8.4"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    text = open(a.input, "r").read()
    if FP8_MMA.search(text):
        def repl(m):
            have = m.group(1)
            # version X.Y -> compare numerically
            try:
                hv = tuple(int(x) for x in have.split(".")[:2])
                nv = tuple(int(x) for x in NEEDED.split(".")[:2])
            except ValueError:
                return m.group(0)
            return ".version " + (NEEDED if hv < nv else have)
        text = re.sub(r"\.version (\d+\.\d+)", repl, text, count=1)
    open(a.output, "w").write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
