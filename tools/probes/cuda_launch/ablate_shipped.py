#!/usr/bin/env python3
"""Emit memory-ablation copies of the SHIPPED GEMM kernel.

The question this answers: when `vkop_gemm_f16_swz` runs at ~81 TF/s and cuBLAS
at ~96, which half of the pipeline is holding it back? The probe of record for
that used a 128x256 tile (`gemm_cpasync_probe.cu`), i.e. not the tile that
ships. This patches the shipped source instead, so the arms differ from
production in exactly one instruction each.

Two deviceless knobs, matching gemm_cpasync_probe's:

  noload   cp.async emits nothing   -> the staging half costs nothing
  noldsm   ldmatrix results are 0   -> the smem->fragment half costs nothing
  both     neither                  -> the mma-only floor for this tile

Usage:
    ./ablate_shipped.py <outdir>
    # then, per variant:
    nvcc -ptx -std=c++17 -arch=sm_89 -DWS_PRODUCERS=0 \\
         -I<probes/cuda_launch> -o out/both.ptx out/both.cu
    # and compare in ONE process against base.ptx:
    JIT_PAIR_ALLOW_BAD=1 ./jit_pair base.ptx vkop_gemm_f16_swz 4 \\
        both.ptx vkop_gemm_f16_swz 4 4096 4096 4096 25 7

`base.cu` is unmodified and is written too, so both arms come from one build.

JIT_PAIR_ALLOW_BAD is required and correct here: these arms are wrong by
construction (they compute a matrix from zeroed fragments). The flag exists for
exactly this, and the timing is unaffected -- the instruction count changes
only inside the elided stages.

Result on b3 (4096^3, best-of, cuBLAS 96.2 before and after the run):

    shipped            81.2 TF/s     84% of cuBLAS
    noload             91.3          95%
    noldsm             93.6          97%
    both              102.8         107%   <- beats cuBLAS
    mma_peak          106.7         111%

So the gap is memory/MMA overlap in the shipped tile, split about evenly
between staging and the smem read, and the mma issue rate is not the problem.
"""
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "kernels" / "gemm_f16_swz.cu"

STAGE = 'asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" ::"r"(sa), "l"(g));'
STAGE_OFF = "(void)sa; (void)g;"

LDSM = {
    'asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"\n'
    '                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));':
        "(void)a; r[0]=r[1]=r[2]=r[3]=0u;",
    'asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"\n'
    '                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));':
        "(void)a; r[0]=r[1]=0u;",
    'asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\\n"\n'
    '                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));':
        "(void)a; r[0]=r[1]=0u;",
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__.split("Usage:")[1].split("\n\n")[0])
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    base = SRC.read_text()
    (out / "base.cu").write_text(base)
    print(f"base.cu    {len(base)} bytes (unmodified)")

    def variant(name, noload, noldsm):
        s = base
        if noload:
            assert STAGE in s, "staging asm not found -- kernel changed?"
            s = s.replace(STAGE, STAGE_OFF)
        if noldsm:
            for k, v in LDSM.items():
                assert k in s, f"ldmatrix form not found: {k.splitlines()[0][:50]}"
                s = s.replace(k, v)
        (out / f"{name}.cu").write_text(s)
        print(f"{name+'.cu':10s} {len(s)} bytes  "
              f"(staging {'off' if noload else 'on'}, "
              f"ldmatrix {'off' if noldsm else 'on'})")

    variant("noload", True, False)
    variant("noldsm", False, True)
    variant("both", True, True)


if __name__ == "__main__":
    main()
