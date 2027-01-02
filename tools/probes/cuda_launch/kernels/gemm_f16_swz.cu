// Multi-precision cp.async GEMM for the VK_NV_cuda_kernel_launch bridge.
//
// Per-warp 64x64 tile on the XOR-swizzled shared memory of gemm_swz_probe.cu,
// with split-K (grid.z = KS, fp32 partials + a reduce pass).
//
// PRECISIONS. Two families, one body:
//   * 16-bit (fp16, bf16): mma.m16n8k16, BK = 32 halfs (64-byte rows), B is
//     [BK][BN] read with ldmatrix x2.trans. fp16 and bf16 differ ONLY in the
//     mma mnemonic and the output conversion -- the fragments, the swizzle and
//     every address are identical, so they share one templated body.
//   * 8-bit (e4m3/e5m2/s8): mma.m16n8k32, a DIFFERENT fragment layout. A is
//     still ldmatrix x4 on [M][K], but B must be ldmatrix x2 NON-transposed on
//     an [N][K] shared tile (verified 0/128 bad against a scalar reference).
//     That layout forces a strided global read (the weight is [K][N] row-major,
//     so a 16-byte sB chunk gathers 16 rows), which cp.async cannot coalesce --
//     so the 8-bit family is NOT instantiated here. It needs a transposed load
//     or a pre-transposed weight before it is worth shipping; see the README.
//
// Swizzle: chunk' = (chunk & ~3) | ((chunk ^ row) & 3)  (64-byte groups).
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#ifndef BM
#ifndef L2SWIZ
#define L2SWIZ 0
#endif

#define BM 128
#endif
#ifndef BN
#define BN 128
#endif
#ifndef BK
#define BK 32
#endif
// Production default (2026-12-17): STAGES=2 is part of the shipped arm
// (LDG_STAGE=1 is a two-buffer register ring; see the LDG_STAGE comment).
#ifndef STAGES
#define STAGES 2
#endif
#ifndef WM
#define WM 2
#endif
#ifndef WN
#define WN 2
#endif
#ifndef WTM
#define WTM 64
#endif
#ifndef WTN
#define WTN 64
#endif
// Production default: launch_bounds minBlocksPerMultiprocessor = 2 (2 CTA/SM),
// the occupancy the k8 arm was tuned and measured at.
#ifndef MINBLK
#define MINBLK 2
#endif
// The byte-weight body needs three shared tiles per stage (A fp16, B raw
// bytes, B dequantized fp16), so a stage is 20 KiB. Its loop is a one-barrier
// pipeline with NA_SLOTS_B = BSTAGES + 1 A slots (see gemm_byte_body), so
// default 2 is 3*8K + 2*4K + 2*8K = 48 KiB (fits the in-command-buffer route
// and 2 CTA/SM); 3 would be 72 KiB (1 CTA/SM). Default 2.
#ifndef BSTAGES
#define BSTAGES 2
#endif

#define WARPS (WM * WN)
// Warp specialization: -DWS_PRODUCERS=N adds N producer warps that do nothing
// but issue cp.async, and the compute warps -- consumers -- drop their staging
// and their block-wide barriers in favour of per-stage mbarriers. 0 (the
// default) must produce byte-identical PTX to the pre-WS kernel: every WS block
// below is inside #if, and the shared arrays/thread counts are only widened
// when the macro is set.
//
// Role split when set: warps 0..WARPS-1 compute, warps WARPS..WARPS+WS_PRODUCERS-1
// stage. THREADS grows with the roles; the grid does not change.
#ifndef WS_PRODUCERS
#define WS_PRODUCERS 0
#endif
// Pair the B-fragment reads into one ldmatrix.x4.trans per two n8 groups (see
// ldsm_x4_trans). Halves B's LDSM count for identical bytes. Off by default so
// the shipped PTX is byte-identical; enable to A/B it.
//
// This is the ADJACENT-pair form, nt with nt+1, and it loses 2.0 %: under
// chunk' = (chunk & ~3) | ((chunk ^ row) & 3) the partner of chunk c is
// swz(c+1, r), which is swz(c, r) + 1 only when (r & 3) == 0. For the other
// three quarters of the lanes the two addresses are not adjacent, so the pair
// has to be selected per lane per iteration -- 201 -> 211 registers for 8 fewer
// LDSM. Kept for the record; BPAIR4 is the form that actually works.
// Production default: on (part of the k8 + LDG_STAGE arm).
#ifndef BPAIR
#define BPAIR 1
#endif
// BPAIR4 pairs nt with nt+NP (NP = NT/2 = 4 chunks) instead of nt+1. The
// swizzle is a permutation WITHIN each 4-chunk group, so shifting by any
// multiple of 4 commutes with it:
//     swz_chunk(c + 4k, r) == swz_chunk(c, r) + 4k     (verified, 0/192 failures)
// The partner therefore sits at a CONSTANT +NP*16 bytes from this lane's own
// address, and since ldmatrix.x4.trans takes its matrices 2,3 from whatever
// lanes 16-31 address, a lane's partner offset is simply "am I a high lane" --
// folded into colB at setup, not selected in the loop. That is the shape the
// cuBLAS sm_80 SASS shows: `LDSM.16.M88.4 [R2+UR5+0x2000]`, a per-lane base
// plus a uniform offset, with the B operand base registers stepping by +2
// (168,170,...,202) because one x4 feeds two mma B operands.
//
// Unlike BPAIR this costs no extra live state: colB still holds NP entries
// (half of NT) and the x4 result lands in a pair-major buffer that mma consumes
// directly, with no copy and no select.
#ifndef BPAIR4
#define BPAIR4 0
#endif
// PREFETCH_BOTH reads both k16 fragments of a stage before issuing any mma, so a
// fragment is consumed two steps after it is read instead of one.
//
// MEASURED NULL: ptxas already schedules it that way. The flag compiles to the
// same 1056 instructions with the same mix (24 LDSM, 64 HMMA, 172 other) and
// differs only in operand/schedule detail -- not byte-identical, but instruction
// for instruction. It is kept as a documented dead end rather than a knob.
#ifndef PREFETCH_BOTH
#define PREFETCH_BOTH 0
#endif
// FRAG_DB=1 holds TWO K tiles of fragments in registers: the tile being mma'd and
// the tile being preloaded. This is the lever the register budget was still owed
// -- shipped uses 201 of the 256 a 2-CTA/SM launch allows -- and it is the first
// change since BK=64 to measure POSITIVE at production occupancy.
//
// Mechanism, per lap n: mma tile n out of registers ALREADY HELD, then preload
// tile n+1. Every LDSM ends up a whole tile of HMMA away from its consumer
// instead of the shipped kernel's p0=23.
//
// ---- MEASURED: +0.7 % and +1.3 %, two runs, both arms at 2 CTA/SM ----------
//   run 1 (7 rds x 15):  base 74.2 TF/s, FRAG_DB 74.6, B/A 0.9933
//   run 2 (15 rds x 15): base 69.2 TF/s, FRAG_DB 69.6, B/A 0.9872
// The absolute scatter between runs is the shared box's clock, not the arms;
// the per-round ratio is stable. Small but real: it removes a cost without
// closing the gap to cuBLAS.
//
// ---- FRAG_DB + BPAIR is the best configuration measured: +2.5 % -------------
//   BPAIR alone            -2.4 %  (both arms 2 CTA/SM, 7 rds x 15)
//   FRAG_DB alone          +1.3 %
//   FRAG_DB + BPAIR        +2.4 % (7 rds) and +2.5 % (15 rds)
// The combination beats the sum of its parts by a wide margin (-2.4 + 1.3 would
// be -1.1), so the two are not additive costs that happen to net out: BPAIR
// halves B's LDMatrix count (24 -> 16 per loop, all four B fragments per x4) and
// FRAG_DB then has less read traffic to hide behind the mma. Both spend only
// registers, so this is still the shipped 48 KiB / 2 CTA/SM configuration.
//
// Note BPAIR below is the nt/nt+1 pairing, not BPAIR4: BPAIR4's consumer
// (mma_f16_2) is never called anywhere, so that flag only shrinks colB's table
// and changes nothing -- an earlier "-0.9 %" reading of it measured an unmodified
// kernel. BPAIR's x4 result lands contiguously over two adjacent [2]-arrays, so
// it needs the plain mma wrapper and does work.
//
// Cost, measured rather than estimated: 228 registers at STAGES=3 (232 at 4),
// 0 spill / 0 local. The naive 128 accumulators + 2 x 64 fragment registers =
// 256 overshoots because ptxas keeps only the live half of each fragment pair.
//
// Two things worth not repeating:
//   * Preload BEFORE the mma and ptxas packs the LDSMs next to the mma, giving a
//     SHORTER distance than the shipped loop (p0=10 vs 23). After is the point.
//   * STAGES=4 is not required and costs: the preload only needs the slot to be
//     landed, which cpa_wait<0> at STAGES=3 already guarantees (it drains the
//     ring). At 4 stages the arm is 64 KiB / 1 CTA/SM and measures -24.8 %, but
//     an unchanged kernel at 4 stages already loses 2.8 %, so most of that is
//     the stage count, not this scheme.
#ifndef FRAG_DB
#define FRAG_DB 0
#endif
// EPI_SKIP=1 elides the C store (the kernel still computes everything, so it is
// wrong by construction -- build with JIT_PAIR_ALLOW_BAD=1). This measures what
// the epilogue costs, which is the one line of the cuBLAS comparison never
// quantified: its whole epilogue sits OUTSIDE the main loop (128 FMUL + 32
// HADD2 + 32 FFMA + 24 LDS.128 + 9 STG, all at addresses past the loop's
// backward branch), and it streams C out with 9 STG where this kernel emits 128
// STG.E. Each of the two is 64x64 per warp, so the difference is the store
// shape, not the amount.
#ifndef EPI_SKIP
#define EPI_SKIP 0
#endif
#if FRAG_DB && (STAGES < 3)
#error "FRAG_DB needs STAGES >= 3 (at 3 the preload fully drains the ring)"
#endif
#if FRAG_DB && (WS_PRODUCERS != 0 || LDG_STAGE)
#error "FRAG_DB is the uniform path (no warp specialisation)"
#endif
// FRAG_DB + BPAIR is the combination worth measuring: both spend only
// registers, and they attack different halves of the same LDSM cost (BPAIR
// halves B's LDSM count, FRAG_DB moves what is left a tile away from its
// consumer). load_frag mirrors compute()'s BPAIR read for this reason.
#if FRAG_DB && BPAIR4
#error "BPAIR4 has no consumer wired up (mma_f16_2 is never called); use BPAIR"
#endif
// SMEM_ADDR32 stages through a shared-address-space base instead of a generic
// pointer. Worth 6 fewer instructions in the loop (260 -> 254) and 0.2 % of
// wall clock -- measured, noise-adjacent. ptxas already hoists most of the
// generic->shared conversion; kept for the record.
#ifndef SMEM_ADDR32
#define SMEM_ADDR32 0
#endif
// ADDR_BYTE precomputes each thread's ldmatrix byte addresses at setup
// (shared base + row + swizzle) and adds only the uniform stage offset inside
// the loop, so ptxas can fold the offset into the LDSM addressing mode
// (`LDSM [R+UR+imm]`, what cuBLAS's loop has) instead of emitting a per-lane
// LEA for every fragment each lap. Off by default so the shipped PTX is
// unchanged.
#ifndef ADDR_BYTE
#define ADDR_BYTE 0
#endif
// LDG_STAGE=1 replaces the cp.async staging ring with the scheme cuBLAS actually
// uses on this box. What it runs (CUPTI, libcublasLt) is
// `ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_nn`: 128x128 tile,
// 4 warps, 2 CTA/SM, 234 registers, static smem 32768, no dynamic smem, and NO
// cp.async -- its loop is LDG (global->register, .CONSTANT) then STS.128
// (register->shared), with a single BAR.SYNC between the store and the next load.
//
// ---- MEASURED: -14.3 % (worse) at 4096^3, equal occupancy ------------------
//
// 9 interleaved rounds x 20 iters, both arms at 2 CTA/SM:
//   base (cp.async s3)  median 1.796 ms / 76.5 TF/s
//   LDG_STAGE (s2)      median 2.085 ms / 65.9 TF/s   B/A median 1.1428
//
// The loop does get shorter -- 260 -> 254 instructions, 4.06 -> 3.97 per HMMA,
// REG 201 -> 234 (cuBLAS's exact 234), no spills, no local memory -- and it is
// still slower. So the whole premise of this item was wrong: the cp.async ring
// was not costing anything that LDG+STS could win back. Overlap bought by the
// three-stage ring is worth more than the ~6 instructions the register-buffered
// form saves, even though STAGES 4/5 over 3 measure worthless.
//
// What the 254 vs 180 comparison still says is that the remaining 74-instruction
// gap is NOT in the load path. It is in the fragment gather: this kernel needs 24
// LDSM (16 x MT88.2 + 8 x M88.4) where cuBLAS needs 8 x MT88.4 / 8 x M88.4 for
// the same 131072 MACs, plus 110 integer instructions against cuBLAS's 17. That
// is item 2 (m16n8k8, which makes A's fragments come out as x4 instead of 2 x x2)
// and item 3 (B as [N][K] so its read is a plain x4), not item 1.
//
// Kept because it is the evidence for the above, and because it is the only arm
// that reaches cuBLAS's register count. Default OFF; the shipped PTX is unchanged.
//
// ---- RE-MEASURED, and the story changes: LDG_STAGE + BPAIR wins -------------
//
// The -14.3 % above was measured on the raw arm. Three things were wrong with
// it, found by reading its b3-compiled SASS (b3 = CUDA 13.2 ptxas):
//
//   * its steady path still had 24 LDSM (16 x2.trans + 8 x4): BPAIR was never
//     combined with LDG_STAGE, so the arm was comparing a 24-LDSM loader against
//     a 24-LDSM loader and attributing the whole difference to the load path.
//     With -DBPAIR=1 it is 16 LDSM (8 x4.trans + 8 x4), the same shape as cuBLAS.
//   * the cp.async prologue (`for s < STAGES-1: issue(s); cpa_commit()`) ran
//     even under LDG_STAGE, leaving 8 LDGSTS + a LDGDEPBAR group nothing waited
//     on, per CTA. Now `#elif !LDG_STAGE`. (Outside the loop, so worth 0 %.)
//   * a 2-stage LDG ring was compared with a 3-stage cp.async ring. The fair
//     comparison of the loop SHAPE is at the same LDSM count.
//
// The steady path under -DSTAGES=2 -DLDG_STAGE=1 -DBPAIR=1 is 146 instructions
// (vs shipped 215, cuBLAS 181): 64 HMMA, 16 LDSM, 8 LDG.E.128.CONSTANT,
// 8 STS.128, 1 BAR.SYNC.DEFER_BLOCKING, 0 DEPBAR/LDGDEPBAR, 236 registers
// (2 CTA/SM). Measured at 4096^3, interleaved in one process:
//   LDG_STAGE+BPAIR vs shipped               B/A 0.9821  (+1.8 % faster, 7 rds)
//   LDG_STAGE alone vs LDG_STAGE+BPAIR       B/A 0.8732  (+12.7 %, 5 rds)
//   LDG_STAGE+BPAIR+EPI_SPLIT=4 vs shipped   B/A 0.9591  (+4.1 %, 15 rds)
//   ... vs FRAG_DB+BPAIR+EPI_SPLIT=4         B/A 0.9978  (tie, 7 rds)
// and numerically identical to the shipped kernel (rel 3.456e-04).
//
// So the wait form IS unifiable -- "wait 0, 8 LDG.CONSTANT, 8 STS.128, 1 BAR"
// IS reachable at this occupancy -- and with BPAIR the LDG_STAGE arm is faster
// than the shipped one. What it does NOT do is close the gap: 4.1 % vs cuBLAS's
// ~25 %. The remaining differences from cuBLAS are then no longer the load path:
// 146 vs 181 instructions is LDSM 16 = cuBLAS's 16, and the per-iteration
// address arithmetic is LEA/IMAD.WIDE (10 LEA + 7 IMAD.WIDE vs cuBLAS's 13
// IADD3 + 2 LOP3).
//
// ---- ADDR_BYTE: the address form CAN be aligned, and it does not pay -------
//
// The address gap is a ptxas codegen question, and it is solvable: precompute
// each thread's ldmatrix byte address (shared base + row + swizzle) at setup and
// add only the uniform stage offset in the loop (-DADDR_BYTE=1). ptxas then
// emits exactly cuBLAS's form, `LDSM [R+UR+imm]`, for all 16 LDSM (16/16 vs
// 0/16 in ldgbp4), and the steady path drops 148 -> 132 instructions (16 fewer;
// the 2 LEA+IMAD for the A base remain as the only per-lap address ops).
//
// Measured at 4096^3, interleaved, rel 3.456e-04 (same as shipped), 2 CTA/SM,
// 240 regs / 0 spill (ldgbp4: 237):
//   LDG_STAGE+BPAIR+EPI_SPLIT=4 + ADDR_BYTE vs without   B/A 1.1217 (-12.2 %, 5 rds)
//   shipped cp.async + ADDR_BYTE vs shipped (8/24 LDSM [R+UR], 215 -> 195 instrs)
//                                                        B/A 0.9992 (+0.1 %, 5 rds)
// The SASS confirms why: the aligned form issues 12 of 16 LDSM in one block at
// the top of the loop (positions 3..16; ldgbp4 spreads them 9..60), and the
// last LDSM moves from pos 60 to 42, so the per-LDSM conservation is worse even
// though the head batch is the same. Fewer instructions, worse schedule. So
// address arithmetic is NOT what this kernel pays for; do not re-try
// address-form alignment without measuring the schedule.
//
// LDSM->HMMA distance in HMMA-work units (m16n8k8 equivalents): cuBLAS 30..45
// (p50 32) for all 16 LDSM; ldgbp4 2..76 (p50 43) -- the loop-head batch is
// consumed after 1-9 units and the rest after 34-76. The old "p50 30.5 vs 46"
// counted instructions against a loop with twice the HMMA, so it overstated the
// gap; the real difference is the head-of-loop batch, which FRAG_DB already
// moved (p50 58) for +1-2 %.
// Production default: on (the register-buffered LDG+STS staging walk).
#ifndef LDG_STAGE
#define LDG_STAGE 1
#endif
#if LDG_STAGE && (STAGES != 2)
#error "LDG_STAGE is a two-buffer scheme; build it with -DSTAGES=2"
#endif
#if LDG_STAGE && WS_PRODUCERS != 0
#error "LDG_STAGE is the uniform (no warp-specialisation) path only"
#endif
// ROTATE=1 rotates the LDG_STAGE K loop so the staging sits BETWEEN the two
// k16 halves of an iteration instead of after both, which is how cuBLAS's loop
// reads in SASS:
//   load k16=0 fragment of tile n (post-BAR of n-1, or prologue for n=0)
//   mma k16=0  while loading k16=1 fragments of tile n
//   sts(n+1); BAR; ldg(n+2); load k16=0 of tile n+1
//   mma k16=1
// The point is the HMMA after the BAR and the STS/LDG/LDSM interleaved into the
// HMMA stream (cuBLAS's loop has no HMMA-free gap > 1; ldgbp4/k8 are three
// contiguous blocks: compute -> STS -> BAR -> LDG). Buffer lifetime is the
// same: all reads of buffer n&1 happen before the BAR of lap n, the writes to
// it happen in lap n+1's sts_regs.
//
// ---- MEASURED: negative, -8.7 % on k8 and -0.7 % on ldgbp4 -----------------
//
// 4096^3 on b3, interleaved one process, 5 rds x 15, rel 3.456e-04, 0 spill,
// 2 CTA/SM (254/255 regs):
//   rot_k8 (LDG_STAGE+BPAIR+EPI_SPLIT=4+MMA_K8) vs k8   B/A 1.0872 (-8.7 %)
//   rot_k16 (same, k16) vs ldgbp4                       B/A 1.0074 (-0.7 %)
//   rot_k8 + ADDR_BYTE vs rot_k8                        B/A 0.9993 (tie)
//   first unpeeled draft (guarded loop) vs k8           B/A 1.2131 (-21.3 %)
// The peeling (main loop unconditional, last two tiles hoisted out) fixed most
// of the first draft's loss, but the SASS shows why the rotation still pays:
// ptxas hoists mma_k(0) ABOVE the BAR (it touches no shared memory) and leaves
// the post-BAR load_k(0) as the only LDSM near the BAR, while rematerialising
// the whole per-lane swizzle/address chain inside the loop for each load_k
// variant (ADDR 57 vs k8's 29, loop 223 vs 212). The "interleave" it produces
// is STS/LDG before the first H64 and LDSM interleaved into the second H64,
// not cuBLAS's HMMA on both sides of the BAR. Do not re-try without fixing the
// address rematerialisation first.
#ifndef ROTATE
#define ROTATE 0
#endif
#if ROTATE && (!LDG_STAGE || FRAG_DB || PREFETCH_BOTH || BK / 16 != 2)
#error "ROTATE is the two-k16 LDG_STAGE loop rotation only"
#endif
// PEEL=1 hoists the last two K tiles out of the LDG_STAGE loop so the main
// loop body has no `n+1 < KTP` / `n+2 < KTP` guards. Those guards are what
// puts the compute block and the staging block in separate basic blocks (ptxas
// cannot schedule STS/LDG across the `@P0 BRA` at the end of compute), which
// is why our steady path is three contiguous blocks where cuBLAS's loop
// interleaves staging into HMMA. The peeled main loop is:
//   for (n = 0; n + 2 < KTP; n++) { compute(n&1); sts(n+1); BAR; ldg(); }
//   if (KTP >= 2) { compute(n&1); sts(n+1); BAR; }   // penultimate
//   if (KTP >= 1) { compute(n&1); }                  // last
// Buffer lifetime unchanged; one BAR per K tile.
//
// ---- MEASURED: negative, -24.9 % on k8 and -19.2 % on ldgbp4 ---------------
// 4096^3 on b3, interleaved one process, 7 rds x 15, rel 3.456e-04, 0 spill,
// 2 CTA/SM (254 regs, steady path 206 vs k8's 212, ADDR 40 vs 29, PRED 3 vs
// 7, BRA 2 vs 5):
//   peel_k8  (LDG_STAGE+BPAIR+EPI_SPLIT=4+MMA_K8) vs k8  B/A 1.2487 (-24.9 %)
//                                                         B/A 1.2428 (-24.3 %)
//   peel_k16 vs ldgbp4                                   B/A 1.1915 (-19.2 %)
// It does produce cuBLAS's interleaved shape (STS 40-71 interleaved with LDG
// 56-66, HMMA from 52 and BAR at 203), but all 16 LDSM cluster at the loop top
// (pos 14-39) and the LDG->STS distance becomes ~a full loop. ptxas moved the
// wait/scoreboard placement and the stall sum drops only from 733 to 657 while
// the runtime regresses 25 %: the schedule, not the instruction count, is the
// cost. Do not re-try without keeping k8's per-lap staging order.
#ifndef PEEL
#define PEEL 0
#endif
#if PEEL && (!LDG_STAGE || ROTATE || FRAG_DB || PREFETCH_BOTH)
#error "PEEL is the unrotated LDG_STAGE loop only"
#endif
// STS_BYTE=1 hoists the STS base pointers out of the LDG_STAGE loop as byte
// addresses and toggles the stage with a single XOR per buffer (cuBLAS's two
// `LOP3.LUT R, R, 0x4000` per loop), instead of re-deriving the generic->shared
// base plus the runtime `(n&1)` offset every lap (9 instructions in k8's SASS:
// ULEA/ULOP3/LOP3/LEA/IADD3/IMAD/IMAD.SHL x2...). The per-copy i offsets are
// compile-time multiples of a_sstride/b_sstride and fold into STS immediates.
// Only the STS base is hoisted -- the LDSM addresses stay in the compute()
// form on purpose: ADDR_BYTE showed that hoisting those too collapses the
// schedule (-12 %).
//
// ---- MEASURED: tie on k8, -1.7 % on ldgbp4 ---------------------------------
// 4096^3 on b3, interleaved one process, 7 rds x 15, rel 3.456e-04, 0 spill,
// 2 CTA/SM:
//   sb_k8  (LDG_STAGE+BPAIR+EPI_SPLIT=4+MMA_K8) vs k8  B/A 0.9986 (tie)
//   sb_k16 vs ldgbp4                                   B/A 1.0165 (-1.7 %)
// The STS block loses its generic->shared/`(n&1)` chain (210 vs 212 steady,
// two LOP3 toggles at 180-181), but the toggled bases stay live in registers
// and ptxas adds UIADD3/ULDC/UISETP/PLOP3/IMAD.MOV around the STS block, so
// total ADDR rises 29 -> 37. No win; kept as a documented null.
#ifndef STS_BYTE
#define STS_BYTE 0
#endif
#if STS_BYTE && (!LDG_STAGE || ADDR_BYTE)
#error "STS_BYTE is the LDG_STAGE loop and replaces the ADDR_BYTE STS path"
#endif
// UNROLL2=1 unrolls the LDG_STAGE K loop by two, so every buffer index inside
// the body is a compile-time 0/1 instead of the runtime `n & 1`. That folds the
// per-lap stage-offset chain (USHF/ULOP3 -> UR7 -> eleven `LEA ... UR7` in k8's
// SASS) into immediates of the LDSM/STS addressing modes, the same way
// RING_UNROLL does for a cp.async ring. The remainder (KTP odd, or the last
// partial tiles) runs the original guarded loop.
//
// ---- MEASURED: negative, -27.2 % on k8 -------------------------------------
// 4096^3 on b3, interleaved one process, 5 rds x 15: 255 regs, 68 B spill,
// loop body 470 instructions (256 HMMA, 2 BAR, 24 LDG), B/A 1.2724. The extra
// live set pushes past the 2-CTA register budget and the spilled addresses
// cost more than the fold saves.
#ifndef UNROLL2
#define UNROLL2 0
#endif
#if UNROLL2 && (!LDG_STAGE || ROTATE)
#error "UNROLL2 is the unrotated LDG_STAGE loop only"
#endif
// TAIL_OUT=1 hoists the per-lap `if (tail)` (the M-remainder guard inside
// ldg_regs) out of the LDG_STAGE K loop by emitting an aligned loop and a
// tail loop, selected once per CTA. In k8's SASS the tail test is a per-lap
// PLOP3 (13-cycle fixed stall) + branch + jump over the tail block, executed
// on every lap even when M % BM == 0.
//
// ---- MEASURED: small positive, +0.5-0.7 % on k8 ---------------------------
// 4096^3 on b3, interleaved one process, 15 iters, rel 3.456e-04, 0 spill,
// 2 CTA/SM:
//   to_k8 (k8 + TAIL_OUT) vs k8   B/A 0.9931 (+0.7 %, 7 rds)
//                                 B/A 0.9946 (+0.5 %, 15 rds)
// Aligned loop 210 instructions (BRA 3 vs 5, PLOP3 3 vs 4, stall sum 690 vs
// 733); the tail loop is the old 227-instruction path. Small but repeatable.
// Production default: on (part of the shipped k8+TAIL_OUT arm).
#ifndef TAIL_OUT
#define TAIL_OUT 1
#endif
#if TAIL_OUT && (!LDG_STAGE || ROTATE)
#error "TAIL_OUT is the unrotated LDG_STAGE loop only"
#endif
// STS_UNCOND=1: the last lap's sts_regs writes the OTHER buffer with the same
// tile it already computed (harmless; nothing reads it) and __syncthreads is
// uniform, so only the LDG needs the `n + 2 < KTP` guard. Removes the per-lap
// `if (n + 1 < KTP)` branch (and its PLOP3) from the steady loop.
// ---- MEASURED: negative (-14.9 % vs the production k8+TAIL_OUT arm) --------
// Removing the per-lap `if (n + 1 < KTP)` branch makes ptxas predicate the
// whole staging region on `@!P0` and interleave STS/LDG into the HMMA block
// (loop: 201 instr, 1 BRA, 0 PLOP3, 255 regs); the clean compute -> STS ->
// BAR -> LDG order the 3-branch loop gives ptxas is what keeps the tile
// pipeline overlapped. Same failure mode as ADDR_BYTE.
#ifndef STS_UNCOND
#define STS_UNCOND 0
#endif
#if STS_UNCOND && !TAIL_OUT
#error "STS_UNCOND is implemented in the TAIL_OUT loop only"
#endif
// LDG_PREBAR=1: issue the next tile's LDGs before __syncthreads instead of
// after, so the global loads are already in flight while the barrier waits for
// the slowest warp's STS. Registers are only read by the STS, so overwriting
// them before the barrier is safe.
// ---- MEASURED: negative (-14.4 % vs the production arm) --------------------
// LDG before __syncthreads: ptxas merges the predicate into the address chain
// (0 PLOP3, per-lane IMAD address rematerialisation) and moves the LDSM
// batch to the loop top; -14.4 %.
#ifndef LDG_PREBAR
#define LDG_PREBAR 0
#endif
#if LDG_PREBAR && !TAIL_OUT
#error "LDG_PREBAR is implemented in the TAIL_OUT loop only"
#endif
// PIPE_FRAG=1 software-pipelines the fragment gather across the loop back edge
// in the TAIL_OUT aligned loop: after the barrier + LDG block, the NEXT tile's
// fragments are loaded from the just-published buffer, so the loop top is pure
// HMMA and the LDSM sits in the post-BAR window (cuBLAS's loop shape, where
// the fragment loads for the next tile are interleaved with the LDG issue).
// ---- MEASURED: negative (-26 to -28 % vs the production arm) ---------------
// The loop shape is right (LDSM after BAR, cuBLAS-like) but computing the 16
// LDSM addresses from lane/row state after the barrier costs ~50 address
// instructions inside the loop (255 instr, 246 regs) and ptxas puts the
// `@P0 BRA` guard into the middle of the HMMA block; -27.8 % / -26.0 %.
#ifndef PIPE_FRAG
#define PIPE_FRAG 0
#endif
// PTR_ARRAY=1 (TAIL_OUT aligned loop): hold one 64-bit global pointer per LDG
// vector and advance each by the loop-invariant tile stride (IADD3 + IADD3.X,
// cuBLAS's form) instead of chaining `base + i * gstride` through IMAD.WIDE.
// ---- MEASURED: positive +0.8-1.1 %, six runs on an idle GPU ----------------
// 4096^3 on b3 (idle, 0 % load, 73-77 TF/s), interleaved, 15 rds x 15:
//   pa as B: B/A median 0.9903, 0.9878, 0.9923, 0.9893
//   pa as A: B/A median 1.0101, 1.0117, 1.0107, 1.0117
// (two earlier busy-box runs read 0.9970 / 0.9999 -- noise hid it.)
// SASS: loop 210 -> 205 instructions, LEA 11 -> 7, LDG block 190-204 ->
// 182-197, 6 IMAD.WIDE -> IADD3/IADD3.X pairs; 254 regs, 0 spill, 2 CTA/SM.
// Correctness on b3: m_tail_probe_pa (7 M x 9 formats incl. tails),
// bf16_act_probe_pa (6 quantized arms, 130-row tail), s8x8_probe_pa: ALL OK.
// Slightly under the per-round scatter, so confirm with a long A/A before
// flipping the default; kept opt-in until then.
#ifndef PTR_ARRAY
#define PTR_ARRAY 0
#endif
#if PTR_ARRAY && (!TAIL_OUT || PIPE_FRAG)
#error "PTR_ARRAY is the TAIL_OUT aligned loop without PIPE_FRAG"
#endif
#if PIPE_FRAG && !TAIL_OUT
#error "PIPE_FRAG is implemented in the TAIL_OUT aligned loop only"
#endif
// MT_OUTER swaps the mma loop nesting to nt-outer/mt-inner, matching the sm_80
// cuBLAS issue order (one A fragment reused across the inner run, B stepping).
// MEASURED NULL at 0.0 %: the two nestings disassemble to IDENTICAL SASS, so
// ptxas normalises the issue order itself.
#ifndef MT_OUTER
#define MT_OUTER 0
#endif
#if BPAIR && BPAIR4
#error "BPAIR and BPAIR4 are two forms of the same pairing; pick one"
#endif
// RING_UNROLL=1 flattens the K loop by STAGES, so the buffer index inside one
// unrolled step is a COMPILE-TIME constant instead of `n % STAGES`.
//
// This is the one part of cuBLAS's loop shape a 3-stage ring can still copy.
// Its loop contains zero LEA and zero IMAD (verified: 0/0 against this kernel's
// 25/49, both at the steady path), because every shared-memory address is
// `<loop-invariant base> + <uniform stage offset> + <immediate>`. This kernel
// cannot get the uniform part into the addressing mode because its per-fragment
// bases are NOT loop-invariant: `LEA R167, R48, UR5, 0x1` fuses the stage
// offset into the base one fragment at a time, 19 times per iteration.
//
// With the stage index constant, `buf * SA_STAGE * 2` becomes a literal, so the
// base falls out of the loop and only the `&&`-guarded `issue()` remains. It
// also deletes the magic-number `n % 3` (UIMAD.WIDE 0x55555556 / ULEA.HI /
// UIMAD -0x3) that a non-power-of-two ring costs every lap.
//
// Requires STAGES to divide nothing in particular -- the unrolled body is
// emitted once per stage, and the trip count is rounded up with a guard -- but
// it does assume KTP >= STAGES for the simple form; KTP < STAGES falls back to
// the rolled loop.
//
// ---- MEASURED: -5 % (worse) at 4096^3, and the reason is the finding --------
//
// It achieves exactly what it was written to achieve: the unrolled body is
// 168 instructions per lap against the rolled 215, LEA 21 -> 2, IMAD 19 -> 6,
// and the magic-number n % 3 leaves the hot path. The schedule is provably
// equivalent to the rolled one for KTP 1..12 (stage index, next-tile index and
// commit-group count all identical), and it verifies clean on device.
//
// It is still 5 % slower (B/A median 1.048 and 1.055 in two runs; the A/A
// control on the same box reads 0.9988, so the sign is not noise). What collapses
// is the LDSM-to-consumer distance -- the instruction gap from each ldmatrix to
// the first HMMA that reads it:
//
//     arm            loop   p0   p50   mean   measured
//     shipped         215   12   33.0   36.5   baseline
//     POINTER_ADV     210   11   32.5   36.2   -0.2 %
//     RING_UNROLL     168   10   22.5   27.2   -5.0 %   <-- fewest insts, worst
//     cuBLAS          181   33   42.0   48.8   96.4 TF/s
//
// Unrolling put three stages of staging in one basic block and ptxas scheduled
// the extra LDGSTS next to the LDSMs they compete with, so the mma waits on a
// shared read issued 22 instructions ago instead of 33. Registers rose 201 -> 234
// at the same time. cuBLAS's p50 = 42 is built in: 128 HMMA per lap means every
// ldmatrix has twice the arithmetic to hide behind.
//
// This is the third arm to approach cuBLAS's instruction count and lose. See the
// header of the sibling flag below for the summary; do not retry "shorten the
// loop" without measuring the distance.
#ifndef RING_UNROLL
#define RING_UNROLL 0
#endif
// POINTER_ADV=1 advances the global A/B pointers by a constant tile stride each
// iteration instead of rebuilding them from `kt` inside `issue()`.
//
// This is cuBLAS's third address trick: its loop has exactly four IADD3
// (`IADD3 R130, P2, R130, c[0x0][0x178]` / `.X ... c[0x0][0x17c]` per operand)
// and the stride lives in constant memory. This kernel instead recomputes
// `A + bm*K + kt*BK + a_row0*K + a_c8` per call, which is where most of the
// loop's IMAD.WIDE population comes from.
//
// Note LDG_STAGE already carries a hand-rolled version of this (its walk keeps
// the pointer in registers and measured 254 -> 226 instructions, +1.7 %), so
// this flag exists to isolate the effect on the cp.async path, where it has
// never been measured alone.
//
// ---- MEASURED: +0.2 % slower (215 -> 210 instructions) ---------------------
//
// ptxas was already strength-reducing most of the chain, so there was little
// left to hoist. Read this together with LDG_STAGE (same idea, +1.7 % in
// isolation, still 13 % behind) and RING_UNROLL (see above): three arms now say
// address arithmetic is not what this kernel pays for. The cost is elsewhere --
// the LDSM-to-consumer distance.
#ifndef POINTER_ADV
#define POINTER_ADV 0
#endif
// Backoff for the barrier poll: after WS_SPIN_TRIES failed polls, sleep
// WS_SPIN_NS nanoseconds before trying again.
//
// bar.sync and cp.async.wait_group are hardware yields -- the warp stops being
// eligible. The only parity wait sm_89 offers is `test_wait`, which is a POLL,
// and a warp polling in a tight loop stays eligible every cycle. It therefore
// takes issue slots from whatever shares its scheduler, and on Ada that is its
// own CTA's MMA warp (4 schedulers, 2 warps each at 8 warps). See the measured
// table in README / docs before changing these.
#ifndef WS_SPIN_NS
#define WS_SPIN_NS 64
#endif
#ifndef WS_SPIN_TRIES
#define WS_SPIN_TRIES 8
#endif
// WS_BARRIER=1 swaps the handoff from mbarriers to NAMED BARRIERS, so that both
// sides of the split wait in hardware instead of polling.
//
// This exists because of what the mbarrier path measured: WS is 69 % slower than
// the uniform kernel at 4096^3, and the tell is that a long poll backoff makes
// it 4x worse -- the consumer is *always* waiting. Its wait is a software loop
// (`mbarrier.test_wait.parity`, the only parity wait sm_89 has; there is no
// try_wait below sm_90) and a polling warp stays eligible, so it steals issue
// slots from the MMA warps on the same scheduler. The uniform kernel does not
// have that problem: it waits with `cp.async.wait_group`, which is DEPBAR, a
// scoreboard that deschedules the warp for free.
//
// So this mode keeps every wait in hardware:
//   * bytes landing: cp.async.wait_group on the producer (DEPBAR);
//   * handoff: named barriers. Consumers `bar.sync` (BAR.SYNC.DEFER_BLOCKING,
//     descheduled); producers `bar.arrive` -- the asymmetric form that counts an
//     arrival without waiting.
//
// The difference from the earlier asymmetric-barrier attempt in the README is
// where the arrival sits: that one arrived immediately after issue, so it
// published a stage whose bytes were still in flight and had to lose. Here the
// producer's bar.arrive is strictly after the DEPBAR for that stage.
//
// Budget: 16 named barriers per CTA. Barrier 0 stays __syncthreads, full[s] is
// 1+s, empty[s] is 1+STAGES+s, and the epilogue takes 1+2*STAGES, so
// STAGES <= 7.
#ifndef WS_BARRIER
#define WS_BARRIER 0
#endif
#if WS_BARRIER && !WS_PRODUCERS
#error "WS_BARRIER needs WS_PRODUCERS > 0 -- it is the WS handoff's wait form"
#endif
#if WS_BARRIER && (1 + 2 * STAGES) > 15
#error "WS_BARRIER needs 2*STAGES named barriers plus one for the epilogue"
#endif
// Epilogue barrier id: its own, so it cannot collide with the ring's.
#if WS_PRODUCERS > 0 && WS_BARRIER
#define WS_EPI_BAR (1 + 2 * STAGES)
#else
#define WS_EPI_BAR 1
#endif
#define CTAS (WARPS + WS_PRODUCERS)
// Threads that run the staging walk. Identical to WARPS*32 in the uniform
// kernel, so every expression that uses it folds to the shipped one.
#if WS_PRODUCERS > 0
#define STG_THREADS (WS_PRODUCERS * 32)
// First thread id that stages. Consumers sit at 0..WARPS*32-1, so the producer
// walk is indexed from the end of the compute warps.
#define STG_TID0 (WARPS * 32)
#else
#define STG_THREADS (WARPS * 32)
#define STG_TID0 0
#endif
#define MT (WTM / 16)
#define NT (WTN / 8)
#define SA_STAGE (BM * BK)
#define SB_STAGE (BK * BN)
// Byte body: A(8K) + B_raw(4K) + B_fp16(8K) per stage, one-barrier pipeline
// with NA_SLOTS_B = BSTAGES + 1 A slots (see gemm_byte_body). Default
// BSTAGES=2 is 3*8K + 2*4K + 2*8K = 48 KiB, the in-command-buffer cap.
#define NA_SLOTS_B (BSTAGES + 1)
#define BYTE_SMEM_BYTES                                                        \
    (NA_SLOTS_B * SA_STAGE * 2 + BSTAGES * (SB_STAGE + SB_STAGE * 2))
#define SMEM_BYTES ((SA_STAGE + SB_STAGE) * STAGES * 2)
// The WS barriers are STATIC shared, not carved out of the dynamic ring. That
// is not a style choice: the in-command-buffer CUDA-launch route (NVX/NV)
// caps the *dynamic* request at exactly 49152 B, which SMEM_BYTES already is,
// so 2*STAGES*8 = 48 extra bytes of dynamic smem would push the shipped route
// off the extension. Static shared does not count against that cap -- it only
// adds to the device's per-block total (49200 B, well under Ada's 101376) --
// so the launch size stays byte-identical too.
// The epilogue reuses the pipeline smem as a BM x (BN+8) half scratch tile.
//
// EPI_SPLIT=N breaks that tile into N row-bands and passes C through the scratch
// one band at a time, so the scratch need only be (BM/N) rows tall. This is the
// same quarter-tiling cuBLAS does (see .L_x_639 in cbref/cublas_k.nn.sass: 32
// scalar STS x 4 CALL sites, 16 KB per pass, one BAR.SYNC + eight LDS.128 then
// reads the band back). It is what lets a 128x128 tile keep a 32 KB pipeline.
//
// The reason to care here: EPI_SPLIT=4 makes EPI_BYTES 8704, so a TWO-stage ring
// (32768 B) satisfies the static assert below and STAGES=2 becomes reachable.
// EPI_SPLIT=1 is the shipped behaviour and is bit-identical to it (one band of
// BM rows, one barrier pair).
//
// ---- MEASURED: split alone +1.1 %, split + two stages -10.2 % ---------------
//
// Both verifies clean on device (rel 3e-4 vs jit_pair's fp64 reference), 5-7
// interleaved rounds x 15 iters at 4096^3, base = the shipped s3 kernel:
//
//     EPI_SPLIT=4, s3    loop 263   LDSM dist p50 33.0 / p75 50 / max 69   +1.1 %
//     EPI_SPLIT=4, s2    loop 284   LDSM dist p50 31.5 / p75 58 / max 75  -10.2 %
//     shipped,     s3    loop 260   LDSM dist p50 33.0 / p75 50 / max 69  baseline
//
// The split is worth keeping as an option: it is the only epilogue change here
// that has ever measured positive, and it is free at s3 (the distribution is
// identical to the shipped kernel because the epilogue is outside the loop). The
// cause is NOT established -- the smaller per-CTA smem footprint is the guess.
//
// The two-stage half is the negative result: it makes the LDSM-to-consumer tail
// worse (p75 50 -> 58, max 69 -> 75) even though the median falls. A two-stage
// ring gives the scheduler less to interleave, so staging and fragment reads end
// up more tightly coupled, not less. Do not reintroduce STAGES=2 on the theory
// that it enables cuBLAS's loop shape; that theory is measured dead (see
// POINTER_ADV for the +0.2 % half of it).
// Production default: 4 (k8 arm; see the EPI_SPLIT comment above for the
// scratch-size reason and the measurements).
#ifndef EPI_SPLIT
#define EPI_SPLIT 4
#endif
static_assert(EPI_SPLIT >= 1 && BM % EPI_SPLIT == 0,
              "the epilogue band must divide the CTA's M extent");
#define EPI_ROWS (BM / EPI_SPLIT)
#define EPI_BYTES (EPI_ROWS * (BN + 8) * 2)
#if LDG_STAGE
// Two buffers, matching what cuBLAS requests (32768 B static): the load for tile
// n+1 writes buffer (n+1)&1 while every warp is still reading buffer n&1, so a
// single BAR.SYNC per K tile is enough -- the barrier both publishes the tile
// just stored and releases the one just consumed.
//
// The epilogue then reuses this memory as a BM x (BN+8) half scratch, which at
// 128x128 is 34816 B -- slightly larger than the 32768 B buffer pair, so the
// REQUEST is the larger of the two. That still keeps 2 CTA/SM (2 * 34816 =
// 69632 <= 101376), which is the occupancy both the shipped kernel and the
// cuBLAS one run at. Every index inside the kernel is relative to sA, so the
// request being larger than the pipeline needs is harmless.
#define SMEM_REQ_BYTES (EPI_BYTES > SMEM_BYTES ? EPI_BYTES : SMEM_BYTES)
#else
#define SMEM_REQ_BYTES SMEM_BYTES
static_assert(EPI_BYTES <= SMEM_BYTES, "epilogue scratch must fit the pipeline smem");
#endif
static_assert(EPI_BYTES <= BYTE_SMEM_BYTES,
              "epilogue scratch must fit the byte body's smem");

// L2HINT adds the L2 prefetch-size qualifier to every cp.async. cuBLAS's loop
// loads with LDG.E.LTC128B.128.CONSTANT -- its 16-byte global loads carry a
// 128-byte L2 prefetch hint; the shipped cp.async.cg has none (LDGSTS.E.BYPASS.128).
// cp.async.cg accepts the same modifier (`.L2::128B`), which ptxas renders
// LDGSTS.E.BYPASS.LTC128B.128. Default 0 keeps the shipped PTX byte-identical
// (verified: L2HINT=0 cmp-matches the pre-patch base.ptx, and the f16 entry's
// SASS is instruction-identical to HEAD's default build, 1056 instrs).
//
// ---- MEASURED NULL: the hint is free, and worth nothing -------------------
//   L2HINT=128, 4096^3 (B fits L2): 7 rds x 15, B/A median 0.9972 (+0.3 %)
//   L2HINT=256, 4096^3:              7 rds x 15, B/A median 1.0016 (-0.2 %)
//   L2HINT=128, 8192^3 (B > L2):     5 rds x  8, B/A median 0.9998 ( 0.0 %)
// A same-session A/A control (base vs base) reads 0.9973, the same as the
// L2HINT=128 reading, so that arm is a null. So the L2 prefetch hint does
// give cuBLAS's LDGSTS qualifier (LTC128B) but the card does not care. What
// remains distinct is `.CONSTANT` (the read-only path), which cp.async does
// not have in any form; the only way to get it is LDG_STAGE's LDG.E.128.CONSTANT
// and that is 13.3 % slower.
#ifndef L2HINT
#define L2HINT 0
#endif
#if L2HINT == 128
#define CPA_L2 ".L2::128B"
#elif L2HINT == 256
#define CPA_L2 ".L2::256B"
#elif L2HINT == 0
#define CPA_L2 ""
#else
#error "L2HINT must be 0, 128 or 256"
#endif
#if L2HINT != 0
// The optional L2 prefetch-size qualifier has no argument in the CUDA C++
// pipeline intrinsic, so only the non-default L2HINT arms keep the inline
// form. L2HINT stays 0 in production (the hint measured null on Ada).
__device__ __forceinline__ void cpa16(void *s, const void *g) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global" CPA_L2 " [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cpa16_s(unsigned sa, const void *g) {
    asm volatile("cp.async.cg.shared.global" CPA_L2 " [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
#else
// Production path: the CUDA C++ pipeline primitives. __pipeline_memcpy_async
// with a 16-byte size lowers to cp.async.cg.shared.global, the same instruction
// the inline asm emitted (verified: identical PTX and LDGSTS.E.BYPASS.128 SASS).
__device__ __forceinline__ void cpa16(void *s, const void *g) {
    __pipeline_memcpy_async(s, g, (size_t)16);
}
// Same copy, destination already in shared-address space. cpa16 above redoes
// the generic->shared conversion on EVERY call, and the K loop calls it 12 times
// per iteration for addresses that are a fixed base plus compile-time strides.
// The SASS shows the cost: 12 LDGSTS against 172 non-mma/non-ldsm instructions,
// i.e. ~14 integer ops per 16-byte copy, and that per-iteration constant is
// exactly what BK=64 amortises over twice the mma (2.69 -> 2.15 per HMMA).
// Taking `unsigned` mirrors the ldmatrix helpers, which already pass
// `smem_u32(...)` results for the same reason; __cvta_shared_to_generic turns
// it back into the pointer the pipeline intrinsic expects.
__device__ __forceinline__ void cpa16_s(unsigned sa, const void *g) {
    __pipeline_memcpy_async(__cvta_shared_to_generic(sa), g, (size_t)16);
}
#endif
// Tail-block staging for the M-remainder path: rows at or past `rows_left`
// (this tile's valid row count) get zeros into the shared tile instead of a
// cp.async, so the K walk never reads past A's [M][K] end. Used only by the
// LAST M tile, and only when the host padded M up to the 128-row tile; an
// aligned tile keeps the plain cpa16 walk byte-for-byte. A predicate on
// shared memory rather than a branch is required here: cp.async cannot be
// conditional without leaving the async group's chunk count unbalanced for
// the wait, and the mma would otherwise consume garbage rows (harmless if the
// epilogue masked them, but the K sum would still multiply them into the
// accumulator -- zeros keep the arithmetic honest).
__device__ __forceinline__ void cpa16_or_zero(void *s, const void *g,
                                              bool pred) {
    if (pred) {
        cpa16(s, g);
    } else {
        *reinterpret_cast<uint4 *>(s) = make_uint4(0, 0, 0, 0);
    }
}
__device__ __forceinline__ void cpa_commit() { __pipeline_commit(); }
template <int N> __device__ __forceinline__ void cpa_wait() {
    __pipeline_wait_prior((size_t)N);
}
__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
// 16-byte shared store from a shared-address-space byte address (the form the
// STS_BYTE / ADDR_BYTE diagnostic arms compute). Rebuilding the pointer with
// __cvta_shared_to_generic keeps ptxas on st.shared.v4.u32 / STS.128.
__device__ __forceinline__ void sts128(unsigned sa, uint4 v) {
    *reinterpret_cast<uint4 *>(__cvta_shared_to_generic(sa)) = v;
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// Plain x2 (no .trans): the [N][K] B tile is already n-major, so this is the
// fragment mma wants without a transpose (see gemm16_body's TRANSP_B note).
__device__ __forceinline__ void ldsm_x2(unsigned (&r)[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
// The 4-register .trans read. Matrices 0,1 come from the addresses held by
// lanes 0-15 and matrices 2,3 from lanes 16-31, so ONE instruction fetches the
// B fragments for TWO n8 groups: {r0,r1} is the fragment addressed by this lane,
// {r2,r3} the one addressed by the lane 16 above it. Established by
// `ldsm_x4_trans_probe.cu` -- an x4 whose lanes 0-15 and 16-31 address
// DIFFERENT columns still returns own/partner in that order, so the mapping
// does not depend on the swizzle. (Which is why pairing is expressible at all:
// the column order this kernel's XOR swizzle produces is irrelevant.)
//
// Why it matters: NT = WTN/8 = 8, and B moves the same 4 KiB per warp per stage
// as A yet costs 8 x2.trans against A's 4 x4 reads -- twice the LDSM
// instructions for the same bytes. Pairing halves B's count, 8 -> 4.
__device__ __forceinline__ void ldsm_x4_trans(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// MMA_K8=1 emits two m16n8k8 HMMAs per m16n8k16, using the two k8 halves of
// the fragments the existing ldmatrix calls already produce. This gives the
// loop cuBLAS's exact HMMA shape (128 x HMMA.1688.F32 per lap instead of
// 64 x HMMA.16816.F32) with no extra LDSM and no change to the shared tiles.
// The A x4 fragment is {rows0-7/k0-7, rows8-15/k0-7, rows0-7/k8-15,
// rows8-15/k8-15} = (a0,a1) for k0-7 and (a2,a3) for k8-15; the B x2/x4
// fragment is (b0) for k0-7 and (b1) for k8-15. Off by default so the shipped
// PTX is unchanged.
//
// ---- MEASURED: +2.4-3.0 % on the LDG_STAGE+BPAIR arm, -8.3 % elsewhere -----
//
// 4096^3 on b3, interleaved one process, all rel 3.456e-04 (quadrant values
// identical to the k16 arm), both arms 2 CTA/SM:
//   k8 (LDG_STAGE+BPAIR+EPI_SPLIT=4) vs ldgbp4       B/A 0.9760 (+2.4 %, 5 rds)
//                                                     B/A 0.9732 (+2.7 %, 15 rds)
//   k8 vs both (FRAG_DB+BPAIR+EPI_SPLIT=4)            B/A 0.9755 (+2.5 %, 7 rds)
//                                                     B/A 0.9696 (+3.0 %, 15 rds)
//   k8 vs shipped base                                B/A 0.9378 (+6.2 %, 7 rds)
//                                                     B/A 0.9375 (+6.2 %, 15 rds)
//   k8_combo (cp.async, FRAG_DB+BPAIR+EPI_SPLIT=4) vs both  B/A 0.9958 (+0.4 %)
//   k8_base (cp.async shipped shape) vs base          B/A 1.0834 (-8.3 %, 7 rds)
//   k8 + ADDR_BYTE vs k8                              B/A 1.2181 (-21.8 %, 5 rds)
// On the LDG_STAGE arm the non-HMMA instruction mix is IDENTICAL (84
// instructions: LDSM 16, LDG 8, STS 8, BAR 1, ADDR 29, UINT 10, PRED 7, BRA 5);
// only the HMMA shape changes, to cuBLAS's 128 x HMMA.1688.F32 (loop 148 ->
// 212, 244 regs / 0 spill, 2 CTA/SM). In m16n8k8-equivalent units the
// LDSM->HMMA distance p50 goes 43 -> 32.0, exactly cuBLAS's 32.0, though the
// distribution stays bimodal (1..12 head batch, 52..70 tail, vs cuBLAS 30..45).
// On the cp.async ring the same change loses 8.3 % and on FRAG_DB it is
// neutral -- the shape only pays with the LDG_STAGE schedule.
// Production default: on (part of the k8 arm; the quantized byte/nibble
// bodies keep m16n8k16 through mma_f16_k16/mma_bf16_k16 -- see mma_e<E>).
#ifndef MMA_K8
#define MMA_K8 1
#endif
__device__ __forceinline__ void mma_f16_k16(float (&d)[4],
                                           const unsigned (&a)[4],
                                           const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf16_k16(float (&d)[4],
                                            const unsigned (&a)[4],
                                            const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#if MMA_K8
__device__ __forceinline__ void mma_f16_k8(float (&d)[4], unsigned a0,
                                           unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma_bf16_k8(float (&d)[4], unsigned a0,
                                            unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
#endif
__device__ __forceinline__ void mma_f16(float (&d)[4], const unsigned (&a)[4],
                                        const unsigned (&b)[2]) {
#if MMA_K8
    mma_f16_k8(d, a[0], a[1], b[0]);
    mma_f16_k8(d, a[2], a[3], b[1]);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
#if MMA_K8
    mma_bf16_k8(d, a[0], a[1], b[0]);
    mma_bf16_k8(d, a[2], a[3], b[1]);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// Same instruction, B operand taken as two scalars. Needed by BPAIR4, where the
// two halves of an x4.trans result are used by DIFFERENT mma calls: passing
// `b[cur][p][0..1]` as an array would need a 2-element copy per call, whereas
// scalars let ptxas pick the registers the LDSM already wrote.
__device__ __forceinline__ void mma_f16_2(float (&d)[4], const unsigned (&a)[4],
                                          unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16_2(float (&d)[4],
                                           const unsigned (&a)[4], unsigned b0,
                                           unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swz_chunk(int chunk, int row) {
    return (chunk & ~3) | ((chunk ^ row) & 3);
}
// 16-bit dense-body swizzles. A 16-byte chunk occupies 4 banks, so the shared
// bank group of a chunk is (chunk_index mod 8) in the row-major tile.
//  * 64-byte rows (A [BM][BK], and the [N][K] B tile): 4 chunks per row, bank
//    group = 4*(row&1) + c. The 8 addresses an ldmatrix phase supplies must hit
//    8 distinct groups, so the XOR key has to cover the four rows of each
//    parity: (row>>1)&3. Keying on row&3 instead makes two of every eight
//    lanes collide (2-way) on every ldmatrix.
//  * 256-byte rows ([K][N] B tile, BN halves): 16 chunks per row, bank group
//    = c mod 8 (row-independent) -> an 8-chunk XOR keyed by row&7.
// Both keep the 4-chunk/8-chunk group permutation property the staging walk
// relies on (a thread's row stride is a multiple of 4, so the key is constant
// along its walk).
__device__ __forceinline__ int swz_a16(int chunk, int row) {
    return (chunk & ~3) | ((chunk ^ ((row >> 1) & 3)) & 3);
}
__device__ __forceinline__ int swz_b16(int chunk, int row) {
    return (chunk & ~7) | ((chunk ^ (row & 7)) & 7);
}

#if WS_PRODUCERS > 0 && !WS_BARRIER
// ---- warp-specialization handoff (see the WS_PRODUCERS comment above) ----
//
// `test_wait.parity`, not `try_wait.parity`: the non-blocking form is sm_90+
// (ptxas: "Feature 'mbarrier.try_wait.parity' requires .target sm_90 or
// higher") while the blocking poll assembles from sm_80, which is what Ada is.
__device__ __forceinline__ void mbar_init(uint64_t *bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)),
                 "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t *bar, unsigned phase) {
    unsigned done = 0, spins = 0;
    do {
        asm volatile(
            "{.reg .pred p;\n"
            " mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;}\n"
            : "=r"(done)
            : "r"(smem_u32(bar)), "r"(phase));
        // Back off once the wait is clearly going to be long. `__nanosleep` is
        // sm_70+, so it is available here; see WS_SPIN_NS for why a bare poll
        // loop is not good enough on sm_89.
        if (!done && ++spins >= WS_SPIN_TRIES) {
            __nanosleep(WS_SPIN_NS);
            spins = 0;
        }
    } while (!done);
}
__device__ __forceinline__ void mbar_arrive(uint64_t *bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(
        smem_u32(bar)));
}
#endif

#if WS_BARRIER
// Named-barrier handoff. `bar.arrive` counts the calling threads' arrival and
// does NOT block; `bar.sync` blocks until the count is reached. The thread count
// is a compile-time constant here, which is what lets this be one instruction
// with no runtime bookkeeping.
//
// Both sides run the SAME `bar.sync` when they are on it together; in the
// split, producers only ever `bar.arrive` (so they never park waiting for
// consumers) and consumers only ever `bar.sync`.
__device__ __forceinline__ void nbar_arrive(int id, int nthreads) {
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(nthreads));
}
__device__ __forceinline__ void nbar_sync(int id, int nthreads) {
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(nthreads));
}
#endif
#if WS_PRODUCERS > 0 && !WS_BARRIER
// Arrives when all of THIS thread's prior cp.async complete. `.noinc` is
// mandatory: the plain form bumps the pending count first, netting zero, and
// the barrier would never complete.
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t *bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(
        smem_u32(bar)));
}
#endif

// The two 16-bit element types share every address and every fragment, so the
// quantized bodies below are templated on E (activation / dequant destination)
// exactly as gemm16_body is; this is the only place the choice reaches the
// hardware -- the mma mnemonic -- and the pack helper below is the other (the
// dequantized weight is packed as E).
template <typename E>
__device__ __forceinline__ void mma_e(float (&d)[4], const unsigned (&a)[4],
                                      const unsigned (&b)[2]) {
    // Deliberately the k16 form regardless of MMA_K8: the quantized bodies run
    // the cp.async ring, where the k8 split measured 8.3 % slower (MMA_K8's
    // comment). Only the dense 16-bit gemm16_body arms carry the k8 shape.
    if constexpr (std::is_same<E, __half>::value)
        mma_f16_k16(d, a, b);
    else
        mma_bf16_k16(d, a, b);
}
// One fp32 value as the 16 bits of E (round-to-nearest, matching the epilogue's
// __float2half / __float2bfloat16).
template <typename E>
__device__ __forceinline__ unsigned short f2e16(float v) {
    if constexpr (std::is_same<E, __half>::value)
        return __half_as_ushort(__float2half_rn(v));
    else
        return __bfloat16_as_ushort(__float2bfloat16(v));
}

// Land the CTA's C tile through the (now idle) pipeline smem so the global write
// is coalesced. The mma fragment layout hands each lane 2 halfs at column stride
// 8 (4 B every 16 B), so a direct store leaves each warp's 8 rows in 8 separate
// sectors. Scattering into a row-padded smem tile and streaming it back out as
// 16-byte chunks makes each warp write contiguous runs. Measured +5% at 4096^3
// and +10% at shallow K on Ada (RTX 4000 Ada / b3). EPI_STRIDE pads the row by 8
// halfs (16 B) -- without it the scatter's 8 rows all hit one bank.
//
// `Sc` is the optional per-output-column dequant scale (byte / nibble weights):
// folded in here, once per element, exactly where the direct store did it.

// Epilogue barrier. In the uniform kernel this is exactly __syncthreads(); under
// warp specialization the producer warps have already returned, so the epilogue
// barrier must name its participants explicitly (named barrier 1, the compute
// warps' thread count) rather than count threads that are gone.
__device__ __forceinline__ void csync_ws() {
    // WS_EPI_BAR, not 1: under WS_BARRIER the low ids are the ring's (full[s] is
    // 1+s), and colliding with them would make the epilogue release a stage.
    asm volatile("bar.sync %0, %1;\n" ::"n"(WS_EPI_BAR), "n"(WARPS * 32));
}

template <typename OUT>
__device__ __forceinline__ void store_epi(OUT *__restrict__ C, int N, int bm,
                                          int bn, int wm, int wn, __half *smem,
                                          const float (&acc)[MT][NT][4],
                                          const float *Sc, int rows_valid,
                                          bool ws_sync = false) {
    constexpr int ST = BN + 8;
    OUT *sc = reinterpret_cast<OUT *>(smem);   // reuse the pipeline smem
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    // every warp's compute reads of smem finished first
    if (ws_sync)
        csync_ws();
    else
        __syncthreads();

#if EPI_SPLIT == 1
    // Shipped path: the whole BM x (BN+8) band, one barrier pair. Kept as its own
    // arm so EPI_SPLIT=1 stays bit-identical to the pre-split code.
    const int chunks = BN / 8;
    const int total = rows_valid * chunks;
    // Filled below, before the sync; declared here so both arms share the loop.
    (void)0;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int lr = wm * WTM + mt * 16 + gid;
            const int lc = wn * WTN + nt * 8 + tig * 2;
            float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
            float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
            if (Sc) {
                const float s0 = Sc[bn + wn * WTN + nt * 8 + tig * 2];
                const float s1 = Sc[bn + wn * WTN + nt * 8 + tig * 2 + 1];
                v0 *= s0; v1 *= s1; v2 *= s0; v3 *= s1;
            }
            if constexpr (std::is_same<OUT, __half>::value) {
                sc[(size_t)lr * ST + lc] = __float2half(v0);
                sc[(size_t)lr * ST + lc + 1] = __float2half(v1);
                sc[(size_t)(lr + 8) * ST + lc] = __float2half(v2);
                sc[(size_t)(lr + 8) * ST + lc + 1] = __float2half(v3);
            } else {
                sc[(size_t)lr * ST + lc] = __float2bfloat16(v0);
                sc[(size_t)lr * ST + lc + 1] = __float2bfloat16(v1);
                sc[(size_t)(lr + 8) * ST + lc] = __float2bfloat16(v2);
                sc[(size_t)(lr + 8) * ST + lc + 1] = __float2bfloat16(v3);
            }
        }
    if (ws_sync)
        csync_ws();
    else
        __syncthreads();
    for (int ci = threadIdx.x; ci < total; ci += WARPS * 32) {
        const int r = ci / chunks;
        const int c8 = (ci % chunks) * 8;
        __stcs(reinterpret_cast<uint4 *>(C + (size_t)(bm + r) * N + (bn + c8)),
               *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
    }
#else
    // Banded path: one row-band of the CTA tile at a time through the scratch.
    // `mt` is a compile-time unrolled index, so the band test is resolved at
    // compile time and a warp only emits the stores for its own band -- the same
    // constant-folding the unswizzled store relied on.
    constexpr int CHUNKS = BN / 8;
#pragma unroll
    for (int band = 0; band < EPI_SPLIT; band++) {
        // Only the first band needs a barrier before it: bands 1.. must also wait
        // for the store of the previous band to finish reading the scratch.
        if (ws_sync)
            csync_ws();
        else
            __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int lr = wm * WTM + mt * 16 + gid;
                if (lr / EPI_ROWS != band)
                    continue;
                const int lc = wn * WTN + nt * 8 + tig * 2;
                float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
                float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
                if (Sc) {
                    const float s0 = Sc[bn + wn * WTN + nt * 8 + tig * 2];
                    const float s1 = Sc[bn + wn * WTN + nt * 8 + tig * 2 + 1];
                    v0 *= s0; v1 *= s1; v2 *= s0; v3 *= s1;
                }
                const int rr = lr - band * EPI_ROWS;
                if constexpr (std::is_same<OUT, __half>::value) {
                    sc[(size_t)rr * ST + lc] = __float2half(v0);
                    sc[(size_t)rr * ST + lc + 1] = __float2half(v1);
                    sc[(size_t)(rr + 8) * ST + lc] = __float2half(v2);
                    sc[(size_t)(rr + 8) * ST + lc + 1] = __float2half(v3);
                } else {
                    sc[(size_t)rr * ST + lc] = __float2bfloat16(v0);
                    sc[(size_t)rr * ST + lc + 1] = __float2bfloat16(v1);
                    sc[(size_t)(rr + 8) * ST + lc] = __float2bfloat16(v2);
                    sc[(size_t)(rr + 8) * ST + lc + 1] = __float2bfloat16(v3);
                }
            }
        if (ws_sync)
            csync_ws();
        else
            __syncthreads();
        // rows_valid applies to the CTA's M extent, so the band's global row is
        // band*EPI_ROWS + r and it is written only if it is a valid row.
        const int row_lo = band * EPI_ROWS;
        const int row_hi = row_lo + EPI_ROWS;
        const int valid_hi = rows_valid < row_hi ? rows_valid : row_hi;
        const int total = (valid_hi - row_lo) * CHUNKS;
        for (int ci = threadIdx.x; ci < total; ci += WARPS * 32) {
            const int r = ci / CHUNKS;
            const int c8 = (ci % CHUNKS) * 8;
            __stcs(reinterpret_cast<uint4 *>(C + (size_t)(bm + row_lo + r) * N +
                                             (bn + c8)),
                   *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
        }
    }
#endif
}

// SwiGLU gate/up epilogue: the input weight has N_in columns laid out as
// octets g0..g3 u0..u3 (the converter's MatMul swiglu=1 layout); the output
// has N_out = N_in/2 columns. In the mma fragment each lane holds two
// adjacent columns (tig*2, tig*2+1) of an 8-column octet: lanes tig=0,1 are
// the gate half, tig=2,3 the up half. A xor-2 shuffle pairs them, and the
// gate lanes write silu(g)*u for the four output columns of the octet. Writes
// go through the same row-padded smem scratch + coalesced uint4 stream as
// store_epi (smaller: half the output width).
template <typename OUT>
__device__ __forceinline__ void store_epi_swiglu(OUT *__restrict__ C, int Nout,
                                                 int bm, int bn, int wm, int wn,
                                                 __half *smem,
                                                 const float (&acc)[MT][NT][4],
                                                 int rows_valid) {
    constexpr int ST = BN / 2 + 8;
    OUT *sc = reinterpret_cast<OUT *>(smem);
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    __syncthreads();
    auto f2o = [](float v) -> OUT {
        if constexpr (std::is_same<OUT, __half>::value)
            return __float2half(v);
        else
            return __float2bfloat16(v);
    };
    // Match the unfused chain's value: the fc1 MatMul output is bf16 (H3's
    // `--act bf16`), so both g and u are rounded to the activation type before
    // the silu/mul activation reads them -- exactly what matmul_lowbit_tile /
    // matmul_lowbit_coop's round_act do. (The swiglu_pack fallback skips the
    // rounding; the CUDA epilogue follows the unfused graph, not the fallback.)
    auto round_act = [](float v) -> float {
        if constexpr (std::is_same<OUT, __half>::value)
            return __half2float(__float2half_rn(v));
        else
            return __bfloat162float(__float2bfloat16(v));
    };
    // Precise expf (not __expf): the unfused FusedElemwise SILU and the
    // Vulkan swiglu epilogues use exp().
    auto silu = [](float g) { return g / (1.0f + expf(-g)); };
#if EPI_SPLIT == 1
    constexpr int CHUNKS = BN / 16;            // 8 output elements per chunk
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int lr = wm * WTM + mt * 16 + gid;
            // Output column of this lane's first output (gate lanes only).
            const int lc = (wn * WTN + nt * 8) / 2 + tig * 2;
            const float g0 = acc[mt][nt][0], g1 = acc[mt][nt][1];
            const float g2 = acc[mt][nt][2], g3 = acc[mt][nt][3];
            const float u0 = __shfl_xor_sync(0xffffffffu, g0, 2);
            const float u1 = __shfl_xor_sync(0xffffffffu, g1, 2);
            const float u2 = __shfl_xor_sync(0xffffffffu, g2, 2);
            const float u3 = __shfl_xor_sync(0xffffffffu, g3, 2);
            if (tig < 2) {
                sc[(size_t)lr * ST + lc] = f2o(silu(round_act(g0)) * round_act(u0));
                sc[(size_t)lr * ST + lc + 1] = f2o(silu(round_act(g1)) * round_act(u1));
                sc[(size_t)(lr + 8) * ST + lc] = f2o(silu(round_act(g2)) * round_act(u2));
                sc[(size_t)(lr + 8) * ST + lc + 1] = f2o(silu(round_act(g3)) * round_act(u3));
            }
        }
    __syncthreads();
    const int total = rows_valid * CHUNKS;
    for (int ci = threadIdx.x; ci < total; ci += WARPS * 32) {
        const int r = ci / CHUNKS;
        const int c8 = (ci % CHUNKS) * 8;
        __stcs(reinterpret_cast<uint4 *>(C + (size_t)(bm + r) * Nout +
                                         (bn / 2 + c8)),
               *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
    }
#else
    constexpr int CHUNKS = BN / 16;
#pragma unroll
    for (int band = 0; band < EPI_SPLIT; band++) {
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int lr = wm * WTM + mt * 16 + gid;
                if (lr / EPI_ROWS != band)
                    continue;
                const int lc = (wn * WTN + nt * 8) / 2 + tig * 2;
                const float g0 = acc[mt][nt][0], g1 = acc[mt][nt][1];
                const float g2 = acc[mt][nt][2], g3 = acc[mt][nt][3];
                const float u0 = __shfl_xor_sync(0xffffffffu, g0, 2);
                const float u1 = __shfl_xor_sync(0xffffffffu, g1, 2);
                const float u2 = __shfl_xor_sync(0xffffffffu, g2, 2);
                const float u3 = __shfl_xor_sync(0xffffffffu, g3, 2);
                const int rr = lr - band * EPI_ROWS;
                if (tig < 2) {
                    sc[(size_t)rr * ST + lc] = f2o(silu(round_act(g0)) * round_act(u0));
                    sc[(size_t)rr * ST + lc + 1] = f2o(silu(round_act(g1)) * round_act(u1));
                    sc[(size_t)(rr + 8) * ST + lc] = f2o(silu(round_act(g2)) * round_act(u2));
                    sc[(size_t)(rr + 8) * ST + lc + 1] = f2o(silu(round_act(g3)) * round_act(u3));
                }
            }
        __syncthreads();
        const int row_lo = band * EPI_ROWS;
        const int row_hi = row_lo + EPI_ROWS;
        const int valid_hi = rows_valid < row_hi ? rows_valid : row_hi;
        const int total = (valid_hi - row_lo) * CHUNKS;
        for (int ci = threadIdx.x; ci < total; ci += WARPS * 32) {
            const int r = ci / CHUNKS;
            const int c8 = (ci % CHUNKS) * 8;
            __stcs(reinterpret_cast<uint4 *>(C +
                                             (size_t)(bm + row_lo + r) * Nout +
                                             (bn / 2 + c8)),
                   *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
        }
    }
#endif
}

// ---- in-kernel split-K (fused, single launch) -----------------------------
//
// KS > 1 no longer writes fp32 partials for a second reduce launch. Instead
// the splits of one output tile (grid.x * grid.y tiles) are serialized by a
// per-tile uint32 counter at Ws[blockIdx.y * gridDim.x + blockIdx.x]:
//
//   split z (z > 0) spins until its counter equals z, adds its fp32 sum onto
//   the fp16/bf16 tile C that split z-1 stored, stores the sum back through
//   store_epi and bumps the counter to z+1; the LAST split resets it to 0 so a
//   buffer that was zeroed once at allocation stays usable across replays.
//
// Why: cuBLAS's 128x128 split-K SASS does the same (STRONG.GPU load of C, FFMA
// add, counter STG with MEMBAR.GPU -- see cbref/cublas_k.nn.sass). Measured on
// b3 (random operands, interleaved in one process): at 512x4096x4096 the old
// two-launch form cost 1.37x cuBLAS and this form measures 1.05x; at 128 rows
// with ks=3 it is 1.28x against cuBLAS's 256x128. It also removes the old
// form's reliance on vkCmdPipelineBarrier ordering two CUDA launches, which
// the driver does not do (attn_decode_f16's append note).
//
// A split length need not divide K: the first (K/BK) % KS splits take one
// extra K tile, so ks=3 works at K=4096 (128 K tiles -> 43/43/42), matching
// cuBLAS's own z=3 choice there.

__device__ __forceinline__ void splitk_wait(unsigned *cnt, int z, int tid) {
    if (z > 0) {
        if (tid == 0) {
            unsigned v = 0;
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> ref(*cnt);
            while (v != (unsigned)z) v = ref.load(cuda::memory_order_acquire);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void splitk_release(unsigned *cnt, int z, int KS,
                                               int tid) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned nv = (z == KS - 1) ? 0u : (unsigned)(z + 1);
        cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*cnt).store(
            nv, cuda::memory_order_release);
    }
}

// The uneven split cut shared by every body's K loop: `KTP_arg` is the floor
// (K/BK)/KS the host passes, and the first (K/BK)%KS splits take one extra
// tile. For KS == 1 this is exactly the old kt0 = 0, KTP = KTP_arg.
__device__ __forceinline__ void splitk_range(int K_, int bk, int KTP_arg,
                                             int KS_, int &KTP, int &kt0) {
    const int rem = (KS_ > 1) ? ((K_ / bk) % KS_) : 0;
    KTP = KTP_arg + (blockIdx.z < rem ? 1 : 0);
    kt0 = blockIdx.z * KTP_arg + (blockIdx.z < rem ? blockIdx.z : rem);
}

// ---- fp32-plane split-K for the QUANTIZED arms -----------------------------
//
// The dense 16-bit arm may accumulate split partials in fp16 (read C back and
// add), because it matches cuBLAS's own split-K SASS and its inputs/outputs
// share the same 16-bit dynamic range. The quantized arms may NOT: an int8
// weight makes each split's partial sum O(100..1000) with cancellations down
// to O(1), so rounding the partial to fp16 before adding injects 2-10%
// relative error into the small final value (measured on b3: byte s8
// 256x256x512 ks=2 had 148/65536 elements 2-10% off). So for the quantized
// arms Ws holds the per-tile counters first (gridDim.x * gridDim.y words,
// same position as the dense arm) followed by a single fp32 plane [M][N] at
// Ws + gridDim.x * gridDim.y:
//
//   split z waits until its tile counter == z, then adds its fp32 acc into
//   the plane (z=0 initializes it); the LAST split reads the plane back into
//   acc, stores the scaled result to C (the only rounding), and resets the
//   counter to 0. The M-tail is masked by rows_left.
//
// One plane is enough because the splits of a tile are serialized through the
// counter. Every thread owns the same output elements it wrote, so the last
// split reads exactly the bytes the earlier splits stored.
template <int MT_, int NT_, int WTM_ = WTM, int WTN_ = WTN>
__device__ __forceinline__ void splitk_plane_accumulate(
    float *__restrict__ W, int N, int bm, int bn, int wm, int wn, int gid,
    int tig, int rows_left, int z, float (&acc)[MT_][NT_][4]) {
#pragma unroll
    for (int mt = 0; mt < MT_; mt++)
#pragma unroll
        for (int nt = 0; nt < NT_; nt++) {
            const int lr = wm * WTM_ + mt * 16 + gid;
            const int col0 = bn + wn * WTN_ + nt * 8 + tig * 2;
            if (lr < rows_left) {
                float *p = W + (size_t)(bm + lr) * N + col0;
                if (z == 0) {
                    p[0] = acc[mt][nt][0];
                    p[1] = acc[mt][nt][1];
                } else {
                    p[0] += acc[mt][nt][0];
                    p[1] += acc[mt][nt][1];
                }
            }
            if (lr + 8 < rows_left) {
                float *p = W + (size_t)(bm + lr + 8) * N + col0;
                if (z == 0) {
                    p[0] = acc[mt][nt][2];
                    p[1] = acc[mt][nt][3];
                } else {
                    p[0] += acc[mt][nt][2];
                    p[1] += acc[mt][nt][3];
                }
            }
        }
}

// Last split: acc += summed plane, so the caller can then reuse its KS==1
// scaling + store path on the full sum.
template <int MT_, int NT_, int WTM_ = WTM, int WTN_ = WTN>
__device__ __forceinline__ void splitk_plane_read_add(
    const float *__restrict__ W, int N, int bm, int bn, int wm, int wn, int gid,
    int tig, int rows_left, float (&acc)[MT_][NT_][4]) {
#pragma unroll
    for (int mt = 0; mt < MT_; mt++)
#pragma unroll
        for (int nt = 0; nt < NT_; nt++) {
            const int lr = wm * WTM_ + mt * 16 + gid;
            const int col0 = bn + wn * WTN_ + nt * 8 + tig * 2;
            if (lr < rows_left) {
                const float *p = W + (size_t)(bm + lr) * N + col0;
                acc[mt][nt][0] += p[0];
                acc[mt][nt][1] += p[1];
            }
            if (lr + 8 < rows_left) {
                const float *p = W + (size_t)(bm + lr + 8) * N + col0;
                acc[mt][nt][2] += p[0];
                acc[mt][nt][3] += p[1];
            }
        }
}

// Read the previous split's fp16/bf16 tile back and add it into acc. Row
// masking uses `rows_left` so an M-remainder tile is safe here too. Kept
// cold (`if (z == 0)` returns early) so ptxas does not drag this loop's
// register pressure into the K loop -- the fp32-plane prototype that ran the
// read on every thread cost +6 registers on the dense kernel.
template <typename T, int MT_, int NT_>
__device__ __forceinline__ void splitk_read_add(const T *__restrict__ C, int N,
                                                int bm, int bn, int wm, int wn,
                                                int gid, int tig, int rows_left,
                                                int z,
                                                float (&acc)[MT_][NT_][4]) {
    if (z <= 0)
        return;
#pragma unroll
    for (int mt = 0; mt < MT_; mt++)
#pragma unroll
        for (int nt = 0; nt < NT_; nt++) {
            const int lr = wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            if (lr < rows_left) {
                const size_t i = (size_t)(bm + lr) * N + col0;
                if constexpr (std::is_same<T, __half>::value) {
                    acc[mt][nt][0] += __half2float(C[i]);
                    acc[mt][nt][1] += __half2float(C[i + 1]);
                } else {
                    acc[mt][nt][0] += __bfloat162float(C[i]);
                    acc[mt][nt][1] += __bfloat162float(C[i + 1]);
                }
            }
            if (lr + 8 < rows_left) {
                const size_t i = (size_t)(bm + lr + 8) * N + col0;
                if constexpr (std::is_same<T, __half>::value) {
                    acc[mt][nt][2] += __half2float(C[i]);
                    acc[mt][nt][3] += __half2float(C[i + 1]);
                } else {
                    acc[mt][nt][2] += __bfloat162float(C[i]);
                    acc[mt][nt][3] += __bfloat162float(C[i + 1]);
                }
            }
        }
}

// One 128x128 CTA tile, per-warp 64x64, XOR-swizzled smem, cp.async pipeline.
// E and OUT are the operand / output element types (__half or __nv_bfloat16);
// they have the same 2-byte layout, so the geometry below is shared.
// TRANSP_B: B is [N][K] (the checkpoint layout a transB=1 MatMul keeps for
// 16-bit weights) instead of [K][N].
//
// This is NOT a transpose stage. mma.m16n8k16 wants B column-major, and an
// [N][K] source row IS a column of the product, so the shared tile is [BN][BK]
// and the B fragment is one plain ldmatrix.x2 -- the .trans instruction the
// [K][N] path needs goes away. Measured 0/128 bad both ways in a single-warp
// probe (mma.m16n8k16, scalar reference). The cp.async walk is still fully
// coalesced: a 16-byte chunk of an [N][K] row is (n, 8 K-values), exactly what
// the k8 chunking already reads.
template <typename E, typename OUT, bool TRANSP_B>
__device__ __forceinline__ void gemm16_body(
    const E *__restrict__ A, const E *__restrict__ B, float *__restrict__ Ws,
    OUT *__restrict__ C, int M, int N, int K, int KTP_arg, int KS,
    int l2swiz) {
    extern __shared__ __half smem_raw[];
    E *sA = reinterpret_cast<E *>(smem_raw);
    E *sB = sA + SA_STAGE * STAGES;
#if WS_PRODUCERS > 0
    // Static, deliberately: see the MBAR note above SMEM_BYTES. Under the
    // default 0 this declaration does not exist at all, so the shipped PTX is
    // untouched.
    __shared__ uint64_t mbar[2 * STAGES];
    uint64_t *mfull = mbar;
    uint64_t *mempty = mbar + STAGES;
#endif

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
#if WS_PRODUCERS > 0
    // One role test, uniform per warp, taken once. The staging walk below is
    // index arithmetic only (no MMA, no fragments), so a producer warp running
    // it is the same code the uniform kernel runs -- what changes is WHO runs
    // it and that the handoff is a barrier instead of __syncthreads.
    const bool is_producer = warp >= WARPS;
#endif
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    // L2-aware workgroup scheduling (NVIDIA vk_cooperative_matrix_perf's
    // swizzleWorkgroup, adapted to blockIdx/gridDim). Row-major launch is
    // x-fastest, so one wavefront of CTAs spans many N tiles of few M rows:
    // B's column block is read by every M row but evicted before the next one
    // arrives. Remapping so a concurrent band covers a compact
    // gridM x l2swiz rectangle lets a B block stay resident across M rows.
    //
    // The host passes l2swiz = 0 unless B does not fit L2, which is the only
    // case it measured ahead (b3 / RTX 4000 Ada, cp.async GEMM, warm,
    // interleaved, clock flat):
    //     B fits L2 (48MB):  4096^3 61.8 -> 59.6,  8192x2048 62.0 -> 62.1
    //     B does not:        1024x16384 39.1 -> 61.0,  512x32768 36.9 -> 55.6
    // The branch is uniform across the block and the division happens once per
    // CTA, so a device that never enables it pays nothing measurable.
    if (l2swiz > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y;
        if (gN_ > (uint)l2swiz) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = (uint)l2swiz * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * (uint)l2swiz;
            const uint bandW_ = min((uint)l2swiz, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            // Serpentine: odd bands walk M downward so the M tile adjacent to
            // the previous band's tail (still hot in L2) is visited first,
            // giving A one extra reuse across each band boundary.
            bm = ((band_ & 1) ? (gM_ - 1 - tm_) : tm_) * BM;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * BN;
        }
    }
    const int ksplit_rem = (K / BK) % KS;
    const int KTP = KTP_arg + (blockIdx.z < ksplit_rem ? 1 : 0);
    const int kt0 = blockIdx.z * KTP_arg + (blockIdx.z < ksplit_rem ? blockIdx.z : ksplit_rem);   // this block's first K tile
    // M-remainder: grid.y is ceil(M/BM), so the LAST M tile may start fewer
    // than BM valid rows. The aligned case (M % BM == 0) leaves `tail` false
    // and every walk below compiles to exactly the pre-tail code.
    const bool tail = bm + BM > M;
    const int rows_left = tail ? (M - bm) : BM;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    // Hoisted cp.async walk. With STG_THREADS threads the A chunks (BM*BK/8) and
    // B chunks (BK*BN/8) each divide evenly, and a thread's chunk column -- hence
    // its swizzle XOR -- is fixed while its rows advance by a constant stride.
    // Precomputing base/strides turns the issue loop into fixed-base pointer
    // increments, dropping the per-iteration div/mod/mul the naive form did
    // inside the hottest part of the kernel (~66 -> ~74 TF/s at 4096^3).
    //
    // STG_THREADS is WARPS*32 in the uniform kernel and the producer thread
    // count under warp specialization, where the walk is indexed off the
    // producer-local id. Same expressions, different zero point.
    static_assert((BM * BK / 8) % STG_THREADS == 0 && (BM * BK / 8) >= STG_THREADS,
                  "hoisted A walk needs BM*BK/8 to split evenly over the warps");
    static_assert((BK * BN / 8) % STG_THREADS == 0 && (BK * BN / 8) >= STG_THREADS,
                  "hoisted B walk needs BK*BN/8 to split evenly over the warps");
    // The swizzle below is computed ONCE per thread from that thread's first
    // row, which is only sound if a thread's row advance leaves `row & 3`
    // alone -- i.e. if the row stride is a multiple of 4. That is true for the
    // uniform kernel (strides 32 and 8 rows) but NOT for a single producer
    // warp: 32 threads give B a stride of 2 rows, so every other iteration
    // would write with the wrong XOR and the result is silently wrong (rel
    // 0.95, which is how this was found). Assert it rather than document it.
    static_assert(((STG_THREADS / (BK / 8)) % 4) == 0,
                  "producer row stride must be a multiple of 4 for the hoisted "
                  "swizzle; use at least 2 producer warps");
    static_assert(((STG_THREADS / (TRANSP_B ? BK / 8 : BN / 8)) % 4) == 0,
                  "producer B row stride must be a multiple of 4 for the "
                  "hoisted swizzle; use at least 2 producer warps");
    const int stid = tid - STG_TID0;
    const int a_row0 = stid / (BK / 8);
    const int a_chunk = stid % (BK / 8);
    const int a_c8 = a_chunk * 8;
    const int a_sc = swz_a16(a_chunk, a_row0) * 8;
    const int a_sbase = a_row0 * BK + a_sc;
    const int a_sstride = ((STG_THREADS) / (BK / 8)) * BK;
    const size_t a_gstride = (size_t)((STG_THREADS) / (BK / 8)) * K;
    // ---- B staging walk. The two layouts differ only in which index names the
    // shared row: [K][N] -> row is k, chunk is an n-8-group; [N][K] -> row is
    // n, chunk is a k-8-group. Both rows are a whole number of 16-byte chunks
    // (BN/8 and BK/8 = 16 and 4), so the same XOR swizzle applies.
    constexpr int B_CHUNKS_PER_ROW = TRANSP_B ? BK / 8 : BN / 8;
    constexpr int B_ROW_W = TRANSP_B ? BK : BN;
    const int b_row0 = stid / B_CHUNKS_PER_ROW;
    const int b_chunk = stid % B_CHUNKS_PER_ROW;
    const int b_c8 = b_chunk * 8;
    const int b_sc = (TRANSP_B ? swz_a16(b_chunk, b_row0) : swz_b16(b_chunk, b_row0)) * 8;
    const int b_sbase = b_row0 * B_ROW_W + b_sc;
    const int b_sstride = ((STG_THREADS) / B_CHUNKS_PER_ROW) * B_ROW_W;
    // [K][N] walks K rows (stride N in global); [N][K] walks N rows (stride K).
    const size_t b_gstride =
        (size_t)((STG_THREADS) / B_CHUNKS_PER_ROW) *
        (TRANSP_B ? (size_t)K : (size_t)N);
    const int A_ITERS = (BM * BK / 8) / (STG_THREADS);
    const int B_ITERS = (BK * BN / 8) / (STG_THREADS);

#if POINTER_ADV
    // The per-thread part of A's and B's walk, hoisted out of issue(). Only the
    // k-tile term stays inside, and it is a compile-time shift (BK=32) or a
    // constant-multiplier stride, so the per-call address becomes base + a
    // strength-reduced offset instead of a full rebuild.
    const E *const gA_org = A + (size_t)bm * K + (size_t)kt0 * BK +
                            (size_t)a_row0 * K + a_c8;
    const E *const gB_org =
        TRANSP_B
            ? B + (size_t)(bn + b_row0) * K + (size_t)kt0 * BK + b_c8
            : B + (size_t)kt0 * BK * N + bn + (size_t)b_row0 * N + b_c8;
#endif

    auto issue = [&](int n, int buf) {   // n = local K-tile within this split
#if !POINTER_ADV
        const int kt = kt0 + n;
#endif
#if SMEM_ADDR32
        static_assert(sizeof(E) == 2,
                      "the byte-address form below scales the element index by "
                      "2; it is only equivalent for the 16-bit bodies");
        // The destination base in shared-address space, once per call instead of
        // once per copy: buf is a runtime value but SA_STAGE/SB_STAGE are
        // compile-time, so this is one conversion plus a shift, and the 12
        // copies below become base + immediate.
        const unsigned dA0 = smem_u32(sA) + (unsigned)(buf * SA_STAGE) * 2u;
        const unsigned dB0 = smem_u32(sB) + (unsigned)(buf * SB_STAGE) * 2u;
#else
        E *dA = sA + buf * SA_STAGE;
        E *dB = sB + buf * SB_STAGE;
#endif
        const E *gA;
        const E *gB;
#if POINTER_ADV
        // base + n*BK  (A)  and  base + n*BK*N  (B, [K][N]) / base + n*BK (B, [N][K])
        // -- one strength-reduced offset each instead of a rebuilt 64-bit chain.
        gA = gA_org + (size_t)n * BK;
        if constexpr (TRANSP_B)
            gB = gB_org + (size_t)n * BK;
        else
            gB = gB_org + (size_t)n * BK * N;
#else
        gA = A + (size_t)bm * K + (size_t)kt * BK + (size_t)a_row0 * K + a_c8;
        gB = TRANSP_B
                 // B is [N][K]: the shared row is an output column, and the
                 // k-tile walks inside that row.
                 ? B + (size_t)(bn + b_row0) * K + (size_t)kt * BK + b_c8
                 : B + (size_t)(kt * BK) * N + bn + (size_t)b_row0 * N + b_c8;
#endif
        // A's rows past the tile's valid count are the M-remainder. Only the
        // last M tile can have any, so the whole aligned path skips the test
        // (it is uniform: a_row0 + i*stride is the same for every thread's
        // i-th chunk, and the branch is taken once per issue call).
        if (tail) {
            // The M-remainder path keeps the generic-pointer form: cpa16_or_zero
            // needs the predicate, and it is only ever taken by the last M tile.
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16_or_zero(sA + buf * SA_STAGE + a_sbase + i * a_sstride,
                              gA + i * a_gstride,
                              a_row0 + i * (STG_THREADS / (BK / 8)) < rows_left);
        } else {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
#if SMEM_ADDR32
                cpa16_s(dA0 + (unsigned)(a_sbase + i * a_sstride) * 2u,
                        gA + i * a_gstride);
#else
                cpa16(dA + a_sbase + i * a_sstride, gA + i * a_gstride);
#endif
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
#if SMEM_ADDR32
            cpa16_s(dB0 + (unsigned)(b_sbase + i * b_sstride) * 2u,
                    gB + i * b_gstride);
#else
            cpa16(dB + b_sbase + i * b_sstride, gB + i * b_gstride);
#endif
    };

#if LDG_STAGE
    // LDG L2-prefetch hint: cuBLAS's loop loads with
    // LDG.E.LTC128B.128.CONSTANT (128 B L2 prefetch). `ld.global.nc.L2::128B`
    // renders exactly that; the default path is plain `__ldg` (no hint).
#ifndef LDG_L2HINT
#define LDG_L2HINT 0
#endif
    auto ldg128 = [](const void *p) -> uint4 {
#if LDG_L2HINT == 128
        uint4 v;
        asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
        return v;
#else
        return __ldg(reinterpret_cast<const uint4 *>(p));
#endif
    };
    // ---- the LDG+STS staging walk (see the LDG_STAGE comment) --------------
    //
    // Same coordinates as issue(); only the copy is different. A plain 16-byte
    // vector assignment through `__ldg` and a `uint4` store compiles to exactly
    // LDG.E.128.CONSTANT + STS.128, with both addresses formed in the addressing
    // mode -- no cp.async group, no DEPBAR, no commit.
    //
    // The global pointer ADVANCES by BK per K tile instead of being rebuilt from
    // `kt`: that is the difference between cuBLAS's 7 IADD3 per loop and this
    // kernel's 26 IMAD.SHL + 20 IMAD + 14 IMAD.WIDE. Every thread walks the same
    // +BK distance because the k-tile offset is added to the column index, and
    // an advance of BK elements in a row of stride K is the same for all of them.
    //
    // `__ldg` is what produces the .CONSTANT qualifier cuBLAS has; the operand is
    // already `__restrict__ const` so it should come out either way, but naming
    // it pins the intent.
    const E *gAp =
        A + (size_t)bm * K + (size_t)kt0 * BK + (size_t)a_row0 * K + a_c8;
    const E *gBp =
        TRANSP_B ? B + (size_t)(bn + b_row0) * K + (size_t)kt0 * BK + b_c8
                 : B + (size_t)(kt0 * BK) * N + bn + (size_t)b_row0 * N + b_c8;
    // A thread's two copies land in the same row pair and the same swizzled
    // column chunk every tile, so `gA`/`gB` advance by exactly one k-tile. The
    // pointers are MUTATED by ldg_regs rather than recomputed from `n`: a
    // 64-bit `gAp + n*gA_step` costs IMAD.WIDE + LEA.HI.X per call, while an
    // advance is IADD3 + IADD3.X -- which is all cuBLAS spends on its two global
    // pointers in the whole loop.
    const size_t gA_step = (size_t)BK;
    const size_t gB_step = TRANSP_B ? (size_t)BK : (size_t)BK * N;
    // ---- register-buffered double staging, the shape cuBLAS's loop has ------
    //
    // cuBLAS's loop body is: 128 HMMA / 8 LDSM, then a block of STS.128, then
    // BAR.SYNC.DEFER_BLOCKING, then a block of LDG.E.128.CONSTANT. Reading that
    // order literally gives the whole scheme: the global->shared move is split at
    // the barrier, with REGISTERS holding the tile that is mid-flight.
    //
    //   tile n   : compute it out of buffer n&1
    //   tile n+1 : STS it into buffer (n+1)&1  -- its LDGs ran last iteration
    //   BAR.SYNC : publishes n+1 and retires n in the same instruction
    //   tile n+2 : LDG into registers          -- lands during n+1's compute
    //
    // So there is exactly one barrier per K tile (the async path needs a wait
    // plus a barrier), no cp.async bookkeeping, and the load latency is hidden
    // across a whole compute phase by the register file instead of by a stage
    // ring. The cost is (A_ITERS + B_ITERS) uint4 = 8 vectors = 32 registers per
    // thread, which is why cuBLAS sits at 234 and not at our 201.
    //
    // gAp/gBp are mutable: ldg_regs advances them, so the 64-bit step is two
    // integer adds per tile instead of a fresh IMAD.WIDE + LEA.HI.X.
    const E *gAc = gAp;
    const E *gBc = gBp;
    uint4 rA[A_ITERS], rB[B_ITERS];
#if STS_BYTE
    // Mutated by sts_regs: the 16-byte STS destination base for the current
    // stage, toggled with one XOR per buffer after each call.
    static_assert(((SA_STAGE * 2) & (SA_STAGE * 2 - 1)) == 0 &&
                      ((SB_STAGE * 2) & (SB_STAGE * 2 - 1)) == 0,
                  "STS_BYTE toggles the stage with XOR; stage bytes must be a power of two");
    unsigned stA = smem_u32(sA) + (unsigned)a_sbase * 2u;
    unsigned stB = smem_u32(sB) + (unsigned)b_sbase * 2u;
#endif
    auto ldg_regs = [&]() {
        const E *gA = gAc;
        const E *gB = gBc;
        if (tail) {
            const int rowstep = STG_THREADS / (BK / 8);
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                rA[i] = (a_row0 + i * rowstep < rows_left)
                            ? ldg128(reinterpret_cast<const uint4 *>(gA + i * a_gstride))
                            : make_uint4(0, 0, 0, 0);
        } else {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                rA[i] = ldg128(reinterpret_cast<const uint4 *>(gA + i * a_gstride));
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            rB[i] = ldg128(reinterpret_cast<const uint4 *>(gB + i * b_gstride));
        gAc += gA_step;
        gBc += gB_step;
    };
    auto sts_regs = [&](int n) {
        // `(n & 1) * SA_STAGE` rather than a two-entry pointer array: indexing a
        // local array with a runtime value is what put these stores through
        // generic addressing (ST.E.128 + LDL) instead of STS.128.
#if STS_BYTE
        // Hoisted byte base, XOR-toggle the stage (see the STS_BYTE comment).
        // `n` is sequential across calls (0,1,0,1,...), so the toggle matches it.
        (void)n;
#pragma unroll
        for (int i = 0; i < A_ITERS; i++) {
            const unsigned a = stA + (unsigned)(i * a_sstride) * 2u;
            sts128(a, rA[i]);
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; i++) {
            const unsigned a = stB + (unsigned)(i * b_sstride) * 2u;
            sts128(a, rB[i]);
        }
        stA ^= (unsigned)(SA_STAGE * 2u);
        stB ^= (unsigned)(SB_STAGE * 2u);
#elif ADDR_BYTE
        // Byte-address form: the per-thread base (shared base + swizzled chunk)
        // is loop-invariant, so only the uniform stage offset is added here and
        // ptxas folds it into the STS addressing mode -- the same trick as the
        // ldmatrix addresses (see the ADDR_BYTE comment above).
        const unsigned sA0 = smem_u32(sA) + (unsigned)a_sbase * 2u;
        const unsigned sB0 = smem_u32(sB) + (unsigned)b_sbase * 2u;
        const unsigned oAb = (unsigned)((n & 1) * SA_STAGE) * 2u;
        const unsigned oBb = (unsigned)((n & 1) * SB_STAGE) * 2u;
#pragma unroll
        for (int i = 0; i < A_ITERS; i++) {
            const unsigned a = sA0 + oAb + (unsigned)(i * a_sstride) * 2u;
            sts128(a, rA[i]);
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; i++) {
            const unsigned a = sB0 + oBb + (unsigned)(i * b_sstride) * 2u;
            sts128(a, rB[i]);
        }
#else
        E *dA = sA + (n & 1) * SA_STAGE;
        E *dB = sB + (n & 1) * SB_STAGE;
#pragma unroll
        for (int i = 0; i < A_ITERS; i++)
            *reinterpret_cast<uint4 *>(dA + a_sbase + i * a_sstride) = rA[i];
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            *reinterpret_cast<uint4 *>(dB + b_sbase + i * b_sstride) = rB[i];
#endif
    };
#endif

#if WS_PRODUCERS > 0 && WS_BARRIER
    // ---- named-barrier handoff: every wait in hardware ---------------------
    //
    // Motivation is WS_BARRIER's comment: the mbarrier path's consumer wait is a
    // software poll and measured as most of the 69 % loss. Here both waits are
    // barrier instructions, which the warp scheduler deschedules
    // (BAR.SYNC.DEFER_BLOCKING) at no issue cost:
    //   full[s]  : producers bar.arrive after the bytes LAND; consumers bar.sync.
    //   empty[s] : consumers bar.arrive after their last ldmatrix of the stage;
    //              producers bar.sync before overwriting the slot.
    // The landing wait stays cp.async.wait_group (DEPBAR). That is the piece the
    // old asymmetric-barrier attempt in the README was missing: publishing right
    // after issue releases a stage whose bytes are still in flight.
    //
    // COUNT ARITHMETIC. bar.sync also performs an arrival, so a barrier that one
    // side only syncs on still counts that side. Hence both barriers are sized
    // for the whole CTA: full[s] = producer arrives + consumer syncs = ALL, and
    // empty[s] = consumer arrives + producer syncs = ALL. Named barriers reset
    // on trip, so each lap uses one trip.
    //
    // WHY THE PRODUCER'S FIRST STAGES-1 SLOTS SKIP THE empty WAIT: nothing has
    // read those slots yet, so waiting would be waiting for a release that can
    // never come (the consumer cannot reach lap s until the producer publishes
    // stage s). This is the same start-state guard as the mbarrier path's
    // `n >= STAGES`, just stated in terms of the slot being reused.
    constexpr int ALL = WARPS * 32 + STG_THREADS;
    if (is_producer) {
#pragma unroll
        for (int sp = 0; sp < STAGES - 1; sp++) {
            if (sp < KTP) issue(sp, sp);
            cpa_commit();
        }
        for (int n = 0; n < KTP; n++) {
            const int pb = n % STAGES;
#ifdef WS_BARRIER_WAIT_ALL
            cpa_wait<0>();                // DIAGNOSTIC: wait for every copy
#else
            cpa_wait<STAGES - 2>();       // stage n's bytes have landed
#endif
            nbar_arrive(1 + pb, ALL);     // publish it
            const int nx = n + STAGES - 1;
            if (nx < KTP) {
                // Only a slot that has been written before needs a release.
                if (nx >= STAGES) nbar_sync(1 + STAGES + nx % STAGES, ALL);
                issue(nx, nx % STAGES);
            }
            // Commit EVERY lap, empty group and all. The wait above allows
            // STAGES-2 groups to still be in flight, and on the last laps one of
            // those is the stage being published; the trailing empty group is
            // what absorbs that slack. Committing only inside the `if` leaves the
            // final stage unpublished-but-released -- correct at KTP<=64, rel
            // 4e-2 at KTP=128 (4096^3), which is how this was found.
            cpa_commit();
        }
        return;
    }
#elif WS_PRODUCERS > 0
    // ---- warp-specialized handoff -----------------------------------------
    // Barrier counts: mfull[s] gets ONE arrival per producer THREAD (each
    // cp.async.mbarrier.arrive covers all of that thread's chunks -- hence
    // .noinc), mempty[s] one per compute WARP (lane 0 arrives after the warp's
    // last ldmatrix of the stage).
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; s++) {
            mbar_init(&mfull[s], STG_THREADS);
            mbar_init(&mempty[s], WARPS);
        }
    }
    __syncthreads();
    if (is_producer) {
        // Phase starts at 1 and only the n >= STAGES path waits: the barriers
        // are pending from mbarrier.init and nothing has released them yet, so
        // an unconditional wait deadlocks before the ring ever fills. This is
        // CUTLASS's make_producer_start_state(). No prologue either -- the
        // producer's loop issues stage n at lap n, and consumers are parked on
        // mfull[n] until it lands, so there is nothing to pre-issue.
        // Parity is COMPUTED, not kept in a phase[] array. An array indexed by
        // a runtime stage index lands in local memory (ptxas: 24 B stack frame,
        // and `ld.local`/`st.local` in the PTX), which puts an L1 round trip
        // inside every stage of the hot loop. `test_wait.parity(bar, p)` asks
        // whether phase p has COMPLETED, and stage s completes for the k-th
        // time before lap s + k*STAGES; so lap n both waits on and expects
        // completion number n/STAGES + 1.
        for (int n = 0; n < KTP; n++) {
            const int pb = n % STAGES;
            if (n >= STAGES) mbar_wait(&mempty[pb], (n / STAGES - 1) & 1);
            issue(n, pb);
            cp_async_mbar_arrive(&mfull[pb]);
        }
        return;
    }
#elif !LDG_STAGE
    // LDG_STAGE has no cp.async prologue (and must not: an issue() here leaves
    // 8 LDGSTS + a LDGDEPBAR group nothing ever waits on).
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < KTP) issue(s, s);
        cpa_commit();
    }
#endif
    const int a3 = (lane & 15) & 7;
    unsigned rowA[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        rowA[mt] = (unsigned)(wm * WTM + mt * 16 + (lane & 15)) * BK;
    const unsigned colAbase = (unsigned)(lane >> 4);
    const int b3 = (lane & 15) & 7;
#if BPAIR4
    // Half-sized table: entry p is the OWN chunk (nt = p) for lanes 0-15 and the
    // PARTNER chunk (nt = p + NB) for lanes 16-31. Both are compile-time
    // expressions of p -- the high lanes just carry one extra constant -- so the
    // loop below has no select and this costs nothing beyond the offset.
    //
    // Only the [K][N] B layout is paired: the [N][K] sibling already reads with a
    // single x2 and has no second n8 group in one row to pair with, so for
    // TRANSP_B the flag folds away instead of failing the build.
    constexpr int NB = NT / 2;
    static_assert(TRANSP_B || NB % 4 == 0,
                  "BPAIR4 needs NT/2 to be a multiple of 4: the XOR swizzle is a "
                  "permutation within each 4-chunk group, so only a shift by a "
                  "multiple of 4 commutes with it (swz(c+k,r) == swz(c,r)+k).");
    static_assert(TRANSP_B || BN / 8 >= 2 * NB,
                  "own and partner B chunks must both fit inside one shared row");
    const int lanehi = (lane >> 4) & 1;
    unsigned colB[TRANSP_B ? NT : NB];
#pragma unroll
    for (int p = 0; p < (TRANSP_B ? NT : NB); p++) {
        const int chunk = wn * (WTN / 8) + p;
        colB[p] = (unsigned)swz_b16(chunk, b3) * 8 +
                  (unsigned)(TRANSP_B ? 0 : lanehi * NB * 8);
    }
#else
    unsigned colB[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        int chunk = wn * (WTN / 8) + nt;
        colB[nt] = (unsigned)swz_b16(chunk, b3) * 8;
    }
#endif
    const unsigned rowB0 = (unsigned)(lane & 15) * BN;
#if ADDR_BYTE
    // Byte addresses of every fragment this thread reads, with the shared base
    // and the swizzle already folded in. Only the uniform stage offset remains
    // for the loop; because the per-lane part is now in bytes, ptxas folds the
    // uniform offset into the LDSM addressing mode (`[R+UR+imm]`) instead of a
    // per-fragment LEA each lap (see the ADDR_BYTE comment above).
    static_assert(BK / 16 == 2, "ADDR_BYTE assumes the shipped BK=32 (two k16)");
    unsigned aByte[2][MT];
#pragma unroll
    for (int k16 = 0; k16 < 2; k16++)
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const unsigned sc = swz_a16((int)colAbase + 2 * k16, a3) * 8;
            aByte[k16][mt] = smem_u32(sA) + rowA[mt] * 2 + sc * 2;
        }
#endif

    // B fragment address. [K][N]: the shared row is k, so a lane names a k row
    // and the .trans read turns it into the n-major fragment mma wants.
    // [N][K]: the shared row IS the output column, so the plain (non-trans)
    // x2 read already yields that fragment -- lanes 0-7 -> output columns
    // 0-7 at K half 0, lanes 8-15 -> the same columns at K half 8. That is the
    // 0/128 case in the single-warp probe, and it is why this layout drops an
    // instruction instead of adding a transpose.
    auto b_addr = [&](int nt, int k16) -> unsigned {
        if constexpr (TRANSP_B) {
            // Shared tile is [BN][BK]: row n, BK/8 = 4 half-chunks of 8 K
            // values, so the chunk index spans 0..3 and the swizzle is over
            // those. (The [K][N] tile is [BK][BN], BN/8 = 16 chunks per row --
            // same total bytes, different chunk count, which is exactly why
            // the two need separate chunk arithmetic.)
            const int n_row = wn * WTN + nt * 8 + (lane & 7);
            const int chunk = k16 * 2 + ((lane >> 3) & 1);
            return (unsigned)(n_row * BK + swz_a16(chunk, n_row) * 8);
        } else {
            return rowB0 + (unsigned)k16 * 16 * BN + colB[nt];
        }
    };
#if ADDR_BYTE
    // Same byte-address hoist for B: the BPAIR `lanehi` select and the swizzle
    // are loop-invariant, so fold them into a table once and add only oB.
    unsigned bByte[2][NT / 2];
    {
        const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
        for (int k16 = 0; k16 < 2; k16++)
#pragma unroll
            for (int p = 0; p < NT / 2; p++) {
                const unsigned a0 = b_addr(2 * p, k16) * 2;
                const unsigned a1 = b_addr(2 * p + 1, k16) * 2;
                bByte[k16][p] =
                    smem_u32(sB) + (BPAIR ? (lanehi ? a1 : a0) : a0);
            }
    }
#endif
#if TRANSPB4
    // The [N][K] tile addressed the cuBLAS way: one per-lane base plus the nt
    // step as an immediate.
    //
    // On this layout a lane's fragment comes from ONE row (n = wn*WTN+nt*8 + lane&7)
    // and the nt step is 8 rows, i.e. a compile-time 8*BK halfwords. So instead
    // of b_addr() re-deriving `n_row` from a runtime nt -- which is the ALU chain
    // the [K][N] layout pays (LOP3 XOR -> IMAD *8 -> LEA) -- the base carries
    // the lane's row once and nt rides the addressing mode, exactly as cuBLAS's
    // `[R212+UR21+0x800] [.. +0x1000] [.. +0x1800] [.. +0x2000]` does.
    //
    // The swizzle is row-dependent (swz_chunk(chunk, n_row)), and n_row advances
    // by 8 per nt, so the XOR byte-8 chunk index changes with nt and CANNOT be
    // folded into the immediate. What can be, and is, is everything else: the
    // row offset. That still removes the multiply from the inner loop.
    constexpr int BKCH = BK / 8;   // 8-half chunks per shared row
    static_assert(BKCH == 4, "this fold assumes 4 half-chunks per [N][K] row");
    // Per nt the lane's row is base + nt*8; the swizzle then permutes the 4
    // chunks inside that row, which is a lookup we can still compute once.
#endif

#if FRAG_DB
    // ---- one tile of fragments, in registers, across the barrier -----------
    //
    // compute() reads every fragment and mma's it in the same call, so the last
    // LDSM of a tile sits 5-40 instructions from its consumer (measured on the
    // shipped SASS: p0=23, p50=45 against cuBLAS's p0=35, p50=64). FRAG_DB
    // separates the halves: lap n mma's out of fragments ALREADY in registers
    // while issuing the LDSM for tile n+1, so the distance becomes a whole
    // tile's worth of MMA.
    //
    // This is the register-budget experiment: 128 accumulators + 2 x 64 fragment
    // registers = 256, the per-thread cap for a 2 CTA/SM launch. Whether it fits
    // is a ptxas question, so the arm has to be built and read.
    unsigned fa[2][MT][4], fb[2][NT][2];
    auto load_frag = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
        const unsigned au = smem_u32(sA) + oA;
        const unsigned bu = smem_u32(sB) + oB;
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const unsigned sc = swz_a16((int)colAbase + 2 * k16, a3) * 8;
                ldsm_x4(fa[k16][mt], au + rowA[mt] * 2 + sc * 2);
            }
            if constexpr (!TRANSP_B && BPAIR) {
                // Mirror of compute()'s BPAIR read: one x4.trans per nt pair,
                // with lanes 0-15 addressing 2p and lanes 16-31 addressing 2p+1.
                // The four results land contiguously over fb[k16][2p] and
                // fb[k16][2p+1] (which are adjacent in the [NT][2] array), so
                // mma_frag below consumes them with the plain mma call.
                const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
                for (int p = 0; p < NT / 2; p++) {
                    const unsigned a0 = bu + b_addr(2 * p, k16) * 2;
                    const unsigned a1 = bu + b_addr(2 * p + 1, k16) * 2;
                    ldsm_x4_trans(
                        *reinterpret_cast<unsigned (*)[4]>(fb[k16][2 * p]),
                        lanehi ? a1 : a0);
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const unsigned ad = bu + b_addr(nt, k16) * 2;
                    if constexpr (TRANSP_B)
                        ldsm_x2(fb[k16][nt], ad);
                    else
                        ldsm_x2_trans(fb[k16][nt], ad);
                }
            }
        }
    };
    auto mma_frag = [&]() {
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], fa[k16][mt], fb[k16][nt]);
                    else
                        mma_bf16(acc[mt][nt], fa[k16][mt], fb[k16][nt]);
                }
    };
#endif

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
#if PREFETCH_BOTH
        // Read BOTH k16 fragments before issuing any mma, instead of the
        // double-buffered "load k16+1 while computing k16".
        //
        // Why: at 1 CTA/SM this kernel measures 65.7 TF/s while the same loop
        // with the smem reads deleted measures 102.8, and neither halving the
        // instruction count (-DBPAIR4: 20 % fewer, +0.7 %) nor deepening the
        // ring (s4/s5: no change) moves it. That rules out issue bandwidth and
        // global prefetch depth and leaves DEPENDENCE DISTANCE: with BK=32 there
        // are only two k16 steps, so a fragment is used one step after it is
        // read. BK=64 (four steps) is worth +8.9 % at equal occupancy, which
        // confirms the mechanism -- but BK=64 needs 32 KiB per stage and cannot
        // reach 2 CTA/SM. Prefetching both k16 up front buys the same distance
        // at the shipped BK, for one more fragment set in registers.
        static_assert(BK / 16 == 2,
                      "PREFETCH_BOTH is written for the shipped BK=32 (two k16)");
        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int kp = 0; kp < 2; kp++) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                unsigned sc = swz_a16((int)colAbase + 2 * kp, a3) * 8;
                ldsm_x4(a[kp][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
            }
            if constexpr (!TRANSP_B && BPAIR) {
                const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
                for (int p = 0; p < NT / 2; p++) {
                    const unsigned a0 = oB + b_addr(2 * p, kp) * 2;
                    const unsigned a1 = oB + b_addr(2 * p + 1, kp) * 2;
                    ldsm_x4_trans(
                        *reinterpret_cast<unsigned (*)[4]>(b[kp][2 * p]),
                        smem_u32(sB) + (lanehi ? a1 : a0));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const unsigned ad = oB + b_addr(nt, kp) * 2;
                    if constexpr (TRANSP_B)
                        ldsm_x2(b[kp][nt], smem_u32(sB) + ad);
                    else
                        ldsm_x2_trans(b[kp][nt], smem_u32(sB) + ad);
                }
            }
        }
#pragma unroll
        for (int kp = 0; kp < 2; kp++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], a[kp][mt], b[kp][nt]);
                    else
                        mma_bf16(acc[mt][nt], a[kp][mt], b[kp][nt]);
                }
#else
        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
#if ADDR_BYTE
            ldsm_x4(a[0][mt], aByte[0][mt] + oA);
#else
            unsigned sc = swz_a16((int)colAbase + 0, a3) * 8;
            ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
#endif
        }
        if constexpr (!TRANSP_B && BPAIR) {
            // One x4.trans per nt PAIR: lanes 16-31 must address nt = 2p+1 while
            // lanes 0-15 address nt = 2p. b_addr() keys its row and swizzle off
            // `lane & 15`, so only the nt index changes between the halves --
            // which is exactly the own/partner mapping ldsm_x4_trans promises.
            // `lanehi` must not INDEX colB: a runtime index forces the array
            // into local memory (it showed up as STACK:32 and a 3.7% loss).
            // Both candidate addresses are compile-time; only the select is not.
            const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
            for (int p = 0; p < NT / 2; p++) {
#if ADDR_BYTE
                ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(b[0][2 * p]),
                              bByte[0][p] + oB);
#else
                const unsigned a0 = oB + b_addr(2 * p, 0) * 2;
                const unsigned a1 = oB + b_addr(2 * p + 1, 0) * 2;
                ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(b[0][2 * p]),
                              smem_u32(sB) + (lanehi ? a1 : a0));
#endif
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const unsigned ad = oB + b_addr(nt, 0) * 2;
                if constexpr (TRANSP_B)
                    ldsm_x2(b[0][nt], smem_u32(sB) + ad);
                else
                    ldsm_x2_trans(b[0][nt], smem_u32(sB) + ad);
            }
        }
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
#if ADDR_BYTE
                    ldsm_x4(a[nxt][mt], aByte[k1][mt] + oA);
#else
                    unsigned sc = swz_a16((int)colAbase + 2 * k1, a3) * 8;
                    ldsm_x4(a[nxt][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
#endif
                }
                if constexpr (!TRANSP_B && BPAIR) {
                    const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
                    for (int p = 0; p < NT / 2; p++) {
#if ADDR_BYTE
                        ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(b[nxt][2 * p]),
                                      bByte[k1][p] + oB);
#else
                        const unsigned a0 = oB + b_addr(2 * p, k1) * 2;
                        const unsigned a1 = oB + b_addr(2 * p + 1, k1) * 2;
                        ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(b[nxt][2 * p]),
                                      smem_u32(sB) + (lanehi ? a1 : a0));
#endif
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) {
                        const unsigned ad = oB + b_addr(nt, k1) * 2;
                        if constexpr (TRANSP_B)
                            ldsm_x2(b[nxt][nt], smem_u32(sB) + ad);
                        else
                            ldsm_x2_trans(b[nxt][nt], smem_u32(sB) + ad);
                    }
                }
            }
#pragma unroll
#if MT_OUTER
            // nt outer, mt inner -- the opposite nesting, which is what the
            // sm_80 cuBLAS SASS issues: one A fragment held across the inner
            // run (`A=R164.reuse` x8) while B steps (R168..R182). Mathematically
            // identical; only the register-bank pattern changes, and on some
            // tiles that is worth several percent.
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                    else
                        mma_bf16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                }
#else
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                    else
                        mma_bf16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                }
#endif
        }
#endif
    };

#if WS_PRODUCERS > 0 && WS_BARRIER
    // Same counts as the producer: full[s] trips on producer arrivals + these
    // syncs; empty[s] trips on these arrivals + the producer's syncs. Waiting for
    // a stage, computing it, then releasing it -- no poll, no spin.
    for (int n = 0; n < KTP; n++) {
        const int cb = n % STAGES;
        nbar_sync(1 + cb, ALL);
        compute(cb);
        nbar_arrive(1 + STAGES + cb, ALL);
    }
#elif WS_PRODUCERS > 0
    for (int n = 0; n < KTP; n++) {
        const int cb = n % STAGES;
        // Computed parity; see the producer loop.
        mbar_wait(&mfull[cb], (n / STAGES) & 1);
        compute(cb);
        // Release the slot only after this warp's last ldmatrix of it. One
        // arrival per warp, which is the count mempty was initialized with.
        if (lane == 0) mbar_arrive(&mempty[cb]);
    }
#elif LDG_STAGE
    // See the ldg_regs / sts_regs comment above the lambdas for the shape. The
    // loop runs one barrier per K tile, and BAR.SYNC.DEFER_BLOCKING retires the
    // consumed buffer and publishes the freshly stored one at once.
#if ROTATE
    // Rotated form: the two k16 halves of an iteration are separated by the
    // staging (sts -> BAR -> ldg -> next tile's k16=0 fragment load), so HMMA
    // ends up on both sides of the BAR and every read of buffer n&1 completes
    // before that BAR. The buffer lifetime is unchanged: lap n reads buffer
    // n&1 (k16=1 LDSM at the top, k16=0 loaded post-BAR of lap n-1), writes
    // buffer (n+1)&1, and the BAR before lap n+1's STS publishes (n+1)&1 and
    // retires n&1. One barrier per K tile.
    unsigned fa[2][MT][4], fb[2][NT][2];
    auto load_k = [&](int k16, int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
#if ADDR_BYTE
            ldsm_x4(fa[k16][mt], aByte[k16][mt] + oA);
#else
            const unsigned sc = swz_a16((int)colAbase + 2 * k16, a3) * 8;
            ldsm_x4(fa[k16][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
#endif
        }
        if constexpr (!TRANSP_B && BPAIR) {
            const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
            for (int p = 0; p < NT / 2; p++) {
#if ADDR_BYTE
                ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(fb[k16][2 * p]),
                              bByte[k16][p] + oB);
#else
                const unsigned a0 = oB + b_addr(2 * p, k16) * 2;
                const unsigned a1 = oB + b_addr(2 * p + 1, k16) * 2;
                ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(fb[k16][2 * p]),
                              smem_u32(sB) + (lanehi ? a1 : a0));
#endif
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const unsigned ad = oB + b_addr(nt, k16) * 2;
                if constexpr (TRANSP_B)
                    ldsm_x2(fb[k16][nt], smem_u32(sB) + ad);
                else
                    ldsm_x2_trans(fb[k16][nt], smem_u32(sB) + ad);
            }
        }
    };
    auto mma_k = [&](int k16) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                if constexpr (std::is_same<E, __half>::value)
                    mma_f16(acc[mt][nt], fa[k16][mt], fb[k16][nt]);
                else
                    mma_bf16(acc[mt][nt], fa[k16][mt], fb[k16][nt]);
            }
    };
    if (KTP > 0) {
        ldg_regs();
        sts_regs(0);
    }
    if (KTP > 1) ldg_regs();
    __syncthreads();
    if (KTP > 0) load_k(0, 0);
    // Main loop: tiles 0 .. KTP-3, fully unconditional (sts n+1, BAR, ldg n+2
    // and the next tile's k16=0 load). Peeling the last two tiles removes both
    // `n+1 < KTP` / `n+2 < KTP` guards from the loop body, which is also what
    // lets ptxas keep the ldmatrix addresses hoisted across the lap (the
    // guarded form rematerialises the whole SR_TID.X chain after the BAR).
    for (int n = 0; n + 2 < KTP; n++) {
        load_k(1, n & 1);
        mma_k(0);
        sts_regs(n + 1);
        __syncthreads();
        ldg_regs();
        load_k(0, (n + 1) & 1);
        mma_k(1);
    }
    // Penultimate tile: publish the last tile, but nothing left to load.
    if (KTP >= 2) {
        const int n = KTP - 2;
        load_k(1, n & 1);
        mma_k(0);
        sts_regs(n + 1);
        __syncthreads();
        load_k(0, (n + 1) & 1);
        mma_k(1);
    }
    // Last tile: compute only.
    if (KTP >= 1) {
        const int n = KTP - 1;
        load_k(1, n & 1);
        mma_k(0);
        mma_k(1);
    }
#else
#if TAIL_OUT
#if PTR_ARRAY
    const E *gAptr[A_ITERS], *gBptr[B_ITERS];
#pragma unroll
    for (int i = 0; i < A_ITERS; i++) gAptr[i] = gAp + i * a_gstride;
#pragma unroll
    for (int i = 0; i < B_ITERS; i++) gBptr[i] = gBp + i * b_gstride;
#endif
#if PIPE_FRAG
    unsigned pf_a[BK / 16][MT][4], pf_b[BK / 16][NT][2];
    auto load_tile = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                unsigned sc = swz_a16((int)colAbase + 2 * k16, a3) * 8;
                ldsm_x4(pf_a[k16][mt],
                        smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
            }
            if constexpr (!TRANSP_B && BPAIR) {
                const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
                for (int p = 0; p < NT / 2; p++) {
                    const unsigned a0 = oB + b_addr(2 * p, k16) * 2;
                    const unsigned a1 = oB + b_addr(2 * p + 1, k16) * 2;
                    ldsm_x4_trans(
                        *reinterpret_cast<unsigned (*)[4]>(pf_b[k16][2 * p]),
                        smem_u32(sB) + (lanehi ? a1 : a0));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const unsigned ad = oB + b_addr(nt, k16) * 2;
                    if constexpr (TRANSP_B)
                        ldsm_x2(pf_b[k16][nt], smem_u32(sB) + ad);
                    else
                        ldsm_x2_trans(pf_b[k16][nt], smem_u32(sB) + ad);
                }
            }
        }
    };
    auto mma_tile = [&]() {
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], pf_a[k16][mt], pf_b[k16][nt]);
                    else
                        mma_bf16(acc[mt][nt], pf_a[k16][mt], pf_b[k16][nt]);
                }
    };
#endif
    // The M-remainder test (`tail`) is folded to a compile-time bool inside each
    // of the two emitted loops, so the aligned loop carries no per-lap tail
    // branch at all (see the TAIL_OUT comment).
    auto run_k_loop = [&](auto tag) {
        constexpr bool TAILV = decltype(tag)::value;
        auto ldg_t = [&]() {
#if PTR_ARRAY
            if constexpr (TAILV) {
                const int rowstep = STG_THREADS / (BK / 8);
#pragma unroll
                for (int i = 0; i < A_ITERS; i++)
                    rA[i] = (a_row0 + i * rowstep < rows_left)
                                ? ldg128(reinterpret_cast<const uint4 *>(gAptr[i]))
                                : make_uint4(0, 0, 0, 0);
            } else {
#pragma unroll
                for (int i = 0; i < A_ITERS; i++)
                    rA[i] = ldg128(reinterpret_cast<const uint4 *>(gAptr[i]));
            }
#pragma unroll
            for (int i = 0; i < B_ITERS; i++)
                rB[i] = ldg128(reinterpret_cast<const uint4 *>(gBptr[i]));
#pragma unroll
            for (int i = 0; i < A_ITERS; i++) gAptr[i] += gA_step;
#pragma unroll
            for (int i = 0; i < B_ITERS; i++) gBptr[i] += gB_step;
            return;
#endif
            const E *gA = gAc;
            const E *gB = gBc;
            if constexpr (TAILV) {
                const int rowstep = STG_THREADS / (BK / 8);
#pragma unroll
                for (int i = 0; i < A_ITERS; i++)
                    rA[i] = (a_row0 + i * rowstep < rows_left)
                                ? ldg128(reinterpret_cast<const uint4 *>(
                                      gA + i * a_gstride))
                                : make_uint4(0, 0, 0, 0);
            } else {
#pragma unroll
                for (int i = 0; i < A_ITERS; i++)
                    rA[i] = ldg128(
                        reinterpret_cast<const uint4 *>(gA + i * a_gstride));
            }
#pragma unroll
            for (int i = 0; i < B_ITERS; i++)
                rB[i] =
                    ldg128(reinterpret_cast<const uint4 *>(gB + i * b_gstride));
            gAc += gA_step;
            gBc += gB_step;
        };
        if (KTP > 0) {
            ldg_t();
            sts_regs(0);
        }
        if (KTP > 1) ldg_t();
        __syncthreads();
#if PIPE_FRAG
        if constexpr (!TAILV) {
            if (KTP > 0) load_tile(0);
            for (int n = 0; n < KTP; n++) {
                mma_tile();
                if (n + 1 < KTP) {
                    sts_regs(n + 1);
                    __syncthreads();
                    if (n + 2 < KTP) ldg_t();
                    load_tile((n + 1) & 1);
                }
            }
            return;
        }
#endif
#if STS_UNCOND
        for (int n = 0; n < KTP; n++) {
            compute(n & 1);
            sts_regs(n + 1);
#if LDG_PREBAR
            if (n + 2 < KTP) ldg_t();
            __syncthreads();
#else
            __syncthreads();
            if (n + 2 < KTP) ldg_t();
#endif
        }
#else
        for (int n = 0; n < KTP; n++) {
            compute(n & 1);
            if (n + 1 < KTP) {
                sts_regs(n + 1);
#if LDG_PREBAR
                if (n + 2 < KTP) ldg_t();
                __syncthreads();
#else
                __syncthreads();
                if (n + 2 < KTP) ldg_t();
#endif
            }
        }
#endif
    };
    if (tail)
        run_k_loop(std::true_type{});
    else
        run_k_loop(std::false_type{});
#else
    if (KTP > 0) {
        ldg_regs();
        sts_regs(0);
    }
    if (KTP > 1) ldg_regs();
    __syncthreads();
#if PEEL
    // Unconditional main loop (tiles 0 .. KTP-3), then the penultimate tile
    // (publish last tile, no LDG) and the last tile (compute only).
    for (int n = 0; n + 2 < KTP; n++) {
        compute(n & 1);
        sts_regs(n + 1);
        __syncthreads();
        ldg_regs();
    }
    if (KTP >= 2) {
        const int n = KTP - 2;
        compute(n & 1);
        sts_regs(n + 1);
        __syncthreads();
    }
    if (KTP >= 1) compute((KTP - 1) & 1);
#else
#if UNROLL2
    // Pairs of full tiles (tile n and n+1, both with staging + BAR + LDG),
    // with compile-time buffer indices, then the guarded remainder.
    int nu = 0;
    for (; nu + 3 < KTP; nu += 2) {
        compute(0);
        sts_regs(1);
        __syncthreads();
        ldg_regs();
        compute(1);
        sts_regs(0);
        __syncthreads();
        ldg_regs();
    }
    for (; nu < KTP; nu++) {
        compute(nu & 1);
        if (nu + 1 < KTP) {
            sts_regs(nu + 1);
            __syncthreads();
            if (nu + 2 < KTP) ldg_regs();
        }
    }
#else
    for (int n = 0; n < KTP; n++) {
        compute(n & 1);
        // Publish tile n+1 from the registers that were filled during tile n's
        // compute, then immediately start the LDGs for n+2 into those same
        // registers -- they have a full compute phase to land.
        if (n + 1 < KTP) {
            sts_regs(n + 1);
            __syncthreads();
            if (n + 2 < KTP) ldg_regs();
        }
    }
#endif
#endif
#endif
#endif
#elif FRAG_DB
    // One tile of fragments held across the barrier. Lap n mma's tile n out of
    // registers while its LDSMs fetch tile n+1, so a whole tile's worth of MMA
    // separates every LDSM from its consumer. Measured +0.7 % / +1.3 % over the
    // shipped loop at equal occupancy -- see the FRAG_DB comment.
    //
    // STAGES=3 is enough: cpa_wait<0> drains the ring, so the slot about to be
    // preloaded is always landed. STAGES=4 would leave a group in flight but
    // costs 64 KiB and therefore the second CTA/SM.
    if (KTP > 0) {
        cpa_wait<STAGES - 3>();
        __syncthreads();
        load_frag(0);
    }
    for (int n = 0; n < KTP; n++) {
        // Free this slot only after every warp has its fragments in registers.
        __syncthreads();
        const int nx = n + STAGES - 1;
        if (nx < KTP) issue(nx, nx % STAGES);
        cpa_commit();
        mma_frag();
        // Preload AFTER the mma, so the LDSMs sit one loop iteration away from
        // their consumer rather than immediately before it. Issuing them first
        // (the obvious order) made ptxas schedule them adjacent to the mma and
        // the measured distance came out SHORTER than the shipped loop (p0=10
        // vs 23), which is the opposite of the intent.
        if (n + 1 < KTP) {
            cpa_wait<STAGES - 3>();
            __syncthreads();
            load_frag((n + 1) % STAGES);
        }
    }
#elif RING_UNROLL
    // Flattened by STAGES: inside the unrolled body the buffer index is a
    // literal, so `buf * SA_STAGE * 2` folds to an immediate and the per-fragment
    // shared base stops being loop-carried. See the RING_UNROLL comment.
    int base = 0;
    for (; base + STAGES <= KTP; base += STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; s++) {
            const int n = base + s;
            cpa_wait<STAGES - 2>();
            __syncthreads();
            compute(s);
            const int nxt = n + STAGES - 1;
            if (nxt < KTP) issue(nxt, (s + STAGES - 1) % STAGES);
            cpa_commit();     // unconditional: the wait group is per lap
        }
    }
    // Fewer than STAGES laps left: keep the rolled form rather than add a
    // second copy of the unrolled body for a trip count that is 0..2.
    for (int n = base; n < KTP; n++) {
        cpa_wait<STAGES - 2>();
        __syncthreads();
        compute(n % STAGES);
        const int nxt = n + STAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % STAGES);
        cpa_commit();
    }
#else
    int buf = 0;
    for (int n = 0; n < KTP; n++) {
        cpa_wait<STAGES - 2>();
        __syncthreads();
        compute(buf);
        int nxt = n + STAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % STAGES);
        cpa_commit();
        buf = (buf + 1) % STAGES;
    }
#endif

    // KS==1: land C through smem (coalesced; see store_epi).
    // KS>1: in-kernel split-K (see splitk_wait above): read-add the previous
    // split's fp16 tile into acc, store the sum, release the next split.
    if (KS == 1) {
#if EPI_SKIP
        if (acc[0][0][0] == 12345.f) C[0] = (OUT)0;
#else
        store_epi<OUT>(C, N, bm, bn, wm, wn, smem_raw, acc, nullptr,
                       rows_left, WS_PRODUCERS > 0);
#endif
        return;
    }
    {
        const int z = blockIdx.z;
        unsigned *cnt = reinterpret_cast<unsigned *>(Ws) +
                        blockIdx.y * gridDim.x + blockIdx.x;
        splitk_wait(cnt, z, tid);
        splitk_read_add<OUT, MT, NT>(C, N, bm, bn, wm, wn, gid, tig, rows_left,
                                     z, acc);
        store_epi<OUT>(C, N, bm, bn, wm, wn, smem_raw, acc, nullptr, rows_left,
                       WS_PRODUCERS > 0);
        splitk_release(cnt, z, KS, tid);
    }
}

// fp16 entry points (unchanged names -- the shipped route binds these).
extern "C" __global__ void __launch_bounds__(CTAS * 32, MINBLK)
vkop_gemm_f16_swz(const __half *__restrict__ A, const __half *__restrict__ B,
                  float *__restrict__ Ws, __half *__restrict__ C, int M, int N,
                  int K, int KTP, int KS, int l2swiz) {
    gemm16_body<__half, __half, /*TRANSP_B=*/false>(A, B, Ws, C, M, N, K, KTP,
                                                    KS, l2swiz);
}
// bf16 entry points: same body, mma.bf16 + bf16 output.
extern "C" __global__ void __launch_bounds__(CTAS * 32, MINBLK)
vkop_gemm_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                   const __nv_bfloat16 *__restrict__ B, float *__restrict__ Ws,
                   __nv_bfloat16 *__restrict__ C, int M, int N, int K, int KTP,
                   int KS, int l2swiz) {
    gemm16_body<__nv_bfloat16, __nv_bfloat16, /*TRANSP_B=*/false>(
        A, B, Ws, C, M, N, K, KTP, KS, l2swiz);
}

// [N][K] (transB=1) siblings. Same tile, same grid, same reduce: only B's
// staging walk and the B fragment read differ (see gemm16_body). Separate
// entries rather than a runtime flag so the branch folds away entirely.
extern "C" __global__ void __launch_bounds__(CTAS * 32, MINBLK)
vkop_gemm_f16_tb_swz(const __half *__restrict__ A, const __half *__restrict__ B,
                     float *__restrict__ Ws, __half *__restrict__ C, int M,
                     int N, int K, int KTP, int KS, int l2swiz) {
    gemm16_body<__half, __half, /*TRANSP_B=*/true>(A, B, Ws, C, M, N, K, KTP,
                                                   KS, l2swiz);
}
extern "C" __global__ void __launch_bounds__(CTAS * 32, MINBLK)
vkop_gemm_bf16_tb_swz(const __nv_bfloat16 *__restrict__ A,
                      const __nv_bfloat16 *__restrict__ B,
                      float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                      int M, int N, int K, int KTP, int KS, int l2swiz) {
    gemm16_body<__nv_bfloat16, __nv_bfloat16, /*TRANSP_B=*/true>(
        A, B, Ws, C, M, N, K, KTP, KS, l2swiz);
}

extern "C" __global__ void vkop_gemm_f16_red(const float *__restrict__ Ws,
                                             __half *__restrict__ C, size_t MN,
                                             int KS) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = 0.f;
    for (int k = 0; k < KS; k++) s += Ws[(size_t)k * MN + i];
    C[i] = __float2half(s);
}

extern "C" __global__ void vkop_gemm_bf16_red(const float *__restrict__ Ws,
                                              __nv_bfloat16 *__restrict__ C,
                                              size_t MN, int KS) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = 0.f;
    for (int k = 0; k < KS; k++) s += Ws[(size_t)k * MN + i];
    C[i] = __float2bfloat16(s);
}

// ===========================================================================
// Byte-weight (int8 / fp8 e4m3 / fp8 e5m2) GEMM.
//
// This is the shape the op actually feeds: [A_fp16, B_byte, scale(N)] -- a
// quantized weight with a per-output-column dequant scale, NOT a dense 8-bit
// activation. So the MMA after dequant is plain fp16 (m16n8k16), and this
// kernel is gemm16_body with two changes:
//   * B is staged as raw bytes (cp.async, half the traffic of an fp16 B) and
//     dequantized into the SAME swizzled fp16 tile the fp16 kernel builds, so
//     the compute/epilogue are identical;
//   * the per-column scale is folded into the epilogue (once per output
//     element, out of the K loop -- the whole point of separating it).
//
// The 8-bit mma (m16n8k32) is NOT used and is the wrong tool here: it needs
// both operands 8-bit, and the activation is fp16. See the README.
//
// smem per stage = A(8K) + B_raw(4K) + B_fp16(8K) = 20 KiB. The loop is a
// one-barrier pipeline (see the loop comment in gemm_byte_body): the A ring
// needs NA_SLOTS_B = BSTAGES + 1 slots so the cp.async prefetch of stage n+1
// and the MMA of stage n-1 stay live at once while the B rings (raw and
// dequantized) take BSTAGES slots (BYTE_SMEM_BYTES above).
enum { kFmtS8 = 0, kFmtE4M3 = 1, kFmtE5M2 = 2 };

__device__ __forceinline__ float deq_byte(int fmt, unsigned char b) {
    if (fmt == kFmtS8) return (float)(int)(signed char)b;
    if (fmt == kFmtE4M3) {
        __nv_fp8_e4m3 e;
        e.__x = b;
        return (float)e;
    }
    __nv_fp8_e5m2 e;
    e.__x = b;
    return (float)e;
}

// 8 consecutive weight bytes -> 16 bytes (8 E values), packed into a uint4.
template <typename E>
__device__ __forceinline__ uint4 deq8(int fmt, const unsigned char *p) {
    unsigned w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned short h = f2e16<E>(deq_byte(fmt, p[i]));
        w[i >> 1] |= (unsigned)h << (16 * (i & 1));
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Same 128x128 CTA tile / 64x64 warp tile as gemm16_body, but B is a byte
// weight [K][N] with a per-column scale.
template <int FMT, typename E = __half>
__device__ __forceinline__ void gemm_byte_body(
    const E *__restrict__ A, const unsigned char *__restrict__ Bb,
    float *__restrict__ Ws, E *__restrict__ C, const float *__restrict__ Sc,
    int M, int N, int K, int KTP_arg, int KS, int l2swiz) {
    extern __shared__ __half smem_raw[];
    char *base = reinterpret_cast<char *>(smem_raw);
    E *sA = reinterpret_cast<E *>(base);
    unsigned char *sBraw = reinterpret_cast<unsigned char *>(
        base + (size_t)NA_SLOTS_B * SA_STAGE * 2);
    E *sB = reinterpret_cast<E *>(
        base + (size_t)NA_SLOTS_B * SA_STAGE * 2 +
        (size_t)BSTAGES * SB_STAGE);
    static_assert(BYTE_SMEM_BYTES <= 49152,
                  "byte body must fit the in-command-buffer 48 KiB smem cap");

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    // L2-aware workgroup scheduling (NVIDIA vk_cooperative_matrix_perf's
    // swizzleWorkgroup, adapted to blockIdx/gridDim). Row-major launch is
    // x-fastest, so one wavefront of CTAs spans many N tiles of few M rows:
    // B's column block is read by every M row but evicted before the next one
    // arrives. Remapping so a concurrent band covers a compact
    // gridM x l2swiz rectangle lets a B block stay resident across M rows.
    //
    // The host passes l2swiz = 0 unless B does not fit L2, which is the only
    // case it measured ahead (b3 / RTX 4000 Ada, cp.async GEMM, warm,
    // interleaved, clock flat):
    //     B fits L2 (48MB):  4096^3 61.8 -> 59.6,  8192x2048 62.0 -> 62.1
    //     B does not:        1024x16384 39.1 -> 61.0,  512x32768 36.9 -> 55.6
    // The branch is uniform across the block and the division happens once per
    // CTA, so a device that never enables it pays nothing measurable.
    if (l2swiz > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y;
        if (gN_ > (uint)l2swiz) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = (uint)l2swiz * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * (uint)l2swiz;
            const uint bandW_ = min((uint)l2swiz, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            bm = tm_ * BM;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * BN;
        }
    }
    int KTP, kt0;
    splitk_range(K, BK, KTP_arg, KS, KTP, kt0);
    // M-remainder (see gemm16_body): only the last M tile can have fewer than
    // BM valid rows; `tail` folds away on an aligned launch.
    const bool tail = bm + BM > M;
    const int rows_left = tail ? (M - bm) : BM;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    // ---- A staging (identical to gemm16_body: cp.async fp16, swizzled) ----
    static_assert((BM * BK / 8) % (WARPS * 32) == 0 && (BM * BK / 8) >= WARPS * 32,
                  "hoisted A walk needs BM*BK/8 to split evenly over the warps");
    const int a_row0 = tid / (BK / 8);
    const int a_chunk = tid % (BK / 8);
    const int a_c8 = a_chunk * 8;
    const int a_sc = swz_chunk(a_chunk, a_row0) * 8;
    const int a_sbase = a_row0 * BK + a_sc;
    const int a_sstride = ((WARPS * 32) / (BK / 8)) * BK;
    const size_t a_gstride = (size_t)((WARPS * 32) / (BK / 8)) * K;
    const int A_ITERS = (BM * BK / 8) / (WARPS * 32);

    // ---- B staging: cp.async raw bytes, [BK][BN], 16-byte (16-column) chunks.
    // BK*BN/16 chunks split over WARPS*32 threads.
    static_assert((BK * BN / 16) % (WARPS * 32) == 0,
                  "byte B walk needs BK*BN/16 to split evenly over the warps");
    const int B_ITERS = (BK * BN / 16) / (WARPS * 32);
    const int b_row0 = tid / (BN / 16);          // raw row this thread starts on
    const int b_col16 = tid % (BN / 16);         // 16-byte (16-col) chunk
    const int b_sstride = ((WARPS * 32) / (BN / 16)) * BN;

    auto issue = [&](int n, int abuf, int bbuf) {
        const int kt = kt0 + n;
        E *dA = sA + abuf * SA_STAGE;
        unsigned char *dB = sBraw + (size_t)bbuf * SB_STAGE;
        const E *gA =
            A + (size_t)bm * K + (size_t)kt * BK + (size_t)a_row0 * K + a_c8;
        const unsigned char *gB =
            Bb + (size_t)(kt * BK) * N + bn + (size_t)b_row0 * N + b_col16 * 16;
        if (tail) {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16_or_zero(dA + a_sbase + i * a_sstride, gA + i * a_gstride,
                              a_row0 + i * ((WARPS * 32) / (BK / 8)) < rows_left);
        } else {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16(dA + a_sbase + i * a_sstride, gA + i * a_gstride);
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            cpa16(dB + b_row0 * BN + b_col16 * 16 + i * b_sstride,
                  gB + (size_t)i * ((size_t)((WARPS * 32) / (BN / 16)) * N));
    };

    // Dequant one stage's raw byte tile into the swizzled fp16 tile. Each
    // thread converts BK*(BN/8)/(WARPS*32) 8-half chunks; chunk c of row r
    // lands at swizzled column c' = swz_chunk(c, r) so the layout is
    // byte-for-byte what gemm16_body's B tile is.
    const int D_ITERS = (BK * (BN / 8)) / (WARPS * 32);
    auto dequant = [&](int buf) {
        const unsigned char *raw = sBraw + (size_t)buf * SB_STAGE;
        E *dst = sB + buf * SB_STAGE;
#pragma unroll
        for (int i = 0; i < D_ITERS; i++) {
            const int ci = tid + i * (WARPS * 32);
            const int r = ci / (BN / 8);
            const int c = ci % (BN / 8);
            const unsigned char *src = raw + r * BN + c * 8;
            const int c2 = swz_chunk(c, r);
            *reinterpret_cast<uint4 *>(dst + r * BN + c2 * 8) = deq8<E>(FMT, src);
        }
    };

#pragma unroll
    for (int s = 0; s < BSTAGES - 1; s++) {
        if (s < KTP) issue(s, s % NA_SLOTS_B, s % BSTAGES);
        cpa_commit();
    }

    const int a3 = (lane & 15) & 3;
    unsigned rowA[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        rowA[mt] = (unsigned)(wm * WTM + mt * 16 + (lane & 15)) * BK;
    const unsigned colAbase = (unsigned)(lane >> 4);
    const int b3 = (lane & 15) & 3;
    unsigned colB[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        int chunk = wn * (WTN / 8) + nt;
        colB[nt] = (unsigned)swz_chunk(chunk, b3) * 8;
    }
    const unsigned rowB0 = (unsigned)(lane & 15) * BN;

    auto compute = [&](int abuf, int bbuf) {
        const unsigned oA = (unsigned)(abuf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(bbuf * SB_STAGE * 2);
        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            unsigned sc = swz_chunk((int)colAbase + 0, a3) * 8;
            ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
            ldsm_x2_trans(b[0][nt], smem_u32(sB) + oB + rowB0 * 2 + colB[nt] * 2);
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    unsigned sc = swz_chunk((int)colAbase + 2 * k1, a3) * 8;
                    ldsm_x4(a[nxt][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
                }
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    unsigned rowB = rowB0 + (unsigned)k1 * 16 * BN;
                    ldsm_x2_trans(b[nxt][nt], smem_u32(sB) + oB + rowB * 2 + colB[nt] * 2);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma_e<E>(acc[mt][nt], a[cur][mt], b[cur][nt]);
        }
    };

    // One barrier per K stage (the nibble body's structure). In lap n:
    // wait for every issued stage (stage n's copies have landed), barrier,
    // issue stage n+BSTAGES-1, dequant(n) raw bytes into sB[n%BSTAGES], then
    // compute(n-1) from sA[(n-1)%NA_SLOTS_B] and sB[(n-1)%BSTAGES]. The
    // barrier at the top both publishes the copies that landed and proves
    // every warp finished reading the slot issue(n+BSTAGES-1) targets (last
    // read two laps earlier), and since dequant(n) and compute(n-1) touch
    // disjoint buffers the warps free-run from the decode ALU into the tensor
    // pipe and the two overlap across warps. The old loop had two barriers
    // around dequant (strictly serial, since every warp had to finish dequant
    // before any could read sB) and issued the next copies after compute,
    // exposing their latency at the next wait. Measured on b3 (4096^3,
    // in-process interleaved, bit-exact on every shape tried incl. M-tail and
    // small K): 1.19-1.21x.
    for (int n = 0; n < KTP; n++) {
        cpa_wait<0>();          // every issued stage's copies have landed
        __syncthreads();
        const int nxt = n + BSTAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % NA_SLOTS_B, nxt % BSTAGES);
        cpa_commit();
        dequant(n % BSTAGES);   // raw bytes -> swizzled fp16 tile
        if (n > 0)
            compute((n - 1) % NA_SLOTS_B, (n - 1) % BSTAGES);
    }
    if (KTP >= 1) {
        __syncthreads();
        const int last = KTP - 1;
        compute(last % NA_SLOTS_B, last % BSTAGES);
    }

    if (KS == 1) {
        store_epi<E>(C, N, bm, bn, wm, wn, smem_raw, acc, Sc, rows_left);
        return;
    }
    {
        // Quantized arm: fp32 plane, see splitk_plane_accumulate above. The
        // per-column scale is applied once by store_epi on the LAST split, so
        // no partial is ever rounded to fp16.
        const int z = blockIdx.z;
        float *W = Ws + (size_t)gridDim.x * gridDim.y;
        unsigned *cnt = reinterpret_cast<unsigned *>(Ws) +
                        blockIdx.y * gridDim.x + blockIdx.x;
        splitk_wait(cnt, z, tid);
        if (z == KS - 1) {
            splitk_plane_read_add<MT, NT>(W, N, bm, bn, wm, wn, gid, tig,
                                          rows_left, acc);
            store_epi<E>(C, N, bm, bn, wm, wn, smem_raw, acc, Sc, rows_left);
        } else {
            splitk_plane_accumulate<MT, NT>(W, N, bm, bn, wm, wn, gid, tig,
                                            rows_left, z, acc);
        }
        splitk_release(cnt, z, KS, tid);
    }
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_s8_swz(const __half *__restrict__ A,
                 const unsigned char *__restrict__ Bb, float *__restrict__ Ws,
                 __half *__restrict__ C, const float *__restrict__ Sc, int M,
                 int N, int K, int KTP, int KS, int l2swiz) {
    gemm_byte_body<kFmtS8>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS, l2swiz);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_s8_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                      const unsigned char *__restrict__ Bb,
                      float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                      const float *__restrict__ Sc, int M, int N, int K,
                      int KTP, int KS, int l2swiz) {
    gemm_byte_body<kFmtS8, __nv_bfloat16>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS,
                                          l2swiz);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_e4m3_swz(const __half *__restrict__ A,
                   const unsigned char *__restrict__ Bb,
                   float *__restrict__ Ws, __half *__restrict__ C,
                   const float *__restrict__ Sc, int M, int N, int K, int KTP,
                   int KS, int l2swiz) {
    gemm_byte_body<kFmtE4M3>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS, l2swiz);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_e4m3_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                        const unsigned char *__restrict__ Bb,
                        float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                        const float *__restrict__ Sc, int M, int N, int K,
                        int KTP, int KS, int l2swiz) {
    gemm_byte_body<kFmtE4M3, __nv_bfloat16>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS,
                                            l2swiz);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_e5m2_swz(const __half *__restrict__ A,
                   const unsigned char *__restrict__ Bb,
                   float *__restrict__ Ws, __half *__restrict__ C,
                   const float *__restrict__ Sc, int M, int N, int K, int KTP,
                   int KS, int l2swiz) {
    gemm_byte_body<kFmtE5M2>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS, l2swiz);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_e5m2_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                        const unsigned char *__restrict__ Bb,
                        float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                        const float *__restrict__ Sc, int M, int N, int K,
                        int KTP, int KS, int l2swiz) {
    gemm_byte_body<kFmtE5M2, __nv_bfloat16>(A, Bb, Ws, C, Sc, M, N, K, KTP, KS,
                                            l2swiz);
}

// ===========================================================================
// Packed-nibble weight GEMM: NVFP4 and the plain 4-bit family (int4 / uint4 /
// nf4) share one body. The payload, staging and the swizzled fp16 tile are
// identical -- two nibbles per byte along N (element 2i low, 2i+1 high), the
// weight [K][N/2] bytes -- and only the DECODE (what a nibble means) and the
// SCALE (how fine the table is) differ:
//
//   NVFP4 : E2M1 code; one fp8-e4m3 byte per (16-value K block, column) in a
//           [K/16][N] table, times one fp32 global factor. Varies with K, so it
//           must fold into the dequant, never the epilogue.
//   int4  : signed nibble [-8,7]; one fp32 per (K group, column), [K/g][N].
//   uint4 : unsigned nibble [0,15]; same fp32 group table.
//   nf4   : an INDEX into the 16-value NF4 codebook; same fp32 group table.
//
// For int4/uint4/nf4 the fp32 group table is constant across one BK=32 stage
// (a stage never straddles a group when group % BK == 0, host-checked), so its
// scale is a per-column constant over the stage. It rides the same dequant path
// as NVFP4 so every nibble format is one code path.
//
// smem per stage = A(8K) + B_raw(2K) + B_fp16(8K) = 18 KiB, plus one extra A
// slot in gemm_nib_body (NA_SLOTS = NVSTAGES + 1, see there), so NVSTAGES=2
// needs 45 KiB (46080 B: the 44 KiB tiles plus 2 x 512 B staged scale rows,
// still under the 48 KiB in-command-buffer cap).
#ifndef NVSTAGES
#define NVSTAGES 2
#endif
#define SNB_STAGE (BK * (BN / 2))   // packed nibbles: 2 codes per byte
static_assert(EPI_BYTES <= NVSTAGES * (SA_STAGE * 2 + SNB_STAGE + SB_STAGE * 2),
              "epilogue scratch must fit the nibble body's smem");
// A(2B) + B_raw(1/2B) + B_fp16(2B) bytes per stage.
#define NVS_MEM_BYTES                                                          \
    (NVSTAGES * (SA_STAGE * 2 + SNB_STAGE + SB_STAGE * 2))

// E2M1 nibble -> float, arithmetic -- NOT a table. A `const float cb[16]`
// indexed by a per-lane code lowers to LOCAL memory on nvcc (161 ld/st.local in
// this kernel's PTX), which made the whole GEMM local-memory-bound and slower
// than the very route it replaces. The magnitude is E1E0.M with bias 1, so for
// the two subnormals (E==0: 0 and 0.5) it is 0.5*m and otherwise the fp32 fields
// slide directly: exp = (m>>1)+126, mantissa top bit = m&1. `e ? norm : sub` is
// one selp; there is no memory in the path.
__device__ __forceinline__ float e2m1_val(unsigned c) {
    const unsigned m = c & 7u, e = m >> 1, mant = m & 1u;
    const float norm = __uint_as_float(((e + 126u) << 23) | (mant << 22));
    const float sub = 0.5f * (float)m;
    const float mag = e ? norm : sub;      // e==0 is the subnormal row
    return (c & 8u) ? -mag : mag;
}

// One byte of the [K/16][N] e4m3 block-scale table, four of them per uint.
// The op's epilogue/table convention (matmul.comp's e4m3_val) decodes the byte
// itself; the table is read as e4m3 regardless of any target-format quirk.
__device__ __forceinline__ float e4m3_byte(unsigned char b) {
    __nv_fp8_e4m3 e;
    e.__x = b;
    return (float)e;
}

// The NF4 16-value codebook (quantiles of a normal distribution). A FILE-SCOPE
// `__device__ const` table lowers to a `.global` constant read (0 local-memory
// ops), unlike a function-local `const float cb[16]` indexed by a runtime code,
// which nvcc spills to local memory -- the same trap the E2M1 note above hit.
__device__ const float k_nf4_cb[16] = {
    -1.0f,      -0.6961928009986877f, -0.5250730514526367f,
    -0.39491748809814453f, -0.28444138169288635f, -0.18477343022823334f,
    -0.09105003625154495f, 0.0f,     0.07958029955625534f,
    0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f,  0.5626170039176941f,  0.7229568362236023f,
    1.0f};
__device__ __forceinline__ float nf4_code(unsigned c) {
    return k_nf4_cb[c & 15u];
}

// ---- format policy: decode one nibble, and read a chunk's 8 column scales ---
// `scale8` fills s[0..7] for an 8-column chunk. Both scale layouts are constant
// over one BK=32 stage (NVFP4's 16-K block and the group table's K group both
// divide BK), so this is a single row lookup. kScaleElem is the table's element
// size (1 for NVFP4's e4m3 bytes, 4 for the fp32 group tables) so the caller
// can form the row address uniformly; `sc` is a byte pointer and the group
// policies reinterpret it as fp32.
struct FmtNvfp4 {
    static constexpr int kScaleElem = 1;
    static __device__ __forceinline__ float dec(unsigned n) { return e2m1_val(n); }
    static __device__ __forceinline__ void scale8(const unsigned char *sc,
                                                  float g, float (&s)[8]) {
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = e4m3_byte(sc[j]) * g;
    }
};
struct FmtInt4 {
    static constexpr int kScaleElem = 4;
    static __device__ __forceinline__ float dec(unsigned n) {
        // Two's-complement sign extension in two ops: XOR 8 maps [-8,7] into
        // [0,15] so (int)(n ^ 8) - 8 is the signed code.
        return float((int)(n ^ 8u) - 8);
    }
    static __device__ __forceinline__ void scale8(const unsigned char *sc,
                                                  float /*g*/, float (&s)[8]) {
        // Two 16-byte loads instead of eight scalar LDGs (the scale row is
        // 16-byte aligned: 8 fp32 per chunk).
        const float4 v0 = __ldg(reinterpret_cast<const float4 *>(sc));
        const float4 v1 = __ldg(reinterpret_cast<const float4 *>(sc + 16));
        s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w;
        s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w;
    }
};
struct FmtUint4 {
    static constexpr int kScaleElem = 4;
    static __device__ __forceinline__ float dec(unsigned n) { return float(n & 15u); }
    static __device__ __forceinline__ void scale8(const unsigned char *sc,
                                                  float /*g*/, float (&s)[8]) {
        const float4 v0 = __ldg(reinterpret_cast<const float4 *>(sc));
        const float4 v1 = __ldg(reinterpret_cast<const float4 *>(sc + 16));
        s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w;
        s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w;
    }
};
struct FmtNf4 {
    static constexpr int kScaleElem = 4;
    static __device__ __forceinline__ float dec(unsigned n) { return nf4_code(n); }
    static __device__ __forceinline__ void scale8(const unsigned char *sc,
                                                  float /*g*/, float (&s)[8]) {
        const float4 v0 = __ldg(reinterpret_cast<const float4 *>(sc));
        const float4 v1 = __ldg(reinterpret_cast<const float4 *>(sc + 16));
        s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w;
        s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w;
    }
};

// Four nibble-packed bytes (an 8-column chunk of one K row) -> 8 halves in a
// uint4, each code decoded by FMT and scaled by its column factor s[j]. Byte i
// holds column 2i in its low nibble and column 2i+1 in its high.
template <class FMT, typename E = __half>
__device__ __forceinline__ uint4 deq_nib8(const unsigned char *p,
                                          const float (&s)[8]) {
    unsigned w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned short v0 = f2e16<E>(FMT::dec(p[i] & 15u) * s[2 * i]);
        const unsigned short v1 =
            f2e16<E>(FMT::dec((p[i] >> 4) & 15u) * s[2 * i + 1]);
        w[i] = (unsigned)v0 | ((unsigned)v1 << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}
// Same as deq_nib8 but from a 32-bit packed word: one LDS.32 per four bytes
// (the byte-wise walk emitted four LDS.U8; the tile's packing keeps a chunk's
// four bytes contiguous, so one 32-bit load fetches all eight nibbles).
template <class FMT, typename E = __half>
__device__ __forceinline__ uint4 deq_nib8_u32(unsigned pk,
                                              const float (&s)[8]) {
    unsigned w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned b = (pk >> (8 * i)) & 0xffu;
        const unsigned short v0 = f2e16<E>(FMT::dec(b & 15u) * s[2 * i]);
        const unsigned short v1 =
            f2e16<E>(FMT::dec((b >> 4) & 15u) * s[2 * i + 1]);
        w[i] = (unsigned)v0 | ((unsigned)v1 << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Same 128x128 CTA / 64x64 warp tile as gemm16_body, but B is a packed-nibble
// weight [K][N/2]. FMT picks the decode and the scale layout; Gs is the
// per-tensor factor (NVFP4 only; ignored by the group-scale formats).
// SWIGLU=true: B's 2*N_out columns are gate/up octets g0..g3 u0..u3 (the
// converter's MatMul swiglu=1 layout) and C is the folded [M][N_out] result
// with silu(g)*u applied by the epilogue (store_epi_swiglu). Split-K keeps
// accumulating the full [M][N] product in its fp32 plane and applies the
// activation once in the last split's epilogue.
template <class FMT, typename E = __half, bool SWIGLU = false>
__device__ __forceinline__ void gemm_nib_body(
    const E *__restrict__ A, const unsigned char *__restrict__ Bn,
    float *__restrict__ Ws, E *__restrict__ C,
    const unsigned char *__restrict__ Sc, const float *__restrict__ Gs, int M,
    int N, int K, int KTP_arg, int KS, int l2swiz, int group) {
    extern __shared__ __half smem_raw[];
    char *base = reinterpret_cast<char *>(smem_raw);
    E *sA = reinterpret_cast<E *>(base);
    // One barrier per K stage means dequant(stage n) writes sB[n%2] while
    // compute(stage n-1) still reads sA[(n-1)%3]: the A ring needs a third
    // slot. 3*8K (A) + 2*2K (Braw) + 2*8K (Bfp16) + 2*512B (scale row) = 45 KiB
    // (46080 B), still 2 CTAs/SM on Ada's 100 KiB SM and under the 48 KiB
    // dynamic-smem cap of the in-command-buffer launch route (49152 B).
    constexpr int NA_SLOTS = NVSTAGES + 1;
    static_assert(NA_SLOTS * SA_STAGE * 2 + NVSTAGES * (SNB_STAGE + SB_STAGE * 2) <=
                      49152,
                  "nibble arm must fit the in-command-buffer 48 KiB smem cap");
    unsigned char *sBraw = reinterpret_cast<unsigned char *>(
        base + (size_t)NA_SLOTS * SA_STAGE * 2);
    E *sB = reinterpret_cast<E *>(
        base + (size_t)NA_SLOTS * SA_STAGE * 2 + (size_t)NVSTAGES * SNB_STAGE);
    // Group-scale formats stage the per-stage scale row (BN fp32 = 512 B) in
    // shared memory through the same cp.async group as the weights, so the
    // dequant reads it with LDS.128 instead of two LDG.128 whose latency sat
    // on the critical path (ncu long_scoreboard 12.9 %, -8 % when removed).
    float *sSc = reinterpret_cast<float *>(
        base + (size_t)NA_SLOTS * SA_STAGE * 2 +
        (size_t)NVSTAGES * (SNB_STAGE + SB_STAGE * 2));
    static_assert(NA_SLOTS * SA_STAGE * 2 +
                      NVSTAGES * (SNB_STAGE + SB_STAGE * 2 + BN * 4) <= 49152,
                  "scale staging must fit the 48 KiB cap");

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    // L2-aware workgroup scheduling (NVIDIA vk_cooperative_matrix_perf's
    // swizzleWorkgroup, adapted to blockIdx/gridDim). Row-major launch is
    // x-fastest, so one wavefront of CTAs spans many N tiles of few M rows:
    // B's column block is read by every M row but evicted before the next one
    // arrives. Remapping so a concurrent band covers a compact
    // gridM x l2swiz rectangle lets a B block stay resident across M rows.
    //
    // The host passes l2swiz = 0 unless B does not fit L2, which is the only
    // case it measured ahead (b3 / RTX 4000 Ada, cp.async GEMM, warm,
    // interleaved, clock flat):
    //     B fits L2 (48MB):  4096^3 61.8 -> 59.6,  8192x2048 62.0 -> 62.1
    //     B does not:        1024x16384 39.1 -> 61.0,  512x32768 36.9 -> 55.6
    // The branch is uniform across the block and the division happens once per
    // CTA, so a device that never enables it pays nothing measurable.
    if (l2swiz > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y;
        if (gN_ > (uint)l2swiz) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = (uint)l2swiz * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * (uint)l2swiz;
            const uint bandW_ = min((uint)l2swiz, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            bm = tm_ * BM;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * BN;
        }
    }
    int KTP, kt0;
    splitk_range(K, BK, KTP_arg, KS, KTP, kt0);
    // NVFP4's per-tensor factor; the group-scale formats pass Gs == nullptr, so
    // never dereference it for them (FmtNvfp4 is the only policy that reads g).
    const float gscale = Gs ? Gs[0] : 1.0f;
    // M-remainder (see gemm16_body).
    const bool tail = bm + BM > M;
    const int rows_left = tail ? (M - bm) : BM;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    // ---- A staging: same as gemm16_body / the byte body ----
    static_assert((BM * BK / 8) % (WARPS * 32) == 0 && (BM * BK / 8) >= WARPS * 32,
                  "hoisted A walk needs BM*BK/8 to split evenly over the warps");
    const int a_row0 = tid / (BK / 8);
    const int a_chunk = tid % (BK / 8);
    const int a_c8 = a_chunk * 8;
    // Same 16-bit swizzle as gemm16_body (swz_a16/swz_b16, fragment key
    // lane&7): the old swz_chunk keyed on row&3 collided 2-way on every
    // ldmatrix (ncu: 21.7M/44.7M shared-ld wavefronts were bank conflicts).
    const int a_sc = swz_a16(a_chunk, a_row0) * 8;
    const int a_sbase = a_row0 * BK + a_sc;
    const int a_sstride = ((WARPS * 32) / (BK / 8)) * BK;
    const size_t a_gstride = (size_t)((WARPS * 32) / (BK / 8)) * K;
    const int A_ITERS = (BM * BK / 8) / (WARPS * 32);

    // ---- B staging: cp.async packed nibbles, [BK][BN/2] bytes, 16-byte
    // (32-column) chunks. BK*BN/2/16 chunks over WARPS*32 threads.
    static_assert((BK * (BN / 2) / 16) % (WARPS * 32) == 0,
                  "nvfp4 B walk needs BK*(BN/2)/16 to split evenly over the warps");
    const int B_ITERS = (BK * (BN / 2) / 16) / (WARPS * 32);
    const int b_row0 = tid / (BN / 32);           // row this thread starts on
    const int b_col32 = tid % (BN / 32);          // 32-column (16-byte) chunk
    const int b_sstride = ((WARPS * 32) / (BN / 32)) * (BN / 2);

    const int grp_G = (group > 0 && group >= BK) ? (group / BK) : 1;
    // Stage the scale row with cp.async for the competitive geometries: the
    // FAST dequant path (arming below) has to read it back, and nvfp4's
    // shortcut body shares this lambda. Bounded by the static_assert above.
    constexpr bool STAGE_SC = FMT::kScaleElem == 4 && BK == 32 && BN == 128 &&
                               WARPS == 4;
    auto issue = [&](int n, int abuf, int bbuf, int sc_grp) {
        const int kt = kt0 + n;
        E *dA = sA + abuf * SA_STAGE;
        unsigned char *dB = sBraw + (size_t)bbuf * SNB_STAGE;
        const E *gA =
            A + (size_t)bm * K + (size_t)kt * BK + (size_t)a_row0 * K + a_c8;
        // The weight's row stride is N/2 BYTES (N nibble columns), so a
        // 16-byte chunk at column 32*c advances N/2 bytes per row.
        const unsigned char *gB =
            Bn + (size_t)(kt * BK) * (N / 2) + (bn / 2) + (size_t)b_row0 * (N / 2) +
            b_col32 * 16;
        if (tail) {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16_or_zero(dA + a_sbase + i * a_sstride, gA + i * a_gstride,
                              a_row0 + i * ((WARPS * 32) / (BK / 8)) < rows_left);
        } else {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16(dA + a_sbase + i * a_sstride, gA + i * a_gstride);
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            cpa16(dB + b_row0 * (BN / 2) + b_col32 * 16 + i * b_sstride,
                  gB + (size_t)i * ((size_t)((WARPS * 32) / (BN / 32)) * (N / 2)));
        // Group-scale formats only (kScaleElem == 4, fp32 row per group); the
        // FAST geometry has BN/4 = 32 16-byte chunks == 32 threads.
        if constexpr (STAGE_SC) {
            if (tid < BN / 4) {
                const float *gs = reinterpret_cast<const float *>(Sc) +
                                  (size_t)sc_grp * N + bn + tid * 4;
                cpa16(sSc + (size_t)bbuf * BN + tid * 4, gs);
            }
        }
    };

    // Dequant one stage's packed nibbles into the swizzled fp16 tile. Each
    // thread converts BK*(BN/8)/(WARPS*32) 8-half chunks; chunk c of row r
    // lands at swizzled column c' = swz_chunk(c, r). The scale table is
    // [K/group][N] row-major (group == 16 for NVFP4's e4m3 blocks, the K group
    // otherwise), so a chunk's 8 factors are at row (kblock0+r)/group, column.
    // group % BK == 0 is a host-side contract, so one stage is one row.
    const int D_ITERS = (BK * (BN / 8)) / (WARPS * 32);
    // Group-scale formats: the host contract group % BK == 0 makes one BK=32
    // stage lie inside a single scale-table row (grp = kblock/group is the same
    // for every row r of the stage). Keep that row as a running counter so no
    // integer division runs per stage (the old per-chunk (kblock0+r)/group was
    // a ~25-instruction MUFU.RCP chain inside the K loop), and hoist the row
    // stride out. NVFP4 keeps the generic path: its scale block is 16 K rows,
    // shorter than BK, so it can straddle a stage.
    int stage_grp = kt0 / grp_G;
    int stage_ph = kt0 - stage_grp * grp_G;
    auto dequant = [&](int n, int buf, int grp_cur) {
        const unsigned char *raw = sBraw + (size_t)buf * SNB_STAGE;
        E *dst = sB + buf * SB_STAGE;
        const int kblock0 = (kt0 + n) * BK;          // this stage's first K
        const unsigned char *scb = reinterpret_cast<const unsigned char *>(Sc);
        constexpr int ROWS = (WARPS * 32) / (BN / 8);  // rows per chunk step
        constexpr bool FAST =
            FMT::kScaleElem == 4 && BK == 32 && BN == 128 && WARPS == 4 &&
            D_ITERS == BK / ROWS && ROWS % 4 == 0;
        if constexpr (FAST) {
            // A thread's chunk column c = tid % (BN/8) is the same in every
            // row it converts, so its 8 column scales are loaded ONCE per
            // stage (two LDG.128) instead of once per row; the swizzled column
            // swz_chunk(c, r0 + i*ROWS) is row-invariant because the row step
            // ROWS = 8 is a multiple of 4, so the chunks walk linear strides
            // and the packed word is one LDS.32.
            const int c = tid % (BN / 8);
            const int r0 = tid / (BN / 8);
            float s[8];
            {
                const float4 *sp = reinterpret_cast<const float4 *>(
                    sSc + (size_t)buf * BN + c * 8);
                const float4 v0 = sp[0], v1 = sp[1];
                s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w;
                s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w;
            }
            (void)scb;
            (void)grp_cur;
            const unsigned char *src0 = raw + r0 * (BN / 2) + c * 4;
            E *dst0 = dst + r0 * BN + swz_b16(c, r0) * 8;
#pragma unroll
            for (int i = 0; i < D_ITERS; i++) {
                const unsigned pk = *reinterpret_cast<const unsigned *>(
                    src0 + (size_t)i * ROWS * (BN / 2));
                *reinterpret_cast<uint4 *>(dst0 + (size_t)i * ROWS * BN) =
                    deq_nib8_u32<FMT, E>(pk, s);
            }
            return;
        }
#pragma unroll
        for (int i = 0; i < D_ITERS; i++) {
            const int ci = tid + i * (WARPS * 32);
            const int r = ci / (BN / 8);
            const int c = ci % (BN / 8);             // 8-column chunk
            const unsigned char *src = raw + r * (BN / 2) + c * 4;
            const int grp = (kblock0 + r) / group;   // scale-table row
            const int col = bn + c * 8;              // first column of chunk
            const size_t sc_off =
                (size_t)grp * N * FMT::kScaleElem + (size_t)col * FMT::kScaleElem;
            float s[8];
            FMT::scale8(scb + sc_off, gscale, s);
            const int c2 = swz_b16(c, r);
            *reinterpret_cast<uint4 *>(dst + r * BN + c2 * 8) =
                deq_nib8<FMT, E>(src, s);
        }
    };

#pragma unroll
    for (int s = 0; s < NVSTAGES - 1; s++) {
        if (s < KTP) issue(s, s, s, (kt0 + s) / grp_G);
        cpa_commit();
    }

    const int a3 = (lane & 15) & 7;
    unsigned rowA[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
        rowA[mt] = (unsigned)(wm * WTM + mt * 16 + (lane & 15)) * BK;
    const unsigned colAbase = (unsigned)(lane >> 4);
    const int b3 = (lane & 15) & 7;
    unsigned colB[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        int chunk = wn * (WTN / 8) + nt;
        colB[nt] = (unsigned)swz_b16(chunk, b3) * 8;
    }
    const unsigned rowB0 = (unsigned)(lane & 15) * BN;

    auto compute = [&](int abuf, int sbuf) {
        const unsigned oA = (unsigned)(abuf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(sbuf * SB_STAGE * 2);
        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            unsigned sc = swz_a16((int)colAbase + 0, a3) * 8;
            ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
        }
#pragma unroll
        {
            // Pair n fragments (2p, 2p+1) into one ldmatrix.x4.trans: halves
            // B's LDSM count (8 -> 4 per k16 here), as dense BPAIR does.
            const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
            for (int p = 0; p < NT / 2; p++) {
                const unsigned a0 =
                    smem_u32(sB) + oB + rowB0 * 2 + colB[2 * p] * 2;
                const unsigned a1 =
                    smem_u32(sB) + oB + rowB0 * 2 + colB[2 * p + 1] * 2;
                ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(b[0][2 * p]),
                              lanehi ? a1 : a0);
            }
        }
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int cur = k16 & 1, nxt = cur ^ 1;
            if (k16 + 1 < BK / 16) {
                const int k1 = k16 + 1;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    unsigned sc = swz_a16((int)colAbase + 2 * k1, a3) * 8;
                    ldsm_x4(a[nxt][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
                }
#pragma unroll
                {
                    const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
                    for (int p = 0; p < NT / 2; p++) {
                        const unsigned rowB = rowB0 + (unsigned)k1 * 16 * BN;
                        const unsigned a0 =
                            smem_u32(sB) + oB + rowB * 2 + colB[2 * p] * 2;
                        const unsigned a1 =
                            smem_u32(sB) + oB + rowB * 2 + colB[2 * p + 1] * 2;
                        ldsm_x4_trans(
                            *reinterpret_cast<unsigned (*)[4]>(b[nxt][2 * p]),
                            lanehi ? a1 : a0);
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma_e<E>(acc[mt][nt], a[cur][mt], b[cur][nt]);
        }
    };

    // One barrier per K stage. In lap n: wait for stage n's copies, barrier,
    // issue stage n+1, dequant(n) into sB[n%2], then compute(n-1) from
    // sA[(n-1)%3] and sB[(n-1)%2]. The barrier at the top both publishes the
    // copies that landed and proves every warp finished reading the sA slot
    // stage n+2 will reuse (issued one stage after the barrier); dequant(n)
    // and compute(n-1) touch disjoint buffers, so warps free-run from the
    // decode ALU into the tensor pipe and the two overlap across warps. The
    // shipped loop had two barriers around dequant (strictly serial, since
    // every warp must finish dequant before any may read sB) and issued the
    // next copies after compute, so their latency was exposed at the next
    // wait instead of hidden behind the whole body.
    for (int n = 0; n < KTP; n++) {
        cpa_wait<0>();          // stage n's copies have landed
        __syncthreads();
        const int nxt = n + 1;
        if (nxt < KTP)
            issue(nxt, nxt % NA_SLOTS, nxt % NVSTAGES,
                  stage_grp + (stage_ph + 1 == grp_G ? 1 : 0));
        cpa_commit();
        // Run compute(n-1) BEFORE dequant(n): the two touch disjoint buffers
        // (compute reads sB[(n-1)%2], dequant writes sB[n%2]; A stages are
        // 3-slot so compute(n-1) and issue(n+1) never alias), and issuing the
        // tensor-pipe work first lets the dequant's LDS/scale latency hide
        // behind the MMAs of the same warp instead of running ahead of them.
        // Measured -6 % wall at 4096^3 / 4096x7168, -3..-4 % at 4096x28672
        // (both arm orders, interleaved, same SASS instruction counts).
        if (n > 0) compute((n - 1) % NA_SLOTS, (n - 1) % NVSTAGES);
        dequant(n, n % NVSTAGES, stage_grp);
        if (++stage_ph == grp_G) { stage_ph = 0; ++stage_grp; }
    }
    if (KTP > 0) {
        __syncthreads();
        compute((KTP - 1) % NA_SLOTS, (KTP - 1) % NVSTAGES);
    }

    // No scale in the epilogue: the block scale already multiplied the weight
    // in the dequant, and the per-tensor factor rode along with it.
    if (KS == 1) {
        if constexpr (SWIGLU)
            store_epi_swiglu<E>(C, N / 2, bm, bn, wm, wn, smem_raw, acc,
                                rows_left);
        else
            store_epi<E>(C, N, bm, bn, wm, wn, smem_raw, acc, nullptr,
                         rows_left);
        return;
    }
    {
        // Quantized arm: fp32 plane (see splitk_plane_accumulate above). The
        // block scales already multiplied the weight in the dequant, so the
        // last split just stores the summed plane (the only rounding).
        const int z = blockIdx.z;
        float *W = Ws + (size_t)gridDim.x * gridDim.y;
        unsigned *cnt = reinterpret_cast<unsigned *>(Ws) +
                        blockIdx.y * gridDim.x + blockIdx.x;
        splitk_wait(cnt, z, tid);
        if (z == KS - 1) {
            splitk_plane_read_add<MT, NT>(W, N, bm, bn, wm, wn, gid, tig,
                                          rows_left, acc);
            if constexpr (SWIGLU)
                store_epi_swiglu<E>(C, N / 2, bm, bn, wm, wn, smem_raw, acc,
                                    rows_left);
            else
                store_epi<E>(C, N, bm, bn, wm, wn, smem_raw, acc, nullptr,
                             rows_left);
        } else {
            splitk_plane_accumulate<MT, NT>(W, N, bm, bn, wm, wn, gid, tig,
                                            rows_left, z, acc);
        }
        splitk_release(cnt, z, KS, tid);
    }
}

// Packed-nibble entries. NVFP4 and the group formats share the arg list: Sc is
// the scale table (e4m3 bytes for NVFP4, fp32 for the group formats), Gs the
// per-tensor factor (NVFP4 only), and `group` the scale row length in K (16 for
// NVFP4, the K group for int4/uint4/nf4). 12 params.
extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_nvfp4_swz(const __half *__restrict__ A,
                    const unsigned char *__restrict__ Bn,
                    float *__restrict__ Ws, __half *__restrict__ C,
                    const unsigned char *__restrict__ Sc,
                    const float *__restrict__ Gs, int M, int N, int K, int KTP,
                    int KS, int l2swiz, int group) {
    gemm_nib_body<FmtNvfp4>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_nvfp4_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                    const unsigned char *__restrict__ Bn,
                    float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                    const unsigned char *__restrict__ Sc,
                    const float *__restrict__ Gs, int M, int N, int K, int KTP,
                    int KS, int l2swiz, int group) {
    gemm_nib_body<FmtNvfp4, __nv_bfloat16>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

// SwiGLU epilogue siblings: same arg list, N is the PRE-fold width (2*N_up)
// and C is the folded [M][N/2] output. B is the interleaved [K, N/2] nibble
// payload and Sc the matching [K/group, N] fp32 group table. Only the group
// formats (int4/uint4/nf4) have a swiglu fold; the bf16 actuator is the
// MiniMax-H3 --act bf16 path.
extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_int4_bf16_swiglu_swz(const __nv_bfloat16 *__restrict__ A,
                   const unsigned char *__restrict__ Bn,
                   float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                   const unsigned char *__restrict__ Sc,
                   const float *__restrict__ Gs, int M, int N, int K, int KTP,
                   int KS, int l2swiz, int group) {
    gemm_nib_body<FmtInt4, __nv_bfloat16, true>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_int4_swiglu_swz(const __half *__restrict__ A,
                   const unsigned char *__restrict__ Bn,
                   float *__restrict__ Ws, __half *__restrict__ C,
                   const unsigned char *__restrict__ Sc,
                   const float *__restrict__ Gs, int M, int N, int K, int KTP,
                   int KS, int l2swiz, int group) {
    gemm_nib_body<FmtInt4, __half, true>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_int4_swz(const __half *__restrict__ A,
                   const unsigned char *__restrict__ Bn,
                   float *__restrict__ Ws, __half *__restrict__ C,
                   const unsigned char *__restrict__ Sc,
                   const float *__restrict__ Gs, int M, int N, int K, int KTP,
                   int KS, int l2swiz, int group) {
    gemm_nib_body<FmtInt4>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_int4_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                   const unsigned char *__restrict__ Bn,
                   float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                   const unsigned char *__restrict__ Sc,
                   const float *__restrict__ Gs, int M, int N, int K, int KTP,
                   int KS, int l2swiz, int group) {
    gemm_nib_body<FmtInt4, __nv_bfloat16>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_uint4_swz(const __half *__restrict__ A,
                    const unsigned char *__restrict__ Bn,
                    float *__restrict__ Ws, __half *__restrict__ C,
                    const unsigned char *__restrict__ Sc,
                    const float *__restrict__ Gs, int M, int N, int K, int KTP,
                    int KS, int l2swiz, int group) {
    gemm_nib_body<FmtUint4>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_uint4_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                    const unsigned char *__restrict__ Bn,
                    float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                    const unsigned char *__restrict__ Sc,
                    const float *__restrict__ Gs, int M, int N, int K, int KTP,
                    int KS, int l2swiz, int group) {
    gemm_nib_body<FmtUint4, __nv_bfloat16>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_nf4_swz(const __half *__restrict__ A,
                  const unsigned char *__restrict__ Bn,
                  float *__restrict__ Ws, __half *__restrict__ C,
                  const unsigned char *__restrict__ Sc,
                  const float *__restrict__ Gs, int M, int N, int K, int KTP,
                  int KS, int l2swiz, int group) {
    gemm_nib_body<FmtNf4>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_nf4_bf16_swz(const __nv_bfloat16 *__restrict__ A,
                  const unsigned char *__restrict__ Bn,
                  float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
                  const unsigned char *__restrict__ Sc,
                  const float *__restrict__ Gs, int M, int N, int K, int KTP,
                  int KS, int l2swiz, int group) {
    gemm_nib_body<FmtNf4, __nv_bfloat16>(A, Bn, Ws, C, Sc, Gs, M, N, K, KTP, KS, l2swiz, group);
}

// ===========================================================================
// int8 x int8 (W8A8) GEMM: mma.m16n8k32.s32.s8.s8.s32.
//
// The byte arm above dequantizes a quantized WEIGHT and keeps an fp16
// activation, so its mma is m16n8k16 fp16. This is the other contract: the
// graph's own int8 activation times an int8 weight, with the int8 mma, so both
// operands cost one byte and the tensor cores run at their int8 rate (~2x
// fp16). The scale is exactly linear, so a per-tensor a_scale and the existing
// per-output-column weight scale both fold into the epilogue and split-K's
// fp32 partials go through the same reduce.
//
// Geometry is the fp16 body's (128x128 CTA, 64x64 per warp, BK=32, 3 stages),
// because m16n8k32 covers 32 K per instruction, so the existing tile
// arithmetic carries over. What changes is the operand staging:
//   * A [M][K] int8: a 16-byte source chunk IS (m, khalf), so cp.async writes
//     it straight into a plane sA[khalf][m][16B] and ldmatrix.x4 reads it at
//     16-byte strides -- conflict-free, nothing to swizzle.
//   * B [N][K] int8: a 16-byte chunk is (n, khalf), again exactly the plane
//     slot sB[khalf][n][16B], and the B fragment is a plain ldmatrix.x2 (the
//     m16n8k32 B layout, like the fp16 [N][K] arm). This is why the fast path
//     needs the checkpoint layout: the [K][N] form would need a shared->shared
//     byte transpose, measured at 2x the cost.
//
// smem per stage = A plane (4 KiB) + B plane (4 KiB) = 8 KiB; 3 stages = 24 KiB,
// so this runs 2 CTAs/SM on a 48 KiB-class device and up to 4 on b3.
enum { kS8BM = 128, kS8BN = 128, kS8BK = 32 };
#define S8_WARPS (WM * WN)
#define S8_MT (WTM / 16)
#define S8_NT (WTN / 8)
#define S8_SA_BYTES (kS8BM * kS8BK)   // 4096
#define S8_SB_BYTES (kS8BN * kS8BK)   // 4096
#ifndef S8STAGES
#define S8STAGES 3
#endif
#define S8_SMEM_BYTES (S8STAGES * (S8_SA_BYTES + S8_SB_BYTES))

__device__ __forceinline__ void mma_s8(int (&d)[4], const unsigned (&a)[4],
                                        const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void gemm_s8x8_body(
    const signed char *__restrict__ A, const signed char *__restrict__ B,
    float *__restrict__ Ws, __half *__restrict__ C,
    const float *__restrict__ Sc, float ascale, int M, int N, int K,
    int KTP_arg, int KS, int l2swiz) {
    extern __shared__ char smem8[];
    signed char *sA = reinterpret_cast<signed char *>(smem8);
    signed char *sB = sA + (size_t)S8STAGES * S8_SA_BYTES;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    int bm = blockIdx.y * kS8BM;
    int bn = blockIdx.x * kS8BN;
    // Same L2 workgroup swizzle as every other body (see gemm16_body).
    if (l2swiz > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y;
        if (gN_ > (uint)l2swiz) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = (uint)l2swiz * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * (uint)l2swiz;
            const uint bandW_ = min((uint)l2swiz, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            bm = tm_ * kS8BM;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * kS8BN;
        }
    }
    int KTP, kt0;
    splitk_range(K, kS8BK, KTP_arg, KS, KTP, kt0);
    // M-remainder (see gemm16_body). A's 16-byte chunk IS one row here, so the
    // predicate is just `m < rows_left`.
    const bool s8_tail = bm + kS8BM > M;
    const int s8_rows_left = s8_tail ? (M - bm) : kS8BM;

    int acc[S8_MT][S8_NT][4];
#pragma unroll
    for (int i = 0; i < S8_MT; i++)
#pragma unroll
        for (int j = 0; j < S8_NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0;

    // Both walks: 256 16-byte chunks per stage, one per (row, khalf); with
    // WARPS*32 threads each thread issues A_CHUNKS/threads = 2 chunks, offset
    // 64 rows apart, so a thread's khalf (and hence plane) is fixed.
    constexpr int A_CHUNKS = kS8BM * kS8BK / 16;   // 256
    constexpr int R_CHUNKS = kS8BK * kS8BN / 16;   // 256
    static_assert(A_CHUNKS % (S8_WARPS * 32) == 0 &&
                      A_CHUNKS / (S8_WARPS * 32) >= 1,
                  "A chunks must split evenly over the warps");
    constexpr int A_ITERS = A_CHUNKS / (S8_WARPS * 32);
    constexpr int R_ITERS = R_CHUNKS / (S8_WARPS * 32);
    const int a_m0 = tid / 2;
    const int a_kh = tid & 1;
    const int b_n0 = tid / 2;
    const int b_kh = tid & 1;

    auto issue = [&](int n, int buf) {
        const int kt = kt0 + n;
        signed char *dA = sA + (size_t)buf * S8_SA_BYTES;
#pragma unroll
        for (int i = 0; i < A_ITERS; i++) {
            const int m = a_m0 + i * 64;
            const signed char *g = A + (size_t)(bm + m) * K +
                                   (size_t)kt * kS8BK + a_kh * 16;
            signed char *s = dA + (size_t)a_kh * (kS8BM * 16) + (size_t)m * 16;
            if (s8_tail)
                cpa16_or_zero(s, g, m < s8_rows_left);
            else
                cpa16(s, g);
        }
#pragma unroll
        for (int i = 0; i < R_ITERS; i++) {
            const int n_ = b_n0 + i * 64;
            const signed char *g = B + (size_t)(bn + n_) * K +
                                   (size_t)kt * kS8BK + b_kh * 16;
            signed char *s = sB + (size_t)buf * S8_SB_BYTES +
                             (size_t)b_kh * (kS8BN * 16) + (size_t)n_ * 16;
            cpa16(s, g);
        }
    };

#pragma unroll
    for (int s = 0; s < S8STAGES - 1; s++) {
        if (s < KTP) issue(s, s);
        cpa_commit();
    }

    // A x4: lanes 0-15 are rows 0-15 of the warp's 16-row group at khalf 0,
    // lanes 16-31 the same rows at khalf 1 (the plane's outer index).
    const int a_lane_row = lane & 15;
    const int a_lane_kh = lane >> 4;
    // B x2: lanes 0-7 are n 0-7 at khalf 0, lanes 8-15 the same n at khalf 1.
    const int b_lane_n = lane & 7;
    const int b_lane_kh = (lane >> 3) & 1;

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * S8_SA_BYTES);
        const unsigned oB = (unsigned)(buf * S8_SB_BYTES);
        unsigned a[S8_MT][4], b[S8_NT][2];
#pragma unroll
        for (int mt = 0; mt < S8_MT; mt++) {
            const unsigned addr =
                oA + (unsigned)a_lane_kh * (kS8BM * 16) +
                (unsigned)(wm * WTM + mt * 16 + a_lane_row) * 16u;
            ldsm_x4(a[mt], smem_u32(sA) + addr);
        }
#pragma unroll
        for (int nt = 0; nt < S8_NT; nt++) {
            const unsigned addr =
                oB + (unsigned)b_lane_kh * (kS8BN * 16) +
                (unsigned)(wn * WTN + nt * 8 + b_lane_n) * 16u;
            ldsm_x2(b[nt], smem_u32(sB) + addr);
        }
#pragma unroll
        for (int mt = 0; mt < S8_MT; mt++)
#pragma unroll
            for (int nt = 0; nt < S8_NT; nt++)
                mma_s8(acc[mt][nt], a[mt], b[nt]);
    };

    int buf = 0;
    for (int n = 0; n < KTP; n++) {
        cpa_wait<S8STAGES - 2>();
        __syncthreads();
        compute(buf);
        int nxt = n + S8STAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % S8STAGES);
        cpa_commit();
        buf = (buf + 1) % S8STAGES;
    }

    // Epilogue: int32 accumulate is exact (K * 127 * 127 < 2^31 for any K this
    // route admits), so the only rounding is the final fp16 store. sc = the
    // weight's per-column scale times the activation's per-tensor scale.
    // KS > 1 is the fused in-kernel split-K on the fp32 plane (see
    // splitk_plane_accumulate above): the plane carries the summed raw int32
    // accumulations, the LAST split scales and stores -- so no partial is
    // rounded to fp16 before the scales are applied.
    float facc[S8_MT][S8_NT][4];
#pragma unroll
    for (int mt = 0; mt < S8_MT; mt++)
#pragma unroll
        for (int nt = 0; nt < S8_NT; nt++)
#pragma unroll
            for (int r = 0; r < 4; r++) facc[mt][nt][r] = (float)acc[mt][nt][r];

    if (KS > 1) {
        const int z = (int)blockIdx.z;
        float *W = Ws + (size_t)gridDim.x * gridDim.y;
        unsigned *cnt = reinterpret_cast<unsigned *>(Ws) +
                        blockIdx.y * gridDim.x + blockIdx.x;
        splitk_wait(cnt, z, tid);
        if (z == KS - 1) {
            splitk_plane_read_add<S8_MT, S8_NT>(W, N, bm, bn, wm, wn, gid, tig,
                                                s8_rows_left, facc);
        } else {
            splitk_plane_accumulate<S8_MT, S8_NT>(W, N, bm, bn, wm, wn, gid,
                                                  tig, s8_rows_left, z, facc);
            splitk_release(cnt, z, KS, tid);
            return;
        }
    }
#pragma unroll
    for (int mt = 0; mt < S8_MT; mt++)
#pragma unroll
        for (int nt = 0; nt < S8_NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            const float s0 = Sc[col0] * ascale, s1 = Sc[col0 + 1] * ascale;
            const bool r0_ok =
                !s8_tail || (wm * WTM + mt * 16 + gid) < s8_rows_left;
            const bool r1_ok =
                !s8_tail || (wm * WTM + mt * 16 + gid + 8) < s8_rows_left;
            if (r0_ok) {
                C[(size_t)row0 * N + col0] = __float2half(facc[mt][nt][0] * s0);
                C[(size_t)row0 * N + col0 + 1] =
                    __float2half(facc[mt][nt][1] * s1);
            }
            if (r1_ok) {
                C[(size_t)(row0 + 8) * N + col0] =
                    __float2half(facc[mt][nt][2] * s0);
                C[(size_t)(row0 + 8) * N + col0 + 1] =
                    __float2half(facc[mt][nt][3] * s1);
            }
        }
    if (KS > 1)
        splitk_release(reinterpret_cast<unsigned *>(Ws) +
                           blockIdx.y * gridDim.x + blockIdx.x,
                       (int)blockIdx.z, KS, tid);
}

// int8 x int8 entry. A is int8 [M][K], B int8 [N][K], Sc the per-column weight
// scale (the same slot the byte arm takes), ascale the per-tensor activation
// scale (an fp32 scalar by value, so the launcher does not need a device
// buffer for one number). 12 params.
extern "C" __global__ void __launch_bounds__(WARPS * 32, MINBLK)
vkop_gemm_s8x8_swz(const signed char *__restrict__ A,
                   const signed char *__restrict__ B, float *__restrict__ Ws,
                   __half *__restrict__ C, const float *__restrict__ Sc,
                   float ascale, int M, int N, int K, int KTP, int KS,
                   int l2swiz) {
    gemm_s8x8_body(A, B, Ws, C, Sc, ascale, M, N, K, KTP, KS, l2swiz);
}
// ===========================================================================
// Row-wise E4M3 activation quantize for the fp8 x fp8 bf16-output GEMM entries
// below. src bf16 [M][K] -> dst E4M3 bytes [M][K] + scale fp32 [M], where
// scale[row] = max(abs(row)) / 448 and dst = e4m3(clamp(src / scale, +-448)).
// One block per row, 256 threads; each thread caches up to 8 16-byte chunks
// (8 bf16 each => K <= 16384 covered in one global read; K is a multiple of 32
// on every shape the host routes here). The bf16 absmax is an integer max over
// the sign-stripped high half of the fp32 bit pattern (bf16 is monotonic in
// its bit pattern).
__device__ __forceinline__ unsigned short c2_vkop_e4m3(float a, float b) {
    unsigned short o;
    asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n"
        : "=h"(o)
        : "f"(a), "f"(b));
    return o;
}

__device__ __forceinline__ unsigned bf16x2_absmax_bits(unsigned x) {
    const unsigned a = x & 0x7fffu;
    const unsigned b = (x >> 16) & 0x7fffu;
    return a > b ? a : b;
}

__device__ __forceinline__ unsigned bf16x8_absmax_bits(uint4 r) {
    unsigned m = bf16x2_absmax_bits(r.x);
    unsigned t = bf16x2_absmax_bits(r.y);
    if (t > m) m = t;
    t = bf16x2_absmax_bits(r.z);
    if (t > m) m = t;
    t = bf16x2_absmax_bits(r.w);
    if (t > m) m = t;
    return m;
}

__device__ __forceinline__ uint2 bf16x8_to_e4m3x8(uint4 r, float inv) {
    const float v0 = __uint_as_float(r.x << 16) * inv;
    const float v1 = __uint_as_float(r.x & 0xffff0000u) * inv;
    const float v2 = __uint_as_float(r.y << 16) * inv;
    const float v3 = __uint_as_float(r.y & 0xffff0000u) * inv;
    const float v4 = __uint_as_float(r.z << 16) * inv;
    const float v5 = __uint_as_float(r.z & 0xffff0000u) * inv;
    const float v6 = __uint_as_float(r.w << 16) * inv;
    const float v7 = __uint_as_float(r.w & 0xffff0000u) * inv;
    uint2 o;
    o.x = (unsigned)c2_vkop_e4m3(v0, v1) |
          ((unsigned)c2_vkop_e4m3(v2, v3) << 16);
    o.y = (unsigned)c2_vkop_e4m3(v4, v5) |
          ((unsigned)c2_vkop_e4m3(v6, v7) << 16);
    return o;
}

extern "C" __global__ void __launch_bounds__(256)
vkop_gemm_f8_quant_rows(const __nv_bfloat16 *__restrict__ src,
                        unsigned char *__restrict__ dst,
                        float *__restrict__ scale, int M, int K) {
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint4 *p = reinterpret_cast<const uint4 *>(src + (size_t)row * K);
    uint2 *d = reinterpret_cast<uint2 *>(dst + (size_t)row * K);
    const int nchunks = K >> 3;  // 8 bf16 per 16-byte chunk
    __shared__ float red[8];
    __shared__ float s_inv;

    unsigned mx = 0;
    if (nchunks <= 8 * 256) {
        uint4 raw[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int c = tid + i * 256;
            if (c < nchunks) {
                const uint4 r = __ldg(p + c);
                raw[i] = r;
                const unsigned m = bf16x8_absmax_bits(r);
                if (m > mx) mx = m;
            }
        }
        float v = __uint_as_float(mx << 16);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) red[warp] = v;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) m = fmaxf(m, red[i]);
            const float sc = fmaxf(m, 1e-12f) / 448.0f;
            scale[row] = sc;
            s_inv = 1.0f / sc;
        }
        __syncthreads();
        const float inv = s_inv;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int c = tid + i * 256;
            if (c < nchunks) d[c] = bf16x8_to_e4m3x8(raw[i], inv);
        }
    } else {
        // Two-pass fallback for K > 16384 (never hit by the H3 body).
        for (int c = tid; c < nchunks; c += 256) {
            const unsigned m = bf16x8_absmax_bits(__ldg(p + c));
            if (m > mx) mx = m;
        }
        float v = __uint_as_float(mx << 16);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) red[warp] = v;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) m = fmaxf(m, red[i]);
            const float sc = fmaxf(m, 1e-12f) / 448.0f;
            scale[row] = sc;
            s_inv = 1.0f / sc;
        }
        __syncthreads();
        const float inv = s_inv;
        for (int c = tid; c < nchunks; c += 256)
            d[c] = bf16x8_to_e4m3x8(__ldg(p + c), inv);
    }
}

// ===========================================================================
// fp8 x fp8 (fp8a8) GEMM: mma.m16n8k32.f32.e4m3.e4m3.f32 (and e5m2.e5m2).
//
// The activation AND the weight are one-byte fp8 values (the converter's
// Fp8A8ActivationFold), so the tensor core runs the 8-bit MMA. The fragment
// layout is the int8 x int8 arm's EXACTLY (ldsm_x4 on the A plane, ldsm_x2 on
// the B plane -- both verified in the probe), so the tile geometry, the plane
// staging and the epilogue carry over unchanged. Two things differ:
//
//   * The accumulator. b3's fp8 MMA accumulates in a narrower-than-fp32
//     datapath (measured: 1 + 2^-13 exact, 1 + 2^-14 absorbs to 1; a K=4096
//     run without a flush drifts 2-5%), so every FP8_SEG K tiles the MMA
//     accumulator is flushed into a plain fp32 register sum and restarted from
//     zero (the same prescription as matmul_coop_fp8.comp's ACC_SEG). The
//     flush is a register add -- no shared round trip, no barrier -- so it costs
//     a few ALU ops per FP8_SEG*32 products and nothing else.
//   * B's layout. [N][K] (transB=1) stages identically to the s8x8 plane. The
//     converted graphs' weights are [K][N] (transB=0, the KnWeightLayout
//     rewrite), so that walk cp.asyncs the raw [BK][BN] tile into a staging
//     area and each thread then scatters the 16-byte words into the B plane as
//     bytes. That is a shared->shared byte transpose, which the s8x8 comment
//     calls out at 2x cost -- but it is the ONLY staging that serves the
//     exported graph, and it is still one load/one store per byte rather than
//     per-element global gathers.
//
// The shipped geometry is 128x64 with 4 warps (2x2 warps of 64x32 each,
// 64 outputs/thread) at F8_MINBLK=2 (2 CTAs/SM). Two smaller CTAs per SM keep
// the barrier/pipeline latency hidden while the 64-output warp tile keeps
// acc+seg at 128 float registers (0 spill). Both B walks pick BK=64 when K is
// a multiple of 64: 64-byte rows reach ~1.6 TB/s on sm_89 vs ~1.0-1.2 TB/s
// for 32-byte rows (bw_cpa13), which was the [K][N] walk's bottleneck.
//   * [N][K] (transB=1): 4 stages of A 8 KiB + B 4 KiB = 48 KiB.
//   * [K][N] (transB=0): 3 stages of A 8 KiB + B plane 4 KiB + B raw 4 KiB =
//     48 KiB; the 2-blocks/thread 4x4 transpose feeds the BK=64 plane. The
//     pipelined (F8_PIPE_B) transpose needs 4 stages, so the BK=64 walk takes
//     the generic one-barrier-per-tile loop instead.
// K not a multiple of 64 falls back to BK=32 (4 stages: 32 KiB for [K][N],
// 4 * (4 + 2 + 2), and 4 * (4 + 2) = 24 KiB for [N][K]). All fit 2 CTAs/SM
// on a 100 KiB shared-memory SM; the 48 KiB forms are kSmemBytesF8x8 and the
// 32 KiB ones kSmemBytesF8x8Bk32 in CudaBridge.cpp.
//
// Small-M / small-N shapes run a 64x64 tile geometry (the same 4 warps 2x2 of
// 32x32 = 32 outputs/thread, so acc+seg halve to 64 float registers; 126/147
// registers, 0 spill) selected ONLY when K % 64 == 0 and
//   M <= 64 || (M <= 128 && N <= 1536)
// (`gemm_f8x8_use64` in CudaBridge.hpp must agree). The tile is half the M
// and the same N, so the grid doubles in N-tiles instead of M-tiles: for a
// single M-tile shape that turns a 14-block launch (or one 100%-idle half of
// every warp tile) into 28 blocks, and the BK=64 staging shrinks to 36 KiB
// ([K][N], 3 stages of 4+4+4) / 32 KiB ([N][K], 4 stages of 4+4) -- the
// [N][K] form fits 3 CTAs/SM (144 concurrent CTAs on b3 vs 96). On b3 warm
// kernel timings this is 0.57-0.85x the 128x64 time on those shapes (e.g.
// 1x896x4864 0.0157 vs 0.0212; 128x1536x4096 0.0247 vs 0.0276) while every
// larger shape uses 128x64 because 64x64 doubles the CTA count (1.15-1.36x
// slower once the grid has multiple M tiles / waves: 128x4096x4096 1.18x,
// 4096^3 1.31x).
#ifndef F8_BM
#define F8_BM 128
#endif
#ifndef F8_BN
#define F8_BN 64
#endif
enum { kF8BM = F8_BM, kF8BN = F8_BN, kF8BK = 32 };
// Warp geometry for the fp8 x fp8 body, separate from the 16-bit WM/WN/WTM/WTN
// so tuning it never perturbs the other kernels.
#ifndef F8_WM
#define F8_WM 2
#endif
#ifndef F8_WN
#define F8_WN 2
#endif
#ifndef F8_WTM
#define F8_WTM 64
#endif
#ifndef F8_WTN
#define F8_WTN 32
#endif
#ifndef F8_MINBLK
#define F8_MINBLK 2
#endif
// Pair B's two n8 fragments per ldsm_x4 (plain, non-trans: plane sB is
// [khalf][n][16B] so matrices 0,1 = n-group 2p khalf 0,1 and 2,3 = 2p+1).
// With F8_NT = 8 this is 4 x4 instead of 8 x2, restoring the old tile's
// MMA/LDSM ratio without re-introducing the 4-warp register spills.
#ifndef F8_BPAIR
#define F8_BPAIR 1
#endif
// TB == 0 B path: when 1, each thread LDGs its 4x4 raw block straight from
// global (coalesced: 32 lanes read one contiguous 128-byte row segment), byte-
// permutes it in registers, and STSes the plane directly -- no sR stage and
// only ONE __syncthreads per K tile (as in the TB == 1 arm). The loads for
// tile n+1 are issued before compute(n) so their latency overlaps the QMMAs.
#ifndef F8_DIRECT_B
#define F8_DIRECT_B 0
#endif
// TB == 0 pipelined transpose: transpose tile n+1 into its B plane during
// iteration n (waiting only for tile n+1's raw cp.async group), so the
// transpose no longer sits serially between the barrier and the QMMAs and only
// ONE __syncthreads per tile is needed (as in TB == 1). Needs F8STAGES >= 4 so
// issue() targets a buffer that is not being read/transposed.
#ifndef F8_PIPE_B
#define F8_PIPE_B 1
#endif
// TB == 0 transpose thread->block map: 1 uses the bank-conflict-free store
// mapping (store word index mod 32 = 4*(lane&7) + (lane>>3), all 32 distinct;
// raw reads become 4-way conflicted) instead of the original kb=warp, nb=lane
// mapping whose 4 STS per thread were 16-way bank-conflicted.
#ifndef F8_TR_SWZ
#define F8_TR_SWZ 1
#endif
// F8_PIPE_B: stagger the per-warp order of compute(n) and transpose_b(n+1)
// across warps so that at any instant half the CTA issues QMMAs while the
// other half runs the LDS/PRMT/STS transpose (the two phases touch disjoint
// buffers, so no extra barrier is needed). Values select which warp-id bit
// splits the two phases: 0 = split disabled (all warps transpose after
// compute), 1 = bit 0, 2 = bit 2 (warps w and w+4 share a subpartition, so
// each subpartition has one warp in each phase -- measured best: 4096^3
// 0.93x, and this is what took the transB=0 big-square path from 1.07x to
// under 1.0x vs the 4-warp kernel), 3 = bit 1, 4 = bit 3.
#ifndef F8_STAGGER
#define F8_STAGGER 2
#endif
// XOR swizzle of the raw [BK][BN] B stage (16-byte chunks): chunk (k, nw) is
// stored at k*NW + (rot(nw) ^ ((k>>2) & (NW-1))) where rot is rotate-right by
// one bit within log2(NW) bits. transpose_b reads 4 rows spaced 4 apart (same
// k>>2 = kb), so this spreads the warp's raw LDS across all 32 banks
// (conflict-free in combination with the F8_TR_SWZ block map) and the
// cp.async 16-byte writes stay conflict-free too.
#ifndef F8_SR_SWZ
#define F8_SR_SWZ 0
#endif
// F8_PLANE2: interleaved [row][khalf] 16-byte chunk plane layout:
//   chunk(row, kh) = row*2 + (kh ^ ((row>>2) & 1))
// i.e. every row contributes two adjacent 16-byte chunks, so the two cp.async
// copies of one row (kh=0,1, issued by an adjacent lane pair) land in one
// 32-byte shared store -- measured 2x faster on sm_89 (bw_cpa11/12: 0.89 vs
// 1.77 ms) than the [khalf][row] plane whose lane pair split across the two
// 2 KiB halves. The XOR of bit (row>>2)&1 keeps ldsm m8n8 address groups
// (8 consecutive rows of one khalf) on 8 distinct 16-byte bank groups.
#ifndef F8_PLANE2
#define F8_PLANE2 1
#endif
// F8_PIPE_B: issue() for tile n+F8STAGES-1 right after the barrier at the top
// of iteration n (instead of after compute/transpose). The target buffer was
// last read by compute(n-1), which finished before that barrier, so it is free,
// and the DRAM prefetch overlaps compute/transpose of the current tile (fixes
// the lm_head M=1 regression the late issue had at 16 bytes/N row).
#ifndef F8_EARLY_ISSUE
#define F8_EARLY_ISSUE 1
#endif
#define F8_WARPS (F8_WM * F8_WN)
#define F8_MT (F8_WTM / 16)
#define F8_NT (F8_WTN / 8)
#define F8_SA_BYTES (kF8BM * kF8BK)   // 4096 (BK-sized, not compile time)
#define F8_SB_BYTES (kF8BN * kF8BK)   // 2048 at BN=64
#define F8_SR_BYTES (kF8BK * kF8BN)   // 2048 (only the [K][N] walk)
#ifndef F8STAGES
#define F8STAGES 4
#endif
#ifndef FP8_SEG
#define FP8_SEG 8
#endif
#define F8_SMEM_BASE(S) ((S) * (F8_SA_BYTES + F8_SB_BYTES))
#define F8_SMEM_TRANS(S) ((S) * (F8_SA_BYTES + F8_SB_BYTES + (F8_DIRECT_B ? 0 : F8_SR_BYTES)))
// BK = 64 tile geometry (both walks when K % 64 == 0). The 32-byte-row
// cp.async path measured ~1.0-1.2 TB/s on sm_89 while 64-byte rows reach
// ~1.6 TB/s (bw_cpa13). [N][K]: one stage is 128*64 + 64*64 = 12 KiB, so 4
// stages are 48 KiB (F8_TB_STAGES). [K][N]: one stage is A 8 KiB + B plane
// 4 KiB + B raw 4 KiB = 16 KiB, 3 stages = 48 KiB (3, not 4: the raw stage
// makes it 16 KiB, and 3 fits the 48 KiB NVX dynamic-smem cap while still
// hiding the cp.async latency behind compute + transpose). K not a multiple
// of 64 (or K == 32) falls back to the BK = 32, 4-stage walks.
#ifndef F8_TB_BK
#define F8_TB_BK 64
#endif
#ifndef F8_TB_STAGES
#define F8_TB_STAGES 4
#endif
// TB == 1 generic loop: issue the next cp.async stage right after the barrier
// (before compute) rather than after compute. Only for the TB == 1 arm; the
// TB == 0 legs have their own F8_EARLY_ISSUE path.
#ifndef F8_TB_EARLY
#define F8_TB_EARLY 0
#endif
#define F8_SMEM_TB_TILE (F8_TB_STAGES * (F8_BM * F8_TB_BK + F8_BN * F8_TB_BK))

// mma.m16n8k32 with fp8 operands, fp32 accumulator. e4m3/e5m2 is a template
// parameter over two asm strings: the mnemonic is the only difference and the
// compiler cannot fold a non-type template arg into a string literal.
template <int Fmt>
__device__ __forceinline__ void mma_f8(float (&d)[4], const unsigned (&a)[4],
                                       const unsigned (&b)[2]) {
    if constexpr (Fmt == kFmtE4M3) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
              "r"(b[1]));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
              "r"(b[1]));
    }
}

// Shared-memory plane chunk index of (row, 16-byte k chunk kc) for BK bytes
// per row (BK/16 chunks per row). Each row's chunks stay contiguous inside its
// own 64-byte half-line so the adjacent-lane cp.async pair of a row coalesces
// into one 32-byte shared store, while the XOR spreads each ldsm m8n8 group
// (8 consecutive rows at one k chunk) over 8 distinct 16-byte bank groups.
//   BK == 64: chunk = row*4 + (kc ^ ((row>>1) & 3))   (bw_cpa13 D1, 1615 GB/s)
//   BK == 32: chunk = row*2 + (kc ^ ((row>>2) & 1))   (F8_PLANE2)
//             (legacy [khalf][row] plane when F8_PLANE2 == 0)
__device__ __forceinline__ constexpr int f8_plane_chunk(int row, int kc,
                                                         int bk_) {
    if (bk_ == 64) return row * 4 + (kc ^ ((row >> 1) & 3));
    if (F8_PLANE2 && bk_ == 32) return row * 2 + (kc ^ ((row >> 2) & 1));
    return kc * 128 + row;
}

// One fp8 x fp8 tile body. TB == 0: B is [K][N] (row-major, the exported
// layout), F8BK = 32, F8ST = F8STAGES; TB == 1: B is [N][K] (the checkpoint
// layout the s8x8 arm reads), F8BK = 64 / 3 stages (or 32 / F8STAGES for a K
// not divisible by 64).
template <int Fmt, int TB, int F8BK, int F8ST, int BM_, int WM_, int WN_,
          int WTM_, int WTN_, int BN_ = F8_BN>
__device__ __forceinline__ void gemm_f8x8_body(
    const unsigned char *__restrict__ A, const unsigned char *__restrict__ B,
    float *__restrict__ Ws, __half *__restrict__ C,
    const float *__restrict__ Sc, float ascale, int M, int N, int K,
    int KTP_arg, int KS, int l2swiz) {
    constexpr int MT_ = WTM_ / 16;
    constexpr int NT_ = WTN_ / 8;
    constexpr int NWARPS_ = WM_ * WN_;
    constexpr int F8SA_BYTES_T = BM_ * F8BK;
    constexpr int F8SB_BYTES_T = BN_ * F8BK;
    constexpr int F8SR_BYTES_T = F8BK * BN_; // TB==0 only
    static_assert(F8BK == 32 || F8_BPAIR, "F8BK == 64 needs the paired B ldsm");
    extern __shared__ char smem8[];
    unsigned char *sA = reinterpret_cast<unsigned char *>(smem8);
    unsigned char *sB = sA + (size_t)F8ST * F8SA_BYTES_T;
    unsigned char *sR = sB + (size_t)F8ST * F8SB_BYTES_T; // TB==0 only

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM_;
    const int wn = warp / WM_;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    int bm = blockIdx.y * BM_;
    int bn = blockIdx.x * BN_;
    if (l2swiz > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y;
        if (gN_ > (uint)l2swiz) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = (uint)l2swiz * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * (uint)l2swiz;
            const uint bandW_ = min((uint)l2swiz, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            bm = tm_ * BM_;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * BN_;
        }
    }
    int KTP, kt0;
    splitk_range(K, F8BK, KTP_arg, KS, KTP, kt0);
    const bool f8_tail = bm + BM_ > M;
    const int f8_rows_left = f8_tail ? (M - bm) : BM_;

    float acc[MT_][NT_][4];
    float seg[MT_][NT_][4];
#pragma unroll
    for (int i = 0; i < MT_; i++)
#pragma unroll
        for (int j = 0; j < NT_; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) {
                acc[i][j][r] = 0.f;
                seg[i][j][r] = 0.f;
            }

    constexpr int NTHREADS = NWARPS_ * 32;
    constexpr int A_CHUNKS = BM_ * F8BK / 16;   // 16-byte chunks per stage
    constexpr int R_CHUNKS = F8BK * BN_ / 16;
    constexpr int NW = BN_ / 16;                 // 16-byte words per k row
    constexpr int NWBITS = (NW == 4) ? 2 : (NW == 8) ? 3 : (NW == 16) ? 4 : 5;
    static_assert(A_CHUNKS % NTHREADS == 0, "A chunks must tile the CTA");
    static_assert(R_CHUNKS % NTHREADS == 0, "B chunks must tile the CTA");
    constexpr int A_ITERS = A_CHUNKS / NTHREADS;
    constexpr int R_ITERS = R_CHUNKS / NTHREADS;
    // Swizzled 16-byte chunk index of raw row kr, chunk nw (F8_SR_SWZ only).
    auto sr_chunk = [](int kr, int nw) -> int {
        const int rot = (nw >> 1) | ((nw & 1) << (NWBITS - 1));
        return kr * NW + (rot ^ ((kr >> 2) & (NW - 1)));
    };

    // Per-thread staging plan, hoisted out of the K loop: each thread owns
    // A_ITERS 16-byte A chunks and R_ITERS B chunks, with the global source
    // pointer (already offset to k-tile kt0) and the shared destination byte
    // offset fixed for the whole loop. issue() only advances the source
    // pointers by one k tile and adds the ring-buffer stage offset, so the
    // hot loop is a handful of LDGSTS with no loop guards, divisions, or
    // 64-bit address rebuilds. The old form (`for (idx = tid; idx < CHUNKS;
    // idx += NTHREADS)`) could not be collapsed by ptxas because tid's range
    // is unknown to it: it emitted four guarded paths with BSSY/BSYNC/BRA
    // around every copy and rebuilt the 64-bit address per chunk.
    const unsigned char *curA[A_ITERS];
    unsigned sA_off[A_ITERS];
    bool a_ok[A_ITERS];
#pragma unroll
    constexpr int CPR = F8BK / 16; // 16-byte chunks per row
    for (int i = 0; i < A_ITERS; i++) {
        const int idx = tid + i * NTHREADS;
        const int m = idx / CPR;     // row
        const int a_kh = idx % CPR;  // 16-byte k chunk within the row
        curA[i] = A + (size_t)(bm + m) * K + (size_t)kt0 * F8BK +
                  (size_t)a_kh * 16;
        sA_off[i] = (unsigned)(f8_plane_chunk(m, a_kh, F8BK) * 16);
        a_ok[i] = m < f8_rows_left;
    }
    const unsigned char *curB[R_ITERS];
    unsigned sB_off[R_ITERS];
    if constexpr (!(TB == 0 && F8_DIRECT_B)) {
#pragma unroll
        for (int i = 0; i < R_ITERS; i++) {
            const int idx = tid + i * NTHREADS;
            if constexpr (TB == 1) {
                const int n_ = idx / CPR;
                const int b_kh = idx % CPR;
                curB[i] = B + (size_t)(bn + n_) * K + (size_t)kt0 * F8BK +
                          (size_t)b_kh * 16;
                sB_off[i] = (unsigned)(f8_plane_chunk(n_, b_kh, F8BK) * 16);
            } else {
                // [K][N]: one 16-byte source chunk per (k row, n word). Staged
                // raw into sR[buf][k][n] and transposed into the plane later.
                const int kr = idx / NW;
                const int nw = idx % NW;
                curB[i] = B + (size_t)(kt0 * F8BK + kr) * N +
                          (size_t)bn + (size_t)nw * 16;
                int dst = idx;
                if constexpr (F8_SR_SWZ) dst = sr_chunk(kr, nw);
                sB_off[i] = (unsigned)(dst * 16);
            }
        }
    }
    const size_t kBStep = (size_t)F8BK * (TB == 1 ? (size_t)1 : (size_t)N);

    // The caller must issue the stages in increasing k-tile order (the
    // prologue and every loop arm below do), so each call advances the
    // running source pointers by exactly one k tile.
    auto issue = [&](int /*n*/, int buf) {
        const unsigned saA = smem_u32(sA) + (unsigned)buf * F8SA_BYTES_T;
        if (f8_tail) {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++) {
                if (a_ok[i]) cpa16_s(saA + sA_off[i], curA[i]);
                else sts128(saA + sA_off[i], make_uint4(0, 0, 0, 0));
            }
        } else {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16_s(saA + sA_off[i], curA[i]);
        }
        if constexpr (TB == 1) {
            const unsigned saB = smem_u32(sB) + (unsigned)buf * F8SB_BYTES_T;
#pragma unroll
            for (int i = 0; i < R_ITERS; i++)
                cpa16_s(saB + sB_off[i], curB[i]);
        } else if constexpr (!F8_DIRECT_B) {
            const unsigned saR = smem_u32(sR) + (unsigned)buf * F8SR_BYTES_T;
#pragma unroll
            for (int i = 0; i < R_ITERS; i++)
                cpa16_s(saR + sB_off[i], curB[i]);
        }
#pragma unroll
        for (int i = 0; i < A_ITERS; i++) curA[i] += F8BK;
        if constexpr (!(TB == 0 && F8_DIRECT_B)) {
#pragma unroll
            for (int i = 0; i < R_ITERS; i++) curB[i] += kBStep;
        }
    };

#pragma unroll
    for (int s = 0; s < F8ST - 1; s++) {
        if (s < KTP) issue(s, s);
        cpa_commit();
    }

    const int a_lane_row = lane & 15;
    const int a_lane_kh = lane >> 4;
    const int b_lane_n = lane & 7;
    const int b_lane_kh = (lane >> 3) & 1;

    // TB == 0: transpose the raw [F8BK][BN] stage into the plane
    // sB[khalf][n][16B]. Each thread writes 16 bytes: one k row contributes one
    // byte to each of 16 n columns, so a 4x4 byte transpose over a 4-k x 4-n
    // block with __byte_perm is the least-instruction form. The 256 raw chunks
    // are 4096 bytes = 1024 4-byte words; 128 threads -> 8 words each. Rather
    // than scatter bytes one at a time, each thread owns a (n4, k4) 4x4 block:
    // it reads four words (one per k in the block, at the same n-word) and
    // emits four words (one per n, at the same k-word). There are 32*8 such
    // 4x4 blocks (F8BK/4 x BN/4) and 128 threads -> 2 blocks per thread.
    // Per-thread transpose geometry (TB == 0): fixed for the whole K loop, so
    // the block-map arithmetic runs once in the kernel prologue instead of per
    // tile (ptxas otherwise re-derived kb/nb/jrot from tid inside every
    // iteration, as predicated SEL chains around the four STS).
    constexpr int NB4 = BN_ / 4;
    constexpr int NBLK = (F8BK / 4) * NB4;
    constexpr int TR_PER_T = NBLK / NTHREADS; // 1 for BK=32, 2 for BK=64 (BN=64)
    static_assert(TB != 0 || NBLK % NTHREADS == 0,
                  "transpose_b: whole 4x4 B blocks per thread");
    int tr_k0[TR_PER_T], tr_n0[TR_PER_T], tr_jrot[TR_PER_T];
    unsigned tr_roff[TR_PER_T], tr_base[TR_PER_T];
    if constexpr (TB == 0) {
#pragma unroll
        for (int b_ = 0; b_ < TR_PER_T; b_++) {
            int kb, nb;
            if constexpr (F8_TR_SWZ) {
                const int w_ = tid >> 5;
                const int l_ = tid & 31;
                if constexpr (NB4 == 32) {
                    const int kbhi = (w_ >> 2) & 1;
                    const int nbg = w_ & 3;
                    kb = kbhi * 4 + (l_ & 3);
                    nb = nbg * 8 + ((l_ >> 2) & 7);
                    tr_jrot[b_] = (l_ >> 3) & 3;
                } else if constexpr (F8BK == 64) {
                    // 16 kb x 16 nb over 128 threads: 2 blocks/thread.
                    // Warp w owns kb in {4w..4w+3}; lane bit 4 picks the
                    // kb pair, lane bits 0-3 pick nb groups (2 per lane).
                    kb = w_ * 4 + (l_ >> 4) * 2 + b_;
                    nb = (l_ & 15);
                    tr_jrot[b_] = (nb >> 1) & 3;
                } else {
                    kb = w_ * 2 + (l_ >> 4);
                    nb = l_ & 15;
                    tr_jrot[b_] = (nb >> 1) & 3;
                }
            } else {
                const int idx = tid + b_ * NTHREADS;
                kb = idx / NB4;
                nb = idx % NB4;
            }
            tr_k0[b_] = kb * 4;
            tr_n0[b_] = nb * 4;
            if constexpr (F8_SR_SWZ) {
                const int nw_ = nb >> 2;
                const int sub_ = (nb & 3) * 4;
                const int rot_ = (nw_ >> 1) | ((nw_ & 1) << (NWBITS - 1));
                tr_roff[b_] = (unsigned)((rot_ ^ (kb & (NW - 1))) * 16 + sub_);
            } else {
                tr_roff[b_] = (unsigned)tr_n0[b_];
            }
            tr_base[b_] = (unsigned)(f8_plane_chunk(tr_n0[b_], tr_k0[b_] >> 4, F8BK) * 16 +
                                     (tr_k0[b_] & 15));
        }
    }
    auto transpose_b = [&](int buf) {
        if constexpr (TB == 0) {
#pragma unroll
            for (int b_ = 0; b_ < TR_PER_T; b_++) {
                const unsigned char *dR =
                    sR + (size_t)buf * F8SR_BYTES_T + (size_t)tr_roff[b_];
                unsigned char *dB =
                    sB + (size_t)buf * F8SB_BYTES_T + (size_t)tr_base[b_];
                const size_t k0 = (size_t)tr_k0[b_];
                unsigned r0 = *reinterpret_cast<const unsigned *>(
                    dR + (k0 + 0) * BN_);
                unsigned r1 = *reinterpret_cast<const unsigned *>(
                    dR + (k0 + 1) * BN_);
                unsigned r2 = *reinterpret_cast<const unsigned *>(
                    dR + (k0 + 2) * BN_);
                unsigned r3 = *reinterpret_cast<const unsigned *>(
                    dR + (k0 + 3) * BN_);
                const unsigned t0 = __byte_perm(r0, r1, 0x5140);
                const unsigned t1 = __byte_perm(r2, r3, 0x5140);
                const unsigned o0 = __byte_perm(t0, t1, 0x5410);
                const unsigned o1 = __byte_perm(t0, t1, 0x7632);
                const unsigned t2 = __byte_perm(r0, r1, 0x7362);
                const unsigned t3 = __byte_perm(r2, r3, 0x7362);
                const unsigned o2 = __byte_perm(t2, t3, 0x5410);
                const unsigned o3 = __byte_perm(t2, t3, 0x7632);
                if constexpr (F8BK == 64) {
                    // BK=64 plane: row stride depends on (n>>1)&3, so derive
                    // each of the four row addresses from its XOR chunk.
                    const int kc = tr_k0[b_] >> 4;
                    const int ko = tr_k0[b_] & 15;
                    unsigned char *base = sB + (size_t)buf * F8SB_BYTES_T + ko;
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const int j = F8_TR_SWZ ? ((tr_jrot[b_] + q) & 3) : q;
                        const unsigned ov = (j == 0)   ? o0
                                            : (j == 1) ? o1
                                            : (j == 2) ? o2
                                                       : o3;
                        const int ch = f8_plane_chunk(tr_n0[b_] + j, kc, F8BK);
                        *reinterpret_cast<unsigned *>(base + (size_t)ch * 16) = ov;
                    }
                } else if constexpr (F8_TR_SWZ) {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const int j = (tr_jrot[b_] + q) & 3;
                        const unsigned ov = (j == 0)   ? o0
                                            : (j == 1) ? o1
                                            : (j == 2) ? o2
                                                       : o3;
                        *reinterpret_cast<unsigned *>(dB + (F8_PLANE2 ? 32 : 16) * j) =
                            ov;
                    }
                } else {
                    constexpr int TS = F8_PLANE2 ? 32 : 16;
                    *reinterpret_cast<unsigned *>(dB) = o0;
                    *reinterpret_cast<unsigned *>(dB + TS) = o1;
                    *reinterpret_cast<unsigned *>(dB + 2 * TS) = o2;
                    *reinterpret_cast<unsigned *>(dB + 3 * TS) = o3;
                }
            }
        }
    };

    // Lane-fixed part of the operand addresses: the ring-buffer stage offset
    // is the only per-tile term left inside compute().
    const int a_row_ = wm * WTM_ + a_lane_row;
    const int b_row_ = wn * WTN_ + b_lane_n;
    constexpr unsigned kPlaneRowBytes =
        (F8BK == 64) ? 64u : (F8_PLANE2 ? 32u : 16u);
    constexpr unsigned kARowStep = 16u * kPlaneRowBytes;
    constexpr unsigned kBRowStep = 16u * kPlaneRowBytes;
    constexpr int NSUB = F8BK / 32; // mma m16n8k32 sub-tiles per K tile
    unsigned a_lane_addr[NSUB], b_lane_addr[NSUB];
#pragma unroll
    for (int sk = 0; sk < NSUB; sk++) {
        const int akc = (F8BK == 64) ? (a_lane_kh + 2 * sk) : a_lane_kh;
        const int bkc = (F8BK == 64) ? (b_lane_kh + 2 * sk) : b_lane_kh;
        a_lane_addr[sk] = (unsigned)(f8_plane_chunk(a_row_, akc, F8BK) * 16);
        b_lane_addr[sk] = (unsigned)(f8_plane_chunk(b_row_, bkc, F8BK) * 16);
    }
    const unsigned b_lane_hi = ((lane >> 4) & 1) ? (8u * kPlaneRowBytes) : 0u;
    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * F8SA_BYTES_T);
        const unsigned oB = (unsigned)(buf * F8SB_BYTES_T);
#pragma unroll
        for (int sk = 0; sk < NSUB; sk++) {
            unsigned a[MT_][4], b[NT_][2];
#pragma unroll
            for (int mt = 0; mt < MT_; mt++) {
                const unsigned addr =
                    oA + a_lane_addr[sk] + (unsigned)(mt * kARowStep);
                ldsm_x4(a[mt], smem_u32(sA) + addr);
            }
            if constexpr (F8_BPAIR) {
                // B plane chunk (row, kc): ldsm_x4 (no .trans) reads four
                // b16x8x8 matrices: lane groups 0/1 = n8 group 2p k-half 0/1,
                // groups 2/3 = n8 group 2p+1 k-half 0/1 -- exactly the
                // {b0,b1} pair for nt=2p and nt=2p+1. Lanes 0-15 address
                // nt=2p, 16-31 nt=2p+1.
#pragma unroll
                for (int p = 0; p < NT_ / 2; p++) {
                    ldsm_x4(*reinterpret_cast<unsigned (*)[4]>(b[2 * p]),
                            smem_u32(sB) + oB + b_lane_addr[sk] +
                                (unsigned)(p * kBRowStep) + b_lane_hi);
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NT_; nt++) {
                    const unsigned addr =
                        oB + (unsigned)b_lane_kh * (BN_ * 16) +
                        (unsigned)(wn * WTN_ + nt * 8 + b_lane_n) * 16u;
                    ldsm_x2(b[nt], smem_u32(sB) + addr);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT_; mt++)
#pragma unroll
                for (int nt = 0; nt < NT_; nt++)
                    mma_f8<Fmt>(acc[mt][nt], a[mt], b[nt]);
        }
    };

    int buf = 0;
    int tiles_in_seg = 0;
    if constexpr (TB == 0 && F8_DIRECT_B) {
        // Direct global->register->plane B path: one barrier per tile.
        // Requires one 4x4 block per thread (F8ST >= 3 so the buffer
        // written for tile n+1 is not the one issue() targets).
        constexpr int NB4 = BN_ / 4;
        constexpr int NBLK = (F8BK / 4) * NB4;
        static_assert(NBLK == NTHREADS, "F8_DIRECT_B: one 4x4 B block/thread");
        static_assert(F8ST >= 3, "F8_DIRECT_B: needs >= 3 stages");
        const int kb = tid / NB4;                 // k/4
        const int nb_ = tid % NB4;                // n/4
        const int k0 = kb * 4, n0 = nb_ * 4;
        auto load_b = [&](int n, unsigned (&r)[4]) {
            const int kt = kt0 + n;
            const unsigned char *gB =
                B + (size_t)(kt * F8BK + k0) * N + (size_t)bn + n0;
            r[0] = *reinterpret_cast<const unsigned *>(gB);
            r[1] = *reinterpret_cast<const unsigned *>(gB + N);
            r[2] = *reinterpret_cast<const unsigned *>(gB + 2 * (size_t)N);
            r[3] = *reinterpret_cast<const unsigned *>(gB + 3 * (size_t)N);
        };
        auto store_b = [&](int buf_, const unsigned (&r)[4]) {
            unsigned char *dB = sB + (size_t)buf_ * F8SB_BYTES_T;
            const unsigned t0 = __byte_perm(r[0], r[1], 0x5140);
            const unsigned t1 = __byte_perm(r[2], r[3], 0x5140);
            const unsigned o0 = __byte_perm(t0, t1, 0x5410);
            const unsigned o1 = __byte_perm(t0, t1, 0x7632);
            const unsigned t2 = __byte_perm(r[0], r[1], 0x7362);
            const unsigned t3 = __byte_perm(r[2], r[3], 0x7362);
            const unsigned o2 = __byte_perm(t2, t3, 0x5410);
            const unsigned o3 = __byte_perm(t2, t3, 0x7632);
            const int kh = k0 >> 4;
            const int ko = k0 & 15;
            const size_t base = (size_t)kh * (BN_ * 16) +
                                (size_t)n0 * 16 + ko;
            *reinterpret_cast<unsigned *>(dB + base) = o0;
            *reinterpret_cast<unsigned *>(dB + base + 16) = o1;
            *reinterpret_cast<unsigned *>(dB + base + 32) = o2;
            *reinterpret_cast<unsigned *>(dB + base + 48) = o3;
        };
        unsigned rb[4];
        if (KTP > 0) {
            load_b(0, rb);
            store_b(0, rb);
        }
        for (int n = 0; n < KTP; n++) {
            cpa_wait<F8ST - 2>();
            __syncthreads();          // A[n] plane AND B[n] plane visible
            // Prefetch tile n+1's raw B blocks into registers while this
            // tile's QMMAs run; store them into the next plane buffer after
            // compute. With F8ST >= 3 that buffer was last read two tiles
            // ago (already separated by a barrier), so no second barrier is
            // needed.
            if (n + 1 < KTP) load_b(n + 1, rb);
            compute(buf);
            if (n + 1 < KTP) store_b((buf + 1) % F8ST, rb);
            if (++tiles_in_seg == FP8_SEG) {
#pragma unroll
                for (int i = 0; i < MT_; i++)
#pragma unroll
                    for (int j = 0; j < NT_; j++)
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            seg[i][j][r] += acc[i][j][r];
                            acc[i][j][r] = 0.f;
                        }
                tiles_in_seg = 0;
            }
            int nxt = n + F8ST - 1;
            if (nxt < KTP) issue(nxt, nxt % F8ST);
            cpa_commit();
            buf = (buf + 1) % F8ST;
        }
    } else if constexpr (TB == 0 && F8_PIPE_B && F8ST >= 4) {
        // for n in 0..KTP:
            //   cpa_wait<ST-3>(); __syncthreads();
            //   compute(buf);                       // QMMA on tile n
            //   transpose_b(buf_next);              // LDS/PRMT/STS for n+1
            //   issue(n+ST-1, ...); cpa_commit();   // cp.async for n+ST-1
            // buf_next = (buf+1)%ST was last READ by compute at tile n+1-ST,
            // and issue() never targets it (n+ST-1 mod ST != (buf+1) mod ST
            // for ST >= 3).
        static_assert(F8ST >= 4, "F8_PIPE_B needs >= 4 stages");
        if (KTP > 0) {
            cpa_wait<F8ST - 2>();   // group 0: raw B[0] + A[0]
            __syncthreads();
            transpose_b(0);
        }
        // Warps w and w+4 share a subpartition (w % 4), so the split must be
        // on bit 2 of the warp id for them to run opposite phases.
        const bool tr_first = F8_STAGGER && ((((F8_STAGGER == 1) ? warp
                                                 : (F8_STAGGER == 2)
                                                     ? (warp >> 2)
                                                     : (F8_STAGGER == 3)
                                                           ? (warp >> 1)
                                                           : (warp >> 3)) &
                                              1) != 0);
        for (int n = 0; n < KTP; n++) {
            cpa_wait<F8ST - 3>();   // groups n and n+1 complete
            __syncthreads();            // A[n], plane B[n], raw B[n+1] visible
            if constexpr (F8_EARLY_ISSUE) {
                const int nxt = n + F8ST - 1;
                if (nxt < KTP) issue(nxt, nxt % F8ST);
                cpa_commit();
            }
            if constexpr (F8_STAGGER) {
                if (tr_first) {
                    if (n + 1 < KTP) transpose_b((buf + 1) % F8ST);
                    compute(buf);
                } else {
                    compute(buf);
                    if (n + 1 < KTP) transpose_b((buf + 1) % F8ST);
                }
            } else {
                compute(buf);
                if (n + 1 < KTP) transpose_b((buf + 1) % F8ST);
            }
            if (++tiles_in_seg == FP8_SEG) {
#pragma unroll
                for (int i = 0; i < MT_; i++)
#pragma unroll
                    for (int j = 0; j < NT_; j++)
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            seg[i][j][r] += acc[i][j][r];
                            acc[i][j][r] = 0.f;
                        }
                tiles_in_seg = 0;
            }
            if constexpr (!F8_EARLY_ISSUE) {
                int nxt = n + F8ST - 1;
                if (nxt < KTP) issue(nxt, nxt % F8ST);
                cpa_commit();
            }
            buf = (buf + 1) % F8ST;
        }
    } else {
    for (int n = 0; n < KTP; n++) {
        cpa_wait<F8ST - 2>();
        __syncthreads();
        if constexpr (TB == 0) {
            transpose_b(buf);
            __syncthreads();
        } else if constexpr (F8_TB_EARLY) {
            // The stage (n+F8ST-1)%F8ST was last read by compute(n-1), which
            // finished before the barrier above, so issue its cp.async now and
            // let it overlap compute(n) -- a full extra tile time of latency for
            // the 64-byte-row loads.
            const int nxt = n + F8ST - 1;
            if (nxt < KTP) issue(nxt, nxt % F8ST);
            cpa_commit();
        }
        compute(buf);
        // Segmented fp32 flush: the MMA accumulator loses precision once its
        // magnitude passes ~2^13, so it is moved into the plain fp32 sum every
        // FP8_SEG K tiles and restarted from zero. BAR.SYNC is NOT needed: the
        // flush only touches this thread's own registers.
        if (++tiles_in_seg == FP8_SEG) {
#pragma unroll
            for (int i = 0; i < MT_; i++)
#pragma unroll
                for (int j = 0; j < NT_; j++)
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        seg[i][j][r] += acc[i][j][r];
                        acc[i][j][r] = 0.f;
                    }
            tiles_in_seg = 0;
        }
        if constexpr (!(TB == 1 && F8_TB_EARLY)) {
            int nxt = n + F8ST - 1;
            if (nxt < KTP) issue(nxt, nxt % F8ST);
            cpa_commit();
        }
        buf = (buf + 1) % F8ST;
    }
    }
    // Final flush: the tail of the last segment (and the whole sum when
    // FP8_SEG == 0, where the loop never flushed).
#pragma unroll
    for (int i = 0; i < MT_; i++)
#pragma unroll
        for (int j = 0; j < NT_; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) seg[i][j][r] += acc[i][j][r];

    if (KS > 1) {
        const int z = (int)blockIdx.z;
        float *W = Ws + (size_t)gridDim.x * gridDim.y;
        unsigned *cnt = reinterpret_cast<unsigned *>(Ws) +
                        blockIdx.y * gridDim.x + blockIdx.x;
        splitk_wait(cnt, z, tid);
        if (z == KS - 1) {
            splitk_plane_read_add<MT_, NT_, WTM_, WTN_>(
                W, N, bm, bn, wm, wn, gid, tig, f8_rows_left, seg);
        } else {
            splitk_plane_accumulate<MT_, NT_, WTM_, WTN_>(
                W, N, bm, bn, wm, wn, gid, tig, f8_rows_left, z, seg);
            splitk_release(cnt, z, KS, tid);
            return;
        }
    }
    // Epilogue. Two store strategies, both bit-identical to the scalar form:
    //   * 128x64 (BM_ == 128): land the C tile through the idle pipeline smem
    //     so each warp writes full 32 B sectors with 16-byte uint4 stores
    //     instead of 8 rows x 16 B partial sectors. Measured on b3 vs the
    //     packed-half2 direct store (interleaved, warm): 512^3 0.96x,
    //     1024^3 0.94-0.96x, 2048^3 0.96-0.97x, 4096^3 0.956-0.959x, both B
    //     walks; bit-identical output.
    //   * 64x64 (small-M/small-N shapes): direct packed-half2 stores, split
    //     on f8_tail so the aligned path has no row predicates and the tail
    //     loop skips threads with no valid rows. The smem staging measured
    //     mixed there (1.00-1.02x on tb0 small shapes, 0.98-1.00x on tb1), so
    //     the small geometry keeps the simpler path.
    // Each fragment row's two adjacent columns (col0 = tig*2, always even;
    // N % 64 == 0) are one packed half2 in C (F2FP.F16.F32.PACK_AB +
    // STG.E.U32). The scale stays two scalar loads (Sc may be a 4-byte-offset
    // slice; a float2 load measured only ~0.4-1% better at 1024^3 and 2%
    // worse at lm_head).
    if constexpr (BM_ == 128) {
        cpa_wait<0>();
        __syncthreads();
        constexpr int ST = BN_ + 8;      // 72 halfs = 144 B, 16 B aligned
        constexpr int CHUNKS = BN_ / 8;  // 16-byte chunks per row
        __half *sc = reinterpret_cast<__half *>(smem8);
#pragma unroll
        for (int nt = 0; nt < NT_; nt++) {
            const int lcol = wn * WTN_ + nt * 8 + tig * 2;
            const int col0 = bn + lcol;
            const float s0 = Sc[col0] * ascale;
            const float s1 = Sc[col0 + 1] * ascale;
#pragma unroll
            for (int mt = 0; mt < MT_; mt++) {
                const int lrow = wm * WTM_ + mt * 16 + gid;
                *reinterpret_cast<__half2 *>(sc + (size_t)lrow * ST + lcol) =
                    __floats2half2_rn(seg[mt][nt][0] * s0,
                                      seg[mt][nt][1] * s1);
                *reinterpret_cast<__half2 *>(
                    sc + (size_t)(lrow + 8) * ST + lcol) =
                    __floats2half2_rn(seg[mt][nt][2] * s0,
                                      seg[mt][nt][3] * s1);
            }
        }
        __syncthreads();
        const int valid_rows = f8_tail ? f8_rows_left : BM_;
        const int total = valid_rows * CHUNKS;
        for (int ci = tid; ci < total; ci += NWARPS_ * 32) {
            const int r = ci / CHUNKS;
            const int c8 = (ci % CHUNKS) * 8;
            __stcs(reinterpret_cast<uint4 *>(C + (size_t)(bm + r) * N +
                                             (bn + c8)),
                   *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
        }
    } else if (!f8_tail) {
        // Fast path (M a multiple of the tile): all rows valid, no predicates.
#pragma unroll
        for (int nt = 0; nt < NT_; nt++) {
            const int col0 = bn + wn * WTN_ + nt * 8 + tig * 2;
            const float s0 = Sc[col0] * ascale;
            const float s1 = Sc[col0 + 1] * ascale;
#pragma unroll
            for (int mt = 0; mt < MT_; mt++) {
                const int row0 = bm + wm * WTM_ + mt * 16 + gid;
                __half2 *p0 =
                    reinterpret_cast<__half2 *>(C + (size_t)row0 * N + col0);
                __half2 *p1 = reinterpret_cast<__half2 *>(
                    C + (size_t)(row0 + 8) * N + col0);
                *p0 = __floats2half2_rn(seg[mt][nt][0] * s0,
                                        seg[mt][nt][1] * s1);
                *p1 = __floats2half2_rn(seg[mt][nt][2] * s0,
                                        seg[mt][nt][3] * s1);
            }
        }
    } else {
        // Tail path: guard per row, and skip threads with no valid rows.
#pragma unroll
        for (int mt = 0; mt < MT_; mt++) {
            const int r = wm * WTM_ + mt * 16 + gid;
            const bool r0_ok = r < f8_rows_left;
            const bool r1_ok = r + 8 < f8_rows_left;
            if (!r0_ok && !r1_ok) continue;
            const int row0 = bm + r;
#pragma unroll
            for (int nt = 0; nt < NT_; nt++) {
                const int col0 = bn + wn * WTN_ + nt * 8 + tig * 2;
                const float s0 = Sc[col0] * ascale;
                const float s1 = Sc[col0 + 1] * ascale;
                if (r0_ok)
                    *reinterpret_cast<__half2 *>(C + (size_t)row0 * N + col0) =
                        __floats2half2_rn(seg[mt][nt][0] * s0,
                                          seg[mt][nt][1] * s1);
                if (r1_ok)
                    *reinterpret_cast<__half2 *>(
                        C + (size_t)(row0 + 8) * N + col0) =
                        __floats2half2_rn(seg[mt][nt][2] * s0,
                                          seg[mt][nt][3] * s1);
            }
        }
    }
    if (KS > 1)
        splitk_release(reinterpret_cast<unsigned *>(Ws) +
                           blockIdx.y * gridDim.x + blockIdx.x,
                       (int)blockIdx.z, KS, tid);
}

// fp8 x fp8 entries. A is fp8 [M][K], B fp8 [K][N] (transB=0) or [N][K]
// (transB=1), Sc the per-column weight scale, ascale the per-tensor activation
// scale by value. 12 params -- the same list as vkop_gemm_s8x8_swz.
//
// The 128x64 entries take both K walks (BK=64 when K % 64 == 0, else BK=32).
// The *_64_swz entries are the 64x64 tile geometry (select only when
// gemm_f8x8_use64 is true, which also requires K % 64 == 0, so those entries
// only compile the BK=64 walk). Keeping the geometry in separate entries is
// what lets ptxas allocate the 64x64 path ~126/147 registers instead of
// inheriting the 128x64 path's 205/225 -- 2 CTAs/SM of 128x64 and 3 CTAs/SM
// of 64x64 on b3's 100 KiB shared memory.
#define F8_BODY_ARGS                                                           \
    A, B, Ws, C, Sc, ascale, M, N, K, KTP, KS, l2swiz
#define F8_ENTRY_GEOM(NAME, FMT, TB, BM, WM, WN, WTM, WTN)                     \
    extern "C" __global__ void __launch_bounds__((WM * WN) * 32, F8_MINBLK)    \
        NAME(const unsigned char *__restrict__ A,                              \
             const unsigned char *__restrict__ B, float *__restrict__ Ws,      \
             __half *__restrict__ C, const float *__restrict__ Sc,             \
             float ascale, int M, int N, int K, int KTP, int KS, int l2swiz) { \
        if constexpr (TB == 1) {                                               \
            if (K % F8_TB_BK == 0)                                             \
                gemm_f8x8_body<FMT, 1, F8_TB_BK, F8_TB_STAGES, BM, WM, WN,     \
                               WTM, WTN>(F8_BODY_ARGS);                        \
            else                                                               \
                gemm_f8x8_body<FMT, 1, 32, F8STAGES, BM, WM, WN, WTM, WTN>(    \
                    F8_BODY_ARGS);                                             \
        } else {                                                               \
            if (K % 64 == 0)                                                   \
                gemm_f8x8_body<FMT, 0, 64, 3, BM, WM, WN, WTM, WTN>(           \
                    F8_BODY_ARGS);                                             \
            else                                                               \
                gemm_f8x8_body<FMT, 0, 32, F8STAGES, BM, WM, WN, WTM, WTN>(    \
                    F8_BODY_ARGS);                                             \
        }                                                                      \
    }
// 64x64 geometry entries: K % 64 == 0 only (the host rule guarantees it).
#define F8_ENTRY64(NAME, FMT, TB)                                              \
    extern "C" __global__ void __launch_bounds__(F8_WARPS * 32, F8_MINBLK)      \
        NAME(const unsigned char *__restrict__ A,                              \
             const unsigned char *__restrict__ B, float *__restrict__ Ws,      \
             __half *__restrict__ C, const float *__restrict__ Sc,             \
             float ascale, int M, int N, int K, int KTP, int KS, int l2swiz) { \
        gemm_f8x8_body<FMT, TB, 64, (TB == 1 ? F8_TB_STAGES : 3), 64, 2, 2,    \
                       32, 32>(F8_BODY_ARGS);                                 \
    }
F8_ENTRY_GEOM(vkop_gemm_e4m3x8_swz, kFmtE4M3, 0, F8_BM, F8_WM, F8_WN, F8_WTM, F8_WTN)
F8_ENTRY_GEOM(vkop_gemm_e4m3x8_tb_swz, kFmtE4M3, 1, F8_BM, F8_WM, F8_WN, F8_WTM, F8_WTN)
F8_ENTRY_GEOM(vkop_gemm_e5m2x8_swz, kFmtE5M2, 0, F8_BM, F8_WM, F8_WN, F8_WTM, F8_WTN)
F8_ENTRY_GEOM(vkop_gemm_e5m2x8_tb_swz, kFmtE5M2, 1, F8_BM, F8_WM, F8_WN, F8_WTM, F8_WTN)
F8_ENTRY64(vkop_gemm_e4m3x8_64_swz, kFmtE4M3, 0)
F8_ENTRY64(vkop_gemm_e4m3x8_tb_64_swz, kFmtE4M3, 1)
F8_ENTRY64(vkop_gemm_e5m2x8_64_swz, kFmtE5M2, 0)
F8_ENTRY64(vkop_gemm_e5m2x8_tb_64_swz, kFmtE5M2, 1)

// ===========================================================================
// fp8 x fp8 with bf16 activation/output and per-ROW activation scales
// (--matmul-quant fp8row448, ops/Matmul.hpp try_cuda + core/CudaBridge.cpp
// gemm_f8x8_bf16_fallback).
//
// Same 128x64 [K][N] tile and K loop as gemm_f8x8_body, but:
//   * A is the E4M3 byte scratch produced by vkop_gemm_f8_quant_rows from the
//     bf16 activation, and its per-row scales live in RowSc[M];
//   * C is bf16; the epilogue computes acc * (Sc[col] * RowSc[row]);
//   * SWIGLU folds gate/up octets in the epilogue: acc * (Sc[col] * RowSc[row])
//     is the bf16 fc1 output of the unfused chain, so both g and u are rounded
//     to bf16 before silu(g) * u (matching the unfused bf16 reference).
// 12 params: A, B, Ws, C, Sc, RowSc, M, N, K, KTP, KS, l2swiz.
template <int F8BK, int F8ST, int BM_, int WM_, int WN_, int WTM_, int WTN_,
          bool SWIGLU, int BN_ = F8_BN>
__device__ __forceinline__ void gemm_f8x8_row_body(
    const unsigned char *__restrict__ A, const unsigned char *__restrict__ B,
    float *__restrict__ Ws, __nv_bfloat16 *__restrict__ C,
    const float *__restrict__ Sc, const float *__restrict__ RowSc, int M,
    int N, int K, int KTP_arg, int KS, int l2swiz) {
    constexpr int MT_ = WTM_ / 16;
    constexpr int NT_ = WTN_ / 8;
    constexpr int NWARPS_ = WM_ * WN_;
    constexpr int F8SA_BYTES_T = BM_ * F8BK;
    constexpr int F8SB_BYTES_T = BN_ * F8BK;
    constexpr int F8SR_BYTES_T = F8BK * BN_;
    static_assert(BM_ == 128, "row-quant arm uses the 128x64 tile");
    static_assert(F8BK == 32 || F8_BPAIR, "F8BK == 64 needs the paired B ldsm");
    extern __shared__ char smem8[];
    unsigned char *sA = reinterpret_cast<unsigned char *>(smem8);
    unsigned char *sB = sA + (size_t)F8ST * F8SA_BYTES_T;
    unsigned char *sR = sB + (size_t)F8ST * F8SB_BYTES_T;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM_;
    const int wn = warp / WM_;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    int bm = blockIdx.y * BM_;
    int bn = blockIdx.x * BN_;
    if (l2swiz > 0) {
        const uint gN_ = gridDim.x, gM_ = gridDim.y;
        if (gN_ > (uint)l2swiz) {
            const uint lin_ = blockIdx.y * gN_ + blockIdx.x;
            const uint bandSz_ = (uint)l2swiz * gM_;
            const uint band_ = lin_ / bandSz_;
            const uint bandN0_ = band_ * (uint)l2swiz;
            const uint bandW_ = min((uint)l2swiz, gN_ - bandN0_);
            const uint idx_ = lin_ - band_ * bandSz_;
            const uint tm_ = idx_ / bandW_;
            bm = tm_ * BM_;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * BN_;
        }
    }
    int KTP, kt0;
    splitk_range(K, F8BK, KTP_arg, KS, KTP, kt0);
    const bool f8_tail = bm + BM_ > M;
    const int f8_rows_left = f8_tail ? (M - bm) : BM_;

    float acc[MT_][NT_][4];
    float seg[MT_][NT_][4];
#pragma unroll
    for (int i = 0; i < MT_; i++)
#pragma unroll
        for (int j = 0; j < NT_; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) {
                acc[i][j][r] = 0.f;
                seg[i][j][r] = 0.f;
            }

    constexpr int NTHREADS = NWARPS_ * 32;
    constexpr int A_CHUNKS = BM_ * F8BK / 16;
    constexpr int R_CHUNKS = F8BK * BN_ / 16;
    constexpr int NW = BN_ / 16;
    constexpr int NWBITS = (NW == 4) ? 2 : (NW == 8) ? 3 : (NW == 16) ? 4 : 5;
    static_assert(A_CHUNKS % NTHREADS == 0, "A chunks must tile the CTA");
    static_assert(R_CHUNKS % NTHREADS == 0, "B chunks must tile the CTA");
    constexpr int A_ITERS = A_CHUNKS / NTHREADS;
    constexpr int R_ITERS = R_CHUNKS / NTHREADS;
    auto sr_chunk = [](int kr, int nw) -> int {
        const int rot = (nw >> 1) | ((nw & 1) << (NWBITS - 1));
        return kr * NW + (rot ^ ((kr >> 2) & (NW - 1)));
    };

    const unsigned char *curA[A_ITERS];
    unsigned sA_off[A_ITERS];
    bool a_ok[A_ITERS];
#pragma unroll
    constexpr int CPR = F8BK / 16;
    for (int i = 0; i < A_ITERS; i++) {
        const int idx = tid + i * NTHREADS;
        const int m = idx / CPR;
        const int a_kh = idx % CPR;
        curA[i] = A + (size_t)(bm + m) * K + (size_t)kt0 * F8BK +
                  (size_t)a_kh * 16;
        sA_off[i] = (unsigned)(f8_plane_chunk(m, a_kh, F8BK) * 16);
        a_ok[i] = m < f8_rows_left;
    }
    const unsigned char *curB[R_ITERS];
    unsigned sB_off[R_ITERS];
    if constexpr (!F8_DIRECT_B) {
#pragma unroll
        for (int i = 0; i < R_ITERS; i++) {
            const int idx = tid + i * NTHREADS;
            const int kr = idx / NW;
            const int nw = idx % NW;
            curB[i] = B + (size_t)(kt0 * F8BK + kr) * N +
                      (size_t)bn + (size_t)nw * 16;
            int dst = idx;
            if constexpr (F8_SR_SWZ) dst = sr_chunk(kr, nw);
            sB_off[i] = (unsigned)(dst * 16);
        }
    }
    const size_t kBStep = (size_t)F8BK * (size_t)N;

    auto issue = [&](int /*n*/, int buf) {
        const unsigned saA = smem_u32(sA) + (unsigned)buf * F8SA_BYTES_T;
        if (f8_tail) {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++) {
                if (a_ok[i]) cpa16_s(saA + sA_off[i], curA[i]);
                else sts128(saA + sA_off[i], make_uint4(0, 0, 0, 0));
            }
        } else {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16_s(saA + sA_off[i], curA[i]);
        }
        if constexpr (!F8_DIRECT_B) {
            const unsigned saR = smem_u32(sR) + (unsigned)buf * F8SR_BYTES_T;
#pragma unroll
            for (int i = 0; i < R_ITERS; i++)
                cpa16_s(saR + sB_off[i], curB[i]);
        }
#pragma unroll
        for (int i = 0; i < A_ITERS; i++) curA[i] += F8BK;
        if constexpr (!F8_DIRECT_B) {
#pragma unroll
            for (int i = 0; i < R_ITERS; i++) curB[i] += kBStep;
        }
    };

#pragma unroll
    for (int s = 0; s < F8ST - 1; s++) {
        if (s < KTP) issue(s, s);
        cpa_commit();
    }

    const int a_lane_row = lane & 15;
    const int a_lane_kh = lane >> 4;
    const int b_lane_n = lane & 7;
    const int b_lane_kh = (lane >> 3) & 1;

    constexpr int NB4 = BN_ / 4;
    constexpr int NBLK = (F8BK / 4) * NB4;
    constexpr int TR_PER_T = NBLK / NTHREADS;
    static_assert(NBLK % NTHREADS == 0,
                  "transpose_b: whole 4x4 B blocks per thread");
    int tr_k0[TR_PER_T], tr_n0[TR_PER_T], tr_jrot[TR_PER_T];
    unsigned tr_roff[TR_PER_T], tr_base[TR_PER_T];
#pragma unroll
    for (int b_ = 0; b_ < TR_PER_T; b_++) {
        int kb, nb;
        if constexpr (F8_TR_SWZ) {
            const int w_ = tid >> 5;
            const int l_ = tid & 31;
            if constexpr (NB4 == 32) {
                const int kbhi = (w_ >> 2) & 1;
                const int nbg = w_ & 3;
                kb = kbhi * 4 + (l_ & 3);
                nb = nbg * 8 + ((l_ >> 2) & 7);
                tr_jrot[b_] = (l_ >> 3) & 3;
            } else if constexpr (F8BK == 64) {
                kb = w_ * 4 + (l_ >> 4) * 2 + b_;
                nb = (l_ & 15);
                tr_jrot[b_] = (nb >> 1) & 3;
            } else {
                kb = w_ * 2 + (l_ >> 4);
                nb = l_ & 15;
                tr_jrot[b_] = (nb >> 1) & 3;
            }
        } else {
            const int idx = tid + b_ * NTHREADS;
            kb = idx / NB4;
            nb = idx % NB4;
        }
        tr_k0[b_] = kb * 4;
        tr_n0[b_] = nb * 4;
        if constexpr (F8_SR_SWZ) {
            const int nw_ = nb >> 2;
            const int sub_ = (nb & 3) * 4;
            const int rot_ = (nw_ >> 1) | ((nw_ & 1) << (NWBITS - 1));
            tr_roff[b_] = (unsigned)((rot_ ^ (kb & (NW - 1))) * 16 + sub_);
        } else {
            tr_roff[b_] = (unsigned)tr_n0[b_];
        }
        tr_base[b_] = (unsigned)(f8_plane_chunk(tr_n0[b_], tr_k0[b_] >> 4, F8BK) * 16 +
                                 (tr_k0[b_] & 15));
    }
    auto transpose_b = [&](int buf) {
#pragma unroll
        for (int b_ = 0; b_ < TR_PER_T; b_++) {
            const unsigned char *dR =
                sR + (size_t)buf * F8SR_BYTES_T + (size_t)tr_roff[b_];
            unsigned char *dB =
                sB + (size_t)buf * F8SB_BYTES_T + (size_t)tr_base[b_];
            const size_t k0 = (size_t)tr_k0[b_];
            unsigned r0 = *reinterpret_cast<const unsigned *>(
                dR + (k0 + 0) * BN_);
            unsigned r1 = *reinterpret_cast<const unsigned *>(
                dR + (k0 + 1) * BN_);
            unsigned r2 = *reinterpret_cast<const unsigned *>(
                dR + (k0 + 2) * BN_);
            unsigned r3 = *reinterpret_cast<const unsigned *>(
                dR + (k0 + 3) * BN_);
            const unsigned t0 = __byte_perm(r0, r1, 0x5140);
            const unsigned t1 = __byte_perm(r2, r3, 0x5140);
            const unsigned o0 = __byte_perm(t0, t1, 0x5410);
            const unsigned o1 = __byte_perm(t0, t1, 0x7632);
            const unsigned t2 = __byte_perm(r0, r1, 0x7362);
            const unsigned t3 = __byte_perm(r2, r3, 0x7362);
            const unsigned o2 = __byte_perm(t2, t3, 0x5410);
            const unsigned o3 = __byte_perm(t2, t3, 0x7632);
            if constexpr (F8BK == 64) {
                const int kc = tr_k0[b_] >> 4;
                const int ko = tr_k0[b_] & 15;
                unsigned char *base = sB + (size_t)buf * F8SB_BYTES_T + ko;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int j = F8_TR_SWZ ? ((tr_jrot[b_] + q) & 3) : q;
                    const unsigned ov = (j == 0)   ? o0
                                        : (j == 1) ? o1
                                        : (j == 2) ? o2
                                                   : o3;
                    const int ch = f8_plane_chunk(tr_n0[b_] + j, kc, F8BK);
                    *reinterpret_cast<unsigned *>(base + (size_t)ch * 16) = ov;
                }
            } else if constexpr (F8_TR_SWZ) {
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int j = (tr_jrot[b_] + q) & 3;
                    const unsigned ov = (j == 0)   ? o0
                                        : (j == 1) ? o1
                                        : (j == 2) ? o2
                                                   : o3;
                    *reinterpret_cast<unsigned *>(dB + (F8_PLANE2 ? 32 : 16) * j) =
                        ov;
                }
            } else {
                constexpr int TS = F8_PLANE2 ? 32 : 16;
                *reinterpret_cast<unsigned *>(dB) = o0;
                *reinterpret_cast<unsigned *>(dB + TS) = o1;
                *reinterpret_cast<unsigned *>(dB + 2 * TS) = o2;
                *reinterpret_cast<unsigned *>(dB + 3 * TS) = o3;
            }
        }
    };

    const int a_row_ = wm * WTM_ + a_lane_row;
    const int b_row_ = wn * WTN_ + b_lane_n;
    constexpr unsigned kPlaneRowBytes =
        (F8BK == 64) ? 64u : (F8_PLANE2 ? 32u : 16u);
    constexpr unsigned kARowStep = 16u * kPlaneRowBytes;
    constexpr unsigned kBRowStep = 16u * kPlaneRowBytes;
    constexpr int NSUB = F8BK / 32;
    unsigned a_lane_addr[NSUB], b_lane_addr[NSUB];
#pragma unroll
    for (int sk = 0; sk < NSUB; sk++) {
        const int akc = (F8BK == 64) ? (a_lane_kh + 2 * sk) : a_lane_kh;
        const int bkc = (F8BK == 64) ? (b_lane_kh + 2 * sk) : b_lane_kh;
        a_lane_addr[sk] = (unsigned)(f8_plane_chunk(a_row_, akc, F8BK) * 16);
        b_lane_addr[sk] = (unsigned)(f8_plane_chunk(b_row_, bkc, F8BK) * 16);
    }
    const unsigned b_lane_hi = ((lane >> 4) & 1) ? (8u * kPlaneRowBytes) : 0u;
    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * F8SA_BYTES_T);
        const unsigned oB = (unsigned)(buf * F8SB_BYTES_T);
#pragma unroll
        for (int sk = 0; sk < NSUB; sk++) {
            unsigned a[MT_][4], b[NT_][2];
#pragma unroll
            for (int mt = 0; mt < MT_; mt++) {
                const unsigned addr =
                    oA + a_lane_addr[sk] + (unsigned)(mt * kARowStep);
                ldsm_x4(a[mt], smem_u32(sA) + addr);
            }
            if constexpr (F8_BPAIR) {
#pragma unroll
                for (int p = 0; p < NT_ / 2; p++) {
                    ldsm_x4(*reinterpret_cast<unsigned (*)[4]>(b[2 * p]),
                            smem_u32(sB) + oB + b_lane_addr[sk] +
                                (unsigned)(p * kBRowStep) + b_lane_hi);
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NT_; nt++) {
                    const unsigned addr =
                        oB + (unsigned)b_lane_kh * (BN_ * 16) +
                        (unsigned)(wn * WTN_ + nt * 8 + b_lane_n) * 16u;
                    ldsm_x2(b[nt], smem_u32(sB) + addr);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT_; mt++)
#pragma unroll
                for (int nt = 0; nt < NT_; nt++)
                    mma_f8<kFmtE4M3>(acc[mt][nt], a[mt], b[nt]);
        }
    };

    int buf = 0;
    int tiles_in_seg = 0;
    if constexpr (F8_DIRECT_B) {
        constexpr int NB4_ = BN_ / 4;
        constexpr int NBLK_ = (F8BK / 4) * NB4_;
        static_assert(NBLK_ == NTHREADS, "F8_DIRECT_B: one 4x4 B block/thread");
        static_assert(F8ST >= 3, "F8_DIRECT_B: needs >= 3 stages");
        const int kb = tid / NB4_;
        const int nb_ = tid % NB4_;
        const int k0 = kb * 4, n0 = nb_ * 4;
        auto load_b = [&](int n, unsigned (&r)[4]) {
            const int kt = kt0 + n;
            const unsigned char *gB =
                B + (size_t)(kt * F8BK + k0) * N + (size_t)bn + n0;
            r[0] = *reinterpret_cast<const unsigned *>(gB);
            r[1] = *reinterpret_cast<const unsigned *>(gB + N);
            r[2] = *reinterpret_cast<const unsigned *>(gB + 2 * (size_t)N);
            r[3] = *reinterpret_cast<const unsigned *>(gB + 3 * (size_t)N);
        };
        auto store_b = [&](int buf_, const unsigned (&r)[4]) {
            unsigned char *dB = sB + (size_t)buf_ * F8SB_BYTES_T;
            const unsigned t0 = __byte_perm(r[0], r[1], 0x5140);
            const unsigned t1 = __byte_perm(r[2], r[3], 0x5140);
            const unsigned o0 = __byte_perm(t0, t1, 0x5410);
            const unsigned o1 = __byte_perm(t0, t1, 0x7632);
            const unsigned t2 = __byte_perm(r[0], r[1], 0x7362);
            const unsigned t3 = __byte_perm(r[2], r[3], 0x7362);
            const unsigned o2 = __byte_perm(t2, t3, 0x5410);
            const unsigned o3 = __byte_perm(t2, t3, 0x7632);
            const int kh = k0 >> 4;
            const int ko = k0 & 15;
            const size_t base = (size_t)kh * (BN_ * 16) +
                                (size_t)n0 * 16 + ko;
            *reinterpret_cast<unsigned *>(dB + base) = o0;
            *reinterpret_cast<unsigned *>(dB + base + 16) = o1;
            *reinterpret_cast<unsigned *>(dB + base + 32) = o2;
            *reinterpret_cast<unsigned *>(dB + base + 48) = o3;
        };
        unsigned rb[4];
        if (KTP > 0) {
            load_b(0, rb);
            store_b(0, rb);
        }
        for (int n = 0; n < KTP; n++) {
            cpa_wait<F8ST - 2>();
            __syncthreads();
            if (n + 1 < KTP) load_b(n + 1, rb);
            compute(buf);
            if (n + 1 < KTP) store_b((buf + 1) % F8ST, rb);
            if (++tiles_in_seg == FP8_SEG) {
#pragma unroll
                for (int i = 0; i < MT_; i++)
#pragma unroll
                    for (int j = 0; j < NT_; j++)
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            seg[i][j][r] += acc[i][j][r];
                            acc[i][j][r] = 0.f;
                        }
                tiles_in_seg = 0;
            }
            int nxt = n + F8ST - 1;
            if (nxt < KTP) issue(nxt, nxt % F8ST);
            cpa_commit();
            buf = (buf + 1) % F8ST;
        }
    } else if constexpr (F8_PIPE_B && F8ST >= 4) {
        static_assert(F8ST >= 4, "F8_PIPE_B needs >= 4 stages");
        if (KTP > 0) {
            cpa_wait<F8ST - 2>();
            __syncthreads();
            transpose_b(0);
        }
        const bool tr_first = F8_STAGGER && ((((F8_STAGGER == 1) ? warp
                                                 : (F8_STAGGER == 2)
                                                     ? (warp >> 2)
                                                     : (F8_STAGGER == 3)
                                                           ? (warp >> 1)
                                                           : (warp >> 3)) &
                                              1) != 0);
        for (int n = 0; n < KTP; n++) {
            cpa_wait<F8ST - 3>();
            __syncthreads();
            if constexpr (F8_EARLY_ISSUE) {
                const int nxt = n + F8ST - 1;
                if (nxt < KTP) issue(nxt, nxt % F8ST);
                cpa_commit();
            }
            if constexpr (F8_STAGGER) {
                if (tr_first) {
                    if (n + 1 < KTP) transpose_b((buf + 1) % F8ST);
                    compute(buf);
                } else {
                    compute(buf);
                    if (n + 1 < KTP) transpose_b((buf + 1) % F8ST);
                }
            } else {
                compute(buf);
                if (n + 1 < KTP) transpose_b((buf + 1) % F8ST);
            }
            if (++tiles_in_seg == FP8_SEG) {
#pragma unroll
                for (int i = 0; i < MT_; i++)
#pragma unroll
                    for (int j = 0; j < NT_; j++)
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            seg[i][j][r] += acc[i][j][r];
                            acc[i][j][r] = 0.f;
                        }
                tiles_in_seg = 0;
            }
            if constexpr (!F8_EARLY_ISSUE) {
                int nxt = n + F8ST - 1;
                if (nxt < KTP) issue(nxt, nxt % F8ST);
                cpa_commit();
            }
            buf = (buf + 1) % F8ST;
        }
    } else {
        for (int n = 0; n < KTP; n++) {
            cpa_wait<F8ST - 2>();
            __syncthreads();
            transpose_b(buf);
            __syncthreads();
            compute(buf);
            if (++tiles_in_seg == FP8_SEG) {
#pragma unroll
                for (int i = 0; i < MT_; i++)
#pragma unroll
                    for (int j = 0; j < NT_; j++)
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            seg[i][j][r] += acc[i][j][r];
                            acc[i][j][r] = 0.f;
                        }
                tiles_in_seg = 0;
            }
            int nxt = n + F8ST - 1;
            if (nxt < KTP) issue(nxt, nxt % F8ST);
            cpa_commit();
            buf = (buf + 1) % F8ST;
        }
    }
#pragma unroll
    for (int i = 0; i < MT_; i++)
#pragma unroll
        for (int j = 0; j < NT_; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) seg[i][j][r] += acc[i][j][r];

    if (KS > 1) {
        const int z = (int)blockIdx.z;
        float *W = Ws + (size_t)gridDim.x * gridDim.y;
        unsigned *cnt = reinterpret_cast<unsigned *>(Ws) +
                        blockIdx.y * gridDim.x + blockIdx.x;
        splitk_wait(cnt, z, tid);
        if (z == KS - 1) {
            splitk_plane_read_add<MT_, NT_, WTM_, WTN_>(
                W, N, bm, bn, wm, wn, gid, tig, f8_rows_left, seg);
        } else {
            splitk_plane_accumulate<MT_, NT_, WTM_, WTN_>(
                W, N, bm, bn, wm, wn, gid, tig, f8_rows_left, z, seg);
            splitk_release(cnt, z, KS, tid);
            return;
        }
    }
    cpa_wait<0>();
    __syncthreads();
    const int valid_rows = f8_tail ? f8_rows_left : BM_;
    const int out_cols = SWIGLU ? (N / 2) : N;
    if constexpr (SWIGLU) {
        constexpr int ST = BN_ / 2 + 8;
        constexpr int CHUNKS = BN_ / 16;
        __nv_bfloat16 *sc = reinterpret_cast<__nv_bfloat16 *>(smem8);
        auto round_act = [](float v) -> float {
            return __bfloat162float(__float2bfloat16(v));
        };
        // __fdividef, not IEEE `/`: the denominator is >= 1, and the operands
        // are already bf16-rounded. Checked over the 65536 bf16 g values: 192
        // of 4.18M (g, u) products differ by 1 bf16 ulp vs exact `/`, and
        // wide-range end-to-end outputs are bit-identical. Saves ~18 ms (~8%)
        // on the gate/up shape vs the IEEE divide sequence.
        // Caveat: CUDA documents the fast divide as returning 0 for
        // 2^126 < |y| < 2^128, and 1 + expf(-g) reaches that band for
        // g <~ -87.3, where exact silu is ~1e-36 -- a normal bf16, so the
        // per-value claim above does not cover that tail. It cannot matter:
        // the product with u is ~1e-36 and is summed in fp32 with terms of
        // order 1, so the output bf16 is unchanged.
        auto silu = [](float g) { return __fdividef(g, 1.0f + expf(-g)); };
#pragma unroll
        for (int mt = 0; mt < MT_; mt++)
#pragma unroll
            for (int nt = 0; nt < NT_; nt++) {
                const int lr = wm * WTM_ + mt * 16 + gid;
                const int rr0 = lr < f8_rows_left ? lr : f8_rows_left - 1;
                const int rr1 =
                    lr + 8 < f8_rows_left ? lr + 8 : f8_rows_left - 1;
                const float rs0 = RowSc[bm + rr0];
                const float rs1 = RowSc[bm + rr1];
                const int col0 = bn + wn * WTN_ + nt * 8 + tig * 2;
                const float cs0 = Sc[col0], cs1 = Sc[col0 + 1];
                const float g0 = seg[mt][nt][0] * (cs0 * rs0);
                const float g1 = seg[mt][nt][1] * (cs1 * rs0);
                const float g2 = seg[mt][nt][2] * (cs0 * rs1);
                const float g3 = seg[mt][nt][3] * (cs1 * rs1);
                const float u0 = __shfl_xor_sync(0xffffffffu, g0, 2);
                const float u1 = __shfl_xor_sync(0xffffffffu, g1, 2);
                const float u2 = __shfl_xor_sync(0xffffffffu, g2, 2);
                const float u3 = __shfl_xor_sync(0xffffffffu, g3, 2);
                const int lc = (wn * WTN_ + nt * 8) / 2 + tig * 2;
                if (tig < 2) {
                    *reinterpret_cast<__nv_bfloat162 *>(
                        sc + (size_t)lr * ST + lc) =
                        __floats2bfloat162_rn(
                            silu(round_act(g0)) * round_act(u0),
                            silu(round_act(g1)) * round_act(u1));
                    *reinterpret_cast<__nv_bfloat162 *>(
                        sc + (size_t)(lr + 8) * ST + lc) =
                        __floats2bfloat162_rn(
                            silu(round_act(g2)) * round_act(u2),
                            silu(round_act(g3)) * round_act(u3));
                }
            }
        __syncthreads();
        const int total = valid_rows * CHUNKS;
        for (int ci = tid; ci < total; ci += NWARPS_ * 32) {
            const int r = ci / CHUNKS;
            const int c8 = (ci % CHUNKS) * 8;
            __stcs(reinterpret_cast<uint4 *>(
                       C + (size_t)(bm + r) * out_cols + (bn / 2 + c8)),
                   *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
        }
    } else {
        constexpr int ST = BN_ + 8;
        constexpr int CHUNKS = BN_ / 8;
        __nv_bfloat16 *sc = reinterpret_cast<__nv_bfloat16 *>(smem8);
#pragma unroll
        for (int nt = 0; nt < NT_; nt++) {
            const int lcol = wn * WTN_ + nt * 8 + tig * 2;
            const int col0 = bn + lcol;
            const float s0 = Sc[col0], s1 = Sc[col0 + 1];
#pragma unroll
            for (int mt = 0; mt < MT_; mt++) {
                const int lrow = wm * WTM_ + mt * 16 + gid;
                const int rr0 = lrow < f8_rows_left ? lrow : f8_rows_left - 1;
                const int rr1 =
                    lrow + 8 < f8_rows_left ? lrow + 8 : f8_rows_left - 1;
                const float rs0 = RowSc[bm + rr0];
                const float rs1 = RowSc[bm + rr1];
                *reinterpret_cast<__nv_bfloat162 *>(
                    sc + (size_t)lrow * ST + lcol) =
                    __floats2bfloat162_rn(seg[mt][nt][0] * (s0 * rs0),
                                          seg[mt][nt][1] * (s1 * rs0));
                *reinterpret_cast<__nv_bfloat162 *>(
                    sc + (size_t)(lrow + 8) * ST + lcol) =
                    __floats2bfloat162_rn(seg[mt][nt][2] * (s0 * rs1),
                                          seg[mt][nt][3] * (s1 * rs1));
            }
        }
        __syncthreads();
        const int total = valid_rows * CHUNKS;
        for (int ci = tid; ci < total; ci += NWARPS_ * 32) {
            const int r = ci / CHUNKS;
            const int c8 = (ci % CHUNKS) * 8;
            __stcs(reinterpret_cast<uint4 *>(C + (size_t)(bm + r) * out_cols +
                                             (bn + c8)),
                   *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
        }
    }
    if (KS > 1)
        splitk_release(reinterpret_cast<unsigned *>(Ws) +
                           blockIdx.y * gridDim.x + blockIdx.x,
                       (int)blockIdx.z, KS, tid);
}

#define F8_ROW_ENTRY(NAME, SWIGLU)                                             \
    extern "C" __global__ void __launch_bounds__(F8_WARPS * 32, F8_MINBLK)     \
        NAME(const unsigned char *__restrict__ A,                              \
             const unsigned char *__restrict__ B, float *__restrict__ Ws,      \
             __nv_bfloat16 *__restrict__ C, const float *__restrict__ Sc,      \
             const float *__restrict__ RowSc, int M, int N, int K, int KTP,    \
             int KS, int l2swiz) {                                             \
        if (K % 64 == 0)                                                       \
            gemm_f8x8_row_body<64, 3, F8_BM, F8_WM, F8_WN, F8_WTM, F8_WTN,     \
                               SWIGLU>(A, B, Ws, C, Sc, RowSc, M, N, K, KTP,   \
                                       KS, l2swiz);                            \
        else                                                                   \
            gemm_f8x8_row_body<32, F8STAGES, F8_BM, F8_WM, F8_WN, F8_WTM,      \
                               F8_WTN, SWIGLU>(A, B, Ws, C, Sc, RowSc, M, N,   \
                                               K, KTP, KS, l2swiz);            \
    }
F8_ROW_ENTRY(vkop_gemm_e4m3x8_bf16_swz, false)
F8_ROW_ENTRY(vkop_gemm_e4m3x8_bf16_swiglu_swz, true)
