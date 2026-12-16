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
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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
#ifndef STAGES
#define STAGES 3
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
#ifndef MINBLK
#define MINBLK 1
#endif
// The byte-weight body needs three shared tiles per stage (A fp16, B raw
// bytes, B dequantized fp16), so a stage is 20 KiB and its stage count is its
// own knob: 3 stages = 60 KiB (b3's 99 KiB opt-in, but only 1 CTA/SM), 2 = 40
// KiB (fits a 48 KiB-class device and 2 CTA/SM). Default 2.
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
#ifndef BPAIR
#define BPAIR 0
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
#define SMEM_BYTES ((SA_STAGE + SB_STAGE) * STAGES * 2)
// The WS barriers are STATIC shared, not carved out of the dynamic ring. That
// is not a style choice: the in-command-buffer CUDA-launch route (NVX/NV)
// caps the *dynamic* request at exactly 49152 B, which SMEM_BYTES already is,
// so 2*STAGES*8 = 48 extra bytes of dynamic smem would push the shipped route
// off the extension. Static shared does not count against that cap -- it only
// adds to the device's per-block total (49200 B, well under Ada's 101376) --
// so the launch size stays byte-identical too.
// The epilogue reuses the pipeline smem as a BM x (BN+8) half scratch tile.
#define EPI_BYTES (BM * (BN + 8) * 2)
static_assert(EPI_BYTES <= SMEM_BYTES, "epilogue scratch must fit the pipeline smem");
static_assert(EPI_BYTES <= BSTAGES * (SA_STAGE * 2 + SB_STAGE + SB_STAGE * 2),
              "epilogue scratch must fit the byte body's smem");

__device__ __forceinline__ void cpa16(void *s, const void *g) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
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
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cpa_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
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
__device__ __forceinline__ void mma_f16(float (&d)[4], const unsigned (&a)[4],
                                        const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ int swz_chunk(int chunk, int row) {
    return (chunk & ~3) | ((chunk ^ row) & 3);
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
    if constexpr (std::is_same<E, __half>::value)
        mma_f16(d, a, b);
    else
        mma_bf16(d, a, b);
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
    // Stream out: BN/8 16-byte chunks per row, epilogue threads cover the tile.
    // A tail CTA (the M-remainder) writes only its valid rows; leaving the
    // padded rows unread is what keeps the store inside C's [M][N] extent.
    // `rows_valid == BM` on every other tile, so the test folds to the old
    // loop.
    const int chunks = BN / 8;
    const int total = rows_valid * chunks;
    for (int ci = threadIdx.x; ci < total; ci += WARPS * 32) {
        const int r = ci / chunks;
        const int c8 = (ci % chunks) * 8;
        // Streaming store: C is written once and handed to whatever consumes
        // it next, so retaining it in L2 only evicts the *next* tile's A/B.
        // Measured free-to-positive at every shape on b3 (+1.7 % at
        // 8192x4096x4096, +9.1 % at 8192^2x128 where the store is exposed) and
        // bounded by +0.7 % on a gemm+read-C pair (README Step 19).
        __stcs(reinterpret_cast<uint4 *>(C + (size_t)(bm + r) * N + (bn + c8)),
               *reinterpret_cast<const uint4 *>(sc + (size_t)r * ST + c8));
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
    OUT *__restrict__ C, int M, int N, int K, int KTP, int KS, int l2swiz) {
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
            bm = tm_ * BM;
            bn = (bandN0_ + idx_ - tm_ * bandW_) * BN;
        }
    }
    const int kt0 = blockIdx.z * KTP;   // this block's first K tile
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
    const int a_sc = swz_chunk(a_chunk, a_row0) * 8;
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
    const int b_sc = swz_chunk(b_chunk, b_row0) * 8;
    const int b_sbase = b_row0 * B_ROW_W + b_sc;
    const int b_sstride = ((STG_THREADS) / B_CHUNKS_PER_ROW) * B_ROW_W;
    // [K][N] walks K rows (stride N in global); [N][K] walks N rows (stride K).
    const size_t b_gstride =
        (size_t)((STG_THREADS) / B_CHUNKS_PER_ROW) *
        (TRANSP_B ? (size_t)K : (size_t)N);
    const int A_ITERS = (BM * BK / 8) / (STG_THREADS);
    const int B_ITERS = (BK * BN / 8) / (STG_THREADS);

    auto issue = [&](int n, int buf) {   // n = local K-tile within this split
        const int kt = kt0 + n;
        E *dA = sA + buf * SA_STAGE;
        E *dB = sB + buf * SB_STAGE;
        const E *gA =
            A + (size_t)bm * K + (size_t)kt * BK + (size_t)a_row0 * K + a_c8;
        const E *gB =
            TRANSP_B
                // B is [N][K]: the shared row is an output column, and the
                // k-tile walks inside that row.
                ? B + (size_t)(bn + b_row0) * K + (size_t)kt * BK + b_c8
                : B + (size_t)(kt * BK) * N + bn + (size_t)b_row0 * N + b_c8;
        // A's rows past the tile's valid count are the M-remainder. Only the
        // last M tile can have any, so the whole aligned path skips the test
        // (it is uniform: a_row0 + i*stride is the same for every thread's
        // i-th chunk, and the branch is taken once per issue call).
        if (tail) {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16_or_zero(dA + a_sbase + i * a_sstride, gA + i * a_gstride,
                              a_row0 + i * (STG_THREADS / (BK / 8)) < rows_left);
        } else {
#pragma unroll
            for (int i = 0; i < A_ITERS; i++)
                cpa16(dA + a_sbase + i * a_sstride, gA + i * a_gstride);
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; i++)
            cpa16(dB + b_sbase + i * b_sstride, gB + i * b_gstride);
    };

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
#else
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < KTP) issue(s, s);
        cpa_commit();
    }
#endif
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
            return (unsigned)(n_row * BK + swz_chunk(chunk, n_row) * 8);
        } else {
            return rowB0 + (unsigned)k16 * 16 * BN + colB[nt];
        }
    };

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
        unsigned a[2][MT][4], b[2][NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            unsigned sc = swz_chunk((int)colAbase + 0, a3) * 8;
            ldsm_x4(a[0][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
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
                const unsigned a0 = oB + b_addr(2 * p, 0) * 2;
                const unsigned a1 = oB + b_addr(2 * p + 1, 0) * 2;
                ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(b[0][2 * p]),
                              smem_u32(sB) + (lanehi ? a1 : a0));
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
                    unsigned sc = swz_chunk((int)colAbase + 2 * k1, a3) * 8;
                    ldsm_x4(a[nxt][mt], smem_u32(sA) + oA + rowA[mt] * 2 + sc * 2);
                }
                if constexpr (!TRANSP_B && BPAIR) {
                    const bool lanehi = ((lane >> 4) & 1) != 0;
#pragma unroll
                    for (int p = 0; p < NT / 2; p++) {
                        const unsigned a0 = oB + b_addr(2 * p, k1) * 2;
                        const unsigned a1 = oB + b_addr(2 * p + 1, k1) * 2;
                        ldsm_x4_trans(*reinterpret_cast<unsigned (*)[4]>(b[nxt][2 * p]),
                                      smem_u32(sB) + (lanehi ? a1 : a0));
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
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    if constexpr (std::is_same<E, __half>::value)
                        mma_f16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                    else
                        mma_bf16(acc[mt][nt], a[cur][mt], b[cur][nt]);
                }
        }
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

    // KS==1: land C through smem (coalesced; see store_epi). KS>1: fp32 partial
    // for this split index, summed by the reduce pass.
    if (KS == 1) {
        store_epi<OUT>(C, N, bm, bn, wm, wn, smem_raw, acc, nullptr,
                       rows_left, WS_PRODUCERS > 0);
        return;
    }
    // Split-K is host-gated to aligned M (ks is forced to 1 when a tail
    // exists), so this path never sees a partial tile: rows_left == BM here.
    float *W = Ws + (size_t)blockIdx.z * M * N;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            W[(size_t)row0 * N + col0] = acc[mt][nt][0];
            W[(size_t)row0 * N + col0 + 1] = acc[mt][nt][1];
            W[(size_t)(row0 + 8) * N + col0] = acc[mt][nt][2];
            W[(size_t)(row0 + 8) * N + col0 + 1] = acc[mt][nt][3];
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
// smem per stage = A(8K) + B_raw(4K) + B_fp16(8K) = 20 KiB; 3 stages = 60 KiB
// (fits b3's 99 KiB opt-in; for a 48 KiB-class device use STAGES=2 = 40 KiB).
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
    int M, int N, int K, int KTP, int KS, int l2swiz) {
    extern __shared__ __half smem_raw[];
    char *base = reinterpret_cast<char *>(smem_raw);
    E *sA = reinterpret_cast<E *>(base);
    unsigned char *sBraw = reinterpret_cast<unsigned char *>(
        base + (size_t)BSTAGES * SA_STAGE * 2);
    E *sB = reinterpret_cast<E *>(
        base + (size_t)BSTAGES * (SA_STAGE * 2 + SB_STAGE));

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
    const int kt0 = blockIdx.z * KTP;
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

    auto issue = [&](int n, int buf) {
        const int kt = kt0 + n;
        E *dA = sA + buf * SA_STAGE;
        unsigned char *dB = sBraw + (size_t)buf * SB_STAGE;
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
        if (s < KTP) issue(s, s);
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

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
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

    int buf = 0;
    for (int n = 0; n < KTP; n++) {
        cpa_wait<BSTAGES - 2>();
        __syncthreads();
        dequant(buf);           // raw bytes -> swizzled fp16 tile
        __syncthreads();        // tile visible to every warp before compute
        compute(buf);
        int nxt = n + BSTAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % BSTAGES);
        cpa_commit();
        buf = (buf + 1) % BSTAGES;
    }

    if (KS == 1) {
        store_epi<E>(C, N, bm, bn, wm, wn, smem_raw, acc, Sc, rows_left);
        return;
    }
    float *W = Ws + (size_t)blockIdx.z * M * N;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            // Per-column dequant scale, once per output element (out of the K
            // loop). Split-K partials carry it; the reduce then just sums
            // already-scaled partials (linear in scale).
            const float s0 = Sc[col0], s1 = Sc[col0 + 1];
            W[(size_t)row0 * N + col0] = acc[mt][nt][0] * s0;
            W[(size_t)row0 * N + col0 + 1] = acc[mt][nt][1] * s1;
            W[(size_t)(row0 + 8) * N + col0] = acc[mt][nt][2] * s0;
            W[(size_t)(row0 + 8) * N + col0 + 1] = acc[mt][nt][3] * s1;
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
// smem per stage = A(8K) + B_raw(2K) + B_fp16(8K) = 18 KiB. NVSTAGES mirrors
// BSTAGES: 3 stages = 54 KiB (b3 99 KiB opt-in), 2 = 36 KiB (48 KiB-class).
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
        return float((int)(n & 15u) - (int)((n & 8u) ? 16 : 0));  // sign-extend
    }
    static __device__ __forceinline__ void scale8(const unsigned char *sc,
                                                  float /*g*/, float (&s)[8]) {
        const float *f = reinterpret_cast<const float *>(sc);
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = f[j];
    }
};
struct FmtUint4 {
    static constexpr int kScaleElem = 4;
    static __device__ __forceinline__ float dec(unsigned n) { return float(n & 15u); }
    static __device__ __forceinline__ void scale8(const unsigned char *sc,
                                                  float /*g*/, float (&s)[8]) {
        const float *f = reinterpret_cast<const float *>(sc);
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = f[j];
    }
};
struct FmtNf4 {
    static constexpr int kScaleElem = 4;
    static __device__ __forceinline__ float dec(unsigned n) { return nf4_code(n); }
    static __device__ __forceinline__ void scale8(const unsigned char *sc,
                                                  float /*g*/, float (&s)[8]) {
        const float *f = reinterpret_cast<const float *>(sc);
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = f[j];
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

// Same 128x128 CTA / 64x64 warp tile as gemm16_body, but B is a packed-nibble
// weight [K][N/2]. FMT picks the decode and the scale layout; Gs is the
// per-tensor factor (NVFP4 only; ignored by the group-scale formats).
template <class FMT, typename E = __half>
__device__ __forceinline__ void gemm_nib_body(
    const E *__restrict__ A, const unsigned char *__restrict__ Bn,
    float *__restrict__ Ws, E *__restrict__ C,
    const unsigned char *__restrict__ Sc, const float *__restrict__ Gs, int M,
    int N, int K, int KTP, int KS, int l2swiz, int group) {
    extern __shared__ __half smem_raw[];
    char *base = reinterpret_cast<char *>(smem_raw);
    E *sA = reinterpret_cast<E *>(base);
    unsigned char *sBraw = reinterpret_cast<unsigned char *>(
        base + (size_t)NVSTAGES * SA_STAGE * 2);
    E *sB = reinterpret_cast<E *>(
        base + (size_t)NVSTAGES * (SA_STAGE * 2 + SNB_STAGE));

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
    const int kt0 = blockIdx.z * KTP;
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
    const int a_sc = swz_chunk(a_chunk, a_row0) * 8;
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

    auto issue = [&](int n, int buf) {
        const int kt = kt0 + n;
        E *dA = sA + buf * SA_STAGE;
        unsigned char *dB = sBraw + (size_t)buf * SNB_STAGE;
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
    };

    // Dequant one stage's packed nibbles into the swizzled fp16 tile. Each
    // thread converts BK*(BN/8)/(WARPS*32) 8-half chunks; chunk c of row r
    // lands at swizzled column c' = swz_chunk(c, r). The scale table is
    // [K/group][N] row-major (group == 16 for NVFP4's e4m3 blocks, the K group
    // otherwise), so a chunk's 8 factors are at row (kblock0+r)/group, column.
    // group % BK == 0 is a host-side contract, so one stage is one row.
    const int D_ITERS = (BK * (BN / 8)) / (WARPS * 32);
    auto dequant = [&](int n, int buf) {
        const unsigned char *raw = sBraw + (size_t)buf * SNB_STAGE;
        E *dst = sB + buf * SB_STAGE;
        const int kblock0 = (kt0 + n) * BK;          // this stage's first K
        const unsigned char *scb = reinterpret_cast<const unsigned char *>(Sc);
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
            const int c2 = swz_chunk(c, r);
            *reinterpret_cast<uint4 *>(dst + r * BN + c2 * 8) =
                deq_nib8<FMT, E>(src, s);
        }
    };

#pragma unroll
    for (int s = 0; s < NVSTAGES - 1; s++) {
        if (s < KTP) issue(s, s);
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

    auto compute = [&](int buf) {
        const unsigned oA = (unsigned)(buf * SA_STAGE * 2);
        const unsigned oB = (unsigned)(buf * SB_STAGE * 2);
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

    int buf = 0;
    for (int n = 0; n < KTP; n++) {
        cpa_wait<NVSTAGES - 2>();
        __syncthreads();
        dequant(n, buf);        // packed nibbles + block scales -> fp16 tile
        __syncthreads();
        compute(buf);
        int nxt = n + NVSTAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % NVSTAGES);
        cpa_commit();
        buf = (buf + 1) % NVSTAGES;
    }

    // No scale in the epilogue: the block scale already multiplied the weight
    // in the dequant, and the per-tensor factor rode along with it.
    if (KS == 1) {
        store_epi<E>(C, N, bm, bn, wm, wn, smem_raw, acc, nullptr, rows_left);
        return;
    }
    float *W = Ws + (size_t)blockIdx.z * M * N;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            W[(size_t)row0 * N + col0] = acc[mt][nt][0];
            W[(size_t)row0 * N + col0 + 1] = acc[mt][nt][1];
            W[(size_t)(row0 + 8) * N + col0] = acc[mt][nt][2];
            W[(size_t)(row0 + 8) * N + col0 + 1] = acc[mt][nt][3];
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
#define S8_SMEM_BYTES (STAGES * (S8_SA_BYTES + S8_SB_BYTES))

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
    const float *__restrict__ Sc, float ascale, int M, int N, int K, int KTP,
    int KS, int l2swiz) {
    extern __shared__ char smem8[];
    signed char *sA = reinterpret_cast<signed char *>(smem8);
    signed char *sB = sA + (size_t)STAGES * S8_SA_BYTES;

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
    const int kt0 = blockIdx.z * KTP;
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
    for (int s = 0; s < STAGES - 1; s++) {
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
        cpa_wait<STAGES - 2>();
        __syncthreads();
        compute(buf);
        int nxt = n + STAGES - 1;
        if (nxt < KTP) issue(nxt, nxt % STAGES);
        cpa_commit();
        buf = (buf + 1) % STAGES;
    }

    // Epilogue: int32 accumulate is exact (K * 127 * 127 < 2^31 for any K this
    // route admits), so the only rounding is the final fp16 store. sc = the
    // weight's per-column scale times the activation's per-tensor scale.
    float *W = Ws ? Ws + (size_t)blockIdx.z * M * N : nullptr;
#pragma unroll
    for (int mt = 0; mt < S8_MT; mt++)
#pragma unroll
        for (int nt = 0; nt < S8_NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            const float s0 = Sc[col0] * ascale, s1 = Sc[col0 + 1] * ascale;
            if (KS == 1) {
                // M-remainder: only the valid rows exist in C (split-K is
                // host-gated to aligned M, so the else branch never has one).
                const bool r0_ok = !s8_tail || (wm * WTM + mt * 16 + gid) < s8_rows_left;
                const bool r1_ok =
                    !s8_tail || (wm * WTM + mt * 16 + gid + 8) < s8_rows_left;
                if (r0_ok) {
                    C[(size_t)row0 * N + col0] =
                        __float2half((float)acc[mt][nt][0] * s0);
                    C[(size_t)row0 * N + col0 + 1] =
                        __float2half((float)acc[mt][nt][1] * s1);
                }
                if (r1_ok) {
                    C[(size_t)(row0 + 8) * N + col0] =
                        __float2half((float)acc[mt][nt][2] * s0);
                    C[(size_t)(row0 + 8) * N + col0 + 1] =
                        __float2half((float)acc[mt][nt][3] * s1);
                }
            } else {
                W[(size_t)row0 * N + col0] = (float)acc[mt][nt][0] * s0;
                W[(size_t)row0 * N + col0 + 1] = (float)acc[mt][nt][1] * s1;
                W[(size_t)(row0 + 8) * N + col0] = (float)acc[mt][nt][2] * s0;
                W[(size_t)(row0 + 8) * N + col0 + 1] = (float)acc[mt][nt][3] * s1;
            }
        }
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