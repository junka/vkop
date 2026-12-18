// Persistent, warp-specialized, 2-SM (cta_group::2) tcgen05 fp16 GEMM.
//
// Hardware: Blackwell SM100/SM101 (tcgen05 + TMA + 2-CTA clusters). Entry point
// `vkop_tcgen05_gemm_f16_2sm`; the "v25" iteration name is retired.
//
// Self-contained by design: the only includes are <cstdint>, <cuda.h> and
// <cuda_fp16.h>, and every tensor-core operation is inline asm. It needs no
// CuTe/CUTLASS headers.
//
// ============================ TILE RASTER ===================================
// The persistent clusters walk output tiles in a serpentine-band order chosen
// by the l2swiz argument (see tile_xy):
//   l2swiz < 0        N-band: width W = -l2swiz adjacent N columns, sweep all M
//                     rows, serpentine between bands (last band may be narrow).
//   l2swiz >= 1000    M-band: height W = l2swiz - 1000 adjacent M rows, sweep
//                     all N columns, serpentine (last band may be narrow).
//   0 < l2swiz < 1000 GxG square group (legacy; needs gM%G==0 && gN%G==0).
//   l2swiz == 0       plain row-major.
// Why: one concurrent wavefront spans ~NCL clusters. Row-major makes it touch
// 1+NCL A/B slabs per tile; a band of W keeps the working set at ~(1+W) slabs,
// and fits L2 (16 MiB on Thor) when W is sized from slab = 256*K*2 bytes.
// Measured on Thor: 4096^3 126 TF/s (97% cuBLAS), 6144^3 120 (121%),
// 8192^3 91 (96%), wide-N shapes 109-184%. A band never falls back to
// row-major when it does not divide the grid (unlike the GxG group).
//
// ============================ ROLES (256 threads) ============================
//   warp 0   (LEADER CTA only)  MMA issuer. Walks tile-after-tile, ahead of the
//                               epilogue.
//   warp 1   (both CTAs)        TMA A/B producer: fills the mainloop ring.
//   warps 2-3                   idle. They exist only so the epilogue lands on
//                               warps 4-7 (threadIdx 128..255), the 128-thread
//                               warpgroup the TMEM datapath requires.
//   warps 4-7 (both CTAs)       epilogue warpgroup: TMEM -> reg -> smem -> TMA
//                               store.
//
// No __syncthreads() and no named bar.sync in the steady state: each group
// synchronizes only through the mbarrier it owns. A block-wide barrier would be
// fatal here -- the epilogue would cross it 4x per tile (one per N-chunk) while
// the producer and MMA warps cross it once per tile, so the pass counts diverge
// and the generations desynchronize. Keeping each group on its own barrier makes
// that mismatch impossible.
//
// ======================== ACCUMULATOR PIPELINE (TMEM) ========================
// A ring of kAccStages TMEM accumulator stages with full/empty barriers:
//   * MMA warp: wait acc_empty[s] -> run the tile's K-loop into TMEM stage s ->
//     commit acc_full[s] (multicast) to both CTAs' epilogues.
//   * epilogue:  wait acc_full[s] -> read the 4 TMEM chunks -> arrive
//     acc_empty[s] -> THEN fill smem and issue the TMA stores.
// kAccStages is 2 because TMEM is 512 columns and one CTA's accumulator tile is
// 128x256 (= 256 columns): (128*512)/(128*256) = 2, and 2*256 = 512 = all of
// TMEM. The tile is per-CTA, i.e. the 256x256 cluster tile split across the pair.
//
// RELEASE-BEFORE-STORE is the point of the split: the stage is released right
// after the LAST TMEM load, before the R->S copy and before the TMA store, so
// MMA(tile t+1) -- a different warp, into the other TMEM stage -- runs while this
// epilogue is still converting, staging and DMA-storing tile t.
//
// ============================== SAFETY ======================================
// Every wait is bounded (200 x 1 ms), and the smem/thread contracts are checked
// before any barrier is touched. A bookkeeping bug therefore fails out in well
// under a second, converging on a shared fail_flag, instead of spinning and
// pinning the GPU in D-state (which needs a machine restart). Phases are pure
// functions of the loop index, never incremental state:
//   full_bar/mma_bar at global chunk gg :  phase = (gg / kStages) & 1
//   acc_full  at tile t                 :  phase = (t / kAccStages) & 1
//   acc_empty at tile t                 :  phase = 1 ^ ((t / kAccStages) & 1)
//
// ==================== TENSOR-CORE ENCODINGS (all inline asm) =================
//  1. MMA is one instruction per K=16 block:
//       tcgen05.mma.cta_group::2.kind::f16 [tmem_c], desc_a, desc_b, idesc,
//                                            {mask x8}, p;
//     p = (scale_c != 0) selects accumulate vs overwrite (the first k-block of a
//     tile overwrites, the rest accumulate). One lane issues; the instruction is
//     asynchronous and the commit/mbarrier below reports completion.
//
//  2. idesc is the constant 0x10400010:
//       c_format(F32)=1<<4 | n_dim(256>>3)=32<<17 | m_dim(256>>4)=16<<24
//     with a_major/b_major = 0 (K-major) and every other field zero.
//
//  3. desc_a / desc_b are K-major SWIZZLE_128B smem descriptors. For the 128x64
//     fp16 tile used for both A and B, every field but the base address is fixed:
//       hi = SBO(64) | version(1)<<14 | layout_type(SWIZZLE_128B=2)<<29
//       lo = LBO(1)<<16 | (smem_addr >> 4)
//     so desc = ((uint64)0x40004040 << 32) | 0x10000 | (addr >> 4)  (see
//     smem_desc_k). Advancing to the next K=16 block is a plain add to the low
//     word: 2 u128 units = 16 halfs, i.e. desc + 2*kb.
//
//  4. The TMEM read is one instruction per 16 columns:
//       tcgen05.ld.sync.aligned.32x32b.x16.b32 {r0..r15}, [tmem_addr];
//     It is a 32-datapath read: each lane of the warp receives its own datapath
//     row, so the lane index is the row offset inside the warp and only the
//     warp's row BASE goes in the address. TMEM addresses are (row << 16) | col,
//     so epilogue warp w (rows 32w..32w+31) reads at
//       tmem_acc + s*kTmemStageCols + c0 + cg*16 + ((32*w) << 16),  cg = 0..3
//     covering the 64-column chunk; each lane then writes 16 contiguous halfs
//     (32 B) per cg into its row of the chunk.
//
//  5. cluster_sync_raw() = barrier.cluster.arrive.aligned + .wait.aligned.
//
// Everything else -- mbarriers, 2SM TMA load and store, tcgen05 alloc / commit /
// wait / fence -- was raw PTX to begin with.
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000

namespace {
constexpr int kM = 256, kN = 256, kBK = 64;
constexpr int kThreads = 256;              // 8 warps: see role map
constexpr int kEpiTid0 = 128;              // warp 4 lane 0 == epilogue thread 0
constexpr int kEpiThreads = 128;
constexpr int kMhalf = kM / 2, kNhalf = kN / 2;
constexpr int kAPer = kMhalf * kBK;        // 8192 halfs = 16 KiB per A stage (per CTA)
constexpr int kBPer = kNhalf * kBK;        // 8192 halfs = 16 KiB per B stage (per CTA)
constexpr int kStHalfs = kAPer + kBPer;
constexpr int kStBytes = kStHalfs * 2;     // one CTA's half (A+B)  = 32 KiB
constexpr int kBothBytes = kStBytes * 2;   // both CTAs            = 64 KiB (2SM)
#ifndef NSTAGES
#define NSTAGES 4
#endif
constexpr int kStages = NSTAGES;           // mainloop A/B ring depth
// ---- accumulator pipeline (TMEM stages) ----
constexpr int kAccStages = 2;              // (128*512)/(128*256)
constexpr int kTmemStageCols = kN;         // 256 accumulator columns per stage
constexpr int kTmemCols = kAccStages * kTmemStageCols;   // 512 == all of TMEM
// Epilogue staging: N-chunked, each chunk a contiguous 128x64 fp16 block = 16 KiB
// (the TMA store box is {N:64, M:128}). A buffer SEPARATE from the stage ring.
constexpr int kEpiCols = 64;
constexpr int kEpiRows = kMhalf;
constexpr int kEpiNChunk = kN / kEpiCols;              // 4
constexpr int kEpiChunkEls = kEpiRows * kEpiCols;      // 8192 halfs
constexpr int kEpiBytes = kEpiNChunk * kEpiChunkEls * 2;  // 64 KiB
constexpr int kSmemFor = kStages * kStBytes + kEpiBytes + 2048;

// The MMA's K extent is 256 bits = 16 halfs, so a kBK=64 chunk is 4 instructions.
constexpr int kKBlocks = kBK / 16;

// ---- descriptor constants (see the header derivation) ----
constexpr uint64_t kDescHi = 64ull | (1ull << 14) | (2ull << 29);  // SBO|version|SW128
constexpr uint32_t kInstrDesc = 0x10400010u;   // c=F32, n_dim=32->N 256, m_dim=16->M 256
constexpr uint32_t kKBlockStride = 2u;         // u128 units per 16-half K block
constexpr uint32_t kTmemRowShift = 16;         // TMEM address = (row << 16) | col

__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
// Bounded wait: 200 x 1 ms = 0.2 s. A bookkeeping bug makes every waiting warp
// time out quickly and converge on the shared fail_flag, instead of spinning for
// hours and pinning the GPU in D-state.
__device__ __forceinline__ bool wait_bar(uint32_t addr, uint32_t phase) {
    for (int it = 0; it < 200; ++it) {
        uint32_t p;
        asm volatile("{\n\t.reg .pred P1;\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, "
                     "0xf4240;\n\tselp.b32 %0, 1, 0, P1;\n\t}"
                     : "=r"(p) : "r"(addr), "r"(phase) : "memory");
        if (p) return true;
    }
    return false;
}
// 2SM bulk tensor copy: cta_group::2. The mbarrier pointer is masked with
// Sm100MmaPeerBitMask (0xFEFFFFFF) so BOTH CTAs' transaction bytes update
// CTA0's (the pair's even CTA's) barrier.
__device__ __forceinline__ void tma2d_2sm(void *dst, const void *tm, int x, int y,
                                          uint32_t bar) {
    uint32_t b = bar & 0xFEFFFFFFu;
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile"
        ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
            "r"(sm_u(dst)), "l"(tm), "r"(x), "r"(y), "r"(b)
        : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::
                     "r"(bar), "r"(bytes));
}
// Plain per-CTA TMA STORE: smem (linear row-major box {N:64,M:128}) -> gmem tile
// at (x,y). One thread issues it; the DMA engine drains it.
__device__ __forceinline__ void tma_store_2d(const void *smem_src, const void *tm,
                                             int x, int y) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n" ::
            "l"(tm), "r"(x), "r"(y), "r"(sm_u(smem_src))
        : "memory");
}
__device__ __forceinline__ void tma_store_commit() {
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void tma_store_wait0() {
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
// Arrive on THIS CTA's barrier.
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
// Arrive on the LEADER CTA's barrier: the peer bit is cleared so both CTAs'
// epilogue threads count into CTA0's barrier.
__device__ __forceinline__ void mb_arrive_sm0(uint32_t bar) {
    uint32_t b = bar & 0xFEFFFFFFu;
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" ::"r"(b) : "memory");
}
// Cluster-wide barrier: arrive, then wait. Every CTA of the cluster must call
// it, so it is only used during setup (after mbarrier init), never in the
// steady state.
__device__ __forceinline__ void cluster_sync_raw() {
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}
// K-major SWIZZLE_128B smem descriptor for a 128x64 fp16 tile. Only the base
// address varies (in 16-byte units); every other field is the shape constant.
__device__ __forceinline__ uint64_t smem_desc_k(const void *p) {
    const uint32_t lo = (1u << 16) | (sm_u(p) >> 4);
    return (kDescHi << 32) | (uint64_t)lo;
}
// One UMMA f16 2SM instruction. Issued by a single thread (the caller picks it).
__device__ __forceinline__ void mma_f16_2sm(uint64_t desc_a, uint64_t desc_b,
                                            uint32_t tmem_c, uint32_t scale_c) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, "
        "{%5, %6, %7, %8, %9, %10, %11, %12}, p;\n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(kInstrDesc), "r"(scale_c),
          "r"(0u), "r"(0u), "r"(0u), "r"(0u),
          "r"(0u), "r"(0u), "r"(0u), "r"(0u));
}
// 32-datapath x 16-column TMEM read. Warp-wide: each lane gets its own datapath.
__device__ __forceinline__ void tmem_ld_32dp32b16x(uint32_t addr, uint32_t *r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        " %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(addr));
}
} // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
vkop_tcgen05_gemm_f16_2sm(const __grid_constant__ CUtensorMap ta,
                                const __grid_constant__ CUtensorMap tb,
                                const __grid_constant__ CUtensorMap td,
                                __half *__restrict__ C, int M, int N, int K,
                                int l2swiz, int smem_size) {
    // HARD CONTRACT: the epilogue group is warps 4-7 and the accumulator
    // pipeline's empty barrier expects arrivals from all 128 of them. Launching
    // with fewer threads means those arrivals never come -> every bounded wait
    // fails. Bail instead of misbehaving.
    if (blockDim.x < kThreads) {
        if ((threadIdx.x & 31) == 0 && blockIdx.x == 0)
            printf("tcgen05 ERROR: needs %d threads, got %d\n", kThreads, (int)blockDim.x);
        return;
    }
    // HARD CONTRACT: the dynamic smem must hold the ring PLUS the standalone
    // 64 KiB epilogue buffer. Short-changing it means the epilogue writes past
    // the end of dynamic smem, which wedges the board (not a recoverable fault).
    if (kSmemFor > (int)smem_size) {
        if ((threadIdx.x & 31) == 0 && blockIdx.x == 0)
            printf("tcgen05 ERROR: needs %d B dynamic smem, got %d\n", kSmemFor,
                   (int)smem_size);
        if (threadIdx.x == 0 && blockIdx.x == 0) __threadfence();
        return;
    }
    extern __shared__ char smem_raw[];
    uint32_t crank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
    const bool leader = (crank == 0);

    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    __half *pool = (__half *)(smem_raw + (aligned - sbase));
    auto sA = [&](int p) { return pool + p * kStHalfs; };
    auto sB = [&](int p) { return pool + p * kStHalfs + kAPer; };
    // Epilogue staging buffer AFTER the ring (must not alias it: the producer
    // keeps filling the ring while the epilogue stages/stores a previous tile).
    __half *epi_smem = pool + kStages * kStHalfs;

    // Persistent tile assignment, round-robin over the SWIZZLED linear order.
    const int gN = N / kN, gM = M / kM, ntiles = gN * gM;
    const int nclusters = gridDim.x / 2;
    const int cid = blockIdx.x / 2;
    const int G = l2swiz;
    auto tile_xy = [&](int lin, int &tm, int &tn) {
        tm = lin / gN; tn = lin % gN;
        if (G < 0) {
            // N-band: W adjacent N columns swept over all M rows, serpentine
            // between bands. The last band may be narrower; bands are walked
            // in order so the linear index is the concatenation of (gM x wb).
            const int W = -G;
            int band = 0, rem = lin;
            for (;;) {
                const int wb = (gN - band * W) < W ? (gN - band * W) : W;
                const int bandTiles = gM * wb;
                if (rem < bandTiles || band * W + wb >= gN) {
                    int row = rem / wb, col = rem % wb;
                    if (band & 1) row = gM - 1 - row;
                    tm = row; tn = band * W + col;
                    return;
                }
                rem -= bandTiles; ++band;
            }
        }
        if (G >= 1000) {
            // M-band: up to (G - 1000) adjacent M rows swept over all N cols.
            const int W = G - 1000;
            int band = 0, rem = lin;
            for (;;) {
                const int hb = (gM - band * W) < W ? (gM - band * W) : W;
                const int bandTiles = gN * hb;
                if (rem < bandTiles || band * W + hb >= gM) {
                    int col = rem / hb, row = rem % hb;
                    if (band & 1) col = gN - 1 - col;
                    tm = band * W + row; tn = col;
                    return;
                }
                rem -= bandTiles; ++band;
            }
        }
        if (G > 0 && gN % G == 0 && gM % G == 0) {
            const int grp = lin / (G * G), inGrp = lin % (G * G);
            const int groupsN = gN / G;
            const int gm = grp / groupsN, gn = grp % groupsN;
            tm = gm * G + inGrp / G;
            tn = gn * G + inGrp % G;
        }
    };
    const int tiles_here = (ntiles - cid + nclusters - 1) / nclusters;
    const int nchunks = (K + kBK - 1) / kBK;

    const int warp = threadIdx.x >> 5;
    const bool is_mma  = (warp == 0 && leader);   // leader CTA only
    const bool is_prod = (warp == 1);             // both CTAs
    const bool is_epi  = (warp >= 4);             // both CTAs, 128 threads
    const int  etid    = threadIdx.x - kEpiTid0;  // 0..127 inside the warpgroup
    // The epilogue warp's TMEM datapath base: lane l of warp w reads row 32w+l,
    // so only 32w belongs in the address (see the header derivation).
    const int  epi_row_base = (etid & ~31);

    // ------------------------------ barriers ------------------------------
    __shared__ __align__(8) uint64_t full_bar[kStages];   // CTA0-only; both halves aggregate
    __shared__ __align__(8) uint64_t mma_bar[kStages];    // per CTA; MMA-done (multicast)
    // Accumulator pipeline (TMEM stage ring).
    __shared__ __align__(8) uint64_t acc_full[kAccStages];   // per CTA; MMA commit (multicast)
    __shared__ __align__(8) uint64_t acc_empty[kAccStages];  // leader CTA only; 256 arrivals
    // Epilogue-group-private barriers (never touched by the other warps).
    __shared__ __align__(8) uint64_t epi_fill;   // 128 arrivals (the warpgroup)
    __shared__ __align__(8) uint64_t epi_drain;  // 1 arrival (epi thread 0)
    __shared__ int fail_flag;

    if (threadIdx.x == 0) {
        fail_flag = 0;
        for (int p = 0; p < kStages; ++p) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&full_bar[p])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&mma_bar[p])));
        }
        for (int s = 0; s < kAccStages; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&acc_full[s])));
            // 2 CTAs x 128 epilogue threads all arrive on the leader's copy.
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 256;\n" ::"r"(sm_u(&acc_empty[s])));
        }
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::
                         "r"(sm_u(&epi_fill)), "r"(kEpiThreads));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sm_u(&epi_drain)));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync_raw();
    __syncthreads();

    // TMEM: kAccStages accumulators, kTmemCols == 512 == the whole TMEM.
    __shared__ __align__(8) uint32_t tmem_sh[1];
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 "
                     "[%0], %1;\n" ::"r"(sm_u(tmem_sh)), "r"(kTmemCols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n" ::: "memory");
    }
    __syncthreads();
    const uint32_t tmem_acc = tmem_sh[0];

    // Stage one chunk into ring slot p. Each CTA writes its own smem half but the
    // 2SM TMA reports the bytes into CTA0's full_bar[p]; only the leader arms the
    // barrier, with the doubled byte count.
    auto produce = [&](int k0, int p, int ar, int bc) {
        if ((threadIdx.x & 31) == 0) {   // lane 0 of the producer warp
            const uint32_t bar = sm_u(&full_bar[p]);
            if (leader) mb_expect(bar, (uint32_t)kBothBytes);
            tma2d_2sm(sA(p), &ta, k0, ar, bar);
            tma2d_2sm(sB(p), &tb, k0, bc, bar);
        }
    };

    // =====================================================================
    //                           producer warp
    // =====================================================================
    if (is_prod) {
        int gg = 0;
        bool ok = true;
        for (int tl = 0; tl < tiles_here && ok; ++tl) {
            int tm, tn; tile_xy(cid + tl * nclusters, tm, tn);
            const int ar = tm * kM + crank * kMhalf;
            const int bc = tn * kN + crank * kNhalf;
            for (int c = 0; c < nchunks; ++c, ++gg) {
                const int slot = gg % kStages;
                const uint32_t eph = 1u ^ (uint32_t)((gg / kStages) & 1);
                if (!wait_bar(sm_u(&mma_bar[slot]), eph)) { ok = false; break; }
                produce(c * kBK, slot, ar, bc);
            }
        }
        if (!ok) fail_flag = 1;
    }

    // =====================================================================
    //                           MMA warp (leader)
    // =====================================================================
    // The accumulator pipeline's producer: acquire TMEM stage s (empty), run the
    // tile's K-loop, then commit acc_full[s] to the epilogue warpgroup. It walks
    // AHEAD of the epilogue by up to kAccStages tiles -- that is the overlap.
    else if (is_mma) {
        bool ok = true;
        int gg = 0;
        for (int tl = 0; tl < tiles_here && ok; ++tl) {
            const int s = tl % kAccStages;
            const uint32_t eph = 1u ^ (uint32_t)((tl / kAccStages) & 1);
            if (!wait_bar(sm_u(&acc_empty[s]), eph)) { ok = false; break; }
            const uint32_t tmem_stage = tmem_acc + (uint32_t)(s * kTmemStageCols);
            bool first = true;
            for (int c = 0; c < nchunks; ++c, ++gg) {
                const int p = gg % kStages;
                const uint32_t fu = (uint32_t)((gg / kStages) & 1);
                if (!wait_bar(sm_u(&full_bar[p]), fu)) { ok = false; break; }
                // Base descriptors of this ring slot's A and B smem tiles. The
                // k-block advance is a plain add to desc.lo (u128 units).
                const uint64_t da = smem_desc_k(sA(p));
                const uint64_t db = smem_desc_k(sB(p));
                // The UMMA is a single-thread async instruction; one lane issues
                // all 4 k-blocks back to back with no intervening sync.
                if (threadIdx.x == 0) {
                    for (int kb = 0; kb < kKBlocks; ++kb) {
                        const uint32_t sc = (first && kb == 0) ? 0u : 1u;
                        mma_f16_2sm(da + kb * kKBlockStride, db + kb * kKBlockStride,
                                    tmem_stage, sc);
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                if (threadIdx.x == 0)
                    asm volatile(
                        "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                        "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                            "r"(sm_u(&mma_bar[p])), "h"((uint16_t)0x3));
                first = false;
            }
            if (!ok) break;
            // Publish the completed accumulator stage to BOTH CTAs' epilogues
            // (the accumulator pipeline's producer_commit).
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if (threadIdx.x == 0)
                asm volatile(
                    "tcgen05.commit.cta_group::2.mbarrier::arrive::one."
                    "shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::
                        "r"(sm_u(&acc_full[s])), "h"((uint16_t)0x3));
        }
        if (!ok) fail_flag = 1;
    }

    // =====================================================================
    //                        epilogue warpgroup (warps 4-7)
    // =====================================================================
    else if (is_epi) {
        bool ok = true;
        uint32_t drain_ph = 0;
        for (int tl = 0; tl < tiles_here && ok; ++tl) {
            const int s = tl % kAccStages;
            int tm, tn; tile_xy(cid + tl * nclusters, tm, tn);
            const int crow0 = tm * kM + crank * kMhalf;
            const int gcol0 = tn * kN;
            const uint32_t fph = (uint32_t)((tl / kAccStages) & 1);

            // (1) Wait this stage's accumulator (the accumulator pipeline's
            //     consumer_wait): blocks until the MMA warp finished tile tl.
            if (!wait_bar(sm_u(&acc_full[s]), fph)) { ok = false; break; }

#ifdef NOEPI
            mb_arrive_sm0(sm_u(&acc_empty[s]));
            continue;   // NOEPI: nothing else to do for this tile
#endif
            // (2) The previous tile's TMA stores must be done before we overwrite
            //     epi_smem. They have been draining under the mainloop of THIS
            //     tile, so in steady state this costs ~nothing.
#ifndef SKIPSTORE
            if (etid == 0) tma_store_wait0();
#endif
            {
                // The draining thread publishes completion to the warpgroup.
                if (etid == 0) mb_arrive(sm_u(&epi_drain));
                if (!wait_bar(sm_u(&epi_drain), drain_ph)) { ok = false; break; }
                drain_ph ^= 1;
            }

            // (3) TMEM -> regs -> smem, chunk by chunk. The register footprint is
            //     held at 64 floats/thread (16 columns x 4 reads) because reading
            //     a whole 128x256 slab into registers at once spills to local
            //     memory and costs far more than the reads themselves. The
            //     accumulator stage is RELEASED right after the last TMEM load and
            //     BEFORE the stores are issued, so MMA(tl+1) can start while our
            //     stores are still in flight.
            //
            //     The proxy fence is PER CHUNK, before that chunk's store: it
            //     orders only smem writes that have already executed. Hoisting it
            //     above the loop was tried and is WRONG (bad=15/256 at 4096^3).
            for (int ci = 0; ci < kEpiNChunk; ++ci) {
                const int c0 = ci * kEpiCols;
                __half *chunk = epi_smem + ci * kEpiChunkEls;
                // This lane's destination row inside the 128x64 chunk, and the
                // TMEM datapath base of this warp.
                __half *dst_row = chunk + (size_t)etid * kEpiCols;
                const uint32_t taddr = tmem_acc + (uint32_t)(s * kTmemStageCols) + (uint32_t)c0
                                     + ((uint32_t)epi_row_base << kTmemRowShift);
                // 4 x 16 columns = the 64-column chunk. Each x16 yields 16 floats
                // for this lane (its datapath), written as one 32-byte run.
                uint32_t r[4][16];
                tmem_ld_32dp32b16x(taddr + 0 * 16, r[0]);
                tmem_ld_32dp32b16x(taddr + 1 * 16, r[1]);
                tmem_ld_32dp32b16x(taddr + 2 * 16, r[2]);
                tmem_ld_32dp32b16x(taddr + 3 * 16, r[3]);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (ci == kEpiNChunk - 1) {
                    // Last TMEM read of this stage -> release it to the MMA warp.
                    // All 2*128 epilogue threads arrive on the LEADER's barrier
                    // (256 arrivals), matching acc_empty's init count.
                    mb_arrive_sm0(sm_u(&acc_empty[s]));
                }
                // float -> half, 16 contiguous halfs per x16 (one row segment).
                uint32_t h[4][8];
                for (int g = 0; g < 4; ++g) {
                    for (int j = 0; j < 8; ++j) {
                        const float lo = __uint_as_float(r[g][2 * j]);
                        const float hi = __uint_as_float(r[g][2 * j + 1]);
                        const __half2 p = __floats2half2_rn(lo, hi);
                        h[g][j] = *reinterpret_cast<const uint32_t *>(&p);
                    }
                }
                for (int g = 0; g < 4; ++g) {
                    uint4 *out = reinterpret_cast<uint4 *>(dst_row + g * 16);
                    out[0] = make_uint4(h[g][0], h[g][1], h[g][2], h[g][3]);
                    out[1] = make_uint4(h[g][4], h[g][5], h[g][6], h[g][7]);
                }
                // (4) Publish the chunk for the DMA. epi_fill is this group's own
                //     barrier: the other warps never touch it, so no cross-group
                //     pass-count can ever desynchronize it.
                mb_arrive(sm_u(&epi_fill));
                //     epi_fill flips once per chunk fill across the whole launch;
                //     this is its global fill index, so the parity is stateless.
                const int gfill = tl * kEpiNChunk + ci;
                if (!wait_bar(sm_u(&epi_fill), (uint32_t)(gfill & 1))) { ok = false; break; }
                if (etid == 0) {
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#ifndef SKIPSTORE
#ifdef EPI_STORE_EVERY
                    // DIAGNOSTIC BUILD: keep one store per tile, ship 1/4 of the
                    // bytes (results WRONG). Isolates the store's marginal cost.
                    if (ci == 0)
#endif
                    {
                        tma_store_2d(chunk, &td, gcol0 + c0, crow0);
                        tma_store_commit();
                    }
#endif
                }
            }
        }
        // (5) FINAL drain of the last tile's stores (this thread issued them).
#ifndef SKIPSTORE
        if (etid == 0) tma_store_wait0();
#endif
        if (!ok) fail_flag = 1;
    }

    // All roles reunite only at the very end (this is outside the steady state,
    // and every wait above is bounded, so no warp can still be spinning here).
    __syncthreads();
    // Dealloc BEFORE the failure return, so a bug never leaks TMEM into the next
    // launch on this SM (both CTAs' warp 0 must reach the cta_group::2 dealloc).
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::
                         "r"(tmem_acc), "r"(kTmemCols) : "memory");
    }
    if (fail_flag) return;
    (void)C;
}
#else
extern "C" __global__ void vkop_tcgen05_gemm_f16_2sm(const CUtensorMap,
                                                           const CUtensorMap,
                                                           const CUtensorMap,
                                                           __half *, int, int, int, int,
                                                           int) {}
#endif
