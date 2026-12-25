// Persistent sm_90a TMA + wgmma fp16/bf16 GEMM for the libcuda fallback.
//
// Hardware: Hopper (sm_90a ONLY -- wgmma is architecture-specific; the 'a'
// suffix is required by ptxas). The kernel is compiled to a CUBIN (not PTX)
// and embedded by CMake when VKOP_CUDA_ARCH_WGMMA names an sm_90a target.
// Host gate: core/CudaBridge.cpp wgmma_available (exact cc 9.0, VKOP_CUDA_WGMMA).
//
// Tiles (compile-time, one entry per tile/layout/dtype):
//   *_128   128x128  WG=2 warpgroups + 1 producer warp   (288 threads)
//   *_64x128 64x128  WG=1 warpgroup  + 1 producer warp   (160 threads)
//   *_64    64x64    WG=1 warpgroup  + 1 producer warp   (160 threads)
//   *_tb    B is [N][K] (checkpoint layout); otherwise B is [K][N].
//   bf16 entries are the same body with the bf16 wgmma mnemonic and rounding.
//
// Mainloop: 3-stage shared ring (BK=64) filled by TMA 2D SWIZZLE_128B loads.
// A box {K:64, M:BM}; B [N][K] box {K:64, N:BN}; B [K][N] box {N:64, K:64} x
// BN/64 chunks. Each warpgroup owns 64 rows and issues 4 wgmma.m64n{64,128}
// k16 instructions per stage straight from the descriptors.
//
// Epilogue: each warpgroup writes its 64-row x BN output through a private
// 64x64 half buffer per N-chunk and TMA-stores box {N:64, M:64} (SWIZZLE_NONE)
// into D [M][N]. TMA clamps loads at the tensor bounds (OOB fills zero) and
// drops OOB store bytes, so M/N/K tails are handled by the maps alone; the
// host only requires the row strides to be 16-byte aligned (K % 8, N % 8).
//
// Persistent tile loop: block b walks tiles b, b+nblocks, ... over a row-major
// grid. The launch caps gridDim.x at the occupancy budget (CudaBridge.hpp:
// gemm_wgmma_grid_cap), so every block stays resident and the loop redistributes
// tails without a second launch.
//
// Small-M transposed tiles (vkop_wgmma_sm_* below): on H20 the 64-row wgmma
// tiles pad M=9..32 2-7x and stream B at ~30-70 TF/s; a shape C^T = B^T A^T with
// the N tile as wgmma's 64 rows and the M tile as its MP columns (m64n{MP}k16)
// reads B once per 64 N columns with no M padding. MP is 8, 16 or 32; KS>1
// splits accumulate into an fp32 plane with atomicAdd. Each output tile has an
// arrival counter: the last split to arrive converts that tile to 16-bit C and
// zeroes it, so the split-K path is a single launch (no serial counter spin on
// the splits that run first).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

namespace {
constexpr int kBK = 64;
constexpr int kStages = 3;
constexpr int kKBlocks = kBK / 16; // 4 wgmma k16 instructions per stage

__device__ __forceinline__ uint32_t sm_u(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mb_init(uint64_t *b, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sm_u(b)),
                 "r"(cnt));
}
__device__ __forceinline__ void mb_expect(uint64_t *b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(
                     sm_u(b)),
                 "r"(bytes));
}
__device__ __forceinline__ void mb_arrive(uint64_t *b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sm_u(b))
                 : "memory");
}
// Bounded wait (200 x 1 ms). A bookkeeping bug fails out instead of pinning
// the GPU in a spinning kernel.
__device__ __forceinline__ bool mb_wait(uint64_t *b, uint32_t phase) {
    for (int it = 0; it < 200; ++it) {
        uint32_t ok;
        asm volatile("{\n\t.reg .pred P1;\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, "
                     "0xf4240;\n\t"
                     "selp.b32 %0, 1, 0, P1;\n\t}"
                     : "=r"(ok)
                     : "r"(sm_u(b)), "r"(phase)
                     : "memory");
        if (ok)
            return true;
    }
    return false;
}
__device__ __forceinline__ void tma_load_2d(void *dst, const void *tm, int x,
                                            int y, uint64_t *bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_"
        "tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(sm_u(dst)),
        "l"(tm), "r"(x), "r"(y), "r"(sm_u(bar))
        : "memory");
}
__device__ __forceinline__ void tma_store_2d(const void *src, const void *tm,
                                             int x, int y) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], "
        "[%3];\n" ::"l"(tm),
        "r"(x), "r"(y), "r"(sm_u(src))
        : "memory");
}
__device__ __forceinline__ void tma_store_commit() {
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void tma_store_wait0() {
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
__device__ __forceinline__ void wg_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
// K-major SWIZZLE_128B descriptor: LBO=1, SBO=64, layout_type=1 at hi bit 30.
__device__ __forceinline__ uint64_t desc_k(const void *p) {
    const uint32_t lo = (1u << 16) | ((sm_u(p) >> 4) & 0x3fffu);
    const uint32_t hi = 64u | (1u << 30);
    return ((uint64_t)hi << 32) | lo;
}
// MN-major SWIZZLE_128B descriptor for the [K][N] B tile (columns of N are the
// contiguous 128-byte dimension; LBO=512, SBO=64).
__device__ __forceinline__ uint64_t desc_mn(const void *p) {
    const uint32_t lo = (512u << 16) | ((sm_u(p) >> 4) & 0x3fffu);
    const uint32_t hi = 64u | (1u << 30);
    return ((uint64_t)hi << 32) | lo;
}
} // namespace

// wgmma.mma_async.sync.aligned.m64n{N}k16.f32.{f16,bf16}
// Operands: 32 (N=64) or 64 (N=128) fp32 accumulators, two 64-bit smem
// descriptors, scale_d predicate, imm scale-d/scale-a/scale-b, and the
// transB immediate (1 = K-major B, 0 = MN-major B).
#define VKOP_WGMMA_DEF(N, BF)                                                  \
    template <int TNSP>                                                        \
    __device__ __forceinline__ void vkop_wgmma_m64n##N##_##BF(                 \
        uint64_t da, uint64_t db, float *d, int sd) {                          \
        if constexpr (N == 64) {                                               \
            asm volatile(                                                      \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %34, 0;\n\t"             \
                "wgmma.mma_async.sync.aligned.m64n64k16.f32." #BF "." #BF      \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"     \
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"     \
                "%30,%31}, %32, %33, p, 1, 1, 0, %35;\n\t}\n"                  \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),              \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),              \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),            \
                  "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),          \
                  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),          \
                  "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),          \
                  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),          \
                  "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])           \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNSP));              \
        } else {                                                               \
            asm volatile(                                                      \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %66, 0;\n\t"             \
                "wgmma.mma_async.sync.aligned.m64n128k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"     \
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"     \
                "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,"     \
                "%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,"     \
                "%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, %67;\n\t}\n"  \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),              \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),              \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),            \
                  "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),          \
                  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),          \
                  "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),          \
                  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),          \
                  "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),          \
                  "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),          \
                  "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),          \
                  "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),          \
                  "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),          \
                  "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),          \
                  "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),          \
                  "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),          \
                  "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])           \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNSP));              \
        }                                                                      \
    }
VKOP_WGMMA_DEF(64, f16)
VKOP_WGMMA_DEF(128, f16)
VKOP_WGMMA_DEF(64, bf16)
VKOP_WGMMA_DEF(128, bf16)
#undef VKOP_WGMMA_DEF

// ---------------------------------------------------------------------------
// Kernel body.
//   BM = 64 * WG; BN is 64 or 128; BK = 64 fixed.
//   TRANSP=true:  B map is [N][K] K-major (box {K:64, N:BN}), desc_k B.
//   TRANSP=false: B map is [K][N] N-major (box {N:64, K:64} chunks), desc_mn B.
//   BF: bf16 mma + bf16 epilogue rounding.
// ---------------------------------------------------------------------------
template <int BM, int BN, int WG, bool TRANSP, bool BF>
__device__ __forceinline__ void wgmma_gemm_body(
    const CUtensorMap &ta, const CUtensorMap &tb, const CUtensorMap &td,
    int M, int N, int K, int smem_size) {
    constexpr int kN = BN;
    constexpr int kM = BM;
    constexpr int kWG = WG;
    constexpr int kProdWarp = kWG * 4;
    constexpr int kABytes = kM * kBK * 2;
    constexpr int kBBytes = kN * kBK * 2;
    constexpr int kStBytes = kABytes + kBBytes;
    constexpr int kNChunks = kN / 64;
    constexpr int kEpiChunkEls = 64 * 64;
    constexpr int kEpiBytes = kWG * kNChunks * kEpiChunkEls * 2;
    constexpr int kSmemFor = kStages * kStBytes + kEpiBytes + 4096;
    using E = typename std::conditional<BF, __nv_bfloat16, __half>::type;

    // HARD CONTRACT: dynamic smem must hold the ring + epilogue buffers + the
    // 1 KiB alignment slack. Refuse rather than write past the end.
    if ((int)smem_size < kSmemFor)
        return;

    extern __shared__ char smem_raw[];
    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    E *pool = (E *)(smem_raw + (aligned - sbase));
    auto sA = [&](int p) { return pool + (size_t)p * (kStBytes / 2); };
    auto sB = [&](int p) {
        return pool + (size_t)p * (kStBytes / 2) + kABytes / 2;
    };
    E *epi_smem = pool + (size_t)kStages * (kStBytes / 2);

    __shared__ __align__(8) uint64_t full_bar[kStages];
    __shared__ __align__(8) uint64_t empty_bar[kStages];

    const int warp = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    if (tid == 0) {
        for (int p = 0; p < kStages; ++p) {
            mb_init(&full_bar[p], 1);
            mb_init(&empty_bar[p], kWG * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    const int gN = (N + kN - 1) / kN;
    const int gM = (M + kM - 1) / kM;
    const int ntiles = gN * gM;
    const int nblocks = gridDim.x;
    const int bid = blockIdx.x;
    const int nchunks = (K + kBK - 1) / kBK;

    if (warp == kProdWarp) {
        // One producer warp. ALL 32 lanes wait on the empty barrier (its
        // expected count is kWG*128, the consumer threads); only lane 0 arms
        // the full barrier and issues the TMA loads. Diverging the wait made
        // the barrier pass count desynchronize and hung the first probe.
        int gg = 0;
        for (int tl = bid; tl < ntiles; tl += nblocks) {
            int tm = tl / gN, tn = tl % gN;
            int ar = tm * kM, bc = tn * kN;
            for (int c = 0; c < nchunks; ++c, ++gg) {
                int slot = gg % kStages;
                if (gg >= kStages) {
                    uint32_t eph = 1u ^ (uint32_t)((gg / kStages) & 1);
                    if (!mb_wait(&empty_bar[slot], eph))
                        return;
                }
                if ((tid & 31) == 0) {
                    mb_expect(&full_bar[slot], kStBytes);
                    tma_load_2d(sA(slot), &ta, c * kBK, ar, &full_bar[slot]);
                    if (TRANSP) {
                        tma_load_2d(sB(slot), &tb, c * kBK, bc,
                                    &full_bar[slot]);
                    } else {
                        for (int nc = 0; nc < kNChunks; ++nc)
                            tma_load_2d(sB(slot) + nc * 64 * 64, &tb,
                                        bc + nc * 64, c * kBK,
                                        &full_bar[slot]);
                    }
                }
            }
        }
        return;
    }

    constexpr int kAccCount = kN == 128 ? 64 : 32;
    float acc[kAccCount];
    int gg = 0;
    E *wg_epi = epi_smem + (size_t)wg * kNChunks * kEpiChunkEls;
    // wgmma m64n{64,128} accumulator-to-thread mapping (verified bit-exact):
    // lane group m0 = tid&3 owns columns 2*m0 + 8*j in pairs; m1/m2 select the
    // 8-row strip and 16-row group of the 64-row warpgroup tile.
    const int m0 = (tid & 3);
    const int m1 = ((tid & 127) >> 2) & 7;
    const int m2 = ((tid & 127) >> 5) & 3;
    const int t_row0 = m1 + 16 * m2;

    for (int tl = bid; tl < ntiles; tl += nblocks) {
        int tm = tl / gN, tn = tl % gN;
        for (int i = 0; i < kAccCount; ++i)
            acc[i] = 0.f;
        int prev_slot = -1;
        for (int c = 0; c < nchunks; ++c, ++gg) {
            int slot = gg % kStages;
            uint32_t fph = (uint32_t)((gg / kStages) & 1);
            if (!mb_wait(&full_bar[slot], fph))
                return;
            uint64_t da = desc_k(sA(slot));
            uint64_t da_wg = da + (uint64_t)(wg * 512);
            uint64_t db = TRANSP ? desc_k(sB(slot)) : desc_mn(sB(slot));
            wg_fence();
            for (int kb = 0; kb < kKBlocks; ++kb) {
                int sd = (c == 0 && kb == 0) ? 0 : 1;
                uint64_t dak = da_wg + (uint64_t)(kb * 2);
                uint64_t dbk = TRANSP ? (db + (uint64_t)(kb * 2))
                                      : (db + (uint64_t)(kb * 128));
                if constexpr (BF) {
                    if constexpr (kN == 128) {
                        if constexpr (TRANSP)
                            vkop_wgmma_m64n128_bf16<0>(dak, dbk, acc, sd);
                        else
                            vkop_wgmma_m64n128_bf16<1>(dak, dbk, acc, sd);
                    } else {
                        if constexpr (TRANSP)
                            vkop_wgmma_m64n64_bf16<0>(dak, dbk, acc, sd);
                        else
                            vkop_wgmma_m64n64_bf16<1>(dak, dbk, acc, sd);
                    }
                } else {
                    if constexpr (kN == 128) {
                        if constexpr (TRANSP)
                            vkop_wgmma_m64n128_f16<0>(dak, dbk, acc, sd);
                        else
                            vkop_wgmma_m64n128_f16<1>(dak, dbk, acc, sd);
                    } else {
                        if constexpr (TRANSP)
                            vkop_wgmma_m64n64_f16<0>(dak, dbk, acc, sd);
                        else
                            vkop_wgmma_m64n64_f16<1>(dak, dbk, acc, sd);
                    }
                }
            }
            wg_commit();
            wg_wait<1>();
            // Release the previous stage only after the next group has started;
            // the last stage is released after wg_wait<0> below.
            if (prev_slot >= 0)
                mb_arrive(&empty_bar[prev_slot]);
            prev_slot = slot;
        }
        wg_wait<0>();
        if (prev_slot >= 0)
            mb_arrive(&empty_bar[prev_slot]);

        // Epilogue: each warpgroup stages its 64-row tile one 64-column N
        // chunk at a time in a private buffer and TMA-stores it. All writing
        // threads issue fence.proxy.async before the barrier; one thread per
        // warpgroup issues the store and waits for it before reusing the buffer.
        for (int ci = 0; ci < kNChunks; ++ci) {
            E *my_epi = wg_epi + (size_t)ci * kEpiChunkEls;
            asm volatile("bar.sync %0, 128;\n" ::"r"(wg + 1) : "memory");
            for (int j = 0; j < 8; ++j) {
                int col = 2 * m0 + 8 * j;
                int r = 4 * (ci * 8 + j);
                if constexpr (BF) {
                    __nv_bfloat162 h0 =
                        __floats2bfloat162_rn(acc[r + 0], acc[r + 1]);
                    __nv_bfloat162 h1 =
                        __floats2bfloat162_rn(acc[r + 2], acc[r + 3]);
                    *reinterpret_cast<__nv_bfloat162 *>(my_epi + t_row0 * 64 +
                                                        col) = h0;
                    *reinterpret_cast<__nv_bfloat162 *>(
                        my_epi + (t_row0 + 8) * 64 + col) = h1;
                } else {
                    __half2 h0 = __floats2half2_rn(acc[r + 0], acc[r + 1]);
                    __half2 h1 = __floats2half2_rn(acc[r + 2], acc[r + 3]);
                    *reinterpret_cast<__half2 *>(my_epi + t_row0 * 64 + col) =
                        h0;
                    *reinterpret_cast<__half2 *>(my_epi + (t_row0 + 8) * 64 +
                                                 col) = h1;
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync %0, 128;\n" ::"r"(wg + 1) : "memory");
            if ((tid & 127) == 0) {
                tma_store_2d(my_epi, &td, tn * kN + ci * 64, tm * kM + wg * 64);
                tma_store_commit();
            }
        }
        if ((tid & 127) == 0)
            tma_store_wait0();
        asm volatile("bar.sync %0, 128;\n" ::"r"(wg + 1) : "memory");
    }
}

// Entry points: one per (dtype, tile, layout). The host picks by name from
// CudaBridge.cpp (wgmma_available / gemm_wgmma). Each entry is a separately
// emitted specialization of wgmma_gemm_body (inlined into the entry, so ptxas
// evaluates the wgmma pipeline in the same function rather than across a call).
#define VKOP_WGMMA_ENTRY(NAME, BM, BN, WG, TRANSP, BF)                        \
    extern "C" __global__ void __launch_bounds__(WG * 128 + 32)               \
        NAME(const __grid_constant__ CUtensorMap ta,                          \
             const __grid_constant__ CUtensorMap tb,                          \
             const __grid_constant__ CUtensorMap td, int M, int N, int K,     \
             int smem_size) {                                                 \
        wgmma_gemm_body<BM, BN, WG, TRANSP, BF>(ta, tb, td, M, N, K,          \
                                                smem_size);                   \
    }

VKOP_WGMMA_ENTRY(vkop_wgmma_f16_128, 128, 128, 2, false, false)
VKOP_WGMMA_ENTRY(vkop_wgmma_f16_64x128, 64, 128, 1, false, false)
VKOP_WGMMA_ENTRY(vkop_wgmma_f16_64, 64, 64, 1, false, false)
VKOP_WGMMA_ENTRY(vkop_wgmma_f16_tb_128, 128, 128, 2, true, false)
VKOP_WGMMA_ENTRY(vkop_wgmma_f16_tb_64x128, 64, 128, 1, true, false)
VKOP_WGMMA_ENTRY(vkop_wgmma_f16_tb_64, 64, 64, 1, true, false)
VKOP_WGMMA_ENTRY(vkop_wgmma_bf16_128, 128, 128, 2, false, true)
VKOP_WGMMA_ENTRY(vkop_wgmma_bf16_64x128, 64, 128, 1, false, true)
VKOP_WGMMA_ENTRY(vkop_wgmma_bf16_64, 64, 64, 1, false, true)
VKOP_WGMMA_ENTRY(vkop_wgmma_bf16_tb_128, 128, 128, 2, true, true)
VKOP_WGMMA_ENTRY(vkop_wgmma_bf16_tb_64x128, 64, 128, 1, true, true)
VKOP_WGMMA_ENTRY(vkop_wgmma_bf16_tb_64, 64, 64, 1, true, true)
#undef VKOP_WGMMA_ENTRY

// ---- small-M transposed tiles ------------------------------------------
// wgmma m64 x n{MP} k16, templated transA (0 = K-major A operand, 1 = MN-major
// A operand). transB fixed 0: the matrix A [M][K] is always K-major.
#define VKOP_WGMMA_SMALL_DEF(N, BF)                                           \
    template <int TNA>                                                        \
    __device__ __forceinline__ void vkop_wgmma_small_m64n##N##_##BF(          \
        uint64_t da, uint64_t db, float *d, int sd) {                         \
        if constexpr (N == 8) {                                               \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"             \
                "wgmma.mma_async.sync.aligned.m64n8k16.f32." #BF "." #BF      \
                " {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, 0;\n\t}\n"              \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])              \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        } else if constexpr (N == 16) {                                       \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %10, 0;\n\t"            \
                "wgmma.mma_async.sync.aligned.m64n16k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, 0;\n\t}\n" \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),             \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])              \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        } else if constexpr (N == 24) {                                       \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %14, 0;\n\t"            \
                "wgmma.mma_async.sync.aligned.m64n24k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, "\
                "%15, 0;\n\t}\n"                                              \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),             \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),             \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])            \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        } else if constexpr (N == 32) {                                       \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %18, 0;\n\t"            \
                "wgmma.mma_async.sync.aligned.m64n32k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "  \
                "%16, %17, p, 1, 1, %19, 0;\n\t}\n"                           \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),             \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),             \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),           \
                  "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])          \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        } else if constexpr (N == 40) {                                       \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %22, 0;\n\t"            \
                "wgmma.mma_async.sync.aligned.m64n40k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"    \
                "%16,%17,%18,%19}, %20, %21, p, 1, 1, %23, 0;\n\t}\n"         \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),             \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),             \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),           \
                  "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),         \
                  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])          \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        } else if constexpr (N == 48) {                                       \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %26, 0;\n\t"            \
                "wgmma.mma_async.sync.aligned.m64n48k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"    \
                "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, %27, 0;"\
                "\n\t}\n"                                                     \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),             \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),             \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),           \
                  "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),         \
                  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),         \
                  "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])          \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        } else if constexpr (N == 56) {                                       \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %30, 0;\n\t"            \
                "wgmma.mma_async.sync.aligned.m64n56k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"    \
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, %28, %29, "\
                "p, 1, 1, %31, 0;\n\t}\n"                                     \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),             \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),             \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),           \
                  "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),         \
                  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),         \
                  "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),         \
                  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])          \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        } else {                                                              \
            asm volatile(                                                     \
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %34, 0;\n\t"            \
                "wgmma.mma_async.sync.aligned.m64n64k16.f32." #BF "." #BF     \
                " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"    \
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"    \
                "%30,%31}, %32, %33, p, 1, 1, %35, 0;\n\t}\n"                 \
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),             \
                  "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),             \
                  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),           \
                  "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),         \
                  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),         \
                  "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),         \
                  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),         \
                  "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])          \
                : "l"(da), "l"(db), "r"(int32_t(sd)), "n"(TNA));              \
        }                                                                     \
    }
VKOP_WGMMA_SMALL_DEF(8, f16)
VKOP_WGMMA_SMALL_DEF(16, f16)
VKOP_WGMMA_SMALL_DEF(24, f16)
VKOP_WGMMA_SMALL_DEF(32, f16)
VKOP_WGMMA_SMALL_DEF(40, f16)
VKOP_WGMMA_SMALL_DEF(48, f16)
VKOP_WGMMA_SMALL_DEF(56, f16)
VKOP_WGMMA_SMALL_DEF(64, f16)
VKOP_WGMMA_SMALL_DEF(8, bf16)
VKOP_WGMMA_SMALL_DEF(16, bf16)
VKOP_WGMMA_SMALL_DEF(24, bf16)
VKOP_WGMMA_SMALL_DEF(32, bf16)
VKOP_WGMMA_SMALL_DEF(40, bf16)
VKOP_WGMMA_SMALL_DEF(48, bf16)
VKOP_WGMMA_SMALL_DEF(56, bf16)
VKOP_WGMMA_SMALL_DEF(64, bf16)
#undef VKOP_WGMMA_SMALL_DEF

template <int MP, bool TRANSP, bool BF>
__device__ __forceinline__ void wgmma_small_body(
    const CUtensorMap &tA, const CUtensorMap &tB, const CUtensorMap &tD,
    float *__restrict__ Plane, unsigned int *__restrict__ Counter,
    __nv_bfloat16 *__restrict__ Cb, __half *__restrict__ Ch, int M, int N,
    int K, int KS, int smem_size) {
    using E = typename std::conditional<BF, __nv_bfloat16, __half>::type;
    // 4 stages + 1 KiB alignment slack: 5 CTAs/SM for MP<=16 on H20 (measured
    // fastest for the transposed tiles; 3 stages drops 12% on wide N, 5 stages
    // ties 4 but drops to 3 CTAs/SM).
    constexpr int kSmStages = 4;
    constexpr int kOpbBytes = 64 * kBK * 2;      // B^T tile 64x64 (wgmma A op)
    constexpr int kOpaBytes = MP * kBK * 2;      // A^T tile MPx64 (wgmma B op)
    constexpr int kStBytes = kOpbBytes + kOpaBytes;
    constexpr int kEpiBytes = MP * 64 * 2;
    constexpr int kSmemFor = kSmStages * kStBytes + kEpiBytes + 1024;
    if ((int)smem_size < kSmemFor)
        return;

    extern __shared__ char smem_raw[];
    uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint32_t aligned = (sbase + 1023u) & ~1023u;
    E *pool = (E *)(smem_raw + (aligned - sbase));
    auto sBop = [&](int p) { return pool + (size_t)p * (kStBytes / 2); };
    auto sAop = [&](int p) {
        return pool + (size_t)p * (kStBytes / 2) + kOpbBytes / 2;
    };
    E *epi = pool + (size_t)kSmStages * (kStBytes / 2);

    __shared__ __align__(8) uint64_t full_bar[kSmStages];
    __shared__ __align__(8) uint64_t empty_bar[kSmStages];
    __shared__ int last_flag;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    constexpr int kProdWarp = 4;
    if (tid == 0) {
        for (int p = 0; p < kSmStages; ++p) {
            mb_init(&full_bar[p], 1);
            mb_init(&empty_bar[p], 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    const int gN = (N + 63) / 64;
    const int gM = (M + MP - 1) / MP;
    const int ntiles = gN * gM;
    const int nchunks = (K + kBK - 1) / kBK;
    const int KS_ = KS < 1 ? 1 : KS;
    const int z = blockIdx.z;
    const int rem = nchunks % KS_;
    const int my_chunks = nchunks / KS_ + (z < rem ? 1 : 0);
    const int c0 = z * (nchunks / KS_) + (z < rem ? z : rem);

    // Tile walk. KS==1: persistent (block b walks tiles b, b+nblocks, ...).
    // KS>1: one tile per block (grid = (gN, gM, KS), small by construction).
    const int stride = KS_ > 1 ? ntiles : gridDim.x;
    const int tl0 = KS_ > 1 ? blockIdx.y * gridDim.x + blockIdx.x : blockIdx.x;

    if (warp == kProdWarp) {
        int gg = 0;
        for (int tl = tl0; tl < ntiles; tl += stride) {
            int tm = tl / gN, tn = tl % gN;
            int ar = tm * MP, bc = tn * 64;
            for (int cc = 0; cc < my_chunks; ++cc, ++gg) {
                int slot = gg % kSmStages;
                if (gg >= kSmStages) {
                    uint32_t eph = 1u ^ (uint32_t)((gg / kSmStages) & 1);
                    if (!mb_wait(&empty_bar[slot], eph))
                        return;
                }
                if ((tid & 31) == 0) {
                    mb_expect(&full_bar[slot], kStBytes);
                    int kc = c0 + cc;
                    if (TRANSP) {
                        tma_load_2d(sBop(slot), &tB, kc * kBK, bc,
                                    &full_bar[slot]);
                    } else {
                        tma_load_2d(sBop(slot), &tB, bc, kc * kBK,
                                    &full_bar[slot]);
                    }
                    tma_load_2d(sAop(slot), &tA, kc * kBK, ar,
                                &full_bar[slot]);
                }
            }
        }
        return;
    }

    constexpr int kAccCount = MP / 2;
    float acc[kAccCount];
    int gg = 0;
    const int m0 = (tid & 3);
    const int m1 = ((tid & 127) >> 2) & 7;
    const int m2 = ((tid & 127) >> 5) & 3;
    const int t_row0 = m1 + 16 * m2;

    for (int tl = tl0; tl < ntiles; tl += stride) {
        int tm = tl / gN, tn = tl % gN;
        for (int i = 0; i < kAccCount; ++i)
            acc[i] = 0.f;
        const int gg_tile0 = gg;
        for (int cc = 0; cc < my_chunks; ++cc, ++gg) {
            int slot = gg % kSmStages;
            uint32_t fph = (uint32_t)((gg / kSmStages) & 1);
            if (!mb_wait(&full_bar[slot], fph))
                return;
            uint64_t da = TRANSP ? desc_k(sBop(slot)) : desc_mn(sBop(slot));
            uint64_t db = desc_k(sAop(slot));
            wg_fence();
            for (int kb = 0; kb < kKBlocks; ++kb) {
                int sd = (cc == 0 && kb == 0) ? 0 : 1;
                uint64_t dak = TRANSP ? (da + (uint64_t)(kb * 2))
                                      : (da + (uint64_t)(kb * 128));
                uint64_t dbk = db + (uint64_t)(kb * 2);
                if constexpr (BF) {
                    if constexpr (MP == 8)
                        vkop_wgmma_small_m64n8_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 16)
                        vkop_wgmma_small_m64n16_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 24)
                        vkop_wgmma_small_m64n24_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 32)
                        vkop_wgmma_small_m64n32_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 40)
                        vkop_wgmma_small_m64n40_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 48)
                        vkop_wgmma_small_m64n48_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 56)
                        vkop_wgmma_small_m64n56_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else
                        vkop_wgmma_small_m64n64_bf16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                } else {
                    if constexpr (MP == 8)
                        vkop_wgmma_small_m64n8_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 16)
                        vkop_wgmma_small_m64n16_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 24)
                        vkop_wgmma_small_m64n24_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 32)
                        vkop_wgmma_small_m64n32_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 40)
                        vkop_wgmma_small_m64n40_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 48)
                        vkop_wgmma_small_m64n48_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else if constexpr (MP == 56)
                        vkop_wgmma_small_m64n56_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                    else
                        vkop_wgmma_small_m64n64_f16<TRANSP ? 0 : 1>(
                            dak, dbk, acc, sd);
                }
            }
            wg_commit();
            // One wgmma group in flight (wait_group 1): after this commit the
            // previous chunk's group is complete, so release its stage. The
            // final stage is released after wg_wait<0> below.
            wg_wait<1>();
            if (cc >= 1)
                mb_arrive(&empty_bar[(gg_tile0 + cc - 1) % kSmStages]);
        }
        wg_wait<0>();
        for (int r = (my_chunks > 1 ? my_chunks - 1 : 0); r < my_chunks; ++r)
            mb_arrive(&empty_bar[(gg_tile0 + r) % kSmStages]);

        // Write accumulator into epi[MP][64] (row = M local, col = N local).
        const int ar = tm * MP;
        const int bc = tn * 64;
        if (KS_ == 1) {
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
            for (int g = 0; g < MP / 8; ++g) {
                int ml = 2 * m0 + 8 * g;
                const float v0 = acc[4 * g + 0], v1 = acc[4 * g + 1];
                const float v2 = acc[4 * g + 2], v3 = acc[4 * g + 3];
                if constexpr (BF) {
                    epi[ml * 64 + t_row0] = __float2bfloat16(v0);
                    epi[(ml + 1) * 64 + t_row0] = __float2bfloat16(v1);
                    epi[ml * 64 + t_row0 + 8] = __float2bfloat16(v2);
                    epi[(ml + 1) * 64 + t_row0 + 8] = __float2bfloat16(v3);
                } else {
                    epi[ml * 64 + t_row0] = __float2half(v0);
                    epi[(ml + 1) * 64 + t_row0] = __float2half(v1);
                    epi[ml * 64 + t_row0 + 8] = __float2half(v2);
                    epi[(ml + 1) * 64 + t_row0 + 8] = __float2half(v3);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
            if (tid == 0) {
                tma_store_2d(epi, &tD, bc, ar);
                tma_store_commit();
                tma_store_wait0();
            }
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
        } else {
            // Split-K partial: atomicAdd the fp32 accumulators into the plane.
            // Each output tile has an arrival counter; the last split converts
            // its tile from the fp32 plane to 16-bit C and zeroes the tile
            // (and the counter), so the plane is clean again for the next
            // launch without a second reduce kernel.
            for (int g = 0; g < MP / 8; ++g) {
                const int ml = 2 * m0 + 8 * g;
                const int r0 = ar + ml, r1 = ar + ml + 1;
                const int c0_ = bc + t_row0, c1_ = bc + t_row0 + 8;
                const float v0 = acc[4 * g + 0], v1 = acc[4 * g + 1];
                const float v2 = acc[4 * g + 2], v3 = acc[4 * g + 3];
                if (r0 < M && c0_ < N)
                    atomicAdd(&Plane[(size_t)r0 * N + c0_], v0);
                if (r1 < M && c0_ < N)
                    atomicAdd(&Plane[(size_t)r1 * N + c0_], v1);
                if (r0 < M && c1_ < N)
                    atomicAdd(&Plane[(size_t)r0 * N + c1_], v2);
                if (r1 < M && c1_ < N)
                    atomicAdd(&Plane[(size_t)r1 * N + c1_], v3);
            }
            __threadfence();
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
            if (tid == 0) {
                const unsigned old = atomicAdd(&Counter[tl0], 1u);
                last_flag = (old == (unsigned)(KS_ - 1)) ? 1 : 0;
            }
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
            if (last_flag) {
                __threadfence();
                // Plane channel: 4 cols per thread (float4). N % 8 == 0 and
                // C/D are imported at allocation roots, so Plane rows and C
                // rows are 16-byte aligned at every col multiple of 4.
                constexpr int kVec = MP * 16; // MP*64 / 4
                for (int vi = tid; vi < kVec; vi += 128) {
                    const int lr = vi >> 4, lc = (vi & 15) << 2;
                    const int rr = ar + lr;
                    if (rr >= M)
                        continue;
                    const int cc = bc + lc;
                    if (cc + 3 < N) {
                        const size_t off = (size_t)rr * N + cc;
                        const float4 v = __ldcg(
                            reinterpret_cast<const float4 *>(&Plane[off]));
                        *reinterpret_cast<float4 *>(&Plane[off]) =
                            make_float4(0.f, 0.f, 0.f, 0.f);
                        if constexpr (BF) {
                            __nv_bfloat162 h0 =
                                __floats2bfloat162_rn(v.x, v.y);
                            __nv_bfloat162 h1 =
                                __floats2bfloat162_rn(v.z, v.w);
                            uint2 u;
                            u.x = *reinterpret_cast<unsigned *>(&h0);
                            u.y = *reinterpret_cast<unsigned *>(&h1);
                            *reinterpret_cast<uint2 *>(&Cb[off]) = u;
                        } else {
                            __half2 h0 = __floats2half2_rn(v.x, v.y);
                            __half2 h1 = __floats2half2_rn(v.z, v.w);
                            uint2 u;
                            u.x = *reinterpret_cast<unsigned *>(&h0);
                            u.y = *reinterpret_cast<unsigned *>(&h1);
                            *reinterpret_cast<uint2 *>(&Ch[off]) = u;
                        }
                    } else {
                        for (int k = 0; k < 4 && cc + k < N; ++k) {
                            const size_t off = (size_t)rr * N + cc + k;
                            const float v = __ldcg(&Plane[off]);
                            Plane[off] = 0.f;
                            if constexpr (BF)
                                Cb[off] = __float2bfloat16(v);
                            else
                                Ch[off] = __float2half(v);
                        }
                    }
                }
                asm volatile("bar.sync 1, 128;\n" ::: "memory");
                if (tid == 0)
                    atomicExch(&Counter[tl0], 0u);
            }
        }
    }
}

// Entry points: one per (dtype, B layout, MP). Same signature shape as the
// main entries plus the split-K fp32 plane and its per-output-tile arrival
// counters (unused when KS==1) and the raw C pointers the last split writes.
#define VKOP_WGMMA_SMALL_ENTRY(NAME, MP, TRANSP, BF)                          \
    extern "C" __global__ void __launch_bounds__(160)                         \
        NAME(const __grid_constant__ CUtensorMap tA,                          \
             const __grid_constant__ CUtensorMap tB,                          \
             const __grid_constant__ CUtensorMap tD, float *Plane,            \
             unsigned int *Counter, __nv_bfloat16 *Cb, __half *Ch, int M,     \
             int N, int K, int KS, int smem_size) {                           \
        wgmma_small_body<MP, TRANSP, BF>(tA, tB, tD, Plane, Counter, Cb, Ch,  \
                                         M, N, K, KS, smem_size);             \
    }
#define VKOP_WGMMA_SMALL_MP(MP)                                               \
    VKOP_WGMMA_SMALL_ENTRY(vkop_wgmma_sm_f16_##MP, MP, false, false)          \
    VKOP_WGMMA_SMALL_ENTRY(vkop_wgmma_sm_f16_tb_##MP, MP, true, false)        \
    VKOP_WGMMA_SMALL_ENTRY(vkop_wgmma_sm_bf16_##MP, MP, false, true)          \
    VKOP_WGMMA_SMALL_ENTRY(vkop_wgmma_sm_bf16_tb_##MP, MP, true, true)
VKOP_WGMMA_SMALL_MP(8)
VKOP_WGMMA_SMALL_MP(16)
VKOP_WGMMA_SMALL_MP(32)
#undef VKOP_WGMMA_SMALL_MP
#undef VKOP_WGMMA_SMALL_ENTRY

#else
// Non-sm_90a builds (or host pass) get an empty translation unit: no cubin is
// produced for the wrong arch and the host route declines at runtime.
#endif
