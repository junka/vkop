// PPU tensor-core GEMM geometry sweep -- the reference implementation.
//
// This is the kernel vkop's cooperative-matrix path is measured against. It is
// deliberately written the way a person would write it by hand, without
// consulting what vkop's emitter happens to produce: 256 threads (8 subgroups
// in a 2x4 grid), each subgroup owning AM x AN 16x16 accumulator tiles, double
// buffering over K, a vectorized global->shared staging copy, and nvcc's
// load_matrix_sync / mma_sync for the shared->fragment gather and the multiply.
//
// Keeping it separate from vkop matters. The question "is vkop's translation
// worse than a hand-written kernel" is only meaningful if the hand-written
// kernel was not written by looking at vkop's output. Nothing here is derived
// from shaders/buffer/matmul_coop16.comp except the shared numerical contract
// (fp16 inputs, fp32 accumulate, row-major [M,K] x [K,N]).
//
// Geometry note: AM x AN is per subgroup, so the workgroup footprint is
// (2*AM*16) x (4*AN*16). The measured PPU optimum is 8x2 (256x128), which is
// why vkop's pick_coop_geo defaults there for large shapes; 4x4 is close and
// wins on some shapes. Both are in the sweep so a comparison can always be
// made at the SAME geometry, which is what a codegen comparison needs.
//
// Build: tools/ppu-ref/build-and-run.sh (hgcc's host path is broken; see that
// script for the split device/host build this goes through).

#include <cstdio>
#include <cstdlib>

#include <cuda_fp16.h>
#include <mma.h>

using namespace awmma;

// The body, as a __device__ function so the exported entry points below can
// call it. (A __global__ function cannot call another __global__ one; the
// per-geometry wrappers exist only to give each instantiation a fixed, unmangled
// symbol name.)
template <int AM, int AN, int DB>
__device__ void gemm_ref(const __half *A, const __half *B, float *C, int M,
                         int N, int K) {
  constexpr int ROWS = 2 * AM * 16;  // workgroup output rows
  constexpr int COLS = 4 * AN * 16;  // workgroup output cols
  __shared__ __half sA[DB ? 2 : 1][ROWS * 16];
  __shared__ __half sB[DB ? 2 : 1][16 * COLS];

  const int tid = threadIdx.x;
  const int sg = tid >> 5;
  const int lane = tid & 31;
  const int sgm = sg >> 2, sgn = sg & 3;

  const int tm = blockIdx.y * ROWS;
  const int tn = blockIdx.x * COLS;
  const int pa = K >> 1;  // A row pitch in half2 words
  const int pb = N >> 1;  // B row pitch in half2 words

  fragment<accumulator, 16, 16, 16, float> c[AM][AN];
#pragma unroll
  for (int i = 0; i < AM; i++)
#pragma unroll
    for (int j = 0; j < AN; j++) fill_fragment(c[i][j], 0.0f);

  constexpr int AW = ROWS * 16 / 2;
  constexpr int BW = 16 * COLS / 2;
  constexpr int NT = 256;
  static_assert(AW % NT == 0 && BW % NT == 0, "tile must divide over threads");

  // Vectorized global -> shared staging, one half2 word per thread per step.
  // Each iteration walks a contiguous run of a tile row for every warp, which
  // is the layout that makes the issuer coalesce.
  auto stage = [&](int buf, int k0) {
    const uint *wA = (const uint *)(A + (long long)tm * K + k0);
    const uint *wB = (const uint *)(B + (long long)k0 * N + tn);
#pragma unroll
    for (int i = 0; i < AW / NT; i++) {
      const int j = tid + i * NT;
      const int row = j / (16 / 2), wc = j % (16 / 2);
      ((uint *)sA[buf])[j] = wA[row * pa + wc];
    }
#pragma unroll
    for (int i = 0; i < BW / NT; i++) {
      const int j = tid + i * NT;
      const int row = j / (COLS / 2), wc = j % (COLS / 2);
      ((uint *)sB[buf])[j] = wB[row * pb + wc];
    }
  };

  // One K tile: gather fragments then run every MMA they feed. B fragments are
  // hoisted (they are narrow and reused by every accumulator row); A fragments
  // stay interleaved with the MMAs that consume them, which is what keeps them
  // from competing with the accumulators for registers.
  auto one_k = [&](int buf) {
    fragment<matrix_a, 16, 16, 16, __half, row_major> a[AM];
    fragment<matrix_b, 16, 16, 16, __half, row_major> b[AN];
#pragma unroll
    for (int i = 0; i < AM; i++)
      load_matrix_sync(a[i], sA[buf] + (sgm * AM + i) * 16 * 16, 16);
#pragma unroll
    for (int j = 0; j < AN; j++)
      load_matrix_sync(b[j], sB[buf] + (sgn * AN + j) * 16, COLS);
#pragma unroll
    for (int i = 0; i < AM; i++)
#pragma unroll
      for (int j = 0; j < AN; j++) mma_sync(c[i][j], a[i], b[j], c[i][j]);
  };

  if (DB) {
    stage(0, 0);
    int issued = 1, buf = 0;
    const int NS = K / 16;
    for (int s = 0; s < NS; s++) {
      if (issued < NS) { stage(buf ^ 1, issued * 16); issued++; }
      __syncthreads();
      one_k(buf);
      __syncthreads();
      buf ^= 1;
    }
  } else {
    for (int k0 = 0; k0 < K; k0 += 16) {
      stage(0, k0);
      __syncthreads();
      one_k(0);
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < AM; i++)
#pragma unroll
    for (int j = 0; j < AN; j++)
      store_matrix_sync(C + (long long)(tm + (sgm * AM + i) * 16) * N + tn +
                            (sgn * AN + j) * 16,
                        c[i][j], N, mem_row_major);
}

// One exported entry per geometry. The host driver resolves them by name, so
// adding a geometry means adding a line here and nothing else. extern "C"
// keeps the symbol unmangled, which is what cuModuleGetFunction looks up.
extern "C" {
#define GEOM(AM, AN, DB)                                                    \
  __global__ void gemm_##AM##x##AN##_db##DB(const __half *A,                \
                                            const __half *B, float *C,      \
                                            int M, int N, int K) {          \
    gemm_ref<AM, AN, DB>(A, B, C, M, N, K);                                 \
  }
GEOM(1, 1, 0)
GEOM(2, 1, 1)
GEOM(2, 2, 1)
GEOM(4, 2, 1)
GEOM(8, 2, 1)
GEOM(4, 4, 1)
GEOM(8, 4, 1)
#undef GEOM
}
