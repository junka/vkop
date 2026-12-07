// Where the reference GEMM's time actually goes.
//
// geom_kernels.cu reaches 40 TFLOPS at 2048^3 against a measured 137 TFLOPS
// MMA ceiling, so 71% of the time is not the multiply. This file attributes it
// by rebuilding the same kernel with one stage at a time removed, and with a
// K loop whose trip count is a runtime argument so the denominator is the same
// for every variant.
//
// The variants are not meant to produce correct output (a couple cannot); they
// exist only to be timed. Each one keeps the loop and barrier structure of the
// real kernel so a difference is attributable to the stage named.
//
//   full      stage + gather + mma      (must match geom_kernels' 8x2)
//   no_mma    stage + gather            feed cost alone
//   no_gather stage + mma               staging cost alone, fragments reused
//   no_stage  gather + mma              compute cost alone, stale shared data
//   mma_only  mma                       the ceiling at this grid, sanity check
//
// Build: tools/ppu-ref/build-ref-kernel.sh gemm_ablate.cu
// Run:   ./run_ref ablate <M> <N> <K> <iters>   (see run_ref.cpp)

#include <cuda_fp16.h>
#include <mma.h>

using namespace awmma;

// 8x2 per subgroup, 256 threads in a 2x4 grid: the geometry geom_kernels
// measured fastest at every large shape, so attributing its time is the most
// useful thing to do.
constexpr int AM = 8, AN = 2;
constexpr int ROWS = 2 * AM * 16;  // 256
constexpr int COLS = 4 * AN * 16;  // 128

enum { kFull = 0, kNoMma = 1, kNoGather = 2, kNoStage = 3, kMmaOnly = 4 };

template <int MODE>
__device__ void ablate(const __half *A, const __half *B, float *C, int M, int N,
                       int K) {
  __shared__ __half sA[2][ROWS * 16];
  __shared__ __half sB[2][16 * COLS];

  const int tid = threadIdx.x;
  const int sg = tid >> 5;
  const int sgm = sg >> 2, sgn = sg & 3;

  const int tm = blockIdx.y * ROWS;
  const int tn = blockIdx.x * COLS;
  const int pa = K >> 1;
  const int pb = N >> 1;

  fragment<accumulator, 16, 16, 16, float> c[AM][AN];
#pragma unroll
  for (int i = 0; i < AM; i++)
#pragma unroll
    for (int j = 0; j < AN; j++) fill_fragment(c[i][j], 0.0f);

  constexpr int AW = ROWS * 16 / 2;
  constexpr int BW = 16 * COLS / 2;
  constexpr int NT = 256;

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

  // mma_only: gather once outside the loop, then the loop is pure MMA. This is
  // the ceiling reproduced at the real grid, so the other rows have the right
  // denominator even though the grid is far from the 1024-block probe.
  fragment<matrix_a, 16, 16, 16, __half, row_major> ra[AM];
  fragment<matrix_b, 16, 16, 16, __half, row_major> rb[AN];
  if (MODE == kMmaOnly) {
#pragma unroll
    for (int i = 0; i < AM; i++)
      load_matrix_sync(ra[i], sA[0] + (sgm * AM + i) * 16 * 16, 16);
#pragma unroll
    for (int j = 0; j < AN; j++)
      load_matrix_sync(rb[j], sB[0] + (sgn * AN + j) * 16, COLS);
  }

  if (MODE == kMmaOnly) {
    for (int s = 0; s < K / 16; s++) {
#pragma unroll
      for (int i = 0; i < AM; i++)
#pragma unroll
        for (int j = 0; j < AN; j++) mma_sync(c[i][j], ra[i], rb[j], c[i][j]);
    }
  } else {
    stage(0, 0);
    int issued = 1, buf = 0;
    const int NS = K / 16;
    for (int s = 0; s < NS; s++) {
      if (MODE != kNoStage && issued < NS) { stage(buf ^ 1, issued * 16); issued++; }
      __syncthreads();
      if (MODE == kNoMma) {
        // Gather, but do not multiply. The accumulators are folded under a
        // runtime-true branch so the compiler cannot drop the loads.
        fragment<matrix_a, 16, 16, 16, __half, row_major> a[AM];
        fragment<matrix_b, 16, 16, 16, __half, row_major> b[AN];
#pragma unroll
        for (int i = 0; i < AM; i++)
          load_matrix_sync(a[i], sA[buf] + (sgm * AM + i) * 16 * 16, 16);
#pragma unroll
        for (int j = 0; j < AN; j++)
          load_matrix_sync(b[j], sB[buf] + (sgn * AN + j) * 16, COLS);
        if (A == nullptr) {  // never taken; keeps a/b live
          mma_sync(c[0][0], a[0], b[0], c[0][0]);
          if (AM > 1) mma_sync(c[1][0], a[1], b[0], c[1][0]);
        }
      } else if (MODE == kNoGather) {
        static_assert(AM > 0, "");
#pragma unroll
        for (int i = 0; i < AM; i++)
#pragma unroll
          for (int j = 0; j < AN; j++) mma_sync(c[i][j], ra[i], rb[j], c[i][j]);
      } else {
        one_k(buf);
      }
      __syncthreads();
      buf ^= 1;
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

extern "C" {
#define ABL(NAME, MODE)                                                     \
  __global__ void gemm_##NAME(const __half *A, const __half *B, float *C,    \
                              int M, int N, int K) {                        \
    ablate<MODE>(A, B, C, M, N, K);                                         \
  }
ABL(full, kFull)
ABL(no_mma, kNoMma)
ABL(no_gather, kNoGather)
ABL(no_stage, kNoStage)
ABL(mma_only, kMmaOnly)
#undef ABL
}
