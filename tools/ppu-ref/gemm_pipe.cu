// Does pipelining the staging copy close the gap to the MMA ceiling?
//
// gemm_ablate.cu attributed 8x2 at 4096^3: gather 42%, stage 32%, MMA 29%, and
// the three add up to the total -- nothing overlaps. The cause is the loop
// order in geom_kernels.cu, which issues the next tile's staging and then
// immediately barriers:
//
//     stage(buf ^ 1, ...);   // global loads
//     __syncthreads();       // waits for those loads to land in shared
//     one_k(buf);            // gather + mma
//
// The barrier puts the whole global-load latency on the critical path, so the
// double buffer buys nothing. This file reorders it the way the buffer was
// meant to be used: global -> registers first, then the MMA of the *current*
// tile runs while those loads are in flight, then the registers spill to
// shared for the next iteration.
//
//     ra/rb = load_global(k+1)   // issue loads, do not wait
//     one_k(buf)                 // mma on buf; loads retire underneath
//     shared[buf^1] = ra/rb      // store, one wait, then the barrier
//     __syncthreads()
//
// That is one barrier per K tile instead of two, and the global latency sits
// under the MMA instead of in front of it.
//
// Same geometry and staging layout as geom_kernels (8x2 per subgroup, 256
// threads in 2x4) so the comparison is like for like.
//
// Build: tools/ppu-ref/build-ref-kernel.sh gemm_pipe.cu
// Run:   ./run_ref pipe <M> <N> <K> <iters>

#include <cuda_fp16.h>
#include <mma.h>

using namespace awmma;

template <int AM, int AN>
__device__ void gemm_pipe(const __half *A, const __half *B, float *C, int M,
                          int N, int K) {
  constexpr int ROWS = 2 * AM * 16;
  constexpr int COLS = 4 * AN * 16;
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

  constexpr int AW = ROWS * 16 / 2;   // half2 words in the A tile
  constexpr int BW = 16 * COLS / 2;
  constexpr int NT = 256;
  constexpr int NA = AW / NT, NB = BW / NT;

  const uint *baseA = (const uint *)(A + (long long)tm * K);
  const uint *baseB = (const uint *)(B + tn);

  // Global -> registers. Issued as a block so the loads are all in flight
  // before anything waits on them.
  auto load_global = [&](int k0, uint *ra, uint *rb) {
    const uint *wA = baseA + k0 / 2;
    const uint *wB = baseB + (long long)k0 * pb;
#pragma unroll
    for (int i = 0; i < NA; i++) {
      const int j = tid + i * NT;
      ra[i] = wA[(j / 8) * pa + (j % 8)];
    }
#pragma unroll
    for (int i = 0; i < NB; i++) {
      const int j = tid + i * NT;
      rb[i] = wB[(j / (COLS / 2)) * pb + (j % (COLS / 2))];
    }
  };

  auto store_shared = [&](int buf, const uint *ra, const uint *rb) {
#pragma unroll
    for (int i = 0; i < NA; i++) ((uint *)sA[buf])[tid + i * NT] = ra[i];
#pragma unroll
    for (int i = 0; i < NB; i++) ((uint *)sB[buf])[tid + i * NT] = rb[i];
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

  uint ra[NA], rb[NB];
  const int NS = K / 16;

  // Prologue: fill buffer 0 and make it visible.
  load_global(0, ra, rb);
  store_shared(0, ra, rb);
  __syncthreads();

  int buf = 0;
  for (int s = 0; s < NS; s++) {
    // Issue the next tile's global loads before touching the MMA, so their
    // latency runs underneath it.
    if (s + 1 < NS) load_global((s + 1) * 16, ra, rb);
    one_k(buf);
    if (s + 1 < NS) {
      store_shared(buf ^ 1, ra, rb);  // one wait, here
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
#define PIPE(AM, AN)                                                        \
  __global__ void gemm_pipe_##AM##x##AN(const __half *A, const __half *B,   \
                                        float *C, int M, int N, int K) {    \
    gemm_pipe<AM, AN>(A, B, C, M, N, K);                                    \
  }
PIPE(8, 2)
PIPE(4, 4)
PIPE(4, 8)
PIPE(8, 4)
#undef PIPE
}
