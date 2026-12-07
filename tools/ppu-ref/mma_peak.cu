// The tensor-core instruction ceiling: an MMA loop with nothing else in it.
//
// WHY THIS IS SEPARATE FROM THE GEMM SWEEP
// ----------------------------------------
// A GEMM can never reach the MMA's peak -- it has to stage, synchronize and
// feed the fragments. Quoting a GEMM's TFLOPS without a denominator invites the
// wrong conclusion ("coopmat uses tensor cores, so it should be near peak").
// This kernel supplies the denominator: fragments live in shared memory and are
// loaded once, then the loop below issues nothing but `mma_sync`. Whatever it
// measures is what the instruction can do; every GEMM's distance from it is
// staging cost, not translation cost.
//
// The loop count is a runtime argument so the host can amortize the launch and
// shared-load prologue out of the measurement. The compiler cannot hoist the
// MMA out of the loop: mma_sync writes the accumulator it reads.
//
// Build: tools/ppu-ref/build-and-run.sh (see that script for the split
// device/host build hgcc's broken host path forces).

#include <cuda_fp16.h>
#include <mma.h>

using namespace awmma;

// A trivial kernel to isolate the launch path from the MMA kernel: if this one
// runs, a failure in mma_peak is the kernel's; if it does not, it is the host
// driver's launch setup.
extern "C" __global__ void noop_fill(float *C, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) C[i] = static_cast<float>(i);
}

// One MMA per thread per iteration, from fragments that stay resident.
//
// Deliberately mirrors the known-good shape from the working wmma probe on this
// device: ONE 256-half shared buffer per operand, loaded by all threads, and
// `load_matrix_sync<awmma::tile_16x1>` with the row pitch given in the
// matrix_load_params. A per-subgroup [8][256] buffer indexed by sg faults here
// (KI out of range) -- the fragment loader's address computation is tied to the
// base pointer it is handed, so every subgroup must read its tile from the same
// shared base the loader expects.
extern "C" __global__ void mma_peak(const __half *A, const __half *B, float *C,
                                    int iters) {
  __shared__ __half sA[256];
  __shared__ __half sB[256];

  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    sA[i] = A[i];
    sB[i] = B[i];
  }
  __syncthreads();

  fragment<accumulator, 16, 16, 16, float> c;
  fragment<matrix_a, 16, 16, 16, __half, row_major> a;
  fragment<matrix_b, 16, 16, 16, __half, row_major> b;
  fill_fragment(c, 0.0f);

  matrix_load_params q(0, 0, 16, 16, 0);
  load_matrix_sync<awmma::tile_16x1>(a, sA, q);
  load_matrix_sync<awmma::tile_16x1>(b, sB, q);

  for (int i = 0; i < iters; i++) {
    mma_sync(c, a, b, c);
  }

  // Every thread owns 8 accumulator values of the 16x16 tile; store them in a
  // layout the host can check without depending on the fragment's internal
  // element order.
  store_matrix_sync(C, c, 16, mem_row_major);
}
