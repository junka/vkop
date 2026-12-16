// What does ldmatrix.x4.trans actually return, and does it depend on the
// swizzle? This settles both, and the answer is what makes (or breaks) the
// B-fragment pairing in kernels/gemm_f16_swz.cu (-DBPAIR).
//
// The shipped kernel reads B with one ldmatrix.x2.trans per n8 group: NT =
// WTN/8 = 8 groups per warp per stage, i.e. 8 instructions to move the same
// 4 KiB that A moves in 4 x4 reads. Pairing two groups into one x4.trans halves
// that, and only works if the register mapping is fixed regardless of which
// columns each lane addresses -- because this kernel's XOR swizzle makes
// adjacent groups land in a lane-dependent column order.
//
// Run: ./ldsm_x4_trans_probe
//
// Result on b3 (RTX 4000 Ada), lanes 0-3 shown; cols differ per lane:
//
//   lane0 colblk=0 | x4: 0000 0080 0008 0088 | own: 0000 0080 | partner: 0008 0088
//   lane1 colblk=1 | x4: 0020 00a0 0028 00a8 | own: 0020 00a0 | partner: 0028 00a8
//
// So {r0,r1} is ALWAYS the fragment addressed by this lane (from lanes 0-15's
// addresses) and {r2,r3} the one addressed by the lane 16 above it (from lanes
// 16-31's addresses), independent of the column values. An x4 is therefore
// expressible as "one x2 for me, one x2 for my partner lane" -- which is exactly
// the pairing form.
//
// THE PAIRING THAT FOLLOWS FROM IT STILL LOSES ON THIS CARD: it costs +10
// registers (201 -> 211) for 8 fewer LDSM per stage, and measures 2.0% slower
// at 4096^3 (interleaved, 9 rounds, cuBLAS bracketed at 96.0-96.5). The cost is
// the per-iteration (a0,a1) select; B already carries an 8-entry address table
// where A carries 4 coarse indices, so folding the table does not come free.
// -DBPAIR defaults to 0 and the PTX is byte-identical to the shipped kernel.
#include <cstdio>

__global__ void k() {
    __shared__ unsigned short s[16][16];
    for (int i = threadIdx.x; i < 256; i += 32) s[i / 16][i % 16] = (unsigned short)i;
    __syncthreads();
    const int lane = threadIdx.x & 31, half = lane >> 4;
    const unsigned base = (unsigned)__cvta_generic_to_shared(&s[0][0]);
    // Contrive the swizzle's effect: every lane wants a different column block,
    // and the upper half of the warp addresses the PARTNER column, not its own.
    const int colblk = (lane & 15) & 1;
    const int col_x4 = half ? (colblk ^ 1) : colblk;
    unsigned o[4] = {0, 0, 0, 0}, c0[2] = {0, 0}, c1[2] = {0, 0};
    const unsigned a4 = base + (lane & 15) * 32 + col_x4 * 16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]) : "r"(a4) : "memory");
    const unsigned a2 = base + (lane & 15) * 32 + colblk * 16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(c0[0]), "=r"(c0[1]) : "r"(a2) : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(c1[0]), "=r"(c1[1]) : "r"(a2 + (colblk ? -16 : 16)) : "memory");
    if (lane < 4)
        printf("lane%d colblk=%d | x4: %04x %04x %04x %04x | own: %04x %04x | "
               "partner: %04x %04x\n",
               lane, colblk, o[0] & 0xffff, o[1] & 0xffff, o[2] & 0xffff,
               o[3] & 0xffff, c0[0] & 0xffff, c0[1] & 0xffff, c1[0] & 0xffff,
               c1[1] & 0xffff);
}

int main() {
    k<<<1, 32>>>();
    printf("sync=%s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    return 0;
}
