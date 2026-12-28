// H3 self-attention on the fp8 (E4M3) tensor pipe: three kernels the op
// launches in sequence, (1) row-wise quantization of Q/K, (2) tile-transposed
// quantization of V, (3) the flash attention kernel itself.
//
// Design notes (measured on b3 / RTX 4000 Ada with real captured H3 tensors,
// S=75904, H=56, D=128):
//
//   * Quantizing Q/K/V inside the attention CTA is hopeless: 33208 CTAs each
//     re-quantize all 75904 KV rows (590x redundant; measured 7953 ms vs the
//     shipped bf16 flash kernel's 2170 ms). Quantizing each tensor once costs
//     19 ms for the whole sequence.
//   * V is pre-quantized TRANSPOSED ([H][D][S_stride] bytes, one scale per
//     (head, BC-row tile)): an 8-bit fragment cannot use ldmatrix.trans, so the
//     transpose happens in the quantize pass and the attention loop stages V
//     with plain 16-byte copies.
//   * Q/K use per-ROW (per-token) E4M3 scales (absmax/448). score =
//     (q~ . k~) * sq[m] * sk[n]: the row scales multiply the finished dot
//     product, computed in registers while quantizing. Measured 15-40% lower
//     error than per-head scales, with no scale table to reduce.
//   * P is E4M3 on a FIXED x448 grid after the online running max:
//     P = exp2(x - m) in (0,1], Pq = e4m3(P * 448). (The shipped Vulkan fp8
//     coop kernel's lazy 1x grid loses the softmax tail under E4M3's 2^-9
//     subnormal floor on H3: 10-14% relL2; x448 costs <0.1% extra.)
//   * The sm_89 e4m3 MMA accumulator keeps only 9 significant bits and
//     truncates toward zero (measured: 4096 + 16.0 survives, +12.0 is lost;
//     16384 stops accumulating). The PV accumulator is therefore flushed into
//     a plain fp32 register sum (osum) every tile; QK chains 4 k32 MMAs into
//     one accumulator (the score keeps fp32-level accuracy).
//   * Optional Walsh-Hadamard rotation (rot=1, Q/K quantize pass only):
//     normalized H128 applied to every Q and K row before quantizing. H is
//     orthogonal so the score is unchanged, and rotating spreads the
//     RoPE-channel outliers of the last H3 blocks over all 128 dims (block-49
//     outlier heads drop from 30-50% to 10-25% relL2); V is not rotated.
//
// Fragment layout (m16n8k32 e4m3, verified by probe):
//   A[4]{row gid k=tig*4..+3, row gid+8, row gid k=+16.., row gid+8} per k32;
//   B[2]{k=tig*4..+3, k=+16..} per n8; C[4]{row gid col 2tig, +1, row gid+8, +1}.
// ldmatrix.x4 reads two n8 groups at once (lanes 0-7/8-15 -> group 0 kh0/kh1,
// lanes 16-23/24-31 -> group 1), halving the LDSM count; the shared planes use
// the F8_PLANE2 XOR swizzle (chunk = row*2 + (kh ^ ((row>>2)&1))) so ldsm sees
// zero bank conflicts.
//
// Geometry: CTA = 128 query rows (8 warps x 16), BC = 64 KV rows per tile,
// D = 128 fixed, shared ~25 KiB.
//
// Seamlessly comparably: same-shape interleaved A/B against the shipped bf16
// flash kernel on the captured block-0 tensors: fp8 1962 ms vs bf16 2172 ms
// (0.903x), fp8-vs-bf16 relL2 0.89%.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#define D 128
#define BR 128
#define BC 64
#define W 8
#define TH (W*32)
#define PS 448.0f
#define L2E 1.4426950408889634f
#define MINIT (-3.402823466e38f)

__device__ __forceinline__ float e2(float x){float r;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(r):"f"(x));return r;}
__device__ __forceinline__ unsigned short c2(float a,float b){unsigned short o;asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n":"=h"(o):"f"(a),"f"(b));return o;}
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned a){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a));
}
__device__ __forceinline__ void ldsm_x2(unsigned (&r)[2], unsigned a){
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n":"=r"(r[0]),"=r"(r[1]):"r"(a));
}
__device__ __forceinline__ float qmax(float v){v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));return fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));}
__device__ __forceinline__ float qsum(float v){v+=__shfl_xor_sync(0xffffffffu,v,1);return v+__shfl_xor_sync(0xffffffffu,v,2);}
__device__ __forceinline__ unsigned smem_u32(const void*p){return (unsigned)__cvta_generic_to_shared(p);}
// Bank-conflict-free 16B chunk index for plane [row][2 halves]: the second
// half of rows 4..7 is XORed, spreading an 8-row ldsm over 8 distinct 4-bank
// groups (F8_PLANE2 from the fp8 GEMM).
__device__ __forceinline__ int swz2(int row, int kh) { return (row*2) + (kh ^ ((row>>2)&1)); }

// planes: sK [kc(4)][row(64)][32B] (offset (kc*128+row*2+kh)*16),
//         sVt [qc(2)][dim(128)][32B] (offset (qc*256+dim*2+kh)*16),
//         sP/warp [qc(2)][row(16)][32B] (offset (qc*32+row*2+kh)*16),
//         sQ [kc(4)][row(128)][32B] (reuses sK+sVt).
constexpr int SK = 0;
constexpr int SV = SK + BC*D;
constexpr int SP = SV + D*BC;
constexpr int SQS = SP + W*16*BC;
constexpr int SKS = SQS + BR*4;
constexpr int SVS = SKS + BC*4;
constexpr int SHM = SVS + 16;
constexpr int SQ = SK;
static_assert(BR*D == BC*D*2, "Q plane == K+V");

extern "C" __global__ void vkop_attn_h3f8_quant_rows(const __nv_bfloat16 *src, unsigned char *dst, float *scale,
                           int S, int H, int rot) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.y;
    const int r = blockIdx.x;
    if (r >= S) return;
    const __nv_bfloat16 *p = src + ((size_t)r * H + h) * D;
    const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(p) + lane);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    if (rot) {
        {
            const float a=v[0],b=v[1],c=v[2],d=v[3];
            v[0]=a+b; v[1]=a-b; v[2]=c+d; v[3]=c-d;
        }
        {
            const float a=v[0],b=v[1],c=v[2],d=v[3];
            v[0]=a+c; v[1]=b+d; v[2]=a-c; v[3]=b-d;
        }
#pragma unroll
        for (int bit=1;bit<32;bit<<=1){
            const bool neg=(lane&bit)!=0;
#pragma unroll
            for (int e=0;e<4;++e){ const float o=__shfl_xor_sync(0xffffffffu,v[e],bit); v[e]=neg?(o-v[e]):(v[e]+o); }
        }
#pragma unroll
        for (int e=0;e<4;++e) v[e]*=0.08838834764831845f;
    }
    float a = fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
#pragma unroll
    for (int o=16;o>0;o>>=1) a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,o));
    const float sc = fmaxf(a,1e-12f)/PS;
    const float inv = 1.0f/sc;
    const unsigned c = (unsigned)c2(v[0]*inv,v[1]*inv) | ((unsigned)c2(v[2]*inv,v[3]*inv)<<16);
    *reinterpret_cast<unsigned *>(dst + ((size_t)r*H + h)*D + lane*4) = c;
    if (lane==0) scale[(size_t)r*H + h] = sc;
}


// Quantize V tile-transposed (bf16 [S,H,D] -> bytes [H][D][S_stride]) with one
// scale per (tile, head).
extern "C" __global__ void vkop_attn_h3f8_quant_v_tile(const __nv_bfloat16 *src, unsigned char *dst,
                               float *svt, int S, int H, int S_stride) {
    const int t = blockIdx.x, h = blockIdx.y;
    __shared__ float sb[BC][D];
    const int t0 = t * BC;
    const int tid = threadIdx.x; // 256
    // load [BC][D] bf16 -> float shared
    for (int i = tid; i < BC * (D/2); i += blockDim.x) {
        const int r = i / (D/2), c = i % (D/2);
        const int j = t0 + r;
        if (j < S) {
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(
                src + ((size_t)j*H + h)*D) + c);
            const __nv_bfloat162 bb = *reinterpret_cast<const __nv_bfloat162*>(&w);
            const float2 f = __bfloat1622float2(bb);
            sb[r][2*c] = f.x; sb[r][2*c+1] = f.y;
        } else { sb[r][2*c] = 0.f; sb[r][2*c+1] = 0.f; }
    }
    __syncthreads();
    float mx = 0.f;
    for (int r = tid; r < BC; r += blockDim.x)
        for (int d = 0; d < D; ++d) mx = fmaxf(mx, fabsf(sb[r][d]));
    for (int o=16;o>0;o>>=1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu,mx,o));
    __shared__ float red[W];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    __shared__ float smax;
    if (tid == 0) {
        float tm = 0.f;
        for (int i = 0; i < W; ++i) tm = fmaxf(tm, red[i]);
        smax = fmaxf(tm, 1e-12f) / PS;
    }
    __syncthreads();
    const float sc = smax, inv = 1.0f/sc;
    if (tid == 0) svt[(size_t)t*H + h] = sc;
    // write transposed bytes: dst[(h*D + dim)*S_stride + j], 4 kv rows at a time
    for (int i = tid; i < D * (BC/4); i += blockDim.x) {
        const int dim = i / (BC/4), c4 = i % (BC/4);
        const int r0 = c4 * 4;
        unsigned w = 0;
        for (int e = 0; e < 4; ++e) {
            const int j = t0 + r0 + e;
            const unsigned char v = (j < S)
                ? (unsigned char)(c2(sb[r0+e][dim]*inv, 0.f) & 0xff) : 0u;
            w |= (unsigned)v << (8*e);
        }
        if (t0 + r0 < S) {
            const int n = min(4, S - (t0 + r0));
            if (n == 4) *reinterpret_cast<unsigned*>(dst + ((size_t)h*D + dim)*S_stride + t0 + r0) = w;
            else {
                for (int e = 0; e < n; ++e)
                    dst[((size_t)h*D + dim)*S_stride + t0 + r0 + e] = (w >> (8*e)) & 0xff;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(TH)
vkop_attn_flash_h3f8(const unsigned char *qb, const unsigned char *kb, const unsigned char *vtb,
           const float *sq, const float *sk, const float *svt,
           __nv_bfloat16 *out, int H, int L, int qrows, int S_stride, float scale) {
    extern __shared__ __align__(16) unsigned char shm[];
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31, gid=lane>>2, tig=lane&3;
    const int ntiles=(qrows+BR-1)/BR, h=blockIdx.x/ntiles, tile=blockIdx.x-h*ntiles;
    const int row0=tile*BR;
    unsigned char *sK=shm+SK, *sVt=shm+SV, *sP=shm+SP+warp*16*BC;
    float *sQs=(float*)(shm+SQS), *sKs=(float*)(shm+SKS), *sVs=(float*)(shm+SVS);
    const unsigned char *qp = qb + (size_t)row0*H*D + (size_t)h*D;
    const unsigned char *kp = kb + (size_t)h*D;
    const unsigned char *vtp = vtb + (size_t)h*D*S_stride;

    // Q prologue: copy to sQ plane, load A fragments, stash scales in regs.
    for (int it=tid; it<BR*8; it+=TH) {
        const int r=it/8, c=it%8, kc=c/2, kh=c%2;
        uint4 v=make_uint4(0,0,0,0);
        if (row0+r<qrows) v=__ldg(reinterpret_cast<const uint4*>(qp + (size_t)r*H*D + c*16));
        *reinterpret_cast<uint4*>(shm + SQ + (kc*256 + swz2(r,kh))*16) = v;
    }
    for (int r=tid; r<BR; r+=TH) sQs[r] = (row0+r<qrows) ? sq[(size_t)(row0+r)*H + h] : 1.0f;
    __syncthreads();
    unsigned qf[4][4];
    {
        const int kh = lane>>4, row = warp*16 + (lane&15);
#pragma unroll
        for (int kc=0; kc<4; ++kc)
            ldsm_x4(qf[kc], smem_u32(shm + SQ + (kc*256 + swz2(row,kh))*16));
    }
    const float sq0 = sQs[warp*16+gid], sq1 = sQs[warp*16+gid+8];
    __syncthreads();

    float m0=MINIT,m1=MINIT,l0=0,l1=0;
    float osum[16][4];
#pragma unroll
    for(int n=0;n<16;++n){ osum[n][0]=osum[n][1]=osum[n][2]=osum[n][3]=0.f; }
    const float scl2e = scale*L2E;
    float sv_run = 0.f;

    // per-thread staging indices: 512 16B chunks per tile, 2 per thread
    const int kc0 = (tid % 8) / 2, kh0 = (tid % 8) % 2, kr0 = tid / 8;
    const int kc1 = ((tid+TH) % 8) / 2, kh1 = ((tid+TH) % 8) % 2, kr1 = (tid+TH) / 8;
    // V: chunk index it -> dim = it/4, c16 = it%4 (kv chunk)
    const int vd0 = tid / 4, vc0 = tid % 4;
    const int vd1 = (tid+TH) / 4, vc1 = (tid+TH) % 4;
    auto ld_kv = [&](int tbase, uint4 &kA, uint4 &kB, uint4 &vA, uint4 &vB) {
        const int j0 = tbase + kr0, j1 = tbase + kr1;
        kA = (j0 < L) ? __ldg(reinterpret_cast<const uint4*>(kp + (size_t)j0*H*D + (tid%8)*16)) : make_uint4(0,0,0,0);
        kB = (j1 < L) ? __ldg(reinterpret_cast<const uint4*>(kp + (size_t)j1*H*D + ((tid+TH)%8)*16)) : make_uint4(0,0,0,0);
        vA = (tbase + vc0*16 < L) ? __ldg(reinterpret_cast<const uint4*>(vtp + (size_t)vd0*S_stride + tbase + vc0*16)) : make_uint4(0,0,0,0);
        vB = (tbase + vc1*16 < L) ? __ldg(reinterpret_cast<const uint4*>(vtp + (size_t)vd1*S_stride + tbase + vc1*16)) : make_uint4(0,0,0,0);
    };
    uint4 pKA, pKB, pVA, pVB;
    ld_kv(0, pKA, pKB, pVA, pVB);

    for (int t0=0; t0<L; t0+=BC) {
        // store prefetched K and V into plane layouts
        *reinterpret_cast<uint4*>(sK + (kc0*128 + swz2(kr0,kh0))*16) = pKA;
        *reinterpret_cast<uint4*>(sK + (kc1*128 + swz2(kr1,kh1))*16) = pKB;
        *reinterpret_cast<uint4*>(sVt + ((vc0/2)*256 + swz2(vd0, vc0%2))*16) = pVA;
        *reinterpret_cast<uint4*>(sVt + ((vc1/2)*256 + swz2(vd1, vc1%2))*16) = pVB;
        for (int r=tid; r<BC; r+=TH) sKs[r] = (t0+r<L) ? sk[(size_t)(t0+r)*H + h] : 1.0f;
        if (tid==0) sVs[0] = svt[(size_t)(t0/BC)*H + h];
        __syncthreads();
        const float svtile = sVs[0];
        if (sv_run > 0.f) {
            const float f=sv_run/svtile;
            if (f!=1.0f) {
#pragma unroll
                for(int n=0;n<16;++n){ osum[n][0]*=f; osum[n][1]*=f; osum[n][2]*=f; osum[n][3]*=f; }
            }
        }
        sv_run = svtile;

        // QK: group the 8 ldsm per kc then the 8 mma (ILP)
        float sc[8][4];
#pragma unroll
        for(int j=0;j<8;++j) for(int c=0;c<4;++c) sc[j][c]=0.f;
        // B fragment pairs: one ldsm_x4 reads n8 groups 2p and 2p+1
        // (lanes 0-7/8-15 -> group 2p kh0/kh1; lanes 16-23/24-31 -> 2p+1).
        const int bkh = (lane>>3)&1, brow = lane&7, bgrp = (lane>>4)&1;
#pragma unroll
        for (int kc=0;kc<4;++kc) {
#pragma unroll
            for (int p=0;p<4;++p) {
                const int row = (2*p + bgrp)*8 + brow;
                unsigned bb[4];
                ldsm_x4(bb, smem_u32(sK + (kc*128 + swz2(row,bkh))*16));
                const unsigned b0[2] = {bb[0], bb[1]};
                const unsigned b1[2] = {bb[2], bb[3]};
                mma(sc[2*p], qf[kc], b0);
                mma(sc[2*p+1], qf[kc], b1);
            }
        }
        if (t0 + BC < L) ld_kv(t0 + BC, pKA, pKB, pVA, pVB);
        // softmax
        const float sqk0=sq0*scl2e, sqk1=sq1*scl2e;
        float mx0=MINIT,mx1=MINIT;
#pragma unroll
        for(int nt=0;nt<8;++nt){
            const int jc=nt*8+2*tig;
            const float k0=sKs[jc], k1=sKs[jc+1];
            const float a0=(jc<L)?sc[nt][0]*sqk0*k0:-INFINITY;
            const float a1=(jc+1<L)?sc[nt][1]*sqk0*k1:-INFINITY;
            const float b0=(jc<L)?sc[nt][2]*sqk1*k0:-INFINITY;
            const float b1=(jc+1<L)?sc[nt][3]*sqk1*k1:-INFINITY;
            sc[nt][0]=a0;sc[nt][1]=a1;sc[nt][2]=b0;sc[nt][3]=b1;
            mx0=fmaxf(mx0,fmaxf(a0,a1)); mx1=fmaxf(mx1,fmaxf(b0,b1));
        }
        mx0=qmax(mx0); mx1=qmax(mx1);
        const float mn0=fmaxf(m0,mx0), mn1=fmaxf(m1,mx1);
        const float al0=e2(m0-mn0), al1=e2(m1-mn1);
        float ls0=0,ls1=0;
#pragma unroll
        for(int nt=0;nt<8;++nt){
            const int jc=nt*8+2*tig;
            const float p00=e2(sc[nt][0]-mn0), p01=e2(sc[nt][1]-mn0);
            const float p10=e2(sc[nt][2]-mn1), p11=e2(sc[nt][3]-mn1);
            ls0+=p00+p01; ls1+=p10+p11;
            const int qc = jc >> 5, kh = (jc >> 4) & 1, cc = jc & 15;
            *reinterpret_cast<unsigned short*>(sP + ((qc*32 + swz2(gid, kh))*16) + cc) = c2(p00*PS, p01*PS);
            *reinterpret_cast<unsigned short*>(sP + ((qc*32 + swz2(gid+8, kh))*16) + cc) = c2(p10*PS, p11*PS);
        }
        ls0=qsum(ls0); ls1=qsum(ls1);
        l0=l0*al0+ls0; l1=l1*al1+ls1; m0=mn0; m1=mn1;
#pragma unroll
        for(int n=0;n<16;++n){ osum[n][0]*=al0; osum[n][1]*=al0; osum[n][2]*=al1; osum[n][3]*=al1; }
        __syncwarp();
        // PV
        unsigned pa[2][4];
        {
            const int kh=lane>>4, row=(lane&15);
#pragma unroll
            for (int qc=0;qc<2;++qc)
                ldsm_x4(pa[qc], smem_u32(sP + ((qc*32 + swz2(row, kh))*16)));
        }
        const int vkh=(lane>>3)&1, vdim=lane&7, vgrp=(lane>>4)&1;
#pragma unroll
        for(int p=0;p<8;++p){
            const int dim = (2*p + vgrp)*8 + vdim;
            unsigned bq[2][4];
            ldsm_x4(bq[0], smem_u32(sVt + ((0*256 + swz2(dim, vkh))*16)));
            ldsm_x4(bq[1], smem_u32(sVt + ((1*256 + swz2(dim, vkh))*16)));
#pragma unroll
            for (int g=0;g<2;++g) {
                const unsigned b0[2] = {bq[0][2*g], bq[0][2*g+1]};
                const unsigned b1[2] = {bq[1][2*g], bq[1][2*g+1]};
                float acc[4]={0,0,0,0};
                mma(acc, pa[0], b0);
                mma(acc, pa[1], b1);
                const int nn = 2*p + g;
                osum[nn][0]+=acc[0];osum[nn][1]+=acc[1];osum[nn][2]+=acc[2];osum[nn][3]+=acc[3];
            }
        }
        __syncthreads();
    }
    const float inv0=sv_run/(PS*(l0+1e-30f)), inv1=sv_run/(PS*(l1+1e-30f));
    const int qs0=row0+warp*16+gid, qs1=qs0+8;
    if (qs0<qrows){
        __nv_bfloat16 *o = out + ((size_t)qs0*H + h)*D;
#pragma unroll
        for(int nt=0;nt<16;++nt){ const int d=nt*8+2*tig; *reinterpret_cast<__nv_bfloat162*>(o+d)=__floats2bfloat162_rn(osum[nt][0]*inv0,osum[nt][1]*inv0); }
    }
    if (qs1<qrows){
        __nv_bfloat16 *o = out + ((size_t)qs1*H + h)*D;
#pragma unroll
        for(int nt=0;nt<16;++nt){ const int d=nt*8+2*tig; *reinterpret_cast<__nv_bfloat162*>(o+d)=__floats2bfloat162_rn(osum[nt][2]*inv1,osum[nt][3]*inv1); }
    }
}
