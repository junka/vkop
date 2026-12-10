// cp.async pipelined fp16 GEMM — device code only, meant to be compiled to PTX
// and loaded through VK_NV_cuda_kernel_launch (see the host probe next to this
// file). Not a standalone program: no main, no cuda_runtime.h, so the PTX has
// no host stub and no fatbin wrapper.
//
// C[M,N] = A[M,K] * B[K,N]; A, B __half (row-major), C __half fp32-accumulated.
// 256x128x32 tile, 256 threads (8 warps as 2x4), warp tile 128x32, 3-stage
// cp.async. Verified correct on b3 (RTX 4000 Ada) at ~57 TF/s for 4096^3,
// vs vkop's coopmat path ~40 and cuBLAS 96.
//
// The kernel takes raw device pointers, which is exactly what vkop's BDA
// buffers hand out (VulkanBuffer::getDeviceAddress()), so a later bridge passes
// the same addresses a cuLaunchKernel would.
#include <cuda_fp16.h>

#define BM 256
#define BN 128
#define BK 32
#define STAGES 3
#define WM 2
#define WN 4
#define WTM 128
#define WTN 32
#define MT (WTM / 16)
#define NT (WTN / 8)
#define WARPS (WM * WN)
#define THREADS (WARPS * 32)

#define SA_STRIDE (BK + 8)
#define SB_STRIDE (BN + 8)
#define SA_STAGE (BM * SA_STRIDE)
#define SB_STAGE (BK * SB_STRIDE)
#define SMEM_BYTES ((SA_STAGE + SB_STAGE) * STAGES * 2)

#define NA_CH (BM * BK / 8)
#define NB_CH (BK * BN / 8)
#define CHUNK_ITERS ((NA_CH + NB_CH + THREADS - 1) / THREADS)

__device__ __forceinline__ void cpa16(void *s, const void *g) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cpa_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template <int N>
__device__ __forceinline__ void cpa_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned a) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

extern "C" __global__ void __launch_bounds__(THREADS, 1)
gemm_cpasync(const __half *__restrict__ A, const __half *__restrict__ B,
             __half *__restrict__ C, int M, int N, int K) {
    extern __shared__ __half smem[];
    __half *sA = smem;
    __half *sB = smem + SA_STAGE * STAGES;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int KT = K / BK;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;

    auto issue = [&](int kt, int buf) {
        __half *dA = sA + buf * SA_STAGE;
        __half *dB = sB + buf * SB_STAGE;
        const __half *gA = A + (size_t)bm * K + kt * BK;
        const __half *gB = B + (size_t)(kt * BK) * N + bn;
#pragma unroll
        for (int i = 0; i < CHUNK_ITERS; i++) {
            int ci = tid + i * THREADS;
            if (ci < NA_CH) {
                int row = ci / (BK / 8), c8 = (ci % (BK / 8)) * 8;
                cpa16(dA + row * SA_STRIDE + c8, gA + (size_t)row * K + c8);
            } else if (ci - NA_CH < NB_CH) {
                int cj = ci - NA_CH;
                int k = cj / (BN / 8), c8 = (cj % (BN / 8)) * 8;
                cpa16(dB + k * SB_STRIDE + c8, gB + (size_t)k * N + c8);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < KT) issue(s, s);
        cpa_commit();
    }

    auto compute = [&](int buf) {
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; k16++) {
            const int k0 = k16 * 16;
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const __half *p = sA + buf * SA_STAGE +
                                  (wm * WTM + mt * 16 + (lane & 15)) * SA_STRIDE +
                                  k0 + ((lane >> 4) << 3);
                ldsm_x4(a[mt], smem_u32(p));
            }
            unsigned b[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const __half *p = sB + buf * SB_STAGE +
                                  (k0 + (lane & 15)) * SB_STRIDE +
                                  (wn * WTN + nt * 8);
                ldsm_x2_trans(b[nt], smem_u32(p));
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma16816(acc[mt][nt], a[mt], b[nt]);
        }
    };

    int buf = 0;
    for (int kt = 0; kt < KT; kt++) {
        cpa_wait<STAGES - 2>();
        __syncthreads();
        compute(buf);
        __syncthreads();
        int nxt = kt + STAGES - 1;
        if (nxt < KT) issue(nxt, nxt % STAGES);
        cpa_commit();  // unconditional: wait_group counts committed groups
        buf = (buf + 1) % STAGES;
    }

#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int row0 = bm + wm * WTM + mt * 16 + gid;
            const int col0 = bn + wn * WTN + nt * 8 + tig * 2;
            C[(size_t)row0 * N + col0] = __float2half(acc[mt][nt][0]);
            C[(size_t)row0 * N + col0 + 1] = __float2half(acc[mt][nt][1]);
            C[(size_t)(row0 + 8) * N + col0] = __float2half(acc[mt][nt][2]);
            C[(size_t)(row0 + 8) * N + col0 + 1] = __float2half(acc[mt][nt][3]);
        }
    }
}

// Exposed so the host can size the dispatch and the dynamic shared memory
// without duplicating the macros.
extern "C" __device__ const int vkop_gemm_tile[3] = {BM, BN, BK};
extern "C" __device__ const int vkop_gemm_smem = SMEM_BYTES;
extern "C" __device__ const int vkop_gemm_threads = THREADS;
