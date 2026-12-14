// Host driver for the CUTLASS SM100 (TMA + tcgen05, 2-SM) fp16 GEMM reference.
// Instantiates the SAME kernel type as cutlass_sm100_gemm.cu, then drives the
// standard device adapter: build Arguments, can_implement, initialize (host-side
// TMA descriptor creation), run (cluster launch), and time it interleaved with
// cuBLAS. The adapter owns the TMA descriptors and the cluster launch, so no
// hand-built CUtensorMap or cuLaunchKernelEx is needed.
//
// Built for the aarch64 Thor board with the full CUTLASS 4.2 headers.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublasLt.h>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

namespace {
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;
using ElementA = cutlass::half_t; using ElementB = cutlass::half_t;
using ElementC = cutlass::half_t; using ElementD = cutlass::half_t;
using ElementAccumulator = float; using ElementCompute = float; using ElementScalar = float;
using ClusterShapeMNK = Shape<_2, _1, _1>;
using MmaTileMNK     = Shape<_256, _256, _64>;
static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;
using DefaultOperation = cutlass::epilogue::fusion::LinearCombination<
    ElementD, ElementCompute, ElementC, ElementScalar, RoundStyle>;
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTileMNK, ClusterShapeMNK,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute,
    ElementC, LayoutC, AlignmentC, ElementD, LayoutD, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto, DefaultOperation>::CollectiveOp;
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, AlignmentA, ElementB, LayoutB, AlignmentB, ElementAccumulator,
    MmaTileMNK, ClusterShapeMNK,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using ProblemShapeType = typename Gemm::GemmKernel::ProblemShape;
using StrideA = typename CollectiveMainloop::StrideA;
using StrideB = typename CollectiveMainloop::StrideB;
using StrideC = typename CollectiveEpilogue::StrideC;
using StrideD = typename CollectiveEpilogue::StrideD;
} // namespace

#define CK(x) do{ cudaError_t e_=(x); if(e_){printf("CUDA %s=%d(%s) line %d\n",#x,(int)e_,cudaGetErrorString(e_),__LINE__);return 1;} }while(0)

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int M = argc>1?atoi(argv[1]):4096, N = argc>2?atoi(argv[2]):4096, K = argc>3?atoi(argv[3]):4096;
    int reps = argc>4?atoi(argv[4]):20;

    printf("CUTLASS SM100 GEMM %dx%dx%d (tile 256x256x64, cluster 2x1x1, tcgen05+TMA)\n", M,N,K);

    size_t aN=(size_t)M*K, bN=(size_t)K*N, cN=(size_t)M*N;
    std::vector<__half> hA(aN), hC(cN);
    srand(1234);
    auto rnd=[]{ return __float2half((float)(rand()%1000)/1000.0f - 0.5f); };
    for (size_t i=0;i<aN;++i) hA[i]=rnd();

    // B is ColumnMajor: physically stored [N][K] (contiguous over K per output
    // column n). hB_NK[n*K + k]. A logical B[k][n] for the CPU reference is the
    // same value at hB_NK[n*K + k] -- we index it that way below.
    std::vector<__half> hBNK(bN);
    srand(99);
    for (int n=0;n<N;++n) for (int kk=0;kk<K;++kk) hBNK[(size_t)n*K+kk]=rnd();
    auto Bval=[&](int kk,int n){ return __half2float(hBNK[(size_t)n*K+kk]); };

    ElementA *dA,*dB; ElementC *dC; ElementD *dD;
    CK(cudaMalloc(&dA, aN*sizeof(ElementA)));
    CK(cudaMalloc(&dB, bN*sizeof(ElementB)));
    CK(cudaMalloc(&dC, cN*sizeof(ElementC)));
    CK(cudaMalloc(&dD, cN*sizeof(ElementD)));
    CK(cudaMemset(dC, 0, cN*sizeof(ElementC)));
    CK(cudaMemcpy(dA, hA.data(), aN*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hBNK.data(), bN*2, cudaMemcpyHostToDevice));

    ProblemShapeType problem_size = ProblemShapeType{M, N, K, 1};
    auto psm = cute::append<4>(problem_size, 1);
    auto [Mx,Nx,Kx,Lx] = psm;
    StrideA stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(Mx, Kx, Lx));
    StrideB stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(Nx, Kx, Lx));
    StrideC stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(Mx, Nx, Lx));
    StrideD stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(Mx, Nx, Lx));

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
    printf("sm_count=%d\n", hw_info.sm_count);

    int swz = argc>5?atoi(argv[5]):0;
    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_size,
        {dA, stride_A, dB, stride_B},
        {{}, dC, stride_C, dD, stride_D},
        hw_info
    };
    arguments.scheduler.max_swizzle_size = swz; // L2 rasterization (0 = none)

    Gemm gemm_op;
    cutlass::Status st = gemm_op.can_implement(arguments);
    if (st != cutlass::Status::kSuccess) { printf("can_implement FAILED status=%d\n",(int)st); return 2; }
    size_t ws = Gemm::get_workspace_size(arguments);
    void* dW=nullptr; if (ws) { CK(cudaMalloc(&dW, ws)); }
    st = gemm_op.initialize(arguments, dW);
    if (st != cutlass::Status::kSuccess) { printf("initialize FAILED status=%d\n",(int)st); return 2; }
    // one warmup run + sync
    st = gemm_op.run();
    if (st != cutlass::Status::kSuccess) { printf("run FAILED status=%d\n",(int)st); return 2; }
    CK(cudaDeviceSynchronize());

    std::vector<__half> hD(cN);
    CK(cudaMemcpy(hD.data(), dD, cN*2, cudaMemcpyDeviceToHost));
    int checkRows = M<256?M:256, checkCols = N<256?N:256;
    double maxerr=0; long bad=0,tot=0;
    for (int i=0;i<checkRows;i+=16)
      for (int j=0;j<checkCols;j+=16) {
        double acc=0;
        for (int kk=0;kk<K;++kk) acc += __half2float(hA[(size_t)i*K+kk])*Bval(kk,j);
        double got=__half2float(hD[(size_t)i*N+j]);
        double e=std::fabs(got-acc);
        if (e > 0.02*std::fabs(acc)+1.0) { bad++; if(e>maxerr) maxerr=e; }
        tot++;
      }
    printf("CORRECT: samples=%ld bad=%ld maxerr=%.4f\n", tot, bad, maxerr);

    // ---- timing: CUTLASS kernel vs cuBLAS, interleaved ----
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opN=CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayout_t Ad,Bd,Cd;
    cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16F, M, K, K);
    cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16F, K, N, N);
    cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16F, M, N, N);
    float alpha=1.f, beta=0.f;

    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float bestCl=1e9f, bestCb=1e9f;
    for (int r=0;r<reps;++r) {
        cudaEventRecord(e0);
        gemm_op.run();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<bestCl) bestCl=ms;
        cudaEventRecord(e0);
        cublasLtMatmul(lt, op, &alpha, (const void*)dB, Bd, (const void*)dA, Ad,
                       &beta, (void*)dD, Cd, (void*)dD, Cd, nullptr,nullptr,0,0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms,e0,e1); if(ms<bestCb) bestCb=ms;
    }
    double flops = 2.0*M*N*K;
    double clTf = flops/bestCl/1e9, cbTf = flops/bestCb/1e9;
    printf("interleaved, min of %d:\n", reps);
    printf("  CUTLASS SM100 f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M,N,K, bestCl, clTf);
    printf("  cuBLAS        f16 %dx%dx%d : %8.3f ms  %6.1f TF/s\n", M,N,K, bestCb, cbTf);
    printf("  CUTLASS / cuBLAS = %.2fx  (%.0f%%)\n", clTf/cbTf, 100.0*clTf/cbTf);
    return bad?1:0;
}
