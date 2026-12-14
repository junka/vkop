// Multi-config CUTLASS SM100 (TMA + tcgen05) fp16 GEMM sweep for Thor.
// One binary, several tile/cluster/stage configurations, selected by argv[1]:
//   0: 256x256x64  2SM cluster 2x1  stages auto   (baseline: 92% of cuBLAS)
//   1: 256x128x64  2SM cluster 2x1  stages auto   (the canonical 2SM shape)
//   2: 128x128x64  1SM cluster 1x1  stages auto   (no cluster sync at all)
//   3: 256x256x64  2SM cluster 2x1  stages 6
//   4: 256x256x64  2SM cluster 2x1  stages 8
//   5: 256x256x64  2SM cluster 2x2  stages auto
//   6: 128x256x64  1SM cluster 1x1  stages auto
// argv: <cfg> <M> <N> <K> <reps> <swizzle>
// Each config is a full distinct instantiation of the CUTLASS device API; the
// shared run_one<>() does Arguments -> initialize -> run -> verify -> time vs cuBLAS.
#include <cstdio>
#include <cstdlib>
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

template <class TileMNK, class ClusterMNK, class Schedule, class StageCnt>
struct Config {
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;
  using ElementA = cutlass::half_t; using ElementB = cutlass::half_t;
  using ElementC = cutlass::half_t; using ElementD = cutlass::half_t;
  using ElementAcc = float; using ElementCompute = float; using ElementScalar = float;
  static constexpr int AA = 128 / cutlass::sizeof_bits<ElementA>::value;
  static constexpr int AB = 128 / cutlass::sizeof_bits<ElementB>::value;
  static constexpr int AC = 128 / cutlass::sizeof_bits<ElementC>::value;
  static constexpr int AD = 128 / cutlass::sizeof_bits<ElementD>::value;
  static constexpr auto RS = cutlass::FloatRoundStyle::round_to_nearest;
  using Op = cutlass::epilogue::fusion::LinearCombination<ElementD, ElementCompute, ElementC, ElementScalar, RS>;

  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, TileMNK, ClusterMNK,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, ElementCompute,
      ElementC, LayoutC, AC, ElementD, LayoutD, AD,
      cutlass::epilogue::collective::EpilogueScheduleAuto, Op>::CollectiveOp;

  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
      ElementA, LayoutA, AA, ElementB, LayoutB, AB, ElementAcc,
      TileMNK, ClusterMNK,
      cute::conditional_t<cute::is_same_v<StageCnt, cutlass::gemm::collective::StageCountAuto>,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
        StageCnt>,
      Schedule>::CollectiveOp;

  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Main, Epi>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using PS = typename Gemm::GemmKernel::ProblemShape;
};

#define CK(x) do{ cudaError_t e_=(x); if(e_){printf("CUDA %s=%d(%s) L%d\n",#x,(int)e_,cudaGetErrorString(e_),__LINE__);return 1;} }while(0)

template <class Cfg>
int run_one(const char* name, int M,int N,int K,int reps,int swz,
            __half* hA, __half* dA, __half* dBNK, __half* dB, __half* dC, __half* dD,
            cublasLtHandle_t lt, cublasLtMatmulDesc_t op,
            cublasLtMatrixLayout_t Ad,cublasLtMatrixLayout_t Bd,cublasLtMatrixLayout_t Cd,
            uint64_t bN, uint64_t cN) {
  using PS = typename Cfg::PS;
  auto strideA = cutlass::make_cute_packed_stride(typename Cfg::Main::StrideA{}, cute::make_shape(M,K,1));
  auto strideB = cutlass::make_cute_packed_stride(typename Cfg::Main::StrideB{}, cute::make_shape(N,K,1));
  auto strideC = cutlass::make_cute_packed_stride(typename Cfg::Epi::StrideC{}, cute::make_shape(M,N,1));
  auto strideD = cutlass::make_cute_packed_stride(typename Cfg::Epi::StrideD{}, cute::make_shape(M,N,1));
  cutlass::KernelHardwareInfo hw; hw.device_id=0; hw.sm_count=cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  typename Cfg::Gemm::Arguments args{
    cutlass::gemm::GemmUniversalMode::kGemm, PS{M,N,K,1},
    {(cutlass::half_t*)dA, strideA, (cutlass::half_t*)dB, strideB},
    {{}, (cutlass::half_t*)dC, strideC, (cutlass::half_t*)dD, strideD},
    hw};
  args.scheduler.max_swizzle_size = swz;
  typename Cfg::Gemm gemm;
  auto st = gemm.can_implement(args);
  if (st != cutlass::Status::kSuccess) { printf("%s: can_implement FAILED %d\n", name,(int)st); return 2; }
  size_t ws = Cfg::Gemm::get_workspace_size(args);
  void* dW=nullptr; if (ws) CK(cudaMalloc(&dW, ws));
  st = gemm.initialize(args, dW);
  if (st != cutlass::Status::kSuccess) { printf("%s: initialize FAILED %d\n", name,(int)st); return 2; }
  CK(cudaMemset(dD, 0, cN*2));
  st = gemm.run(); if (st != cutlass::Status::kSuccess) { printf("%s: run FAILED %d\n", name,(int)st); return 2; }
  CK(cudaDeviceSynchronize());
  std::vector<__half> hD(cN); CK(cudaMemcpy(hD.data(), dD, cN*2, cudaMemcpyDeviceToHost));
  int cr = M<256?M:256, cc = N<256?N:256; double maxerr=0; long bad=0,tot=0;
  for (int i=0;i<cr;i+=16) for (int j=0;j<cc;j+=16) {
    double acc=0; for (int kk=0;kk<K;++kk) acc += __half2float(hA[(size_t)i*K+kk]) * __half2float(dBNK[(size_t)j*K+kk]);
    double got=__half2float(hD[(size_t)i*N+j]); double e=std::fabs(got-acc);
    if (e>0.02*std::fabs(acc)+1.0){bad++; if(e>maxerr)maxerr=e;} tot++;
  }
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  float bestCl=1e9f,bestCb=1e9f; float alpha=1.f,beta=0.f;
  for (int r=0;r<reps;++r) {
    cudaEventRecord(e0); gemm.run(); cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<bestCl)bestCl=ms;
    cudaEventRecord(e0);
    cublasLtMatmul(lt, op, &alpha, dB, Bd, dA, Ad, &beta, dD, Cd, dD, Cd, nullptr,nullptr,0,0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms,e0,e1); if(ms<bestCb)bestCb=ms;
  }
  double f=2.0*M*N*K; double clTf=f/bestCl/1e9, cbTf=f/bestCb/1e9;
  printf("%-26s %dx%dx%d swz=%d: %7.3f ms %6.1f TF/s | cuBLAS %6.1f | %3.0f%% | bad=%ld\n",
         name,M,N,K,swz,bestCl,clTf,cbTf,100.0*clTf/cbTf,bad);
  if (ws) cudaFree(dW);
  return bad?1:0;
}

} // namespace

int main(int argc, char** argv) {
  setvbuf(stdout,nullptr,_IONBF,0);
  int cfg = argc>1?atoi(argv[1]):0;
  int M=argc>2?atoi(argv[2]):4096, N=argc>3?atoi(argv[3]):4096, K=argc>4?atoi(argv[4]):4096;
  int reps=argc>5?atoi(argv[5]):10, swz=argc>6?atoi(argv[6]):4;

  size_t aN=(size_t)M*K, bN=(size_t)K*N, cN=(size_t)M*N;
  std::vector<__half> hA(aN), hBNK(bN);
  srand(1234); auto rnd=[]{ return __float2half((float)(rand()%1000)/1000.0f-0.5f); };
  for (size_t i=0;i<aN;++i) hA[i]=rnd();
  for (int n=0;n<N;++n) for (int kk=0;kk<K;++kk) hBNK[(size_t)n*K+kk]=rnd();

  __half *dA,*dB,*dC,*dD;
  CK(cudaMalloc(&dA,aN*2)); CK(cudaMalloc(&dB,bN*2)); CK(cudaMalloc(&dC,cN*2)); CK(cudaMalloc(&dD,cN*2));
  CK(cudaMemcpy(dA,hA.data(),aN*2,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB,hBNK.data(),bN*2,cudaMemcpyHostToDevice));

  cublasLtHandle_t lt; cublasLtCreate(&lt);
  cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
  cublasOperation_t opN=CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&opN,sizeof(opN));
  cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&opN,sizeof(opN));
  cublasLtMatrixLayout_t Ad,Bd,Cd;
  cublasLtMatrixLayoutCreate(&Ad,CUDA_R_16F,M,K,K);
  cublasLtMatrixLayoutCreate(&Bd,CUDA_R_16F,K,N,N);
  cublasLtMatrixLayoutCreate(&Cd,CUDA_R_16F,M,N,N);

  using T256x256=Shape<_256,_256,_64>; using T256x128=Shape<_256,_128,_64>;
  using T128x128=Shape<_128,_128,_64>; using T128x256=Shape<_128,_256,_64>;
  using C2x1=Shape<_2,_1,_1>; using C1x1=Shape<_1,_1,_1>; using C2x2=Shape<_2,_2,_1>;
  using S2sm=cutlass::gemm::KernelTmaWarpSpecialized2SmSm100;
  using S1sm=cutlass::gemm::KernelTmaWarpSpecialized1SmSm100;
  using SAuto=cutlass::gemm::collective::StageCountAuto;
  using S6=cutlass::gemm::collective::StageCount<6>;
  using S5=cutlass::gemm::collective::StageCount<5>;
  using S4=cutlass::gemm::collective::StageCount<4>;

  switch(cfg){
    case 0: return run_one<Config<T256x256,C2x1,S2sm,SAuto>>("256x256 2SM 2x1 auto",M,N,K,reps,swz,hA.data(),( __half*)dA,hBNK.data(),( __half*)dB,(__half*)dC,(__half*)dD,lt,op,Ad,Bd,Cd,bN,cN);
    case 1: return run_one<Config<T256x128,C2x1,S2sm,SAuto>>("256x128 2SM 2x1 auto",M,N,K,reps,swz,hA.data(),( __half*)dA,hBNK.data(),( __half*)dB,(__half*)dC,(__half*)dD,lt,op,Ad,Bd,Cd,bN,cN);
    case 2: return run_one<Config<T128x128,C1x1,S1sm,SAuto>>("128x128 1SM 1x1 auto",M,N,K,reps,swz,hA.data(),( __half*)dA,hBNK.data(),( __half*)dB,(__half*)dC,(__half*)dD,lt,op,Ad,Bd,Cd,bN,cN);
    case 3: return run_one<Config<T256x256,C2x1,S2sm,S5>>("256x256 2SM 2x1 st5",M,N,K,reps,swz,hA.data(),( __half*)dA,hBNK.data(),( __half*)dB,(__half*)dC,(__half*)dD,lt,op,Ad,Bd,Cd,bN,cN);
    case 4: return run_one<Config<T256x256,C2x1,S2sm,S4>>("256x256 2SM 2x1 st4",M,N,K,reps,swz,hA.data(),( __half*)dA,hBNK.data(),( __half*)dB,(__half*)dC,(__half*)dD,lt,op,Ad,Bd,Cd,bN,cN);
    case 5: return run_one<Config<T256x256,C2x2,S2sm,SAuto>>("256x256 2SM 2x2 auto",M,N,K,reps,swz,hA.data(),( __half*)dA,hBNK.data(),( __half*)dB,(__half*)dC,(__half*)dD,lt,op,Ad,Bd,Cd,bN,cN);
    case 6: return run_one<Config<T128x256,C1x1,S1sm,SAuto>>("128x256 1SM 1x1 auto",M,N,K,reps,swz,hA.data(),( __half*)dA,hBNK.data(),( __half*)dB,(__half*)dC,(__half*)dD,lt,op,Ad,Bd,Cd,bN,cN);
    default: printf("cfg 0..6\n"); return 1;
  }
}
