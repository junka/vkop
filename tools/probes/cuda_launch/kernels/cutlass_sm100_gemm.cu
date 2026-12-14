// Reference: CUTLASS SM100 (Blackwell tcgen05 + TMA) warp-specialized fp16 GEMM =
// the design cuBLAS's cutlass3x_sm100_bstensorop_s256x256x64gemm uses. Dedicated
// TMA producer warps stage A/B through mbarriers, the tcgen05 (UMMA) 2-SM mainloop
// consumes them via PipelineTmaUmmaAsync (doubled tx-bytes full barrier), a 2-CTA
// cluster makes the 256x256x64 CTA-pair tile, the TMA epilogue reads TMEM.
//
// Faithful to examples/71_blackwell_gemm_with_collective_builder (the canonical
// 4.2 construction). Gateway: prove the full device API compiles to sm_101a.
#include <cuda_fp16.h>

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

namespace {

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;

using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = cutlass::half_t;
using ElementD = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute = float;
using ElementScalar = float;

// cuBLAS s256x256x64: a 2-CTA cluster (cta_group::2) over a 256x256 output tile
// per cluster, K-step 64. Cluster M=2 pairs the two SMs; MMA tile spans M=256.
using ClusterShapeMNK = cute::Shape<cute::_2, cute::_1, cute::_1>;
using MmaTileMNK     = cute::Shape<cute::_256, cute::_256, cute::_64>;

static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;

using DefaultOperation = cutlass::epilogue::fusion::LinearCombination<
    ElementD, ElementCompute, ElementC, ElementScalar, RoundStyle>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    MmaTileMNK, ClusterShapeMNK,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementCompute,
    ElementC, LayoutC, AlignmentC,
    ElementD, LayoutD, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    DefaultOperation
  >::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB,
    ElementAccumulator,
    MmaTileMNK, ClusterShapeMNK,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100
  >::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int,int,int,int>,
    CollectiveMainloop,
    CollectiveEpilogue
  >;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

} // namespace

// Force emission of the full kernel and expose a stable extern "C" symbol.
// Forward-calls cutlass::device_kernel<GemmKernel> (the adapter's __global__
// entry). CUTLASS_GRID_CONSTANT marks the params arg as read-only grid constant,
// so it must be preserved on the wrapper too.
extern "C" __global__ void __launch_bounds__(
    GemmKernel::MaxThreadsPerBlock, GemmKernel::MinBlocksPerMultiprocessor)
vkop_cutlass_sm100_ref(CUTLASS_GRID_CONSTANT typename GemmKernel::Params const params) {
  extern __shared__ char smem[];
  GemmKernel op;
  op(params, smem);
}

