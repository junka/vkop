// Copyright 2026 @junka
// coopvec: VK_NV_cooperative_vector fp16 GEMV
//
// Drives shaders/coopvec/matmul_coopvec.comp directly -- nothing routes on the
// vector MMA yet (core/KernelSelect and the general matmul module are
// deliberately untouched), so this probe is the only thing that exercises it.
//
// What it answers, in order:
//   1. Does this device list the fp16 combo at all (input/matrix/bias/result
//      all F16)? Printed as the full combo table; that row is what
//      `DeviceTraits::coopvec_fp16` keys on.
//   2. Is the kernel numerically right? result[n] = sum_k act[k]*W[n,k]
//      against a host fp16 reference, W fp16.
//   3. Is it worth routing? Same K*N*2 bytes through the coopvec kernel and
//      through today's fp16 WIDE GEMV, timed side by side.
//
// Why fp16 and not fp8: the original target was the fp8 E4M3 combo (14), but
// this driver makes it pointless. An E4M3 matrixInterpretation may only use an
// optimal layout (VUID-10090), and vkConvertCooperativeVectorMatrixNV here
// expands ANY type to 2 B/elem for InferencingOptimal -- so an "fp8" weight
// costs the same 2 B/elem as fp16 and twice the 1 B/elem the existing
// byte-weight WIDE GEMV already reads. fp16 needs no conversion and is
// byte-fair against the fp16 GEMV, which is the only honest way to ask whether
// the vector MMA helps at all on this part. Recorded in the Thor memory note.
//
// The whole file is #ifdef VK_NV_cooperative_vector: a 1.3.275 header tree has
// no VkCooperativeVectorPropertiesNV and no
// vkGetPhysicalDeviceCooperativeVectorPropertiesNV, so the probe would not
// compile at all. On such a tree it registers but prints SKIP, which keeps it
// in the ctest sweep without a build guard.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/ShaderArchive.hpp"
#include "core/Tensor.hpp"
#include "include/dev_shaders.hpp"
#include "include/logger.hpp"
#include "ops/OperatorFactory.hpp"
#include "ops/Ops.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "vulkan/VulkanPipeline.hpp"
#include "vulkan/VulkanQueryPool.hpp"

#include "probe_common.hpp"

namespace vkop {
namespace probes {
namespace coopvec {

using vkop::VulkanBuffer;
using vkop::VulkanCommandBuffer;
using vkop::VulkanCommandPool;
using vkop::VulkanDevice;
using vkop::VulkanInstance;
using vkop::VulkanPipeline;
using vkop::VulkanQueryPool;
using vkop::core::ITensor;
using vkop::core::Tensor;

namespace {

int failures = 0;

#ifdef VK_NV_cooperative_vector

// The archive key CMake bakes when this glslc can compile the coopvec source
// (VKOP_GLSLC_HAS_COOPVEC). A miss means the tree was built with an older
// shaderc and the extension cannot be exercised here.
constexpr const char *kKernelKey = "coopvec_matmul_coopvec";

// Kernel geometry, matching the M_BLK/K_BLK defaults in the .comp.
// COOPVEC_MBLK / COOPVEC_KBLK override them, and COOPVEC_SPV points at a raw
// .spv built with matching -D values, so a geometry sweep needs no CMake round
// trip. The workgroup has 32 invocations, each owning M_BLK rows, so the grid
// is ceil(N / (32*M_BLK)).
constexpr uint32_t kMBLK = 32;
constexpr uint32_t kKBLK = 256;

std::shared_ptr<VulkanDevice> g_dev;
std::shared_ptr<VulkanCommandPool> g_pool;

uint32_t g_mblk = kMBLK;
uint32_t g_kblk = kKBLK;

// Load a raw SPIR-V file when COOPVEC_SPV is set (a geometry sweep), else the
// archive key. Returns {nullptr,0} on a miss.
std::vector<uint32_t> g_raw_spv;
std::pair<const uint32_t *, uint32_t> load_kernel() {
    if (const char *path = std::getenv("COOPVEC_SPV")) {
        FILE *f = std::fopen(path, "rb");
        if (!f) {
            return {nullptr, 0};
        }
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        g_raw_spv.resize(static_cast<size_t>(n) / 4);
        if (std::fread(g_raw_spv.data(), 1, static_cast<size_t>(n), f) !=
            static_cast<size_t>(n)) {
            std::fclose(f);
            return {nullptr, 0};
        }
        std::fclose(f);
        return {g_raw_spv.data(), static_cast<uint32_t>(g_raw_spv.size() * 4)};
    }
    auto *archive = vkop::core::ShaderArchive::process_default();
    if (!archive) {
        return {nullptr, 0};
    }
    return archive->lookup(kKernelKey);
}

const char *component_name(VkComponentTypeKHR t) {
    switch (t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
        return "F16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
        return "F32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        return "F64";
    case VK_COMPONENT_TYPE_SINT8_KHR:
        return "S8";
    case VK_COMPONENT_TYPE_SINT32_KHR:
        return "S32";
    case VK_COMPONENT_TYPE_UINT8_KHR:
        return "U8";
    case VK_COMPONENT_TYPE_UINT32_KHR:
        return "U32";
    case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT:
        return "F8E4M3";
    case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT:
        return "F8E5M2";
    default:
        break;
    }
    // The int8 microscaling rows carry the scale type in the interpretation
    // fields and the payload in the matrix column, so an unlisted code is
    // printed numerically rather than guessed at.
    return "?";
}

void print_combos(const VulkanDevice &dev) {
    const auto &combos = dev.getCooperativeVectorProperties();
    std::printf("coopvec: stages=0x%x maxComponents=%u combos=%zu via_icd=%d\n",
                dev.coopvec_supported_stages(), dev.coopvec_max_components(),
                combos.size(), dev.coopvec_combos_via_icd() ? 1 : 0);
    for (size_t i = 0; i < combos.size(); ++i) {
        const auto &c = combos[i];
        std::printf("  [%2zu] in=%-7s inInterp=%-7s matInterp=%-7s "
                    "biasInterp=%-7s result=%-7s transpose=%d\n",
                    i, component_name(c.inputType),
                    component_name(c.inputInterpretation),
                    component_name(c.matrixInterpretation),
                    component_name(c.biasInterpretation),
                    component_name(c.resultType), c.transpose ? 1 : 0);
    }
}

// One coopvec GEMV dispatch, recorded `chain` times back to back with a
// barrier between copies and one timestamp pair around the whole chain. The
// GPU never idles between dispatches, which is the state a decode step runs
// in; a single replay of a 4 MB read on this class of part is submit-bound and
// would report the submit gap rather than the kernel. Returns per-dispatch ms,
// or a negative value when the driver gave no usable timestamps.
double time_chain(VulkanPipeline &pipe, VkDescriptorSet ds, const void *pc,
                  size_t pc_size, int gx, int chain, int reps) {
    VulkanQueryPool ts(g_dev->getLogicalDevice(), 2);
    auto cmd = std::make_shared<VulkanCommandBuffer>(g_pool);
    // The same recording is submitted `reps` times below, so it must be
    // SIMULTANEOUS_USE (what set_replayable selects) rather than the default
    // ONE_TIME_SUBMIT -- resubmitting a ONE_TIME_SUBMIT buffer is invalid.
    cmd->set_replayable(true);
    cmd->begin();
    ts.begin(cmd->get());
    for (int i = 0; i < chain; ++i) {
        cmd->bind(pipe, ds);
        cmd->push_constants(pipe, static_cast<uint32_t>(pc_size), pc);
        cmd->dispatch(gx, 1, 1);
        cmd->pipelineBarrier();
    }
    ts.end(cmd->get());
    cmd->end();

    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    for (int r = 0; r < reps; ++r) {
        VulkanCommandBuffer::submit(g_dev->getComputeQueue(), info);
    }
    g_dev->wait_all_done();
    const auto ticks = ts.getResults();
    if (ticks[1] <= ticks[0]) {
        return -1.0;
    }
    const double ms = static_cast<double>(ticks[1] - ticks[0]) *
                      static_cast<double>(g_dev->getTimestampPeriod()) * 1e-6;
    return ms / chain;
}

struct Shapes {
    int K;
    int N;
    const char *name;
};

// Build the fp16 weight, dispatch the kernel, and check it against a host
// reference. Weight values are the small integers in {0,1,2,3,4,5,6} chosen by
// (n*3+k)%7, so every product and every partial sum is exact in fp32 and the
// only rounding is the kernel's own fp16 accumulator -- which the tolerance
// covers.
void run_fp16_case(const Shapes &s, bool do_timing) {
    const int K = s.K;
    const int N = s.N;
    static const float values[7] = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};

    // The kernel wants W row-major [N, K] (row n contiguous, stride K*2 bytes),
    // not the [K, N] the MatMul op consumes -- this is the layout a row-per-
    // output GEMV reads.
    auto act = std::make_shared<Tensor<uint16_t>>(std::vector<int>{K});
    auto w = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N, K});
    auto bias = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{N});
    auto out = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N});

    std::vector<uint16_t> av(K, 0x3C00); // fp16 1.0
    std::vector<uint16_t> wv(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            wv[static_cast<size_t>(n) * K + k] =
                ITensor::fp32_to_fp16(values[(n * 3 + k) % 7]);
        }
    }
    std::vector<uint16_t> bv(N, 0x0000); // zeros: acc seeds to 0

    act->fillToCPU(av);
    w->fillToCPU(wv);
    bias->fillToCPU(bv);
    auto ab = act->as_storage_buffer(g_dev);
    act->copyToGPU(g_pool);
    auto wb = w->as_storage_buffer(g_dev);
    w->copyToGPU(g_pool);
    auto bb = bias->as_storage_buffer(g_dev);
    bias->copyToGPU(g_pool);
    auto ob = out->as_storage_buffer(g_dev);
    out->toGPU();

    auto [spv, len] = load_kernel();
    if (!spv) {
        std::printf("SKIP: %s: no kernel (%s / COOPVEC_SPV)\n", s.name,
                    kKernelKey);
        return;
    }

    std::vector<VkDescriptorType> types(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    struct PC {
        uint32_t N;
        uint32_t K;
    } pc{static_cast<uint32_t>(N), static_cast<uint32_t>(K)};
    VulkanPipeline pipe(g_dev->getLogicalDevice(), types, sizeof(PC),
                        reinterpret_cast<const uint32_t *>(spv),
                        static_cast<int>(len), /*update_after_bind=*/false, 0);
    VkDescriptorSet ds = pipe.allocDescriptorSets();
    std::vector<std::shared_ptr<VulkanBuffer>> bufs = {ob, ab, wb, bb};
    std::vector<VkDescriptorBufferInfo> infos(4);
    std::vector<VkWriteDescriptorSet> writes(4);
    for (int i = 0; i < 4; ++i) {
        infos[i] = *std::get<VkDescriptorBufferInfo *>(
            bufs[i]->getDescriptorInfo());
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    pipe.updateDescriptorSets(writes);

    // N must divide into whole (32*M_BLK) row tiles; the probe shapes are
    // chosen that way.
    const uint32_t rows_per_wg = 32u * g_mblk;
    if (N % static_cast<int>(rows_per_wg) != 0) {
        std::printf("FAIL: %s: N=%d is not a multiple of 32*M_BLK=%u\n",
                    s.name, N, rows_per_wg);
        failures++;
        return;
    }
    const int gx = N / static_cast<int>(rows_per_wg);

    auto cmd = std::make_shared<VulkanCommandBuffer>(g_pool);
    cmd->begin();
    cmd->bind(pipe, ds);
    cmd->push_constants(pipe, sizeof(pc), &pc);
    cmd->dispatch(gx, 1, 1);
    cmd->end();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    VulkanCommandBuffer::submit(g_dev->getComputeQueue(), info);
    g_dev->wait_all_done();

    out->copyToCPU(g_pool);
    int bad = 0;
    float worst = 0.0F;
    for (int n = 0; n < N; ++n) {
        float want = 0.0F;
        for (int k = 0; k < K; ++k) {
            want += values[(n * 3 + k) % 7]; // act is 1.0
        }
        const float got = ITensor::fp16_to_fp32((*out)[n]);
        const float rel =
            std::fabs(got - want) / (std::fabs(want) > 1.0F ? want : 1.0F);
        worst = std::max(worst, rel);
        if (rel > 2e-2F) {
            if (bad < 4) {
                std::printf("  coopvec [%d] got %f want %f\n", n, got, want);
            }
            ++bad;
        }
    }
    if (bad) {
        std::printf("FAIL: coopvec fp16 K=%d N=%d (%d/%d bad, worst rel %g)\n",
                    K, N, bad, N, static_cast<double>(worst));
        failures++;
        return;
    }
    std::printf("PASS: coopvec fp16 K=%d N=%d (worst rel %g)\n", K, N,
                static_cast<double>(worst));

    if (!do_timing) {
        return;
    }

    const int chain = 8;
    const int reps = 20;
    const double coop_ms =
        time_chain(pipe, ds, &pc, sizeof(pc), gx, chain, reps);

    // A/B: the same K*N*2 weight bytes through the fp16 WIDE GEMV the MatMul op
    // routes to today. Correctness is not re-checked here (the fp16 GEMV has
    // its own bench) -- this is a one-variable throughput comparison.
    //
    // COOPVEC_WIDE_M sets the activation row count. m=1 (the default) is the
    // decode A/B; m>1 is the only fair comparison against the shared-matrix
    // coopvec case, where one weight band feeds many activation rows. Without
    // it the coopvec m=64 number had no same-shaped WIDE number to sit against.
    const int wm = std::getenv("COOPVEC_WIDE_M")
                       ? std::max(1, std::atoi(std::getenv("COOPVEC_WIDE_M")))
                       : 1;
    auto A = std::make_shared<Tensor<uint16_t>>(std::vector<int>{wm, K});
    auto B = std::make_shared<Tensor<uint16_t>>(std::vector<int>{K, N});
    auto S = std::make_shared<Tensor<float>>(std::vector<int>{N});
    auto O = std::make_shared<Tensor<uint16_t>>(std::vector<int>{wm, N});
    A->fillToCPU(std::vector<uint16_t>(static_cast<size_t>(wm) * K, 0x3C00));
    {
        std::vector<uint16_t> bv2(static_cast<size_t>(K) * N);
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) {
                bv2[static_cast<size_t>(k) * N + n] =
                    ITensor::fp32_to_fp16(values[(n * 3 + k) % 7]);
            }
        }
        B->fillToCPU(bv2);
    }
    S->fillToCPU(std::vector<float>(N, 1.0F));
    A->as_storage_buffer(g_dev);
    A->copyToGPU(g_pool);
    B->as_storage_buffer(g_dev);
    B->copyToGPU(g_pool);
    S->as_storage_buffer(g_dev);
    S->copyToGPU(g_pool);
    O->as_storage_buffer(g_dev);
    O->toGPU();

    auto op = vkop::ops::create_from_type(vkop::ops::OpType::MATMUL, 1, 0,
                                          /*backend_buffer=*/true);
    op->set_name(s.name);
    op->set_runtime_device(g_dev, g_pool);
    // The recorded buffer is re-submitted `reps` times below; enable_replay
    // makes onExecute record with SIMULTANEOUS_USE (see Operator::onExecute's
    // m_cmd_->set_replayable call), without which the second submit is invalid.
    op->enable_replay(true);
    op->setAttribute({{"transB", "0"}});
    std::vector<std::shared_ptr<ITensor>> in = {A, B, S}, outp = {O};
    op->onExecute(in, outp, 0);
    op->onExecute(in, outp, 0);
    auto opcmd = op->get_record();
    double wide_ms = -1.0;
    if (opcmd) {
        opcmd->submit(g_dev->getComputeQueue());
        g_dev->wait_all_done();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            opcmd->submit(g_dev->getComputeQueue());
        }
        g_dev->wait_all_done();
        const auto t1 = std::chrono::steady_clock::now();
        wide_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    }

    const double bytes = static_cast<double>(K) * N * 2; // fp16 weights
    if (coop_ms > 0.0) {
        std::printf("  %s K=%-6d N=%-6d coopvec %7.4f ms %7.1f GB/s\n",
                    s.name, K, N, coop_ms, bytes / coop_ms / 1e6);
    } else {
        std::printf("  %s K=%-6d N=%-6d coopvec (no GPU timestamps)\n",
                    s.name, K, N);
    }
    if (wide_ms > 0.0) {
        std::printf("  %s K=%-6d N=%-6d wide    %7.4f ms %7.1f GB/s  route=%s\n",
                    s.name, K, N, wide_ms, bytes / wide_ms / 1e6,
                    op->route_info().c_str());
        if (coop_ms > 0.0) {
            std::printf("  -> coopvec/wide = %.3fx\n", wide_ms / coop_ms);
        }
    } else {
        std::printf("  %s K=%-6d N=%-6d wide    (no recorded cmd)\n", s.name,
                    K, N);
    }
}

// ---------------------------------------------------------------------------
// Shared-matrix VMM: the regime the extension calls its fast path.
//
// The m=1 case above gives every invocation a DIFFERENT weight block, so no two
// invocations ever touch the same bytes and the cooperative part of the vector
// MMA has nothing to cooperate on. A decode step genuinely has only one
// activation row, so that is the honest m=1 number -- but it is not the shape
// the primitive is built for. This case is: many activation rows (prefill, or
// an expert-grouped m>1), one weight matrix, distinct vector per invocation.
//
// It also A/Bs the two weight layouts on identical data, which is the only way
// to tell whether InferencingOptimal changes anything or is merely a legality
// requirement for fp8:
//   RowMajor   the raw fp16 matrix, stride K*2
//   Optimal    vkConvertCooperativeVectorMatrixNV output, stride 0
// The optimal block is opaque, so this first checks that a row-major element
// offset still addresses it (matrixOffset = (row0*K + k0)*2); if the driver
// only accepts offset 0 the case reports that rather than a wrong number.

namespace {

// Host-side vkConvertCooperativeVectorMatrixNV via the device's dispatch. The
// tree has no wrapper for it yet -- the vector MMA is not routed, so this is
// the probe's own scaffolding, not production plumbing.
bool convert_optimal(VkDevice dev, const uint16_t *src, uint32_t rows,
                     uint32_t cols, std::vector<uint16_t> &dst) {
    auto conv = reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(
        vkGetDeviceProcAddr(dev, "vkConvertCooperativeVectorMatrixNV"));
    if (conv == nullptr) {
        return false;
    }
    const size_t ne = static_cast<size_t>(rows) * cols;
    VkDeviceOrHostAddressConstKHR sa{};
    sa.hostAddress = src;
    VkDeviceOrHostAddressKHR da{};
    da.hostAddress = nullptr;
    size_t dsz = 0;
    VkConvertCooperativeVectorMatrixInfoNV in{};
    in.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
    in.srcSize = ne * 2;
    in.srcData = sa;
    in.pDstSize = &dsz;
    in.dstData = da;
    in.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    in.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    in.numRows = rows;
    in.numColumns = cols;
    in.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
    in.srcStride = cols * 2;
    in.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
    in.dstStride = 0;
    if (conv(dev, &in) != VK_SUCCESS) {
        return false;
    }
    dst.assign(dsz / 2, 0);
    da.hostAddress = dst.data();
    in.dstData = da;
    return conv(dev, &in) == VK_SUCCESS;
}

// A checkpoint dimension that lives in the model, not in the 2048/2048 probe
// shapes: 4096 rows over a 2560-wide hidden, the shape a hidden projection in
// a real decoder carries. Reported as (K, N) like the m=1 case.
struct VmmShapes {
    int K;
    int N;
    int M;
    const char *name;
};

// One packed geometry: which .spv the raw kernel comes from, and no archive
// key (the shared-matrix kernel is not in the archive yet).
struct VmmKernel {
    const char *spv;
    uint32_t m_blk;
    uint32_t k_blk;
    bool optimal;
    // Geometry of the weight band:
    //   false (cvmm1) the workgroup's band is 32*M_BLK rows, one M_BLK slice
    //                 per lane -> gx = N/(32*M_BLK)
    //   true  (cvmm2) the band is M_BLK rows SHARED by the workgroup, and the
    //                 32 lanes are 32 activation rows -> gx = N/M_BLK
    bool lanes_are_rows;
    // Native weight layout: the engine stores B as [K, N] (transB=0), the
    // layout cvmm3 reads with transpose=true. Same logical values, stored
    // K-major, so only the buffer fill changes -- the reference is identical.
    bool native_w = false;
};

void run_vmm_case(const VmmShapes &s, const VmmKernel &vk) {
    const int K = s.K, N = s.N, M = s.M;
    static const float values[7] = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};

    // A: [M, K] distinct activation rows. Row a alternates values 0/1 by
    // (a+k) parity, so rows still differ (a wrong row shows as a wrong sum)
    // while the partial sums stay in fp16 range: with weights in {0..6} the
    // largest sum is 6*K = 36864 at K=6144, under the 65504 fp16 ceiling. Using
    // the full {0..6} for activations too would reach 36*K and overflow the
    // fp16 accumulator at K>1820 -- a probe artifact, not a kernel limit.
    std::vector<uint16_t> av(static_cast<size_t>(M) * K);
    for (int a = 0; a < M; ++a) {
        for (int k = 0; k < K; ++k) {
            av[static_cast<size_t>(a) * K + k] =
                ITensor::fp32_to_fp16(values[(a + k) % 7] / 6.0F);
        }
    }
    // W: [N, K] row-major, row n contiguous -- what the kernel's per-row slice
    // expects for RowMajor, and what the converter consumes for Optimal.
    std::vector<uint16_t> wv(static_cast<size_t>(N) * K);
    if (vk.native_w) {
        // Engine layout [K, N]: W[k, n] = the same logical weight W[n, k].
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                wv[static_cast<size_t>(k) * N + n] =
                    ITensor::fp32_to_fp16(values[(n * 3 + k) % 7] / 6.0F);
            }
        }
    } else {
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                wv[static_cast<size_t>(n) * K + k] =
                    ITensor::fp32_to_fp16(values[(n * 3 + k) % 7] / 6.0F);
            }
        }
    }

    std::vector<uint16_t> wopt;
    if (vk.optimal && !convert_optimal(g_dev->getLogicalDevice(), wv.data(),
                                       static_cast<uint32_t>(N),
                                       static_cast<uint32_t>(K), wopt)) {
        std::printf("  %s optimal: convert failed\n", s.name);
        return;
    }
    const uint16_t *wuse = vk.optimal ? wopt.data() : wv.data();
    const size_t wbytes = (vk.optimal ? wopt.size() : wv.size()) * 2;

    auto act = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{M, K});
    auto w = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{static_cast<int>(wbytes / 2)});
    auto bias = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N});
    auto out = std::make_shared<Tensor<uint16_t>>(
        std::vector<int>{M, N});
    act->fillToCPU(av);
    w->fillToCPU(std::vector<uint16_t>(wuse, wuse + wbytes / 2));
    bias->fillToCPU(std::vector<uint16_t>(N, 0));
    auto ab = act->as_storage_buffer(g_dev);
    act->copyToGPU(g_pool);
    auto wb = w->as_storage_buffer(g_dev);
    w->copyToGPU(g_pool);
    auto bb = bias->as_storage_buffer(g_dev);
    bias->copyToGPU(g_pool);
    auto ob = out->as_storage_buffer(g_dev);
    out->toGPU();

    std::vector<uint32_t> spv;
    {
        FILE *f = std::fopen(vk.spv, "rb");
        if (!f) {
            std::printf("  %s: open %s failed\n", s.name, vk.spv);
            return;
        }
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        spv.resize(static_cast<size_t>(n) / 4);
        if (std::fread(spv.data(), 1, static_cast<size_t>(n), f) !=
            static_cast<size_t>(n)) {
            std::fclose(f);
            return;
        }
        std::fclose(f);
    }

    std::vector<VkDescriptorType> types(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    struct PC {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pc{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
         static_cast<uint32_t>(K)};
    VulkanPipeline pipe(g_dev->getLogicalDevice(), types, sizeof(PC),
                        spv.data(), static_cast<int>(spv.size() * 4), false, 0);
    VkDescriptorSet ds = pipe.allocDescriptorSets();
    std::vector<std::shared_ptr<VulkanBuffer>> bufs = {ob, ab, wb, bb};
    std::vector<VkDescriptorBufferInfo> infos(4);
    std::vector<VkWriteDescriptorSet> writes(4);
    for (int i = 0; i < 4; ++i) {
        infos[i] = *std::get<VkDescriptorBufferInfo *>(
            bufs[i]->getDescriptorInfo());
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    pipe.updateDescriptorSets(writes);

    const uint32_t band =
        vk.lanes_are_rows ? vk.m_blk : 32u * vk.m_blk; // rows per wg in N
    if (N % static_cast<int>(band) != 0) {
        std::printf("  %s: N=%d not a multiple of band=%u\n", s.name, N, band);
        return;
    }
    const int gx = N / static_cast<int>(band);
    const int gy = (M + 31) / 32;

    auto cmd = std::make_shared<VulkanCommandBuffer>(g_pool);
    cmd->begin();
    cmd->bind(pipe, ds);
    cmd->push_constants(pipe, sizeof(pc), &pc);
    cmd->dispatch(gx, gy, 1);
    cmd->end();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    VulkanCommandBuffer::submit(g_dev->getComputeQueue(), info);
    g_dev->wait_all_done();

    out->copyToCPU(g_pool);
    const bool dbg = std::getenv("COOPVEC_VMM_DBG") != nullptr;
    // Uniformity diagnostic: with CVMTX=0 every lane multiplies its own
    // activation row by the SAME weight row, so out[a,n] must be constant in n.
    // That needs no reference arithmetic -- it directly shows how many lanes
    // computed anything at all, which is what isolates a per-lane-activation
    // trigger from a tiling bug.
    if (std::getenv("COOPVEC_VMM_UNIFRM")) {
        for (int a = 0; a < M && a < 4; ++a) {
            const float v0 = ITensor::fp16_to_fp32((*out)[a * N]);
            int same = 0, nz = 0;
            for (int n = 0; n < N; ++n) {
                const float v = ITensor::fp16_to_fp32((*out)[a * N + n]);
                if (v == v0) ++same;
                if (v != 0.0F) ++nz;
            }
            std::printf("    unif a=%d: v0=%.0f same=%d/%d nonzero=%d/%d\n", a,
                        v0, same, N, nz, N);
        }
    }
    int bad = 0;
    float worst = 0.0F;
    for (int a = 0; a < M; ++a) {
        for (int n = 0; n < N; ++n) {
            float want = 0.0F;
            for (int k = 0; k < K; ++k) {
                want += (values[(a + k) % 7] / 6.0F) * (values[(n * 3 + k) % 7] / 6.0F);
            }
            const float got = ITensor::fp16_to_fp32((*out)[a * N + n]);
            const float rel = std::fabs(got - want) /
                              (std::fabs(want) > 1.0F ? want : 1.0F);
            worst = std::max(worst, rel);
            if (rel > 3e-2F) {
                if (bad < 3 || (dbg && a < 2 && n < 8)) {
                    std::printf("    a=%d n=%d got %.0f want %.0f\n", a, n, got,
                                want);
                }
                ++bad;
            }
        }
    }
    if (dbg) {
        // Where does the surviving data live? Per activation row, and per
        // lane-slice column, count the correct cells.
        int good_by_a = 0;
        for (int a = 0; a < M && a < 4; ++a) {
            int c = 0;
            for (int n = 0; n < N; ++n) {
                float want = 0.0F;
                for (int k = 0; k < K; ++k) {
                    want += (values[(a + k) % 7] / 6.0F) * (values[(n * 3 + k) % 7] / 6.0F);
                }
                if (std::fabs(ITensor::fp16_to_fp32((*out)[a * N + n]) - want) <=
                    3e-2F * std::fabs(want)) {
                    ++c;
                }
            }
            std::printf("    good a=%d: %d/%d\n", a, c, N);
            good_by_a += c;
        }
        // Column structure: is it one lane-slice wide?
        for (int n = 0; n < N && n < 128; n += 32) {
            int c = 0;
            for (int a = 0; a < M; ++a) {
                float want = 0.0F;
                for (int k = 0; k < K; ++k) {
                    want += (values[(a + k) % 7] / 6.0F) * (values[(n * 3 + k) % 7] / 6.0F);
                }
                if (std::fabs(ITensor::fp16_to_fp32((*out)[a * N + n]) - want) <=
                    3e-2F * std::fabs(want)) {
                    ++c;
                }
            }
            std::printf("    good col n=%d: %d/%d\n", n, c, M);
        }
        (void)good_by_a;
    }
    const char *lay = vk.optimal ? "optimal" : "rowmaj";
    if (bad) {
        std::printf("  %s/%s M=%d K=%d N=%d: %d/%d bad, worst rel %g\n", s.name,
                    lay, M, K, N, bad, M * N, static_cast<double>(worst));
        return;
    }
    const double gb =
        static_cast<double>(wbytes) / 1e9; // weight bytes actually read
    const double ms = time_chain(pipe, ds, &pc, sizeof(pc), gx * gy, 4, 20);
    std::printf("  %s/%s M=%-4d K=%-6d N=%-6d %7.4f ms %7.1f GB/s (worst rel "
                "%g)\n",
                s.name, lay, M, K, N, ms, gb * 1e3 / ms,
                static_cast<double>(worst));
}

} // namespace

int run_impl(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // COOPVEC_DEBUG surfaces the device's LOG_INFO/WARN (which is how the ICD
    // fallback reports why it did or did not produce combos).
    Logger::getInstance().setLevel(std::getenv("COOPVEC_DEBUG")
                                       ? LOG_INFO
                                       : LOG_ERROR);
    if (const char *archive = std::getenv("VKOP_ADA_ARCHIVE")) {
        vkop::core::ShaderArchive::set_process_default(archive);
    } else {
        vkop::dev::seed_shader_archive_from_build_tree();
    }
    const auto &phydevs =
        VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (phydevs.empty()) {
        std::printf("SKIP: no Vulkan device\n");
        return 0;
    }
    const char *dev_env = std::getenv("COOPVEC_DEV");
    const int dev_idx = dev_env ? std::atoi(dev_env) : 0;
    if (dev_idx < 0 || dev_idx >= static_cast<int>(phydevs.size())) {
        std::printf("SKIP: no Vulkan device %d\n", dev_idx);
        return 0;
    }
    if (const char *v = std::getenv("COOPVEC_MBLK")) {
        if (std::atoi(v) > 0) g_mblk = static_cast<uint32_t>(std::atoi(v));
    }
    if (const char *v = std::getenv("COOPVEC_KBLK")) {
        if (std::atoi(v) > 0) g_kblk = static_cast<uint32_t>(std::atoi(v));
    }
    g_dev = std::make_shared<VulkanDevice>(phydevs[dev_idx]);
    g_pool = std::make_shared<VulkanCommandPool>(g_dev);
    std::printf("GPU: %s, coopvec=%d, fp16=%d, M_BLK=%u K_BLK=%u%s\n",
                g_dev->getDeviceName().c_str(),
                g_dev->is_support_cooperative_vector() ? 1 : 0,
                g_dev->device_traits().coopvec_fp16 ? 1 : 0, g_mblk, g_kblk,
                std::getenv("COOPVEC_SPV") ? " (raw spv)" : "");

    print_combos(*g_dev);

    if (!g_dev->is_support_cooperative_vector()) {
        std::printf("SKIP: VK_NV_cooperative_vector not enabled\n");
        return 0;
    }
    if (!g_dev->device_traits().coopvec_fp16) {
        std::printf("SKIP: no fp16 coopvec combo enabled\n");
        return 0;
    }

    // Decode-ish shapes: a hidden projection and a K-heavy one, both past the
    // 512-component ceiling so the N>CVW tiling is exercised.
    std::vector<Shapes> shapes = {
        {2048, 2048, "hidden"},
        {6144, 2048, "wide_k"},
    };
    // probes coopvec [K N]: one explicit shape.
    if (argc > 2) {
        shapes.clear();
        shapes.push_back({std::atoi(argv[1]), std::atoi(argv[2]), "custom"});
    }
    const bool do_timing = std::getenv("COOPVEC_NO_TIMING") == nullptr;
    for (const auto &s : shapes) {
        run_fp16_case(s, do_timing);
    }

    // Shared-matrix VMM sweep: prefill geometry (many activation rows, one
    // weight matrix), the shape the vector MMA is built for. Off unless
    // COOPVEC_VMM points at the directory holding the cvmm_*.spv sweep, since
    // the kernel is not in the archive yet.
    if (const char *dir = std::getenv("COOPVEC_VMM")) {
        struct Arm {
            const char *tag;
            uint32_t m_blk, k_blk;
            bool optimal;
        };
        const Arm arms[] = {
            {"rowmaj", 32, 256, false},
            {"optimal", 32, 256, true},
        };
        // COOPVEC_VMM_SPV overrides the per-arm path with one raw .spv (the
        // isolation variants: uniform vector offset, etc.).
        const char *spv_ovr = std::getenv("COOPVEC_VMM_SPV");
        const uint32_t a_mblk =
            std::getenv("COOPVEC_VMM_MBLK")
                ? static_cast<uint32_t>(std::atoi(std::getenv("COOPVEC_VMM_MBLK")))
                : 0;
        const uint32_t a_kblk =
            std::getenv("COOPVEC_VMM_KBLK")
                ? static_cast<uint32_t>(std::atoi(std::getenv("COOPVEC_VMM_KBLK")))
                : 0;
        // Two shapes: a decoder hidden projection and a K-heavy one; both M>1
        // so a group shares the weight band. COOPVEC_VMM_KN=K,N overrides the
        // shape so the coopvec column can be run on the exact same (K,N) as the
        // engine column -- without it the two numbers were not comparable.
        std::vector<VmmShapes> vs_list = {
            {2048, 2048, 64, "vmm-hidden"},
            {2048, 2048, 256, "vmm-hiM"},
            {6144, 2048, 64, "vmm-widek"},
        };
        if (const char *kn = std::getenv("COOPVEC_VMM_KN")) {
            int kk = 0, nn = 0;
            if (std::sscanf(kn, "%d,%d", &kk, &nn) == 2 && kk > 0 && nn > 0) {
                vs_list.clear();
                vs_list.push_back({kk, nn, 64, "vmm-custom"});
            }
        }
        const VmmShapes *vs = vs_list.data();
        const size_t n_vs = vs_list.size();
        const int m_override = std::getenv("COOPVEC_VMM_M")
                                   ? std::atoi(std::getenv("COOPVEC_VMM_M"))
                                   : 0;
        for (const auto &a0 : arms) {
            Arm a = a0;
            if (a_mblk > 0) {
                a.m_blk = a_mblk;
            }
            if (a_kblk > 0) {
                a.k_blk = a_kblk;
            }
            if (const char *v = std::getenv("COOPVEC_VMM_OPT")) {
                if ((std::atoi(v) != 0) != a.optimal) {
                    continue;
                }
            }
            char path[512];
            std::snprintf(path, sizeof(path), "%s/cvmm_cv%d_m%u_k%u.spv", dir,
                          a.optimal ? 1 : 0, a.m_blk, a.k_blk);
            const char *sp = spv_ovr ? spv_ovr : path;
            VmmKernel vk{sp, a.m_blk, a.k_blk, a.optimal,
                         strstr(sp, "cvmm2") != nullptr ||
                             strstr(sp, "cvmm3") != nullptr,
                         strstr(sp, "cvmm3") != nullptr};
            for (size_t si = 0; si < n_vs; ++si) {
                const VmmShapes &s = vs[si];
                if (s.K % static_cast<int>(a.k_blk) != 0) {
                    continue;
                }
                VmmShapes use = s;
                if (m_override > 0) {
                    use.M = m_override;
                }
                run_vmm_case(use, vk);
            }
        }
    }

    std::printf(failures ? "RESULT: %d FAILURE(S)\n" : "RESULT: all pass\n",
                failures);
    return failures == 0 ? 0 : 1;
}

#else // !VK_NV_cooperative_vector

int run_impl(int argc, char **argv) {
    (void)argc;
    (void)argv;
    std::printf("SKIP: headers lack VK_NV_cooperative_vector\n");
    return 0;
}

#endif // VK_NV_cooperative_vector

} // namespace

int run_coopvec(int argc, char **argv) { return run_impl(argc, argv); }

REGISTER_PROBE("coopvec", "VK_NV_cooperative_vector fp16 GEMV", nullptr,
               run_coopvec);

} // namespace coopvec
} // namespace probes
} // namespace vkop
