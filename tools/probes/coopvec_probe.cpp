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
    // The int8 microscaling rows (4/7/10/13) carry a scale format in the
    // interpretation fields that VkComponentTypeKHR does not name -- the enum
    // is shared with cooperative_matrix and stops at UINT64. Print the code
    // numerically rather than guess which microscale format it is.
    return "?";
}

// Same, as a printable string that always shows the numeric code when the name
// is unknown, so the microscale rows are identifiable.
std::string component_name_n(VkComponentTypeKHR t) {
    const char *n = component_name(t);
    if (std::strcmp(n, "?") != 0) {
        return n;
    }
    return std::string("?(") + std::to_string(static_cast<int>(t)) + ")";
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
                    component_name_n(c.inputInterpretation).c_str(),
                    component_name_n(c.matrixInterpretation).c_str(),
                    component_name_n(c.biasInterpretation).c_str(),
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
                  size_t pc_size, int gx, int chain, int reps, int gy = 1) {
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
        // gy is a real grid dimension, NOT folded into gx: the shared-matrix
        // kernels index the activation row off gl_WorkGroupID.y, so flattening
        // (dispatch(gx*gy,1,1)) leaves y==0 for every workgroup and measures
        // only the first 32 rows -- a constant-time no-op that made m=32 and
        // m=4096 look identical.
        cmd->dispatch(gx, gy, 1);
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
    std::vector<uint16_t> bv(N);
    // NONZERO bias. The kernel reaches coopVecMatMulAddNV (result = W*v + bias)
    // for its first K step, so a zero bias would pass whether the driver
    // implements that builtin or silently ignores it -- the exact "listed in
    // the property table" trap that fp8 and the loader both fell into. A
    // nonuniform value makes the check discriminate: got == W*v only if the
    // bias was dropped. Kept small so the fp16 sum stays in range.
    for (int n = 0; n < N; ++n) {
        bv[n] = ITensor::fp32_to_fp16(static_cast<float>(n % 5) - 2.0F);
    }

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
        float want = static_cast<float>(n % 5) - 2.0F; // the nonzero bias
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
    const double ms = time_chain(pipe, ds, &pc, sizeof(pc), gx, 4, 20, gy);
    std::printf("  %s/%s M=%-4d K=%-6d N=%-6d %7.4f ms %7.1f GB/s (worst rel "
                "%g)\n",
                s.name, lay, M, K, N, ms, gb * 1e3 / ms,
                static_cast<double>(worst));
}

// ---------------------------------------------------------------------------
// Integer coopvec VMM (S8/S8 -> S32): the same shared-matrix geometry as
// run_vmm_case, at integer precision.
//
// WHY INTEGER IS THE INTERESTING ALTERNATIVE: the fp16 combo (0) is the only
// one routed. Thor lists 16 combos and 13 of them are integer. fp8 (14/15) is
// a dead end on this driver -- its only legal layout is optimal, which expands
// to 2 bytes/element, so it saves nothing and cannot be K-chunked. The integer
// combos take RowMajor (VUID-10090 restricts only E4M3/E5M2), which is what
// reads an [N,K] weight directly AND lets the k0 offset ride on matrixOffset.
// So int8 is the one alternative precision that can actually cut weight
// traffic: 1 byte/element against fp16's 2.
//
// This is a VALIDATION case first. The property table listing S8 says nothing
// about whether the driver implements the instruction (fp8 E4M3 is listed on
// Thor and is a trap; the loader's NULL proc entry was another). The reference
// is an EXACT integer sum, so a driver that ignores the matrixInterpretation,
// reads the wrong element size, or silently widens to fp16 shows up as a wrong
// integer -- not as a plausible rounded float, which a float tolerance would
// wave through.
//
// A and W are small values; the product is exact in int32 for any K the probe
// uses (|sum| <= 12*12*K, and K <= 6144 -> ~885k, far under 2^31).
//
// a_unsigned/w_unsigned select the combo (see the kernel's #if): both signed is
// combo 1, both unsigned is 8, mixed are 5 and 11. The reference interprets the
// stored bytes with the same signedness, so a kernel that used the wrong
// interpretation shows up as a wrong integer.
//
// input_mode is the kernel's INPUT_MODE -- how A is STORED, which is the other
// axis of the 13 integer combos:
//   0 narrow    A is int8 bytes (combos 1/5/8/11)
//   1 packed    A is uint32, four int8 bitcast per element (4/7/10/13)
//   2 wide-i32  A is int32, arithmetically converted to int8 by the instruction
//               (2/6/9/12)
//   3 wide-f32  A is float32, same conversion (3 only)
// The EXPECTED integers are identical across modes for the same logical values,
// so feeding one mode's bytes to another mode's kernel, or mis-reading the
// element size, changes the answer. (Wide stores exact small integers, so the
// saturating conversion is a no-op and the reference stays an exact sum.)
void run_i8_case(const VmmShapes &s, const char *spv_path, bool a_unsigned,
                 bool w_unsigned, int input_mode = 0) {
    const int K = s.K, N = s.N, M = s.M;

    // The logical value of element at a stride-varying index, and its stored
    // byte. For signed mode the values are -4..4; for unsigned they are
    // 120..128 -- deliberately spanning the sign bit, so a kernel that applied
    // the SIGNED interpretation to an unsigned matrix reads 120..128 as
    // -136..-128 and produces a very different integer. (Unsigned 0..8 would
    // read the same either way and prove nothing about the interpretation.)
    auto logical = [](int x, bool uns) {
        return uns ? 120 + (x % 9) : (x % 9) - 4;
    };
    // av_raw is the stored int8 byte (narrow: read as-is; packed: bitcast); for
    // unsigned A the value 128 does NOT fit int8 and wraps to -128 in the byte,
    // which the narrow/packed kernels read back as U8 128. av_log keeps the
    // TRUE logical integer, which is what the wide arms must store -- "store
    // the int8 byte into an int32" would feed -128 to the saturating convert
    // and land on 0, not 128.
    std::vector<int8_t> av_raw(static_cast<size_t>(M) * K);
    std::vector<int> av_log(static_cast<size_t>(M) * K);
    for (int a = 0; a < M; ++a) {
        for (int k = 0; k < K; ++k) {
            const int v = logical(a + k, a_unsigned);
            const size_t i = static_cast<size_t>(a) * K + k;
            av_log[i] = v;
            av_raw[i] = static_cast<int8_t>(v);
        }
    }
    std::vector<int8_t> wv(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            wv[static_cast<size_t>(n) * K + k] =
                static_cast<int8_t>(logical(n * 3 + k, w_unsigned));
        }
    }

    // The A buffer's element type follows the storage mode; the LOGICAL values
    // are av_raw in every mode. Packed keeps the same bytes (K int8/row) but
    // reads them K/4 uint32/row; wide widens each to an int32 (K int32/row).
    auto out = std::make_shared<Tensor<int32_t>>(std::vector<int>{M, N});
    auto wv_t = std::make_shared<Tensor<int8_t>>(std::vector<int>{N, K});
    std::shared_ptr<VulkanBuffer> ab;
    if (input_mode == 1) {
        std::vector<uint32_t> packed(av_raw.size() / 4);
        for (size_t i = 0; i < packed.size(); ++i) {
            uint32_t w = 0;
            for (int b = 0; b < 4; ++b) {
                w |= static_cast<uint32_t>(
                         static_cast<uint8_t>(av_raw[i * 4 + b]))
                     << (8 * b); // little-endian: element 0 in the low byte
            }
            packed[i] = w;
        }
        auto t = std::make_shared<Tensor<uint32_t>>(
            std::vector<int>{M, K / 4});
        t->fillToCPU(packed);
        ab = t->as_storage_buffer(g_dev);
        t->copyToGPU(g_pool);
    } else if (input_mode == 2) {
        std::vector<int32_t> wide(av_log.begin(), av_log.end());
        auto t = std::make_shared<Tensor<int32_t>>(std::vector<int>{M, K});
        t->fillToCPU(wide);
        ab = t->as_storage_buffer(g_dev);
        t->copyToGPU(g_pool);
    } else if (input_mode == 3) {
        std::vector<float> wide(av_log.begin(), av_log.end());
        auto t = std::make_shared<Tensor<float>>(std::vector<int>{M, K});
        t->fillToCPU(wide);
        ab = t->as_storage_buffer(g_dev);
        t->copyToGPU(g_pool);
    } else {
        auto t = std::make_shared<Tensor<int8_t>>(std::vector<int>{M, K});
        t->fillToCPU(av_raw);
        ab = t->as_storage_buffer(g_dev);
        t->copyToGPU(g_pool);
    }
    wv_t->fillToCPU(wv);
    auto wb = wv_t->as_storage_buffer(g_dev);
    wv_t->copyToGPU(g_pool);
    auto ob = out->as_storage_buffer(g_dev);
    out->toGPU();

    std::vector<uint32_t> spv;
    {
        FILE *f = std::fopen(spv_path, "rb");
        if (!f) {
            std::printf("SKIP: %s: open %s failed\n", s.name, spv_path);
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

    // The int8 kernel uses 3 bindings (out, A, W) like the plain VMM's read
    // set, but the probe builds its own set: the op's 7-slot layout is not
    // what a raw .spv here declares.
    std::vector<VkDescriptorType> types(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    struct PC {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pc{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
         static_cast<uint32_t>(K)};
    VulkanPipeline pipe(g_dev->getLogicalDevice(), types, sizeof(PC),
                        spv.data(), static_cast<int>(spv.size() * 4), false, 0);
    VkDescriptorSet ds = pipe.allocDescriptorSets();
    std::vector<std::shared_ptr<VulkanBuffer>> bufs = {ob, ab, wb};
    std::vector<VkDescriptorBufferInfo> infos(3);
    std::vector<VkWriteDescriptorSet> writes(3);
    for (int i = 0; i < 3; ++i) {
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

    if (N % static_cast<int>(g_mblk) != 0 || K % static_cast<int>(g_kblk) != 0) {
        std::printf("  %s: N=%d %% M_BLK or K=%d %% K_BLK != 0\n", s.name, N, K);
        return;
    }
    const int gx = N / static_cast<int>(g_mblk);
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
    int bad = 0, worst = 0;
    for (int a = 0; a < M; ++a) {
        for (int n = 0; n < N; ++n) {
            int want = 0;
            for (int k = 0; k < K; ++k) {
                want += logical(a + k, a_unsigned) *
                        logical(n * 3 + k, w_unsigned);
            }
            const int got = (*out)[a * N + n];
            const int err = std::abs(got - want);
            worst = std::max(worst, err);
            if (err != 0) {
                if (bad < 4) {
                    std::printf("    i8 a=%d n=%d got %d want %d\n", a, n, got,
                                want);
                }
                ++bad;
            }
        }
    }
    const char *sfx = (a_unsigned && w_unsigned)   ? "U8xU8 (8)"
                      : (a_unsigned && !w_unsigned) ? "U8xS8 (5)"
                      : (!a_unsigned && w_unsigned) ? "S8xU8 (11)"
                                                    : "S8xS8 (1)";
    const char *mode = input_mode == 1 ? "packed"
                       : input_mode == 2 ? "wide-i32"
                       : input_mode == 3 ? "wide-f32"
                                         : "narrow";
    if (bad) {
        std::printf("FAIL: coopvec i8 %s/%s M=%d K=%d N=%d (%d/%d bad, worst "
                    "abs %d)\n",
                    mode, sfx, M, K, N, bad, M * N, worst);
        failures++;
        return;
    }
    // GB/s from the WEIGHT bytes read per unit of useful work -- 1 B/elem, the
    // same in every mode (the activation is negligible: M rows against N rows).
    const double gb = static_cast<double>(N) * K / 1e9;
    const double ms = time_chain(pipe, ds, &pc, sizeof(pc), gx, 4, 20, gy);
    std::printf("PASS: coopvec i8 %-6s %-10s M=%-4d K=%-6d N=%-6d %7.4f ms "
                "%7.1f GB/s (exact)\n",
                mode, sfx, M, K, N, ms, gb * 1e3 / ms);
}

// The PRODUCTION int8 route: coopvec shared-matrix VMM with the activation
// quantized to int8 at runtime, matching the engine's default int8 contract
// (coopmat_i8) rather than the opt-in W8A8/dp4a one. See the kernel header:
//
//   A [M,K] fp16  x  W [N,K] int8  ->  out [M,N] fp16, acc*(amax/127)*scale_b
//
// The reference mirrors the kernel's arithmetic EXACTLY (per-row amax over the
// fp16 A, round-to-nearest int8, int32 product, fp32 scale) so it is a real
// check of the quantize+coopvec+epilogue chain, not a tolerance that a
// mis-scaled or un-quantized kernel could pass:
//
//   sa[r]  = amax_k |A[r,k]| / 127   (1.0 if the row is all zeros)
//   aq[r,k]= clamp(round(A[r,k]/sa[r]), -127, 127)
//   out[r,n] = (sum_k aq[r,k]*W[n,k]) * sa[r] * scale_b[n]
//
// The per-column scale_b is deliberately NOT constant: a per-tensor scale would
// let a kernel that dropped the column index pass, and the int8 route's whole
// point is that scale_b leaves the inner loop.
//
// Timing A/B against COOPVEC_I8_SPV's non-quantizing narrow kernel at the same
// shape is the number that decides whether the route is worth wiring: the
// quantizing build does gx-fold redundant amax reads and a K/32 longer
// per-lane prologue, so "it is faster than coopmat_i8" is necessary but not
// sufficient -- it must also not lose much to the raw int8 VMM this composes.
void run_w8a8_case(const VmmShapes &s, const char *spv_path) {
    const int K = s.K, N = s.N, M = s.M;
    static const float values[7] = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};

    // A [M, K] fp16: rows differ (a per-row amax AND a wrong-row write both
    // show), and every row has a nonzero max. Row a is values[(a+k)%7]*0.5-1.5,
    // i.e. spans roughly [-1.5, 1.5] with row-dependent content.
    std::vector<uint16_t> av(static_cast<size_t>(M) * K);
    std::vector<float> af(static_cast<size_t>(M) * K); // fp32 mirror of A
    for (int a = 0; a < M; ++a) {
        for (int k = 0; k < K; ++k) {
            const float x = values[(a * 2 + k) % 7] * 0.5F - 1.5F;
            const size_t i = static_cast<size_t>(a) * K + k;
            // Round-trip through fp16 so the reference sees the stored value.
            const uint16_t h = ITensor::fp32_to_fp16(x);
            af[i] = ITensor::fp16_to_fp32(h);
            av[i] = h;
        }
    }
    // W int8: values in [-6, 6], spanning the sign bit. Layout follows the
    // kernel's W_KN: 0 = [N, K] (element (n,k) at n*K+k), 1 = [K, N] (at
    // k*N+n) -- the converter's byte-weight layout, read with transpose=true.
    const bool w_kn = std::getenv("COOPVEC_W8A8_KN_W") != nullptr;
    std::vector<int8_t> wv(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const size_t i = w_kn ? static_cast<size_t>(k) * N + n
                                  : static_cast<size_t>(n) * K + k;
            wv[i] = static_cast<int8_t>((n * 3 + k) % 13 - 6);
        }
    }
    // Per-column scale, varying so a dropped index is caught.
    std::vector<float> sc(N);
    for (int n = 0; n < N; ++n) {
        sc[n] = 0.0005F + 0.0001F * static_cast<float>(n % 7);
    }

    auto act = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, K});
    auto wv_t = std::make_shared<Tensor<int8_t>>(
        w_kn ? std::vector<int>{K, N} : std::vector<int>{N, K});
    auto sc_t = std::make_shared<Tensor<float>>(std::vector<int>{N});
    auto out = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, N});
    act->fillToCPU(av);
    wv_t->fillToCPU(wv);
    sc_t->fillToCPU(sc);
    auto ab = act->as_storage_buffer(g_dev);
    act->copyToGPU(g_pool);
    auto wb = wv_t->as_storage_buffer(g_dev);
    wv_t->copyToGPU(g_pool);
    auto sb = sc_t->as_storage_buffer(g_dev);
    sc_t->copyToGPU(g_pool);
    auto ob = out->as_storage_buffer(g_dev);
    out->toGPU();

    std::vector<uint32_t> spv;
    {
        FILE *f = std::fopen(spv_path, "rb");
        if (!f) {
            std::printf("SKIP: %s: open %s failed\n", s.name, spv_path);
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

    // 5 bindings: the kernel declares 0 (out), 1 (A), 2 (W), 4 (scale); slot 3
    // (the fp32 scratch coopmat_i8 uses) is bound to a dummy so the set is
    // fully described, exactly as the op binds it.
    std::vector<VkDescriptorType> types(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    struct PC {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pc{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
         static_cast<uint32_t>(K)};
    VulkanPipeline pipe(g_dev->getLogicalDevice(), types, sizeof(PC),
                        spv.data(), static_cast<int>(spv.size() * 4), false, 0);
    VkDescriptorSet ds = pipe.allocDescriptorSets();
    std::vector<std::shared_ptr<VulkanBuffer>> bufs = {ob, ab, wb, ob, sb};
    std::vector<VkDescriptorBufferInfo> infos(5);
    std::vector<VkWriteDescriptorSet> writes(5);
    for (int i = 0; i < 5; ++i) {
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

    if (N % static_cast<int>(g_mblk) != 0 || K % static_cast<int>(g_kblk) != 0) {
        std::printf("  %s: N=%d %% M_BLK or K=%d %% K_BLK != 0\n", s.name, N, K);
        return;
    }
    const int gx = N / static_cast<int>(g_mblk);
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
    int bad = 0;
    float worst = 0.0F;
    for (int a = 0; a < M; ++a) {
        // Per-row amax over the stored fp16 A, then the same quantizer the
        // kernel runs.
        float amax = 0.0F;
        for (int k = 0; k < K; ++k) {
            amax = std::max(amax, std::fabs(af[static_cast<size_t>(a) * K + k]));
        }
        const float sa = amax > 0.0F ? amax / 127.0F : 1.0F;
        std::vector<int> aq(K);
        for (int k = 0; k < K; ++k) {
            const float x = af[static_cast<size_t>(a) * K + k] / sa;
            // Match GLSL round()'s round-half-to-even, not lround's
            // half-away-from-zero: A/amax can land exactly on .5 (e.g. -0.5/1.0
            // *127 = -63.5), and a one-LSB disagreement there is the reference
            // disagreeing with the kernel, not the kernel being wrong.
            const float fl = std::floor(x);
            const float frac = x - fl;
            int q = static_cast<int>(fl);
            if (frac > 0.5F || (frac == 0.5F && (q & 1) != 0)) {
                ++q;
            }
            q = std::max(-127, std::min(127, q));
            aq[k] = q;
        }
        for (int n = 0; n < N; ++n) {
            long long acc = 0;
            for (int k = 0; k < K; ++k) {
                const size_t wi = w_kn ? static_cast<size_t>(k) * N + n
                                       : static_cast<size_t>(n) * K + k;
                acc += static_cast<long long>(aq[k]) * wv[wi];
            }
            // fp32, exactly as the kernel's epilogue (NOT narrowed to fp16
            // first: acc*sa reaches ~1e8 and fp16 tops out at 65504).
            const float want = static_cast<float>(acc) * sa * sc[n];
            const float got = ITensor::fp16_to_fp32((*out)[a * N + n]);
            const float rel =
                std::fabs(got - want) / (std::fabs(want) > 0.05F ? want : 0.05F);
            worst = std::max(worst, rel);
            if (rel > 3e-2F) {
                if (bad < 4) {
                    std::printf("  w8a8 [%d,%d] got %f want %f\n", a, n, got,
                                want);
                }
                ++bad;
            }
        }
    }
    if (bad) {
        std::printf("FAIL: coopvec w8a8 M=%d K=%d N=%d (%d/%d bad, worst rel "
                    "%g)\n",
                    M, K, N, bad, M * N, static_cast<double>(worst));
        failures++;
        return;
    }
    // 2 bytes/weight row element is what the DRAM sees; report on that so the
    // number is comparable with the engine's coopmat_i8 row.
    const double gb = static_cast<double>(N) * K / 1e9;
    const double ms = time_chain(pipe, ds, &pc, sizeof(pc), gx, 4, 20, gy);
    std::printf("PASS: coopvec w8a8 M=%-4d K=%-6d N=%-6d %7.4f ms %7.1f GB/s "
                "(worst rel %g)\n",
                M, K, N, ms, gb * 1e3 / ms, static_cast<double>(worst));
}

// SwiGLU gate/up epilogue through coopvec's COMPONENT-WISE builtins -- the
// second half of the builtin survey (the first was coopVecMatMulAddNV, now
// exercised by run_fp16_case's nonzero bias). This exists to answer one
// question on real hardware: does this driver IMPLEMENT the coopvec
// component-wise ops that glslang happily compiles?
//
//   out[n] = silu(gate[n]) * up[n],  gate = Wg*v, up = Wu*v
//
// The property table listing VK_NV_cooperative_vector says nothing about
// whether exp()/div/mul on a coopvecNV are implemented (fp8 E4M3 is listed on
// Thor and is a trap), so the kernel is compiled with the ops and the result is
// checked numerically. glslang lowering them to OpExtInst Exp / OpFDiv on a
// OpTypeVectorIdEXT is likewise only a front-end fact.
//
// Weights are kept SMALL (values/64): silu(g)*u squares the magnitude, and at
// the probe's usual {0..6} weights the fp16 product overflows to inf at
// K=2048, which would mask a real answer in noise.
//
// Driven from COOPVEC_ACT_SPV (a raw .spv), so it needs no CMake key yet.
void run_act_case(const Shapes &s) {
    const int K = s.K, N = s.N;
    static const float values[7] = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const char *spv_path = std::getenv("COOPVEC_ACT_SPV");

    // [N, K] row-major weights, the layout the kernel reads (same as the GEMV).
    auto wg = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N, K});
    auto wu = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N, K});
    auto act = std::make_shared<Tensor<uint16_t>>(std::vector<int>{K});
    auto ones = std::make_shared<Tensor<uint16_t>>(std::vector<int>{256});
    auto out = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N});

    // Small weights: silu(g)*u SQUARES the contraction's magnitude, and fp16
    // tops out at 65504. At K=6144 the accumulator reaches ~3*K*mag, so even
    // 1/64 makes the product 82944 -> inf, which would look like a kernel
    // failure. 1/128 keeps the worst product near 27000. (A real gate/up is
    // O(1)-O(40) after RMSNorm, so this is a probe artifact, not a kernel
    // limit -- but it is the kind of artifact that makes a passing builtin
    // look broken.)
    const float scale = 1.0F / 128.0F;
    std::vector<uint16_t> gv(static_cast<size_t>(N) * K), uv(gv.size());
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const size_t i = static_cast<size_t>(n) * K + k;
            // gate and up use different patterns so a swapped binding shows.
            gv[i] = ITensor::fp32_to_fp16(values[(n * 3 + k) % 7] * scale);
            uv[i] = ITensor::fp32_to_fp16(values[(n * 5 + k * 2) % 7] * scale);
        }
    }
    wg->fillToCPU(gv);
    wu->fillToCPU(uv);
    act->fillToCPU(std::vector<uint16_t>(K, 0x3C00)); // 1.0
    ones->fillToCPU(std::vector<uint16_t>(256, 0x3C00));
    auto wgb = wg->as_storage_buffer(g_dev);
    wg->copyToGPU(g_pool);
    auto wub = wu->as_storage_buffer(g_dev);
    wu->copyToGPU(g_pool);
    auto ab = act->as_storage_buffer(g_dev);
    act->copyToGPU(g_pool);
    auto nb = ones->as_storage_buffer(g_dev);
    ones->copyToGPU(g_pool);
    auto ob = out->as_storage_buffer(g_dev);
    out->toGPU();

    std::vector<uint32_t> spv;
    {
        FILE *f = std::fopen(spv_path, "rb");
        if (!f) {
            std::printf("SKIP: %s: open %s failed\n", s.name, spv_path);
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

    std::vector<VkDescriptorType> types(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    struct PC {
        uint32_t N;
        uint32_t K;
    } pc{static_cast<uint32_t>(N), static_cast<uint32_t>(K)};
    VulkanPipeline pipe(g_dev->getLogicalDevice(), types, sizeof(PC),
                        spv.data(), static_cast<int>(spv.size() * 4), false, 0);
    VkDescriptorSet ds = pipe.allocDescriptorSets();
    std::vector<std::shared_ptr<VulkanBuffer>> bufs = {ob, ab, wgb, wub, nb};
    std::vector<VkDescriptorBufferInfo> infos(5);
    std::vector<VkWriteDescriptorSet> writes(5);
    for (int i = 0; i < 5; ++i) {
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

    const uint32_t rows_per_wg = 32u * g_mblk;
    if (N % static_cast<int>(rows_per_wg) != 0) {
        std::printf("FAIL: %s: N=%d not a multiple of 32*M_BLK=%u\n", s.name, N,
                    rows_per_wg);
        failures++;
        return;
    }
    auto cmd = std::make_shared<VulkanCommandBuffer>(g_pool);
    cmd->begin();
    cmd->bind(pipe, ds);
    cmd->push_constants(pipe, sizeof(pc), &pc);
    cmd->dispatch(N / static_cast<int>(rows_per_wg), 1, 1);
    cmd->end();
    std::vector<VkSubmitInfo> info{cmd->buildSubmitInfo()};
    VulkanCommandBuffer::submit(g_dev->getComputeQueue(), info);
    g_dev->wait_all_done();

    out->copyToCPU(g_pool);
    int bad = 0;
    float worst = 0.0F;
    for (int n = 0; n < N; ++n) {
        double gate = 0.0, up = 0.0;
        for (int k = 0; k < K; ++k) {
            gate += values[(n * 3 + k) % 7] * scale;
            up += values[(n * 5 + k * 2) % 7] * scale;
        }
        // Reference in fp32, deliberately NOT round-tripping gate/up through
        // ITensor::fp32_to_fp16. That helper's aarch64 inline asm hardcodes
        // "fcvt h0, s0" while declaring its input only as "w"(f), i.e. it
        // assumes the input is allocated to s0 -- true at a call site, not
        // guaranteed after inlining, and this reference flipped between PASS
        // and FAIL purely on whether an adjacent printf kept the value in s0.
        // The kernel's own fp16 rounding of gate/up is a <0.4% effect, well
        // inside the 3e-2 tolerance, so a fp32 reference is the honest
        // comparison and does not depend on that helper.
        const double g = gate, u = up;
        const float want = static_cast<float>(g / (1.0 + std::exp(-g)) * u);
        const float got = ITensor::fp16_to_fp32((*out)[n]);
        const float rel = std::fabs(got - want) /
                          (std::fabs(want) > 0.05F ? want : 0.05F);
        worst = std::max(worst, rel);
        if (rel > 3e-2F) {
            if (bad < 4) {
                std::printf("  act [%d] got %f want %f (g=%f u=%f)\n", n, got,
                            want, g, u);
            }
            ++bad;
        }
    }
    if (bad) {
        std::printf("FAIL: coopvec act K=%d N=%d (%d/%d bad, worst rel %g)\n", K,
                    N, bad, N, static_cast<double>(worst));
        failures++;
        return;
    }
    std::printf("PASS: coopvec act (silu*up) K=%d N=%d (worst rel %g)\n", K, N,
                static_cast<double>(worst));

    // What the fused epilogue costs. The plain fp16 GEMV (run_fp16_case) on the
    // same shape does ONE coopVecMatMulNV per K step; this kernel does TWO (gate
    // and up) plus exp/div/mul. So:
    //   act_ms ~ 2 x gemv_ms  -> the extra time is entirely the second matmul
    //                            and the component-wise work is essentially free
    //   act_ms >> 2 x gemv_ms -> the epilogue's SFU work is real and not hidden
    // The plain number is printed by run_fp16_case on the same shapes, so this
    // is a same-device, same-geometry comparison of one variable.
    const int gx_act = N / static_cast<int>(rows_per_wg);
    const double act_ms = time_chain(pipe, ds, &pc, sizeof(pc), gx_act, 8, 20);
    const double wgb_bytes =
        2.0 * static_cast<double>(K) * N * 2; // Wg + Wu, fp16
    std::printf("  act-timing K=%-6d N=%-6d %7.4f ms  %7.1f GB/s (2 matmuls)\n",
                K, N, act_ms, wgb_bytes / act_ms / 1e6);
}

// Shared-matrix SwiGLU (m>=32): the fused coopvec kernel vs the engine's own
// two-matmul-plus-elementwise path, on the SAME shape.
//
// This is the comparison that decides whether a fused coopvec SwiGLU is worth
// productionizing. The m=1 act case (run_act_case) proved the component-wise
// builtins are free, but m=1 is the regime where coopvec loses outright to the
// plain GEMV -- so "the epilogue is free" there means nothing. m>=32 (prefill)
// is the only place the coopvec matmul itself is competitive, so the fusion has
// to be measured here.
//
// Geometry is the VMM's (lane = activation row, workgroup shares an M_BLK band),
// and out is [M, N] with N = the gate/up width (not 2N): the kernel consumes
// both halves and emits one.
//
// The baseline is ops/MatMul itself with swiglu=1 and an interleaved [K, 2*N]
// weight, which is exactly what the converter emits and the engine routes
// today. It is driven through the same Op interface bench_route uses, so this
// is one variable: coopvec-fused vs engine. The coopvec column's weight bytes
// are Wg+Wu (2*N*K*2) and the engine's are the same total (one [K,2N]
// interleaved matrix), so the byte counts match too.
void run_vmm_act_case(const VmmShapes &s, const char *spv_path) {
    const int K = s.K, N = s.N, M = s.M;
    static const float values[7] = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    // Small weights: silu(g)*u squares the magnitude and fp16 tops out at
    // 65504 (see run_act_case) -- gate/up ~ 3*K*mag here, so keep the product
    // in range with a small scale rather than discover an overflow that looks
    // like a kernel failure.
    const float scale = 1.0F / 256.0F;

    // A: [M, K], rows 1.0 (so gate/up are the row-independent column sums and
    // a wrong-row write shows as a wrong silu*up value, not as zero).
    std::vector<uint16_t> av(static_cast<size_t>(M) * K, 0x3C00);
    // Wg, Wu: [N, K] row-major, distinct patterns so a swapped binding shows.
    std::vector<uint16_t> gv(static_cast<size_t>(N) * K), uv(gv.size());
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const size_t i = static_cast<size_t>(n) * K + k;
            gv[i] = ITensor::fp32_to_fp16(values[(n * 3 + k) % 7] * scale);
            uv[i] = ITensor::fp32_to_fp16(values[(n * 5 + k * 2) % 7] * scale);
        }
    }

    auto act = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, K});
    auto wg = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N, K});
    auto wu = std::make_shared<Tensor<uint16_t>>(std::vector<int>{N, K});
    auto ones = std::make_shared<Tensor<uint16_t>>(std::vector<int>{256});
    auto out = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, N});
    act->fillToCPU(av);
    wg->fillToCPU(gv);
    wu->fillToCPU(uv);
    ones->fillToCPU(std::vector<uint16_t>(256, 0x3C00));
    auto ab = act->as_storage_buffer(g_dev);
    act->copyToGPU(g_pool);
    auto wgb = wg->as_storage_buffer(g_dev);
    wg->copyToGPU(g_pool);
    auto wub = wu->as_storage_buffer(g_dev);
    wu->copyToGPU(g_pool);
    auto nb = ones->as_storage_buffer(g_dev);
    ones->copyToGPU(g_pool);
    auto ob = out->as_storage_buffer(g_dev);
    out->toGPU();

    std::vector<uint32_t> spv;
    {
        FILE *f = std::fopen(spv_path, "rb");
        if (!f) {
            std::printf("SKIP: %s: open %s failed\n", s.name, spv_path);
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

    std::vector<VkDescriptorType> types(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    struct PC {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pc{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
         static_cast<uint32_t>(K)};
    VulkanPipeline pipe(g_dev->getLogicalDevice(), types, sizeof(PC),
                        spv.data(), static_cast<int>(spv.size() * 4), false, 0);
    VkDescriptorSet ds = pipe.allocDescriptorSets();
    // Interleaved mode (COOPVEC_VMM_ACT_ILV): the kernel reads the engine's own
    // [2N, K] swiglu weight (rows 4-at-a-time) instead of separated Wg/Wu, so
    // binding 3 is unread and binding 2 must be that interleaved matrix.
    const bool ilv = std::getenv("COOPVEC_VMM_ACT_ILV") != nullptr;
    std::shared_ptr<VulkanBuffer> wlvb;
    if (ilv) {
        std::vector<uint16_t> lv(2 * static_cast<size_t>(N) * K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                lv[(static_cast<size_t>(8 * (n / 4) + (n % 4))) * K + k] =
                    ITensor::fp32_to_fp16(values[(n * 3 + k) % 7] * scale);
                lv[(static_cast<size_t>(8 * (n / 4) + 4 + (n % 4))) * K + k] =
                    ITensor::fp32_to_fp16(values[(n * 5 + k * 2) % 7] * scale);
            }
        }
        auto wlv = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{2 * N, K});
        wlv->fillToCPU(lv);
        wlvb = wlv->as_storage_buffer(g_dev);
        wlv->copyToGPU(g_pool);
    }
    std::vector<std::shared_ptr<VulkanBuffer>> bufs = {
        ob, ab, ilv ? wlvb : wgb, wub, nb};
    std::vector<VkDescriptorBufferInfo> infos(5);
    std::vector<VkWriteDescriptorSet> writes(5);
    for (int i = 0; i < 5; ++i) {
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

    // Interleaved mode consumes 2*N weight rows per N output columns, so a
    // M_BLK band yields M_BLK/2 columns and gx counts in 2*N.
    const uint32_t band = g_mblk; // lane = row: band is M_BLK rows
    const int band_cols = ilv ? static_cast<int>(band) / 2
                              : static_cast<int>(band);
    const int span = ilv ? 2 * N : N; // weight-row extent in N
    if (span % static_cast<int>(band) != 0) {
        std::printf("  %s: %s=%d not a multiple of M_BLK=%u\n", s.name,
                    ilv ? "2N" : "N", span, band);
        return;
    }
    const int gx = span / static_cast<int>(band);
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
    int bad = 0;
    float worst = 0.0F;
    for (int a = 0; a < M; ++a) {
        for (int n = 0; n < N; ++n) {
            double gate = 0.0, up = 0.0;
            for (int k = 0; k < K; ++k) {
                gate += values[(n * 3 + k) % 7] * scale; // act is 1.0
                up += values[(n * 5 + k * 2) % 7] * scale;
            }
            // fp32 reference (the fp16 round-trip helper is aarch64-fragile;
            // see run_act_case).
            const float want =
                static_cast<float>(gate / (1.0 + std::exp(-gate)) * up);
            const float got = ITensor::fp16_to_fp32((*out)[a * N + n]);
            const float rel = std::fabs(got - want) /
                              (std::fabs(want) > 0.05F ? want : 0.05F);
            worst = std::max(worst, rel);
            if (rel > 3e-2F) {
                if (bad < 4) {
                    std::printf("  vmm-act [%d,%d] got %f want %f\n", a, n, got,
                                want);
                }
                ++bad;
            }
        }
    }
    if (bad) {
        std::printf("FAIL: coopvec vmm-act M=%d K=%d N=%d (%d/%d bad, worst rel "
                    "%g)\n",
                    M, K, N, bad, M * N, static_cast<double>(worst));
        failures++;
        return;
    }

    const double cms = time_chain(pipe, ds, &pc, sizeof(pc), gx, 4, 20, gy);

    // Engine baseline: ops/MatMul with swiglu=1 and the interleaved weight the
    // converter emits for the gate/up fold. Same total weight bytes (2*N*K*2).
    //
    // transB=1 by default: B is [2*N, K] with ROWS interleaved four at a time
    // (row 8q+r = Wg row 4q+r, row 8q+4+r = Wu row 4q+r) -- the converter's
    // fold of an --hf-checkpoint [out, in] pair, and the layout whose transposed
    // K-contiguous form is what the coopvec act kernel's separate [N, K] Wg/Wu
    // also reads. COOPVEC_VMM_ACT_TB0=1 selects the [K, 2*N] column-interleaved
    // form instead.
    double ems = -1.0;
    std::string eroute;
    {
        const bool tb = std::getenv("COOPVEC_VMM_ACT_TB0") == nullptr;
        std::vector<uint16_t> iv(2 * static_cast<size_t>(N) * K);
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < N; ++j) {
                const uint16_t g =
                    ITensor::fp32_to_fp16(values[(j * 3 + k) % 7] * scale);
                const uint16_t u =
                    ITensor::fp32_to_fp16(values[(j * 5 + k * 2) % 7] * scale);
                if (tb) {
                    // [2N, K]: row-major over rows.
                    iv[(static_cast<size_t>(8 * (j / 4) + (j % 4))) * K + k] = g;
                    iv[(static_cast<size_t>(8 * (j / 4) + 4 + (j % 4))) * K + k] =
                        u;
                } else {
                    // [K, 2N]: row-major over columns.
                    const size_t base =
                        static_cast<size_t>(k) * (2 * N) + 8 * (j / 4) + (j % 4);
                    iv[base] = g;
                    iv[base + 4] = u;
                }
            }
        }
        auto B = std::make_shared<Tensor<uint16_t>>(
            tb ? std::vector<int>{2 * N, K} : std::vector<int>{K, 2 * N});
        auto O = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, N});
        B->fillToCPU(iv);
        auto ab2 = std::make_shared<Tensor<uint16_t>>(std::vector<int>{M, K});
        ab2->fillToCPU(av);
        ab2->as_storage_buffer(g_dev);
        ab2->copyToGPU(g_pool);
        B->as_storage_buffer(g_dev);
        B->copyToGPU(g_pool);
        O->as_storage_buffer(g_dev);
        O->toGPU();
        auto op = vkop::ops::create_from_type(vkop::ops::OpType::MATMUL, 1, 0,
                                              /*backend_buffer=*/true);
        op->set_name("vmm_act_engine");
        op->set_runtime_device(g_dev, g_pool);
        op->enable_replay(true);
        // A float swiglu fold is exactly (A, B): the scale argument belongs to
        // the byte-weight routes, and passing a third tensor makes the op take
        // the int8 gate and refuse.
        op->setAttribute({{"transB", tb ? "1" : "0"}, {"swiglu", "1"}});
        std::vector<std::shared_ptr<ITensor>> in = {ab2, B};
        std::vector<std::shared_ptr<ITensor>> outp = {O};
        op->onExecute(in, outp, 0);
        op->onExecute(in, outp, 0);
        auto opcmd = op->get_record();
        if (opcmd) {
            opcmd->submit(g_dev->getComputeQueue());
            g_dev->wait_all_done();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 20; ++r) {
                opcmd->submit(g_dev->getComputeQueue());
            }
            g_dev->wait_all_done();
            const auto t1 = std::chrono::steady_clock::now();
            ems = std::chrono::duration<double, std::milli>(t1 - t0).count() /
                  20.0;
            eroute = op->route_info();
        }
        // Verify the baseline computes the same function -- otherwise a
        // "faster" coopvec number could just be a different (wrong) sum.
        O->copyToCPU(g_pool);
        int ebad = 0, egood = 0, first_bad_a = -1;
        float eworst = 0.0F;
        for (int a = 0; a < M; ++a) {
            bool row_bad = false;
            for (int n = 0; n < N; ++n) {
                double gate = 0.0, up = 0.0;
                for (int k = 0; k < K; ++k) {
                    gate += values[(n * 3 + k) % 7] * scale;
                    up += values[(n * 5 + k * 2) % 7] * scale;
                }
                const float want =
                    static_cast<float>(gate / (1.0 + std::exp(-gate)) * up);
                const float got = ITensor::fp16_to_fp32((*O)[a * N + n]);
                const float rel = std::fabs(got - want) /
                                  (std::fabs(want) > 0.05F ? want : 0.05F);
                eworst = std::max(eworst, rel);
                if (rel > 3e-2F) {
                    if (first_bad_a < 0) {
                        first_bad_a = a;
                        std::printf("  engine-check first bad [%d,%d] got %f "
                                    "want %f\n",
                                    a, n, got, want);
                    }
                    ++ebad;
                    row_bad = true;
                }
            }
            if (!row_bad) ++egood;
        }
        if (ebad) {
            std::printf("  !! engine baseline disagrees: %d/%d good rows, "
                        "first bad row %d (worst rel %g)\n",
                        egood, M, first_bad_a, static_cast<double>(eworst));
        }
    }

    const double wbytes = 2.0 * K * N * 2; // Wg + Wu, fp16
    std::printf("  vmm-act M=%-4d K=%-6d N=%-6d coopvec %8.4f ms %6.1f GB/s "
                "(worst rel %g)\n",
                M, K, N, cms, wbytes / cms / 1e6, static_cast<double>(worst));
    if (ems > 0.0) {
        std::printf("  vmm-act M=%-4d K=%-6d N=%-6d engine  %8.4f ms %6.1f GB/s"
                    "  route=%s\n",
                    M, K, N, ems, wbytes / ems / 1e6, eroute.c_str());
        std::printf("  -> coopvec/engine = %.3fx\n", ems / cms);
    }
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

    // SwiGLU epilogue through the component-wise builtins, when a raw .spv is
    // given (COOPVEC_ACT_SPV=path). Off by default: no archive key yet.
    if (std::getenv("COOPVEC_ACT_SPV")) {
        for (const auto &s : shapes) {
            run_act_case(s);
        }
    }

    // Shared-matrix SwiGLU (m>=32): the fused coopvec dispatch vs the engine's
    // own swiglu MatMul on the same shape. COOPVEC_VMM_ACT_SPV=<raw spv>.
    if (const char *spv = std::getenv("COOPVEC_VMM_ACT_SPV")) {
        std::vector<VmmShapes> va = {{2048, 2048, 64, "vmmact-hidden"},
                                     {2048, 2048, 256, "vmmact-hiM"}};
        if (const char *kn = std::getenv("COOPVEC_VMM_ACT_KN")) {
            int kk = 0, nn = 0;
            if (std::sscanf(kn, "%d,%d", &kk, &nn) == 2 && kk > 0 && nn > 0) {
                va.clear();
                va.push_back({kk, nn, 64, "vmmact-custom"});
            }
        }
        const int mo = std::getenv("COOPVEC_VMM_ACT_M")
                           ? std::atoi(std::getenv("COOPVEC_VMM_ACT_M"))
                           : 0;
        for (const auto &s0 : va) {
            VmmShapes s = s0;
            if (mo > 0) s.M = mo;
            run_vmm_act_case(s, spv);
        }
    }

    // Integer coopvec VMM (S8/U8 -> S32), the alternative-precision validation
    // and bench -- all 13 integer combos in the Thor property table. Every combo
    // is (A storage mode) x (A signedness) x (W signedness); the files are
    // vmm_i8_a<au>w<wu>.spv (mode 0, narrow) and vmm_i8_m<mode>_a<au>w<wu>.spv
    // (modes 1/2/3: packed, wide-i32, wide-f32). See the kernel's INPUT_MODE /
    // -DA_UNSIGNED / -DW_UNSIGNED. COOPVEC_I8_SPV=<dir> sweeps the combos in
    // the table; a single .spv file is run as narrow S8xS8.
    //
    // COOPVEC_I8_MODES overrides the sweep set (e.g. "01" for narrow+packed).
    // The 3 (U8, w) wide-f32 arms are absent from the table, so mode 3 with
    // A_UNSIGNED is skipped.
    if (const char *spv = std::getenv("COOPVEC_I8_SPV")) {
        std::vector<VmmShapes> vi = {{2048, 2048, 64, "i8-hidden"},
                                     {6144, 2048, 64, "i8-widek"}};
        if (const char *kn = std::getenv("COOPVEC_I8_KN")) {
            int kk = 0, nn = 0;
            if (std::sscanf(kn, "%d,%d", &kk, &nn) == 2 && kk > 0 && nn > 0) {
                vi.clear();
                vi.push_back({kk, nn, 64, "i8-custom"});
            }
        }
        const int mo = std::getenv("COOPVEC_I8_M")
                           ? std::atoi(std::getenv("COOPVEC_I8_M"))
                           : 0;
        std::string modes = "0123";
        if (const char *m = std::getenv("COOPVEC_I8_MODES")) {
            modes = m;
        }
        const bool is_dir = std::strstr(spv, ".spv") == nullptr;
        for (char mc : modes) {
            const int mode = mc - '0';
            if (mode < 0 || mode > 3) {
                continue;
            }
            for (int au = 0; au <= 1; ++au) {
                for (int wu = 0; wu <= 1; ++wu) {
                    // Only combo 3 has a wide-f32 arm, and only for a signed A.
                    if (mode == 3 && au != 0) {
                        continue;
                    }
                    if (!is_dir && (mode != 0 || au != 0 || wu != 0)) {
                        continue; // a single file is the narrow S8xS8 arm
                    }
                    char path[512];
                    if (!is_dir) {
                        std::snprintf(path, sizeof(path), "%s", spv);
                    } else if (mode == 0) {
                        std::snprintf(path, sizeof(path), "%s/vmm_i8_a%dw%d.spv",
                                      spv, au, wu);
                    } else {
                        std::snprintf(path, sizeof(path),
                                      "%s/vmm_i8_m%d_a%dw%d.spv", spv, mode, au,
                                      wu);
                    }
                    for (const auto &s0 : vi) {
                        VmmShapes s = s0;
                        if (mo > 0) s.M = mo;
                        run_i8_case(s, path, au != 0, wu != 0, mode);
                    }
                }
            }
        }
    }

    // The production int8 route: coopvec shared-matrix VMM with runtime
    // activation quantization (matches the engine's DEFAULT int8 contract,
    // coopmat_i8). COOPVEC_W8A8_SPV=<raw spv>; COOPVEC_W8A8_KN=K,N and
    // COOPVEC_W8A8_M override the shape like the other raw-spv cases.
    if (const char *spv = std::getenv("COOPVEC_W8A8_SPV")) {
        std::vector<VmmShapes> vw = {{2048, 2048, 64, "w8a8-hidden"},
                                     {6144, 2048, 64, "w8a8-widek"}};
        if (const char *kn = std::getenv("COOPVEC_W8A8_KN")) {
            int kk = 0, nn = 0;
            if (std::sscanf(kn, "%d,%d", &kk, &nn) == 2 && kk > 0 && nn > 0) {
                vw.clear();
                vw.push_back({kk, nn, 64, "w8a8-custom"});
            }
        }
        const int mo = std::getenv("COOPVEC_W8A8_M")
                           ? std::atoi(std::getenv("COOPVEC_W8A8_M"))
                           : 0;
        for (const auto &s0 : vw) {
            VmmShapes s = s0;
            if (mo > 0) s.M = mo;
            run_w8a8_case(s, spv);
        }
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
